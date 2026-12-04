"""Comprehensive unit tests for vllm-prism steering fixes & exact geometry.

Covers:
  1. SteeringLayer.forward() (fixes NameError across tensor/tuple/hs_residual formats)
  2. Full 6-mode parity (steer, suppress, floor, ceil, amplify, pin) across:
     - _steer_op / _steer_op_batch / _steer_slice_inplace
     - SteeringLayer._steer_branchless and SteeringLayer.forward
     - class-swap / inline path (_install_classswap_steering + _sync_inline_buffers
       + _inline_steer_inplace)
  3. L2-normalization of non-unit steering directions before projection
  4. Exact spherical-cap projection (project_halfspace_sphere) for floor/ceil/pin
     preserving BOTH half-space bounds AND ||h'|| == ||h_0|| when feasible
  5. Stacked non-orthogonal multi-direction constraints with Dykstra projection
     (project_polytope_dykstra) with and without renorm=True
"""

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

import prism.steering as steering_mod
from prism.steering import (
    SteeringLayer,
    TYPE_AMPLIFY,
    TYPE_CEIL,
    TYPE_FLOOR,
    TYPE_NONE,
    TYPE_PIN,
    TYPE_STEER,
    TYPE_SUPPRESS,
    _INLINE_STATES,
    _TYPE_MAP,
    _install_classswap_steering,
    _steer_op,
    _steer_op_batch,
    _steer_slice_inplace,
    _sync_inline_buffers,
    project_halfspace_sphere,
    project_polytope_dykstra,
)

D = 64


class DummyTensorLayer(nn.Module):
    def __init__(self, d=D):
        super().__init__()
        self.proj = nn.Linear(d, d, bias=False)
        nn.init.eye_(self.proj.weight)

    def forward(self, x):
        return self.proj(x)


class DummyTupleLayer(nn.Module):
    def __init__(self, d=D):
        super().__init__()
        self.proj = nn.Linear(d, d, bias=False)
        nn.init.eye_(self.proj.weight)

    def forward(self, x):
        return (self.proj(x), None)


class DummyHsResidualLayer(nn.Module):
    def __init__(self, d=D):
        super().__init__()
        self.proj = nn.Linear(d, d, bias=False)
        nn.init.eye_(self.proj.weight)

    def forward(self, hs, residual):
        return (self.proj(hs), residual.clone())


# ── 1. SteeringLayer.forward() regression tests ──────────────────────────


def test_steering_layer_forward_tensor_decode():
    """SteeringLayer.forward() must invoke wrapped_layer and apply steering (no NameError)."""
    torch.manual_seed(0)
    layer_id = 901
    _INLINE_STATES.pop(layer_id, None)

    wrapped = DummyTensorLayer(D)
    sl = SteeringLayer(wrapped, layer_idx=layer_id, hidden_dim=D,
                       output_format="tensor", is_rank_zero=True,
                       max_batch=4, max_interventions=4)

    d = torch.randn(D)
    d_hat = d / d.norm()
    sl.steer_directions[0, 0] = d_hat
    sl.steer_strengths[0, 0] = 3.5
    sl.steer_type_id[0, 0] = TYPE_PIN
    sl.steer_enabled[0] = True
    sl._is_decode_step = True

    h = torch.randn(2, D)
    out = sl(h.clone())
    assert out.shape == h.shape
    assert torch.allclose((out[0] @ d_hat), torch.tensor(3.5), atol=1e-5)
    assert torch.allclose(out[1], h[1], atol=1e-6)


def test_steering_layer_forward_tuple_and_hs_residual():
    """SteeringLayer.forward() works for tuple and hs_residual output formats."""
    torch.manual_seed(1)
    d_hat = torch.zeros(D)
    d_hat[0] = 1.0

    # tuple format
    lid_t = 902
    _INLINE_STATES.pop(lid_t, None)
    sl_t = SteeringLayer(DummyTupleLayer(D), layer_idx=lid_t, hidden_dim=D,
                         output_format="tuple", is_rank_zero=True, max_batch=4)
    sl_t.steer_directions[0, 0] = d_hat
    sl_t.steer_strengths[0, 0] = 4.0
    sl_t.steer_type_id[0, 0] = TYPE_STEER
    sl_t._is_decode_step = True

    h = torch.zeros(1, D)
    out_t = sl_t(h.clone())
    assert isinstance(out_t, tuple) and len(out_t) == 2
    assert torch.allclose(out_t[0][0, 0], torch.tensor(4.0), atol=1e-5)

    # hs_residual format
    lid_r = 903
    _INLINE_STATES.pop(lid_r, None)
    sl_r = SteeringLayer(DummyHsResidualLayer(D), layer_idx=lid_r, hidden_dim=D,
                         output_format="hs_residual", is_rank_zero=True, max_batch=4)
    sl_r.steer_directions[0, 0] = d_hat
    sl_r.steer_strengths[0, 0] = 2.5
    sl_r.steer_type_id[0, 0] = TYPE_PIN
    sl_r._is_decode_step = True

    hs = torch.ones(1, D)
    res = torch.zeros(1, D)
    out_hs, out_res = sl_r(hs, res)
    assert torch.allclose(out_hs, hs, atol=1e-6)
    assert torch.allclose(out_res[0, 0], torch.tensor(2.5), atol=1e-5)


def test_steering_layer_forward_prefill_no_req_ids():
    """Prefill forward with empty req_ids returns output cleanly."""
    lid = 904
    _INLINE_STATES.pop(lid, None)
    sl = SteeringLayer(DummyTensorLayer(D), layer_idx=lid, hidden_dim=D,
                       output_format="tensor", is_rank_zero=True, max_batch=4)
    sl._is_decode_step = False
    sl._prefill_req_ids = []
    h = torch.randn(3, D)
    out = sl(h.clone())
    assert torch.allclose(out, h, atol=1e-6)


# ── 2. Full 6-mode parity across all execution paths ─────────────────────


@pytest.mark.parametrize("mode,tid,strength", [
    ("steer", TYPE_STEER, 2.5),
    ("suppress", TYPE_SUPPRESS, 0.7),
    ("suppress", TYPE_SUPPRESS, 1.0),
    ("floor", TYPE_FLOOR, 4.0),
    ("ceil", TYPE_CEIL, -1.5),
    ("amplify", TYPE_AMPLIFY, 2.5),
    ("pin", TYPE_PIN, 3.0),
])
def test_all_six_modes_parity_across_paths(mode, tid, strength, tmp_path):
    """_steer_op, _steer_op_batch, _steer_slice_inplace, SteeringLayer, and
    __class__-swap inline path all agree on all 6 modes."""
    assert _TYPE_MAP[mode] == tid

    torch.manual_seed(17)
    h0 = torch.randn(D, dtype=torch.float32)
    d = torch.randn(D, dtype=torch.float32)
    d_hat = d / d.norm()

    # 1. _steer_op
    ref = _steer_op(h0.clone(), d_hat, strength, mode)

    # Check exact analytical projection property
    proj_before = torch.dot(h0, d_hat)
    proj_after = torch.dot(ref, d_hat)
    if mode == "steer":
        assert torch.allclose(proj_after, proj_before + strength, atol=1e-5)
    elif mode == "suppress":
        assert torch.allclose(proj_after, (1.0 - strength) * proj_before, atol=1e-5)
    elif mode == "floor":
        assert proj_after >= strength - 1e-5
    elif mode == "ceil":
        assert proj_after <= strength + 1e-5
    elif mode == "amplify":
        assert torch.allclose(proj_after, strength * proj_before, atol=1e-5)
    elif mode == "pin":
        assert torch.allclose(proj_after, torch.tensor(strength), atol=1e-5)

    # Check orthogonal component is strictly preserved
    orth_before = h0 - proj_before * d_hat
    orth_after = ref - proj_after * d_hat
    assert torch.allclose(orth_before, orth_after, atol=1e-5)

    # 2. _steer_op_batch
    out_batch = _steer_op_batch(h0.unsqueeze(0).clone(), d_hat, strength, mode)[0]
    assert torch.allclose(out_batch, ref, atol=1e-5)

    # 3. _steer_slice_inplace
    h_slice = h0.unsqueeze(0).clone()
    _steer_slice_inplace(h_slice, 0, 1, d_hat, strength, mode)
    assert torch.allclose(h_slice[0], ref, atol=1e-5)

    # 4. SteeringLayer._steer_branchless
    sl = SteeringLayer(DummyTensorLayer(D), layer_idx=910, hidden_dim=D,
                       output_format="tensor", is_rank_zero=True,
                       max_batch=4, max_interventions=4)
    sl.steer_directions[0, 0] = d_hat
    sl.steer_strengths[0, 0] = strength
    sl.steer_type_id[0, 0] = tid
    out_sl = sl._steer_branchless(h0.unsqueeze(0).clone())[0]
    assert torch.allclose(out_sl, ref, atol=1e-5)

    # 5. Active __class__-swap inline path
    layer_id = 920
    _INLINE_STATES.pop(layer_id, None)
    layer = DummyTensorLayer(D)
    _install_classswap_steering(layer, layer_idx=layer_id, hidden_dim=D,
                                output_format="tensor", is_rank_zero=True,
                                max_batch=4, max_interventions=4)
    state = _INLINE_STATES[layer_id]

    cfg_path = tmp_path / "req-1.json"
    cfg_path.write_text(json.dumps({
        "renorm": False,
        "current": [{
            "layer": layer_id,
            "type": mode,
            "strength": strength,
            "direction": d.tolist(),  # intentionally unnormalized!
        }],
    }))
    try:
        with patch.object(steering_mod, "SHM_STEERING", tmp_path):
            steering_mod._batch_state = {
                "req_ids": ["req-1"],
                "num_tokens": {"req-1": 1},
                "capture_enabled": False,
            }
            _sync_inline_buffers(state, ["req-1"], {"req-1": 1})
            out_inline = layer(h0.unsqueeze(0).clone())[0]
        assert torch.allclose(out_inline, ref, atol=1e-5)
    finally:
        _INLINE_STATES.pop(layer_id, None)


# ── 3. Non-unit direction normalization tests ────────────────────────────


def test_non_unit_direction_normalization():
    """Passing a scaled non-unit direction (e.g. ||d|| = 5.0) must still satisfy
    exact unit-direction projection inequalities h' · d_hat >= tau / <= tau / == tau."""
    torch.manual_seed(99)
    h = torch.randn(D)
    d_unit = torch.randn(D)
    d_unit = d_unit / d_unit.norm()
    d_scaled = 5.0 * d_unit  # ||d|| = 5

    # Floor
    h_floor = _steer_op(h.clone(), d_scaled, 3.0, "floor")
    assert torch.dot(h_floor, d_unit) >= 3.0 - 1e-5

    # Ceil
    h_ceil = _steer_op(h.clone(), d_scaled, -2.0, "ceil")
    assert torch.dot(h_ceil, d_unit) <= -2.0 + 1e-5

    # Pin
    h_pin = _steer_op(h.clone(), d_scaled, 1.75, "pin")
    assert torch.allclose(torch.dot(h_pin, d_unit), torch.tensor(1.75), atol=1e-5)

    # Suppress with s=1.0 should completely zero the projection
    h_sup = _steer_op(h.clone(), d_scaled, 1.0, "suppress")
    assert torch.allclose(torch.dot(h_sup, d_unit), torch.tensor(0.0), atol=1e-5)

    # Slice inplace with non-unit direction matches _steer_op
    hs = h.unsqueeze(0).clone()
    _steer_slice_inplace(hs, 0, 1, d_scaled, 3.0, "floor")
    assert torch.allclose(hs[0], h_floor, atol=1e-5)


# ── 4. Spherical-cap projection (floor/ceil/pin + renorm=True) ───────────


def test_project_halfspace_sphere_preserves_bound_and_norm():
    """Exact spherical-cap projection satisfies BOTH bound AND ||h'|| == ||h||."""
    torch.manual_seed(7)
    h = torch.randn(8, D)
    R = h.norm(dim=-1)  # ~8.0
    d = torch.randn(D) * 3.0  # intentionally unnormalized
    d_hat = d / d.norm()

    # Feasible floor: tau = 0.6 * R_min
    tau_floor = 0.6 * R.min().item()
    h_floor = project_halfspace_sphere(h, d, tau_floor, mode="floor")
    assert torch.allclose(h_floor.norm(dim=-1), R, atol=1e-4)
    assert ((h_floor @ d_hat) >= tau_floor - 1e-4).all()

    # Feasible ceil: tau = -0.5 * R_min
    tau_ceil = -0.5 * R.min().item()
    h_ceil = project_halfspace_sphere(h, d, tau_ceil, mode="ceil")
    assert torch.allclose(h_ceil.norm(dim=-1), R, atol=1e-4)
    assert ((h_ceil @ d_hat) <= tau_ceil + 1e-4).all()

    # Feasible pin: tau = 0.4 * R_min
    tau_pin = 0.4 * R.min().item()
    h_pin = project_halfspace_sphere(h, d, tau_pin, mode="pin")
    assert torch.allclose(h_pin.norm(dim=-1), R, atol=1e-4)
    assert torch.allclose(h_pin @ d_hat, torch.full((8,), tau_pin), atol=1e-4)

    # Verify naive sequential floor + renorm WOULD have failed on an active case
    h_single = torch.zeros(D)
    h_single[1] = 10.0  # ||h|| = 10, <h, e0> = 0
    e0 = torch.zeros(D)
    e0[0] = 1.0
    tau = 6.0  # feasible since 6 <= 10
    naive = _steer_op(h_single.clone(), e0, tau, "floor")
    naive = naive * (10.0 / naive.norm())
    assert torch.dot(naive, e0).item() < tau - 0.5  # naive violates floor!

    exact = project_halfspace_sphere(h_single, e0, tau, mode="floor")
    assert abs(exact.norm().item() - 10.0) < 1e-5
    assert abs(torch.dot(exact, e0).item() - 6.0) < 1e-5
    assert abs(exact[1].item() - 8.0) < 1e-5  # 6^2 + 8^2 = 10^2


# ── 5. Stacked non-orthogonal constraints + Dykstra + renorm=True ────────


def test_dykstra_stacked_non_orthogonal_constraints_with_renorm(tmp_path):
    """Stacked non-orthogonal floors + ceil with renorm=True simultaneously
    satisfy ALL half-space bounds AND ||h'|| == ||h_0||."""
    torch.manual_seed(42)
    h0 = torch.randn(D)
    h0 = h0 * (10.0 / h0.norm())  # exact radius R = 10.0

    # Construct two non-orthogonal unit directions at 120 degrees (<d1, d2> = -0.5)
    e1 = torch.zeros(D)
    e1[0] = 1.0
    e2 = torch.zeros(D)
    e2[0] = -0.5
    e2[1] = (3.0 ** 0.5) / 2.0
    e3 = torch.zeros(D)
    e3[1] = 0.5
    e3[2] = (3.0 ** 0.5) / 2.0

    # Feasible polytope ∩ S_10:
    #   <x, e1> >= 3.0, <x, e2> >= 3.0, <x, e3> <= 1.0
    dirs = [e1, e2, e3]
    taus = [3.0, 3.0, 1.0]
    modes = ["floor", "floor", "ceil"]

    # Without renorm: exact polytope projection
    x_poly = project_polytope_dykstra(h0, dirs, taus, modes=modes, target_norm=None)
    assert torch.dot(x_poly, e1) >= 3.0 - 1e-4
    assert torch.dot(x_poly, e2) >= 3.0 - 1e-4
    assert torch.dot(x_poly, e3) <= 1.0 + 1e-4

    # With renorm (target_norm = 10.0): ALL bounds AND norm == 10.0 hold!
    x_sph = project_polytope_dykstra(h0, dirs, taus, modes=modes, target_norm=10.0)
    assert abs(x_sph.norm().item() - 10.0) < 1e-4
    assert torch.dot(x_sph, e1) >= 3.0 - 1e-4
    assert torch.dot(x_sph, e2) >= 3.0 - 1e-4
    assert torch.dot(x_sph, e3) <= 1.0 + 1e-4

    # Verify end-to-end through the active __class__-swap inline decode path
    layer_id = 930
    _INLINE_STATES.pop(layer_id, None)
    layer = DummyTensorLayer(D)
    _install_classswap_steering(layer, layer_idx=layer_id, hidden_dim=D,
                                output_format="tensor", is_rank_zero=True,
                                max_batch=4, max_interventions=4)
    state = _INLINE_STATES[layer_id]

    cfg_path = tmp_path / "req-multi.json"
    cfg_path.write_text(json.dumps({
        "renorm": True,
        "current": [
            {"layer": layer_id, "type": "floor", "strength": 3.0, "direction": (2.0 * e1).tolist()},
            {"layer": layer_id, "type": "floor", "strength": 3.0, "direction": (3.0 * e2).tolist()},
            {"layer": layer_id, "type": "ceil", "strength": 1.0, "direction": (0.5 * e3).tolist()},
        ],
    }))
    try:
        with patch.object(steering_mod, "SHM_STEERING", tmp_path):
            steering_mod._batch_state = {
                "req_ids": ["req-multi"],
                "num_tokens": {"req-multi": 1},
                "capture_enabled": False,
            }
            _sync_inline_buffers(state, ["req-multi"], {"req-multi": 1})
            out = layer(h0.unsqueeze(0).clone())[0]
        assert abs(out.norm().item() - 10.0) < 1e-4
        assert torch.dot(out, e1) >= 3.0 - 1e-4
        assert torch.dot(out, e2) >= 3.0 - 1e-4
        assert torch.dot(out, e3) <= 1.0 + 1e-4
    finally:
        _INLINE_STATES.pop(layer_id, None)
