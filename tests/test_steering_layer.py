#!/usr/bin/env python3
"""Unit tests: verify SteeringLayer branchless ops match reference _steer_op."""

import torch
import numpy as np

from prism.steering import (
    _steer_op, _steer_op_batch, SteeringLayer,
    TYPE_NONE, TYPE_STEER, TYPE_FLOOR,
    TYPE_CEIL, _TYPE_MAP,
)

RTOL = 1e-5
ATOL = 1e-6
D = 64  # small hidden dim for testing


def make_steering_layer(D=D, max_batch=8, max_interventions=4, max_probes=32):
    """Create a SteeringLayer wrapping an identity module."""
    identity = torch.nn.Identity()
    sl = SteeringLayer(
        wrapped_layer=identity,
        layer_idx=0,
        hidden_dim=D,
        output_format="tensor",
        is_rank_zero=True,
        max_batch=max_batch,
        max_interventions=max_interventions,
        max_probes=max_probes,
    )
    return sl


def test_single_intervention(itype_str, itype_id, strength, D=D):
    """Test one intervention type: branchless vs reference."""
    torch.manual_seed(42)
    h = torch.randn(1, D, dtype=torch.float32)
    direction = torch.randn(D, dtype=torch.float32)
    direction = direction / direction.norm()  # normalize

    # Reference: _steer_op on single vector
    h_ref = _steer_op(h[0].clone(), direction, strength, itype_str)

    # Branchless: configure SteeringLayer
    sl = make_steering_layer(D=D, max_batch=1, max_interventions=1)
    sl.steer_directions[0, 0] = direction
    sl.steer_strengths[0, 0] = strength
    sl.steer_type_id[0, 0] = itype_id
    sl.steer_enabled[0] = True
    sl.renorm_enabled[0] = False

    h_branchless = sl._steer_branchless(h.clone())

    if not torch.allclose(h_ref, h_branchless[0], rtol=RTOL, atol=ATOL):
        max_diff = (h_ref - h_branchless[0]).abs().max().item()
        print(f"  FAIL {itype_str}@{strength}: max_diff={max_diff:.2e}")
        return False
    print(f"  PASS {itype_str}@{strength}")
    return True


def test_none_is_noop():
    """Type NONE should produce no change."""
    torch.manual_seed(42)
    h = torch.randn(4, D, dtype=torch.float32)
    sl = make_steering_layer(D=D, max_batch=4)
    # All type_id=0 (none) by default
    h_out = sl._steer_branchless(h.clone())
    if not torch.allclose(h, h_out, rtol=RTOL, atol=ATOL):
        print(f"  FAIL none-is-noop: max_diff={(h - h_out).abs().max():.2e}")
        return False
    print(f"  PASS none-is-noop")
    return True


def test_batch_consistency():
    """Branchless batch result matches per-element reference."""
    torch.manual_seed(123)
    B = 4
    h = torch.randn(B, D, dtype=torch.float32)

    types = ["steer", "floor", "ceil", "steer"]
    strengths = [5.0, 2.0, 3.0, -1.0]
    directions = [torch.randn(D).float() for _ in range(B)]
    for d in directions:
        d /= d.norm()

    # Reference: per-element
    h_ref = h.clone()
    for i in range(B):
        h_ref[i] = _steer_op(h_ref[i], directions[i], strengths[i], types[i])

    # Branchless
    sl = make_steering_layer(D=D, max_batch=B, max_interventions=1)
    for i in range(B):
        sl.steer_directions[i, 0] = directions[i]
        sl.steer_strengths[i, 0] = strengths[i]
        sl.steer_type_id[i, 0] = _TYPE_MAP[types[i]]
        sl.steer_enabled[i] = True

    h_out = sl._steer_branchless(h.clone())

    if not torch.allclose(h_ref, h_out, rtol=RTOL, atol=ATOL):
        max_diff = (h_ref - h_out).abs().max().item()
        print(f"  FAIL batch-consistency: max_diff={max_diff:.2e}")
        return False
    print(f"  PASS batch-consistency (4 different types in one batch)")
    return True


def test_multi_intervention():
    """Multiple simultaneous interventions on one request."""
    torch.manual_seed(456)
    h = torch.randn(1, D, dtype=torch.float32)

    d1 = torch.randn(D).float()
    d1 /= d1.norm()
    d2 = torch.randn(D).float()
    d2 /= d2.norm()

    # Reference: apply steer then floor sequentially
    h_ref = h[0].clone()
    h_ref = _steer_op(h_ref, d1, 10.0, "steer")
    h_ref = _steer_op(h_ref, d2, 3.0, "floor")

    # Branchless: 2 interventions
    sl = make_steering_layer(D=D, max_batch=1, max_interventions=4)
    # Intervention 0: steer@10
    sl.steer_directions[0, 0] = d1
    sl.steer_strengths[0, 0] = 10.0
    sl.steer_type_id[0, 0] = TYPE_STEER
    # Intervention 1: floor@3
    sl.steer_directions[0, 1] = d2
    sl.steer_strengths[0, 1] = 3.0
    sl.steer_type_id[0, 1] = TYPE_FLOOR
    # Interventions 2-3: none (default zeros)
    sl.steer_enabled[0] = True

    h_out = sl._steer_branchless(h.clone())

    if not torch.allclose(h_ref, h_out[0], rtol=RTOL, atol=ATOL):
        max_diff = (h_ref - h_out[0]).abs().max().item()
        print(f"  FAIL multi-intervention: max_diff={max_diff:.2e}")
        return False
    print(f"  PASS multi-intervention (steer@10 + floor@3)")
    return True


def test_renormalization():
    """Test branchless renormalization preserves norm."""
    torch.manual_seed(789)
    h = torch.randn(2, D, dtype=torch.float32)
    d = torch.randn(D).float()
    d /= d.norm()

    sl = make_steering_layer(D=D, max_batch=2, max_interventions=1)
    # Request 0: steer@20, renorm=True
    sl.steer_directions[0, 0] = d
    sl.steer_strengths[0, 0] = 20.0
    sl.steer_type_id[0, 0] = TYPE_STEER
    sl.steer_enabled[0] = True
    sl.renorm_enabled[0] = True
    # Request 1: steer@20, renorm=False
    sl.steer_directions[1, 0] = d
    sl.steer_strengths[1, 0] = 20.0
    sl.steer_type_id[1, 0] = TYPE_STEER
    sl.steer_enabled[1] = True
    sl.renorm_enabled[1] = False

    orig_norms = h.norm(dim=-1)
    h_steered = sl._steer_branchless(h.clone())

    # Apply renormalization (same logic as _decode_forward)
    new_norms = h_steered.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    renorm_mask = sl.renorm_enabled[:2].unsqueeze(1)
    scale = torch.where(renorm_mask, orig_norms.unsqueeze(1) / new_norms,
                        torch.ones_like(new_norms))
    h_final = h_steered * scale

    # Request 0: norm should be preserved
    norm_0 = h_final[0].norm().item()
    orig_0 = orig_norms[0].item()
    if abs(norm_0 - orig_0) > 1e-4:
        print(f"  FAIL renorm: request 0 norm {norm_0:.4f} != orig {orig_0:.4f}")
        return False

    # Request 1: norm should change (no renorm)
    norm_1 = h_final[1].norm().item()
    orig_1 = orig_norms[1].item()
    if abs(norm_1 - orig_1) < 1.0:  # steer@20 should change norm significantly
        print(f"  FAIL renorm: request 1 norm didn't change "
              f"({norm_1:.4f} vs {orig_1:.4f})")
        return False

    print(f"  PASS renormalization (req0: {orig_0:.2f}→{norm_0:.2f}, "
          f"req1: {orig_1:.2f}→{norm_1:.2f})")
    return True


def test_projection():
    """Test GPU probe projection matches CPU reference."""
    torch.manual_seed(321)
    n_probes = 10
    B = 3

    h = torch.randn(B, D, dtype=torch.float32)
    probe_dirs = torch.randn(n_probes, D, dtype=torch.float32)
    # Normalize
    probe_dirs = probe_dirs / probe_dirs.norm(dim=-1, keepdim=True)
    act_mean = torch.randn(D, dtype=torch.float32) * 0.1

    # Reference: CPU projection
    h_centered = h - act_mean.unsqueeze(0)
    ref_proj = (h_centered @ probe_dirs.t()).numpy()

    # GPU projection via SteeringLayer
    sl = make_steering_layer(D=D, max_batch=B, max_probes=32)
    sl.probe_directions[:n_probes] = probe_dirs
    sl.n_active_probes.fill_(n_probes)
    sl.activation_mean.copy_(act_mean)

    sl._project_decode(h)

    # Read from ring buffer
    for i in range(B):
        step = sl.proj_step[i].item()
        assert step == 1, f"Expected proj_step=1, got {step}"
        gpu_proj = sl.proj_ring[i, 0, :n_probes].numpy()
        if not np.allclose(ref_proj[i], gpu_proj, rtol=1e-5, atol=1e-6):
            max_diff = np.abs(ref_proj[i] - gpu_proj).max()
            print(f"  FAIL projection: request {i} max_diff={max_diff:.2e}")
            return False

    print(f"  PASS projection ({n_probes} probes, {B} requests)")
    return True


def test_padding_noop():
    """Padded batch positions (type_id=0) should not affect real positions."""
    torch.manual_seed(111)
    B_real = 2
    B_padded = 8

    h = torch.randn(B_padded, D, dtype=torch.float32)
    d = torch.randn(D).float()
    d /= d.norm()

    sl = make_steering_layer(D=D, max_batch=B_padded, max_interventions=1)
    # Only configure first 2 requests
    for i in range(B_real):
        sl.steer_directions[i, 0] = d
        sl.steer_strengths[i, 0] = 5.0
        sl.steer_type_id[i, 0] = TYPE_STEER
        sl.steer_enabled[i] = True
    # Positions 2-7: type_id=0 (none) — default

    h_out = sl._steer_branchless(h.clone())

    # Positions 0-1 should be steered
    for i in range(B_real):
        h_ref = _steer_op(h[i].clone(), d, 5.0, "steer")
        if not torch.allclose(h_ref, h_out[i], rtol=RTOL, atol=ATOL):
            print(f"  FAIL padding: steered position {i} wrong")
            return False

    # Positions 2-7 should be unchanged
    for i in range(B_real, B_padded):
        if not torch.allclose(h[i], h_out[i], rtol=RTOL, atol=ATOL):
            print(f"  FAIL padding: padded position {i} changed")
            return False

    print(f"  PASS padding-noop ({B_real} real + {B_padded-B_real} padded)")
    return True


def main():
    print("=== SteeringLayer Unit Tests ===\n")

    results = []

    # Test each intervention type
    print("Single intervention types:")
    for itype, tid in [
        ("steer", TYPE_STEER),
        ("floor", TYPE_FLOOR),
        ("ceil", TYPE_CEIL),
    ]:
        for strength in [0.5, 2.0, 10.0, -3.0]:
            results.append(test_single_intervention(itype, tid, strength))

    print()
    print("Structural tests:")
    results.append(test_none_is_noop())
    results.append(test_batch_consistency())
    results.append(test_multi_intervention())
    results.append(test_renormalization())
    results.append(test_projection())
    results.append(test_padding_noop())

    passed = sum(results)
    total = len(results)
    print(f"\n{'='*40}")
    print(f"Results: {passed}/{total} passed")
    if passed == total:
        print("ALL TESTS PASSED")
    else:
        print(f"FAILURES: {total - passed}")
        return 1
    return 0


if __name__ == "__main__":
    exit(main())
