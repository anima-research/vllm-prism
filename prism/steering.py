"""
Custom vLLM model with per-request steering and activation capture.

Inline steering: SteeringLayer wraps target decoder layers, with
apply_steering custom op as a piecewise CUDA graph splitting point.
Steering ops (steer/floor/ceil) run in-place during eager execution.
CUDA-graph-compatible, 55-90 tok/s.

Model-agnostic: works with any architecture by dynamically subclassing
the model class resolved from vLLM's ModelRegistry.

Communication:
  - /dev/shm/probe_server/steering/{id}.json — per-request steering (API → workers)
  - /dev/shm/probe_server/probes/{id}/       — captured activations (workers → API)
  - Batch manifest: in-memory, set by monkey-patched model runner

All TP ranks read the same /dev/shm/ files and apply the same modifications,
keeping residual streams consistent. Only rank 0 writes captures/projections.

Layer output formats handled:
  - (hidden_states, residual) — AfMoE-style: capture hs+residual, steer residual
  - (hidden_states,) or hidden_states — standard: capture and steer hidden_states directly

Usage:
  from prism.steering import register_steered_model, ensure_shm_dirs, write_probe_config

  ensure_shm_dirs()
  write_probe_config([40])
  register_steered_model("AfmoeForCausalLM")  # or any architecture name
"""

import json
import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist

# ═══════════════════════════════════════════════════════════════════════════════
# /dev/shm/ paths and helpers
# ═══════════════════════════════════════════════════════════════════════════════

SHM_ROOT = Path("/dev/shm/probe_server")
SHM_STEERING = SHM_ROOT / "steering"
SHM_PROBES = SHM_ROOT / "probes"
SHM_PROBE_CONFIG = SHM_ROOT / "probe_config.json"
SHM_PROBE_DIRECTIONS = SHM_ROOT / "probe_directions.npz"


def ensure_shm_dirs():
    for d in [SHM_ROOT, SHM_STEERING, SHM_PROBES]:
        d.mkdir(parents=True, exist_ok=True)


def write_steering_config(request_id: str, current,
                          ranges: Optional[list], renorm: bool = False):
    """Write steering config. Called by API server.

    current: single dict or list of dicts (multiple simultaneous interventions)
    ranges: list of range dicts for historical turns
    """
    # Normalize current to always be a list
    if current is None:
        current = []
    elif isinstance(current, dict):
        current = [current]
    config = {"current": current, "ranges": ranges or [], "renorm": renorm}
    (SHM_STEERING / f"{request_id}.json").write_text(json.dumps(config))


def cleanup_request(request_id: str):
    """Remove /dev/shm/ files for a completed request.

    Matches by prefix because vLLM may append suffixes to request IDs.
    """
    p = SHM_STEERING / f"{request_id}.json"
    p.unlink(missing_ok=True)
    for probe_dir in SHM_PROBES.glob(f"{request_id}*"):
        if probe_dir.is_dir():
            for f in probe_dir.iterdir():
                f.unlink(missing_ok=True)
            try:
                probe_dir.rmdir()
            except OSError:
                pass


def write_probe_config(hook_layers: list[int],
                       architectures: Optional[list[str]] = None,
                       probe_directions: Optional[dict] = None,
                       probe_layers: Optional[list[int]] = None):
    """Write probe config. Called by API server at startup.

    hook_layers: all layers to hook (e.g. [5,10,...,50])
    probe_layers: subset with actual probes (get steering splitting point).
      Layers in hook_layers but not probe_layers are capture-only.
    architectures: which architecture names to register hooks for
    probe_directions: dict of probe data to save as npz for GPU-mode workers
    """
    config = {"hook_layers": hook_layers, "steering_mode": _steering_mode}
    if probe_layers:
        config["probe_layers"] = probe_layers
    if architectures:
        config["architectures"] = architectures
    SHM_PROBE_CONFIG.write_text(json.dumps(config))
    if probe_directions is not None:
        np.savez(SHM_PROBE_DIRECTIONS, **probe_directions)


def collect_captures(request_id: str, layer: int,
                     sublayer: str = None) -> Optional[np.ndarray]:
    """Collect captured hidden states for a request. Called by API server.

    Args:
        request_id: encode request ID
        layer: layer index
        sublayer: None for combined (default), "hs" or "res" for sublayer mode.
                  "hs" = hidden_states = MLP/MoE delta.
                  "res" = residual = post-attention accumulated residual stream.

    Matches by prefix because vLLM may append suffixes to request IDs.
    Used by /v1/encode (raw activations).
    """
    probe_dir = SHM_PROBES / request_id
    if not probe_dir.exists():
        matches = list(SHM_PROBES.glob(f"{request_id}*"))
        if not matches:
            return None
        probe_dir = matches[0]

    if sublayer:
        # Sublayer mode: match layer{N}_{hs|res}_*.npy
        files = sorted(probe_dir.glob(f"layer{layer}_{sublayer}_*.npy"))
    else:
        # Combined mode: match layer{N}_*.npy but exclude hs/res files
        files = sorted(f for f in probe_dir.glob(f"layer{layer}_*.npy")
                       if "_hs_" not in f.name and "_res_" not in f.name)
    if not files:
        return None
    try:
        return np.concatenate([np.load(f) for f in files], axis=0)
    except ValueError:
        return None



def collect_projections(request_id: str) -> Optional[np.ndarray]:
    """Collect probe projections for a request (GPU mode). Called by API server.

    Returns (n_tokens, n_probes) array, or None.
    """
    probe_dir = SHM_PROBES / request_id
    if not probe_dir.exists():
        matches = list(SHM_PROBES.glob(f"{request_id}*"))
        if not matches:
            return None
        probe_dir = matches[0]

    files = sorted(probe_dir.glob("proj_*.npy"))
    if not files:
        return None
    return np.concatenate([np.load(f) for f in files], axis=0)


# ═══════════════════════════════════════════════════════════════════════════════
# Per-process batch state (set by monkey-patched model runner, read by custom ops)
# ═══════════════════════════════════════════════════════════════════════════════

# Fallback for non-vLLM contexts (e.g., transformers).  In vLLM workers the
# authoritative state lives on GPUModelRunner._probe_batch_state so that the
# patched _update_states and the forward hooks always share the *same* dict
# even if prism.steering is imported twice (entry-point plugin vs sys.path).
_batch_state = {
    "req_ids": [],
    "num_tokens": {},
}


def _get_batch_state():
    """Return the current batch state dict, preferring GPUModelRunner's copy."""
    try:
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner
        bs = getattr(GPUModelRunner, '_probe_batch_state', None)
        if bs is not None:
            return bs
    except ImportError:
        pass
    return _batch_state


def _has_capture_flag(rid):
    """Check if a request has capture enabled (encode request or .capture flag)."""
    if rid.startswith("enc-"):
        return True
    if (SHM_PROBES / f"{rid}.capture").exists():
        return True
    base = rid.rsplit("-", 1)[0] if "-" in rid else rid
    if base != rid and (SHM_PROBES / f"{base}.capture").exists():
        return True
    return False


def _read_steering_cached(request_id: str, cache: dict) -> Optional[dict]:
    """Read steering config from /dev/shm/ with mtime cache."""
    path = SHM_STEERING / f"{request_id}.json"
    if not path.exists():
        base_id = request_id.rsplit("-", 1)[0] if "-" in request_id else request_id
        path = SHM_STEERING / f"{base_id}.json"
    try:
        mtime = path.stat().st_mtime
        cached = cache.get(request_id)
        if cached and cached[1] == mtime:
            return cached[0]
        config = json.loads(path.read_text())
        cache[request_id] = (config, mtime)
        return config
    except (FileNotFoundError, json.JSONDecodeError):
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# Steering operations (used by SteeringLayer prefill)
# ═══════════════════════════════════════════════════════════════════════════════



def _normalize_direction(direction: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """L2-normalize non-zero steering direction(s) along the last dimension.

    Zero vectors (unused slots) remain zero so projection ops stay no-ops.
    """
    norm = direction.norm(dim=-1, keepdim=True)
    return torch.where(norm > eps, direction / norm.clamp(min=eps),
                       torch.zeros_like(direction))


def _find_orthogonal_unit(basis: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Find a unit vector in R^D orthogonal to rows of orthonormal basis (r, D)."""
    D = basis.shape[-1]
    device = basis.device
    dtype = basis.dtype
    for idx in range(min(D, basis.shape[0] + 1)):
        e = torch.zeros(D, device=device, dtype=dtype)
        e[idx] = 1.0
        if basis.shape[0] > 0:
            e = e - (basis @ e) @ basis
        n = e.norm()
        if n > eps:
            return e / n
    return torch.zeros(D, device=device, dtype=dtype)


def _orthonormal_basis(vectors: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Modified Gram-Schmidt orthonormal basis for rows of vectors (M, D)."""
    rows = []
    for k in range(vectors.shape[0]):
        v = vectors[k].clone()
        for q in rows:
            v = v - torch.dot(v, q) * q
        n = v.norm()
        if n > eps:
            rows.append(v / n)
    if not rows:
        return torch.zeros((0, vectors.shape[-1]),
                           device=vectors.device, dtype=vectors.dtype)
    return torch.stack(rows, dim=0)


def project_halfspace_sphere(
    h: torch.Tensor,
    direction: torch.Tensor,
    threshold: float | torch.Tensor,
    mode: str = "floor",
    target_norm: Optional[float | torch.Tensor] = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Exact Euclidean projection onto the intersection of a half-space (or hyperplane)
    and a sphere of radius ``target_norm`` (default ``||h||``).

    For a unit direction d_hat and radius R = target_norm:
      - mode="floor":  {x : ||x|| = R and <x, d_hat> >= threshold}
      - mode="ceil":   {x : ||x|| = R and <x, d_hat> <= threshold}
      - mode="pin":    {x : ||x|| = R and <x, d_hat> == threshold}

    Whenever feasible (|threshold| <= R for pin, threshold <= R for floor,
    threshold >= -R for ceil), the returned vector satisfies BOTH the half-space
    bound AND ||h'|| == R simultaneously while preserving the orthogonal
    direction h_perp / ||h_perp||.
    """
    was_1d = (h.ndim == 1)
    h_in = h.unsqueeze(0) if was_1d else h
    orig_dtype = h_in.dtype
    h_f = h_in.float()
    D = h_f.shape[-1]

    d = direction.to(device=h_f.device, dtype=torch.float32)
    if d.ndim == 1:
        d = d.unsqueeze(0)
    d_hat = _normalize_direction(d, eps=eps)

    if target_norm is None:
        R = h_f.norm(dim=-1, keepdim=True)
    elif torch.is_tensor(target_norm):
        R = target_norm.to(device=h_f.device, dtype=torch.float32)
        if R.ndim == 0:
            R = R.view(1, 1)
        elif R.ndim == 1:
            R = R.unsqueeze(-1)
    else:
        R = torch.full((h_f.shape[0], 1), float(target_norm),
                       device=h_f.device, dtype=torch.float32)

    tau = threshold
    if not torch.is_tensor(tau):
        tau = torch.full((h_f.shape[0], 1), float(tau),
                         device=h_f.device, dtype=torch.float32)
    else:
        tau = tau.to(device=h_f.device, dtype=torch.float32)
        if tau.ndim == 0:
            tau = tau.view(1, 1)
        elif tau.ndim == 1:
            tau = tau.unsqueeze(-1)

    if mode == "ceil":
        d_hat = -d_hat
        tau = -tau
    elif mode not in ("floor", "pin"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'floor', 'ceil', or 'pin'")

    d_norm = d_hat.norm(dim=-1, keepdim=True)
    h_norm = h_f.norm(dim=-1, keepdim=True).clamp(min=eps)
    h_sph = h_f * (R / h_norm)

    proj_sph = (h_sph * d_hat).sum(dim=-1, keepdim=True)
    tau_eff = torch.clamp(tau, min=-R, max=R)

    proj_h = (h_f * d_hat).sum(dim=-1, keepdim=True)
    h_perp = h_f - proj_h * d_hat
    perp_norm = h_perp.norm(dim=-1, keepdim=True)
    r_perp = torch.sqrt(torch.clamp(R * R - tau_eff * tau_eff, min=0.0))

    # Handle degenerate case where h is parallel to d_hat (h_perp == 0)
    u_perp = h_perp / perp_norm.clamp(min=eps)
    if (perp_norm <= eps).any() and (r_perp > eps).any() and D > 1:
        u_perp = u_perp.clone()
        for bi in range(h_f.shape[0]):
            if perp_norm[bi, 0] <= eps and r_perp[bi, 0] > eps:
                d_row = d_hat[bi if d_hat.shape[0] > 1 else 0]
                if d_row.norm() > eps:
                    u_perp[bi] = _find_orthogonal_unit(d_row.unsqueeze(0), eps=eps)

    h_cap = tau_eff * d_hat + r_perp * u_perp

    if mode == "pin":
        result = torch.where(d_norm > eps, h_cap, h_sph)
    else:
        already_ok = (proj_sph >= tau - 1e-6)
        result = torch.where((d_norm <= eps) | already_ok, h_sph, h_cap)

    result = result.to(orig_dtype)
    return result.squeeze(0) if was_1d else result


def project_polytope_dykstra(
    h: torch.Tensor,
    directions: torch.Tensor | list[torch.Tensor],
    thresholds: torch.Tensor | list[float],
    modes: Optional[list[str]] = None,
    target_norm: Optional[float | torch.Tensor] = None,
    max_iter: int = 64,
    tol: float = 1e-6,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Exact Dykstra projection onto an intersection of half-spaces/hyperplanes,
    optionally intersected with the sphere ``||x|| == target_norm``.

    Solves:
      - Without target_norm:
            argmin_x ||x - h||^2  s.t.  constraint_k(x) for all k
      - With target_norm = R:
            projects onto P ∩ B_R via Dykstra's algorithm, then lifts the
            component orthogonal to span(directions) so that BOTH every
            half-space/hyperplane constraint AND ||x|| == R hold simultaneously
            whenever P ∩ B_R is feasible.

    Args:
        h: Input activation tensor of shape (D,) or (B, D).
        directions: (M, D) tensor or list of M (D,) direction vectors.
        thresholds: (M,) tensor or list of M scalar thresholds.
        modes: Optional list of M mode strings in {"floor", "ceil", "pin"}.
            Defaults to all "floor".
        target_norm: Optional sphere radius R (float, 0-D, 1-D (B,), or (B, 1)).
        max_iter: Maximum Dykstra cycles.
        tol: Convergence tolerance on step change and constraint violation.
        eps: Numerical floor for norm divisions.
    """
    was_1d = (h.ndim == 1)
    h_in = h.unsqueeze(0) if was_1d else h
    orig_dtype = h_in.dtype
    x = h_in.float().clone()
    B, D = x.shape

    if isinstance(directions, (list, tuple)):
        if len(directions) == 0:
            if target_norm is not None:
                R = (target_norm.to(device=x.device, dtype=torch.float32)
                     if torch.is_tensor(target_norm)
                     else torch.full((B, 1), float(target_norm), device=x.device))
                if R.ndim == 1:
                    R = R.unsqueeze(-1)
                x = x * (R / x.norm(dim=-1, keepdim=True).clamp(min=eps))
            return x.to(orig_dtype).squeeze(0) if was_1d else x.to(orig_dtype)
        dirs_t = torch.stack([
            d.to(device=x.device, dtype=torch.float32)
            if torch.is_tensor(d) else torch.tensor(d, device=x.device, dtype=torch.float32)
            for d in directions
        ], dim=0)
    else:
        dirs_t = directions.to(device=x.device, dtype=torch.float32)

    if isinstance(thresholds, (list, tuple)):
        thresh_t = torch.tensor(thresholds, device=x.device, dtype=torch.float32)
    else:
        thresh_t = thresholds.to(device=x.device, dtype=torch.float32)

    M = dirs_t.shape[0]
    if modes is None:
        modes = ["floor"] * M

    # Filter out zero directions and normalize active constraints into (d_hat, tau, is_pin)
    active_dirs = []
    active_taus = []
    active_pins = []
    for k in range(M):
        n = dirs_t[k].norm()
        if n <= eps:
            continue
        d_hat = dirs_t[k] / n
        tau_k = thresh_t[k]
        mk = modes[k]
        if mk == "ceil":
            d_hat = -d_hat
            tau_k = -tau_k
            is_pin = False
        elif mk == "floor":
            is_pin = False
        elif mk == "pin":
            is_pin = True
        else:
            raise ValueError(f"Unsupported constraint mode {mk!r}")
        active_dirs.append(d_hat)
        active_taus.append(tau_k)
        active_pins.append(is_pin)

    R = None
    if target_norm is not None:
        if torch.is_tensor(target_norm):
            R = target_norm.to(device=x.device, dtype=torch.float32)
            if R.ndim == 0:
                R = R.view(1, 1).expand(B, 1)
            elif R.ndim == 1:
                R = R.unsqueeze(-1)
        else:
            R = torch.full((B, 1), float(target_norm),
                           device=x.device, dtype=torch.float32)

    M_act = len(active_dirs)
    if M_act == 0:
        if R is not None:
            x = x * (R / x.norm(dim=-1, keepdim=True).clamp(min=eps))
        return x.to(orig_dtype).squeeze(0) if was_1d else x.to(orig_dtype)

    # Single-constraint closed-form fast path when target_norm is requested
    if M_act == 1 and R is not None:
        res = project_halfspace_sphere(
            x, active_dirs[0], active_taus[0],
            mode="pin" if active_pins[0] else "floor",
            target_norm=R, eps=eps,
        )
        return res.to(orig_dtype).squeeze(0) if was_1d else res.to(orig_dtype)

    # Dykstra's alternating projection onto H_1 ∩ ... ∩ H_{M_act} (∩ B_R)
    p = [torch.zeros_like(x) for _ in range(M_act)]
    p_ball = torch.zeros_like(x) if R is not None else None

    for _ in range(max_iter):
        x_prev = x.clone()
        for k in range(M_act):
            d_k = active_dirs[k].unsqueeze(0)  # (1, D)
            tau_k = active_taus[k]
            y = x + p[k]
            proj = (y * d_k).sum(dim=-1, keepdim=True)
            if active_pins[k]:
                corr = proj - tau_k
            else:
                corr = torch.clamp(proj - tau_k, max=0.0)
            x_new = y - corr * d_k
            p[k] = y - x_new
            x = x_new

        if R is not None:
            y = x + p_ball
            y_norm = y.norm(dim=-1, keepdim=True).clamp(min=eps)
            x_new = y * torch.clamp(R / y_norm, max=1.0)
            p_ball = y - x_new
            x = x_new

        step_diff = (x - x_prev).abs().max().item()
        if step_diff <= tol:
            # Verify all half-space/hyperplane constraints are satisfied
            max_viol = 0.0
            for k in range(M_act):
                proj = (x * active_dirs[k].unsqueeze(0)).sum(dim=-1)
                if active_pins[k]:
                    viol = (proj - active_taus[k]).abs().max().item()
                else:
                    viol = torch.clamp(active_taus[k] - proj, min=0.0).max().item()
                if viol > max_viol:
                    max_viol = viol
            if max_viol <= tol:
                break

    # If target_norm is set and ||x|| < R, lift strictly within V^perp = span(d_k)^perp
    # so every constraint <x, d_k> stays invariant while ||x|| == R exactly.
    if R is not None:
        Q = _orthonormal_basis(torch.stack(active_dirs, dim=0), eps=1e-7)  # (r, D)
        r = Q.shape[0]
        x_V = (x @ Q.t()) @ Q  # (B, D)
        x_perp = x - x_V
        x_V_norm2 = (x_V * x_V).sum(dim=-1, keepdim=True)
        R2 = R * R
        feasible = (x_V_norm2 <= R2 + 1e-5) & (r < D)
        r_perp = torch.sqrt(torch.clamp(R2 - x_V_norm2, min=0.0))
        perp_norm = x_perp.norm(dim=-1, keepdim=True)
        u_perp = x_perp / perp_norm.clamp(min=eps)

        if (feasible & (perp_norm <= eps) & (r_perp > eps)).any():
            u_fallback = _find_orthogonal_unit(Q, eps=eps)
            u_perp = torch.where(
                feasible & (perp_norm <= eps) & (r_perp > eps),
                u_fallback.unsqueeze(0).expand_as(u_perp),
                u_perp,
            )

        x_lifted = x_V + r_perp * u_perp
        x_scaled = x * (R / x.norm(dim=-1, keepdim=True).clamp(min=eps))
        x = torch.where(feasible, x_lifted, x_scaled)

    result = x.to(orig_dtype)
    return result.squeeze(0) if was_1d else result


def _steer_op(h, direction, strength, itype):
    """Apply intervention to a single vector.

    Non-zero directions are L2-normalized before projection so threshold/gain
    modes satisfy exact unit-direction geometry.

    Types:
      steer:    h += strength * d_hat
      suppress: h -= strength * <h, d_hat> * d_hat
      floor:    h -= min(<h, d_hat> - strength, 0) * d_hat  (activation capping)
      ceil:     h -= max(<h, d_hat> - strength, 0) * d_hat  (inverse cap)
      amplify:  h += (strength - 1) * <h, d_hat> * d_hat
      pin:      h -= (<h, d_hat> - strength) * d_hat
    """
    d = _normalize_direction(direction)
    if itype == "steer":
        return h + strength * d
    elif itype == "suppress":
        proj = torch.dot(h, d)
        return h - (strength * proj) * d
    elif itype == "floor":
        proj = torch.dot(h, d)
        correction = torch.clamp(proj - strength, max=0.0)
        return h - correction * d
    elif itype == "ceil":
        proj = torch.dot(h, d)
        correction = torch.clamp(proj - strength, min=0.0)
        return h - correction * d
    elif itype == "amplify":
        proj = torch.dot(h, d)
        return h + ((strength - 1.0) * proj) * d
    elif itype == "pin":
        proj = torch.dot(h, d)
        return h - (proj - strength) * d
    return h


def _steer_op_batch(h_batch, direction, strength, itype):
    """Apply intervention to a batch of vectors. h_batch: (N, D)."""
    d = _normalize_direction(direction)
    if itype == "steer":
        return h_batch + strength * d.unsqueeze(0)
    elif itype == "suppress":
        proj = (h_batch @ d).unsqueeze(-1)
        return h_batch - (strength * proj) * d.unsqueeze(0)
    elif itype == "floor":
        proj = (h_batch @ d).unsqueeze(-1)
        correction = torch.clamp(proj - strength, max=0.0)
        return h_batch - correction * d.unsqueeze(0)
    elif itype == "ceil":
        proj = (h_batch @ d).unsqueeze(-1)
        correction = torch.clamp(proj - strength, min=0.0)
        return h_batch - correction * d.unsqueeze(0)
    elif itype == "amplify":
        proj = (h_batch @ d).unsqueeze(-1)
        return h_batch + ((strength - 1.0) * proj) * d.unsqueeze(0)
    elif itype == "pin":
        proj = (h_batch @ d).unsqueeze(-1)
        return h_batch - (proj - strength) * d.unsqueeze(0)
    return h_batch


def _renormalize(h_modified, original_norm):
    """Rescale to preserve original norm."""
    new_norm = torch.norm(h_modified, dim=-1, keepdim=True).clamp(min=1e-8)
    return h_modified * (original_norm / new_norm)


# ═══════════════════════════════════════════════════════════════════════════════
# GPU-native SteeringLayer (nn.Module, CUDA-graph-compatible decode path)
# ═══════════════════════════════════════════════════════════════════════════════

# Type encoding for branchless steering
TYPE_NONE = 0
TYPE_STEER = 1
TYPE_SUPPRESS = 2
TYPE_FLOOR = 3
TYPE_CEIL = 4
TYPE_AMPLIFY = 5
TYPE_PIN = 6

_TYPE_MAP = {
    "none": TYPE_NONE,
    "steer": TYPE_STEER,
    "suppress": TYPE_SUPPRESS,
    "floor": TYPE_FLOOR,
    "ceil": TYPE_CEIL,
    "amplify": TYPE_AMPLIFY,
    "pin": TYPE_PIN,
}

# Defaults — can be overridden per SteeringLayer
DEFAULT_MAX_BATCH = 256
DEFAULT_MAX_INTERVENTIONS = 4
DEFAULT_FLUSH_INTERVAL = 64
DEFAULT_MAX_PROBES = 512


# Register a custom op as a graph splitting point in torch.compile.
# This prevents dynamo from tracing into SteeringLayer's buffer slicing.
# The op runs in eager mode; CUDA graphs capture it via piecewise splitting.
@torch.library.custom_op("probe_server::apply_steering", mutates_args=("h",))
def _apply_steering_op(h: torch.Tensor, capture_hs: torch.Tensor,
                       layer_id: int = 0) -> None:
    """In-place steering op. Modifies h directly, returns nothing.

    Runs in eager mode (splitting point in piecewise CUDA graphs).
    Because return is None, the piecewise infrastructure doesn't need
    to track output tensors across graph segments. The original tensor
    flows through the graph — with steered values written in-place.

    capture_hs: for hs_residual format, this is the hidden_states tensor.
      Captures use hs + h (= hs + residual) for the full representation.
      For other formats, this equals h (so capture = h, as before).
    layer_id: which layer this op is for (routes to correct InlineState).
      Side-effect-only ops can have int args in piecewise CUDA graphs.
    """
    # Guard: skip if tensor has no storage (meta tensors during model analysis)
    if not h.is_cuda and not h.is_cpu:
        return
    state = _INLINE_STATES.get(layer_id)
    if state is not None:
        _inline_steer_inplace(h, capture_hs, state)


def _inline_steer_inplace(h: torch.Tensor, capture_hs: torch.Tensor,
                          state) -> None:
    """Apply steer/floor/ceil in-place. Called from custom op.

    Two paths:
      Decode (B ≤ MAX_BATCH): reads from pre-filled InlineState buffers.
      Prefill (B > MAX_BATCH or any request with >1 token): reads steering
        ranges directly from /dev/shm and applies per-position steering.
        This supports KV-faithful reconstruction of steered conversation history.

    Capture always runs first (encode requests need activation extraction).
    For hs_residual format, capture_hs is the hidden_states tensor and
    capture uses hs + h (full representation). For other formats,
    capture_hs is h itself (no change from before).
    """
    batch_state = _get_batch_state()

    # Capture for reprobe (rank 0 only, encode requests).
    # Split by request so batched encode requests each get their own capture.
    # For hs_residual: capture hs + residual (full representation).
    #   If capture_sublayers=True, store (attn, mlp) tuple instead of sum.
    # For other formats: capture_hs == h, so capture_hs + h = 2*h — use h directly.
    if state.is_rank_zero:
        if batch_state.get("capture_enabled"):
            rids = batch_state.get("req_ids", [])
            num_tok = batch_state.get("num_tokens", {})
            use_hs = getattr(state, 'capture_add_hs', False)
            sublayers = getattr(state, 'capture_sublayers', False)
            offset = 0
            for rid in rids:
                nt = num_tok.get(rid, 0)
                if nt > 0 and (rid.startswith("enc-") or _has_capture_flag(rid)):
                    if state._gpu_captures is None:
                        state._gpu_captures = {}
                    if use_hs:
                        hs_slice = capture_hs[offset:offset+nt]
                        h_slice = h[offset:offset+nt]
                        if sublayers:
                            # Store (hidden_states, residual) separately.
                            # In hs_residual format after layer(positions, hs, res):
                            #   capture_hs = hidden_states = MLP/MoE delta
                            #   h          = residual      = post-attn accumulated residual
                            # full layer output = hidden_states + residual
                            state._gpu_captures[rid] = (
                                hs_slice.clone().detach(),
                                h_slice.clone().detach(),
                            )
                        else:
                            state._gpu_captures[rid] = (
                                hs_slice + h_slice
                            ).clone().detach()
                    else:
                        state._gpu_captures[rid] = (
                            h[offset:offset+nt].clone().detach())
                offset += nt

            # NOTE: capture-only layers use store_capture custom op
            # (not a splitting point) — captures go directly to their
            # own InlineState._gpu_captures during the forward pass.

    B = h.shape[0]
    MB = state.max_batch
    req_ids = batch_state.get("req_ids", [])
    num_tokens = batch_state.get("num_tokens", {})

    # Detect prefill (any request with >1 tokens)
    is_prefill = any(num_tokens.get(rid, 0) > 1 for rid in req_ids)

    if is_prefill:
        # Prefill: apply per-position steering from ranges.
        # Reads configs directly from /dev/shm — handles arbitrary
        # sequence lengths and overlapping ranges naturally.
        chunk_offsets = batch_state.get("chunk_offsets", {})
        _apply_prefill_steering_inplace(h, state, req_ids, num_tokens,
                                        chunk_offsets)
    elif B <= MB:
        # Decode: use pre-filled buffers (fast path)
        # All ops in the default branch are branchless (no Python conditionals
        # that read GPU tensors) so this path is safe during CUDA graph capture.
        MI = state.max_interventions
        renorm_mask = state.renorm[:B]

        # Save original norms before any steering (for renorm).
        # Always computed — branchless. When renorm is off, scale=1.0 → no-op.
        orig_norms = h.norm(dim=-1, keepdim=True)

        capturing = h.is_cuda and torch.cuda.is_current_stream_capturing()
        exact_specs = getattr(state, '_exact_specs', None)

        if hasattr(state, 'interv_types') and not (not capturing and exact_specs):
            # Unified branchless 6-mode decode loop (exact parity with SteeringLayer)
            h_f = h.float()
            for j in range(MI):
                d = _normalize_direction(state.interv_dirs[:B, j].float())  # (B, D)
                s = state.interv_strengths[:B, j].float()                   # (B,)
                t = state.interv_types[:B, j]                               # (B,)

                proj = (h_f * d).sum(dim=-1)
                diff = proj - s
                zeros = torch.zeros_like(s)
                corrections = torch.stack([
                    zeros,                              # 0: none
                    -s,                                 # 1: steer
                    s * proj,                           # 2: suppress
                    torch.clamp(diff, max=0.0),         # 3: floor
                    torch.clamp(diff, min=0.0),         # 4: ceil
                    -(s - 1.0) * proj,                  # 5: amplify
                    diff,                               # 6: pin
                ], dim=-1)  # (B, 7)
                c = corrections.gather(1, t.unsqueeze(1)).squeeze(1)
                h_f = h_f - c.unsqueeze(1) * d

            new_norms = h_f.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            scale = torch.where(renorm_mask, orig_norms.float() / new_norms,
                                torch.ones_like(new_norms))
            h.copy_((h_f * scale).to(h.dtype))
        elif not capturing and exact_specs:
            # Per-request exact path when spherical-cap / Dykstra polytope
            # projection is needed (e.g. stacked floor/ceil/pin or renorm+constraint).
            h_f = h.float()
            for i in range(B):
                spec = exact_specs[i] if i < len(exact_specs) else None
                if not spec:
                    continue
                row = h_f[i]
                orig_r = orig_norms[i, 0]
                use_renorm = bool(renorm_mask[i, 0].item())
                constraints_dirs = []
                constraints_taus = []
                constraints_modes = []
                for itype, d_vec, strength in spec:
                    if itype in ("floor", "ceil", "pin"):
                        constraints_dirs.append(d_vec)
                        constraints_taus.append(strength)
                        constraints_modes.append(itype)
                    else:
                        row = _steer_op(row, d_vec, strength, itype)
                if constraints_dirs:
                    row = project_polytope_dykstra(
                        row, constraints_dirs, constraints_taus,
                        modes=constraints_modes,
                        target_norm=orig_r if use_renorm else None,
                    )
                elif use_renorm:
                    row = _renormalize(row.unsqueeze(0), orig_r.view(1, 1)).squeeze(0)
                h_f[i] = row
            h.copy_(h_f.to(h.dtype))
        else:
            # Fallback for manually constructed legacy InlineState without interv_types
            h.add_(state.steer_scale[:B] * state.steer_dir[:B])
            for j in range(MI):
                f_dir = _normalize_direction(state.floor_dirs[:B, j])
                f_thresh = state.floor_threshs[:B, j]
                proj_f = (h * f_dir).sum(-1, keepdim=True)
                h.add_(-torch.clamp(proj_f - f_thresh, max=0.0) * f_dir)
            for j in range(MI):
                c_dir = _normalize_direction(state.ceil_dirs[:B, j])
                c_thresh = state.ceil_threshs[:B, j]
                proj_c = (h * c_dir).sum(-1, keepdim=True)
                h.add_(-torch.clamp(proj_c - c_thresh, min=0.0) * c_dir)
            new_norms = h.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            scale = torch.where(renorm_mask, orig_norms / new_norms,
                                torch.ones_like(new_norms))
            h.mul_(scale)
    # else: B > MB and decode — profiling batch, skip steering


def _apply_prefill_steering_inplace(h: torch.Tensor, state,
                                     req_ids: list, num_tokens: dict,
                                     chunk_offsets: dict = None):
    """Apply position-aware steering from ranges during prefill.

    For each request, reads the steering config from /dev/shm and applies
    range-based interventions in-place. Supports steer/floor/ceil per range.
    Overlapping ranges stack correctly (sequential in-place application).

    chunk_offsets: per-request offset (tokens already processed in prior
    chunks). Required for correct range steering during chunked prefill
    on MLA models (Kimi/Cogito) where vLLM splits prefill into 2048-token
    chunks. When None or missing, defaults to 0 (single-chunk prefill).
    """
    if chunk_offsets is None:
        chunk_offsets = {}
    device = h.device
    dtype = h.dtype
    layer_idx = state.layer_idx
    offset = 0

    for rid in req_ids:
        slen = num_tokens.get(rid, 0)
        if slen <= 0:
            offset += slen
            continue

        config = _read_steering_cached(rid, state._steering_cache)
        if config is None:
            offset += slen
            continue

        # Apply current interventions to all tokens (for single-token
        # decode within a mixed batch, or uniform steering in prefill)
        renorm = config.get("renorm", False)

        if slen == 1:
            current_list = config.get("current", [])
            if isinstance(current_list, dict):
                current_list = [current_list]
            orig_norm = h[offset].norm().unsqueeze(0) if renorm else None
            exact_proj = config.get("exact_projection", False)
            c_dirs, c_taus, c_modes = [], [], []
            modified = False
            for interv in current_list:
                if interv.get("layer") != layer_idx:
                    continue
                direction = interv.get("direction")
                if direction is None:
                    continue
                d = torch.tensor(direction, device=device, dtype=torch.float32)
                itype = interv.get("type", "steer")
                strength = float(interv.get("strength", 1.0))
                if itype in ("floor", "ceil", "pin") and (renorm or exact_proj):
                    c_dirs.append(d)
                    c_taus.append(strength)
                    c_modes.append(itype)
                else:
                    _steer_slice_inplace(
                        h, offset, offset + 1, d, strength, itype)
                modified = True
            if c_dirs:
                proj_vec = project_polytope_dykstra(
                    h[offset], c_dirs, c_taus,
                    modes=c_modes,
                    target_norm=orig_norm[0] if renorm else None,
                )
                h[offset].copy_(proj_vec.to(h.dtype))
            elif modified and renorm:
                new_norm = h[offset].norm().clamp(min=1e-8)
                h[offset].mul_(orig_norm / new_norm)
        else:
            # Apply range interventions (historical turn steering).
            # chunk_start = tokens already processed in prior chunks.
            # Ranges use absolute positions; translate to chunk-relative.
            chunk_start = chunk_offsets.get(rid, 0)
            for r in config.get("ranges", []):
                if r.get("layer") != layer_idx:
                    continue
                abs_start = r.get("start", 0)
                abs_end = r.get("end", chunk_start + slen)
                rs = offset + max(0, abs_start - chunk_start)
                re = offset + min(slen, abs_end - chunk_start)
                if rs >= re:
                    continue
                direction = r.get("direction")
                if direction is None:
                    continue
                d = torch.tensor(direction, device=device, dtype=torch.float32)
                itype = r.get("type", "steer")
                strength = float(r.get("strength", 1.0))
                if renorm and itype in ("floor", "ceil", "pin"):
                    orig_norms = h[rs:re].norm(dim=-1, keepdim=True)
                    proj_slice = project_halfspace_sphere(
                        h[rs:re], d, strength, mode=itype,
                        target_norm=orig_norms,
                    )
                    h[rs:re].copy_(proj_slice.to(h.dtype))
                else:
                    if renorm:
                        orig_norms = h[rs:re].norm(dim=-1, keepdim=True)
                    _steer_slice_inplace(h, rs, re, d, strength, itype)
                    if renorm:
                        new_norms = h[rs:re].norm(dim=-1, keepdim=True).clamp(min=1e-8)
                        h[rs:re].mul_(orig_norms / new_norms)

        offset += slen


def _steer_slice_inplace(h: torch.Tensor, start: int, end: int,
                          direction: torch.Tensor, strength: float,
                          itype: str):
    """Apply a single intervention to h[start:end] in-place.

    Supports all 6 modes (steer, suppress, floor, ceil, amplify, pin) and
    L2-normalizes non-zero directions prior to projection.
    """
    s = h[start:end]  # view — modifies h directly
    d_hat = _normalize_direction(direction.to(device=s.device, dtype=torch.float32))
    d = d_hat.unsqueeze(0)  # (1, D) for broadcasting
    s_f = s.float()

    if itype == "steer":
        s_f = s_f + strength * d
    elif itype == "suppress":
        proj = (s_f * d).sum(-1, keepdim=True)
        s_f = s_f - (strength * proj) * d
    elif itype == "floor":
        proj = (s_f * d).sum(-1, keepdim=True)
        # h -= clamp(proj - strength, max=0) * d → pushes proj UP toward threshold
        s_f = s_f - torch.clamp(proj - strength, max=0.0) * d
    elif itype == "ceil":
        proj = (s_f * d).sum(-1, keepdim=True)
        # h -= clamp(proj - strength, min=0) * d → pushes proj DOWN toward threshold
        s_f = s_f - torch.clamp(proj - strength, min=0.0) * d
    elif itype == "amplify":
        proj = (s_f * d).sum(-1, keepdim=True)
        s_f = s_f + ((strength - 1.0) * proj) * d
    elif itype == "pin":
        proj = (s_f * d).sum(-1, keepdim=True)
        s_f = s_f - (proj - strength) * d
    else:
        return

    s.copy_(s_f.to(s.dtype))


@_apply_steering_op.register_fake
def _apply_steering_fake(h: torch.Tensor, capture_hs: torch.Tensor,
                         layer_id: int = 0) -> None:
    """Fake impl — h is mutated in-place, nothing returned."""
    pass


# ── Capture-only custom op (NOT a splitting point) ─────────────────────
# This op stores hidden states for capture-only layers without creating
# a piecewise graph split. It claims mutates_args=("h",) so inductor
# preserves the call, but actually only reads h for capture purposes.
# NOT listed in compilation_config.splitting_ops, so the graph segment
# continues through it — zero performance overhead.
#
@torch.library.custom_op("probe_server::store_capture", mutates_args=())
def _store_capture_op(h: torch.Tensor, capture_hs: torch.Tensor,
                      layer_id: int = 0) -> torch.Tensor:
    """Store hidden states for capture-only layers. No graph split.

    Pure functional op: takes (h, capture_hs) and returns h unchanged.
    The caller assigns the return value back to the variable, which
    prevents inductor from dead-code-eliminating the call. No mutation
    means no extra SSA values at piecewise segment boundaries.

    During CUDA graph decode replay: runs but batch_state has no
    capture requests, so it's a fast no-op (dict check + return h).
    During encode prefill: runs in eager and stores captures.
    """
    # Guard: skip if tensor has no storage (meta tensors during model analysis)
    if not h.is_cuda and not h.is_cpu:
        return h
    batch_state = _get_batch_state()
    if not batch_state.get("capture_enabled"):
        return h

    state = _INLINE_STATES.get(layer_id)
    if state is None or not state.is_rank_zero:
        return h

    add_hs = getattr(state, 'capture_add_hs', False)
    rids = batch_state.get("req_ids", [])
    num_tok = batch_state.get("num_tokens", {})

    offset = 0
    sublayers = getattr(state, 'capture_sublayers', False)
    for rid in rids:
        nt = num_tok.get(rid, 0)
        if nt > 0 and (rid.startswith("enc-") or _has_capture_flag(rid)):
            if state._gpu_captures is None:
                state._gpu_captures = {}
            if add_hs:
                hs_slice = capture_hs[offset:offset+nt]
                h_slice = h[offset:offset+nt]
                if sublayers:
                    state._gpu_captures[rid] = (
                        hs_slice.clone().detach(),
                        h_slice.clone().detach(),
                    )
                else:
                    state._gpu_captures[rid] = (
                        hs_slice + h_slice
                    ).clone().detach()
            else:
                state._gpu_captures[rid] = (
                    h[offset:offset+nt].clone().detach())
        offset += nt

    return h


@_store_capture_op.register_fake
def _store_capture_fake(h: torch.Tensor, capture_hs: torch.Tensor,
                        layer_id: int = 0) -> torch.Tensor:
    """Fake impl — returns h itself so FX graph sees output == input.
    No new SSA value created, no extra cross-segment values."""
    return h


@torch.library.custom_op("probe_server::project_probes", mutates_args=())
def _project_probes_op(h: torch.Tensor, layer_id: int) -> torch.Tensor:
    """Custom op for activation capture. Runs in eager during prefill.

    During CUDA graph decode replay, this is a no-op (the graph replays
    the captured kernel sequence which just clones h).
    During compiled prefill (encode requests), this runs in eager and
    writes captured activations to /dev/shm/.

    Works with both SteeringLayer and InlineState registries.
    """
    if not h.is_cuda and not h.is_cpu:
        return h
    sl = _STEERING_LAYERS.get(layer_id)
    if sl is None:
        sl = _INLINE_STATES.get(layer_id)
    _project_probes_op._n = getattr(_project_probes_op, '_n', 0) + 1
    n = _project_probes_op._n
    if n <= 5 or (sl is not None and sl.is_rank_zero):
        batch_state = _get_batch_state()
        cap = batch_state.get("capture_enabled", False)
        if n <= 5 or cap:
            print(f"  [proj_op] #{n} sl={sl is not None} rank0="
                  f"{sl.is_rank_zero if sl else '?'} cap={cap} "
                  f"h={tuple(h.shape)}")
        if sl is not None and sl.is_rank_zero and cap:
            # Split by request so batched encode requests each get their own capture
            rids = batch_state.get("req_ids", [])
            num_tok = batch_state.get("num_tokens", {})
            offset = 0
            captured_rids = []
            for rid in rids:
                nt = num_tok.get(rid, 0)
                if nt > 0 and (rid.startswith("enc-") or _has_capture_flag(rid)):
                    if sl._gpu_captures is None:
                        sl._gpu_captures = {}
                    sl._gpu_captures[rid] = h[offset:offset+nt].clone().detach()
                    captured_rids.append(rid)
                offset += nt
            print(f"  [proj_op] stored _gpu_captures for {captured_rids} "
                  f"h={tuple(h.shape)}")
    return h.clone()  # custom ops must not alias input→output


@_project_probes_op.register_fake
def _project_probes_fake(h: torch.Tensor, layer_id: int) -> torch.Tensor:
    return torch.empty_like(h)


# Global registry mapping layer_id → SteeringLayer instance
_STEERING_LAYERS: dict[int, 'SteeringLayer'] = {}

# Global registry for inline steering state (layer_id → InlineState)
_INLINE_STATES: dict[int, 'InlineState'] = {}

class SteeringLayer(nn.Module):
    """GPU-native layer wrapper with branchless steering and probe projection.

    Replaces the target decoder layer in the model's layer list.
    Uses custom ops registered as splitting points in torch.compile,
    so dynamo doesn't trace the buffer slicing logic.
    CUDA graphs capture the ops via piecewise graph splitting.
    """

    def __init__(self, wrapped_layer: nn.Module, layer_idx: int,
                 hidden_dim: int, output_format: str, is_rank_zero: bool,
                 max_batch: int = DEFAULT_MAX_BATCH,
                 max_interventions: int = DEFAULT_MAX_INTERVENTIONS,
                 flush_interval: int = DEFAULT_FLUSH_INTERVAL,
                 max_probes: int = DEFAULT_MAX_PROBES):
        super().__init__()
        self.wrapped_layer = wrapped_layer
        self.layer_idx = layer_idx
        self.hidden_dim = hidden_dim
        self.output_format = output_format  # "hs_residual", "tuple", "tensor"
        self.is_rank_zero = is_rank_zero
        self.max_batch = max_batch
        self.max_interventions = max_interventions
        self.flush_interval = flush_interval
        self.max_probes = max_probes

        D = hidden_dim
        MB = max_batch
        MI = max_interventions
        MP = max_probes
        FI = flush_interval

        # --- Constant buffers (set once, stable for model lifetime) ---
        self.register_buffer('probe_directions',
            torch.zeros(MP, D, dtype=torch.float32))
        self.register_buffer('activation_mean',
            torch.zeros(D, dtype=torch.float32))
        self.register_buffer('n_active_probes',
            torch.zeros(1, dtype=torch.int32))

        # --- Per-batch steering config (updated via .copy_() between steps) ---
        # Shape: (MAX_BATCH, MAX_INTERVENTIONS, ...) for dynamo-friendly [:B, j] slicing
        self.register_buffer('steer_directions',
            torch.zeros(MB, MI, D, dtype=torch.float32))
        self.register_buffer('steer_strengths',
            torch.zeros(MB, MI, dtype=torch.float32))
        self.register_buffer('steer_type_id',
            torch.zeros(MB, MI, dtype=torch.int64))
        self.register_buffer('steer_enabled',
            torch.zeros(MB, dtype=torch.bool))
        self.register_buffer('renorm_enabled',
            torch.zeros(MB, dtype=torch.bool))

        # --- Probe projection ring buffer (rank 0 only) ---
        self.register_buffer('proj_ring',
            torch.zeros(MB, FI, MP, dtype=torch.float32))
        self.register_buffer('proj_step',
            torch.zeros(MB, dtype=torch.int64))

        # --- Python-side state (not in graph) ---
        # Default True so CUDA graph capture traces the decode path.
        # _sync_steering_buffers sets this to False for prefill batches.
        self._is_decode_step = True
        self._prefill_req_ids = []
        self._prefill_seq_lens = []
        self._steering_cache = {}
        self._prev_req_ids = set()
        # Fast path flag: False = projection only, True = steering + projection
        # Set by _sync_steering_buffers between steps. Python bool = compile constant.
        self._any_steering_active = False
        # GPU capture storage: {rid: tensor} or {rid: [tensor, ...]} for chunked prefill
        self._gpu_captures = None

        # Register in global registry for custom op dispatch
        _STEERING_LAYERS[layer_idx] = self

    def forward(self, *args, **kwargs):
        """Execute wrapped layer, then steer + project."""
        output = self.wrapped_layer(*args, **kwargs)

        if self._is_decode_step:
            return self._decode_forward(output)
        else:
            return self._prefill_forward(output)

    # ─── Decode path (CUDA-graph-compatible) ─────────────────────────────

    def _decode_forward(self, output):
        """Decode path: apply_steering custom op (steer + capture), or
        branchless SteeringLayer buffers when used standalone.

        Single splitting point per hooked layer. In-place steering via
        custom op — tensor data is steered during eager execution,
        original output flows through unchanged in the graph.
        """
        if self.layer_idx in _INLINE_STATES:
            if self.output_format == "hs_residual":
                hs, residual = output
                torch.ops.probe_server.apply_steering(residual, hs,
                                                       self.layer_idx)
            elif self.output_format == "tuple":
                torch.ops.probe_server.apply_steering(output[0], output[0],
                                                       self.layer_idx)
            else:
                torch.ops.probe_server.apply_steering(output, output,
                                                       self.layer_idx)
            return output

        # Standalone SteeringLayer path (no InlineState registered)
        if self.output_format == "hs_residual":
            hs, residual = output
            steered = self._do_steering(residual.float()).to(residual.dtype)
            return (hs, steered)
        elif self.output_format == "tuple":
            h = output[0]
            steered = self._do_steering(h.float()).to(h.dtype)
            return (steered,) + output[1:]
        else:
            return self._do_steering(output.float()).to(output.dtype)

    def _capture_hook(self, module, input, output):
        """Forward hook on wrapped_layer for prefill capture.

        Runs during eager prefill (encode requests) but NOT during
        CUDA graph replay (hooks are invisible to graphs). This is the
        capture mechanism for auto-reprobe and /v1/encode.
        """
        batch_state = _get_batch_state()
        _cap_en = batch_state.get("capture_enabled")
        if not _cap_en:
            return

        # Unpack output to get capture source
        h_capture, _, output_fmt = self._unpack_output_dynamic(output)
        if h_capture is None:
            print(f"  [capture_hook L{self.layer_idx}] h_capture is None, output type={type(output)}", flush=True)
            return

        req_ids = batch_state.get("req_ids", [])
        num_tokens = batch_state.get("num_tokens", {})
        if not req_ids:
            print(f"  [capture_hook L{self.layer_idx}] no req_ids", flush=True)
            return

        seq_lens = [num_tokens.get(rid, 0) for rid in req_ids]
        total = sum(seq_lens)
        if total != h_capture.shape[0]:
            print(f"  [capture_hook L{self.layer_idx}] shape mismatch: total={total} vs h_capture={h_capture.shape[0]}, rids={req_ids[:2]}", flush=True)
            return

        # Check sublayer mode from InlineState
        state = _INLINE_STATES.get(self.layer_idx)
        sublayers = state and getattr(state, 'capture_sublayers', False)

        # For sublayer capture, extract raw hs and residual from output
        hs_tensor = None
        res_tensor = None
        if sublayers and output_fmt == "hs_residual" and isinstance(output, tuple):
            hs_tensor = output[0]   # hidden_states = MLP/MoE delta
            res_tensor = output[1]  # residual = post-attn accumulated

        offset = 0
        for rid, slen in zip(req_ids, seq_lens):
            if slen <= 0:
                offset += slen
                continue
            # Always write combined capture
            data = h_capture[offset:offset+slen].detach().float().cpu().numpy()
            self._write_capture(rid, data.astype(np.float32))
            # Write sublayer captures (hs = MLP delta, res = post-attn residual)
            if sublayers and hs_tensor is not None:
                hs_data = hs_tensor[offset:offset+slen].detach().float().cpu().numpy()
                res_data = res_tensor[offset:offset+slen].detach().float().cpu().numpy()
                self._write_capture(rid, hs_data.astype(np.float32), sublayer="hs")
                self._write_capture(rid, res_data.astype(np.float32), sublayer="res")
            offset += slen

    def _do_steering(self, h):
        """Applies branchless steering + renormalization.
        Fully compilable — uses min(B, MAX_BATCH) for dynamo compatibility."""
        B = h.shape[0]
        if B > self.max_batch:
            return h  # profiling/warmup batch exceeds buffer size
        orig_norms = h.norm(dim=-1, keepdim=True)
        h = self._steer_branchless(h)

        # Branchless renormalization
        new_norms = h.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        renorm_mask = self.renorm_enabled[:B].unsqueeze(1)
        scale = torch.where(renorm_mask, orig_norms / new_norms,
                            torch.ones_like(new_norms))
        return h * scale

    def _do_projection(self, h):
        """Projects onto probes in float32, stores in ring buffer."""
        if h.shape[0] > self.max_batch:
            return  # profiling/warmup batch
        self._project_decode(h)

    def _do_projection_fast(self, h):
        """Fast projection in native dtype (bfloat16). No float conversion.

        Skips activation_mean centering for speed (centering is a small
        constant offset that doesn't affect relative probe rankings).
        """
        if h.shape[0] > self.max_batch:
            return
        B = min(h.shape[0], self.max_batch)
        # Project in native dtype: (B, D) @ (D, MAX_PROBES) -> (B, MAX_PROBES)
        projections = (h @ self.probe_directions.to(h.dtype).t()).float()

        # Store in ring buffer
        proj_step_b = self.proj_step.narrow(0, 0, B)
        ring_idx = proj_step_b % self.flush_interval
        ring_idx_expanded = ring_idx.unsqueeze(1).unsqueeze(2).expand(
            -1, 1, projections.shape[1])
        self.proj_ring.narrow(0, 0, B).scatter_(1, ring_idx_expanded,
                                                 projections.unsqueeze(1))
        self.proj_step.narrow(0, 0, B).add_(1)

    def _steer_branchless(self, h):
        """Apply all interventions for all requests, branchless.

        h: (B_padded, D) float32. B_padded = CUDA graph batch size.
        Returns: (B_padded, D) float32, steered.

        All 6 types computed simultaneously, torch.gather selects per type_id.
        Unused slots have type_id=0 → correction=0 → no-op.

        Uses min(B, MAX_BATCH) to bound the batch dim for dynamo.
        """
        B = min(h.shape[0], self.max_batch)

        for j in range(self.max_interventions):
            # select(1, j) picks intervention j; narrow(0, 0, B) picks first B requests
            # Both are dynamo-friendly (no data-dependent shapes)
            d = _normalize_direction(
                self.steer_directions.select(1, j).narrow(0, 0, B))  # (B, D)
            s = self.steer_strengths.select(1, j).narrow(0, 0, B)    # (B,)
            t = self.steer_type_id.select(1, j).narrow(0, 0, B)      # (B,)

            # Projection of h onto direction d
            proj = (h * d).sum(dim=-1)                # (B,)
            diff = proj - s

            # Compute all possible correction scalars simultaneously
            zeros = torch.zeros_like(s)
            corrections = torch.stack([
                zeros,                                    # 0: none
                -s,                                       # 1: steer
                s * proj,                                 # 2: suppress
                torch.clamp(diff, max=0.0),               # 3: floor
                torch.clamp(diff, min=0.0),               # 4: ceil
                -(s - 1.0) * proj,                        # 5: amplify
                diff,                                     # 6: pin
            ], dim=-1)  # (B, 7)

            # Gather the correction for each request's actual type
            c = corrections.gather(1, t.unsqueeze(1)).squeeze(1)  # (B,)

            # Apply: h -= c * d
            h = h - c.unsqueeze(1) * d

        return h

    def _project_decode(self, h):
        """Project onto probes, store in ring buffer. Rank 0 only.

        h: (B_padded, D) float32.
        """
        B = min(h.shape[0], self.max_batch)
        # Center
        h_centered = h - self.activation_mean.unsqueeze(0)

        # Project: (B, D) @ (D, MAX_PROBES) -> (B, MAX_PROBES)
        projections = h_centered @ self.probe_directions.t()

        # Store in ring buffer via scatter
        proj_step_b = self.proj_step.narrow(0, 0, B)
        ring_idx = proj_step_b % self.flush_interval  # (B,)
        # proj_ring.narrow(0,0,B) shape: (B, FI, MP). scatter into dim=1.
        ring_idx_expanded = ring_idx.unsqueeze(1).unsqueeze(2).expand(
            -1, 1, projections.shape[1])  # (B, 1, MP)
        self.proj_ring.narrow(0, 0, B).scatter_(1, ring_idx_expanded,
                                                 projections.unsqueeze(1))

        # Increment step counter
        self.proj_step.narrow(0, 0, B).add_(1)

    # ─── Prefill path (eager mode, Python OK) ───────────────────────────

    def _prefill_forward(self, output):
        """Eager-mode steering + capture for prefill."""
        # Unpack output (runtime format detection)
        h_capture, h_steer, output_fmt = self._unpack_output_dynamic(output)
        if h_capture is None:
            return output

        total_tokens = h_capture.shape[0]
        req_ids = self._prefill_req_ids
        seq_lens = self._prefill_seq_lens

        if not req_ids:
            return output

        # Debug: trace capture path
        batch_state = _get_batch_state()
        enc_reqs = [r for r in req_ids if r.startswith("enc-")]
        if enc_reqs and self.is_rank_zero:
            print(f"  [prefill] encode reqs={enc_reqs}, total_tok={total_tokens}, "
                  f"capture_enabled={batch_state.get('capture_enabled')}, "
                  f"sum_seq={sum(seq_lens)}, fmt={output_fmt}")

        if sum(seq_lens) != total_tokens:
            return output

        orig_dtype = h_steer.dtype
        h_steer_f = h_steer.float()
        modified = False

        # Apply steering
        offset = 0
        for rid, slen in zip(req_ids, seq_lens):
            if slen <= 0:
                offset += slen
                continue
            s, e = offset, offset + slen
            config = _read_steering_cached(rid, self._steering_cache)
            if config:
                if self._apply_steering_prefill(h_steer_f, s, e, slen, config):
                    modified = True
            offset += slen

        # Capture (rank 0 only, encode requests + flagged requests)
        if self.is_rank_zero:
            batch_state = _get_batch_state()
            if batch_state.get("capture_enabled"):
                if output_fmt == "hs_residual":
                    capture_src = (output[0].float() + h_steer_f).detach()
                else:
                    capture_src = h_steer_f.detach()

                offset = 0
                for rid, slen in zip(req_ids, seq_lens):
                    if slen <= 0:
                        offset += slen
                        continue
                    s, e = offset, offset + slen
                    data = capture_src[s:e].cpu().numpy().astype(np.float32)
                    self._write_capture(rid, data)
                    offset += slen

        if modified:
            return self._repack_output_dynamic(
                output, h_steer_f.to(orig_dtype), output_fmt)
        return output

    def _apply_steering_prefill(self, h_steer_f, seq_start, seq_end, slen,
                                config) -> bool:
        """Position-aware steering for prefill."""
        device = h_steer_f.device
        modified = False
        renorm = config.get("renorm", False)

        if slen == 1:
            current_list = config.get("current", [])
            if isinstance(current_list, dict):
                current_list = [current_list]
            orig_norm = h_steer_f[seq_start].norm().view(1, 1) if renorm else None
            exact_proj = config.get("exact_projection", False)
            c_dirs, c_taus, c_modes = [], [], []
            for current in current_list:
                if current.get("layer") != self.layer_idx:
                    continue
                d = torch.tensor(current["direction"],
                                 device=device, dtype=torch.float32)
                itype = current.get("type", "steer")
                strength = float(current.get("strength", 1.0))
                if itype in ("floor", "ceil", "pin") and (renorm or exact_proj):
                    c_dirs.append(d)
                    c_taus.append(strength)
                    c_modes.append(itype)
                else:
                    h_steer_f[seq_start] = _steer_op(
                        h_steer_f[seq_start], d, strength, itype)
                modified = True
            if c_dirs:
                h_steer_f[seq_start] = project_polytope_dykstra(
                    h_steer_f[seq_start], c_dirs, c_taus,
                    modes=c_modes,
                    target_norm=orig_norm[0, 0] if renorm else None,
                )
            elif modified and renorm:
                h_steer_f[seq_start] = _renormalize(
                    h_steer_f[seq_start].unsqueeze(0), orig_norm).squeeze(0)
        else:
            for r in config.get("ranges", []):
                if r.get("layer") != self.layer_idx:
                    continue
                rs = seq_start + max(0, r.get("start", 0))
                re = seq_start + min(slen, r.get("end", slen))
                if rs >= re:
                    continue
                d = torch.tensor(r["direction"],
                                 device=device, dtype=torch.float32)
                orig_norms = torch.norm(
                    h_steer_f[rs:re], dim=-1, keepdim=True) if renorm else None
                h_steer_f[rs:re] = _steer_op_batch(
                    h_steer_f[rs:re], d,
                    r.get("strength", 1.0),
                    r.get("type", "steer"))
                if renorm:
                    h_steer_f[rs:re] = _renormalize(h_steer_f[rs:re], orig_norms)
                modified = True

        return modified

    def _write_capture(self, request_id: str, data: np.ndarray,
                       sublayer: str = None):
        """Write captured activations to /dev/shm/ (encode path only).

        Args:
            sublayer: None for combined, "hs" or "res" for sublayer files.
        """
        try:
            probe_dir = SHM_PROBES / request_id
            probe_dir.mkdir(parents=True, exist_ok=True)
            if sublayer:
                step = len(list(probe_dir.glob(
                    f"layer{self.layer_idx}_{sublayer}_*.npy")))
                np.save(probe_dir /
                        f"layer{self.layer_idx}_{sublayer}_{step:06d}.npy",
                        data)
            else:
                # Combined: exclude hs/res files from step count
                step = len([f for f in probe_dir.glob(
                    f"layer{self.layer_idx}_*.npy")
                    if "_hs_" not in f.name and "_res_" not in f.name])
                np.save(probe_dir /
                        f"layer{self.layer_idx}_{step:06d}.npy", data)
        except (OSError, FileNotFoundError):
            pass

    @staticmethod
    def _unpack_output_dynamic(output):
        """Runtime format detection (for prefill path)."""
        if isinstance(output, tuple):
            if len(output) == 2 and all(torch.is_tensor(o) for o in output):
                hs, residual = output
                if hs.shape == residual.shape:
                    return hs + residual, residual, "hs_residual"
            if torch.is_tensor(output[0]):
                return output[0], output[0], "tuple"
        elif torch.is_tensor(output):
            return output, output, "tensor"
        return None, None, None

    @staticmethod
    def _repack_output_dynamic(original_output, modified_steer, fmt):
        """Repack for prefill path."""
        if fmt == "hs_residual":
            return (original_output[0], modified_steer)
        elif fmt == "tuple":
            return (modified_steer,) + original_output[1:]
        elif fmt == "tensor":
            return modified_steer
        return original_output


# ═══════════════════════════════════════════════════════════════════════════════
# Inline steering (monkey-patched forward, no Module wrapper)
# ═══════════════════════════════════════════════════════════════════════════════


class InlineState:
    """Lightweight state for inline steering. Not an nn.Module.

    Duck-type-compatible with SteeringLayer for _flush_gpu_capture():
    has .is_rank_zero, ._gpu_captures, .layer_idx.
    """

    def __init__(self, layer_idx: int, hidden_dim: int, is_rank_zero: bool,
                 layer: nn.Module):
        self.layer_idx = layer_idx
        self.hidden_dim = hidden_dim
        self.is_rank_zero = is_rank_zero
        self.layer = layer  # reference to the patched decoder layer
        self._gpu_captures = None  # dict {rid: tensor} for batched capture
        self._steering_cache = {}


def _install_inline_steering(layer: nn.Module, layer_idx: int,
                              hidden_dim: int, output_format: str,
                              is_rank_zero: bool,
                              max_batch: int = DEFAULT_MAX_BATCH,
                              max_interventions: int = DEFAULT_MAX_INTERVENTIONS):
    """Monkey-patch a decoder layer with inline steering ops.

    No Module wrapper — steering ops are appended directly to the layer's
    forward(). Compatible with torch.compile and CUDA graphs because there
    is no nn.Module boundary to break kernel fusion.

    Three intervention types, all branchless via sentinel values:
      - steer: accumulated into one combined vector (linear, exact)
      - floor: h += clamp(t-proj, max=0)*d  (d=0, t=0 → no-op)
      - ceil:  h += clamp(t-proj, min=0)*d  (d=0, t=0 → no-op)

    Floor/ceil support up to max_interventions per type per request.
    Buffers are updated between scheduler steps via _sync_inline_buffers().
    Capture for reprobe uses the project_probes custom op (same as GPU mode).
    """
    D = hidden_dim
    MB = max_batch
    MI = max_interventions
    device = next(layer.parameters()).device
    dtype = next(layer.parameters()).dtype
    if dtype.itemsize < 2:  # FP8 models — steering needs at least bf16
        dtype = torch.bfloat16

    # State for capture and buffer sync.
    # Steering tensors live on InlineState (NOT as module buffers).
    # register_buffer would change the compiled graph's arg count and
    # break torch.compile's unpacking of model parameters.
    state = InlineState(layer_idx, hidden_dim, is_rank_zero, layer)
    state.steer_dir = torch.zeros(MB, D, device=device, dtype=dtype)
    state.steer_scale = torch.zeros(MB, 1, device=device, dtype=dtype)
    state.floor_dirs = torch.zeros(MB, MI, D, device=device, dtype=dtype)
    state.floor_threshs = torch.zeros(MB, MI, 1, device=device, dtype=dtype)
    state.ceil_dirs = torch.zeros(MB, MI, D, device=device, dtype=dtype)
    state.ceil_threshs = torch.zeros(MB, MI, 1, device=device, dtype=dtype)
    state.interv_dirs = torch.zeros(MB, MI, D, device=device, dtype=dtype)
    state.interv_strengths = torch.zeros(MB, MI, device=device, dtype=dtype)
    state.interv_types = torch.zeros(MB, MI, device=device, dtype=torch.int64)
    state.renorm = torch.zeros(MB, 1, device=device, dtype=torch.bool)
    state._exact_specs = None
    state.max_batch = MB
    state.max_interventions = MI
    state.capture_add_hs = (output_format == "hs_residual")
    # Check if sublayer capture is requested (from /dev/shm probe config)
    try:
        _pc = json.loads(SHM_PROBE_CONFIG.read_text())
        state.capture_sublayers = _pc.get("capture_sublayers", False)
    except Exception:
        state.capture_sublayers = False
    _INLINE_STATES[layer_idx] = state

    # Save and replace forward.
    # The patched forward calls two custom ops (splitting points):
    #   1. apply_steering — runs _inline_steer_eager in eager mode
    #   2. project_probes — captures activations for reprobe
    # No closure-captured tensors (which dynamo lifts as graph inputs,
    # breaking the compiled function's arg count). All state access
    # happens inside the custom ops, invisible to dynamo.
    original_forward = layer.forward

    # Use ONLY apply_steering as the single splitting point.
    # It does steering + capture in one op (no project_probes needed).
    # This gives exactly 1 splitting point, same as GPU mode's passthrough.
    #
    # layer_idx passed as int — side-effect-only ops (mutates_args, returns
    # None) can have int args in piecewise CUDA graphs. Routes to the
    # correct InlineState for multi-layer capture.
    if output_format == "hs_residual":
        def patched_forward(*args, **kwargs):
            output = original_forward(*args, **kwargs)
            hs, residual = output
            torch.ops.probe_server.apply_steering(residual, hs, layer_idx)
            return output

    elif output_format == "tuple":
        def patched_forward(*args, **kwargs):
            output = original_forward(*args, **kwargs)
            torch.ops.probe_server.apply_steering(output[0], output[0],
                                                   layer_idx)
            return output

    else:  # "tensor"
        def patched_forward(*args, **kwargs):
            output = original_forward(*args, **kwargs)
            torch.ops.probe_server.apply_steering(output, output, layer_idx)
            return output

    layer.forward = patched_forward
    print(f"  [inline] Installed inline steering on layer {layer_idx} "
          f"(D={D}, dtype={dtype}, fmt={output_format}, "
          f"rank0={is_rank_zero}, max_batch={MB})")


# Cache of dynamically created steered decoder layer subclasses.
# Keyed by (original class, output_format) to avoid creating duplicates.
_steered_layer_classes: dict[tuple, type] = {}


def _install_classswap_steering(layer: nn.Module, layer_idx: int,
                                 hidden_dim: int, output_format: str,
                                 is_rank_zero: bool,
                                 max_batch: int = DEFAULT_MAX_BATCH,
                                 max_interventions: int = DEFAULT_MAX_INTERVENTIONS):
    """Swap a decoder layer's __class__ to a subclass with steering in forward().

    Unlike _install_inline_steering (instance monkey-patch), this creates a
    dynamic subclass and sets layer.__class__ to it. Dynamo resolves forward()
    from the class, not the instance, so this is the most robust approach for
    torch.compile + piecewise CUDA graphs.

    Unlike SteeringLayer (nn.Module wrapper), this does NOT change the module
    tree — no new nn.Module, no register_buffer, no extra parameters. The
    layer keeps its original identity, parameters, and buffers. Only the
    class (and thus the forward method) changes.

    This avoids the vLLM 0.16 tensor count mismatch bug where SteeringLayer's
    extra buffers cause the compiled graph segment to expect a different number
    of tensor inputs than it receives at CUDA graph replay time.
    """
    D = hidden_dim
    MB = max_batch
    MI = max_interventions
    device = next(layer.parameters()).device
    dtype = next(layer.parameters()).dtype
    if dtype.itemsize < 2:
        dtype = torch.bfloat16

    # Set up InlineState (same as _install_inline_steering)
    state = InlineState(layer_idx, hidden_dim, is_rank_zero, layer)
    state.steer_dir = torch.zeros(MB, D, device=device, dtype=dtype)
    state.steer_scale = torch.zeros(MB, 1, device=device, dtype=dtype)
    state.floor_dirs = torch.zeros(MB, MI, D, device=device, dtype=dtype)
    state.floor_threshs = torch.zeros(MB, MI, 1, device=device, dtype=dtype)
    state.ceil_dirs = torch.zeros(MB, MI, D, device=device, dtype=dtype)
    state.ceil_threshs = torch.zeros(MB, MI, 1, device=device, dtype=dtype)
    state.interv_dirs = torch.zeros(MB, MI, D, device=device, dtype=dtype)
    state.interv_strengths = torch.zeros(MB, MI, device=device, dtype=dtype)
    state.interv_types = torch.zeros(MB, MI, device=device, dtype=torch.int64)
    state.renorm = torch.zeros(MB, 1, device=device, dtype=torch.bool)
    state._exact_specs = None
    state.max_batch = MB
    state.max_interventions = MI
    state.capture_add_hs = (output_format == "hs_residual")
    try:
        _pc = json.loads(SHM_PROBE_CONFIG.read_text())
        state.capture_sublayers = _pc.get("capture_sublayers", False)
    except Exception:
        state.capture_sublayers = False
    _INLINE_STATES[layer_idx] = state

    # Create (or reuse) a dynamic subclass with steering in forward().
    orig_cls = layer.__class__
    cache_key = (orig_cls, output_format)
    if cache_key not in _steered_layer_classes:
        # Build format-specific forward that calls orig_cls.forward() then
        # the apply_steering custom op. Uses direct orig_cls.forward(self, ...)
        # instead of super() — avoids Dynamo needing to resolve super() in a
        # type()-created class, which may cause graph breaks.
        # layer_idx is per-instance via _steering_layer_idx attribute.
        _orig_forward = orig_cls.forward  # unbound method, captured in closure

        if output_format == "hs_residual":
            def steered_forward(self, *args, **kwargs):
                output = _orig_forward(self, *args, **kwargs)
                hs, residual = output
                torch.ops.probe_server.apply_steering(
                    residual, hs, self._steering_layer_idx)
                return output
        elif output_format == "tuple":
            def steered_forward(self, *args, **kwargs):
                output = _orig_forward(self, *args, **kwargs)
                torch.ops.probe_server.apply_steering(
                    output[0], output[0], self._steering_layer_idx)
                return output
        else:
            def steered_forward(self, *args, **kwargs):
                output = _orig_forward(self, *args, **kwargs)
                torch.ops.probe_server.apply_steering(
                    output, output, self._steering_layer_idx)
                return output

        steered_cls = type(
            f"Steered{orig_cls.__name__}",
            (orig_cls,),
            {"forward": steered_forward},
        )
        _steered_layer_classes[cache_key] = steered_cls
    else:
        steered_cls = _steered_layer_classes[cache_key]

    # Swap class and set per-instance layer index.
    layer.__class__ = steered_cls
    layer._steering_layer_idx = layer_idx

    print(f"  [classswap] Steered {orig_cls.__name__} -> "
          f"{steered_cls.__name__} on layer {layer_idx} "
          f"(D={D}, dtype={dtype}, fmt={output_format}, "
          f"rank0={is_rank_zero}, max_batch={MB})")


def _sync_inline_buffers(state: InlineState, req_ids: list,
                          num_tokens: dict):
    """Fill inline steering buffers from /dev/shm/ configs.

    Called between scheduler steps (outside any graph/compiled code).
    For prefill steps (any seq_len > 1), zeros all buffers so inline
    ops are mathematical no-ops.
    """
    B = len(req_ids)
    if B == 0:
        return

    D = state.hidden_dim
    MB = state.max_batch
    layer_idx = state.layer_idx
    dtype = state.steer_dir.dtype

    # Detect prefill (any request with >1 tokens)
    is_prefill = any(num_tokens.get(rid, 0) > 1 for rid in req_ids)

    if is_prefill:
        # Zero scale/thresh buffers — inline ops become no-ops during prefill.
        state.steer_scale[:B].zero_()
        state.steer_dir[:B].zero_()
        state.floor_dirs[:B].zero_()
        state.floor_threshs[:B].zero_()
        state.ceil_dirs[:B].zero_()
        state.ceil_threshs[:B].zero_()
        if hasattr(state, 'interv_types'):
            state.interv_dirs[:B].zero_()
            state.interv_strengths[:B].zero_()
            state.interv_types[:B].zero_()
        state.renorm[:B].zero_()
        state._exact_specs = None
        return

    # Decode step: fill buffers from /dev/shm configs
    MI = state.max_interventions
    device = state.steer_dir.device
    steer_dir = torch.zeros(B, D, dtype=torch.float32)
    steer_scale = torch.zeros(B, 1, dtype=torch.float32)
    floor_dirs = torch.zeros(B, MI, D, dtype=torch.float32)
    floor_threshs = torch.zeros(B, MI, 1, dtype=torch.float32)
    ceil_dirs = torch.zeros(B, MI, D, dtype=torch.float32)
    ceil_threshs = torch.zeros(B, MI, 1, dtype=torch.float32)
    interv_dirs = torch.zeros(B, MI, D, dtype=torch.float32)
    interv_strengths = torch.zeros(B, MI, dtype=torch.float32)
    interv_types = torch.zeros(B, MI, dtype=torch.int64)
    renorm_cpu = torch.zeros(B, 1, dtype=torch.bool)
    exact_specs = [None] * B
    any_exact = False

    for i, rid in enumerate(req_ids):
        config = _read_steering_cached(rid, state._steering_cache)
        if config is None:
            continue

        use_renorm = bool(config.get("renorm", False))
        renorm_cpu[i, 0] = use_renorm
        exact_flag = bool(config.get("exact_projection", False))

        current_list = config.get("current", [])
        if isinstance(current_list, dict):
            current_list = [current_list]

        n_floor = 0
        n_ceil = 0
        n_interv = 0
        n_constraints = 0
        req_spec = []
        for intervention in current_list:
            if intervention.get("layer") != layer_idx:
                continue
            direction = intervention.get("direction")
            if direction is None:
                continue

            itype = intervention.get("type", "steer")
            strength = float(intervention.get("strength", 1.0))
            d = _normalize_direction(torch.tensor(direction, dtype=torch.float32))
            tid = _TYPE_MAP.get(itype, TYPE_NONE)

            if tid != TYPE_NONE and n_interv < MI:
                interv_dirs[i, n_interv] = d
                interv_strengths[i, n_interv] = strength
                interv_types[i, n_interv] = tid
                n_interv += 1

            if tid != TYPE_NONE:
                req_spec.append((itype, d.to(device=device), strength))
                if itype in ("floor", "ceil", "pin"):
                    n_constraints += 1

            if itype == "steer":
                steer_dir[i] += strength * d
                steer_scale[i, 0] = 1.0
            elif itype == "floor" and n_floor < MI:
                floor_dirs[i, n_floor] = d
                floor_threshs[i, n_floor, 0] = strength
                n_floor += 1
            elif itype == "ceil" and n_ceil < MI:
                ceil_dirs[i, n_ceil] = d
                ceil_threshs[i, n_ceil, 0] = strength
                n_ceil += 1

        if req_spec:
            exact_specs[i] = req_spec
            if (n_constraints >= 2) or (n_constraints >= 1 and (use_renorm or exact_flag)):
                any_exact = True

    # Copy to GPU (preserves memory addresses for CUDA graph replay)
    state.steer_dir[:B].copy_(steer_dir.to(dtype))
    state.steer_scale[:B].copy_(steer_scale.to(dtype))
    state.floor_dirs[:B].copy_(floor_dirs.to(dtype))
    state.floor_threshs[:B].copy_(floor_threshs.to(dtype))
    state.ceil_dirs[:B].copy_(ceil_dirs.to(dtype))
    state.ceil_threshs[:B].copy_(ceil_threshs.to(dtype))
    if hasattr(state, 'interv_types'):
        state.interv_dirs[:B].copy_(interv_dirs.to(dtype))
        state.interv_strengths[:B].copy_(interv_strengths.to(dtype))
        state.interv_types[:B].copy_(interv_types)
    state.renorm[:B].copy_(renorm_cpu)
    state._exact_specs = exact_specs if any_exact else None

    # Zero padding beyond actual batch
    if B < MB:
        state.steer_scale[B:].zero_()
        state.steer_dir[B:].zero_()
        state.floor_dirs[B:].zero_()
        state.floor_threshs[B:].zero_()
        state.ceil_dirs[B:].zero_()
        state.ceil_threshs[B:].zero_()
        if hasattr(state, 'interv_types'):
            state.interv_dirs[B:].zero_()
            state.interv_strengths[B:].zero_()
            state.interv_types[B:].zero_()
        state.renorm[B:].zero_()


# ═══════════════════════════════════════════════════════════════════════════════
# Config sync — updates GPU buffers between scheduler steps
# ═══════════════════════════════════════════════════════════════════════════════

def _sync_steering_buffers(steering_layer: SteeringLayer, req_ids: list,
                           num_tokens: dict):
    """Fill SteeringLayer GPU buffers from /dev/shm/ configs.

    Called from patched _update_states, between scheduler steps (outside graph).
    """
    B = len(req_ids)
    MI = steering_layer.max_interventions
    D = steering_layer.hidden_dim
    layer_idx = steering_layer.layer_idx

    # Determine if this is a pure decode step (all slen=1)
    all_decode = B > 0 and all(num_tokens.get(rid, 0) == 1 for rid in req_ids)
    steering_layer._is_decode_step = all_decode

    # Check if any request has active steering
    any_steered = False
    cache = steering_layer._steering_cache
    for rid in req_ids:
        config = _read_steering_cached(rid, cache)
        if config and config.get("current"):
            any_steered = True
            break
    steering_layer._any_steering_active = any_steered

    # For prefill/mixed: set Python-side state and return
    if not all_decode:
        steering_layer._prefill_req_ids = list(req_ids)
        steering_layer._prefill_seq_lens = [num_tokens.get(rid, 0) for rid in req_ids]
        return

    # --- Decode step: fill GPU buffers ---
    # Buffer layout: (MAX_BATCH, MAX_INTERVENTIONS, ...)
    dirs_cpu = torch.zeros(B, MI, D, dtype=torch.float32)
    strengths_cpu = torch.zeros(B, MI, dtype=torch.float32)
    types_cpu = torch.zeros(B, MI, dtype=torch.int64)
    enabled_cpu = torch.zeros(B, dtype=torch.bool)
    renorm_cpu = torch.zeros(B, dtype=torch.bool)

    cache = steering_layer._steering_cache

    for i, rid in enumerate(req_ids):
        config = _read_steering_cached(rid, cache)
        if config is None:
            continue

        current_list = config.get("current", [])
        if isinstance(current_list, dict):
            current_list = [current_list]

        n_interv = 0
        for intervention in current_list[:MI]:
            if intervention.get("layer") != layer_idx:
                continue
            direction = intervention.get("direction")
            if direction is None:
                continue
            dirs_cpu[i, n_interv] = _normalize_direction(
                torch.tensor(direction, dtype=torch.float32))
            strengths_cpu[i, n_interv] = intervention.get("strength", 1.0)
            types_cpu[i, n_interv] = _TYPE_MAP.get(
                intervention.get("type", "steer"), TYPE_STEER)
            n_interv += 1

        enabled_cpu[i] = (n_interv > 0)
        renorm_cpu[i] = config.get("renorm", False)

    # Copy to GPU (preserves memory addresses for CUDA graph replay)
    sl = steering_layer
    sl.steer_directions[:B].copy_(dirs_cpu)
    sl.steer_strengths[:B].copy_(strengths_cpu)
    sl.steer_type_id[:B].copy_(types_cpu)
    sl.steer_enabled[:B].copy_(enabled_cpu)
    sl.renorm_enabled[:B].copy_(renorm_cpu)

    # Zero out padding slots (beyond actual batch)
    if B < sl.steer_type_id.shape[0]:
        sl.steer_type_id[B:].zero_()
    if B < sl.steer_enabled.shape[0]:
        sl.steer_enabled[B:].zero_()
        sl.renorm_enabled[B:].zero_()


def _flush_projections(steering_layer: SteeringLayer, req_ids: list):
    """Flush completed ring buffer chunks to /dev/shm/. Called between steps."""
    if not steering_layer.is_rank_zero:
        return

    FI = steering_layer.flush_interval
    n_probes = steering_layer.n_active_probes.item()
    if n_probes == 0:
        return

    for i, rid in enumerate(req_ids):
        step = steering_layer.proj_step[i].item()
        if step == 0:
            continue

        # Check if a full chunk is available
        if step >= FI and (step % FI) == 0:
            # Full chunk just completed — flush the ring buffer contents
            chunk = steering_layer.proj_ring[i, :FI, :n_probes].cpu().numpy()
            _write_projection_chunk(rid, chunk)


def _flush_final(steering_layer: SteeringLayer, rid: str, slot_idx: int):
    """Flush remaining projections when a request finishes."""
    if not steering_layer.is_rank_zero:
        return

    n_probes = steering_layer.n_active_probes.item()
    if n_probes == 0:
        return

    step = steering_layer.proj_step[slot_idx].item()
    if step == 0:
        return

    FI = steering_layer.flush_interval
    remaining = step % FI
    if remaining == 0:
        remaining = FI  # last chunk was exactly full but not yet flushed

    ring_start = 0
    chunk = steering_layer.proj_ring[slot_idx, :remaining, :n_probes].cpu().numpy()
    _write_projection_chunk(rid, chunk)

    # Reset slot
    steering_layer.proj_step[slot_idx] = 0


def _write_projection_chunk(request_id: str, data: np.ndarray):
    """Write projection chunk to /dev/shm/ for server to read."""
    try:
        probe_dir = SHM_PROBES / request_id
        probe_dir.mkdir(parents=True, exist_ok=True)
        chunk_idx = len(list(probe_dir.glob("proj_*.npy")))
        np.save(probe_dir / f"proj_{chunk_idx:06d}.npy", data.astype(np.float32))
    except (OSError, FileNotFoundError):
        pass


def _flush_gpu_capture(steering_layer, req_ids: list,
                       num_tokens: dict):
    """Transfer GPU-captured activations to /dev/shm/. Called between steps.

    The custom op stores per-request GPU tensors in _gpu_captures dict
    (no CPU sync during the graph). This function does the CPU transfer
    safely outside the graph, writing each request's capture separately.
    """
    if not steering_layer.is_rank_zero:
        return
    captures = getattr(steering_layer, '_gpu_captures', None)
    if not captures:
        return
    steering_layer._gpu_captures = None  # consume

    layer_idx = steering_layer.layer_idx
    for rid, capture in captures.items():
        data_cpu = capture.float().cpu().numpy().astype(np.float32)
        # Replace NaN/Inf from warmup dummy data
        np.nan_to_num(data_cpu, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

        probe_dir = SHM_PROBES / rid
        probe_dir.mkdir(parents=True, exist_ok=True)
        step = len(list(probe_dir.glob(f"layer{layer_idx}_*.npy")))
        np.save(probe_dir / f"layer{layer_idx}_{step:06d}.npy", data_cpu)



def _flush_gpu_captures_batched(states: list, req_ids: list,
                                num_tokens: dict):
    """Batched GPU→CPU transfer across all capture layers.

    Instead of N separate .cpu() calls (one per layer), concatenates all
    GPU captures into one tensor, does a single transfer, then splits and
    writes. For 10 layers this is ~4x faster than per-layer flushes.
    """
    if not states or not states[0].is_rank_zero:
        return

    # Collect all pending captures across layers: {rid: [(layer_idx, capture), ...]}
    # capture is either a single tensor or a (hs, residual) tuple for sublayer mode
    pending = {}
    n_states_with_captures = 0
    for state in states:
        captures = getattr(state, '_gpu_captures', None)
        if not captures:
            continue
        n_states_with_captures += 1
        state._gpu_captures = None  # consume
        for rid, capture in captures.items():
            if rid not in pending:
                pending[rid] = []
            pending[rid].append((state.layer_idx, capture))

    if not pending:
        if n_states_with_captures > 0:
            print(f"  [flush] {n_states_with_captures} states had captures but pending is empty?", flush=True)
        return

    for rid, layer_captures in pending.items():
        layer_captures.sort(key=lambda x: x[0])

        # Check if sublayer mode (tuple captures)
        is_sublayer = isinstance(layer_captures[0][1], tuple)

        if is_sublayer:
            # Transfer both sublayer tensors separately
            probe_dir = SHM_PROBES / rid
            probe_dir.mkdir(parents=True, exist_ok=True)
            for layer_idx, (hs_cap, res_cap) in layer_captures:
                for suffix, tensor in [("hs", hs_cap), ("res", res_cap)]:
                    data = tensor.float().cpu().numpy().astype(np.float32)
                    np.nan_to_num(data, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
                    step = len(list(probe_dir.glob(f"layer{layer_idx}_{suffix}_*.npy")))
                    np.save(probe_dir / f"layer{layer_idx}_{suffix}_{step:06d}.npy", data)
                # Also write combined (for backward compat with collect_captures)
                combined = hs_cap.float() + res_cap.float()
                data = combined.cpu().numpy().astype(np.float32)
                np.nan_to_num(data, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
                step = len(list(probe_dir.glob(f"layer{layer_idx}_*.npy")))
                # Avoid matching hs/res files in the glob
                step = len([f for f in probe_dir.glob(f"layer{layer_idx}_*.npy")
                           if "_hs_" not in f.name and "_res_" not in f.name])
                np.save(probe_dir / f"layer{layer_idx}_{step:06d}.npy", data)
        else:
            # Original path: batch transfer, single .cpu() call
            gpu_tensors = [cap.float() for _, cap in layer_captures]
            sizes = [t.shape[0] for t in gpu_tensors]
            combined = torch.cat(gpu_tensors, dim=0)
            combined_cpu = combined.cpu().numpy().astype(np.float32)
            np.nan_to_num(combined_cpu, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

            probe_dir = SHM_PROBES / rid
            probe_dir.mkdir(parents=True, exist_ok=True)
            offset = 0
            for (layer_idx, _), size in zip(layer_captures, sizes):
                data = combined_cpu[offset:offset+size]
                step = len(list(probe_dir.glob(f"layer{layer_idx}_*.npy")))
                np.save(probe_dir / f"layer{layer_idx}_{step:06d}.npy", data)
                offset += size


def _detect_completed_requests(steering_layer: SteeringLayer,
                               current_req_ids: list,
                               prev_req_ids_with_slots: dict):
    """Detect requests that completed since last step, flush their projections."""
    current_set = set(current_req_ids)
    for rid, slot_idx in prev_req_ids_with_slots.items():
        if rid not in current_set:
            _flush_final(steering_layer, rid, slot_idx)


# ═══════════════════════════════════════════════════════════════════════════════
# Probe direction loading for GPU mode
# ═══════════════════════════════════════════════════════════════════════════════

def _load_probe_directions(steering_layer: SteeringLayer):
    """Load probe directions from /dev/shm/ into GPU buffers."""
    if not SHM_PROBE_DIRECTIONS.exists():
        return

    try:
        data = np.load(SHM_PROBE_DIRECTIONS)
    except Exception:
        return

    if "directions" not in data:
        return

    directions = data["directions"]  # (n_probes, D)
    n_probes, D = directions.shape

    if D != steering_layer.hidden_dim:
        print(f"  [SteeringLayer] WARNING: probe dim {D} != hidden_dim "
              f"{steering_layer.hidden_dim}, skipping")
        return

    if n_probes > steering_layer.max_probes:
        print(f"  [SteeringLayer] WARNING: {n_probes} probes > max_probes "
              f"{steering_layer.max_probes}, truncating")
        n_probes = steering_layer.max_probes
        directions = directions[:n_probes]

    steering_layer.probe_directions[:n_probes].copy_(
        torch.tensor(directions, dtype=torch.float32))
    steering_layer.n_active_probes.fill_(n_probes)

    # Load activation mean if present
    layer_key = f"activation_mean_layer{steering_layer.layer_idx}"
    if layer_key in data:
        mean = data[layer_key]
        if len(mean) == D:
            steering_layer.activation_mean.copy_(
                torch.tensor(mean, dtype=torch.float32))

    print(f"  [SteeringLayer] Loaded {n_probes} probe directions "
          f"(layer {steering_layer.layer_idx})")


# ═══════════════════════════════════════════════════════════════════════════════
# Model registration — architecture-agnostic
# ═══════════════════════════════════════════════════════════════════════════════

# Output format mapping: architecture name → format string
_OUTPUT_FORMAT_MAP = {
    "AfmoeForCausalLM": "hs_residual",
    "KimiK25ForConditionalGeneration": "hs_residual",  # DeepSeek V3 based
    "DeepseekV3ForCausalLM": "hs_residual",  # DeepSeek V3
    "GlmMoeDsaForCausalLM": "hs_residual",  # GLM-5 (DeepSeek V3 based)
    # Most other architectures use standard tuple or tensor output
}

# Per-process cache of created subclasses. Survives across multiple
# register_steered_model() calls (plugin + init_engine in same process).
_steered_classes = {}

# Global steering mode
def _read_steering_mode():
    """Read steering mode from env, then probe config, then default."""
    env_mode = os.environ.get("PROBE_STEERING_MODE")
    if env_mode:
        return env_mode
    try:
        config = json.loads(SHM_PROBE_CONFIG.read_text())
        return config.get("steering_mode", "inline")
    except (FileNotFoundError, json.JSONDecodeError):
        return "inline"

_steering_mode = _read_steering_mode()


def set_steering_mode(mode: str):
    """Set global steering mode. Called by server before engine init."""
    global _steering_mode
    _steering_mode = mode


def register_steered_model(architecture_name: str):
    """Register a steered model subclass with vLLM's ModelRegistry.

    In inline mode: monkey-patches target layers with inline steering ops.
    In GPU mode: wraps target layers with SteeringLayer nn.Module.
    Inline steering with CUDA graphs.
    """
    from vllm import ModelRegistry

    # Already built in this process — just re-register the cached class
    if architecture_name in _steered_classes:
        ModelRegistry.register_model(
            architecture_name, _steered_classes[architecture_name])
        print(f"  Re-registered cached Steered{architecture_name} "
              f"(mode={_steering_mode})")
        return

    # Read which layers to hook
    hook_layers = [40]
    hidden_dim = None
    try:
        config = json.loads(SHM_PROBE_CONFIG.read_text())
        hook_layers = config.get("hook_layers", [40])
        probe_layers = config.get("probe_layers", hook_layers)
        hidden_dim = config.get("hidden_dim")
    except (FileNotFoundError, json.JSONDecodeError):
        probe_layers = hook_layers

    # Resolve the original model class from vLLM's registry.
    import importlib
    original_cls = None

    # Approach 1: ModelRegistry.models dict (vLLM 0.12+)
    try:
        models_dict = ModelRegistry.models
        if architecture_name in models_dict:
            entry = models_dict[architecture_name]
            module_name = getattr(entry, 'module_name', None)
            class_name = getattr(entry, 'class_name', None)
            if module_name and class_name:
                mod = importlib.import_module(module_name)
                original_cls = getattr(mod, class_name)
    except Exception:
        pass

    # Approach 2: inspect_model_cls (older vLLM)
    if original_cls is None:
        try:
            info = ModelRegistry.inspect_model_cls(architecture_name)
            if info:
                module_name = getattr(info, 'module_name', None)
                class_name = getattr(info, 'class_name', None)
                if module_name and class_name:
                    mod = importlib.import_module(module_name)
                    original_cls = getattr(mod, class_name)
        except (TypeError, Exception):
            pass

    # Approach 3: guess common vLLM model module paths
    if original_cls is None:
        guesses = [
            f"vllm.model_executor.models.{architecture_name.lower().replace('forcausallm', '')}",
        ]
        for mod_path in guesses:
            try:
                mod = importlib.import_module(mod_path)
                original_cls = getattr(mod, architecture_name, None)
                if original_cls:
                    break
            except (ImportError, AttributeError):
                continue

    if original_cls is None:
        print(f"  WARNING: Could not resolve base class for {architecture_name}. "
              f"Steering will not be registered.")
        return

    mode = _steering_mode
    output_format = _OUTPUT_FORMAT_MAP.get(architecture_name, "tuple")

    # Create subclass dynamically
    class SteeredModel(original_cls):
        """Dynamically created subclass with steering."""

        _runner_patched = False

        def __init__(self, *, vllm_config, prefix="", **kwargs):
            super().__init__(vllm_config=vllm_config, prefix=prefix, **kwargs)

            self._steering_is_rank_zero = True
            if dist.is_initialized():
                self._steering_is_rank_zero = (dist.get_rank() == 0)
            self._steering_rank = (dist.get_rank()
                                   if dist.is_initialized() else 0)
            self._steering_vllm_config = vllm_config

            if not SteeredModel._runner_patched:
                _patch_model_runner()
                SteeredModel._runner_patched = True

        def load_weights(self, weights):
            """Load weights, then wrap target layers with SteeringLayer.

            Layer replacement happens AFTER weight loading so checkpoint
            key paths (e.g. 'language_model.layers.40.input_layernorm.weight')
            match the original model structure.
            """
            result = super().load_weights(weights)

            layers = self._find_layers()
            if layers is None:
                print(f"  [Steered] WARNING: Could not find layers "
                      f"on {architecture_name}")
                return result

            hdim = hidden_dim
            if hdim is None:
                try:
                    hdim = self._steering_vllm_config.model_config.hf_config.hidden_size
                except Exception:
                    hdim = None
            if hdim is None:
                print("  [Steered] WARNING: Could not determine hidden_dim")
                return result

            probe_set = set(probe_layers)

            for layer_idx in hook_layers:
                if layer_idx < len(layers):
                    # Use __class__ swap: no nn.Module wrapper, no extra
                    # buffers, module tree unchanged. Avoids the vLLM 0.16
                    # tensor count mismatch in piecewise CUDA graphs that
                    # the SteeringLayer wrapper triggers on DeepseekV3.
                    _install_classswap_steering(
                        layers[layer_idx],
                        layer_idx=layer_idx,
                        hidden_dim=hdim,
                        output_format=output_format,
                        is_rank_zero=self._steering_is_rank_zero,
                    )

            return result

        def _find_layers(self):
            """Find the transformer layers list."""
            if hasattr(self, 'model') and hasattr(self.model, 'layers'):
                return self.model.layers
            if hasattr(self, 'language_model'):
                lm = self.language_model
                if hasattr(lm, 'layers'):
                    return lm.layers
                if hasattr(lm, 'model') and hasattr(lm.model, 'layers'):
                    return lm.model.layers
            if hasattr(self, 'model') and hasattr(self.model, 'language_model'):
                lm = self.model.language_model
                if hasattr(lm, 'layers'):
                    return lm.layers
                if hasattr(lm, 'model') and hasattr(lm.model, 'layers'):
                    return lm.model.layers
            if hasattr(self, 'transformer') and hasattr(self.transformer, 'h'):
                return self.transformer.h
            if hasattr(self, 'model') and hasattr(self.model, 'decoder'):
                if hasattr(self.model.decoder, 'layers'):
                    return self.model.decoder.layers
            if hasattr(self, 'encoder') and hasattr(self.encoder, 'layers'):
                return self.encoder.layers
            return None

    # Give it a readable name for debugging
    SteeredModel.__name__ = f"Steered{architecture_name}"
    SteeredModel.__qualname__ = f"Steered{architecture_name}"

    _steered_classes[architecture_name] = SteeredModel
    ModelRegistry.register_model(architecture_name, SteeredModel)
    print(f"  Registered Steered{architecture_name} for '{architecture_name}' "
          f"(mode={mode})")
    print(f"  Target layers: {hook_layers}")


def _find_inner_model(model):
    """Find the inner model with the layer loop (e.g. DeepseekV2Model).

    Walks the hierarchy: SteeredModel → language_model → model → layers.
    """
    # KimiK25 / DeepseekV3: model.language_model is DeepseekV2Model
    if hasattr(model, 'language_model'):
        lm = model.language_model
        if hasattr(lm, 'layers') and hasattr(lm, 'norm'):
            return lm
        if hasattr(lm, 'model') and hasattr(lm.model, 'layers'):
            return lm.model
    # Standard: model.model has layers
    if hasattr(model, 'model') and hasattr(model.model, 'layers'):
        inner = model.model
        if hasattr(inner, 'layers') and hasattr(inner, 'norm'):
            return inner
    return None


def _patch_inner_forward_for_aux(model, capture_layer_indices, output_format):
    """Monkey-patch inner model forward to capture hidden states at
    specified layers using the store_capture custom op.

    Unlike apply_steering, store_capture is NOT in splitting_ops,
    so it doesn't create piecewise graph segment boundaries. Inductor
    compiles through it as an opaque side-effect op. During encode
    prefill (eager), it stores captures in InlineState._gpu_captures.
    During decode CUDA graph replay, it runs but is a no-op (no
    capture-enabled requests).

    The patched forward replaces the CLASS method (not instance) because
    vLLM's ModelWrapper accesses forward via the class.
    """
    inner_model = _find_inner_model(model)
    if inner_model is None:
        print("  [aux] WARNING: could not find inner model, "
              "capture-only layers will have splitting points")
        return

    # Build map: relative layer index → absolute layer index.
    # DeepseekV2Model iterates: for layer in islice(layers, start, end)
    start_layer = getattr(inner_model, 'start_layer', 0)
    capture_set = frozenset(idx - start_layer for idx in capture_layer_indices)
    # Map relative → absolute for the custom op's layer_id arg
    rel_to_abs = {idx - start_layer: idx for idx in capture_layer_indices}

    # Store on instance for dynamo guards (frozenset = hashable constant).
    inner_model._aux_capture_set = capture_set
    inner_model._aux_rel_to_abs = rel_to_abs

    from itertools import islice
    from vllm.distributed import get_pp_group
    try:
        from vllm.sequence import IntermediateTensors
    except ImportError:
        from vllm.model_executor.layers.quantization.utils import IntermediateTensors

    inner_cls = inner_model.__class__
    hs_residual = (output_format == "hs_residual")

    def patched_forward(self, input_ids, positions, intermediate_tensors=None,
                        inputs_embeds=None):
        # Standard preamble (mirrors DeepseekV2Model.forward)
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_input_ids(input_ids)
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]

        # Layer loop with store_capture calls at capture-only layers.
        # store_capture is a pure functional op (no mutates_args) that
        # returns h unchanged. Assigning the return value back prevents
        # DCE. No mutation = no extra SSA values at segment boundaries.
        # Capture runs AFTER the layer forward so we get layer N's output
        # (not its input, which would be layer N-1's output).
        for idx, layer in enumerate(
            islice(self.layers, self.start_layer, self.end_layer)
        ):
            hidden_states, residual = layer(
                positions, hidden_states, residual
            )
            if idx in self._aux_capture_set:
                abs_idx = self._aux_rel_to_abs[idx]
                if hs_residual and residual is not None:
                    residual = torch.ops.probe_server.store_capture(
                        residual, hidden_states, abs_idx)
                else:
                    hidden_states = torch.ops.probe_server.store_capture(
                        hidden_states, hidden_states, abs_idx)

        if not get_pp_group().is_last_rank:
            return IntermediateTensors(
                {"hidden_states": hidden_states, "residual": residual})

        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states

    inner_cls.forward = patched_forward
    print(f"  [aux] Patched {inner_cls.__name__}.forward with store_capture "
          f"(layers={sorted(capture_layer_indices)}, hs_residual={hs_residual})")



# ═══════════════════════════════════════════════════════════════════════════════
# Model runner patch — batch manifest + inline buffer sync
# ═══════════════════════════════════════════════════════════════════════════════

def _patch_model_runner():
    """Monkey-patch GPUModelRunner._update_states for inline steering."""
    try:
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner
    except ImportError:
        print("  WARNING: Could not import GPUModelRunner, "
              "batch manifest disabled")
        return

    original_update = GPUModelRunner._update_states

    # Authoritative batch state
    GPUModelRunner._probe_batch_state = {
        "req_ids": [], "num_tokens": {}, "capture_enabled": False,
    }

    _update_call_count = [0]

    def patched_update(self, scheduler_output):
        original_update(self, scheduler_output)
        _update_call_count[0] += 1
        if _update_call_count[0] <= 3:
            print(f"  [Steered] patched_update called (#{_update_call_count[0]}), "
                  f"has input_batch={hasattr(self, 'input_batch')}", flush=True)
        bs = GPUModelRunner._probe_batch_state
        try:
            num_reqs = self.input_batch.num_reqs
            req_ids = list(self.input_batch.req_ids[:num_reqs])
            num_tokens = dict(scheduler_output.num_scheduled_tokens)

            needs_capture = any(_has_capture_flag(rid) for rid in req_ids)

            bs["req_ids"] = req_ids
            bs["num_tokens"] = num_tokens
            bs["capture_enabled"] = needs_capture

            # Chunk offsets for chunked prefill (MLA models).
            # num_computed_tokens_cpu is post-step (includes this step's tokens),
            # so subtract num_scheduled_tokens to get pre-step offset.
            chunk_offsets = {}
            nct = self.input_batch.num_computed_tokens_cpu
            for i, rid in enumerate(req_ids):
                chunk_offsets[rid] = int(nct[i]) - num_tokens.get(rid, 0)
            bs["chunk_offsets"] = chunk_offsets

            # Find SteeringLayers
            steering_layers = getattr(
                GPUModelRunner, '_probe_steering_layers', None)
            if not steering_layers:
                steering_layers = _find_steering_layers(self)
                if steering_layers:
                    GPUModelRunner._probe_steering_layers = steering_layers

            # Sync SteeringLayer state (sets _is_decode_step, prefill info)
            for sl in steering_layers:
                _sync_steering_buffers(sl, req_ids, num_tokens)

            # Flush captures (batched across all layers — single GPU→CPU transfer)
            inline_states = list(_INLINE_STATES.values())
            _flush_gpu_captures_batched(inline_states, req_ids,
                                       num_tokens)

            # Sync InlineState buffers (per-layer steering configs)
            for state in inline_states:
                _sync_inline_buffers(state, req_ids, num_tokens)

        except Exception as e:
            import traceback
            traceback.print_exc()
            bs["req_ids"] = []
            bs["num_tokens"] = {}
            bs["capture_enabled"] = False

    GPUModelRunner._update_states = patched_update
    print(f"  [Steered] Patched GPUModelRunner._update_states")


def _find_steering_layers(runner) -> list:
    """Find all SteeringLayer instances in the model."""
    layers = []
    try:
        model = runner.model
        for module in model.modules():
            if isinstance(module, SteeringLayer):
                layers.append(module)
        if layers:
            print(f"  [Steered] Found {len(layers)} SteeringLayer(s) "
                  f"in model runner")
        else:
            # Debug: count total modules
            n_mods = sum(1 for _ in model.modules())
            print(f"  [Steered] WARNING: No SteeringLayer found "
                  f"in {n_mods} modules. Checking global registry...")
            # Fallback: use global registry
            layers = list(_STEERING_LAYERS.values())
            if layers:
                print(f"  [Steered] Found {len(layers)} layer(s) "
                      f"from global registry")
    except Exception as e:
        print(f"  [Steered] _find_steering_layers error: {e}")
    return layers
