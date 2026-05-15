#!/usr/bin/env python3
"""Diagnose activation capture: compare hs, residual, hs+residual norms.

Sends raw token_ids to /v1/encode and checks what we actually get back.
Also compares norm scales between K2.5 and Cogito.
"""
import json, os
import httpx, numpy as np

SERVERS = {
    "primary": os.environ.get("PRISM_SERVER", "http://localhost:8000"),
    "secondary": os.environ.get("PRISM_SERVER_2", "http://localhost:8001"),
}

PROMPT = "The morning sun filtered through the curtains as she sat quietly at the kitchen table, sipping her coffee."


def get_raw_activations(base_url, text):
    """Get raw activation vector from /v1/encode."""
    r = httpx.post(f"{base_url}/v1/encode", json={
        "texts": [text],
        "layers": [40],
        "aggregate": "mean",
        "skip_tokens": 1,
        "max_length": 512,
    }, timeout=300)
    data = r.json()
    vec = np.array(data["results"][0]["layer_40"], dtype=np.float32)
    return vec


def get_token_activations(base_url, text):
    """Get per-token raw activations."""
    r = httpx.post(f"{base_url}/v1/encode", json={
        "texts": [text],
        "layers": [40],
        "aggregate": "tokens",
        "skip_tokens": 1,
        "max_length": 512,
    }, timeout=300)
    data = r.json()
    vecs = np.array(data["results"][0]["layer_40"], dtype=np.float32)
    return vecs


def get_probe_projections(base_url, text, probes=["emotions"]):
    """Get probe projections."""
    r = httpx.post(f"{base_url}/v1/encode", json={
        "texts": [text],
        "layers": [40],
        "project": probes,
        "aggregate": "mean",
        "skip_tokens": 1,
    }, timeout=300)
    data = r.json()
    return data["results"][0]["layer_40"]


print("=" * 70)
print("ACTIVATION NORM DIAGNOSTICS")
print("=" * 70)
print()

for name, url in SERVERS.items():
    try:
        r = httpx.get(f"{url}/v1/config", timeout=10)
        config = r.json()
        print(f"--- {name} ({config['model_type']}) ---")
    except Exception as e:
        print(f"--- {name}: UNREACHABLE ({e}) ---")
        continue

    # Get mean activation vector
    vec = get_raw_activations(url, PROMPT)
    norm = np.linalg.norm(vec)
    print(f"  Mean activation dim: {vec.shape[0]}")
    print(f"  Mean activation norm: {norm:.1f}")
    print(f"  Mean activation mean: {vec.mean():.4f}")
    print(f"  Mean activation std: {vec.std():.4f}")

    # Get per-token activations
    tok_vecs = get_token_activations(url, PROMPT)
    tok_norms = np.linalg.norm(tok_vecs, axis=1)
    print(f"  Per-token norms: min={tok_norms.min():.1f}, "
          f"mean={tok_norms.mean():.1f}, max={tok_norms.max():.1f}")

    # Probe projections
    projs = get_probe_projections(url, PROMPT)
    if "emotions" in projs:
        emo = np.array(projs["emotions"])
        print(f"  Emotion probes: min={emo.min():.2f}, mean={emo.mean():.2f}, "
              f"max={emo.max():.2f}, std={emo.std():.2f}")

    # Quick steering sensitivity test: what does strength=1 do?
    # A unit direction vector has norm 1. If residual norm is 500,
    # then strength=30 is a 6% perturbation. If norm is 50, it's 60%.
    print(f"  Steering strength 30 as % of norm: {30/norm*100:.1f}%")
    print()

print("=" * 70)
print("KEY QUESTION: Is inline mode capturing `residual` instead of `hs+residual`?")
print("=" * 70)
print()
print("In inline mode, the custom op receives only `residual` for hs_residual models.")
print("Probes trained in GPU/hook mode expected `hs + residual`.")
print("If hs >> residual, the captured vector is missing most of the signal.")
print()
print("To test: compare these activation norms with known hs+residual norms")
print("from GPU mode or hook mode probe training data.")
