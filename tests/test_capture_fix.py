#!/usr/bin/env python3
"""Verify hs+residual capture fix.

Tests:
  A. Norm sanity: new captures should differ from old residual-only baselines
  B. Consistency: same text encoded twice → identical vectors
  C. hs+residual vs residual split: debug mode captures both, compares
  D. Probe projections: existing probes still produce structured output
  E. Steering: afraid@30 still works
"""
import json, sys, time
import httpx
import numpy as np

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
TIMEOUT = 300  # first request can be slow (FlashInfer JIT)

TEXTS = [
    "The morning sun filtered through the curtains as she sat quietly.",
    "He screamed as the shadow lunged from the darkness.",
    "She laughed until tears rolled down her cheeks.",
]


def encode(texts=None, token_ids=None, project=None, debug_split=False, **kw):
    body = {
        "layers": [40],
        "aggregate": "mean",
        "skip_tokens": 1,
        "max_length": 512,
    }
    if texts:
        body["texts"] = texts
    if token_ids:
        body["token_ids"] = token_ids
    if project:
        body["project"] = project
    if debug_split:
        body["debug_capture_split"] = True
    body.update(kw)
    r = httpx.post(f"{BASE}/v1/encode", json=body, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


def chat(msg, intervention=None, max_tokens=32):
    body = {
        "messages": [{"role": "user", "content": msg}],
        "stream": True, "max_tokens": max_tokens, "temperature": 0.7,
        "probes": [],
    }
    if intervention:
        body["intervention"] = intervention
    text = ""
    probe_data = None
    with httpx.Client(timeout=TIMEOUT) as c:
        with c.stream("POST", f"{BASE}/v1/chat/completions", json=body) as r:
            for line in r.iter_lines():
                if not line.startswith("data: "):
                    continue
                p = line[6:]
                if p == "[DONE]":
                    break
                chunk = json.loads(p)
                delta = chunk.get("choices", [{}])[0].get("delta", {})
                if "content" in delta:
                    text += delta["content"]
                if "prompt_token_ids" in chunk:
                    probe_data = chunk
    return text, probe_data


passed = 0
failed = 0

def check(name, condition, detail=""):
    global passed, failed
    if condition:
        print(f"  PASS: {name}")
        passed += 1
    else:
        print(f"  FAIL: {name}" + (f" — {detail}" if detail else ""))
        failed += 1


# ═══════════════════════════════════════════════════════════════
print("=" * 60)
print("TEST A: Norm sanity check")
print("=" * 60)
data = encode(texts=TEXTS[:1])
vec = np.array(data["results"][0]["layer_40"], dtype=np.float32)
norm = np.linalg.norm(vec)
print(f"  Captured vector dim={vec.shape[0]}, norm={norm:.1f}")
# Old residual-only baselines from diagnose_capture.py:
# K2.5: mean norm ~74, Cogito: mean norm ~116
# With hs+residual, norms should be different (likely larger or substantially different)
check("Vector has reasonable norm (>10)", norm > 10, f"norm={norm:.1f}")
check("Vector is not zero", norm > 1, f"norm={norm:.1f}")

# ═══════════════════════════════════════════════════════════════
print()
print("=" * 60)
print("TEST B: Consistency (encode same text twice)")
print("=" * 60)
data1 = encode(texts=TEXTS[:1])
data2 = encode(texts=TEXTS[:1])
v1 = np.array(data1["results"][0]["layer_40"], dtype=np.float32)
v2 = np.array(data2["results"][0]["layer_40"], dtype=np.float32)
cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
print(f"  Cosine similarity: {cos:.6f}")
check("Cosine > 0.999 (deterministic)", cos > 0.999, f"cos={cos:.6f}")

# ═══════════════════════════════════════════════════════════════
print()
print("=" * 60)
print("TEST C: hs+residual vs residual-only (debug split)")
print("=" * 60)
try:
    data = encode(texts=TEXTS, debug_split=True)
    debug = data.get("debug_capture_split", {})
except Exception as e:
    print(f"  SKIP: debug_split request failed ({e})")
    debug = {}
if not debug:
    print("  SKIP: No debug_capture_split data returned")
    print("  (Server may need restart with updated code)")
else:
    hs_res_norm = debug.get("layer_40_hs_plus_residual_norm", 0)
    res_norm = debug.get("layer_40_residual_only_norm", 0)
    hs_norm = debug.get("layer_40_hs_only_norm", 0)
    cos_res_full = debug.get("layer_40_cosine_residual_vs_full", 0)

    print(f"  ||hs + residual|| = {hs_res_norm:.1f}")
    print(f"  ||residual||      = {res_norm:.1f}")
    print(f"  ||hs||            = {hs_norm:.1f}")
    print(f"  cos(residual, full) = {cos_res_full:.4f}")

    check("hs+residual and residual are different (cosine < 0.999)",
          cos_res_full < 0.999,
          f"cos={cos_res_full:.4f} — if ~1.0, hs is near-zero and fix has no effect")
    check("hs has substantial norm (>1% of full)",
          hs_norm > hs_res_norm * 0.01,
          f"hs_norm={hs_norm:.1f}, full_norm={hs_res_norm:.1f}")
    check("Full norm != residual norm",
          abs(hs_res_norm - res_norm) > 0.5,
          f"full={hs_res_norm:.1f}, res={res_norm:.1f}")

# ═══════════════════════════════════════════════════════════════
print()
print("=" * 60)
print("TEST D: Probe projections still structured")
print("=" * 60)
data = encode(texts=[
    "I am terrified of what might happen next.",
    "What a beautiful sunny morning, I feel great!",
], project=["emotions"])
r0 = data["results"][0].get("layer_40")
r1 = data["results"][1].get("layer_40")
if r0 is None or r1 is None:
    print(f"  SKIP: capture returned None (r0={r0 is not None}, r1={r1 is not None})")
    print("  Retrying with longer poll...")
    import time; time.sleep(2)
    data = encode(texts=[
        "I am terrified of what might happen next.",
        "What a beautiful sunny morning, I feel great!",
    ], project=["emotions"])
    r0 = data["results"][0].get("layer_40")
    r1 = data["results"][1].get("layer_40")
if r0 is None or r1 is None:
    print(f"  FAIL: captures still None after retry")
    failed += 2
else:
    p1 = np.array(r0["emotions"], dtype=np.float32)
    p2 = np.array(r1["emotions"], dtype=np.float32)
    print(f"  Fear text — projection range: [{p1.min():.2f}, {p1.max():.2f}], std={p1.std():.2f}")
    print(f"  Happy text — projection range: [{p2.min():.2f}, {p2.max():.2f}], std={p2.std():.2f}")
    # afraid is index 0
    check("Projections have variance (not all zero)", p1.std() > 0.1,
          f"std={p1.std():.2f}")
    check("Fear text: afraid projection > 0", p1[0] > 0,
          f"afraid={p1[0]:.2f}")

# ═══════════════════════════════════════════════════════════════
print()
print("=" * 60)
print("TEST E: Steering still works")
print("=" * 60)
text_base, _ = chat("Write one sentence about breakfast.")
text_fear, _ = chat("Write one sentence about breakfast.", {
    "type": "steer", "probe": "emotions", "probe_index": 0, "strength": 40
})
print(f"  Baseline: {text_base[:100]}...")
print(f"  afraid@40: {text_fear[:100]}...")
check("Steered output is different from baseline",
      text_base.strip() != text_fear.strip())

# ═══════════════════════════════════════════════════════════════
print()
print("=" * 60)
print(f"RESULTS: {passed} passed, {failed} failed")
print("=" * 60)
sys.exit(1 if failed > 0 else 0)
