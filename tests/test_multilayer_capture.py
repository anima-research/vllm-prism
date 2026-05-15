#!/usr/bin/env python3
"""Test multi-layer capture + performance benchmark.

Part 1: Verify all 10 capture layers return data independently
Part 2: Benchmark generation speed and encode speed
"""
import json, sys, time
import httpx
import numpy as np

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
TIMEOUT = 300

LAYERS = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]
TEXT = "The morning sun filtered through the curtains as she sat quietly at the kitchen table."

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
print("TEST 1: All layers return captures independently")
print("=" * 60)
r = httpx.post(f"{BASE}/v1/encode", json={
    "texts": [TEXT],
    "layers": LAYERS,
    "aggregate": "mean",
    "skip_tokens": 1,
}, timeout=TIMEOUT)
r.raise_for_status()
data = r.json()

result = data["results"][0]
norms = {}
for layer in LAYERS:
    key = f"layer_{layer}"
    vec = result.get(key)
    if vec is None:
        check(f"Layer {layer} captured", False, "returned None")
        continue
    vec = np.array(vec, dtype=np.float32)
    norm = np.linalg.norm(vec)
    norms[layer] = norm
    check(f"Layer {layer} captured (dim={vec.shape[0]}, norm={norm:.1f})",
          vec.shape[0] > 0 and norm > 1)

# ═══════════════════════════════════════════════════════════════
print()
print("=" * 60)
print("TEST 2: Layer activations are distinct (not copies)")
print("=" * 60)
vecs = {}
for layer in LAYERS:
    key = f"layer_{layer}"
    v = result.get(key)
    if v is not None:
        vecs[layer] = np.array(v, dtype=np.float32)

if len(vecs) >= 2:
    layers_list = sorted(vecs.keys())
    # Compare adjacent layers
    for i in range(len(layers_list) - 1):
        l1, l2 = layers_list[i], layers_list[i+1]
        v1, v2 = vecs[l1], vecs[l2]
        cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
        check(f"Layer {l1} vs {l2} distinct (cos={cos:.3f})",
              cos < 0.99, f"cos={cos:.4f} — too similar, may be same capture")

    # Early vs late should be very different
    v_early = vecs[layers_list[0]]
    v_late = vecs[layers_list[-1]]
    cos_el = np.dot(v_early, v_late) / (
        np.linalg.norm(v_early) * np.linalg.norm(v_late) + 1e-8)
    print(f"  Early (layer {layers_list[0]}) vs late (layer {layers_list[-1]}): cos={cos_el:.3f}")
    check("Early vs late layers substantially different (cos < 0.9)", cos_el < 0.9)

# ═══════════════════════════════════════════════════════════════
print()
print("=" * 60)
print("TEST 3: Norm progression across layers")
print("=" * 60)
if norms:
    print(f"  {'Layer':>5}  {'Norm':>8}")
    print(f"  {'─'*5}  {'─'*8}")
    for layer in sorted(norms):
        print(f"  {layer:>5}  {norms[layer]:>8.1f}")

# ═══════════════════════════════════════════════════════════════
print()
print("=" * 60)
print("TEST 4: Single-layer encode speed (layer 40 only)")
print("=" * 60)
texts_batch = [TEXT] * 10
t0 = time.time()
r = httpx.post(f"{BASE}/v1/encode", json={
    "texts": texts_batch,
    "layers": [40],
    "aggregate": "mean",
    "skip_tokens": 1,
}, timeout=TIMEOUT)
r.raise_for_status()
t1 = time.time()
single_time = t1 - t0
print(f"  10 texts × 1 layer: {single_time:.2f}s ({10/single_time:.1f} texts/s)")

# ═══════════════════════════════════════════════════════════════
print()
print("=" * 60)
print("TEST 5: Multi-layer encode speed (all 10 layers)")
print("=" * 60)
t0 = time.time()
r = httpx.post(f"{BASE}/v1/encode", json={
    "texts": texts_batch,
    "layers": LAYERS,
    "aggregate": "mean",
    "skip_tokens": 1,
}, timeout=TIMEOUT)
r.raise_for_status()
t1 = time.time()
multi_time = t1 - t0
print(f"  10 texts × 10 layers: {multi_time:.2f}s ({10/multi_time:.1f} texts/s)")
overhead = multi_time / single_time if single_time > 0 else float('inf')
print(f"  Overhead ratio: {overhead:.1f}x vs single-layer")
check("Multi-layer overhead < 3x single-layer", overhead < 3.0,
      f"overhead={overhead:.1f}x")

# ═══════════════════════════════════════════════════════════════
print()
print("=" * 60)
print("TEST 6: Generation speed (chat, no probes)")
print("=" * 60)
t0 = time.time()
tokens = 0
with httpx.Client(timeout=TIMEOUT) as c:
    with c.stream("POST", f"{BASE}/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "Write a short story about a cat."}],
        "stream": True, "max_tokens": 128, "temperature": 0.7,
        "probes": [],
    }) as r:
        for line in r.iter_lines():
            if not line.startswith("data: "):
                continue
            p = line[6:]
            if p == "[DONE]":
                break
            chunk = json.loads(p)
            delta = chunk.get("choices", [{}])[0].get("delta", {})
            if "content" in delta and delta["content"]:
                tokens += 1
t1 = time.time()
gen_time = t1 - t0
tok_per_s = tokens / gen_time if gen_time > 0 else 0
print(f"  {tokens} tokens in {gen_time:.2f}s = {tok_per_s:.1f} tok/s")
check("Generation speed > 20 tok/s", tok_per_s > 20,
      f"tok/s={tok_per_s:.1f}")

# ═══════════════════════════════════════════════════════════════
print()
print("=" * 60)
print(f"RESULTS: {passed} passed, {failed} failed")
print("=" * 60)
sys.exit(1 if failed > 0 else 0)
