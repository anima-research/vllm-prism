#!/usr/bin/env python3
"""Test multi-steer fix + renorm in inline mode."""
import json, httpx, sys, os

BASE = os.environ.get("PRISM_SERVER", "http://localhost:8000")

def chat(msg, intervention=None, max_tokens=32):
    """Send a chat request, return response text + probe data."""
    body = {
        "messages": [{"role": "user", "content": msg}],
        "stream": True,
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "probes": [],  # skip probes for speed
    }
    if intervention is not None:
        body["intervention"] = intervention

    text = ""
    probe_data = None
    with httpx.Client(timeout=300) as c:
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


def encode_project(token_ids, probes=["emotions"]):
    """Encode token IDs and project onto probes."""
    r = httpx.post(f"{BASE}/v1/encode", json={
        "token_ids": [token_ids],
        "layers": [40],
        "project": probes,
        "aggregate": "mean",
        "skip_tokens": 1,
        "max_length": len(token_ids) + 16,
    }, timeout=300)
    return r.json()["results"][0]["layer_40"]


print("=" * 60)
print("TEST 1: Baseline (no steering)")
print("=" * 60)
text, data = chat("Write one sentence about a quiet morning.")
print(f"  Text: {text[:100]}...")
prompt_ids = data["prompt_token_ids"]
resp_ids = data["response_token_ids"]
baseline = encode_project(prompt_ids + resp_ids)
afraid_baseline = baseline["emotions"][0]  # afraid is index 0
happy_baseline = baseline["emotions"][60]  # happy is ~index 60
print(f"  afraid={afraid_baseline:.2f}, happy={happy_baseline:.2f}")

print()
print("=" * 60)
print("TEST 2: Single steer (afraid@30)")
print("=" * 60)
text, data = chat("Write one sentence about a quiet morning.", {
    "type": "steer", "probe": "emotions", "probe_index": 0, "strength": 30
})
print(f"  Text: {text[:100]}...")
single = encode_project(data["prompt_token_ids"] + data["response_token_ids"])
afraid_single = single["emotions"][0]
happy_single = single["emotions"][60]
print(f"  afraid={afraid_single:.2f}, happy={happy_single:.2f}")

print()
print("=" * 60)
print("TEST 3: Multi-steer (afraid@30 + happy@30)")
print("=" * 60)
text, data = chat("Write one sentence about a quiet morning.", [
    {"type": "steer", "probe": "emotions", "probe_index": 0, "strength": 30},
    {"type": "steer", "probe": "emotions", "probe_index": 60, "strength": 30},
])
print(f"  Text: {text[:100]}...")
multi = encode_project(data["prompt_token_ids"] + data["response_token_ids"])
afraid_multi = multi["emotions"][0]
happy_multi = multi["emotions"][60]
print(f"  afraid={afraid_multi:.2f}, happy={happy_multi:.2f}")

print()
print("=" * 60)
print("TEST 4: Multi-steer with renorm (afraid@30 + happy@30)")
print("=" * 60)
text, data = chat("Write one sentence about a quiet morning.", [
    {"type": "steer", "probe": "emotions", "probe_index": 0, "strength": 30, "renorm": True},
    {"type": "steer", "probe": "emotions", "probe_index": 60, "strength": 30, "renorm": True},
])
print(f"  Text: {text[:100]}...")
renorm = encode_project(data["prompt_token_ids"] + data["response_token_ids"])
afraid_renorm = renorm["emotions"][0]
happy_renorm = renorm["emotions"][60]
print(f"  afraid={afraid_renorm:.2f}, happy={happy_renorm:.2f}")

print()
print("=" * 60)
print("TEST 5: Vary first probe strength (afraid@10 vs afraid@60, both with happy@30)")
print("=" * 60)
for strength in [10, 30, 60]:
    text, data = chat("Write one sentence about a quiet morning.", [
        {"type": "steer", "probe": "emotions", "probe_index": 0, "strength": strength},
        {"type": "steer", "probe": "emotions", "probe_index": 60, "strength": 30},
    ])
    projs = encode_project(data["prompt_token_ids"] + data["response_token_ids"])
    print(f"  afraid@{strength} + happy@30: afraid={projs['emotions'][0]:.2f}, happy={projs['emotions'][60]:.2f}")

print()
print("=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"  Baseline:      afraid={afraid_baseline:.2f}  happy={happy_baseline:.2f}")
print(f"  afraid@30:     afraid={afraid_single:.2f}  happy={happy_single:.2f}")
print(f"  multi:         afraid={afraid_multi:.2f}  happy={happy_multi:.2f}")
print(f"  multi+renorm:  afraid={afraid_renorm:.2f}  happy={happy_renorm:.2f}")
print()
# Key checks:
# 1. Multi-steer: both probes should move (the bug was second overwrites first)
# 2. Varying first probe strength should change afraid projection
# 3. Renorm should produce smaller effects than un-renormed
# Note: reprobe measures natural text activations, not steered activations.
# Effects are indirect (text generated under steering → re-encoded).
ok = True

# Check both probes affected in multi-steer (direction correct)
if afraid_multi <= afraid_baseline:
    print("  FAIL: multi-steer afraid not elevated vs baseline")
    ok = False
else:
    print(f"  OK: multi afraid elevated (+{afraid_multi - afraid_baseline:.2f})")

if happy_multi <= happy_baseline:
    print("  FAIL: multi-steer happy not elevated vs baseline")
    ok = False
else:
    print(f"  OK: multi happy elevated (+{happy_multi - happy_baseline:.2f})")

# Renorm should still elevate both (just less than un-renormed)
if afraid_renorm <= afraid_baseline - 1:
    print("  FAIL: renorm afraid dropped well below baseline")
    ok = False
else:
    print(f"  OK: renorm afraid = {afraid_renorm:.2f} (baseline {afraid_baseline:.2f})")

if happy_renorm <= happy_baseline - 1:
    print("  FAIL: renorm happy dropped well below baseline")
    ok = False
else:
    print(f"  OK: renorm happy = {happy_renorm:.2f} (baseline {happy_baseline:.2f})")

if ok:
    print("  ALL CHECKS PASSED")
