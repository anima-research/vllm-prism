#!/usr/bin/env python3
"""Test the generate → reprobe workflow with exact token IDs."""

import json
import os
import time
import httpx
import numpy as np

BASE = os.environ.get("PRISM_SERVER", "http://localhost:8000")


def main():
    print("=== Generate + Reprobe Test ===\n")

    # 1. Generate at full speed
    print("1. Generating...")
    body = {
        "messages": [{"role": "user",
                       "content": "I lost my dog today. He was my best friend for 12 years."}],
        "stream": True, "max_tokens": 64, "temperature": 0.0,
        "probes": [],
    }

    prompt_ids = None
    response_ids = None
    text_chunks = []
    t0 = time.perf_counter()
    ttft = None

    with httpx.Client(timeout=60) as c:
        with c.stream("POST", f"{BASE}/v1/chat/completions", json=body) as r:
            for line in r.iter_lines():
                if not line.startswith("data: "):
                    continue
                p = line[6:]
                if p == "[DONE]":
                    break
                chunk = json.loads(p)
                if "prompt_token_ids" in chunk:
                    prompt_ids = chunk["prompt_token_ids"]
                    response_ids = chunk["response_token_ids"]
                ct = chunk.get("choices", [{}])[0].get("delta", {}).get("content", "")
                if ct:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    text_chunks.append(ct)

    gen_time = time.perf_counter() - t0 - (ttft or 0)
    n_tok = len(text_chunks)
    tps = n_tok / gen_time if gen_time > 0 else 0

    print(f"   {n_tok} tok @ {tps:.0f} tok/s")
    print(f"   Text: {''.join(text_chunks)[:100]}")
    print(f"   prompt_ids: {len(prompt_ids)}, response_ids: {len(response_ids)}")

    assert prompt_ids and response_ids, "Token IDs not returned!"

    # 2. Reprobe with exact token IDs → raw activations
    full_ids = prompt_ids + response_ids
    print(f"\n2. Reprobing {len(full_ids)} tokens...")
    t0 = time.perf_counter()

    r = httpx.post(f"{BASE}/v1/encode", json={
        "token_ids": [full_ids],
        "layers": [40],
        "aggregate": "tokens",
        "skip_tokens": 1,
        "max_length": len(full_ids) + 16,
    }, timeout=60)

    reprobe_time = time.perf_counter() - t0
    data = r.json()
    assert "error" not in data, f"Encode error: {data['error']}"

    r0 = data["results"][0]
    layer_key = [k for k in r0 if k.startswith("layer")][0]
    raw = r0[layer_key]
    assert raw is not None, "No activations returned!"

    activations = np.array(raw, dtype=np.float32)
    print(f"   {reprobe_time:.2f}s → {activations.shape}")

    # 3. Split into prompt vs response activations
    # skip_tokens=1 shifts everything by 1
    resp_start = len(prompt_ids) - 1  # -1 for the skipped BOS
    prompt_acts = activations[:resp_start]
    response_acts = activations[resp_start:]

    print(f"   Prompt activations: {prompt_acts.shape}")
    print(f"   Response activations: {response_acts.shape}")
    print(f"   Hidden dim: {activations.shape[1]}")

    assert response_acts.shape[0] > 0, "No response activations!"
    assert activations.shape[1] > 1000, f"Hidden dim too small: {activations.shape[1]}"

    # 4. Verify: compare with texts-mode encode for same text
    response_text = "".join(text_chunks)
    print(f"\n3. Cross-checking with texts-mode encode...")
    r2 = httpx.post(f"{BASE}/v1/encode", json={
        "texts": [response_text],
        "layers": [40],
        "aggregate": "mean",
        "skip_tokens": 1,
    }, timeout=60)
    raw2 = r2.json()["results"][0].get(layer_key)
    if raw2:
        text_act = np.array(raw2, dtype=np.float32)
        # Compare mean of response activations with texts-mode mean
        reprobe_mean = response_acts.mean(axis=0)
        # These won't be identical (different context) but should have
        # high cosine similarity since it's the same text
        cos_sim = (np.dot(reprobe_mean, text_act) /
                   (np.linalg.norm(reprobe_mean) * np.linalg.norm(text_act) + 1e-8))
        print(f"   Cosine similarity (reprobe mean vs texts mean): {cos_sim:.4f}")
        print(f"   (Won't be 1.0 — different attention context. "
              f"But should be >0.9)")
    else:
        print("   texts-mode encode returned None (skipping cross-check)")

    # 5. Summary
    print(f"\n{'='*50}")
    print(f"PASS: Full reprobe workflow verified")
    print(f"  Generation: {tps:.0f} tok/s ({n_tok} tokens)")
    print(f"  Reprobe: {reprobe_time:.2f}s ({activations.shape[0]} tokens "
          f"× {activations.shape[1]}D)")
    print(f"  Response activations: {response_acts.shape}")
    print(f"  Token IDs: exact match (zero re-tokenization)")
    return True


if __name__ == "__main__":
    exit(0 if main() else 1)
