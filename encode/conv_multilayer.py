"""
Multi-layer token-level conversation encoding via probe server binary mode.

For each conversation, sends one /v1/encode request with all layers + save_dir.
Server writes full-sequence .npy per layer (fast binary), returns spans in JSON.
Client splits by turn boundaries, saves per-layer npz files matching the existing
format: {cid}_layer{N}.npz with turn_0, turn_1, ... arrays.

With --sublayers: also saves _hs.npz and _res.npz per layer, plus _attn.npz and
_mlp.npz with actual attention/MLP deltas at target layers.

Usage (on-node):
  python -u encode/conv_multilayer.py \
    --model k25 \
    --layers 2,8,15,22,28,34,40,41,46,52,58 \
    --server http://localhost:8000

  # With sublayer decomposition:
  python -u encode/conv_multilayer.py \
    --model k25 \
    --layers 2,8,15,22,28,34,40,41,46,52,58 \
    --sublayers \
    --server http://localhost:8000

Output: {output_dir}/{cid}_layer{N}.npz (combined)
        {output_dir}/{cid}_layer{N}_hs.npz (MLP/MoE delta)
        {output_dir}/{cid}_layer{N}_res.npz (post-attn residual)
        {output_dir}/{cid}_layer{N}_attn.npz (attention delta, target layers only)
        {output_dir}/{cid}_layer{N}_mlp.npz (= hs, target layers only)
"""

import json
import argparse
import time
import shutil
import numpy as np
from pathlib import Path

BASE = Path("/home/athuser/assistant-axis-exp")
SKIP_TOKENS = 1  # skip BOS


def compute_sublayer_layers(target_layers, add_predecessors=True):
    """Same as encode_multilayer.py — compute predecessor map for attn deltas."""
    all_layers = set(target_layers)
    predecessor_map = {}
    for l in target_layers:
        pred = l - 1
        if pred < 0:
            continue
        if add_predecessors:
            all_layers.add(pred)
            predecessor_map[l] = pred
        elif pred in all_layers:
            predecessor_map[l] = pred
    return sorted(all_layers), set(target_layers), predecessor_map


def split_by_spans(full_acts, spans, skip_tokens):
    """Split full-sequence activations by turn spans. Returns dict of turn arrays."""
    save_dict = {}
    for ti, span in enumerate(spans):
        span_start = span[0] - skip_tokens
        span_end = span[1] - skip_tokens
        span_start = max(0, span_start)
        span_end = min(full_acts.shape[0], span_end)
        if span_end > span_start:
            save_dict[f"turn_{ti}"] = full_acts[span_start:span_end]
    return save_dict


def main():
    parser = argparse.ArgumentParser(description="Multi-layer token-level conversation encoding")
    parser.add_argument("--model", required=True)
    parser.add_argument("--layers", required=True, help="Comma-separated layer indices")
    parser.add_argument("--server", default="http://localhost:8000")
    parser.add_argument("--max-length", type=int, default=16384)
    parser.add_argument("--sublayers", action="store_true",
                        help="Capture attn/mlp deltas separately")
    parser.add_argument("--no-add-predecessors", action="store_true",
                        help="Don't add predecessor layers")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Override output directory")
    args = parser.parse_args()

    import httpx

    target_layers = [int(x) for x in args.layers.split(",")]

    if args.sublayers:
        add_pred = not args.no_add_predecessors
        layers, target_set, pred_map = compute_sublayer_layers(
            target_layers, add_predecessors=add_pred)
        print(f"Sublayer mode: target layers {target_layers}")
        if add_pred:
            print(f"  With predecessors: {layers} ({len(layers)} total)")
        else:
            have_pred = [l for l in target_layers if l in pred_map]
            print(f"  No extra predecessors (attn deltas for: {have_pred})")
    else:
        layers = target_layers
        target_set = set(target_layers)
        pred_map = {}

    model_dir = BASE / "models" / args.model
    convos_path = model_dir / "texts" / "conversations.json"

    with open(convos_path) as f:
        conversations = json.load(f)

    total_convos = len(conversations)
    total_turns = sum(c["n_turns"] for c in conversations)
    print(f"Model: {args.model}")
    print(f"Layers: {layers} ({len(layers)} layers)")
    print(f"Conversations: {total_convos}, turns: {total_turns}")

    if args.output_dir:
        out_dir = Path(args.output_dir)
    else:
        out_dir = model_dir / "activations" / "conversations_tokens"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Checkpoint: track which (cid, layer) pairs are done
    ckpt_path = out_dir / "multilayer_progress.json"
    done = {}  # cid -> set of done layers
    if ckpt_path.exists():
        with open(ckpt_path) as f:
            raw = json.load(f)
        done = {k: set(v) for k, v in raw.items()}
        n_done = sum(1 for cid_done in done.values()
                     if all(l in cid_done for l in layers))
        print(f"  Resuming: {n_done} conversations fully done")

    # Use /models/tmp_encode if available (more space than /tmp)
    for tmp_candidate in [Path("/models/tmp_encode"), Path("/tmp/encode_conv_tmp")]:
        try:
            tmp_candidate.mkdir(parents=True, exist_ok=True)
            tmp_dir = tmp_candidate
            break
        except OSError:
            continue

    timeout = httpx.Timeout(600, connect=10, read=600, pool=30)
    t0 = time.time()
    n_encoded = 0
    n_failed = 0
    total_tokens = 0

    for ci, conv in enumerate(conversations):
        cid = conv.get("conv_id", f"conv_{ci}")

        # Check which layers still need encoding for this conversation
        cid_done = done.get(cid, set())
        remaining_layers = [l for l in layers if l not in cid_done]
        if not remaining_layers:
            continue

        # Build messages
        messages = []
        for turn in conv["turns"]:
            messages.append({"role": "user", "content": turn["user_message"]})
            messages.append({"role": "assistant", "content": turn["assistant_response"]})

        # Temp dir for this conversation's .npy files
        conv_tmp = tmp_dir / cid
        if conv_tmp.exists():
            shutil.rmtree(conv_tmp)

        try:
            payload = {
                "messages": [messages],
                "layers": remaining_layers,
                "mask": "each_turn",
                "skip_tokens": SKIP_TOKENS,
                "max_length": args.max_length,
                "save_dir": str(conv_tmp),
                "return_tokens": True,
            }
            if args.sublayers:
                payload["sublayers"] = True

            with httpx.Client(timeout=timeout,
                              transport=httpx.HTTPTransport(retries=1)) as client:
                r = client.post(f"{args.server}/v1/encode", json=payload,
                                headers={"Connection": "close"})
            r.raise_for_status()
            resp = r.json()

            results = resp.get("results", [])
            if not results:
                print(f"  {cid}: no results")
                n_failed += 1
                continue

            result = results[0]
            spans = result.get("spans", [])

            # Load full-sequence arrays per layer, split by turn spans
            # Store raw hs/res per layer for delta computation
            layer_hs_full = {}  # layer -> full sequence hs array
            layer_res_full = {}

            for layer in remaining_layers:
                layer_key = f"layer_{layer}"
                layer_info = result.get(layer_key, {})
                act_file = layer_info.get("file")
                n_tokens = layer_info.get("n_tokens", 0)

                if not act_file or n_tokens == 0:
                    continue

                # Load and split combined activations
                full_acts = np.load(conv_tmp / act_file)
                turn_dict = split_by_spans(full_acts, spans, SKIP_TOKENS)

                if turn_dict:
                    npz_path = out_dir / f"{cid}_layer{layer}.npz"
                    np.savez(npz_path, **turn_dict)
                    total_tokens += sum(a.shape[0] for a in turn_dict.values())

                # Sublayer components
                if args.sublayers:
                    hs_file = layer_info.get("hs_file")
                    res_file = layer_info.get("res_file")

                    if hs_file:
                        hs_full = np.load(conv_tmp / hs_file)
                        layer_hs_full[layer] = hs_full
                        hs_turns = split_by_spans(hs_full, spans, SKIP_TOKENS)
                        if hs_turns:
                            np.savez(out_dir / f"{cid}_layer{layer}_hs.npz", **hs_turns)

                    if res_file:
                        res_full = np.load(conv_tmp / res_file)
                        layer_res_full[layer] = res_full
                        res_turns = split_by_spans(res_full, spans, SKIP_TOKENS)
                        if res_turns:
                            np.savez(out_dir / f"{cid}_layer{layer}_res.npz", **res_turns)

                cid_done.add(layer)

            # Compute attn/mlp deltas for target layers with predecessors
            if args.sublayers:
                for layer in target_layers:
                    if layer not in layer_hs_full:
                        continue
                    pred = pred_map.get(layer)

                    # MLP delta = hs at this layer
                    mlp_full = layer_hs_full[layer]
                    mlp_turns = split_by_spans(mlp_full, spans, SKIP_TOKENS)
                    if mlp_turns:
                        np.savez(out_dir / f"{cid}_layer{layer}_mlp.npz", **mlp_turns)

                    # Attn delta = res_L - (hs_{L-1} + res_{L-1})
                    if pred is not None and pred in layer_hs_full and pred in layer_res_full:
                        prev_full = layer_hs_full[pred] + layer_res_full[pred]
                        res_l = layer_res_full[layer]
                        # Lengths must match (same conversation, same tokens)
                        n = min(prev_full.shape[0], res_l.shape[0])
                        attn_full = res_l[:n] - prev_full[:n]
                        attn_turns = split_by_spans(attn_full, spans, SKIP_TOKENS)
                        if attn_turns:
                            np.savez(out_dir / f"{cid}_layer{layer}_attn.npz", **attn_turns)

            # Save turn metadata (once per conversation)
            meta_path = out_dir / f"{cid}_meta.json"
            if not meta_path.exists() and spans:
                turn_meta = []
                for ti, span in enumerate(spans):
                    role = span[2] if len(span) > 2 else ("user" if ti % 2 == 0 else "assistant")
                    turn_meta.append({
                        "turn": ti, "role": role,
                        "span_start": span[0], "span_end": span[1],
                    })
                with open(meta_path, "w") as f:
                    json.dump(turn_meta, f)

            done[cid] = cid_done
            n_encoded += 1

        except Exception as e:
            print(f"  FAILED {cid}: {e}")
            n_failed += 1

        finally:
            if conv_tmp.exists():
                shutil.rmtree(conv_tmp, ignore_errors=True)

        # Progress + checkpoint
        if n_encoded % 5 == 0 or ci == total_convos - 1:
            elapsed = time.time() - t0
            rate = n_encoded / elapsed if elapsed > 0 else 0
            fully_done = sum(1 for cid_done in done.values()
                            if all(l in cid_done for l in layers))
            remaining = total_convos - fully_done
            eta = remaining / rate if rate > 0 else 0
            print(f"  {fully_done}/{total_convos} convos "
                  f"({rate:.2f}/s, ETA {eta/60:.1f}m, "
                  f"{total_tokens:,} tokens, failed={n_failed})")
            with open(ckpt_path, "w") as f:
                json.dump({k: list(v) for k, v in done.items()}, f)

    # Summary
    total_size = sum(f.stat().st_size for f in out_dir.glob("*_layer*.npz"))
    print(f"\nDone. {n_encoded} conversations, {total_tokens:,} tokens, "
          f"{total_size/1e9:.1f} GB, {n_failed} failed")
    print(f"Saved to {out_dir}/")

    if fully_done == total_convos:
        ckpt_path.unlink(missing_ok=True)
        print("All conversations complete — checkpoint removed")


if __name__ == "__main__":
    main()
