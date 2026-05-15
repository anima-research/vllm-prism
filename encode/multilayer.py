"""
Multi-layer mean-pooled encoding of emotion stories via probe server.

Sends all stories through /v1/encode with multiple layers and aggregate="mean",
producing one story_vectors_layer{N}.npz per layer in the format expected by
compute_k25_probes.py (arrays keyed by emotion name, each (n_stories, hidden_dim)).

With --sublayers: also saves _attn.npz and _mlp.npz per layer containing the
actual attention delta and MLP/MoE delta at each layer. Automatically adds
predecessor layers to the capture set for delta computation.

Usage (on-node):
  python -u encode/multilayer.py \
    --model k25 \
    --layers 2,8,15,22,28,34,40,41,46,52,58 \
    --server http://localhost:8000 \
    --concurrency 8

  # With sublayer decomposition:
  python -u encode/multilayer.py \
    --model cogito \
    --layers 2,8,15,22,28,34,40,41,46,52,58 \
    --server http://localhost:8000 \
    --concurrency 8 \
    --sublayers
"""

import json
import asyncio
import argparse
import time
import numpy as np
from pathlib import Path
from collections import defaultdict

BASE = Path("/home/athuser/assistant-axis-exp")
SKIP_TOKENS = 1
MAX_LENGTH = 512

MODEL_DIMS = {"cogito": 7168, "k25": 7168, "trinity": 3072, "glm5": 6144}


def load_stories(model):
    """Load emotion stories, return (texts, emotions) lists."""
    stories_path = BASE / "models" / model / "texts" / "stories.json"
    with open(stories_path) as f:
        data = json.load(f)
    texts, emotions = [], []
    for emotion in sorted(data.keys()):
        for story in data[emotion]:
            text = story["text"] if isinstance(story, dict) else story
            texts.append(text)
            emotions.append(emotion)
    return texts, emotions


def compute_sublayer_layers(target_layers, add_predecessors=True):
    """Compute predecessor map for attention delta computation.

    For each target layer L, we need layer L-1's full output to compute:
      attn_delta_L = residual_L - (hs_{L-1} + residual_{L-1})

    If add_predecessors=True, adds L-1 to the capture set (needs server support).
    If add_predecessors=False, only uses predecessors already in target_layers
    (e.g., layer 41's predecessor 40 is already a target).

    Returns (all_layers, target_set, predecessor_map) where predecessor_map
    maps each target layer to its predecessor layer index (only for layers
    where the predecessor is available).
    """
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
            # Predecessor already in target set (e.g., 40→41)
            predecessor_map[l] = pred
    return sorted(all_layers), set(target_layers), predecessor_map


async def encode_batch(client, sem, server_url, batch_texts, layers,
                       save_dir, sublayers=False, max_retries=3):
    """Encode a batch via save_dir (binary), read .npy files, compute means, clean up.

    Returns per_layer dict: {layer: [mean_vec or None, ...]} one per text.
    If sublayers=True, also returns per_layer_hs and per_layer_res dicts
    with the raw hs (MLP delta) and res (post-attn residual) components.
    """
    batch_dir = Path(save_dir)
    batch_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "texts": batch_texts,
        "layers": layers,
        "save_dir": str(batch_dir),
        "skip_tokens": SKIP_TOKENS,
        "max_length": MAX_LENGTH,
    }
    if sublayers:
        payload["sublayers"] = True

    for attempt in range(max_retries):
        try:
            async with sem:
                r = await client.post(f"{server_url}/v1/encode", json=payload)
            resp = r.json()
            if "error" in resp:
                print(f"  ERROR: {resp['error']}")
                if attempt < max_retries - 1:
                    await asyncio.sleep(2 ** attempt)
                    continue
                return None
            break
        except Exception as e:
            if attempt < max_retries - 1:
                await asyncio.sleep(2 ** attempt)
                continue
            print(f"  FAILED after {max_retries} attempts: {e}")
            return None

    # Read .npy files, compute mean per text per layer, delete files
    per_layer = {layer: [] for layer in layers}
    per_layer_hs = {layer: [] for layer in layers} if sublayers else None
    per_layer_res = {layer: [] for layer in layers} if sublayers else None

    for result in resp.get("results", []):
        for layer in layers:
            layer_key = f"layer_{layer}"
            layer_info = result.get(layer_key, {})

            # Combined activations (hs + residual)
            act_file = layer_info.get("file")
            n_tokens = layer_info.get("n_tokens", 0)
            if act_file and n_tokens > 0:
                act_path = batch_dir / act_file
                try:
                    acts = np.load(act_path)  # (n_tokens, hidden_dim)
                    per_layer[layer].append(acts.mean(axis=0))
                    act_path.unlink()
                except Exception:
                    per_layer[layer].append(None)
            else:
                per_layer[layer].append(None)

            # Sublayer components
            if sublayers:
                for comp, comp_dict in [("hs", per_layer_hs), ("res", per_layer_res)]:
                    comp_file = layer_info.get(f"{comp}_file")
                    if comp_file and n_tokens > 0:
                        comp_path = batch_dir / comp_file
                        try:
                            comp_acts = np.load(comp_path)
                            comp_dict[layer].append(comp_acts.mean(axis=0))
                            comp_path.unlink()
                        except Exception:
                            comp_dict[layer].append(None)
                    else:
                        comp_dict[layer].append(None)

        # Delete token file too
        tok_file = result.get("tokens_file")
        if tok_file:
            (batch_dir / tok_file).unlink(missing_ok=True)

    if sublayers:
        return per_layer, per_layer_hs, per_layer_res
    return per_layer


async def run(args):
    target_layers = [int(x) for x in args.layers.split(",")]
    hidden_dim = MODEL_DIMS.get(args.model, 7168)
    if args.output_dir:
        out_dir = Path(args.output_dir)
    else:
        out_dir = BASE / "results" / f"{args.model}_emotions"
    out_dir.mkdir(parents=True, exist_ok=True)

    # For sublayer mode, optionally add predecessor layers
    if args.sublayers:
        add_pred = not args.no_add_predecessors
        all_layers, target_set, pred_map = compute_sublayer_layers(
            target_layers, add_predecessors=add_pred)
        print(f"Sublayer mode: target layers {target_layers}")
        if add_pred:
            print(f"  With predecessors: {all_layers} ({len(all_layers)} total)")
        else:
            have_pred = [l for l in target_layers if l in pred_map]
            print(f"  No extra predecessors (attn deltas available for: {have_pred})")
        layers = all_layers
    else:
        layers = target_layers
        target_set = set(target_layers)
        pred_map = {}

    print(f"Model: {args.model} ({hidden_dim}D)")
    print(f"Layers: {layers} ({len(layers)} layers)")
    print(f"Output: {out_dir}")
    print(f"Concurrency: {args.concurrency}, Batch size: {args.batch_size}")
    print()

    # Load stories
    print("Loading stories...")
    texts, emotions = load_stories(args.model)
    n_texts = len(texts)
    unique_emotions = sorted(set(emotions))
    print(f"  {n_texts} stories, {len(unique_emotions)} emotions")

    # Check which layers already have output files (skip if --resume)
    if args.resume:
        already_done = []
        for layer in target_layers:
            path = out_dir / f"story_vectors_layer{layer}.npz"
            if args.sublayers:
                attn_path = out_dir / f"story_vectors_layer{layer}_attn.npz"
                mlp_path = out_dir / f"story_vectors_layer{layer}_mlp.npz"
                if path.exists() and attn_path.exists() and mlp_path.exists():
                    already_done.append(layer)
            elif path.exists():
                already_done.append(layer)
        if already_done:
            print(f"  Already complete: layers {already_done}")
            target_layers = [l for l in target_layers if l not in already_done]
            if not target_layers:
                print("  All layers done!")
                return
            # Recompute layers needed (with predecessors)
            if args.sublayers:
                layers, target_set, pred_map = compute_sublayer_layers(target_layers)
            else:
                layers = target_layers
                target_set = set(target_layers)
            print(f"  Remaining target layers: {target_layers}")
            print(f"  Capture layers: {layers}")

    # Checkpoint support: resume from last completed text
    ckpt_path = out_dir / "multilayer_checkpoint.json"
    start_idx = 0
    # Per-layer, per-emotion accumulation
    accum = {layer: defaultdict(list) for layer in layers}
    accum_hs = {layer: defaultdict(list) for layer in layers} if args.sublayers else None
    accum_res = {layer: defaultdict(list) for layer in layers} if args.sublayers else None

    if args.resume and ckpt_path.exists():
        with open(ckpt_path) as f:
            ckpt = json.load(f)
        start_idx = ckpt.get("completed", 0)
        # Load partial per-layer npz files
        for layer in layers:
            partial_path = out_dir / f"story_vectors_layer{layer}_partial.npz"
            if partial_path.exists():
                data = np.load(partial_path, allow_pickle=True)
                for emotion in data.keys():
                    accum[layer][emotion] = list(data[emotion])
            if args.sublayers:
                for comp, comp_accum in [("hs", accum_hs), ("res", accum_res)]:
                    partial = out_dir / f"story_vectors_layer{layer}_{comp}_partial.npz"
                    if partial.exists():
                        data = np.load(partial, allow_pickle=True)
                        for emotion in data.keys():
                            comp_accum[layer][emotion] = list(data[emotion])
        print(f"  Resuming from text {start_idx}")

    if start_idx >= n_texts:
        print("  Already complete!")
        return

    # Encode
    print(f"\nEncoding {n_texts - start_idx} texts across {len(layers)} layers "
          f"({'sublayer' if args.sublayers else 'combined'} mode)...")
    t0 = time.time()

    import httpx
    import shutil
    timeout = httpx.Timeout(300, connect=10, read=300, pool=30)
    sem = asyncio.Semaphore(args.concurrency)
    completed = start_idx
    n_retries = 0

    # Temp directory for binary .npy files (cleaned up per-batch)
    # Use /models/tmp_encode if available (more space than /tmp)
    for tmp_candidate in [Path("/models/tmp_encode"), Path("/tmp/encode_multilayer_tmp")]:
        try:
            tmp_candidate.mkdir(parents=True, exist_ok=True)
            tmp_base = tmp_candidate
            break
        except OSError:
            continue

    async with httpx.AsyncClient(timeout=timeout) as client:
        batch_size = args.batch_size
        batch_indices = list(range(start_idx, n_texts, batch_size))
        GROUP_SIZE = args.concurrency * 2

        for group_start in range(0, len(batch_indices), GROUP_SIZE):
            group = batch_indices[group_start:group_start + GROUP_SIZE]

            async def do_batch(bi, batch_start):
                batch_end = min(batch_start + batch_size, n_texts)
                batch_texts = texts[batch_start:batch_end]
                batch_dir = tmp_base / f"batch_{bi:06d}"
                if batch_dir.exists():
                    shutil.rmtree(batch_dir)
                try:
                    result = await encode_batch(
                        client, sem, args.server, batch_texts, layers,
                        save_dir=str(batch_dir), sublayers=args.sublayers)
                except Exception as e:
                    print(f"  Batch {bi} exception: {e}")
                    result = None
                # Clean up batch dir
                if batch_dir.exists():
                    shutil.rmtree(batch_dir, ignore_errors=True)
                return bi, batch_start, batch_end, result

            group_results = await asyncio.gather(*[
                do_batch(group_start + gi, bs)
                for gi, bs in enumerate(group)
            ], return_exceptions=True)

            # Process results in order
            for r in sorted(r for r in group_results if not isinstance(r, Exception)):
                bi, batch_start, batch_end, batch_result = r
                if batch_result is None:
                    n_retries += 1
                    continue

                if args.sublayers:
                    per_layer, per_layer_hs, per_layer_res = batch_result
                else:
                    per_layer = batch_result

                for j in range(batch_end - batch_start):
                    text_idx = batch_start + j
                    emotion = emotions[text_idx]
                    for layer in layers:
                        vec = per_layer[layer][j] if j < len(per_layer[layer]) else None
                        if vec is not None:
                            accum[layer][emotion].append(np.array(vec, dtype=np.float32))
                        if args.sublayers:
                            hs_vec = per_layer_hs[layer][j] if j < len(per_layer_hs[layer]) else None
                            res_vec = per_layer_res[layer][j] if j < len(per_layer_res[layer]) else None
                            if hs_vec is not None:
                                accum_hs[layer][emotion].append(np.array(hs_vec, dtype=np.float32))
                            if res_vec is not None:
                                accum_res[layer][emotion].append(np.array(res_vec, dtype=np.float32))

                completed = batch_end

            # Count exceptions
            for r in group_results:
                if isinstance(r, Exception):
                    print(f"  Group exception: {r}")
                    n_retries += 1

            # Progress
            elapsed = time.time() - t0
            rate = (completed - start_idx) / elapsed if elapsed > 0 else 0
            remaining = (n_texts - completed) / rate if rate > 0 else 0
            n_vecs = sum(len(v) for v in accum[layers[0]].values())
            print(f"  [{completed}/{n_texts}] {n_vecs:,} vectors (layer {layers[0]}), "
                  f"{rate:.0f} texts/s, ETA {remaining/60:.0f}m")

            # Periodic checkpoint
            if completed % (batch_size * 200) < batch_size * GROUP_SIZE:
                with open(ckpt_path, "w") as f:
                    json.dump({"completed": completed}, f)
                for layer in layers:
                    partial_path = out_dir / f"story_vectors_layer{layer}_partial.npz"
                    arrays = {e: np.stack(vecs) for e, vecs in accum[layer].items() if vecs}
                    if arrays:
                        np.savez(partial_path, **arrays)
                    if args.sublayers:
                        for comp, comp_accum in [("hs", accum_hs), ("res", accum_res)]:
                            partial = out_dir / f"story_vectors_layer{layer}_{comp}_partial.npz"
                            arrays = {e: np.stack(vecs)
                                       for e, vecs in comp_accum[layer].items() if vecs}
                            if arrays:
                                np.savez(partial, **arrays)

    elapsed = time.time() - t0
    print(f"\nEncoding done: {completed} texts in {elapsed:.0f}s")
    if n_retries:
        print(f"  ({n_retries} retried batches)")

    # Save per-layer npz files (combined)
    print(f"\nSaving {len(layers)} layer files (combined)...")
    for layer in layers:
        out_path = out_dir / f"story_vectors_layer{layer}.npz"
        arrays = {}
        for emotion in unique_emotions:
            vecs = accum[layer].get(emotion, [])
            if vecs:
                arrays[emotion] = np.stack(vecs)
            else:
                print(f"  WARNING: layer {layer}, emotion '{emotion}' has 0 vectors")
                arrays[emotion] = np.zeros((0, hidden_dim), dtype=np.float32)

        np.savez(out_path, **arrays)
        total_vecs = sum(a.shape[0] for a in arrays.values())
        size_mb = out_path.stat().st_size / 1e6
        print(f"  layer {layer}: {total_vecs:,} vectors, {size_mb:.0f} MB")

    # Save sublayer decomposition (actual attn and mlp deltas)
    if args.sublayers:
        print(f"\nComputing attention and MLP deltas for {len(target_layers)} target layers...")
        for layer in target_layers:
            pred = pred_map.get(layer)

            # MLP delta = hs at this layer (directly the MoE output delta)
            mlp_arrays = {}
            for emotion in unique_emotions:
                vecs = accum_hs[layer].get(emotion, [])
                if vecs:
                    mlp_arrays[emotion] = np.stack(vecs)
                else:
                    mlp_arrays[emotion] = np.zeros((0, hidden_dim), dtype=np.float32)

            # Attention delta = res_L - full_{L-1}
            # full_{L-1} = hs_{L-1} + res_{L-1}
            attn_arrays = {}
            for emotion in unique_emotions:
                res_vecs = accum_res[layer].get(emotion, [])
                if pred is not None:
                    hs_prev = accum_hs[pred].get(emotion, [])
                    res_prev = accum_res[pred].get(emotion, [])
                    if res_vecs and hs_prev and res_prev:
                        n = min(len(res_vecs), len(hs_prev), len(res_prev))
                        res_arr = np.stack(res_vecs[:n])
                        prev_full = np.stack(hs_prev[:n]) + np.stack(res_prev[:n])
                        attn_arrays[emotion] = res_arr - prev_full
                    else:
                        attn_arrays[emotion] = np.zeros((0, hidden_dim), dtype=np.float32)
                else:
                    # Layer 0: residual IS the first attention output
                    # (no previous layer to subtract)
                    if res_vecs:
                        attn_arrays[emotion] = np.stack(res_vecs)
                    else:
                        attn_arrays[emotion] = np.zeros((0, hidden_dim), dtype=np.float32)

            attn_path = out_dir / f"story_vectors_layer{layer}_attn.npz"
            mlp_path = out_dir / f"story_vectors_layer{layer}_mlp.npz"
            np.savez(attn_path, **attn_arrays)
            np.savez(mlp_path, **mlp_arrays)

            attn_total = sum(a.shape[0] for a in attn_arrays.values())
            mlp_total = sum(a.shape[0] for a in mlp_arrays.values())
            attn_mb = attn_path.stat().st_size / 1e6
            mlp_mb = mlp_path.stat().st_size / 1e6
            print(f"  layer {layer}: attn {attn_total:,} vectors ({attn_mb:.0f} MB), "
                  f"mlp {mlp_total:,} vectors ({mlp_mb:.0f} MB)")

        # Also save raw hs and res for reference
        print(f"\nSaving raw hs/res components...")
        for layer in layers:
            for comp, comp_accum in [("hs", accum_hs), ("res", accum_res)]:
                out_path = out_dir / f"story_vectors_layer{layer}_{comp}.npz"
                arrays = {}
                for emotion in unique_emotions:
                    vecs = comp_accum[layer].get(emotion, [])
                    if vecs:
                        arrays[emotion] = np.stack(vecs)
                    else:
                        arrays[emotion] = np.zeros((0, hidden_dim), dtype=np.float32)
                np.savez(out_path, **arrays)

    # Clean up partials and checkpoint
    for layer in layers:
        partial = out_dir / f"story_vectors_layer{layer}_partial.npz"
        partial.unlink(missing_ok=True)
        if args.sublayers:
            for comp in ["hs", "res"]:
                p = out_dir / f"story_vectors_layer{layer}_{comp}_partial.npz"
                p.unlink(missing_ok=True)
    ckpt_path.unlink(missing_ok=True)

    total_size = sum((out_dir / f"story_vectors_layer{l}.npz").stat().st_size
                     for l in layers) / 1e9
    print(f"\nDone. {len(layers)} layers, {total_size:.1f} GB total (combined)")
    if args.sublayers:
        attn_size = sum((out_dir / f"story_vectors_layer{l}_attn.npz").stat().st_size
                        for l in target_layers) / 1e9
        mlp_size = sum((out_dir / f"story_vectors_layer{l}_mlp.npz").stat().st_size
                       for l in target_layers) / 1e9
        print(f"  + {attn_size:.1f} GB attn deltas + {mlp_size:.1f} GB mlp deltas "
              f"({len(target_layers)} target layers)")


def main():
    parser = argparse.ArgumentParser(description="Multi-layer mean-pooled encoding")
    parser.add_argument("--model", required=True, help="Model name (k25, cogito, trinity, glm5)")
    parser.add_argument("--layers", required=True, help="Comma-separated layer indices")
    parser.add_argument("--server", default="http://localhost:8000")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    parser.add_argument("--sublayers", action="store_true",
                        help="Capture attn/mlp deltas separately. Adds predecessor "
                             "layers automatically for delta computation.")
    parser.add_argument("--no-add-predecessors", action="store_true",
                        help="Don't add predecessor layers (use when server can't "
                             "handle extra layers). Attn deltas only computed "
                             "between adjacent captured layers.")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Override output directory (default: BASE/results/{model}_emotions)")
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
