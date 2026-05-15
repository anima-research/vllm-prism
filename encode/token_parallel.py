#!/usr/bin/env python3
"""Token-level activation encoding with streaming disk writes.

Single async process with concurrent HTTP requests against the vLLM probe
server. Writes activations to a pre-allocated memmap file as results arrive,
keeping memory bounded. Supports resume via checkpoint.

Usage (on-node):
  python -u encode/token_parallel.py \
    --dataset authorial --model k25 \
    --server http://localhost:8000 \
    --output /models/k25_tokens/authorial \
    --concurrency 8 --batch-size 32 \
    --tmp-dir /dev/shm
"""

import json, asyncio, argparse, time, os, sys, shutil
import numpy as np
from pathlib import Path

# ═══════════════════════════════════════════════════════════════════════════════
# Dataset configurations
# ═══════════════════════════════════════════════════════════════════════════════

BASE = Path("/home/athuser/assistant-axis-exp")
LAYER = 40
HIDDEN_DIM = 7168
SKIP_TOKENS = 1
MAX_LENGTH = 512
MODEL = "cogito"


def _model_dir():
    return BASE / "models" / MODEL


def load_emotions():
    with open(_model_dir() / "texts/stories.json") as f:
        data = json.load(f)
    texts, meta = [], []
    for emotion, stories in data.items():
        for i, story in enumerate(stories):
            text = story["text"] if isinstance(story, dict) else story
            texts.append(text)
            meta.append({"emotion": emotion, "story_idx": i})
    return texts, meta


def load_authorial():
    with open(BASE / "data/corpora/authorial_labeled.json") as f:
        data = json.load(f)
    texts = [item["text"] for item in data]
    meta = [{"label": item.get("authorial_label", ""),
             "source": item.get("source", ""),
             "title": item.get("title", "")} for item in data]
    return texts, meta


def load_wants_fears():
    texts, meta = [], []
    themes_dir = _model_dir() / "wants_fears/texts"
    for fp in sorted(themes_dir.glob("stories_*.json")):
        theme = fp.stem.replace("stories_", "")
        with open(fp) as f:
            stories = json.load(f)
        for i, story in enumerate(stories):
            text = story["text"] if isinstance(story, dict) else story
            texts.append(text)
            meta.append({"theme": theme, "story_idx": i})
    return texts, meta


def load_narrative_depth():
    texts, meta = [], []
    nd_dir = _model_dir() / "texts/narrative_depth"
    for fp in sorted(nd_dir.glob("stories_*.json")):
        dim = fp.stem.replace("stories_", "")
        if dim.startswith("raw_"):
            continue
        with open(fp) as f:
            data = json.load(f)
        if isinstance(data, dict):
            for level, stories in data.items():
                for i, story in enumerate(stories):
                    text = story["text"] if isinstance(story, dict) else story
                    texts.append(text)
                    meta.append({"dimension": dim, "level": level, "story_idx": i})
        else:
            for i, story in enumerate(data):
                text = story["text"] if isinstance(story, dict) else story
                level = story.get("level", "") if isinstance(story, dict) else ""
                texts.append(text)
                meta.append({"dimension": dim, "level": level, "story_idx": i})
    return texts, meta


def load_genre():
    with open(BASE / "data/corpora/genre_texts.json") as f:
        data = json.load(f)
    texts, meta = [], []
    for genre, passages in data.items():
        for i, passage in enumerate(passages):
            text = passage["text"] if isinstance(passage, dict) else passage
            texts.append(text)
            meta.append({"genre": genre, "passage_idx": i})
    return texts, meta


def load_roles():
    with open(_model_dir() / "texts/role_texts.json") as f:
        data = json.load(f)
    texts, meta = [], []
    for role_name, role_data in data.items():
        responses = role_data if isinstance(role_data, list) else role_data.get("responses", [])
        for i, resp in enumerate(responses):
            text = resp.get("response", resp.get("text", "")) if isinstance(resp, dict) else resp
            question = resp.get("question", "") if isinstance(resp, dict) else ""
            texts.append(text)
            meta.append({"role": role_name, "response_idx": i, "question": question[:100]})
    return texts, meta


DATASETS = {
    "emotions": load_emotions,
    "authorial": load_authorial,
    "wants_fears": load_wants_fears,
    "narrative_depth": load_narrative_depth,
    "genre": load_genre,
    "roles": load_roles,
}


# ═══════════════════════════════════════════════════════════════════════════════
# Streaming encoder — bounded memory, progress output, checkpointing
# ═══════════════════════════════════════════════════════════════════════════════

async def run(args, texts, meta_list):
    import httpx

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "checkpoint.json"

    # ── Resume ──
    start_text = 0
    act_offset = 0
    tok_offset = 0
    boundaries = []      # (act_start, act_end) per text
    tok_boundaries = []  # (tok_start, tok_end) per text
    token_counts = []    # n_tokens per text

    if ckpt_path.exists() and not args.restart:
        with open(ckpt_path) as f:
            ckpt = json.load(f)
        start_text = ckpt["completed_texts"]
        act_offset = ckpt["act_offset"]
        tok_offset = ckpt["tok_offset"]
        boundaries = ckpt["boundaries"]
        tok_boundaries = ckpt["tok_boundaries"]
        token_counts = ckpt["token_counts"]
        print(f"  Resuming from text {start_text} "
              f"({act_offset:,} act tokens, {tok_offset:,} full tokens)")

    if start_text >= len(texts):
        print("  Already complete!")
        return

    # ── Open output files for append ──
    # We write activations and token_ids incrementally as growing files.
    # Each batch appends to the file. On resume we seek to the right offset.
    act_path = out_dir / "activations.bin"  # raw float32
    tok_path = out_dir / "token_ids.bin"    # raw int32

    act_f = open(act_path, "ab" if start_text > 0 else "wb")
    tok_f = open(tok_path, "ab" if start_text > 0 else "wb")

    # ── Encode ──
    timeout = httpx.Timeout(300, connect=10, read=300, pool=30)
    sem = asyncio.Semaphore(args.concurrency)
    tmp_dir = Path(args.tmp_dir) / f"encode_{args.dataset}"

    batch_size = args.batch_size
    n_total = len(texts)
    n_errors = 0
    t0 = time.time()
    texts_since_ckpt = 0

    # Group batches: submit GROUP_SIZE concurrently, process results, repeat.
    # This bounds /dev/shm usage to GROUP_SIZE * batch_size * ~14MB.
    GROUP_SIZE = args.concurrency * 2

    batch_starts = list(range(start_text, n_total, batch_size))

    async with httpx.AsyncClient(timeout=timeout) as client:
        for group_start_idx in range(0, len(batch_starts), GROUP_SIZE):
            group = batch_starts[group_start_idx:group_start_idx + GROUP_SIZE]

            async def do_batch(batch_idx, text_start):
                text_end = min(text_start + batch_size, n_total)
                batch_texts = texts[text_start:text_end]
                batch_dir = tmp_dir / f"b{batch_idx:06d}"
                batch_dir.mkdir(parents=True, exist_ok=True)

                for attempt in range(3):
                    try:
                        async with sem:
                            r = await client.post(
                                f"{args.server}/v1/encode",
                                json={
                                    "texts": batch_texts,
                                    "layers": [LAYER],
                                    "save_dir": str(batch_dir),
                                    "skip_tokens": SKIP_TOKENS,
                                    "max_length": MAX_LENGTH,
                                })
                        resp = r.json()
                        if "error" in resp:
                            if attempt < 2:
                                await asyncio.sleep(2 ** attempt)
                                continue
                            shutil.rmtree(batch_dir, ignore_errors=True)
                            return batch_idx, text_start, text_end, None
                        break
                    except Exception as e:
                        if attempt < 2:
                            await asyncio.sleep(2 ** attempt)
                            continue
                        shutil.rmtree(batch_dir, ignore_errors=True)
                        return batch_idx, text_start, text_end, None

                # Read .npy into memory, clean up immediately
                results = []
                for result in resp.get("results", []):
                    layer_key = f"layer_{LAYER}"
                    layer_info = result.get(layer_key, {})
                    act_file = layer_info.get("file")
                    tok_file = result.get("tokens_file")
                    n_tokens = layer_info.get("n_tokens", 0)

                    acts_data = None
                    toks_data = None
                    if n_tokens > 0 and act_file:
                        act_fpath = batch_dir / act_file
                        if act_fpath.exists():
                            acts_data = np.load(act_fpath)
                        tok_fpath = batch_dir / tok_file if tok_file else None
                        if tok_fpath and tok_fpath.exists():
                            toks_data = np.load(tok_fpath)
                    results.append((n_tokens, acts_data, toks_data))

                shutil.rmtree(batch_dir, ignore_errors=True)
                return batch_idx, text_start, text_end, results

            # Submit group concurrently
            group_results = await asyncio.gather(*[
                do_batch(group_start_idx + gi, bs)
                for gi, bs in enumerate(group)
            ], return_exceptions=True)

            # Process in order — write to disk immediately
            for r in sorted(group_results,
                            key=lambda x: x[0] if not isinstance(x, Exception) else 999999):
                if isinstance(r, Exception):
                    print(f"  ERROR: batch exception: {r}", flush=True)
                    n_errors += 1
                    continue

                batch_idx, text_start, text_end, results = r

                if results is None:
                    n_errors += 1
                    for _ in range(text_end - text_start):
                        boundaries.append([act_offset, act_offset])
                        tok_boundaries.append([tok_offset, tok_offset])
                        token_counts.append(0)
                    continue

                for n_tokens, acts_data, toks_data in results:
                    if n_tokens > 0 and acts_data is not None:
                        # Stream to disk
                        act_f.write(acts_data.astype(np.float32).tobytes())
                        boundaries.append([act_offset, act_offset + acts_data.shape[0]])
                        act_offset += acts_data.shape[0]

                        if toks_data is not None:
                            tok_f.write(toks_data.astype(np.int32).tobytes())
                            tok_boundaries.append([tok_offset, tok_offset + len(toks_data)])
                            tok_offset += len(toks_data)
                        else:
                            fake = np.zeros(acts_data.shape[0] + SKIP_TOKENS, dtype=np.int32)
                            tok_f.write(fake.tobytes())
                            tok_boundaries.append([tok_offset, tok_offset + len(fake)])
                            tok_offset += len(fake)

                        token_counts.append(n_tokens)
                    else:
                        boundaries.append([act_offset, act_offset])
                        tok_boundaries.append([tok_offset, tok_offset])
                        token_counts.append(0)

                texts_since_ckpt += (text_end - text_start)

            # ── Progress ──
            completed = start_text + len(boundaries) - (start_text if start_text == 0 else len(boundaries) - len(token_counts))
            completed = len(boundaries)
            elapsed = time.time() - t0
            rate = (completed - start_text) / elapsed if elapsed > 0 else 0
            remaining = (n_total - completed) / rate / 60 if rate > 0 else 0
            print(f"  [{completed}/{n_total}] {act_offset:,} tokens, "
                  f"{rate:.1f} texts/s, ETA {remaining:.0f}m"
                  f" | /dev/shm {shutil.disk_usage('/dev/shm').used / 1e9:.1f}G",
                  flush=True)

            # ── Checkpoint every ~5000 texts ──
            if texts_since_ckpt >= 5000:
                act_f.flush()
                tok_f.flush()
                with open(ckpt_path, "w") as f:
                    json.dump({
                        "completed_texts": len(boundaries),
                        "act_offset": act_offset,
                        "tok_offset": tok_offset,
                        "boundaries": boundaries,
                        "tok_boundaries": tok_boundaries,
                        "token_counts": token_counts,
                    }, f)
                texts_since_ckpt = 0
                print(f"    [checkpoint saved: {len(boundaries)} texts]", flush=True)

    act_f.close()
    tok_f.close()

    # ── Finalize: prepend .npy header to raw binary (zero extra RAM) ──
    elapsed = time.time() - t0
    n_completed = len(boundaries)
    print(f"\nEncoding done: {n_completed} texts, {act_offset:,} act tokens in "
          f"{elapsed:.0f}s ({(n_completed - start_text)/elapsed:.1f} texts/s)")
    if n_errors:
        print(f"  {n_errors} errors")

    def bin_to_npy(bin_path, npy_path, dtype, shape):
        """Convert raw binary to .npy by prepending header. Streams via dd-like
        copy — never loads the full file into RAM."""
        # Build .npy v1.0 header
        import struct, io
        header_dict = {'descr': np.dtype(dtype).str, 'fortran_order': False, 'shape': shape}
        header_str = str(header_dict)
        # Pad to 64-byte alignment (magic 6 + ver 2 + header_len 2 + header)
        hlen = len(header_str) + 1  # +1 for \n
        pad = 64 - ((10 + hlen) % 64)
        if pad == 64:
            pad = 0
        header_str = header_str + ' ' * pad + '\n'
        header_bytes = header_str.encode('latin1')

        with open(npy_path, 'wb') as out_f:
            # Magic + version
            out_f.write(b'\x93NUMPY\x01\x00')
            # Header length (little-endian uint16)
            out_f.write(struct.pack('<H', len(header_bytes)))
            # Header
            out_f.write(header_bytes)
            # Stream data in 64MB chunks
            chunk = 64 * 1024 * 1024
            with open(bin_path, 'rb') as in_f:
                while True:
                    data = in_f.read(chunk)
                    if not data:
                        break
                    out_f.write(data)
        bin_path.unlink()

    print("Converting to .npy format (streaming, zero extra RAM)...")

    npy_act = out_dir / "activations.npy"
    bin_to_npy(act_path, npy_act, np.float32, (act_offset, HIDDEN_DIM))
    print(f"  activations.npy: {os.path.getsize(npy_act) / 1e9:.1f} GB")

    npy_tok = out_dir / "token_ids.npy"
    bin_to_npy(tok_path, npy_tok, np.int32, (tok_offset,))
    print(f"  token_ids.npy: {os.path.getsize(npy_tok) / 1e6:.1f} MB")

    # boundaries
    np.save(out_dir / "text_boundaries.npy", np.array(boundaries, dtype=np.int64))
    np.save(out_dir / "token_boundaries.npy", np.array(tok_boundaries, dtype=np.int64))

    # metadata
    for i in range(len(meta_list)):
        meta_list[i]["n_tokens"] = token_counts[i] if i < len(token_counts) else 0
        meta_list[i]["text_idx"] = i

    meta_out = {
        "skip_tokens": SKIP_TOKENS,
        "layer": LAYER,
        "hidden_dim": HIDDEN_DIM,
        "n_texts": len(meta_list),
        "n_act_tokens": int(act_offset),
        "n_full_tokens": int(tok_offset),
        "texts": meta_list,
    }
    with open(out_dir / "metadata.json", "w") as f:
        json.dump(meta_out, f)

    # Remove checkpoint
    ckpt_path.unlink(missing_ok=True)

    total_elapsed = time.time() - t0
    print(f"\nDone. {n_completed} texts, {act_offset:,} tokens in {total_elapsed:.0f}s")


def main():
    parser = argparse.ArgumentParser(description="Token-level encoding with streaming writes")
    parser.add_argument("--dataset", required=True, choices=list(DATASETS.keys()))
    parser.add_argument("--model", default="cogito")
    parser.add_argument("--server", default="http://localhost:8000")
    parser.add_argument("--output", required=True)
    parser.add_argument("--concurrency", type=int, default=8,
                        help="Max concurrent HTTP requests")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Texts per HTTP request")
    parser.add_argument("--tmp-dir", default="/dev/shm")
    parser.add_argument("--restart", action="store_true")
    args = parser.parse_args()

    global MODEL, HIDDEN_DIM
    MODEL = args.model
    MODEL_DIMS = {"cogito": 7168, "k25": 7168, "trinity": 3072, "glm5": 6144}
    HIDDEN_DIM = MODEL_DIMS.get(args.model, 7168)

    print(f"Dataset: {args.dataset}")
    print(f"Server: {args.server}")
    print(f"Output: {args.output}")
    print(f"Concurrency: {args.concurrency}, Batch size: {args.batch_size}")

    print("\nLoading texts...")
    texts, meta_list = DATASETS[args.dataset]()
    print(f"  {len(texts)} texts loaded")

    asyncio.run(run(args, texts, meta_list))


if __name__ == "__main__":
    main()
