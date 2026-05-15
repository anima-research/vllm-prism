"""
prism-serve: multi-user vLLM probe server with per-request steering.

Drop-in replacement for vLLM's OpenAI-compatible server with two additions:
per-request activation capture and per-request steering interventions
(steer/suppress/floor/ceil/amplify/pin) on configurable layers. Designed
for 50+ concurrent users at near-native vLLM throughput.

Architecture:
  FastAPI (port 8000)
    → AsyncLLMEngine (TP=N, configurable)
      → prism.steering hooks at probe layers (via vLLM plugin)
        → /dev/shm/ for steering configs + captured activations

Usage:
  # Start on a single node with 8 GPUs:
  prism-serve --model trinity --probes emotions

  # With multiple probe sets:
  prism-serve --model trinity --probes emotions,axis

API:
  POST /v1/chat/completions   — OpenAI-compatible + probe extensions
  POST /v1/completions        — base-model text completion
  POST /v1/encode             — token-level activation capture
  GET  /v1/probes             — list loaded probes
  GET  /v1/config             — full configuration

See docs/API.md for the full endpoint reference.
"""

import argparse
import asyncio
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from prism.steering import (
    ensure_shm_dirs, write_steering_config,
    write_probe_config, cleanup_request, collect_captures,
    collect_projections,
    SHM_ROOT, SHM_PROBES, SHM_PROBE_CONFIG,
)
from prism.model_configs import MODEL_CONFIGS, get_model_config, list_models


# ═══════════════════════════════════════════════════════════════════════════════
# Probe system (reused from probe_server.py)
# ═══════════════════════════════════════════════════════════════════════════════

class ProbeSet:
    """A collection of named linear probes at a specific layer."""

    def __init__(self, name, layer, directions, labels, description="",
                 activation_mean=None):
        self.name = name
        self.layer = layer
        self.labels = labels
        self.n_probes = len(labels)
        self.description = description
        # directions: (n_probes, hidden_dim) normalized
        self.directions_np = directions.astype(np.float32)
        # For torch projection
        self.directions = torch.tensor(directions.T, dtype=torch.float32)
        # Optional centering vector (subtract from activations before projection)
        self.activation_mean = activation_mean.astype(np.float32) if activation_mean is not None else None

    def project(self, hidden_np):
        """Project hidden states onto probe directions.

        If activation_mean is set, subtracts it first to remove baseline offset.

        Args:
            hidden_np: (n_tokens, hidden_dim) float32 numpy array

        Returns:
            (n_tokens, n_probes) float32 numpy array
        """
        h = hidden_np
        if self.activation_mean is not None:
            h = h - self.activation_mean
        return (h @ self.directions_np.T).astype(np.float32)

    def get_direction(self, probe_index):
        """Get a single normalized direction vector as a list (for JSON)."""
        if probe_index >= self.n_probes:
            return None
        return self.directions_np[probe_index].tolist()


def resolve_probe_filter(probes_field: list[str] | None,
                         all_probe_sets: list['ProbeSet'],
                         probe_sets_dict: dict[str, 'ProbeSet']
                         ) -> tuple[bool, list['ProbeSet'], dict[str, list[int] | None]]:
    """Resolve a `probes` request field into filtered probe sets.

    Accepts:
      - null / None → all probes, all labels
      - []          → skip all probes
      - ["emotions", "axis275"] → full probe sets by name
      - ["emotions:afraid", "emotions:angry"] → individual probes
      - mixed: ["emotions:afraid", "axis275"] → afraid from emotions + all of axis275

    Returns:
        (skip_probes, filtered_sets, label_filter)
        - skip_probes: True if no probes should be computed
        - filtered_sets: list of ProbeSet objects to compute
        - label_filter: {set_name: [indices] | None}
          None = all labels in that set, [indices] = only these columns
    """
    if probes_field is None:
        return False, all_probe_sets, {ps.name: None for ps in all_probe_sets}

    if len(probes_field) == 0:
        return True, [], {}

    # Parse entries: "setname" or "setname:label"
    sets_needed = {}  # name -> None (all) or set of label strings
    for entry in probes_field:
        if ":" in entry:
            set_name, label = entry.split(":", 1)
        else:
            set_name, label = entry, None

        if set_name not in probe_sets_dict:
            continue  # silently skip unknown sets

        if set_name not in sets_needed:
            sets_needed[set_name] = None if label is None else {label}
        elif sets_needed[set_name] is None:
            pass  # already requesting all
        elif label is None:
            sets_needed[set_name] = None  # upgrade to all
        else:
            sets_needed[set_name].add(label)

    if not sets_needed:
        return True, [], {}

    filtered_sets = []
    label_filter = {}
    for name, labels_wanted in sets_needed.items():
        ps = probe_sets_dict[name]
        filtered_sets.append(ps)
        if labels_wanted is None:
            label_filter[name] = None
        else:
            indices = [i for i, l in enumerate(ps.labels) if l in labels_wanted]
            label_filter[name] = indices if indices else None

    return False, filtered_sets, label_filter


def load_probes_from_dir(probes_dir: str, model_cfg: dict) -> list[ProbeSet]:
    """Load all probe sets from a directory.

    Looks for files matching {name}_layer{N}.npz or falls back to
    emotion_probes_layer{N}.npz format.
    """
    probes_path = Path(probes_dir)
    probe_sets = []

    # Load activation mean vectors for centering (if available)
    # Convention: activation_mean_layer{N}.npy in the probes directory
    activation_means = {}  # layer -> mean vector
    for mean_file in probes_path.glob("activation_mean_layer*.npy"):
        import re as _re
        m = _re.match(r"activation_mean_layer(\d+)\.npy", mean_file.name)
        if m:
            layer = int(m.group(1))
            activation_means[layer] = np.load(mean_file)
            print(f"  Loaded activation mean for layer {layer} "
                  f"(norm={np.linalg.norm(activation_means[layer]):.1f})")

    # Load emotion probes (legacy format)
    default_layer = model_cfg["default_probe_layer"]
    emotion_path = probes_path / f"emotion_probes_layer{default_layer}.npz"
    if emotion_path.exists():
        try:
            from emotions.config import PILOT_EMOTIONS
        except ImportError:
            PILOT_EMOTIONS = None

        data = np.load(emotion_path)
        if PILOT_EMOTIONS:
            emotions = [e for e in PILOT_EMOTIONS if e in data]
        else:
            emotions = list(data.files)

        vecs = np.stack([data[e] for e in emotions])
        act_mean = activation_means.get(default_layer)
        if act_mean is None:
            # Normalize only if no activation_mean (legacy behavior)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            norms[norms == 0] = 1
            vecs = vecs / norms
        probe_sets.append(ProbeSet("emotions", default_layer, vecs, emotions,
                                   description="171 emotion probes (valence/arousal space)",
                                   activation_mean=act_mean))
        print(f"  Loaded {len(emotions)} emotion probes at layer {default_layer}"
              f" ({'centered' if act_mean is not None else 'normalized'})")

    # Load any {name}_probes_layer{N}.npz files (explicit probe files only)
    import re
    for npz_file in sorted(probes_path.glob("*_probes_layer*.npz")):
        match = re.match(r"(.+)_probes_layer(\d+)\.npz", npz_file.name)
        if not match:
            continue
        name = match.group(1)
        layer = int(match.group(2))

        # Skip emotion probes (already loaded above)
        if name == "emotion":
            continue

        data = np.load(npz_file, allow_pickle=True)
        description = str(data["description"]) if "description" in data else ""
        # Expect either: named arrays (one per probe) or a 'directions' + 'labels' pair
        if "directions" in data and "labels" in data:
            directions = data["directions"]
            labels = list(data["labels"])
        else:
            # Named arrays — skip metadata keys
            skip_keys = {"description", "labels", "directions",
                         "_hook_layers", "__metadata__"}
            labels = [k for k in data.files if k not in skip_keys
                      and data[k].ndim == 1 and data[k].shape[0] > 1]
            directions = np.stack([data[l] for l in labels])

        act_mean = activation_means.get(layer)
        if act_mean is None:
            norms = np.linalg.norm(directions, axis=1, keepdims=True)
            norms[norms == 0] = 1
            directions = directions / norms
        probe_sets.append(ProbeSet(name, layer, directions, labels, description,
                                   activation_mean=act_mean))
        print(f"  Loaded {len(labels)} {name} probes at layer {layer}")

    return probe_sets


# ═══════════════════════════════════════════════════════════════════════════════
# API schemas (same as probe_server.py)
# ═══════════════════════════════════════════════════════════════════════════════

class InterventionConfig(BaseModel):
    type: str = "none"
    probe: Optional[str] = None
    probe_index: Optional[int] = 0
    strength: float = 0.0
    renorm: Optional[bool] = False  # preserve activation norm after steering


# Accept single or array for intervention/steering
InterventionSpec = InterventionConfig | list[InterventionConfig]


class Message(BaseModel):
    role: str
    content: str
    steering: Optional[InterventionSpec] = None


class ChatRequest(BaseModel):
    model: Optional[str] = None
    messages: list[Message]
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = 0.9
    max_tokens: Optional[int] = 1024
    stream: Optional[bool] = True
    probes: Optional[list[str]] = None
    intervention: Optional[InterventionSpec] = None
    # Experiment tracking
    experiment: Optional[str] = None   # experiment ID to tag this request
    tags: Optional[dict] = None        # arbitrary metadata (e.g. {"emotion": "afraid"})


# ═══════════════════════════════════════════════════════════════════════════════
# Steering range computation (adapted from probe_server.py)
# ═══════════════════════════════════════════════════════════════════════════════

def compute_steering_ranges(messages: list[Message], tokenizer,
                            probe_sets: dict[str, ProbeSet],
                            template_kwargs: dict = None):
    """Compute token ranges and resolved directions for historical steering.

    Returns list of dicts:
      [{"start": int, "end": int, "direction": [float], "layer": int,
        "strength": float, "type": str}, ...]
    """
    extra = template_kwargs or {}
    ranges = []

    for i in range(len(messages)):
        msg = messages[i]
        interventions = _normalize_interventions(msg.steering)
        if not interventions:
            continue

        # Compute token boundaries (once per message)
        prefix_msgs = [{"role": m.role, "content": m.content}
                       for m in messages[:i]]
        current_msgs = [{"role": m.role, "content": m.content}
                        for m in messages[:i + 1]]

        if i == 0:
            start_tokens = 0
        else:
            prefix_text = tokenizer.apply_chat_template(
                prefix_msgs, tokenize=False, add_generation_prompt=False,
                **extra)
            start_tokens = len(tokenizer(prefix_text)["input_ids"])

        current_text = tokenizer.apply_chat_template(
            current_msgs, tokenize=False, add_generation_prompt=False,
            **extra)
        end_tokens = len(tokenizer(current_text)["input_ids"])

        # Add a range entry for each intervention on this message
        for ic in interventions:
            ps, idx = _resolve_probe_ref(ic, probe_sets)
            if ps is None or idx >= ps.n_probes:
                continue
            direction = ps.get_direction(idx)
            if direction is None:
                continue
            ranges.append({
                "start": start_tokens,
                "end": end_tokens,
                "direction": direction,
                "layer": ps.layer,
                "strength": ic.strength,
                "type": ic.type,
            })

    return ranges


def _normalize_interventions(spec: Optional[InterventionSpec]) -> list[InterventionConfig]:
    """Normalize single-or-array intervention spec to a list."""
    if spec is None:
        return []
    if isinstance(spec, list):
        return [ic for ic in spec if ic.type != "none"]
    if spec.type == "none":
        return []
    return [spec]


def _resolve_probe_ref(ic: InterventionConfig,
                       probe_sets: dict[str, 'ProbeSet']
                       ) -> tuple['ProbeSet | None', int]:
    """Resolve an intervention's probe reference to (ProbeSet, index).

    Supports both formats:
      - probe="emotions", probe_index=0        → explicit index
      - probe="emotions:afraid"                → label lookup (probe_index ignored)
    """
    probe_name = ic.probe
    probe_index = ic.probe_index or 0

    if probe_name and ":" in probe_name:
        set_name, label = probe_name.split(":", 1)
        ps = probe_sets.get(set_name)
        if ps is None:
            return None, 0
        if label in ps.labels:
            probe_index = ps.labels.index(label)
        else:
            return None, 0
    else:
        ps = probe_sets.get(probe_name)

    return ps, probe_index


def resolve_interventions(spec: Optional[InterventionSpec],
                          probe_sets: dict[str, ProbeSet]) -> list[dict]:
    """Resolve intervention spec (single or array) to concrete directions."""
    results = []
    for ic in _normalize_interventions(spec):
        ps, idx = _resolve_probe_ref(ic, probe_sets)
        if ps is None:
            continue
        direction = ps.get_direction(idx)
        if direction is None:
            continue
        results.append({
            "direction": direction,
            "layer": ps.layer,
            "strength": ic.strength,
            "type": ic.type,
        })
    return results


def _make_sampling_params(temperature=0.7, top_p=0.9, max_tokens=1024):
    """Create SamplingParams with model-specific token bans (e.g. <think>)."""
    from vllm import SamplingParams
    cfg = state.get("model_cfg", {})
    ban_words = cfg.get("ban_words", [])
    kwargs = {}
    if ban_words:
        kwargs["bad_words"] = ban_words
    return SamplingParams(
        temperature=temperature,
        top_p=top_p,
        max_tokens=min(max_tokens, 8192),
        **kwargs,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# FastAPI app
# ═══════════════════════════════════════════════════════════════════════════════

app = FastAPI(title="Probe Server (vLLM)")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
    allow_headers=["*"],
)

# Server state (populated in main())
state = {}


# ═══════════════════════════════════════════════════════════════════════════════
# Experiment tracking helpers
# ═══════════════════════════════════════════════════════════════════════════════

async def _persist_and_cleanup_chat(request_id: str, req, response_text: str,
                                    prompt_token_ids: list,
                                    response_token_ids: list,
                                    t_start: float):
    """Background task: persist chat metadata to SQLite, then cleanup /dev/shm."""
    store = state.get("experiment_store")
    tracker = state.get("request_tracker")
    try:
        n_resp = len(response_token_ids) if response_token_ids else 0
        elapsed_ms = (time.monotonic() - t_start) * 1000
        tps = (n_resp / (elapsed_ms / 1000)) if elapsed_ms > 0 and n_resp > 0 else None

        if store:
            await asyncio.to_thread(
                store.complete_request, request_id,
                response_text=response_text,
                prompt_token_ids=prompt_token_ids,
                response_token_ids=response_token_ids,
                generation_time_ms=elapsed_ms,
                tokens_per_sec=tps,
            )
        if tracker:
            await tracker.request_completed(request_id, n_tokens=n_resp)
    except Exception as e:
        print(f"  [experiment] persist failed for {request_id}: {e}")
        if tracker:
            await tracker.request_failed(request_id)
    finally:
        cleanup_request(request_id)


async def _fail_and_cleanup(request_id: str, error: str = None):
    """Background task: mark request as failed, cleanup /dev/shm."""
    store = state.get("experiment_store")
    tracker = state.get("request_tracker")
    try:
        if store:
            await asyncio.to_thread(store.fail_request, request_id, error)
        if tracker:
            await tracker.request_failed(request_id)
    except Exception as e:
        print(f"  [experiment] fail_request failed for {request_id}: {e}")
    finally:
        cleanup_request(request_id)


async def _track_request_start(request_id: str, endpoint: str, req,
                                messages_json: str = None,
                                intervention_json: str = None):
    """Create initial tracking row + update live tracker."""
    store = state.get("experiment_store")
    tracker = state.get("request_tracker")
    cfg = state.get("model_cfg", {})

    experiment = getattr(req, "experiment", None)
    tags = getattr(req, "tags", None)

    if store:
        await asyncio.to_thread(
            store.create_request, request_id, endpoint,
            experiment_id=experiment,
            messages=messages_json,
            intervention=intervention_json,
            temperature=getattr(req, "temperature", None),
            top_p=getattr(req, "top_p", None),
            max_tokens=getattr(req, "max_tokens", None),
            model_type=state.get("model_type"),
            hidden_dim=cfg.get("hidden_dim"),
            probe_layer=cfg.get("default_probe_layer"),
            tags=json.dumps(tags) if tags else None,
        )
    if tracker:
        await tracker.request_started(request_id, endpoint,
                                      experiment=experiment, tags=tags)


# Track probe file mtimes for hot-reload
_probe_file_mtimes = {}


def reload_probes_if_changed():
    """Check probes directory for new/changed files and reload if needed."""
    probes_dir = state.get("probes_dir")
    model_cfg = state.get("model_cfg")
    if not probes_dir or not model_cfg:
        return False

    probes_path = Path(probes_dir)
    current_mtimes = {}

    # Check legacy emotion probes
    ep = probes_path / f"emotion_probes_layer{model_cfg['default_probe_layer']}.npz"
    if ep.exists():
        current_mtimes[str(ep)] = ep.stat().st_mtime

    # Check all *_probes_layer*.npz
    for f in probes_path.glob("*_probes_layer*.npz"):
        current_mtimes[str(f)] = f.stat().st_mtime

    if current_mtimes == _probe_file_mtimes:
        return False

    # Something changed — reload
    _probe_file_mtimes.clear()
    _probe_file_mtimes.update(current_mtimes)

    probe_sets = load_probes_from_dir(probes_dir, model_cfg)
    probe_sets_dict = {ps.name: ps for ps in probe_sets}
    state["probe_sets"] = probe_sets
    state["probe_sets_dict"] = probe_sets_dict

    hook_layers = state.get("hook_layers", [])
    unhookable = [ps.layer for ps in probe_sets if ps.layer not in hook_layers]
    if unhookable:
        print(f"  WARNING: Probes at layers {unhookable} have no hooks "
              f"(hooked: {hook_layers}). These need a restart.")

    print(f"  Probes reloaded: {[ps.name for ps in probe_sets]}")
    return True


@app.on_event("startup")
async def start_probe_watcher():
    """Background task that watches for new/changed probe files."""
    async def watcher():
        while True:
            await asyncio.sleep(5)  # check every 5 seconds
            try:
                reload_probes_if_changed()
            except Exception as e:
                print(f"  Probe reload error: {e}")
    asyncio.create_task(watcher())


@app.get("/v1/models")
async def list_models():
    return {"object": "list", "data": [
        {"id": state["model_name"], "object": "model", "owned_by": "local"}
    ]}


def _probe_info(ps: ProbeSet) -> dict:
    return {
        "name": ps.name,
        "layer": ps.layer,
        "n_probes": ps.n_probes,
        "labels": ps.labels,
        "description": ps.description,
    }


@app.get("/v1/probes")
async def list_probes():
    return {"probes": [_probe_info(ps) for ps in state["probe_sets"]]}


@app.get("/v1/config")
async def get_config():
    return {
        "model": state["model_name"],
        "model_type": state["model_type"],
        "mode": "vllm",
        "probes": [_probe_info(ps) for ps in state["probe_sets"]],
        "intervention_types": ["none", "steer", "floor", "ceil"],
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Experiment tracking endpoints
# ═══════════════════════════════════════════════════════════════════════════════

class CreateExperimentRequest(BaseModel):
    id: str
    description: Optional[str] = ""
    config: Optional[dict] = None

class UpdateExperimentRequest(BaseModel):
    status: str  # running/completed/failed


@app.post("/v1/experiments")
async def create_experiment(req: CreateExperimentRequest):
    store = state.get("experiment_store")
    if not store:
        return {"error": "Experiment tracking not enabled"}
    await asyncio.to_thread(store.create_experiment, req.id, req.description, req.config)
    return {"id": req.id, "status": "created"}


@app.get("/v1/experiments")
async def list_experiments(status: str = None):
    store = state.get("experiment_store")
    if not store:
        return {"experiments": [], "tracking": False}
    experiments = await asyncio.to_thread(store.list_experiments, status)
    return {"experiments": experiments}


@app.get("/v1/experiments/{experiment_id}")
async def get_experiment(experiment_id: str):
    store = state.get("experiment_store")
    if not store:
        return {"error": "Experiment tracking not enabled"}
    summary = await asyncio.to_thread(store.get_experiment_summary, experiment_id)
    if not summary:
        return {"error": f"Experiment '{experiment_id}' not found"}
    return summary


@app.patch("/v1/experiments/{experiment_id}")
async def update_experiment(experiment_id: str, req: UpdateExperimentRequest):
    store = state.get("experiment_store")
    if not store:
        return {"error": "Experiment tracking not enabled"}
    await asyncio.to_thread(store.update_experiment_status, experiment_id, req.status)
    return {"id": experiment_id, "status": req.status}


@app.get("/v1/experiments/{experiment_id}/requests")
async def list_experiment_requests(experiment_id: str, status: str = None,
                                   limit: int = 100, offset: int = 0):
    store = state.get("experiment_store")
    if not store:
        return {"requests": []}
    requests_list = await asyncio.to_thread(
        store.list_requests, experiment_id, status, limit=limit, offset=offset)
    return {"requests": requests_list, "limit": limit, "offset": offset}


@app.get("/v1/requests/{request_id}")
async def get_request_detail(request_id: str):
    store = state.get("experiment_store")
    if not store:
        return {"error": "Experiment tracking not enabled"}
    result = await asyncio.to_thread(store.get_request, request_id)
    if not result:
        return {"error": f"Request '{request_id}' not found"}
    return result


@app.get("/v1/requests/{request_id}/projections")
async def get_request_projections(request_id: str):
    store = state.get("experiment_store")
    if not store:
        return {"error": "Experiment tracking not enabled"}
    projections = await asyncio.to_thread(store.load_projections, request_id)
    if projections is None:
        return {"error": "No projections found for this request"}
    return {k: v.tolist() for k, v in projections.items()}


@app.get("/v1/requests/{request_id}/activations")
async def get_request_activations(request_id: str):
    store = state.get("experiment_store")
    if not store:
        return {"error": "Experiment tracking not enabled"}
    activations = await asyncio.to_thread(store.load_activations, request_id)
    if activations is None:
        return {"error": "No activations captured for this request"}
    return {k: {"shape": list(v.shape), "dtype": str(v.dtype)}
            for k, v in activations.items()}


@app.get("/v1/status")
async def server_status():
    """Live server status: active queue, experiment progress, recent requests."""
    store = state.get("experiment_store")
    tracker = state.get("request_tracker")

    result = {
        "model": state.get("model_name"),
        "model_type": state.get("model_type"),
        "steering_mode": state.get("steering_mode"),
        "tracking": store is not None,
    }

    if tracker:
        snap = await tracker.snapshot()
        result["queue"] = snap

    if store:
        running_exps = await asyncio.to_thread(store.list_experiments, "running")
        # Add counts for each running experiment
        exp_summaries = []
        for exp in running_exps:
            counts = await asyncio.to_thread(store.count_requests, exp["id"])
            exp_summaries.append({
                "id": exp["id"],
                "description": exp.get("description"),
                **counts,
            })
        result["experiments"] = {"running": exp_summaries}

        total_counts = await asyncio.to_thread(store.count_requests)
        result["total_counts"] = total_counts

    # Merge recent from SQLite + tracker (tracker has encode history not in DB)
    recent_db = []
    if store:
        recent_rows = await asyncio.to_thread(store.list_requests, limit=20)
        recent_db = [
            {"id": r["id"], "experiment": r.get("experiment_id"),
             "status": r["status"], "endpoint": r.get("endpoint"),
             "n_response_tokens": r.get("n_response_tokens"),
             "tokens_per_sec": r.get("tokens_per_sec"),
             "created_at": r.get("created_at")}
            for r in recent_rows
        ]
    recent_tracker = []
    if tracker:
        recent_tracker = [
            {"id": r["id"], "experiment": r.get("experiment"),
             "status": r["status"], "endpoint": r.get("endpoint"),
             "n_response_tokens": r.get("n_tokens"),
             "tokens_per_sec": None,
             "created_at": r.get("completed_at"),
             "elapsed_s": r.get("elapsed_s"),
             "tags": r.get("tags")}
            for r in snap.get("recent", [])
        ]
    # Merge, dedupe by id, sort by time descending
    seen = set()
    merged = []
    for r in recent_tracker + recent_db:
        if r["id"] not in seen:
            seen.add(r["id"])
            merged.append(r)
    merged.sort(key=lambda x: x.get("created_at") or 0, reverse=True)
    result["recent_requests"] = merged[:20]

    return result


class CompletionRequest(BaseModel):
    prompt: str
    model: Optional[str] = None
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = 0.9
    max_tokens: Optional[int] = 1024
    stream: Optional[bool] = True
    probes: Optional[list[str]] = None
    intervention: Optional[InterventionSpec] = None
    # Experiment tracking
    experiment: Optional[str] = None
    tags: Optional[dict] = None


@app.post("/v1/completions")
async def completions(req: CompletionRequest):
    """Text completions (no chat template). For base models like TrueBase."""
    if req.stream:
        return StreamingResponse(
            stream_completion(req), media_type="text/event-stream"
        )
    return {"error": "non-streaming not yet implemented, use stream=true"}


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatRequest):
    if req.stream:
        return StreamingResponse(
            stream_chat(req), media_type="text/event-stream"
        )
    # Non-streaming: collect full response
    chunks = []
    async for chunk in stream_chat(req):
        chunks.append(chunk)
    # Return the last meaningful chunk as a complete response
    return {"error": "non-streaming not yet implemented, use stream=true"}


# ═══════════════════════════════════════════════════════════════════════════════
# Batch encode endpoint — raw activation extraction
# ═══════════════════════════════════════════════════════════════════════════════

class EncodeRequest(BaseModel):
    texts: Optional[list[str]] = None       # raw texts (no template)
    messages: Optional[list[list[Message]]] = None  # list of conversations to encode
    token_ids: Optional[list[list[int]]] = None  # pre-tokenized sequences (no re-tokenization)
    spans: Optional[list[list]] = None      # per-sequence [[start,end] or [start,end,"role"]] boundaries
    layers: Optional[list[int]] = None      # which layers to capture (default: all hooked)
    aggregate: Optional[str] = "mean"       # "mean", "tokens", or "both"
    skip_tokens: Optional[int] = 0          # skip first N tokens (BOS, template markers)
    max_length: Optional[int] = 512         # truncate texts to this length
    project: Optional[list[str]] = None     # probe sets to project onto (e.g. ["emotions"])
    mask: Optional[str] = "all"             # "all", "last_response", "each_response"
    return_tokens: Optional[bool] = False   # include per-token strings in response
    # Experiment tracking (encode only tracked when experiment is set)
    experiment: Optional[str] = None
    tags: Optional[dict] = None
    persist: Optional[bool] = False  # save activations/projections to experiment store (heavy)
    save_dir: Optional[str] = None   # binary save: write per-request .npy files here, skip JSON
    sublayers: Optional[bool] = False  # return hs (MLP/MoE delta) and res (post-attn residual) separately (requires --capture-sublayers)
    intervention: Optional[InterventionSpec] = None  # steering during prefill (for causal analysis)


@app.post("/v1/encode")
async def encode(req: EncodeRequest):
    """Extract hidden states or probe projections for existing texts.

    Accepts either:
      - texts: list of raw strings (no template)
      - messages: list of conversations (applies chat template)

    Returns either:
      - Raw hidden states (default) — for training new probes
      - Probe projections (when project is set) — for analyzing existing text

    No generation — just a forward pass through the prompt.
    """
    engine = state["engine"]
    tokenizer = state["tokenizer"]
    cfg = state["model_cfg"]
    hook_layers = state.get("hook_layers", [40])
    probe_sets_dict = state["probe_sets_dict"]

    # Track in live queue (always, even without experiment tag)
    enc_tracker_id = f"enc-{uuid.uuid4().hex[:12]}"
    tracker = state.get("request_tracker")
    if tracker:
        n_items = len(req.texts or req.messages or req.token_ids or [])
        enc_tags = dict(req.tags) if req.tags else {}
        enc_tags["n_items"] = n_items
        if req.project:
            enc_tags["project"] = req.project
        await tracker.request_started(enc_tracker_id, "encode",
                                      experiment=req.experiment, tags=enc_tags)

    # Clamp max_length to engine's max_model_len (leave room for 1 generated token)
    max_model_len = state.get("max_model_len")
    if max_model_len and req.max_length > max_model_len - 1:
        req.max_length = max_model_len - 1

    # Validate inputs
    if not req.texts and not req.messages and not req.token_ids:
        if tracker:
            await tracker.request_failed(enc_tracker_id)
        return {"error": "Provide 'texts', 'messages', or 'token_ids'"}

    # Determine which layers to capture
    requested_layers = req.layers or hook_layers
    for layer in requested_layers:
        if layer not in hook_layers:
            return {"error": f"Layer {layer} not hooked. Available: {hook_layers}"}

    # Validate project probe names
    if req.project:
        for pname in req.project:
            if pname not in probe_sets_dict:
                return {"error": f"Probe set '{pname}' not loaded. "
                        f"Available: {list(probe_sets_dict.keys())}"}

    # Validate mask
    valid_masks = ("all", "last_response", "each_response", "each_turn")
    if req.mask not in valid_masks:
        return {"error": f"Invalid mask: {req.mask}. Use one of {valid_masks}"}
    if req.mask in ("last_response", "each_response", "each_turn") and not req.messages:
        return {"error": f"mask='{req.mask}' requires 'messages' input "
                f"(not 'texts' or 'token_ids')"}

    # Validate spans
    if req.spans:
        if not req.token_ids:
            return {"error": "spans requires token_ids input"}
        if req.mask != "all":
            return {"error": "spans and mask are mutually exclusive"}
        if len(req.spans) != len(req.token_ids):
            return {"error": f"spans length ({len(req.spans)}) must match "
                    f"token_ids length ({len(req.token_ids)})"}
        for i, span_list in enumerate(req.spans):
            seq_len = len(req.token_ids[i])
            for j, s in enumerate(span_list):
                if len(s) < 2:
                    return {"error": f"spans[{i}][{j}]: need at least [start, end]"}
                start, end = s[0], s[1]
                if not (0 <= start < end <= seq_len):
                    return {"error": f"spans[{i}][{j}]: [{start}, {end}) out of range "
                            f"for sequence of length {seq_len}"}

    # Build prompt strings and compute token masks for response-only modes
    prompts_to_encode = []
    # token_masks[i] = list of (start, end) spans to include in aggregation
    # None means "all tokens" (after skip_tokens)
    token_masks = []

    template_kwargs = {}
    if cfg.get("disable_thinking"):
        kwarg_name = cfg.get("thinking_kwarg", "enable_thinking")
        template_kwargs[kwarg_name] = False

    if req.token_ids:
        # Pre-tokenized: use exact token IDs, no re-tokenization.
        # Guarantees identical positions to generation.
        for i, ids in enumerate(req.token_ids):
            if len(ids) > req.max_length:
                ids = ids[:req.max_length]
            prompts_to_encode.append(ids)
            if req.spans and i < len(req.spans):
                # Client-provided boundaries — convert to (start, end, role) tuples
                span_tuples = []
                for s in req.spans[i]:
                    role = s[2] if len(s) > 2 else "assistant"
                    span_tuples.append((s[0], s[1], role))
                token_masks.append(span_tuples)
            else:
                token_masks.append(None)  # all tokens
    elif req.texts:
        for text in req.texts:
            token_ids = tokenizer(text, truncation=True,
                                  max_length=req.max_length)["input_ids"]
            prompts_to_encode.append(token_ids)
            token_masks.append(None)  # all tokens
    elif req.messages:
        for conv in req.messages:
            msgs = [{"role": m.role, "content": m.content} for m in conv]

            # Full conversation
            full_text = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False,
                **template_kwargs)
            full_ids = tokenizer(full_text, truncation=True,
                                 max_length=req.max_length)["input_ids"]
            prompts_to_encode.append(full_ids)

            if req.mask == "all":
                token_masks.append(None)

            elif req.mask == "last_response":
                # Find the last assistant message boundary
                if msgs[-1]["role"] != "assistant":
                    return {"error": "mask='last_response' requires last message to be assistant"}
                prefix_msgs = msgs[:-1]
                prefix_text = tokenizer.apply_chat_template(
                    prefix_msgs, tokenize=False, add_generation_prompt=True,
                    **template_kwargs)
                prefix_ids = tokenizer(prefix_text, truncation=True,
                                       max_length=req.max_length)["input_ids"]
                # Response tokens: [len(prefix_ids), len(full_ids))
                token_masks.append([(len(prefix_ids), len(full_ids))])

            elif req.mask in ("each_response", "each_turn"):
                # Find message boundaries by tokenizing at each message edge
                spans = []  # list of (start, end, role)
                for msg_idx in range(len(msgs)):
                    role = msgs[msg_idx]["role"]
                    if req.mask == "each_response" and role != "assistant":
                        continue
                    if role == "system":
                        continue  # skip system messages for both modes
                    # Prefix = everything before this message
                    prefix_msgs = msgs[:msg_idx]
                    if not prefix_msgs:
                        # First message — starts at token 0
                        prefix_ids = []
                    else:
                        add_gen = (role == "assistant")
                        prefix_text = tokenizer.apply_chat_template(
                            prefix_msgs, tokenize=False,
                            add_generation_prompt=add_gen,
                            **template_kwargs)
                        prefix_ids = tokenizer(prefix_text, truncation=True,
                                               max_length=req.max_length)["input_ids"]
                    # Up to and including this message
                    turn_msgs = msgs[:msg_idx + 1]
                    turn_text = tokenizer.apply_chat_template(
                        turn_msgs, tokenize=False, add_generation_prompt=False,
                        **template_kwargs)
                    turn_ids = tokenizer(turn_text, truncation=True,
                                         max_length=req.max_length)["input_ids"]
                    spans.append((len(prefix_ids), len(turn_ids), role))
                token_masks.append(spans)

    BATCH_SIZE = 256
    all_results = []
    sampling_params = _make_sampling_params(temperature=0, max_tokens=1)

    for batch_start in range(0, len(prompts_to_encode), BATCH_SIZE):
        batch = prompts_to_encode[batch_start:batch_start + BATCH_SIZE]

        request_ids = []
        # Resolve interventions once per encode call (same for all items)
        enc_interventions = resolve_interventions(req.intervention, probe_sets_dict) if req.intervention else []
        enc_renorm = any(ic.renorm for ic in _normalize_interventions(req.intervention)) if req.intervention else False

        for token_ids in batch:
            rid = f"enc-{uuid.uuid4().hex[:8]}"
            request_ids.append(rid)
            # Write steering config for this request if intervention specified
            if enc_interventions:
                write_steering_config(rid, enc_interventions, [],
                                      renorm=enc_renorm)

        # Submit all concurrently — pass token IDs directly to avoid
        # tokenize→decode→re-tokenize round-trip that can corrupt tokens
        async def drain_one(token_ids, rid):
            try:
                async for _ in engine.generate(
                    prompt={"prompt_token_ids": token_ids},
                    sampling_params=sampling_params,
                    request_id=rid,
                ):
                    pass
            except Exception as e:
                print(f"  Encode failed for {rid} ({len(token_ids)} tokens): {e}")

        await asyncio.gather(*[
            drain_one(token_ids, rid)
            for token_ids, rid in zip(batch, request_ids)
        ])

        # Poll for captures — the GPU→/dev/shm flush happens in the NEXT
        # scheduler step's _update_states, so the file may not exist yet.
        # Wait for the LAST requested layer to appear (the flush writes all
        # layers atomically in one _update_states call), then collect all.
        MAX_CAPTURE_RETRIES = 40
        CAPTURE_POLL_INTERVAL = 0.05  # 50ms between retries → up to 2s total

        # Collect captures
        for batch_idx, rid in enumerate(request_ids):
            global_idx = batch_start + batch_idx
            mask = token_masks[global_idx]

            # Wait for flush: poll the last layer (written last in the batch)
            # Once it exists, all earlier layers are guaranteed to be there too.
            poll_layer = requested_layers[-1]
            for attempt in range(MAX_CAPTURE_RETRIES):
                await asyncio.sleep(CAPTURE_POLL_INTERVAL)
                if collect_captures(rid, poll_layer) is not None:
                    break

            all_captures_raw = {}
            all_captures_hs = {}
            all_captures_res = {}
            for layer in requested_layers:
                all_captures_raw[layer] = collect_captures(rid, layer)
                if req.sublayers:
                    all_captures_hs[layer] = collect_captures(rid, layer, sublayer="hs")
                    all_captures_res[layer] = collect_captures(rid, layer, sublayer="res")

            cleanup_request(rid)

            # ── Binary save path: write .npy files, skip JSON ──
            if req.save_dir:
                _save_path = Path(req.save_dir)
                _save_path.mkdir(parents=True, exist_ok=True)
                result = {}
                for layer in requested_layers:
                    captures = all_captures_raw.get(layer)
                    if captures is None or len(captures) == 0:
                        result[f"layer_{layer}"] = {"n_tokens": 0}
                        continue
                    skip = req.skip_tokens
                    if skip > 0 and len(captures) > skip:
                        captures = captures[skip:]
                    fname = f"{rid}_layer{layer}.npy"
                    np.save(_save_path / fname, captures.astype(np.float32))
                    result[f"layer_{layer}"] = {
                        "n_tokens": int(captures.shape[0]), "file": fname}

                    # Sublayer files: hs = MLP/MoE delta, res = post-attn residual
                    if req.sublayers:
                        for sublabel, sub_dict in [("hs", all_captures_hs),
                                                    ("res", all_captures_res)]:
                            sub_cap = sub_dict.get(layer)
                            if sub_cap is not None and len(sub_cap) > 0:
                                if skip > 0 and len(sub_cap) > skip:
                                    sub_cap = sub_cap[skip:]
                                sub_fname = f"{rid}_layer{layer}_{sublabel}.npy"
                                np.save(_save_path / sub_fname,
                                        sub_cap.astype(np.float32))
                                result[f"layer_{layer}"][f"{sublabel}_file"] = sub_fname

                # Save token IDs (full post-template sequence, int32)
                full_token_ids = prompts_to_encode[global_idx]
                tokens_fname = f"{rid}_tokens.npy"
                np.save(_save_path / tokens_fname,
                        np.array(full_token_ids, dtype=np.int32))
                result["tokens_file"] = tokens_fname
                result["n_tokens_full"] = len(full_token_ids)

                # Save spans if computed (each_response / each_turn / explicit spans)
                if mask and isinstance(mask, list):
                    result["spans"] = [[s[0], s[1], s[2] if len(s) > 2 else "assistant"]
                                       for s in mask]

                all_results.append(result)
                continue  # skip JSON aggregation path below

            def _aggregate_captures(captures_slice, layer):
                """Aggregate a slice of captures into a result dict entry."""
                if captures_slice is None or len(captures_slice) == 0:
                    return None
                if req.project:
                    projections = {}
                    for pname in req.project:
                        ps = probe_sets_dict[pname]
                        if ps.layer != layer:
                            continue
                        proj = ps.project(captures_slice)
                        if req.aggregate == "mean":
                            projections[pname] = proj.mean(axis=0).tolist()
                        elif req.aggregate == "tokens":
                            projections[pname] = proj.tolist()
                        elif req.aggregate == "both":
                            projections[pname] = {
                                "mean": proj.mean(axis=0).tolist(),
                                "tokens": proj.tolist(),
                            }
                        else:
                            projections[pname] = proj.mean(axis=0).tolist()
                    return projections if projections else None
                else:
                    if req.aggregate == "mean":
                        return captures_slice.mean(axis=0).tolist()
                    elif req.aggregate == "tokens":
                        return captures_slice.tolist()
                    elif req.aggregate == "both":
                        return {
                            "mean": captures_slice.mean(axis=0).tolist(),
                            "tokens": captures_slice.tolist(),
                        }
                    else:
                        return captures_slice.mean(axis=0).tolist()

            if (req.mask in ("each_response", "each_turn") or req.spans) and mask:
                # Multiple results per conversation (one per turn)
                for span_tuple in mask:
                    span_start, span_end = span_tuple[0], span_tuple[1]
                    role = span_tuple[2] if len(span_tuple) > 2 else "assistant"
                    result = {"role": role}
                    if req.return_tokens:
                        tid_list = prompts_to_encode[global_idx]
                        result["tokens"] = [
                            tokenizer.decode([t]) for t in
                            tid_list[span_start:span_end]]
                    for layer in requested_layers:
                        captures = all_captures_raw[layer]
                        if captures is None:
                            result[f"layer_{layer}"] = None
                            continue
                        skip = req.skip_tokens
                        adj_start = max(span_start - skip, 0) if skip else span_start
                        adj_end = max(span_end - skip, 0) if skip else span_end
                        if skip > 0 and len(captures) < (span_end - skip):
                            adj_end = len(captures)
                        captures_slice = captures[adj_start:adj_end]
                        result[f"layer_{layer}"] = _aggregate_captures(
                            captures_slice, layer)
                    all_results.append(result)
            else:
                # Single result per input
                result = {}
                if req.return_tokens:
                    tid_list = prompts_to_encode[global_idx]
                    if mask:
                        # last_response: tokens in the masked span
                        span_start, span_end = mask[0]
                        actual_start = max(span_start, req.skip_tokens)
                        result["tokens"] = [
                            tokenizer.decode([t]) for t in
                            tid_list[actual_start:span_end]]
                    else:
                        result["tokens"] = [
                            tokenizer.decode([t]) for t in
                            tid_list[req.skip_tokens:]]
                for layer in requested_layers:
                    captures = all_captures_raw[layer]
                    if captures is None:
                        result[f"layer_{layer}"] = None
                        continue

                    if req.skip_tokens > 0 and len(captures) > req.skip_tokens:
                        captures = captures[req.skip_tokens:]

                    if mask:
                        # last_response: single span, apply after skip_tokens adjustment
                        span_start, span_end = mask[0]
                        skip = req.skip_tokens
                        adj_start = max(span_start - skip, 0) if skip else span_start
                        adj_end = max(span_end - skip, 0) if skip else span_end
                        captures = captures[adj_start:adj_end]

                    result[f"layer_{layer}"] = _aggregate_captures(captures, layer)
                all_results.append(result)

    resp = {
        "results": all_results,
        "layers": requested_layers,
        "aggregate": req.aggregate if not req.save_dir else "binary",
        "project": req.project,
        "mask": req.mask,
        "n_items": len(all_results),
    }
    if req.save_dir:
        resp["save_dir"] = req.save_dir
        total_tokens = sum(
            r.get(f"layer_{requested_layers[0]}", {}).get("n_tokens", 0)
            for r in all_results
        )
        resp["total_tokens"] = total_tokens
    if req.mask in ("each_response", "each_turn") or req.spans:
        resp["note"] = ("n_items is total turns across "
                        "all conversations, not number of conversations. "
                        "Each result includes a 'role' field.")
    # Return token IDs + computed boundaries for client-side token ID bootstrapping
    if req.mask in ("each_response", "each_turn") and req.messages:
        resp["token_ids"] = [list(ids) if not isinstance(ids, list) else ids
                             for ids in prompts_to_encode]
        resp["computed_spans"] = [
            [[s[0], s[1], s[2]] for s in mask] if isinstance(mask, list) else None
            for mask in token_masks
        ]

    # --- Experiment tracking for encode (only when experiment is set) ---
    if req.experiment:
        store = state.get("experiment_store")
        if store:
            enc_request_id = f"enc-{uuid.uuid4().hex[:12]}"
            cfg = state.get("model_cfg", {})
            n_items = len(all_results)
            tags = dict(req.tags) if req.tags else {}
            tags["n_items"] = n_items
            tags["aggregate"] = req.aggregate
            if req.project:
                tags["project"] = req.project
            if req.mask != "all":
                tags["mask"] = req.mask
            try:
                await asyncio.to_thread(
                    store.create_request, enc_request_id, "encode",
                    experiment_id=req.experiment,
                    model_type=state.get("model_type"),
                    hidden_dim=cfg.get("hidden_dim"),
                    probe_layer=cfg.get("default_probe_layer"),
                    tags=json.dumps(tags),
                )
                # Save results only when persist=True (heavy: npz per batch)
                if req.persist and all_results:
                    save_dict = {}
                    for i, result in enumerate(all_results):
                        for layer in requested_layers:
                            key = f"layer_{layer}"
                            if key not in result or result[key] is None:
                                continue
                            val = result[key]
                            if isinstance(val, dict):
                                # Projected: {probe_name: values}
                                for pname, vals in val.items():
                                    arr = np.array(vals, dtype=np.float32)
                                    skey = f"{key}_{pname}_{i}"
                                    save_dict[skey] = arr
                            elif isinstance(val, list):
                                # Raw activations as list
                                arr = np.array(val, dtype=np.float32)
                                skey = f"{key}_{i}"
                                save_dict[skey] = arr
                    if save_dict:
                        if req.project:
                            await asyncio.to_thread(
                                store.save_projections, enc_request_id, save_dict)
                        else:
                            await asyncio.to_thread(
                                store.save_activations, enc_request_id, save_dict)
                await asyncio.to_thread(
                    store.complete_request, enc_request_id,
                    n_prompt_tokens=sum(len(p) for p in prompts_to_encode),
                )
            except Exception as e:
                print(f"  [experiment] encode persist failed: {e}")
            resp["experiment_request_id"] = enc_request_id

    # Mark encode complete in live tracker
    if tracker:
        n_enc_tokens = sum(len(p) for p in prompts_to_encode) if prompts_to_encode else 0
        await tracker.request_completed(enc_tracker_id, n_tokens=n_enc_tokens)

    return resp


# ═══════════════════════════════════════════════════════════════════════════════
# Streaming generation with probes + steering
# ═══════════════════════════════════════════════════════════════════════════════

async def stream_completion(req: CompletionRequest):
    """Stream text completion with probes + optional steering. No chat template."""
    engine = state["engine"]
    tokenizer = state["tokenizer"]
    probe_sets_dict = state["probe_sets_dict"]
    probe_sets = state["probe_sets"]

    request_id = f"req-{uuid.uuid4().hex[:12]}"
    chat_id = f"cmpl-{uuid.uuid4().hex[:8]}"

    # Use prompt directly — no chat template
    prompt_text = req.prompt
    prompt_token_ids = tokenizer(prompt_text)["input_ids"]
    prompt_len_tokens = len(prompt_token_ids)

    # Write steering config (no ranges — base model, no turn history)
    current_interventions = resolve_interventions(req.intervention, probe_sets_dict)
    renorm = any(ic.renorm for ic in _normalize_interventions(req.intervention))
    if current_interventions:
        write_steering_config(request_id, current_interventions, [],
                              renorm=renorm)

    sampling_params = _make_sampling_params(
        temperature=req.temperature or 0.7,
        top_p=req.top_p or 0.9,
        max_tokens=req.max_tokens or 1024,
    )

    # Resolve probe filter: null=all, []=skip, ["emotions"]=subset
    skip_probes, filtered_probes, label_filter = resolve_probe_filter(
        req.probes, probe_sets, probe_sets_dict)

    # --- Experiment tracking: record request start ---
    t_start = time.monotonic()
    intervention_json = (json.dumps([ic.model_dump() for ic in _normalize_interventions(req.intervention)])
                         if req.intervention else None)
    await _track_request_start(request_id, "completion", req,
                               messages_json=json.dumps({"prompt": req.prompt}),
                               intervention_json=intervention_json)

    collected_text = []
    response_token_ids = []
    final_output = None
    _generation_failed = False
    try:
        results_generator = engine.generate(
            prompt=prompt_text,
            sampling_params=sampling_params,
            request_id=request_id,
        )

        async for result in results_generator:
            final_output = result
            if result.outputs:
                output = result.outputs[0]
                new_text = output.text
                if len(new_text) > len("".join(collected_text)):
                    delta = new_text[len("".join(collected_text)):]
                    collected_text.append(delta)
                    chunk = {
                        "id": chat_id,
                        "object": "text_completion.chunk",
                        "created": int(time.time()),
                        "model": state["model_name"],
                        "choices": [{"index": 0,
                                     "text": delta,
                                     "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"

        # Get response token IDs from generation output
        if final_output and final_output.outputs:
            response_token_ids = list(final_output.outputs[0].token_ids)
            while (response_token_ids and
                   response_token_ids[-1] in tokenizer.all_special_ids):
                response_token_ids.pop()
        else:
            response_text = "".join(collected_text)
            response_token_ids = tokenizer.encode(response_text,
                                                  add_special_tokens=False)

        if skip_probes:
            # Fast path: no probes, but include token IDs for client-side reprobe
            steered = [ic.model_dump() for ic in _normalize_interventions(req.intervention)] or None
            skip_chunk = {
                'id': chat_id,
                'object': 'text_completion.chunk',
                'choices': [{'index': 0, 'text': '', 'finish_reason': 'stop'}],
                'probe_status': 'skipped',
                'prompt_token_ids': list(prompt_token_ids),
                'response_token_ids': list(response_token_ids),
                'intervention_applied': steered,
            }
            yield f"data: {json.dumps(skip_chunk)}\n\n"
            yield "data: [DONE]\n\n"
        else:
            # Signal text is done, probes computing
            yield f"data: {json.dumps({'id': chat_id, 'object': 'text_completion.chunk', 'choices': [{'index': 0, 'text': '', 'finish_reason': 'stop'}], 'probe_status': 'computing'})}\n\n"

            # Inline capture during generation is unreliable with piecewise
            # CUDA graphs. Clients should call /v1/encode with token_ids.
            response_probes = {}
            response_labels = {}

            response_tokens = [tokenizer.decode([tid])
                               for tid in response_token_ids]
            n_resp = len(response_token_ids)
            for pname in response_probes:
                if len(response_probes[pname]) > n_resp:
                    response_probes[pname] = response_probes[pname][:n_resp]

            steered = [ic.model_dump() for ic in _normalize_interventions(req.intervention)] or None
            probe_chunk = {
                "id": chat_id,
                "object": "text_completion.chunk",
                "created": int(time.time()),
                "model": state["model_name"],
                "choices": [{"index": 0, "text": "", "finish_reason": None}],
                "token_probes": response_probes,
                "response_tokens": response_tokens,
                "probe_names": response_labels,
                "probe_status": "complete",
                "generation_mode": "steered" if steered else "vllm",
                "intervention_applied": steered,
                "prompt_token_ids": list(prompt_token_ids),
                "response_token_ids": list(response_token_ids),
            }
            yield f"data: {json.dumps(probe_chunk)}\n\n"
            yield "data: [DONE]\n\n"

    except Exception:
        _generation_failed = True
        raise

    finally:
        if _generation_failed:
            asyncio.create_task(_fail_and_cleanup(request_id, "generation_error"))
        else:
            resp_text = "".join(collected_text)
            asyncio.create_task(_persist_and_cleanup_chat(
                request_id, req, resp_text,
                prompt_token_ids=list(prompt_token_ids),
                response_token_ids=response_token_ids,
                t_start=t_start,
            ))


async def _reprobe_response(prompt_token_ids, response_token_ids,
                            filtered_probes, label_filter,
                            prompt_len_tokens):
    """Re-encode conversation to get per-token probe projections.

    Calls the /v1/encode endpoint internally via HTTP loopback.
    This is simple and reliable — the encode endpoint is proven to work.
    """
    import httpx

    tokenizer = state["tokenizer"]

    # Decode the tokens back to text for the encode endpoint
    # (encode endpoint accepts texts, not token IDs)
    full_ids = list(prompt_token_ids) + list(response_token_ids)
    full_text = tokenizer.decode(full_ids, skip_special_tokens=False)

    # Build probe set names for projection
    probe_names = [ps.name for ps in filtered_probes]
    if not probe_names:
        return {}, {}

    # Call encode endpoint via loopback
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(
                "http://127.0.0.1:8000/v1/encode",
                json={
                    "texts": [full_text],
                    "layers": [filtered_probes[0].layer],
                    "aggregate": "tokens",
                    "skip_tokens": 1,
                    "project": probe_names,
                    "max_length": len(full_ids) + 16,
                })
            data = resp.json()
    except Exception as e:
        print(f"  [reprobe] encode call failed: {e}")
        return {}, {}

    results = data.get("results", [])
    if not results:
        return {}, {}

    response_probes = {}
    response_labels = {}
    layer_key = f"layer_{filtered_probes[0].layer}"

    r0 = results[0].get(layer_key, {})
    if not r0:
        # Try alternate key format
        r0 = results[0].get(f"layer{filtered_probes[0].layer}", {})

    for ps in filtered_probes:
        projections = r0.get(ps.name)
        if projections is None:
            continue

        # projections is (n_tokens, n_probes) list
        proj_array = np.array(projections, dtype=np.float32)

        # Trim to response tokens only
        if prompt_len_tokens < len(proj_array):
            response_proj = proj_array[prompt_len_tokens:]
        else:
            response_proj = proj_array

        # Apply label filter
        indices = label_filter.get(ps.name)
        if indices is not None:
            response_proj = response_proj[:, indices]
            response_labels[ps.name] = [ps.labels[i] for i in indices]
        else:
            response_labels[ps.name] = ps.labels

        response_probes[ps.name] = response_proj.tolist()

    return response_probes, response_labels


async def stream_chat(req: ChatRequest):
    """Stream text from vLLM, then send probe data."""
    engine = state["engine"]
    tokenizer = state["tokenizer"]
    probe_sets_dict = state["probe_sets_dict"]
    probe_sets = state["probe_sets"]
    cfg = state["model_cfg"]

    request_id = f"req-{uuid.uuid4().hex[:12]}"
    chat_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"

    # Build messages for vLLM
    messages = [{"role": m.role, "content": m.content} for m in req.messages]

    # Apply chat template
    template_kwargs = {}
    if cfg.get("disable_thinking"):
        kwarg_name = cfg.get("thinking_kwarg", "enable_thinking")
        template_kwargs[kwarg_name] = False

    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        **template_kwargs)

    # Compute prompt length for splitting probes later
    prompt_token_ids = tokenizer(prompt_text)["input_ids"]
    prompt_len_tokens = len(prompt_token_ids)

    # --- Write steering config ---
    current_interventions = resolve_interventions(req.intervention, probe_sets_dict)
    steering_ranges = compute_steering_ranges(
        req.messages, tokenizer, probe_sets_dict, template_kwargs)

    renorm = any(ic.renorm for ic in _normalize_interventions(req.intervention))
    if current_interventions or steering_ranges:
        write_steering_config(request_id, current_interventions, steering_ranges,
                              renorm=renorm)

    # --- Submit to vLLM ---
    sampling_params = _make_sampling_params(
        temperature=req.temperature or 0.7,
        top_p=req.top_p or 0.9,
        max_tokens=req.max_tokens or 1024,
    )

    # Resolve probe filter: null=all, []=skip, ["emotions"]=subset,
    # ["emotions:afraid","emotions:angry"]=individual probes
    skip_probes, filtered_probes, label_filter = resolve_probe_filter(
        req.probes, probe_sets, probe_sets_dict)

    # Chat probes come from auto-reprobe (no inline capture needed during generation).

    # --- Experiment tracking: record request start ---
    t_start = time.monotonic()
    intervention_json = (json.dumps([ic.model_dump() for ic in _normalize_interventions(req.intervention)])
                         if req.intervention else None)
    messages_json = json.dumps(messages)
    await _track_request_start(request_id, "chat", req,
                               messages_json=messages_json,
                               intervention_json=intervention_json)

    # Stream results from the engine
    collected_text = []
    response_token_ids = []
    _generation_failed = False
    try:
        results_generator = engine.generate(
            prompt=prompt_text,
            sampling_params=sampling_params,
            request_id=request_id,
        )

        final_output = None
        async for result in results_generator:
            final_output = result
            # Get the latest text
            if result.outputs:
                output = result.outputs[0]
                new_text = output.text
                # Only send the new portion
                if len(new_text) > len("".join(collected_text)):
                    delta = new_text[len("".join(collected_text)):]
                    collected_text.append(delta)

                    chunk = {
                        "id": chat_id,
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": state["model_name"],
                        "choices": [{"index": 0,
                                     "delta": {"content": delta},
                                     "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"

        # Get response token IDs from generation output
        if final_output and final_output.outputs:
            response_token_ids = list(final_output.outputs[0].token_ids)
            while (response_token_ids and
                   response_token_ids[-1] in tokenizer.all_special_ids):
                response_token_ids.pop()
        else:
            response_text = "".join(collected_text)
            response_token_ids = tokenizer.encode(response_text,
                                                  add_special_tokens=False)

        if skip_probes:
            # Fast path: no probes, but include token IDs for client-side reprobe
            steered = [ic.model_dump() for ic in _normalize_interventions(req.intervention)] or None
            skip_chunk = {
                'id': chat_id,
                'object': 'chat.completion.chunk',
                'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}],
                'probe_status': 'skipped',
                'prompt_token_ids': list(prompt_token_ids),
                'response_token_ids': list(response_token_ids),
                'intervention_applied': steered,
            }
            yield f"data: {json.dumps(skip_chunk)}\n\n"
            yield "data: [DONE]\n\n"
        else:
            # Signal text is done, probes computing
            yield f"data: {json.dumps({'id': chat_id, 'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}], 'probe_status': 'computing'})}\n\n"

            # --- Collect probe data via auto-reprobe ---
            # Re-encode the full conversation to get per-token projections.
            # This is a single prefill pass (~0.04s for 100 tokens) that runs
            # at full GPU speed. The generation itself ran without any probe
            # overhead (90 tok/s with CUDA graphs).

            response_probes = {}
            response_tokens = None
            response_labels = {}

            # Auto-reprobe disabled: causes engine instability with
            # piecewise CUDA graphs (custom op CPU transfer crashes engine).
            # Clients should call /v1/encode with token_ids for probes.
            response_probes = {}
            response_labels = {}

            # Build response token strings for the frontend
            response_tokens = [tokenizer.decode([tid])
                               for tid in response_token_ids]
            n_resp = len(response_token_ids)
            for pname in response_probes:
                if len(response_probes[pname]) > n_resp:
                    response_probes[pname] = response_probes[pname][:n_resp]

            # Send probe data
            steered = [ic.model_dump() for ic in _normalize_interventions(req.intervention)] or None
            probe_chunk = {
                "id": chat_id,
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": state["model_name"],
                "choices": [{"index": 0, "delta": {}, "finish_reason": None}],
                "token_probes": response_probes,
                "response_tokens": response_tokens,
                "probe_names": response_labels,
                "probe_status": "complete",
                "generation_mode": "steered" if steered else "vllm",
                "intervention_applied": steered,
                "prompt_token_ids": list(prompt_token_ids),
                "response_token_ids": list(response_token_ids),
            }
            yield f"data: {json.dumps(probe_chunk)}\n\n"
            yield "data: [DONE]\n\n"

    except Exception:
        _generation_failed = True
        raise

    finally:
        # Persist metadata + cleanup /dev/shm (async, never blocks response)
        if _generation_failed:
            asyncio.create_task(_fail_and_cleanup(request_id, "generation_error"))
        else:
            resp_text = "".join(collected_text)
            resp_tids = response_token_ids
            asyncio.create_task(_persist_and_cleanup_chat(
                request_id, req, resp_text,
                prompt_token_ids=list(prompt_token_ids),
                response_token_ids=resp_tids,
                t_start=t_start,
            ))


# ═══════════════════════════════════════════════════════════════════════════════
# Engine initialization and batch manifest monkey-patch
# ═══════════════════════════════════════════════════════════════════════════════

def init_engine(model_path: str, cfg: dict, architecture: str):
    """Initialize vLLM AsyncLLM (V1) with the steered model subclass."""
    from prism.steering import register_steered_model

    # Register the custom model subclass BEFORE engine init
    register_steered_model(architecture)

    # vLLM 0.12+ uses V1 engine (AsyncLLM) by default
    try:
        from vllm import AsyncLLMEngine as EngineClass
        engine_factory = "AsyncLLMEngine"
    except ImportError:
        from vllm.v1.engine.async_llm import AsyncLLM as EngineClass
        engine_factory = "AsyncLLM"

    extra = cfg.get("extra_engine_args", {})
    # Custom op splitting points for piecewise CUDA graphs.
    # apply_steering is the single splitting point per hooked layer.
    vllm_splits = [
        "vllm::unified_attention",
        "vllm::unified_attention_with_output",
        "vllm::unified_mla_attention",
        "vllm::unified_mla_attention_with_output",
        "vllm::mamba_mixer2",
        "vllm::mamba_mixer",
        "vllm::short_conv",
        "vllm::linear_attention",
        "vllm::plamo2_mamba_mixer",
        "vllm::gdn_attention_core",
        "vllm::kda_attention",
        "vllm::sparse_attn_indexer",
        "vllm::rocm_aiter_sparse_attn_indexer",
        "vllm::unified_kv_cache_update",
        "probe_server::apply_steering",
    ]
    common_kwargs = dict(
        model=model_path,
        tensor_parallel_size=cfg["tp_size"],
        trust_remote_code=cfg.get("trust_remote_code", True),
        gpu_memory_utilization=cfg.get("gpu_memory_utilization", 0.85),
        enable_prefix_caching=False,
        dtype="bfloat16",
        compilation_config={
            "splitting_ops": vllm_splits,
            # Inductor-level partitioning (torch >= 2.9) uses a different
            # splitting mechanism that may avoid the tensor count mismatch
            # in piecewise CUDA graphs on vLLM 0.16. Set env var to enable.
            **({"use_inductor_graph_partition": True}
               if os.environ.get("PROBE_INDUCTOR_PARTITION") else {}),
        },
        **extra,
    )
    if cfg.get("max_model_len"):
        common_kwargs["max_model_len"] = cfg["max_model_len"]

    try:
        from vllm import AsyncEngineArgs
        engine_args = AsyncEngineArgs(**common_kwargs)
        print(f"  Initializing {engine_factory} "
              f"(TP={cfg['tp_size']}, CUDA graphs)...")
        engine = EngineClass.from_engine_args(engine_args)
    except TypeError:
        from vllm import EngineArgs
        engine_args = EngineArgs(**common_kwargs)
        print(f"  Initializing {engine_factory} "
              f"(TP={cfg['tp_size']}, CUDA graphs)...")
        engine = EngineClass.from_engine_args(engine_args)

    print(f"  Engine ready ({engine_factory})")
    return engine


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Multi-user probe server (vLLM)")
    parser.add_argument("--model", required=True,
                        choices=list_models())
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--architecture", default=None,
                        help="Model architecture name (auto-detected if not set)")
    parser.add_argument("--probes", default="emotions",
                        help="Comma-separated probe sets to load: emotions,axis")
    parser.add_argument("--probes-dir", default=None,
                        help="Directory containing probe .npz files "
                             "(default: probes/{model})")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--tp", type=int, default=None,
                        help="Tensor parallel size (default: from model config)")
    parser.add_argument("--max-model-len", type=int, default=None,
                        help="Max sequence length (default: from model config)")
    parser.add_argument("--capture-layers", default=None,
                        help="Comma-separated layers to hook for capture "
                             "(default: probe layers only). "
                             "E.g. '10,20,30,40,48,56' for 6-layer extraction.")
    parser.add_argument("--capture-sublayers", action="store_true",
                        help="Capture post-attn and post-mlp activations separately "
                             "(in addition to combined). For hs_residual models only.")
    args = parser.parse_args()

    cfg = get_model_config(args.model)
    model_path = args.model_path or cfg["path"]
    architecture = args.architecture or cfg["architecture"]
    if args.tp is not None:
        cfg["tp_size"] = args.tp
    if args.max_model_len is not None:
        cfg["max_model_len"] = args.max_model_len

    # Default probes-dir to probes/{model}
    if args.probes_dir is None:
        args.probes_dir = f"probes/{args.model}"
        print(f"Using default probes dir: {args.probes_dir}")

    # --- Setup /dev/shm/ ---
    ensure_shm_dirs()

    # --- Load probes ---
    print("Loading probes...")
    probe_sets = load_probes_from_dir(args.probes_dir, cfg)
    if not probe_sets:
        print("WARNING: No probes loaded!")

    probe_sets_dict = {ps.name: ps for ps in probe_sets}

    # Determine which layers need hooks
    probe_layers = sorted(set(ps.layer for ps in probe_sets))
    if args.capture_layers:
        extra_layers = [int(x) for x in args.capture_layers.split(",")]
        hook_layers = sorted(set(probe_layers + extra_layers))
    else:
        hook_layers = probe_layers or [cfg["default_probe_layer"]]
    print(f"  Hook layers: {hook_layers}"
          f" (probe: {probe_layers}, extra: "
          f"{sorted(set(hook_layers) - set(probe_layers))})")

    # Set steering mode before registration
    from prism.steering import set_steering_mode
    set_steering_mode("inline")

    # Write probe config for the model wrapper to read
    probe_dir_data = None
    if probe_sets:
        # Package probe directions for GPU-mode workers
        all_directions = []
        all_labels = []
        for ps in probe_sets:
            all_directions.append(ps.directions_np)
            all_labels.extend(ps.labels)
        combined = np.concatenate(all_directions, axis=0)
        probe_dir_data = {
            "directions": combined,
            "labels": np.array(all_labels, dtype=str),
        }
        # Include activation means if present
        for ps in probe_sets:
            if ps.activation_mean is not None:
                probe_dir_data[f"activation_mean_layer{ps.layer}"] = ps.activation_mean
        # Include per-set offset info for result splitting
        offset = 0
        for ps in probe_sets:
            probe_dir_data[f"offset_{ps.name}"] = np.array([offset])
            probe_dir_data[f"count_{ps.name}"] = np.array([ps.n_probes])
            offset += ps.n_probes

    # Include hidden_dim in probe config for GPU-mode workers
    write_probe_config(hook_layers, architectures=[architecture],
                       probe_directions=probe_dir_data,
                       probe_layers=probe_layers)
    # Also write hidden_dim and capture_sublayers to the JSON config
    try:
        pc = json.loads(SHM_PROBE_CONFIG.read_text())
        pc["hidden_dim"] = cfg.get("hidden_dim", cfg.get("hidden_size"))
        if args.capture_sublayers:
            pc["capture_sublayers"] = True
        SHM_PROBE_CONFIG.write_text(json.dumps(pc))
    except Exception:
        pass
    if probe_dir_data is not None:
        print(f"  Written {combined.shape[0]} probe directions to /dev/shm/ "
              f"for GPU-mode workers")

    # --- Load tokenizer ---
    print(f"Loading tokenizer from {model_path}...")
    from vllm.tokenizers import get_tokenizer
    tokenizer = get_tokenizer(
        model_path, trust_remote_code=cfg.get("trust_remote_code", True))
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Override chat template if configured. Accepts absolute paths or paths
    # relative to the current working directory.
    if cfg.get("chat_template"):
        tmpl_path = cfg["chat_template"]
        if not os.path.isabs(tmpl_path):
            tmpl_path = os.path.abspath(tmpl_path)
        if os.path.isfile(tmpl_path):
            with open(tmpl_path) as f:
                tokenizer.chat_template = f.read()
            print(f"  Overrode chat template from {tmpl_path}")
        else:
            print(f"  WARNING: chat_template not found at {tmpl_path}")

    # --- Initialize vLLM engine ---
    print(f"\n=== vLLM MODE (TP={cfg['tp_size']}, inline steering) ===")
    engine = init_engine(model_path, cfg, architecture)

    # Batch manifest is handled by the model subclass's monkey-patch
    # on GPUModelRunner._update_states (runs in each worker process)

    # --- Determine effective max_model_len for input clamping ---
    max_model_len = cfg.get("max_model_len")
    if max_model_len is None:
        for _getter in [
            lambda: engine.engine.model_config.max_model_len,
            lambda: engine.model_config.max_model_len,
        ]:
            try:
                max_model_len = _getter()
                break
            except (AttributeError, TypeError):
                continue
    if max_model_len:
        print(f"  Effective max_model_len: {max_model_len}")

    # --- Initialize experiment tracking ---
    try:
        from experiment_store import ExperimentStore, RequestTracker
        exp_dir = Path(__file__).resolve().parent.parent / "models" / args.model / "experiments"
        experiment_store = ExperimentStore(base_dir=exp_dir)
        request_tracker = RequestTracker()
        print(f"  Experiment store: {exp_dir}")
    except ImportError:
        experiment_store = None
        request_tracker = None
        print("  Experiment store: not available (experiment_store module not found)")

    # --- Store state ---
    state.update({
        "engine": engine,
        "tokenizer": tokenizer,
        "model_name": f"{args.model}-probed",
        "model_type": args.model,
        "model_cfg": cfg,
        "probe_sets": probe_sets,
        "probe_sets_dict": probe_sets_dict,
        "hook_layers": hook_layers,
        "probes_dir": args.probes_dir,
        "max_model_len": max_model_len,
        "steering_mode": "inline",
        "experiment_store": experiment_store,
        "request_tracker": request_tracker,
    })

    # Initialize probe file mtimes for hot-reload tracking
    reload_probes_if_changed()

    # Mount frontend
    frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
    if frontend_dir.is_dir():
        app.mount("/frontend", StaticFiles(directory=str(frontend_dir),
                                           html=True), name="frontend")

    print(f"\nServing on http://{args.host}:{args.port}")
    print(f"  Model: {args.model} ({model_path})")
    print(f"  Architecture: {architecture}")
    print(f"  Mode: vLLM (TP={cfg['tp_size']}, CUDA graphs, inline steering)")
    print(f"  Probes: {[ps.name for ps in probe_sets]}")
    print(f"  Hook layers: {hook_layers}")
    print(f"  Concurrent users: unlimited (vLLM continuous batching)")
    print(f"\n  POST /v1/chat/completions  — chat with probes + steering")
    print(f"  POST /v1/encode            — batch activation extraction")
    print(f"  GET  /v1/probes")
    print(f"  GET  /v1/config")
    print(f"  GET  /v1/status            — live queue + experiment progress")
    print(f"  POST /v1/experiments       — create/list experiments")
    print(f"  GET  /v1/requests/{{id}}     — request details + activations")
    if frontend_dir.is_dir():
        print(f"  Frontend: http://{args.host}:{args.port}/frontend/")

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
