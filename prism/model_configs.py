"""
Model registry for prism-serve.

Each entry describes how to launch a model under vLLM with the prism
steering plugin. Paths are stored as basenames and resolved against
``PRISM_MODELS_DIR`` (default ``/models``) at access time, so a deployment
on a different host only needs to set the env var.

Override the directory:
    export PRISM_MODELS_DIR=/data/weights
    prism-serve --model trinity

Add a new model: append an entry below, or load extras from a JSON file:
    export PRISM_EXTRA_MODELS=/etc/prism/models.json

The JSON file is merged on top of the built-in registry, so it can either
add new models or override fields on existing ones.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

# ─── Path resolution ──────────────────────────────────────────────────────────

MODELS_DIR = Path(os.environ.get("PRISM_MODELS_DIR", "/models"))


def resolve_model_path(rel_or_abs: str) -> str:
    """Resolve a config ``path`` against MODELS_DIR if it's not absolute."""
    p = Path(rel_or_abs)
    if p.is_absolute():
        return str(p)
    return str(MODELS_DIR / p)


# ─── Built-in registry ────────────────────────────────────────────────────────
#
# Required fields:
#   path                  Basename under MODELS_DIR, or absolute path.
#   architecture          vLLM architecture class name (registered by plugin).
#   n_layers              Total decoder layer count.
#   hidden_dim            Residual stream width.
#   default_probe_layer   Layer index for probe capture if none requested.
#   tp_size               Tensor-parallel degree.
#
# Optional fields:
#   disable_thinking      If True, suppress <think>...</think> with a template arg.
#   thinking_kwarg        Template variable name for the thinking toggle
#                         (e.g. "thinking" for Kimi/DSv3.1, "enable_thinking" for Qwen).
#                         Defaults to "enable_thinking".
#   trust_remote_code     Pass-through to vLLM. Default True.
#   gpu_memory_utilization Pass-through to vLLM. Default 0.90.
#   chat_template         Path to a custom chat template (Jinja).
#   extra_engine_args     Dict merged into AsyncEngineArgs at init time.

MODEL_CONFIGS: dict[str, dict[str, Any]] = {
    "trinity": {
        "path": "Trinity-Large-Preview",
        "architecture": "AfmoeForCausalLM",
        "n_layers": 60,
        "hidden_dim": 3072,
        "default_probe_layer": 40,
        "disable_thinking": False,
        "trust_remote_code": True,
        "tp_size": 8,
    },
    "trinity-base": {
        "path": "Trinity-Large-TrueBase",
        "architecture": "AfmoeForCausalLM",
        "n_layers": 60,
        "hidden_dim": 3072,
        "default_probe_layer": 40,
        "disable_thinking": False,
        "trust_remote_code": True,
        "tp_size": 8,
    },
    "kimi": {
        "path": "Kimi-K2.5",
        "architecture": "KimiK25ForConditionalGeneration",
        "n_layers": 61,
        "hidden_dim": 7168,
        "default_probe_layer": 40,
        "disable_thinking": True,
        "thinking_kwarg": "thinking",
        "trust_remote_code": True,
        "tp_size": 8,
        "extra_engine_args": {
            "mm_encoder_tp_mode": "data",
            "enable_chunked_prefill": False,
        },
    },
    "kimi-base": {
        "path": "kimi-k2-base",
        "architecture": "DeepseekV3ForCausalLM",
        "n_layers": 61,
        "hidden_dim": 7168,
        "default_probe_layer": 40,
        "disable_thinking": False,
        "trust_remote_code": True,
        "tp_size": 8,
    },
    "deepseek-v3-base": {
        "path": "DeepSeek-V3-Base",
        "architecture": "DeepseekV3ForCausalLM",
        "n_layers": 61,
        "hidden_dim": 7168,
        "default_probe_layer": 40,
        "disable_thinking": False,
        "trust_remote_code": True,
        "tp_size": 8,
    },
    "qwen": {
        "path": "Qwen3-32B",
        "architecture": "Qwen3ForCausalLM",
        "n_layers": 64,
        "hidden_dim": 5120,
        "default_probe_layer": 31,
        "disable_thinking": True,
        "trust_remote_code": True,
        "tp_size": 4,
    },
    "llama": {
        "path": "Llama-3.3-70B-Instruct",
        "architecture": "LlamaForCausalLM",
        "n_layers": 80,
        "hidden_dim": 8192,
        "default_probe_layer": 39,
        "disable_thinking": False,
        "trust_remote_code": True,
        "tp_size": 4,
    },
    "deepseek-v3.1": {
        "path": "DeepSeek-V3.1",
        "architecture": "DeepseekV3ForCausalLM",
        "n_layers": 61,
        "hidden_dim": 7168,
        "default_probe_layer": 40,
        "disable_thinking": True,
        "thinking_kwarg": "thinking",
        "trust_remote_code": True,
        "tp_size": 8,
    },
    "cogito": {
        "path": "cogito-671b-v2.1",
        "architecture": "DeepseekV3ForCausalLM",
        "n_layers": 61,
        "hidden_dim": 7168,
        "default_probe_layer": 40,
        "disable_thinking": True,
        "trust_remote_code": True,
        "tp_size": 8,
        "gpu_memory_utilization": 0.95,
        # To strip the default "You are Cogito..." system prompt, point
        # chat_template to a Jinja file (absolute path or relative to CWD).
        "extra_engine_args": {
            "enable_chunked_prefill": False,
        },
    },
    "mistral-base": {
        "path": "Mistral-Large-3-675B-Base-2512",
        "architecture": "MistralLarge3ForCausalLM",
        "n_layers": 61,
        "hidden_dim": 7168,
        "default_probe_layer": 40,
        "disable_thinking": False,
        "trust_remote_code": True,
        "tp_size": 8,
        "gpu_memory_utilization": 0.95,
        "extra_engine_args": {
            "config_format": "mistral",
        },
    },
    "glm5": {
        "path": "GLM-5-FP8",
        "architecture": "GlmMoeDsaForCausalLM",
        "n_layers": 78,
        "hidden_dim": 6144,
        "default_probe_layer": 40,
        "disable_thinking": True,
        "trust_remote_code": True,
        "tp_size": 8,
        "gpu_memory_utilization": 0.85,
    },
}


# ─── Optional extras file ─────────────────────────────────────────────────────

_EXTRAS_LOADED = False


def _load_extras() -> None:
    """Merge PRISM_EXTRA_MODELS JSON into the registry, if set.

    The file should contain a JSON object mapping model name → config dict.
    Fields override the built-in entry of the same name; new names are added.
    """
    global _EXTRAS_LOADED
    if _EXTRAS_LOADED:
        return
    _EXTRAS_LOADED = True
    extras_path = os.environ.get("PRISM_EXTRA_MODELS")
    if not extras_path:
        return
    try:
        extras = json.loads(Path(extras_path).read_text())
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"[prism.model_configs] Failed to load {extras_path}: {e}")
        return
    for name, cfg in extras.items():
        if name in MODEL_CONFIGS:
            MODEL_CONFIGS[name] = {**MODEL_CONFIGS[name], **cfg}
        else:
            MODEL_CONFIGS[name] = cfg


def get_model_config(name: str) -> dict[str, Any]:
    """Return the (path-resolved) config for ``name``.

    Raises KeyError if the model is not registered.
    """
    _load_extras()
    if name not in MODEL_CONFIGS:
        raise KeyError(
            f"Unknown model {name!r}. Known models: {sorted(MODEL_CONFIGS)}"
        )
    cfg = dict(MODEL_CONFIGS[name])
    cfg["path"] = resolve_model_path(cfg["path"])
    return cfg


def list_models() -> list[str]:
    """Return all registered model names (including extras)."""
    _load_extras()
    return sorted(MODEL_CONFIGS)
