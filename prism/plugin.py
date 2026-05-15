"""
vLLM plugin that registers prism's steered model hooks in every worker process.

Loaded via entry_points by vLLM's plugin system (load_general_plugins).
Runs in EVERY process — main, engine core, and all TP workers.

Architecture name source order:
  1. /dev/shm/probe_server/probe_config.json (set by the running prism server)
  2. PRISM_ARCHITECTURES env var (comma-separated, e.g. "DeepseekV3ForCausalLM")
  3. PROBE_ARCHITECTURES env var (legacy name, accepted for backward compat)
  4. Default ["AfmoeForCausalLM"]
"""

import json
import os
from pathlib import Path

SHM_PROBE_CONFIG = Path("/dev/shm/probe_server/probe_config.json")

DEFAULT_ARCHITECTURES = ["AfmoeForCausalLM"]


def _get_architectures():
    """Read architecture names from config, env, or default."""
    # 1. Try probe_config.json written by the server
    try:
        config = json.loads(SHM_PROBE_CONFIG.read_text())
        archs = config.get("architectures")
        if archs:
            return archs
    except (FileNotFoundError, json.JSONDecodeError):
        pass

    # 2. Try env vars (prefer PRISM_, fall back to legacy PROBE_)
    for env_var in ("PRISM_ARCHITECTURES", "PROBE_ARCHITECTURES"):
        env_archs = os.environ.get(env_var)
        if env_archs:
            return [a.strip() for a in env_archs.split(",") if a.strip()]

    # 3. Default
    return DEFAULT_ARCHITECTURES


def register():
    """Called by vLLM's plugin loader in every process."""
    try:
        from prism.steering import register_steered_model, ensure_shm_dirs
        ensure_shm_dirs()

        for arch in _get_architectures():
            register_steered_model(arch)
    except Exception as e:
        import traceback
        print(f"[prism.plugin] Registration failed: {e}")
        traceback.print_exc()
