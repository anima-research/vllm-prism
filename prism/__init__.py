"""
prism — observable, steerable vLLM.

Per-request activation capture and intervention that survives torch.compile
and CUDA graphs across dense, MoE, and MLA models.

Public API:
    from prism.steering import (
        register_steered_model,
        ensure_shm_dirs,
        write_probe_config,
        write_steering_config,
        collect_captures,
        collect_projections,
        cleanup_request,
    )
    from prism.plugin import register
    from prism.model_configs import MODEL_CONFIGS, get_model_config

Server:
    prism-serve --model <name> --probes <set1,set2>
"""

__version__ = "0.1.0"

__all__ = [
    "__version__",
]
