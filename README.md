# vllm-prism

Observable, steerable vLLM. Per-request activation capture and intervention
that survives `torch.compile` + CUDA graphs across dense, MoE, and MLA models.

`vllm-prism` is a server-side fork of vLLM that adds two capabilities to
otherwise-standard inference:

- **Capture** — pull raw hidden states out of any decoder layer (or
  attn/MLP sublayer separately) during a normal generation, without rerunning
  the model. Activations are written to `/dev/shm/` from the GPU; throughput
  stays within ~10% of stock vLLM.
- **Steering** — apply per-request interventions on a layer-N residual stream:
  `steer` (add a vector), `suppress` (zero a direction), `floor`/`ceil` (clamp
  projection onto a direction), `amplify`, or `pin` (force a target value).

Both happen at TP-parallel scale (we run it routinely with TP=8 on 8×B200)
and integrate cleanly with vLLM`s piecewise CUDA graphs.

## Quickstart

```bash
pip install -e .[server]

# Serve a model with a probe set:
prism-serve --model trinity --probes emotions

# Or, with multiple probe sets and a custom capture layer:
prism-serve --model cogito \
    --probes emotions,axis,authorial \
    --capture-layers 20,40,52
```

The server exposes an OpenAI-compatible API at `http://localhost:8000` plus
prism-specific endpoints. See [docs/API.md](docs/API.md) for the full reference.

## Supported architectures

vllm-prism works with any vLLM model architecture; we`ve confirmed steering
and capture on:

| Architecture                       | Models                              |
|------------------------------------|-------------------------------------|
| `AfmoeForCausalLM`                 | Trinity-Large-Preview, Trinity-TrueBase |
| `DeepseekV3ForCausalLM`            | DeepSeek V3 / V3.1, Cogito, kimi-base |
| `KimiK25ForConditionalGeneration`  | Kimi K2.5                          |
| `GlmMoeDsaForCausalLM`             | GLM-5-FP8                          |
| `MistralLarge3ForCausalLM`         | Mistral Large 3 Base               |
| `LlamaForCausalLM`                 | Llama 3.x                          |
| `Qwen3ForCausalLM`                 | Qwen 3 32B                         |

Adding a new architecture is usually a one-line entry in
[`prism/model_configs.py`](prism/model_configs.py); the steering plugin
discovers the decoder layer class at runtime.

## How it works

The plugin replaces target decoder layers via a `__class__` swap with a
dynamically-created subclass that calls the original `forward` and then
invokes a torch custom op (`apply_steering`). The custom op acts as a
piecewise CUDA graph splitting point — steering runs in eager mode between
compiled segments, the rest of the model runs at full speed.

Communication is over `/dev/shm/`:

- `/dev/shm/probe_server/steering/{request_id}.json` — per-request steering config
- `/dev/shm/probe_server/probes/{request_id}/` — captured activations

All TP ranks read the same files and apply the same modifications; only rank 0
writes captures back.

For the compile-survival details and the failure modes we ruled out (forward
hooks, `register_buffer`, `nn.Module` wrapping), see
[docs/COGITO_STEERING_BUG.md](docs/COGITO_STEERING_BUG.md) — it`s a
post-mortem of the bug that pushed us to the `__class__` swap.

## Layout

```
vllm-prism/
├── prism/                     # Python package
│   ├── steering.py            # SteeringLayer custom op, __class__ swap, /dev/shm protocol
│   ├── plugin.py              # vLLM entry-point loaded in every TP worker
│   ├── server.py              # FastAPI server (prism-serve)
│   ├── model_configs.py       # Built-in model registry
│   └── experiment_store.py    # SQLite WAL experiment tracker
├── encode/                    # Standalone CLI scripts for offline encoding
│   ├── multilayer.py          # Mean-pooled multi-layer story encoding
│   ├── conv_multilayer.py     # Token-level conversation encoding
│   └── token_parallel.py      # Streaming token-level corpus encoding
├── tests/                     # HTTP integration + unit tests
├── frontend/                  # Probe-chat web UI (node)
└── docs/
    ├── API.md                 # Full API reference
    └── COGITO_STEERING_BUG.md # Compile-bug post-mortem
```

## Configuration

The server reads from CLI flags first, then falls back to env vars:

| Env var               | Meaning                                          |
|-----------------------|--------------------------------------------------|
| `PRISM_MODELS_DIR`    | Root for model weights (default `/models`).      |
| `PRISM_EXTRA_MODELS`  | Path to a JSON file with extra `MODEL_CONFIGS`.  |
| `PRISM_ARCHITECTURES` | Comma-separated architectures the plugin should register (used when starting vLLM without a probe server). |

To add a model without touching code:

```json
// /etc/prism/models.json
{
  "my-model": {
    "path": "/data/my-model",
    "architecture": "LlamaForCausalLM",
    "n_layers": 80,
    "hidden_dim": 8192,
    "default_probe_layer": 40,
    "tp_size": 4
  }
}
```

```bash
export PRISM_EXTRA_MODELS=/etc/prism/models.json
prism-serve --model my-model --probes emotions
```

## Interventions

Six clamp/mod modes, applicable per-request, per-layer, per-direction:

| Type      | Effect                                                                |
|-----------|-----------------------------------------------------------------------|
| `steer`   | Add `strength * direction` to the residual.                           |
| `suppress`| Zero the residual`s projection onto `direction`.                      |
| `floor`   | Clamp `projection ≥ threshold` (the original Lu et al. "capping").    |
| `ceil`    | Clamp `projection ≤ threshold`.                                       |
| `amplify` | Multiply `projection` by a scalar.                                    |
| `pin`     | Force `projection` to a fixed value.                                  |

Interventions can target any subset of capture layers and can be stacked.
Multi-direction renormalization is handled internally.

## Frontend

[`frontend/`](frontend/) ships a Node-based probe-chat UI: streaming chat with
per-token probe display, multi-probe-set tabs, token-ID reprobe, and steering
controls. It`s a self-contained static site behind a thin proxy:

```bash
cd frontend
PRISM_BACKENDS=primary BACKEND_PRIMARY=http://localhost:8000 node server.js
# → http://localhost:3000
```

## License

Apache-2.0 — same as vLLM. See [LICENSE](LICENSE).
