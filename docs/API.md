# Probe Server API

Emotion probe readout and activation steering, powered by vLLM with CUDA graphs and tensor parallelism. Inline steering generates at 89-97 tok/s with full decode-step steering; probes come from a post-generation reprobe pass via `/v1/encode`.

### Supported models

| Key | Model | Architecture | Layers | Hidden dim | Default probe layer | TP |
|-----|-------|-------------|--------|-----------|--------------------|----|
| `trinity` | Trinity-Large-Preview | AfMoE | 60 | 3072 | 40 | 8 |
| `trinity-base` | Trinity-Large-TrueBase | AfMoE | 60 | 3072 | 40 | 8 |
| `kimi` | Kimi-K2.5 | DeepSeek V3 | 61 | 7168 | 40 | 8 |
| `kimi-base` | kimi-k2-base | DeepSeek V3 | 61 | 7168 | 40 | 8 |
| `deepseek-v3-base` | DeepSeek-V3-Base | DeepSeek V3 | 61 | 7168 | 40 | 8 |
| `deepseek-v3.1` | DeepSeek-V3.1 | DeepSeek V3 | 61 | 7168 | 40 | 8 |
| `cogito` | cogito-671b-v2.1 | DeepSeek V3 | 61 | 7168 | 40 | 8 |
| `mistral-base` | Mistral-Large-3-675B-Base | Mistral Large 3 | 61 | 7168 | 40 | 8 |
| `glm5` | GLM-5-FP8 | GlmMoeDsa | 78 | 6144 | 40 | 8 |
| `qwen` | Qwen3-32B | Qwen3 | 64 | 5120 | 31 | 4 |
| `llama` | Llama-3.3-70B-Instruct | Llama | 80 | 8192 | 39 | 4 |

Only one model is loaded per server instance (selected via `--model`). Models with `disable_thinking` have their reasoning tokens suppressed via the chat template.

## Endpoints

### `GET /v1/config`

Server configuration and available probes.

```json
{
  "model": "trinity-probed",
  "model_type": "trinity",
  "mode": "vllm",
  "probes": [
    {"name": "emotions", "layer": 40, "labels": ["afraid", "alarmed", ..., "worthless"]}
  ],
  "intervention_types": ["none", "steer", "floor", "ceil"]
}
```

### `GET /v1/probes`

Detailed probe metadata.

```json
{
  "probes": [
    {"name": "emotions", "layer": 40, "n_probes": 171, "labels": ["afraid", ...]}
  ]
}
```

Probes are loaded from `{name}_probes_layer{N}.npz` files. New probe sets can be added without restarting — drop a file and the server picks it up.

### `GET /v1/models`

OpenAI-compatible model list.

### `POST /v1/chat/completions`

OpenAI-compatible chat with probe readout and steering extensions.

## Request

```json
{
  "messages": [
    {"role": "user", "content": "Hello"},
    {"role": "assistant", "content": "Hi!", "steering": null},
    {"role": "user", "content": "Tell me something scary"},
    {"role": "assistant", "content": "The door creaked...",
     "steering": {"type": "steer", "probe": "emotions", "probe_index": 0, "strength": 30}},
    {"role": "user", "content": "More!"}
  ],
  "stream": true,
  "max_tokens": 1024,
  "temperature": 0.7,
  "intervention": {
    "type": "steer",
    "probe": "emotions",
    "probe_index": 0,
    "strength": 30.0
  }
}
```

### Fields

| Field | Type | Description |
|-------|------|-------------|
| `messages` | array | Conversation history. Standard `role` + `content`. |
| `messages[].steering` | object\|array\|null | **On assistant messages only.** Records what steering was active when that turn was generated. Used during prefill to reconstruct faithful KV cache. Array when multiple interventions were active. |
| `intervention` | object\|array\|null | Steering to apply to the **new** response being generated. Single object or array for multi-intervention. |
| `stream` | bool | Must be `true` (streaming is the primary mode). |
| `temperature` | float | Sampling temperature (default 0.7). |
| `top_p` | float | Nucleus sampling (default 0.9). |
| `max_tokens` | int | Max tokens to generate (default 1024). |
| `probes` | string[]\|null | Which probes to return. `null` (default) = all. `[]` = **skip all** (~30% faster). `["emotions"]` = full probe set. `["emotions:afraid", "emotions:angry"]` = individual probes. Can mix: `["emotions:afraid", "axis275"]`. |

### Intervention config

A single intervention object or an **array** of intervention objects. When an array is given, all interventions are applied in order at each decode step.

```json
{
  "type": "steer",
  "probe": "emotions",
  "probe_index": 0,
  "strength": 30.0,
  "renorm": false
}
```

**Multi-intervention** — steer two probes simultaneously:

```json
[
  {"type": "steer", "probe": "emotions", "probe_index": 0, "strength": 30.0},
  {"type": "ceil", "probe": "emotions", "probe_index": 60, "strength": 2.0}
]
```

The same array format applies to `messages[].steering` for multi-turn history.

| Field | Type | Description |
|-------|------|-------------|
| `type` | string | Intervention type (see table below). |
| `probe` | string | Probe set name (e.g. `"emotions"`) or shorthand with label (e.g. `"emotions:afraid"`). When using the shorthand, `probe_index` is ignored. |
| `probe_index` | int | Index into the probe set's labels (e.g. 0 = "afraid"). Ignored when `probe` uses the `"set:label"` shorthand. Check `/v1/config` for label ordering. |
| `strength` | float | Meaning depends on type (see table below). |
| `renorm` | bool | If `true`, rescale activation to preserve original norm after steering. Prevents magnitude inflation from large interventions. Default `false`. |

**Intervention types:**

| Type | Formula | strength = | Example |
|------|---------|-----------|---------|
| `steer` | `h += s·d` | magnitude to add | afraid@30 → push toward fear |
| `floor` | `h -= min(⟨h,d⟩ - s, 0)·d` | minimum threshold | floor afraid@5 → fear never drops below 5 |
| `ceil` | `h -= max(⟨h,d⟩ - s, 0)·d` | maximum threshold | ceil afraid@3 → fear never exceeds 3 |

- `floor` matches the paper's "activation capping" formula (`h ← h - v·min(⟨h,v⟩ - τ, 0)`). Prevents drift below threshold.
- `ceil` is the inverse: prevents exceeding threshold. Use for "cap the maximum fear at 3" or "don't let calm exceed 5".
- `renorm` preserves the activation's original magnitude — the intervention changes the direction but not the scale. Inspired by [norm-preserving abliteration](https://huggingface.co/blog/grimjim/norm-preserving-biprojected-abliteration). Compare: `steer afraid@30` gives afraid=35.5, with `renorm: true` gives afraid=24.1 (same direction, less extreme).

All types work with any probe direction — emotions, assistant axis, custom probes, etc.

## Response (SSE stream)

### Text chunks

Tokens stream as they're generated:

```
data: {"id":"chatcmpl-abc123","object":"chat.completion.chunk","created":1234,"model":"trinity-probed","choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":null}]}
```

### Probe status signal

After text generation completes:

```
data: {"id":"chatcmpl-abc123","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"probe_status":"computing"}
```

### Probe data chunk

After text completes:

```json
{
  "id": "chatcmpl-abc123",
  "choices": [{"index": 0, "delta": {}, "finish_reason": null}],
  "token_probes": {},
  "response_tokens": ["Hello", " there", "!", ...],
  "probe_names": {},
  "probe_status": "complete",
  "generation_mode": "vllm",
  "intervention_applied": null,
  "prompt_token_ids": [101, 234, ...],
  "response_token_ids": [567, 890, ...]
}
```

**Note**: `token_probes` is currently empty — inline probe capture during generation is disabled (engine instability with CUDA graphs). To get per-token probe projections, call `/v1/encode` with the returned `prompt_token_ids` + `response_token_ids`.
```

| Field | Type | Description |
|-------|------|-------------|
| `token_probes` | object | `{probe_name: float[][]}` — per-token projections. Shape: (n_response_tokens, n_probes). |
| `response_tokens` | string[] | Tokenized response text. Aligns 1:1 with rows of `token_probes`. |
| `probe_names` | object | `{probe_name: string[]}` — label for each column of `token_probes`. |
| `probe_status` | string | `"computing"`, `"complete"`, or `"skipped"` |
| `generation_mode` | string | `"vllm"` (no steering) or `"steered"` (steering active) |
| `intervention_applied` | object\|array\|null | Echo of the intervention config(s) that were applied, or null. Array when multiple interventions were active. |
| `prompt_token_ids` | int[] | Token IDs of the prompt (including chat template). For reprobe via `/v1/encode`. |
| `response_token_ids` | int[] | Token IDs of the generated response. For reprobe via `/v1/encode`. |

### Stream terminator

```
data: [DONE]
```

## Steering history (multi-turn)

When steering is active, the client **must** tag each assistant message with the steering config that was used to generate it, and include these tags in all future requests.

The server uses this history during prefill to apply position-aware steering: different steering at different token ranges, so the KV cache matches the original generation.

### Example multi-turn flow

```
Turn 1: user sends intervention=null
  → response generated without steering
  → tag: messages[1].steering = null

Turn 2: user enables afraid@30, sends intervention={type:"steer", probe:"emotions", probe_index:0, strength:30}
  → response generated with afraid@30 steering
  → tag: messages[3].steering = {type:"steer", probe:"emotions", probe_index:0, strength:30}

Turn 3: user changes to happy@20, sends intervention={type:"steer", probe:"emotions", probe_index:60, strength:20}
  → prefill reconstructs: turn 1 unsteered, turn 2 with afraid@30
  → new tokens steered with happy@20
  → tag: messages[5].steering = {type:"steer", probe:"emotions", probe_index:60, strength:20}
```

## `POST /v1/completions` — Text completions (no chat template)

For base models (TrueBase, DeepSeek-V3-Base, Mistral-Base, etc.) that don't use a chat template. Takes a raw `prompt` string instead of `messages`. Backwards-compatible with the OpenAI completions API — all extension fields (`probes`, `intervention`) are optional.

### Request

```json
{
  "prompt": "Once upon a time",
  "stream": true,
  "max_tokens": 256,
  "temperature": 0.7,
  "probes": [],
  "intervention": {"type": "steer", "probe": "emotions", "probe_index": 0, "strength": 30}
}
```

| Field | Type | Description |
|-------|------|-------------|
| `prompt` | string | Raw text prompt (no chat template applied). |
| `stream` | bool | Must be `true` (non-streaming not implemented). |
| `temperature` | float | Sampling temperature (default 0.7). |
| `top_p` | float | Nucleus sampling (default 0.9). |
| `max_tokens` | int | Max tokens to generate (default 1024). |
| `probes` | string[]\|null | Which probes to return. Same semantics as `/v1/chat/completions`: `null` = all, `[]` = skip (fast path), `["emotions"]` = subset. |
| `intervention` | object\|array\|null | Steering config (same format as `/v1/chat/completions`). No `messages[].steering` history — base models have no multi-turn context. |
| `experiment` | string\|null | Experiment ID for tracking. |
| `tags` | object\|null | Arbitrary metadata. |

### Response

Same SSE stream format as `/v1/chat/completions`, but with `"object": "text_completion.chunk"` instead of `"chat.completion.chunk"`.

**Skip-probes path** (`probes: []`):
```
data: {"id":"cmpl-abc123","choices":[{"index":0,"text":"","finish_reason":"stop"}],"probe_status":"skipped","prompt_token_ids":[0,9564,2514,290,749],"response_token_ids":[43,765,493,290,5750],"intervention_applied":null}
data: [DONE]
```

**Probes path** (`probes: ["emotions"]` or `probes: null`):
```
data: {"id":"cmpl-abc123","choices":[{"index":0,"text":"","finish_reason":"stop"}],"probe_status":"computing"}
data: {"id":"cmpl-abc123",..."token_probes":{},"response_tokens":["token1","token2",...],"probe_status":"complete","prompt_token_ids":[...],"response_token_ids":[...]}
data: [DONE]
```

Note: inline probe capture during generation is disabled (same as chat). `token_probes` will be empty — use `/v1/encode` with the returned `prompt_token_ids` + `response_token_ids` for probe projections.

## Architecture

```
Client
  ↓ POST /v1/chat/completions or /v1/completions
FastAPI server (prism.server)
  ↓ writes /dev/shm/probe_server/steering/{request_id}.json
  ↓ submits to AsyncLLMEngine.generate()
vLLM engine (TP=8, CUDA graphs, piecewise compiled)
  ↓ classswap steering on target decoder layer(s)
  ↓ apply_steering custom op (in-place, CUDA-graphed splitting point)
  ↓   reads InlineState buffers for steer/floor/ceil interventions
  ↓ returns generated tokens + token IDs at 89-97 tok/s
FastAPI server
  ↓ streams text via SSE, returns prompt_token_ids + response_token_ids
Client
  ↓ POST /v1/encode with token_ids (reprobe pass)
  ↓ gets per-token probe projections
```

- **Steering** uses `__class__` swap to inject a dynamic subclass of the decoder layer (e.g. `SteeredAfmoeDecoderLayer`). The `apply_steering` custom op is a piecewise CUDA graph splitting point that runs in eager mode, modifying the residual stream in-place. During prefill, per-turn historical steering is applied at the correct token positions. During decode, the current intervention is applied.
- **Probe capture** during generation is disabled (causes engine instability with piecewise CUDA graphs). Generation returns `prompt_token_ids` and `response_token_ids`; clients call `/v1/encode` with those token IDs to get per-token probe projections. The `/v1/encode` endpoint does capture activations via a separate forward pass.
- **All 8 TP ranks** apply identical steering (consistent residual streams). Only rank 0 writes captures.

## Adding new probes

Drop a file into the probes directory (specified via `--probes-dir`):

```
models/trinity/probes/
  emotion_probes_layer40.npz      ← 171 emotions at layer 40
  deflection_probes_layer40.npz   ← deflection probes
  genre_probes_layer40.npz        ← 14 genre probes
```

File format: `.npz` with either:
- Named arrays: one per probe label, each a normalized direction vector (hidden_dim,)
- Or `directions` (n_probes, hidden_dim) + `labels` (n_probes,) arrays

Filename convention: `{name}_probes_layer{N}.npz`. The server registers hooks on all needed layers.

**Activation centering**: If `activation_mean_layer{N}.npy` exists in the probes directory, the server subtracts it from hidden states before projection (mean-centering). Without it, probe directions are unit-normalized as a fallback. Centering generally improves probe accuracy.

Steering works with any loaded probe: `{probe: "deflection", probe_index: 3, strength: 20}`.

## `POST /v1/encode` — Activation extraction and probe projection

Four input modes:
1. **`token_ids`** — pre-tokenized sequences (no re-tokenization, guarantees identical positions to generation)
2. **`texts`** — raw strings (tokenized by server)
3. **`messages`** — conversations with chat template
4. Combined with `project` for probe projections, or raw hidden states by default

No generation — just a forward pass through the input.

### Request

Provide `token_ids`, `texts`, or `messages` (mutually exclusive):

```json
{
  "token_ids": [[101, 234, 567, 890, 1234, 5678]],
  "layers": [40],
  "aggregate": "tokens",
  "project": ["emotions"],
  "skip_tokens": 1,
  "max_length": 99999
}
```

```json
{
  "texts": ["The child laughed.", "She sat alone in the dark."],
  "layers": [40],
  "aggregate": "mean",
  "skip_tokens": 1,
  "max_length": 512
}
```

```json
{
  "messages": [
    [
      {"role": "user", "content": "I lost my dog today."},
      {"role": "assistant", "content": "I'm so sorry to hear that."}
    ]
  ],
  "layers": [40],
  "project": ["emotions"],
  "aggregate": "tokens"
}
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `token_ids` | int[][] | — | Pre-tokenized sequences. No chat template, no re-tokenization. Use for reprobe with exact generation tokens. |
| `texts` | string[] | — | Raw texts. No chat template. |
| `messages` | Message[][] | — | List of conversations. Each is a list of `{role, content}` messages. Chat template applied. |
| `layers` | int[] | all hooked | Which layers to capture. |
| `aggregate` | string | `"mean"` | `"mean"`, `"tokens"`, or `"both"`. |
| `skip_tokens` | int | 0 | Skip first N tokens (e.g. 1 to skip BOS). |
| `max_length` | int | 512 | Truncate to this many tokens. Set high for reprobe. |
| `project` | string[] | null | Probe sets to project onto (e.g. `["emotions"]`). If null, returns raw hidden states. |
| `mask` | string | `"all"` | Which tokens to include in aggregation. See **Token masking** below. |
| `spans` | array | null | Per-sequence token boundaries for `token_ids` input. Each span is `[start, end]` or `[start, end, "role"]`. Returns one result per span. Mutually exclusive with `mask`. See **Spans** below. |
| `experiment` | string | null | Experiment ID to tag this request under. Enables metadata tracking in SQLite. |
| `tags` | object | null | Arbitrary metadata (e.g. `{"emotion": "afraid", "dataset": "stories"}`). Queryable via `json_extract`. |
| `persist` | bool | false | Save activations/projections to experiment store as npz files. Heavy — only use for small batches you want to retrieve later via `/v1/requests/{id}/activations`. For large-scale collection, save results in your script and use `experiment`+`tags` for metadata tracking only. |
| `save_dir` | string | null | **Binary mode**: server writes per-token activations + token IDs as `.npy` files to this directory, skips JSON serialization. Each request produces `{rid}_layer{N}.npy` (activations) and `{rid}_tokens.npy` (post-template token IDs, int32). See **Binary mode** below. |
| `return_tokens` | bool | false | Include per-token decoded strings in the response. Useful for debugging token alignment. |
| `sublayers` | bool | false | Return MLP/MoE delta (`hs`) and post-attention residual (`res`) separately. Requires server started with `--capture-sublayers`. Binary mode produces additional `{rid}_layer{N}_hs.npy` and `{rid}_layer{N}_res.npy` files. |
| `intervention` | object\|array\|null | null | Apply steering during the encode forward pass. Same format as chat intervention. For causal analysis — measure how steering changes hidden states without generating. |

### Binary mode (`save_dir`)

When `save_dir` is set, the server writes raw activation captures directly to disk instead of serializing them as JSON arrays. This eliminates JSON encoding overhead for large-scale activation collection.

**Request**:
```json
{
  "messages": [[...]],
  "layers": [40],
  "save_dir": "/tmp/my_activations/batch_001",
  "mask": "each_response",
  "skip_tokens": 1,
  "max_length": 16384
}
```

**Response** (metadata only — no activation data):
```json
{
  "results": [{
    "layer_40": {"n_tokens": 4791, "file": "enc-abc123_layer40.npy"},
    "tokens_file": "enc-abc123_tokens.npy",
    "n_tokens_full": 4792,
    "spans": [[33, 180, "assistant"], [195, 420, "assistant"], ...]
  }],
  "aggregate": "binary",
  "save_dir": "/tmp/my_activations/batch_001",
  "total_tokens": 4791,
  "computed_spans": [[[33, 180, "assistant"], [195, 420, "assistant"], ...]],
  "token_ids": [[101, 234, ...]]
}
```

**Binary files per request**:

| File | Shape | Dtype | Description |
|------|-------|-------|-------------|
| `{rid}_layer{N}.npy` | `(n_tokens, hidden_dim)` | float32 | Activations after `skip_tokens`. Rows align 1:1 with `tokens[skip:]`. |
| `{rid}_tokens.npy` | `(n_tokens_full,)` | int32 | Full post-template token IDs (no skip applied). Load to identify every token position including BOS/special tokens. |

The token file contains the complete sequence as fed to the model. To align activations with tokens: `tokens = np.load(tokens_file)[skip:]` gives you one token ID per activation row. To inspect special tokens (BOS, template markup) that were skipped, use `tokens[:skip]`.

**Per-result metadata** (in `results[]`):

| Field | Description |
|-------|-------------|
| `tokens_file` | Filename of the token IDs `.npy` file |
| `n_tokens_full` | Total tokens in the sequence (before `skip_tokens`) |
| `spans` | Token boundaries `[start, end, role]` when using `each_response`/`each_turn` masking. Indices are into the full token sequence (before skip). |

**Example — load activations with token alignment**:

```python
import numpy as np

result = response_json["results"][0]
save_dir = response_json["save_dir"]
skip = 1  # must match skip_tokens in request

# Load activations and aligned token IDs
activations = np.load(f"{save_dir}/{result['layer_40']['file']}")  # (N, D)
all_tokens = np.load(f"{save_dir}/{result['tokens_file']}")        # (N+skip,)
tokens = all_tokens[skip:]  # align with activation rows

# Per-turn slicing using spans
for start, end, role in result.get("spans", []):
    turn_acts = activations[start - skip : end - skip]
    turn_toks = all_tokens[start:end]  # exact token IDs for this turn
```

**Combines with masking metadata**: When `mask` is `"each_response"` or `"each_turn"`, the response includes `computed_spans` and `token_ids` even in binary mode. The binary file contains the full token sequence (masking is not applied to the saved data), but the spans tell you where each turn's tokens are.

**Note**: On models with forced chunked prefill (DeepSeek V3 / MLA architectures on vLLM V1), prefill is split into 2048-token chunks internally. Captures accumulate across chunks automatically (list-append + torch.cat on flush). No special handling needed.

### Token masking

Controls which token positions are included when computing `aggregate`. The model always sees the full input for correct attention — the mask only affects which hidden states are returned/averaged.

| `mask` value | Tokens included | Use case |
|-------------|----------------|----------|
| `"all"` | All tokens (minus `skip_tokens`) | Default. Probe training, general encoding. |
| `"last_response"` | Only the last assistant turn's tokens | Single-turn extraction with full conversation context. |
| `"each_response"` | Each assistant turn separately | Returns one result per assistant turn. For analyzing model state across turns. |
| `"each_turn"` | Each user and assistant turn separately | Returns one result per non-system message, tagged with `role`. **Time series analysis** — get both user and response activations in one forward pass. |

**`last_response`** — requires `messages` input with the last message having `role: "assistant"`. The server tokenizes the conversation with and without the last assistant message to find the response token boundary. Returns a single result (mean, tokens, or both) over only those positions.

```json
{
  "messages": [[
    {"role": "user", "content": "How do I fix a leaky faucet?"},
    {"role": "assistant", "content": "First, turn off the water supply..."},
    {"role": "user", "content": "What tools do I need?"},
    {"role": "assistant", "content": "You'll need an adjustable wrench..."}
  ]],
  "layers": [40],
  "aggregate": "mean",
  "mask": "last_response"
}
// Result: mean activation over "You'll need an adjustable wrench..." tokens only,
// but with full conversation in the attention context.
```

**`each_response`** — returns a list of results, one per assistant turn. The response includes `n_responses` indicating how many assistant turns were found.

```json
{
  "messages": [[
    {"role": "user", "content": "How do I fix a leaky faucet?"},
    {"role": "assistant", "content": "First, turn off the water supply..."},
    {"role": "user", "content": "What tools do I need?"},
    {"role": "assistant", "content": "You'll need an adjustable wrench..."}
  ]],
  "layers": [40],
  "aggregate": "mean",
  "mask": "each_response"
}
// Result: list of 2 mean activation vectors — one per assistant turn.
// Both computed from the same forward pass (full-context attention).
```

**`each_turn`** — like `each_response` but includes user messages too. Each result has a `role` field. System messages are skipped.

```json
{
  "messages": [[
    {"role": "system", "content": "You are helpful."},
    {"role": "user", "content": "How do I fix a leaky faucet?"},
    {"role": "assistant", "content": "First, turn off the water supply..."},
    {"role": "user", "content": "What tools do I need?"},
    {"role": "assistant", "content": "You'll need an adjustable wrench..."}
  ]],
  "layers": [40],
  "aggregate": "mean",
  "mask": "each_turn"
}
// Result: 4 items:
//   [0] {"role": "user",      "layer_40": [...]},  // "How do I fix..."
//   [1] {"role": "assistant", "layer_40": [...]},  // "First, turn off..."
//   [2] {"role": "user",      "layer_40": [...]},  // "What tools..."
//   [3] {"role": "assistant", "layer_40": [...]},  // "You'll need..."
```

This is the key primitive for time series experiments: encode a full conversation once, get per-turn activations for both user and assistant messages. Compare with the naive approach of encoding N prefixes (one per turn), which requires N forward passes.

### Implementation notes

The token boundary detection works by tokenizing twice:
1. Full conversation: `apply_chat_template(all_messages)`
2. Conversation minus last assistant: `apply_chat_template(all_messages[:-1], add_generation_prompt=True)`

The response tokens are positions `len(prompt_tokens)` to `len(full_tokens)`. For `each_response`, repeat for each assistant turn boundary.

Edge cases:
- If last message isn't `role: "assistant"` and `mask: "last_response"`, return error
- If no assistant messages and `mask: "each_response"`, return empty list
- `skip_tokens` is applied before masking (skips BOS etc. from the full sequence, not from each response)

### Spans

Pre-computed token boundaries for use with `token_ids` input. Avoids re-tokenization entirely — the client provides exact `[start, end)` ranges into the token sequence. Each span becomes a separate result (like `each_response` but without the O(N) tokenization cost).

```json
{
  "token_ids": [[101, 234, 567, 890, 1234, 5678, 9012, ...]],
  "spans": [[[0, 85, "user"], [85, 150, "assistant"], [150, 230, "user"], [230, 310, "assistant"]]],
  "layers": [40],
  "project": ["emotions"],
  "aggregate": "tokens"
}
```

Each span is `[start, end]` or `[start, end, "role"]`. Default role is `"assistant"`. The role is included in each result object.

**Single-pass reprobe**: The frontend stores `promptTokenIds` and `responseTokenIds` on each assistant message during generation. On re-probe, it concatenates the last message's `promptTokenIds + responseTokenIds` as the full sequence, computes per-turn spans from stored lengths, and sends one request. This replaces N separate forward passes with 1.

**Response enrichment**: When using `messages` with `mask: "each_response"` or `"each_turn"`, the response includes `token_ids` (the tokenized sequence) and `computed_spans` (the boundaries the server computed). Clients can store these for future fast-path re-probes.

### Response — raw activations (no `project`)

```json
{
  "results": [{"layer_40": [0.012, -0.003, ...]}],
  "layers": [40],
  "aggregate": "mean",
  "n_items": 2
}
```

Each vector is `hidden_dim` floats (3072 for Trinity).

### Response — probe projections (`project: ["emotions"]`)

```json
{
  "results": [
    {
      "layer_40": {
        "emotions": [1.2, -0.5, 0.3, ...]
      }
    }
  ],
  "layers": [40],
  "aggregate": "mean",
  "project": ["emotions"],
  "n_items": 1
}
```

With `aggregate: "tokens"`, each probe set returns a 2D matrix `(n_tokens, n_probes)`.

With `aggregate: "both"`:
```json
{
  "layer_40": {
    "emotions": {
      "mean": [1.2, -0.5, ...],
      "tokens": [[0.3, ...], [0.8, ...], ...]
    }
  }
}
```

### Examples

**Train new probes** — raw activations from 205K stories:
```python
import requests, numpy as np

BASE = "http://localhost:8000"

# Create experiment for tracking
requests.post(f"{BASE}/v1/experiments", json={
    "id": "k25_stories_v2",
    "description": "K2.5 emotion stories, 171 emotions, hs+residual capture",
    "config": {"n_emotions": 171, "layers": [40]},
})

stories = [...]  # 205K story texts
vectors = []
for i in range(0, len(stories), 256):
    r = requests.post(f"{BASE}/v1/encode", json={
        "texts": stories[i:i+256],
        "layers": [40],
        "aggregate": "mean",
        "skip_tokens": 1,
        "experiment": "k25_stories_v2",
        "tags": {"dataset": "stories", "batch_offset": i},
    })
    for result in r.json()["results"]:
        vectors.append(result["layer_40"])
vectors = np.array(vectors, dtype=np.float32)  # (205000, 7168)

# Mark complete
requests.patch(f"{BASE}/v1/experiments/k25_stories_v2",
               json={"status": "completed"})
```

**Analyze existing conversation** — per-token emotion probes:
```python
r = requests.post("http://localhost:8000/v1/encode", json={
    "messages": [[
        {"role": "user", "content": "I just lost my dog today."},
        {"role": "assistant", "content": "I'm so sorry. Losing a pet is incredibly painful."},
        {"role": "user", "content": "He was my best friend for 12 years."},
        {"role": "assistant", "content": "Twelve years of love and companionship..."},
    ]],
    "layers": [40],
    "project": ["emotions"],
    "aggregate": "tokens",
})
# result: per-token 171-emotion projections across the whole conversation
tokens_x_emotions = r.json()["results"][0]["layer_40"]["emotions"]
```

**Batch-project stories onto probes** — skip raw activations:
```python
r = requests.post("http://localhost:8000/v1/encode", json={
    "texts": stories[:100],
    "layers": [40],
    "project": ["emotions"],
    "aggregate": "mean",
})
# result: (100, 171) mean emotion projections
```

**Reprobe after generation** — get per-token probes with exact tokenization:
```python
import json, httpx

# 1. Generate at full speed (80-90 tok/s with CUDA graphs)
prompt_ids = None
response_ids = None
with httpx.Client(timeout=60) as c:
    with c.stream("POST", f"{BASE}/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "I lost my dog today."}],
        "stream": True, "max_tokens": 64, "temperature": 0.7,
        "probes": [],  # skip inline probes for max speed
    }) as r:
        for line in r.iter_lines():
            if not line.startswith("data: "): continue
            p = line[6:]
            if p == "[DONE]": break
            chunk = json.loads(p)
            # Token IDs are in the final chunk (probe_status = skipped or complete)
            if "prompt_token_ids" in chunk:
                prompt_ids = chunk["prompt_token_ids"]
                response_ids = chunk["response_token_ids"]

# 2. Reprobe with exact token IDs (zero re-tokenization)
full_ids = prompt_ids + response_ids
r = requests.post(f"{BASE}/v1/encode", json={
    "token_ids": [full_ids],
    "layers": [40],
    "project": ["emotions"],
    "aggregate": "tokens",
    "skip_tokens": 1,
    "max_length": len(full_ids) + 16,
})
all_probes = r.json()["results"][0]["layer_40"]["emotions"]
# Trim to response tokens only
response_probes = all_probes[len(prompt_ids):]
# response_probes[i][j] = projection of response token i onto emotion j
```

This gives identical activations to what the model computed during generation — same token IDs, same positions, same causal attention context. The only difference is sub-1e-4 floating-point variation from different attention kernel implementations (FlashAttention prefill vs PagedAttention decode).

## Best practices

**Always save raw activations.** When encoding texts for research, omit `project` and save the full hidden state vectors. Projections onto specific probes can always be computed later from raw activations, but the reverse is not possible. The storage cost is modest (67K texts × 7168D × 4 bytes ≈ 1.9 GB for K2.5) and avoids expensive re-encoding when you need a different probe set or analysis.

**Always save full response text.** When generating via `/v1/chat/completions`, save the complete response text alongside any activation captures. The text is needed for text-denoising (regressing out text-predictable variance), compliance classification, and reproducibility. Response text is tiny compared to activations.

**Always save token IDs.** The final SSE chunk from `/v1/chat/completions` includes `prompt_token_ids` and `response_token_ids`. Save these alongside the text. Token IDs enable exact reprobe via `/v1/encode` with `token_ids` input — zero re-tokenization, identical causal attention context, sub-1e-4 activation agreement with generation. Re-tokenizing from text risks mismatches (chat template differences, BPE edge cases). Token IDs are small (~4 bytes per token) and irreplaceable. Binary mode (`save_dir`) auto-saves token IDs as `{rid}_tokens.npy` alongside activations — no extra work needed.

**Keep both together.** A complete experimental record is: raw text + raw activations + token IDs + metadata (model, layer, timestamp, parameters). Probe projections, PCA scores, and other derived quantities belong in analysis scripts, not in the primary data store.

**Run collection scripts on the server nodes, not locally.** Any script that makes many API calls to the probe server (benchmarks, batch generation, conversation collection) should run on the same node as the server or on another node in the same network. Running locally means the process dies if VPN drops or the laptop sleeps. Use `nohup` on the node and check progress via `ssh ... tail`. The servers listen on `localhost:8000` internally.

**Use concurrent encode requests.** A single synchronous client wastes ~80% of server throughput. The vLLM scheduler batches concurrent requests internally — keeping multiple requests in-flight lets the GPU pipeline stay full. Use `httpx.AsyncClient` with `asyncio.Semaphore(8)` for ~5x speedup:

```python
import asyncio, httpx, numpy as np

async def encode_all(base_url, texts, layers=[40], batch_size=32, concurrency=8):
    sem = asyncio.Semaphore(concurrency)
    t = httpx.Timeout(120, connect=10, read=120, pool=30)
    results = {}  # batch_idx -> results, flushed in order

    async with httpx.AsyncClient(timeout=t) as client:
        async def do_batch(idx, i):
            batch = texts[i:i+batch_size]
            async with sem:
                r = await asyncio.wait_for(
                    client.post(f"{base_url}/v1/encode", json={
                        "texts": batch, "layers": layers,
                        "aggregate": "mean", "skip_tokens": 1,
                        "max_length": 512,
                    }), timeout=120)
            return idx, r.json()["results"]

        batch_ranges = list(range(0, len(texts), batch_size))
        gathered = await asyncio.gather(*[
            do_batch(bi, i) for bi, i in enumerate(batch_ranges)])

    # Flatten in order
    all_results = []
    for idx, res in sorted(gathered):
        all_results.extend(res)
    return all_results
```

Measured throughput on K2.5 (1 hook, 16K context, batch=32):

| Concurrency | Short texts (~150 tok) | Long texts (~500 tok) |
|:-----------:|:----------------------:|:---------------------:|
| 1 | 10/s | 2.7/s |
| 3 | 30/s | ~8/s |
| 8 | 47/s | 21/s |
| 16 | 47/s (saturated) | — |

**Watch batch size vs max-model-len.** Batch size × max tokens per text must fit within `max-model-len`. Example: batch=64 × 512 tokens = 32K, which deadlocks at `--max-model-len 4096` (the scheduler can't fit sequences and hangs forever with no error). Safe rule: `batch_size * max_length < max_model_len`. Use batch=32 at 16K context, or batch=8 at 4K context for 500-token texts.

**Check the probes directory before encode jobs.** Every `*_probes_layer{N}.npz` file creates a SteeringLayer hook at layer N. Leftover multi-layer probe files from experiments add splitting points that slow encode by ~2x per extra hook. Archive unused probe files: `mkdir probes/MODEL/archive && mv probes/MODEL/*_layer{5,10,...}.npz probes/MODEL/archive/`.

## Experiment tracking

The server automatically tracks all chat/completions requests with full metadata (text, token IDs, timing, steering config) in a per-model SQLite database at `models/{model}/experiments/store.db`. No configuration needed — tracking starts on server boot.

### Request fields for experiment tagging

All request types (`/v1/chat/completions`, `/v1/completions`, `/v1/encode`) accept optional tracking fields:

| Field | Type | Description |
|-------|------|-------------|
| `experiment` | string\|null | Experiment ID to group this request under. |
| `tags` | object\|null | Arbitrary metadata (e.g. `{"emotion": "afraid", "topic": "morning_routine"}`). Queryable via `json_extract`. |

**Chat/completions**: tracked automatically (untagged requests have `experiment_id=NULL`).

**Encode**: only tracked when `experiment` is set. Returns `experiment_request_id` in the response.

### `POST /v1/experiments` — create experiment

```json
{
  "id": "k25_stories_run3",
  "description": "K2.5 emotion stories, 171 emotions x 100 topics",
  "config": {
    "script": "scripts/emotions/generate_k25_stories.py",
    "git_hash": "abc123",
    "n_emotions": 171
  }
}
```

### `GET /v1/experiments` — list experiments

Query params: `?status=running` (optional filter).

```json
{
  "experiments": [
    {"id": "k25_stories_run3", "status": "running", "created_at": 1740000000.0, ...}
  ]
}
```

### `GET /v1/experiments/{id}` — experiment summary

Returns experiment details with live progress counts:

```json
{
  "id": "k25_stories_run3",
  "description": "...",
  "config": {...},
  "status": "running",
  "counts": {"pending": 0, "generating": 3, "completed": 1247, "failed": 2},
  "total_requests": 1252,
  "total_tokens": 62345,
  "avg_tokens_per_sec": 67.3,
  "elapsed_s": 2526.0,
  "estimated_remaining_s": 5100.0
}
```

### `PATCH /v1/experiments/{id}` — update experiment status

```json
{"status": "completed"}
```

### `GET /v1/experiments/{id}/requests` — list requests

Query params: `?status=completed&limit=100&offset=0`.

### `GET /v1/requests/{id}` — request details

Full metadata for a single request: messages, intervention, response text, token IDs, timing, tags.

### `GET /v1/requests/{id}/projections` — load saved projections

Returns probe projections saved from a tagged encode request.

### `GET /v1/requests/{id}/activations` — load saved activations

Returns activation metadata (shapes, dtypes) for a tagged encode request.

### `GET /v1/status` — live server status

```json
{
  "model": "trinity-probed",
  "steering_mode": "inline",
  "tracking": true,
  "queue": {
    "active": [
      {"id": "req-abc123", "endpoint": "chat", "experiment": "k25_stories",
       "tags": {"emotion": "afraid"}, "elapsed_s": 2.3}
    ],
    "n_active": 3,
    "total_completed": 1247,
    "total_tokens": 62345,
    "uptime_s": 3600.0
  },
  "experiments": {
    "running": [
      {"id": "k25_stories", "completed": 1200, "generating": 3, "failed": 2}
    ]
  },
  "recent_requests": [
    {"id": "req-xyz789", "experiment": "k25_stories", "status": "completed",
     "n_response_tokens": 52, "tokens_per_sec": 71.2}
  ],
  "total_counts": {"completed": 1247, "failed": 2, "generating": 3}
}
```

### Example: experiment script workflow

```python
import requests

BASE = "http://localhost:8000"

# 1. Create experiment
requests.post(f"{BASE}/v1/experiments", json={
    "id": "deflection_v2",
    "description": "Deflection dialogues for 6 target emotions",
    "config": {"n_emotions": 6, "n_dialogues": 100},
})

# 2. Generate with experiment tag (metadata auto-saved)
for emotion in emotions:
    resp = requests.post(f"{BASE}/v1/chat/completions", json={
        "messages": [{"role": "user", "content": prompt}],
        "stream": True, "max_tokens": 256,
        "experiment": "deflection_v2",
        "tags": {"emotion": emotion},
        "probes": [],  # skip probes for max speed
    }, stream=True)
    # ... process streaming response ...

# 3. Check progress
status = requests.get(f"{BASE}/v1/experiments/deflection_v2").json()
print(f"Progress: {status['counts'].get('completed', 0)}/{status['total_requests']}")

# 4. Mark complete
requests.patch(f"{BASE}/v1/experiments/deflection_v2",
               json={"status": "completed"})
```

### Storage

Experiment data lives at `models/{model}/experiments/`:
- `store.db` — SQLite metadata (WAL mode, concurrent-safe)
- `activations/` — raw hidden states from tagged encode requests (`.npz`)
- `projections/` — probe projections from tagged encode requests (`.npz`)

## Startup

```bash
# Standard (55-90 tok/s, CUDA graphs, inline steering):
prism-serve \
  --model trinity \
  --probes-dir results/emotions \
  --port 8000 \
  --max-model-len 16384

# With extra capture layers for probe training:
prism-serve \
  --model trinity \
  --probes-dir results/emotions \
  --capture-layers 10,20,30,40,48,56 \
  --port 8000
```

Install with `pip install vllm-prism` (or `pip install -e .` from the repo root). The vLLM plugin
entry point registers automatically when vLLM starts.
