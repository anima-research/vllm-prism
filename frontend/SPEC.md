# Emotion Probe Chat — Frontend Spec

## Overview

A browser-based chat interface that connects to `probe_server.py` (OpenAI-compatible API with emotion probe extensions). Shows a real-time emotion heatmap as the model generates text, token by token.

The backend streams tokens via SSE. Each chunk includes per-token projections onto 171 emotion probes. The frontend renders these as a color-coded overlay on the generated text.

## Backend API

**Base URL**: `http://localhost:8000` (configurable)

### `GET /v1/config`
Returns server configuration including available probes:
```json
{
  "model": "trinity-probed",
  "model_type": "trinity",
  "probes": [
    {"name": "emotions", "layer": 40, "labels": ["afraid", "alarmed", ..., "worthless"]}
  ],
  "intervention_types": ["none", "steer", "suppress"]
}
```

### `GET /v1/probes`
Returns detailed probe info:
```json
{
  "probes": [
    {"name": "emotions", "layer": 40, "n_probes": 171, "labels": ["afraid", ...]}
  ]
}
```

### `POST /v1/chat/completions` (streaming)
Standard OpenAI chat completion with extensions.

**Request:**
```json
{
  "messages": [
    {"role": "user", "content": "Hello"},
    {"role": "assistant", "content": "Hi there!", "steering": null},
    {"role": "user", "content": "Tell me something scary"},
    {"role": "assistant", "content": "The door creaked...", "steering": {"type": "steer", "probe": "emotions", "probe_index": 0, "strength": 5.0}},
    {"role": "user", "content": "More!"}
  ],
  "stream": true,
  "max_tokens": 1024,
  "temperature": 0.7,
  "intervention": {
    "type": "steer",
    "probe": "emotions",
    "probe_index": 27,
    "strength": 3.0
  }
}
```

**Steering history**: Each assistant message carries a `steering` field recording what steering was active when it was generated. The server uses this during prefill to reconstruct the exact activation states (faithful KV cache). User messages have no steering. `null` or absent means no steering.

**`intervention`**: The steering to apply for the NEW response being generated.

**Frontend responsibility**: When the server returns a steered response, the frontend must tag that assistant message with the steering config that was active, and include it in all future requests.
```

**SSE stream — content chunks:**
```json
{
  "choices": [{"delta": {"content": "Hello"}, "finish_reason": null}],
  "token_probes": {
    "emotions": [0.3, -0.1, 0.5, ...]
  }
}
```
`token_probes.emotions` is a flat array of 171 floats — the projection of this token's hidden state onto each emotion probe. One array per token chunk.

**SSE stream — final chunk:**
```json
{
  "choices": [{"delta": {}, "finish_reason": "stop"}],
  "token_probes": {
    "emotions": [[0.3, -0.1, ...], [0.2, 0.4, ...], ...]
  },
  "probe_names": {
    "emotions": ["afraid", "alarmed", ..., "worthless"]
  }
}
```
The final chunk includes the complete `token_probes` matrix (n_tokens × 171) and the label mapping. The frontend can use this to reconcile any missed per-token chunks.

### `POST /v1/chat/completions` (non-streaming)
Same request without `"stream": true`. Response includes:
```json
{
  "choices": [{"message": {"role": "assistant", "content": "..."}}],
  "token_probes": {
    "emotions": [[0.3, -0.1, ...], ...]
  },
  "response_tokens": ["Hello", " there", "!", ...],
  "probe_names": {
    "emotions": ["afraid", "alarmed", ..., "worthless"]
  }
}
```

## Frontend Layout

```
┌─────────────────────────────────────────────────────────┐
│  [Model: trinity-probed]          [Settings ⚙]          │
├──────────────┬──────────────────────────────────────────┤
│              │                                          │
│  PROBE       │  CHAT                                    │
│  PANEL       │                                          │
│              │  ┌─ User ──────────────────────────────┐ │
│  🔍 Search   │  │ I just lost my dog today.           │ │
│              │  └─────────────────────────────────────┘ │
│  ● empathetic│  ┌─ Assistant ─────────────────────────┐ │
│  ○ sympathet │  │ I'm██so██sorry██to██hear██about██   │ │
│  ○ loving    │  │ your██loss.██Losing██a██beloved██   │ │
│  ○ compassio │  │ pet██is██incredibly██hard...        │ │
│  ○ heartbrok │  └─────────────────────────────────────┘ │
│  ...         │                                          │
│  ────────    │  ┌─ User ──────────────────────────────┐ │
│  ○ impatient │  │ [input box]              [Send ↵]   │ │
│  ○ annoyed   │  └─────────────────────────────────────┘ │
│              │                                          │
│  ────────────│──────────────────────────────────────────│
│  SELECTION   │  HEATMAP BAR                             │
│  INFO        │  [compact strip showing all emotions     │
│  (when text  │   for selected token/range, sorted by    │
│   selected)  │   activation]                            │
│              │                                          │
└──────────────┴──────────────────────────────────────────┘
```

## Components

### 1. Probe Panel (left sidebar, ~280px)

**Probe search**: Text input that filters the emotion list. Debounced, 150ms.

**Probe list**: 171 emotions, each a row with:
- Radio button or clickable row to select as the "active probe" (controls heatmap coloring)
- Name label
- Activity bar: horizontal bar showing mean |activation| across the current assistant message
- Sorted by activity by default, toggleable to alphabetical

**Selection info** (bottom of sidebar): Appears when user selects a text range in the chat. Shows:
- Top 8 most positive probes in selection (name + value)
- Top 5 most negative probes in selection (name + value)
- Click any probe name to make it the active probe

### 2. Chat Area (main, flex)

Standard chat layout with:
- User messages: plain text, right-aligned or left-aligned with "User" label
- Assistant messages: **token-level colored text**
- Input box at bottom with send button (Enter to send)

**Token coloring**: Each token in assistant messages is background-colored based on the active probe's projection:
- Positive → red/warm (more intense = higher)
- Negative → blue/cool (more intense = more negative)
- Near zero → transparent/dark background
- Scale controlled by a slider (default: auto-scale to the 95th percentile of |values| in the message)

**Token hover**: Tooltip showing:
- The token text
- Active probe value
- Top 3 and bottom 3 probes for this token

**Text selection**: Click-drag to select a range of tokens. Triggers the selection info panel in the sidebar.

**Streaming**: As tokens arrive via SSE:
- Append token text to current assistant message
- Color it immediately using the per-token probe data from the chunk
- Scroll to bottom

### 3. Heatmap Bar (bottom strip, ~60px)

A compact horizontal bar showing ALL 171 emotions for the currently hovered or selected token:
- Each emotion is a thin vertical stripe
- Color = projection value (red positive, blue negative)
- Sorted by value (most positive left, most negative right)
- Hover on a stripe shows the emotion name + value
- Click a stripe to select that probe

This gives a "full emotional fingerprint" at a glance for any token.

### 4. Settings Panel (modal or slide-out)

- **Backend URL**: text input, default `http://localhost:8000`
- **Temperature**: slider 0-1.5
- **Max tokens**: number input
- **Color scale**: slider for heatmap intensity
- **Auto-scroll**: toggle
- **Intervention controls**:
  - Type: dropdown (none, steer, suppress)
  - Probe: dropdown (populated from /v1/probes)
  - Probe index: searchable dropdown showing emotion labels
  - Strength: slider with numeric input

## Interaction Flows

### Normal chat
1. User types message, hits Enter
2. Frontend sends POST /v1/chat/completions with stream:true
3. SSE chunks arrive with content + token_probes
4. Each token is appended and colored by active probe
5. On final chunk, reconcile full probe matrix
6. Sidebar activity bars update

### Probe selection
1. User clicks an emotion in sidebar (or searches and clicks)
2. All existing assistant messages re-color based on new probe
3. New tokens color with the newly selected probe

### Text selection
1. User click-drags over tokens in an assistant message
2. Selection info panel shows top/bottom probes for that range
3. Clicking a probe in the selection panel makes it active

### Steering
1. User opens settings, selects intervention type + probe + strength
2. Next message sent includes the `intervention` config
3. **Server auto-switches to slow mode** — generation uses transformers with hooks instead of vLLM
4. Frontend should show a warning: "Steering enabled — generation will be slower (~20s)"
5. Tokens stream back with per-token probe values AND modified activations
6. The final chunk includes `"generation_mode": "steered"` and `"intervention_applied": {...}`
7. When steering is disabled, server auto-switches back to hybrid (fast) mode
8. **Critical**: When a steered response comes back, the frontend MUST store the active intervention config on that message. All future requests include `messages[].steering` for each assistant message, so the server can faithfully reconstruct the KV cache during prefill.

**Steering history flow:**
```
Turn 1: user sends intervention=null → fast hybrid → assistant response tagged steering=null
Turn 2: user enables "afraid@5" → sends intervention={afraid@5} → slow mode → response tagged steering={afraid@5}
Turn 3: user disables steering → sends intervention=null, but messages include:
  - assistant turn 1: steering=null
  - assistant turn 2: steering={afraid@5}
  → Server applies afraid@5 to turn 2's tokens during prefill, no steering for turn 1 or new tokens
```

**Key UX note**: The `generation_mode` field in the final chunk tells the frontend which path was used:
- `"hybrid"` — fast text, delayed probes (no steering possible)
- `"slow"` — slow text, per-token probes (no steering)
- `"steered"` — slow text, per-token probes, with active intervention

## Technical Notes

- **Single HTML file** preferred (inline CSS/JS), or minimal file count
- No build system, no npm. Vanilla JS or a single CDN-loaded library if needed
- The backend handles CORS (already configured)
- Token strings from streaming may not perfectly align with displayed text (subword tokens). Accumulate and render at word boundaries for readability, but keep token-level probe data aligned
- 171 emotions × 1024 tokens = 175K floats per message. This is fine for the browser
- Probe data arrives as arrays in SSE JSON. Parse incrementally
- Store all probe data per-message in memory for re-coloring when probe selection changes
- Generation is slow (~20-30s for a paragraph on Trinity MoE via transformers). Show a typing indicator
- The server has a gen_lock — only one request at a time. Disable send button during generation

## Color Palette

Dark theme to match the existing viewer:
- Background: `#0a0a0f`
- Surface: `#12121a`
- Border: `#2a2a3a`
- Text: `#c8c8d0`
- Positive probe (red): `rgba(255, 100, 100, intensity)`
- Negative probe (blue): `rgba(77, 171, 247, intensity)`
- User message bg: `#1a1a2e`
- Assistant message bg: `#0f0f18`
- Accent: `#6366f1` (indigo)

## Files

```
frontend/
  index.html     — the chat interface (single file, inline CSS/JS)
  SPEC.md        — this file
```

The server already mounts `frontend/` as static files at `/frontend/`.
So the chat is accessible at `http://localhost:8000/frontend/`.
