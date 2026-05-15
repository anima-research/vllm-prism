# Bug post-mortem: SteeringLayer crashes DeepseekV3ForCausalLM on vLLM 0.16

> **Status: RESOLVED** (March 2026). The fix is the `__class__`-swap registration
> path in `prism/steering.py` (`register_steered_model`), which leaves the
> module tree completely unchanged. See "Resolution" at the bottom of this doc.
> This post-mortem is preserved because the failure mode reappears whenever
> someone tries to add a steering hook via `nn.Module` wrapping or
> `register_buffer` on a model that vLLM compiles piecewise.

## Summary

The `SteeringLayer` nn.Module wrapper + `apply_steering` custom op worked for `KimiK25ForConditionalGeneration` (K2.5) but crashed for `DeepseekV3ForCausalLM` (Cogito) on vLLM 0.16 with piecewise CUDA graphs. The error was a tensor count mismatch in the compiled graph segment.

## Error

```
ValueError: too many values to unpack (expected 7)
```

In inductor-generated code at `/tmp/torchinductor_athuser/.../c4pxurhf....py`, line 348:
```python
def call(self, args):
    arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1 = args  # expects 7
    args.clear()
    # ... compiled ops for one graph segment ...
```

The compiled segment was generated expecting 7 tensor inputs, but at runtime receives more.

## Environment

- **vLLM**: 0.16.0 (both nodes)
- **torch**: 2.9.1+cu128
- **CUDA driver**: 575.57.08
- **GPUs**: 8×B200 (both nodes)
- **Nodes**: node1 (kimi env), node2 (blackwell env) — identical vLLM/torch/driver

## What works

| Config | Result |
|--------|--------|
| K2.5 (`KimiK25ForConditionalGeneration`) + SteeringLayer, node2 | **55-72 tok/s** ✓ |
| Cogito (`DeepseekV3ForCausalLM`) + SteeringLayer, node1 | **Crashes** ✗ |
| Cogito (`DeepseekV3ForCausalLM`) + SteeringLayer, node2 | **Crashes** ✗ (same error) |
| Cogito vanilla vLLM (no SteeringLayer), node1 | **Works** ✓ |
| Cogito + SteeringLayer + `enforce_eager=True`, node1 | **6 tok/s** ✓ (too slow for collection) |
| Cogito + SteeringLayer on vLLM **0.15** (Feb 2026) | **Worked** ✓ (confirmed by inference_tech_journal + completed multilayer encode) |

## Architecture

### How SteeringLayer works

```python
class SteeringLayer(nn.Module):
    def __init__(self, wrapped_layer, layer_idx, ...):
        self.wrapped_layer = wrapped_layer  # original DeepseekV2DecoderLayer

    def forward(self, *args, **kwargs):
        output = self.wrapped_layer(*args, **kwargs)
        if self._is_decode_step:
            return self._decode_forward(output)
        else:
            return self._prefill_forward(output)

    def _decode_forward(self, output):
        hs, residual = output  # DeepseekV2DecoderLayer returns (hs, residual)
        torch.ops.probe_server.apply_steering(residual, hs, self.layer_idx)
        return output  # return original tuple unchanged
```

### How it integrates with vLLM

1. **Layer replacement**: After `load_weights()`, we replace `model.layers[40]` with `SteeringLayer(model.layers[40])`. State dict keys are unaffected because replacement happens post-load.

2. **Custom op splitting**: `apply_steering` is registered as a splitting op in `compilation_config.splitting_ops`. This tells torch.compile to break the graph at that point:
   ```
   [Compiled segment 1: layers 0-40] → apply_steering (eager) → [Compiled segment 2: layers 41-60]
   ```

3. **In-place mutation**: The custom op uses `mutates_args=("h",)` — it modifies the residual tensor in-place and returns None. The original output tuple flows through the graph unchanged.

4. **CUDA graphs**: Each compiled segment gets captured as a CUDA graph. The splitting op runs in eager mode between graph replays.

### The custom op

```python
@torch.library.custom_op("probe_server::apply_steering", mutates_args=("h",))
def _apply_steering_op(h: torch.Tensor, capture_hs: torch.Tensor, layer_id: int = 0) -> None:
    """In-place steering + capture. h is modified, nothing returned."""
    # Read steering config from /dev/shm
    # Apply steer/floor/ceil in-place on h
    # Clone h for activation capture if encode request
```

## Model forward differences

### DeepseekV3ForCausalLM (Cogito) — CRASHES

```
DeepseekV3ForCausalLM.forward()
  → self.model(input_ids, positions, intermediate_tensors, inputs_embeds)
    → DeepseekV2Model.forward()
      → embed_input_ids(input_ids)
      → llama_4_scaling = None  (no llama_4_scaling config)
      → for layer in layers:
          hidden_states, residual = layer(positions, hidden_states, residual, llama_4_scaling)
                                   ^^^^^ SteeringLayer wraps this at layer 40
      → self.norm(hidden_states, residual)
  → logits_processing
```

### KimiK25ForConditionalGeneration (K2.5) — WORKS

```
KimiK25ForConditionalGeneration.forward()
  → self.language_model(input_ids, positions, intermediate_tensors, inputs_embeds)
    → DeepseekV3ForCausalLM.forward()  (registered as language_model via init_vllm_registered_model)
      → self.model(...)
        → DeepseekV2Model.forward()
          → same layer loop, same SteeringLayer wrapping at layer 40
      → logits_processing
```

K2.5 has one extra level of wrapping (`language_model`). Both reach the same `DeepseekV2Model.forward` with the same layer loop, same decoder layer class. The SteeringLayer wraps the same type of layer in both cases.

**Key hypothesis**: The extra wrapping level in K2.5 changes how torch.compile traces the graph, resulting in a different set of "live" tensors at the splitting point. For Cogito's flatter structure, the tensor count at the split is different between compile time and CUDA graph replay time.

## What we tried

| Approach | Result |
|----------|--------|
| Clear inductor cache + retry | Same error (fresh compile still fails) |
| Committed version from Mar 4 (925f30e) | Same error |
| Install vllm-probe-plugin on node1 | Same error |
| Install flashinfer-cubin on node1 | Same error |
| `compilation_config: custom_ops=["none"]` | Same error |
| `VLLM_USE_V1=0` | Still uses V1 engine, same error |
| `max_model_len=2048` (smaller) | Same error |
| 21 capture layers + sublayers (original working config) | Same error |
| Run on node2 with blackwell env | Same error (GPUs were dirty, but still hit same compile path) |

## Ideas to try

### 1. Monkey-patch forward instead of nn.Module wrapper

Instead of wrapping the layer in a new `nn.Module`, monkey-patch the existing layer's `forward` method directly. This avoids changing the module tree structure, which may be what confuses torch.compile:

```python
original_forward = layer.forward

def patched_forward(*args, **kwargs):
    output = original_forward(*args, **kwargs)
    hs, residual = output
    torch.ops.probe_server.apply_steering(residual, hs, layer_idx)
    return output

layer.forward = patched_forward
```

**Risk**: Dynamo may resolve the class method at trace time, not the instance override (`types.MethodType` issue from inference_tech_journal takeaway #12). However, directly setting `.forward` on the instance (not using `types.MethodType`) might work differently.

**Alternative**: Set `layer.__class__` to a dynamically-created subclass that overrides `forward`. This preserves the module tree structure while changing the forward behavior at the class level (which dynamo respects).

### 2. Debug the tensor count mismatch directly

Add instrumentation to the piecewise backend to log how many tensors each segment receives during compile vs replay:

```python
# Patch vllm/compilation/piecewise_backend.py
# In PiecewiseBackend.__call__, before calling the compiled segment:
print(f"Segment {self.graph_idx}: expected {self.expected_args} args, got {len(args)}")
```

This would pinpoint exactly which segment is mismatched and what extra tensors appear.

### 3. Use `torch.compiler.allow_in_graph` instead of splitting op

Instead of `apply_steering` being a splitting op (which creates piecewise segments), make it an in-graph op that torch.compile traces through:

```python
@torch.compiler.allow_in_graph
def apply_steering_compiled(h, capture_hs, layer_id):
    # Pure tensor ops only — no Python I/O, no /dev/shm reads
    # Would need to pre-load steering configs into GPU buffers
    pass
```

This avoids piecewise compilation entirely — the steering ops become part of the single compiled graph. **Challenge**: All steering config (directions, strengths, types) must be pre-loaded into registered buffers before graph execution, and the op must be branchless (no Python conditionals). This is essentially the approach from inference_tech_journal "Attempt 4" which reached 13 tok/s on vLLM 0.15.

### 4. Move the split point outside the layer

Instead of splitting inside `DeepseekV2Model.forward`'s layer loop, split at a higher level — between `DeepseekV2Model.forward()` and the logits/norm computation. This would require:

- Letting the layer loop run without any splitting
- Capturing activations at layer 40 via a hook or buffer copy (no split)
- Applying steering after the full model forward, on the final hidden states

**Problem**: Steering must happen at layer 40 to persist through layers 41-60. Post-forward steering is too late.

### 5. Two-phase approach: capture without split, steer via pre-computed injection

- Phase 1 (compile-safe): During the layer loop, at layer 40, copy `hs` and `residual` into pre-allocated buffers using `tensor.copy_()` (pure tensor op, no graph break). No splitting op.
- Phase 2 (between steps): Read the buffers, compute steering delta, write it into a "steering injection" buffer.
- Phase 3 (next forward): At layer 40, before calling `wrapped_layer`, add the injection buffer to the residual. Pure tensor add, no graph break.

This separates capture (read) from steering (write) across forward passes. Steering is delayed by one step but avoids any splitting ops. **Trade-off**: One-step delay means the first response token is unsteered.

### 6. Use `register_module_full_backward_pre_hook` or output hooks

vLLM 0.16 compiles away standard forward hooks, but backward hooks or output hooks might behave differently. Test if `register_full_backward_pre_hook` fires during compiled execution (it might, since it runs during the backward pass which may not be compiled).

**Problem**: vLLM doesn't run backward passes during inference.

### 7. Subclass DeepseekV2Model instead of wrapping individual layers

Instead of wrapping `layers[40]`, subclass `DeepseekV2Model` and override its `forward()` to insert steering between layer 40 and layer 41:

```python
class SteeredDeepseekV2Model(DeepseekV2Model):
    def forward(self, ...):
        for i, layer in enumerate(self.layers):
            hidden_states, residual = layer(positions, hidden_states, residual, llama_4_scaling)
            if i == 40:
                torch.ops.probe_server.apply_steering(residual, hidden_states, 40)
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states
```

This keeps the module tree unchanged and puts the splitting op in a natural position in the model's own forward method. The graph still gets split, but the tensor liveness at the split point matches the model's own structure exactly.

**Challenge**: Need to replace `self.model` on the outer `DeepseekV3ForCausalLM` with the subclassed version. And the subclass needs to replicate the full `DeepseekV2Model.forward` including `intermediate_tensors` handling, `llama_4_scaling`, and `get_pp_group()` checks.

### 8. Compare the compiled graphs between K2.5 and Cogito

Dump the torch.compile FX graph for both models (with `TORCH_COMPILE_DEBUG=1`) and diff them. The graph for K2.5 works; the graph for Cogito doesn't. The diff would show exactly what tensors are live at the splitting point in each case.

```bash
TORCH_COMPILE_DEBUG=1 prism-serve --model cogito ... 2>&1 | tee /tmp/cogito_compile_debug.log
```

This produces FX graph dumps in `/tmp/torch_compile_debug/` showing the traced graph, the splitting points, and the tensor arguments to each segment.

### 9. Check vLLM 0.15 → 0.16 changelog for piecewise compilation changes

The issue appeared when kimi env upgraded from 0.15 to 0.16. The vLLM changelog may document changes to piecewise compilation, CUDA graph capture, or custom op handling that explain the tensor count mismatch. Specific areas to check:
- `vllm/compilation/piecewise_backend.py` changes
- `vllm/v1/worker/gpu_model_runner.py` changes (CUDA graph capture logic)
- Custom op / splitting op handling changes
- Any DeepseekV3-specific changes

## Recommended approach

**Start with #8** (compare compiled graphs) — this is diagnostic, not a fix, but it will tell us exactly what's different and guide the solution.

Then try **#1** (monkey-patch forward) or **#7** (subclass DeepseekV2Model) depending on what the graph comparison reveals. Both avoid changing the module tree structure, which is the most likely root cause of the tensor count mismatch.

**#2** (instrument piecewise backend) is the quickest diagnostic if #8 is too noisy.

## Files

| File | Description |
|------|-------------|
| `prism/steering.py` | SteeringLayer implementation (line ~680-780: class, ~294-545: custom op) |
| `prism/server.py` | Server startup, engine creation (line ~1830-1895) |
| `prism/plugin.py` | Entry-point plugin loaded in every TP worker |
| Inductor generated code | `/tmp/torchinductor_<user>/.../*.py` (the failing unpack site) |

## Timeline

- **Feb 14-19**: SteeringLayer developed on vLLM 0.15. Works for Trinity (AfMoE), K2.5 (KimiK25), Cogito (DeepseekV3).
- **Mar 3-4**: Bug fixes committed (chunked prefill capture, token IDs). Still on vLLM 0.15.
- **Mar 19**: kimi env upgraded to vLLM 0.16. Cogito 21-layer sublayer encode completed (server started before or after upgrade?). Subsequent attempts to start Cogito with steering fail.
- **Mar 30**: Confirmed: SteeringLayer + DeepseekV3ForCausalLM crashes on vLLM 0.16 on both nodes. K2.5 (KimiK25ForConditionalGeneration) works fine on 0.16.


## Resolution (March 31, 2026)

The fix lives in `prism/steering.py:register_steered_model`. Instead of wrapping
target decoder layers with an `nn.Module` (`SteeringLayer`), we now create a
dynamic subclass of the original decoder layer class and swap it in-place:

```python
# Closure-captured reference to the original unbound forward
_orig_forward = OrigDecoderLayer.forward

class SteeredDecoderLayer(OrigDecoderLayer):
    def forward(self, *args, **kwargs):
        output = _orig_forward(self, *args, **kwargs)
        return apply_steering(output, layer_idx=self.layer_idx)

for layer in model.layers:
    if layer.layer_idx in target_layers:
        layer.__class__ = SteeredDecoderLayer
```

Why this works where `nn.Module` wrapping did not:

- **No new modules**: the module tree is byte-identical to the unsteered model.
  vLLM compiles the same graph; no extra `arg_*` shows up at the splitting
  point.
- **No new parameters or buffers**: avoids the `register_buffer` issue that
  changed the compiled graph argument count.
- **Survives `torch.compile`**: the subclass`s `forward` is closure-captured
  before compile and reused by reference. Inductor traces through the
  subclass exactly as it would the original.
- **Per-instance**: only the target layers get the subclass; others remain
  unchanged. No global registry, no patches that survive process restart.

This works across the architectures we tested (AfmoeForCausalLM,
KimiK25ForConditionalGeneration, DeepseekV3ForCausalLM, GlmMoeDsaForCausalLM,
LlamaForCausalLM, Qwen3ForCausalLM, MistralLarge3ForCausalLM).

