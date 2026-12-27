# Muse Glimmer 1.5

Meta's `meta-models/Muse-Glimmer-1.5-30B` (Apache 2.0, not gated, `model_type: muse_glimmer`,
image-text-to-text). Prepared from its config, tensor names and the Transformers reference source
only: **the real checkpoint has not been downloaded, imported or run.** Everything below was checked
on a tiny random-weight model of the same architecture (`tests/Amql.Tests/fixtures/muse-glimmer-tiny`,
made by `make_muse_glimmer_tiny.py` with Transformers 5.24.1).

## What it is

52 layers, hidden 6656, 32 query heads over 2 key/value heads of 128, SwiGLU 19968, vocabulary
202048, context 1,048,576. Three sliding-window layers (2048, RoPE base 500000) then one full layer
with no position encoding, thirteen times. A 50-layer vision tower (width 1536) with a two-layer
adapter and a projection.

## How the import describes it

Nothing after the import knows the family. `family-conventions.json` holds what the config leaves
unstated (`muse_glimmer`, `muse_glimmer_text`); the rest is read from the config.

| In the model | In the container |
|---|---|
| weightless RMS norm of every embedding row | `head.embedding_norm` |
| four `(1 + w)` norms per layer; inputs at `rms_norm_eps`, outputs at `post_norm_eps` | `norm.pre`, `norm.pre_ffn`, `norm.post` (`pre_ffn` is new: the norm into the FFN when it is not the post spec) |
| plain-weight final norm | `norm.final_norm` with offset 0 (`final_norm_weight_offset`) |
| weightless per-head RMS norm of queries and keys, queries × `qk_scale_factor` | `parameter_free_qk_norm` q, k; the factor is folded into `score_scale` |
| `layer_rope_theta` (0 on full layers) | each layer's position policy (`none` or RoPE at that base) |
| `attn · sigmoid(gate_proj(x))` before `o_proj` | the existing output gate held in the query projection: `gate_proj` is stored interleaved with `q_proj` (each head's query rows, then its gate rows), byte for byte |
| `output_multiplier`, then `final_logit_softcapping` | `head.output_multiplier`, `head.final_logit_softcapping` |

On the device engine the embedding norm and the weightless Q/K norm are run with existing kernels
(`amqe_norm` over the embedded rows; the weighted per-head Q/K norm with a weight of ones). No
native code changed.

## Verified (tiny model only)

- CPU: logits match Transformers (2e-3) for a prompt and a token at a time.
- Device engine against the CPU path: prompts, one-token steps and three sequences decoding
  together (`MuseGlimmerGpuTests`), at 1e-3 of the largest logit with f32 cache rows and exact
  prompts, 2e-2 with FP16 rows or BF16 prompts. The comparison uses weights already rounded to FP16
  values (the engine stores FP16; unrounded, this model's sharp scores show that rounding as 2e-3).
- The gate fold is byte-exact; a quantised gate pair is refused by name.

## Not verified, or not supported

- **The real checkpoint**: not imported, not run. BF16 at this size, the 1M context, memory and
  speed are untested.
- **Images and video**: the tower, adapter and projection are kept in the container, but no vision
  operator reads this tower (separate q/k/v, window layers, pixel-shuffle adapter, resampled
  position grid). An image is refused. Not done.
- **Tool calls**: the chat template renders, and thinking is learned (`to=self` messages), but the
  call form is not learned by the probe ("its calls' parameters do not open the same way each").
  Calls are a message addressed to the tool's name; not done.
- **`-NVFP4` and `-INT4` checkpoints**: refused, because the gate and query projections carry
  separate tensor scales. Import BF16 and quantise the container.
- **The `-assistant` drafter**: not looked at. A drafter beside an embedding norm is refused by the
  engine, as is tensor-parallel division of the embedding table.
- **Export to Hugging Face layout**: the folded gate is not split back out.
- **Training**: untouched and untested for this model.
- The tokenizer file (byte-level BPE with a split pattern, 200000 + 2048 tokens) was inspected but
  not run through AMQL's tokenizer.

## First run, later

```
hf download meta-models/Muse-Glimmer-1.5-30B --local-dir D:\models\muse-glimmer-1.5-30b      (59.6 GB)
amql-cli encode D:\models\muse-glimmer-1.5-30b --out D:\containers\muse-glimmer-1.5 --no-vision
amql-cli quantise D:\containers\muse-glimmer-1.5 --out D:\containers\muse-glimmer-1.5-nvfp4 --format nvfp4
amql-cli generate D:\containers\muse-glimmer-1.5-nvfp4 --prompt "Hello" --gpu-memory 24G
```

These lines were not run; the command forms are from `amql-cli`'s usage text. BF16 weights are
about 60 GB, so a 32 GB card needs the container quantised first.
