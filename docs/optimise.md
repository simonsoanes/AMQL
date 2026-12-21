# Optimise a text container

Use **Studio → Tools → Slim Containers → optimise** beside Strip, or run the following commands. Choose a source with its tokenizer and a single decoder-stack representation. Use Strip first if you have multiple encodings. Keep the report outside the source.

```sh
amql-cli optimise ./model --suite cases.json --judge self --report trials.json
amql-cli optimise ./model --from-report trials.json --out ./compact
```

For a single run, add `--out ./compact` to the first command. Omit both output flags for a console preview. In Studio, select the generation suite, optional trial report filename and optional new export directory. Advanced options include the judge, reduction controls and saved report. To export a saved plan, clear the generation suite, search overrides, judge and old report destination, then select **Export saved plan** and enter a fresh output path.

## Generation suite

Save a file such as `cases.json`. Adapt the prompts, expected answers and functional checks to the model before a long run.

```json
{
  "cases": [
    { "prompt": "Answer with the number only. What is 17 + 25?", "contains": "42", "expected": "42" },
    { "prompt": "Return only JSON with one key named city for the capital of France.", "json": true, "contains": "Paris" },
    { "prompt": "Explain rainbows in two sentences.", "minChars": 40, "excludes": "I cannot" }
  ],
  "chat": true,
  "steps": 96,
  "margin": 0,
  "goal": "size",
  "minLayers": 4,
  "maxTrials": 48,
  "windows": [512, 128]
}
```

* Greedy decoding stops at EOS or `steps` (default 64). Enable `chat` only with a chat template. Include long prompts to test context beyond each proposed window. Keep a held-out set for final evaluation.
* All answers must be nonempty after trimming, contain no replacement character and pass the specified case-sensitive substring, minimum length and JSON syntax checks. Three consecutive copies of a sequence of one to eight words fail by default. Set `rejectLoops` to false on cases requiring repetition. A failure anywhere skips judging for that trial.
* Each reference is `expected` or the original generation. Trimmed exact matches pass. Differences require a positive verdict or count against the margin. A margin of 0.05 permits one unsuitable answer out of 20, including when validating the baseline against supplied references. Functional checks are mandatory even with a positive margin.
* Choose one judge. `--judge self` uses the unchanged original. `--judge ./teacher` uses another generative container with its own tokenizer. The judge must answer YES to suitability and NO to a separate question about loss, ignoring case and surrounding whitespace. Use explicit functional assertions to catch errors that a weak teacher might overlook. `--decision ./von` compares No and Yes logits. For a single-label classifier use `--decision ./classifier` and set `acceptLabel` in the suite to its positive label. A pair template gets the prompt plus reference and the candidate. Otherwise the classifier receives JSON with all three fields. Without a judge, differences count as unsuitable.
* Reports contain prompts and generated text. Treat them as potentially sensitive. Only replay trusted reports. Replay checks the source index hash, rebuilds the selected configuration, verifies segment integrity and requires identical generations before publishing the new directory. The source remains unchanged.

## Search controls

CLI options override the corresponding suite values. The search starts from the original and tries the largest cut first on each axis. Failed cuts shrink the upper bound. Passing cuts advance the lower bound. Each new axis starts from the strongest passing cut on the previous axis. Individual earlier layers are tested after the coarse searches. Non-monotonic quality can hide better combinations.

| Suite key | CLI | Meaning |
| --- | --- | --- |
| goal | --goal | `size` selects the smallest passing decoder tensor payload, preferring later ties. `speed` selects the highest observed generated tokens per second after a warm-up prefill. `memory` selects the smallest payload plus one sequence's KV cache (BF16 keys and values, capped by any window) and recurrent state at `convert.context` tokens (default 32,768). `structure` takes the last passing change. |
| margin | --margin | Unsuitable fraction in [0,1), default 0. |
| minLayers | --min-layers | Keep at least this many layers (default 1). Set to the full count to disable depth cuts. |
| maxTrials | --max-trials | Candidate budget excluding baseline and export replay (default 64). |
| mixer | --mixer | Optional `softmax` or `linear_attention`. Replace the other kind with the nearest donor's trained mixer and geometry. Requires compatible self_attn and linear_attn tensor conventions in a hybrid stack. |
| windows | --windows | Sliding attention widths for softmax layers, e.g. `512,128`. The search varies how many layers use each window. |
| widthPercent | --width-percent | Optional maximum extra percentage cut to the post-depth container byte budget, 0–99. Star-Elastic ranks dense FFN channels and grouped attention heads on the prompts and slices compatible weights. |
| convert | --convert, --convert-steps, --convert-tokens, --convert-distill | Optional. Convert softmax attention layers into trained recurrent (gated-delta) layers, which keep a fixed-size state instead of a KV cache. Needs calibration text and training; see below. Cannot be combined with widthPercent. |

Depth trials remove a suffix from the execution plan. Mixer trials bind views of existing weights, keeping the target FFN. Window trials edit the in-memory policy. Width trials require temporary copies of the reduced stack and sliced container, so allow disk space for both. Conversion trials write converted containers to a temporary directory. Axis settings are optional. The default searches depth only. Models with explicit depth dependencies such as loops or block residuals are unsupported. Test on a representative workload. Speed includes prefill and decoding, excludes judge time and is sensitive to cache state, output length and device load. Payload size excludes metadata and other segments.

## Convert attention to recurrent layers

A softmax attention layer keeps every past key and value: its KV cache grows with the context. A recurrent layer keeps a fixed-size state instead. The convert axis turns chosen softmax layers into **Gated DeltaNet** layers (Yang et al., 2024), the runtime's `linear_attention` operator, which both the inference runtime (CPU and CUDA) and the trainer execute. Its recurrence extends Mamba-2's per-head gated decay with the delta rule's targeted overwrite, so it covers what a Mamba-2 conversion would; `mamba2` is only a name in the graph format, with no runtime or trainer behind it, so conversion does not produce it.

A converted layer does not work out of the box: the new mixer computes a different function from softmax attention and must be trained. The optimiser follows LoLCATs (Zhang et al., 2024) and "The Mamba in the Llama" (Wang et al., 2024):

1. **Initialise from the attention weights.** Q→q, K→k, V→v and O→out. With grouped-query attention each query head gets its own key and value head, a copy of its group's KV head (nothing is averaged). When the stack already has linear layers, their layout is kept and, where it has fewer key heads than value heads, each key head's q and k are the mean of the heads that share it. A sigmoid output gate on the queries becomes the gate z; without one, z starts at 0 (σ(0) = ½, compensated by a norm weight of 2). An existing layout with a SiLU gate is taken as it is: there z = 0 gives silu(0) = 0, so the layer starts silent and transfer training grows it, and an attention with a sigmoid output gate is refused under such a layout (its gate half would be read through the wrong function). The short conv starts as the identity. The decay starts with in_proj_a at 0 and A and dt spread across heads on log scales (A from 1 to 16, dt from 0.001 to 0.1, the Mamba-2 initial ranges), so heads remember for different lengths. β starts at ½.
2. **Attention transfer.** The original model runs over the calibration text and each converted layer's mixer input and output are captured. Each new mixer, and only it, is then trained to reproduce its layer's attention output (mean squared error, AdamW, everything else frozen), after one least-squares rescale of its output norm. Each layer is trained once from the original's activations, so a layer's weights do not depend on which other layers convert, and the search reuses them across trials.
3. **Optional end-to-end distillation** (`distillSteps`). The converted set is distilled from the original with the on-policy distiller of `train --teacher`: the converted model samples continuations of calibration prompts, the original grades them, and only the converted mixers train. This runs once per converted set the search tries.

What does not carry over: RoPE (the delta rule has no positions; the conv and the decay carry order and recency), per-head q/k norms (the delta rule L2-normalises q and k), projection biases, a sliding window and a logit softcap. Layers with sinks, a relative bias, a sparse indexer, key/value convolutions, a per-head gate, a separate output-gate projection, separate inputs or position log-scaling are not converted. Looped and block-residual stacks, hyper-connection and depth-linked stacks are refused, as are stacks that run by visit for any other reason (any row-exact layer: a selection-biased or packed MoE router, a conditioned attention, a per-input norm; the visit path has no gated-delta layer), quantised stacks (any FP8, FP4 or integer tensor; convert the full-precision model, then quantise), layers that are already recurrent and, in a hybrid, attention layers whose head layout does not fit the stack's existing linear layout.

The GPU engine runs gated-delta layers with key heads of 64 or 128 and value heads a multiple of 32 up to 256. A layout outside that (a new layout takes the attention head dim, so head dims of 16, 32, 80, 96 or 256) is refused by default: the converted model would fall back to the managed CPU runtime, far too slow for a real model. `allowManagedOnly` (`convert-mixer --allow-cpu-only`) converts anyway, for small test models. Heads are not split or merged to fit: that would not be the same function.

### Search and report

Layers are ranked by their transfer residual, the fraction of the attention output's mean square the trained mixer leaves unexplained on held-out windows: easiest first. The first and last layers are protected by default. The binary search then tries the largest number of conversions first, like any other axis; later window trials skip converted layers. Report fields under `conversion`: the selected layers, the ranking, each trained layer's initial and final relative residual and loss and the KV bytes it frees, KV bytes per sequence before and after at the stated context, the recurrent state added, calibration and trained tokens, training seconds, and the distillation cost and reverse KL. The trained mixers are written beside the report as `<report>.mixers.safetensors` (f32) and their SHA-256 recorded; `--from-report` rebuilds the conversion from them, never by retraining, and refuses a changed or missing file; a replay that writes a report copies the file beside it under the new report's name, so that report replays in turn. Keep the two files together. KV bytes after conversion are those of the final plan: dropped layers hold nothing, a layer given another's mixer holds what that mixer holds and a window caps a layer. Layers the mixer stage gives away or replaces are not converted. An exported container's `convert` record in index.json names its layers in the exported stack's numbering.

```json
"convert": { "calibration": "calibration.txt", "stepsPerLayer": 200, "tokens": 8192, "seqLen": 128, "distillSteps": 0, "protectFirst": 1, "protectLast": 1, "context": 32768 }
```

| Key | Default | Meaning |
| --- | --- | --- |
| calibration | required | Plain text, or JSONL with `text` (or `prompt` and `completion`) fields, relative to the suite file. Use text like the model's real workload. |
| stepsPerLayer | 200 | Attention-transfer steps per layer (`--convert-steps`). |
| tokens, seqLen | 8192, 128 | Calibration tokens captured, in windows of this length (`--convert-tokens`). |
| batch, learningRate | 4, 1e-3 | Windows a step and the peak transfer learning rate (cosine to a tenth). |
| distillSteps, distillLearningRate, distillSamples, distillNewTokens | 0, 1e-4, 2, 32 | End-to-end distillation per converted set (`--convert-distill`). |
| protectFirst, protectLast | 1, 1 | Layers at each end that stay attention. |
| context | 32768 | Context length at which KV savings (and goal `memory`) are stated. |
| device | cpu | `cuda` trains on the GPU (honours `--gpu-memory`). Distillation on `cuda` holds two models at once, the original on the GPU engine and the converted one in the trainer in f32; it is refused when that estimate exceeds the `--gpu-memory` cap. |
| allowManagedOnly | false | Convert into a layout the GPU engine cannot run (see above). |
| scratch | system temp | Directory for the converted containers written while searching. |

`amql-cli convert-mixer <container> --layers 5,9 --calibration text.txt --out <dir>` converts chosen layers directly with the same steps (`--steps`, `--tokens`, `--seq-len`, `--lr`, `--distill`, `--distill-lr`, `--device`, `--weights mixers.safetensors` with `--force` to replace one, `--scratch`, `--allow-cpu-only`); `--out` must be new and outside the source and appears only when complete. It prints each layer's transfer residual and the memory arithmetic.

### Memory arithmetic

Per sequence, a softmax layer holds 2 × n_kv × d × L × 2 bytes of BF16 keys and values at context L (L capped by a window). A converted layer holds n_v × d_k × d_v × 4 bytes of f32 state plus (kernel − 1) × (2·n_k·d_k + n_v·d_v) × 4 bytes of conv history, whatever L is. For a layer with 32 query heads, 8 KV heads and head dim 128 at 32,768 tokens, that is 128 MiB of KV cache against about 2.1 MiB of state, so converting 16 of 32 such layers frees about 2 GiB per sequence. The weights grow instead: a converted layer's q, k and v projections have one head per query head and the gate z is new, so the mixer's weights roughly double (about 84 MB more per layer in BF16 for that example). Use goal `memory` to weigh both; goal `size` will not favour conversion.

### Expected quality cost

Attention transfer alone recovers part of each layer's output, not all of it: expect quality to fall as more layers convert, more on tasks that need exact recall from far back in the context (the state is a fixed-size summary, not a lookup). The cited work keeps a share of attention layers and recovers most of the original quality only after end-to-end distillation on tens of millions of tokens or more; a few hundred steps on a few thousand calibration tokens will usually allow only a few conversions to pass a strict suite. On a tiny random-weight test model (2 of 4 layers converted, held-out text) the conversion as initialised agreed with the original's top token on 22.9% of positions (KL 0.73), after 200 transfer steps per layer 30.2% (KL 0.64), and after 40 distillation steps 30.2% (KL 0.61); this shows the mechanism moving the right way, not the quality to expect on a trained model. Training time grows with the number of eligible layers (each is trained once) and, with distillation, with the number of sets the search tries. Capture holds tokens × hidden × 8 bytes per eligible layer in host memory. Conversion writes a full container copy for the starting point and one for each converted set the search tries, under `scratch` (a set whose trial is rejected is deleted at once, distillation's working copy when it ends, everything else when the run ends), and, like a depth prune, reads the decoder stack whole while writing one, so allow disk and host memory for that.

## Server

Start the server with a model store, training runs enabled and amql-cli available. Use management authentication. POST JSON to `/amql/optimise` with model-store names, for example

```json
{
  "container": "original",
  "judge": "self",
  "suite": { "cases": [ { "prompt": "Write a haiku about snow." } ], "chat": true, "minLayers": 4 },
  "export": false
}
```

To trial conversion, add a `convert` object to the suite without a calibration path and send the calibration text itself as `calibration` in the request body; the server writes it into the run directory. Calibration text is limited to 16 MiB, and a `convert` object naming a calibration or scratch path, in any letter case, is refused. The report's mixer weights file is listed with the run's files.

The response returns a run name. The job shares the training supervisor and its single-run limit. Use `decision` instead of `judge` for a decision or classifier container. Set `export` to true for immediate export, or POST `{"container":"original","fromRun":"optimise-…"}` to the same endpoint later.

* GET `/amql/training/runs/{name}` for state and `/amql/training/runs/{name}/output` for progress.
* GET `/amql/optimise/{name}/report` for the JSON report.
* GET `/amql/training/runs/{name}/files` and `/amql/training/runs/{name}/files/export/{path}` to list and retrieve exported files. Export stays under the run directory and does not replace a served model.
