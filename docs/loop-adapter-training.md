# Training a loop adapter

A loop adapter (docs/loop-adapters.md, the inference side) runs a range of a model's layers more than once over
the same rows, with small bridge tensors between the passes. The model's own weights stay frozen; only the
bridges train. One pass is the model, bit for bit. This document is the training side: the method in AMQL's
terms, what the training stack already has, what is missing, and what it costs in memory.

Status (2026-12-29): **phase A** is built and tested: the bridge operations, the loss, the zero-gate start,
the parameter groups and the optimiser step (`src/Amql.Train/Loop/`). **Phase B** (training through the plan,
the boundary cache, the CLI, held-out reporting, the Studio stage) waits for the inference work: it needs the
plan to carry a loop adapter, which is being written now.

## The method

Write L for the model's layers, `[S, E)` for the repeated range ("the core"), the layers below S the prelude
and the layers from E up the coda. The residual is `streams × hidden` wide (a multi-stream model: 4 × 2048 for
the 35B-A3B shape this was first done on); every norm and RMS below is per stream.

A forward pass at T passes:

1. **Prelude, once.** The residual entering layer S is the **anchor** `a`. It depends only on frozen weights,
   so it is computed once per training sequence and kept (the boundary cache).
2. **Pass 0** runs the core on `a` with no bridge and no gradient: its exit is `s₀`, also a constant (the
   reference trainer runs it under `no_grad`). At T = 1, `s₀` goes to the coda and the result is the model.
3. **Passes p = 1 … T−1.** Each starts from the **entry**
   ```
   ns = norm(s_{p−1}) ⊙ w_prev,  na = norm(a) ⊙ w_anchor          (per-stream RMS norms)
   δ  = up · down · [ns, na]                                        (rank r, inputs 2·width)
   x  = a + carry ⊙ (match(ns, a) − a) + inject ⊙ match(δ, a)
   ```
   where `match(v, ref) = v · rms(ref) / rms(v)` per stream. Before each layer l of the mixer set (by default
   one every quarter of the core), a **mixer** joins the residual:
   ```
   δ = up · down · (norm(s_{p−1}) ⊙ w_l)
   x = x + scale ⊙ x + gain ⊙ match(δ, x)
   ```
   Every gate is `tanh(base + by_pass[i] + by_left[j])`, a row over the residual's width, where
   `i = p − 1` and `j = T − 1 − p` are the passes before and after this one, both clamped to the trained slots
   (`min(slots − 1, trained_passes − 2)`), so more passes than were trained reuse the last slots.
4. **Coda and head**, frozen, on the last pass's exit.

This is the RMS-matched form (the reference's `delta_rms_match`, its "v4 open-channel" contract) with mixers
that read the previous pass's exit (`mixer_source = core_exit`), which is what `GenericRuntime.LoopAdapter.cs`
serves. The reference trainer has other forms (mixers reading the same layer's input in the previous pass, an
unmatched δ, LoRA on the core's projections, a router LoRA); none is built here, and the published adapter has
LoRA rank 0.

**What the RMS is matched to is a constant to the gradient.** At the entry the reference is the anchor (a
constant anyway); at a mixer it is the running residual `x`, and the reference trainer detaches it
(`rms_match(delta4, x4.detach())`). So only δ's direction and the gates learn from the matching; `x` still gets
the gradient of the `x + scale ⊙ x` part. `LoopOps.RmsMatch` does the same.

**Zero gates.** All gates start at zero. Then every pass's entry returns the anchor and every mixer its input,
exactly, so pass p reruns the core on the anchor and every T gives the model (step 0 is the base at any pass
count), while every gate's gradient (`hat − a`, `match(δ, a)`, `x`, `match(δ, x)`, times `1 − tanh²(0) = 1`) is
not zero. The low-rank reads start random (`down ~ N(0, 1/inputs)`, `up ~ N(0, 1/r)`; their scale does not
matter, δ is RMS-matched) and get no gradient until a gate moves.

**Passes per step** are drawn from a set, by default {2, 3}, one draw for the whole optimiser step.

### The loss

Rows are the supervised positions of the micro-batch. With the one-pass model's distribution `p₁` (the
**teacher**: the base, since the gates do nothing at one pass), per row:

| term | value | weight |
|---|---|---|
| CE | `−log p(target)` | `cᵢ = ce_maskᵢ · (1 + γ·tanh(nll₁ᵢ / 2))`, `nll₁` the teacher's loss on the target (focal; γ = 0 turns it off) |
| KL | `Σ_{j∈K} p₁(j)(log p₁(j) − log p(j)) + r₁(log r₁ − log r)` over the teacher's top K = 128, `r₁ = 1 − Σ_K p₁`, `r = max(1 − Σ_K p, 1e-6)`, the bucket dropped when `r₁ ≤ 1e-12` | `kᵢ`, λ = 0.2 |
| stop hazard | `KL(Bern(q) ‖ Bern(P))`, q and P the teacher's and the looped chance of a stop token (both clamped to [1e-7, 1 − 1e-7]) | `sᵢ` (inside thinking, in the reference), λ = 0.15 |

`L = Σ cᵢ·CEᵢ / max(1, Σc) + 0.2 · Σ kᵢ·KLᵢ / max(1, Σk) + 0.15 · Σ sᵢ·Hᵢ / max(1, Σs)` (the reference's
`_WeightedChunkedHeadFn`). The stop tokens are the model's end of thinking and end of turn (taken from its
chat template in phase B, not named in code).

The teacher never changes during a run, so its part of every row (top K ids and log-probabilities, the stop
probability, the loss on the target: about 1 KiB a row at K = 128) is computed once and kept with the boundary
cache; a step then runs no one-pass forward at all.

The head is applied a chunk of rows at a time (64 MB of logits by default) and each row's loss and gradient on
the logits are computed in double precision on the host, as the block drafter's distributional losses are. The
gradient is the exact derivative of L as written, floors included: where a floor binds, that term is a
constant and gives nothing. Unfloored, it is the reference's closed form (CE's `p − onehot`, the KL's `p − p₁`
on K and `p(1 − r₁/r)` off it, the hazard's `p(1 − q/P)` on the stop tokens and `p(1 − (1 − q)/(1 − P))` off
them); where the bucket floor binds the reference keeps using that form, so the two differ there (the
student's top K then hold all but 1e-6 of its mass).

### Optimiser

AdamW (β = 0.9, 0.95, ε = 1e-8), base rate 1e-4, warmup 15 steps then cosine to 0.1 of each group's rate, the
reference's groups:

| tensors | rate | decay | clip set |
|---|---|---|---|
| entry carry gate base | lr × 15 (`--gate-lr-mult`, the reference's command-line default; 20 in its library) | 0 | its own |
| entry inject gate base | lr | 0 | gates |
| mixer gain gate bases | lr / √(mixers) | 0 | gates |
| slot tables, mixer scale gate bases, norm weights | lr × 0.4 | 0 | gates |
| low-rank reads (down, up) | lr | 0.01 | weights |

Each clip set's gradient norm is clipped to 1 on its own. A norm weight here multiplies directly and starts
at one (the reference stores `1 + w` from zero: with no decay on norms the steps are the same).

### Held-out reporting and the abort rule

Every `eval_every` steps, and at the abort check: teacher-forced loss on held-out rows at 1, 2 and 3 passes,
and the gains `nll₁ − nll₂`, `nll₁ − nll₃`. At step 75 (of the reference's 180) the run stops if the gain at 2
passes is under 0.01 nats a token: the bridges are not finding anything worth their cost.

## What the training stack already has

- **Autograd with recomputation** (`Autograd/Tape.cs`, `Ops.Recompute`): a segment run without keeping its
  activations, run again in the backward pass; values from outside a segment (the anchor, the previous pass's
  exit) take their gradients through the parent tape, as a looped model's bank and messages already do.
- **Depth loops** (`TrainableModel.Visits.cs`): a block of layers run several passes with the same weights,
  gradients collected over every visit, each visit with its own cache slot. That is a loop inside the model's
  own plan (and refused under hyper-connections by the row-exact path); a loop adapter's passes are a
  different path (phase B) but the same idea: each pass is a layer over the whole sequence.
- **Routed experts and multi-stream residuals** (`TrainableModel.Experts.cs`, `TrainableModel.Hyper.cs`): the
  choice of experts made on the host and not differentiated, gradients through the chosen experts' weights to
  their inputs; the 4-stream gated residual and its final read, exact. The 35B-A3B shape (gated delta-rule
  attention, block-sparse full attention, sigmoid-routed experts with a shared expert, hashed n-gram embedding,
  hyper-connections) is covered by `TrainArchTests` in f32 and from NVFP4 storage.
- **Frozen weights cost no optimiser state**: `--freeze` / `--train-only` already give a weight no gradient
  and no moments. A frozen NVFP4 weight under `--nvfp4 native` stays as its codes (0.5625 bytes a value) and
  is decoded per product (`WeightRows`).
- **Frozen reuse** (`TrainableModel.Frozen.cs`): the activations at the top of the frozen prefix kept in memory
  and given again when the same batch is read again (only then: on the device a product's rounding follows
  its row count and a row's place). A loop adapter's prelude is wholly frozen, so its boundary is fixed; phase
  B keeps it on disk instead (the boundary cache), computed once, read every epoch.
- **Chunked head**: the `[rows, vocab]` logits never exist whole (`TrainableModel.HeadLoss`).
- **Streaming and NVFP4 native** (docs/training.md, "Streaming"): not needed here (the frozen weights fit, see
  below), but available for a model whose frozen weights do not.

## What phase A added (`src/Amql.Train/Loop/`)

| piece | file | references (tests) |
|---|---|---|
| `LoopOps.Gate`: `tanh(base + by_pass[i] + by_left[j])`, the float sum in the served order, `MathF.Tanh` on the host; backward `(1 − g²)·dg` into the base and the slot rows | `LoopOps.cs` | central differences; torch autograd; CUDA = CPU; equal to the served float arithmetic |
| `LoopOps.Slots`: the clamped slot rule of `LoopAdapter.SlotsFor` | `LoopOps.cs` | 7 cases |
| `GroupRmsNorm`, `RmsMatch` (reference RMS constant), `GroupRms` | `LoopOps.cs` | central differences; torch; CUDA = CPU |
| `LowRank`, `Entry`, `Mix` | `LoopOps.cs` | central differences (the constant inputs frozen); torch with every input and gate non-zero, the mixer's `x` included; CUDA = CPU |
| `LoopBridge`: the tensors under the adapter file's names, zero gates, ones norms, random reads | `LoopBridge.cs` | step 0 gives the base exactly (entry and mixer, CPU and CUDA) with every gate's gradient non-zero; the published shape is 46 tensors and 12,812,288 values (the card's 46 and 12.8M) |
| `LoopLoss`: teacher rows, the chunked loss and its gradient | `LoopLoss.cs` | torch autograd (loss parts and gradient on the hidden rows, CPU and CUDA); central differences; the reference's closed form; a bound floor |
| `LoopOptimizer`: groups, schedule, per-set clipping, AdamW | `LoopOptimizer.cs` | groups and schedule; one step against AdamW written out in double |

Everything is built from existing kernels (norms, products, gathers, the row scale, `SignedRoot`), so no
native build was needed. Test filter:
`FullyQualifiedName~LoopTrainingTests|FullyQualifiedName~TrainAutogradTests.Loop_`. The torch goldens are
`tests/Amql.Tests/fixtures/loop_bridge_golden.json`, written by `make_loop_bridge_golden.py` (float64, CPU,
the maths written there from this document, not from the C#).

## What phase B added

| piece | file | references (tests) |
|---|---|---|
| The pass path over the frozen model: the prelude to the loop's start, the first pass untaped, passes 2..T each layer inside a recomputed segment with its bridge (the entry before the start layer, a mixer before each listed layer, reading the previous pass's exit), the coda and head | `Loop/LoopForward.cs`, `Model/TrainableModel.Loop.cs`, `LoopOps.Recompute2` | the imported published checkpoint gives the fixture's PyTorch logits at 1, 2, 3 and 5 passes (worst < 2e-3); zero gates give the model bit for bit at 1 to 4 passes; the gradient through the passes against central differences (h = 1e-3, with a second step size to skip expert-routing kinks; the mixers' gains at zero, since the reference detaches the running residual in the mixer's RMS reference) |
| The adapter file: the bridge as the inference side's `LoopAdapter` (`Save`/`Load`) | `Loop/LoopAdapterFile.cs` | a moved bridge written, read back and unrolled by `GenericRuntime` gives the trainer's logits at 2 and 3 passes (< 2e-3) |
| The boundary cache: each sequence's anchor (f32, in a file) and its teacher rows (one pass, learned rows only, in memory) | `Loop/LoopBoundaryCache.cs` | used by every trainer test |
| The loop: micro-batches, passes drawn per micro-batch from `--passes`, held-out cross-entropy at 1, 2 and 3 passes, the abort rule; the order of sequences and passes from the seed and the step | `Loop/LoopTrainer.cs` | a bridge from zero learns text the fixture's own looped model wrote (held-out at 3 passes falls, 1 pass unchanged); the abort rule fires at its step only |
| Checkpoints: the bridge and the moments in one safetensors file, the step and settings in `state.json`, written to a new folder and moved into place | `Loop/LoopCheckpoint.cs`, `LoopOptimizer.Moments/Restore` | a run paused at step 5 and resumed ends where an uninterrupted run ends, bit for bit |
| `amql-cli train-loop`, as the contract below | `src/Amql.Cli/Program.TrainLoop.cs` | the 0.8B run below |
| Studio: the stage starts the command and follows it | `src/Amql.Gui/Training/LoopAdapterSession.cs`, `PipelineRunner` | `LoopAdapterStageTests`, `StudioPipelineTests` |

No engine file was changed and no native build was needed. Test filter (CPU):
`FullyQualifiedName~LoopForwardTests|FullyQualifiedName~LoopTrainerTests` (7 + 3), with the earlier
`LoopTrainingTests`, `TrainAutogradTests.Loop_`, `LoopAdapterStageTests` and the inference side's
`LoopAdapterTests`/`LoopAdapterServerTests` (22) unchanged.

**Measured (2026-12-29, CPU, 28 threads, below normal priority).** Qwen 3.5 0.8B encoded from its local
checkpoint into a throwaway container; 136 short Tulu 3 rows (prompt/completion, ChatML, replies of 700
characters or less), the last 16 held out; defaults from the depth (layers 7 to 16 of 24, mixers before 9, 11, 14,
16), ranks 128, 7 slots, passes 2,3, `--seq 512 --steps 30 --lr 1e-3 --warmup 5`, no stop tokens (that container
had no `generation_config.json`; the end tokens are now read from its config and tokenizer too). The adapter is
1,601,536 values in 46 tensors. Cache 134 s; 5 to 9 s a step.

| step | 1 pass | 2 passes | 3 passes |
|---|---|---|---|
| 0 | 2.3222 | 2.3222 | 2.3222 |
| 10 | 2.3222 | 2.2299 | 2.2204 |
| 20 | 2.3222 | 2.1583 | 2.1471 |
| 30 | 2.3222 | 2.1403 | 2.1298 |

`--check` (the adapter read back from its folder and run by the inference runtime on the host) gives the same
held-out numbers to four places: 2.3222, 2.1403, 2.1298. A 0.19-nat gain from 30 steps on 120 rows is not
evidence that the extra passes reason better: 1.6M trained values over the same data would fit its style either way,
and no same-size LoRA was run beside it.

## Device paths (2026-12-29)

Where each part of `train-loop` runs with the CUDA backend, before and after this work:

| part | before | now |
|---|---|---|
| anchors (layers below the range) | the trainer's prelude on the device, so the embedding and every layer below the range were loaded; downloaded to the cache file | the **GPU inference engine** prefills each sequence and hands the residual entering the range, every stream (`GpuEngine.PrefillResidualStreams`, opt-in, off by default); the engine is disposed, then the trainer loads **only layers from the range's start, the final read and the head** (`TrainableModel(..., loadFrom:)`). `--trainer-anchors` keeps the old way. The anchor file is read and uploaded once per micro-batch (rows × width × 4 bytes) |
| teacher rows (one pass) | logits on the device, then a host round trip (a 256-row chunk of a 248K vocabulary is 254 MB) and top-K on the host | `amqt_loop_teachers`: lse in double, top-K by radix select with ties to the lower index, the stop chance and target loss, on the device; only the K ids and log-probabilities come back |
| pass 0, passes 2..T, their recompute | device | device |
| bridge row scales | `Ops.MulRow` expanded the row into a full matrix | `LoopOps.ScaleRows`: `amqt_mul_row_bcast` (forward and ∂x), `amqt_column_dot` (∂w, double sums) |
| bridge gates | computed on the host, as inference computes them (a width-size round trip a gate) | unchanged, on purpose: identical to the served gates |
| head and loss | logits on the device, the per-row loss on the host, the gradient uploaded | `amqt_loop_loss`: CE with the focal weight, top-K KL with the floored rest bucket, stop hazard, and the gradient written over the logits, on the device; three numbers a row come back |
| optimiser | device (AdamW, sum of squares) | device |
| held-out scoring | as the loss path | as the loss path (device) |
| `--check` | `GenericRuntime` on the host | on the GPU, the frozen weights are freed first, then the **GPU inference engine** with the written adapter (`LoopEngine.Losses`, a sequence per pass count); on the CPU the host runtime as before |

Frozen weights stay in their stored form as the trainer already holds them (`Nvfp4NativeSettings.Default`:
NVFP4 experts as codes).

**Memory.** Every layer of every pass is a recomputed segment: only its input is kept on the tape. With
`--stream` (and the train command's `--stream-vram`, `--stream-ram`, `--stream-disk`) the frozen layers live in
the trainer's tiered store (`ParameterStream`: device, host RAM, the run's `stream/` folder; experts are units of
their own) and each loop layer is made resident in the stream's scope for its forward and again for its recomputed
backward (`LoopOps.Recompute`/`Recompute2` with the model and layer, `TrainableModel.StreamedLayer` for the coda,
`LoopMicro` around each sequence). Before training starts on the GPU, `train-loop`:
- refuses with the sizes when the frozen weights do not load ("the frozen weights of layers S to L−1 and the head do
  not fit on the GPU: …", the backend's message carries the MiB wanted, in use and free) and suggests `--stream`;
- runs the heaviest step once (`LoopTrainer.Probe`: the longest training sequence at the most passes, forward and
  backward, gradients dropped), refuses with the sizes when it does not fit, and otherwise prints its peak
  ("memory: the heaviest step … peaked at X GB held by training").
An hours-long run therefore cannot fail on memory after its first step for lack of room it never measured; the
probe's figure replaces the estimate in the 35B section below once that run is made.

**References** (all run on the RTX 5090 on 2026-12-29, beside the other sessions' GPU work; each well under 1 GB,
seconds):

| what | test | result |
|---|---|---|
| the four kernels against their host twins (`CpuBackend.Loop.cs`: `LoopTeacherRow.From`, `LoopLoss.Row`, the code checked against torch and central differences in phase A) | `LoopKernelTests` (7) | row broadcast bit for bit (`__fmul_rn`/`__fadd_rn`, no fused add); column sums < 1e-6; teacher ids identical, ties and −1e30 entries included, at k = 1, 37, 128, 1024; log-probabilities < 1e-6; loss parts < 1e-5 relative; gradient < 1e-4 relative |
| phase A's torch goldens and gradient checks on CPU and CUDA, now through the device loss and the broadcast | `LoopTrainingTests`, `TrainAutogradTests.Loop_`, `LoopForwardTests`, `LoopTrainerTests` | 46/46 |
| engine anchors, the trainer from the range's start, device loss: against the host run | `LoopTrainerTests.A_Device_Run_From_Engine_Anchors_Matches_The_Host_Run` | engine anchors within 3.4e-4 of the largest value of the trainer's; step 1 loss 3.794943 against 3.794982; one pass 4.03660 against 4.03659; both runs gain at 3 passes (after 30 steps they follow paths of their own); the device run's adapter served by the engine: 4.03660 / 3.97224 / 4.01784 against the trainer's 4.03660 / 3.97227 / 4.01784 |
| the whole loop set with a GPU present (inference, trainer, Studio, kernels) | the phase B filter plus `LoopKernelTests` | 134/134 |
| streaming the frozen layers (64 KiB device budget, so every layer is evicted and read again) | `LoopTrainerTests.A_Streamed_Run_Is_The_Resident_Run` (cpu, cuda) | CPU: anchors, held-out losses and bridge after 8 steps bit for bit; CUDA: anchors and step-0 losses bit for bit, after 8 steps 2.65e-8 from the resident run, where two resident CUDA runs already differ by 3.03e-8 (atomic adds in existing device kernels) |

The native library with the kernels was built from the working tree into `obj/loop-train-bin/native` (only
`amql_train.cu` recompiled); `native/amql_cuda/bin/amql_cuda.dll` was not touched.

**Not yet run**: the `train-loop` command itself on the GPU (the tiny fixture has no tokenizer; the tests call the
same library code), the 0.8B GPU run, the 35B memory and time measurement, `loop-check` and `generate --loop` with a
trained adapter. (The 22 inference tests, `LoopAdapterTests` and `LoopAdapterServerTests`, have now run their engine
half on the GPU too, with this native library: all pass.) A fused bridge kernel was not
built (the bridges are a small share of a step beside the layers).

**Web Studio.** The server's pipelines run steps over HTTP only: training steps through the in-server training
routes and drafter steps through `/amql/drafter-runs` (`PipelineRoutes.cs`); there is no route that runs an
`amql-cli` command. The loop step stays disabled there. To enable it the server needs:
- `/amql/loop-runs`: POST starts `train-loop` on that server's container (the form's arguments, as
  `LoopAdapterCommand` builds them), GET follows `<run>/loop_training.json`, plus a pause (the command's
  time-limit pause, exit 4) and `--resume`;
- the GPU governor's say over it, since the run needs the card the server serves from;
- a `loop` kind in `PipelineRoutes` that starts and follows it as a drafter step is followed, with a catalogue line
  for `/mcp`.

## The command line (contract for phase B)

Phase B implements this command line as written here; Studio's "Train loop adapter" stage builds it
(`src/Amql.Gui/Training/LoopAdapterModel.cs`, checked by `LoopAdapterStageTests`). A change to it changes the
three together. Phase B implements it in `src/Amql.Cli/Program.TrainLoop.cs`; Studio's stage runs it through
`LoopAdapterSession`.

```
amql-cli train-loop <container> --name <name> --data <path> [options]
```

| Option | Default | Meaning |
|---|---|---|
| `<container>` | required | The model container. Its weights stay frozen; nothing in it is written except the adapter folder. |
| `--name <name>` | required | The adapter's name: letters, digits, `-`, `_`, `.`. |
| `--data <path>` | required, repeatable | Training text: a `.jsonl` file of `{"text"}` rows (learned whole) or `{"prompt", "completion"}` rows (the completion learned), as `train` reads them, or a plain-text file; given more than once, all of them. |
| `--holdout <path>` | none | Held-out rows, same forms. Without it the last `--holdout-rows` rows of `--data` are held out. |
| `--holdout-rows <n>` | 64 | Sequences held out from the end of `--data` when `--holdout` is not given. |
| `--loop-start <layer>` | round(0.3 · layers) | First layer of the looped range. |
| `--loop-end <layer>` | round(0.7 · layers) | One past the last looped layer (the range is `[start, end)`). |
| `--entry-rank <r>` | 128 | Rank of the entry bridge's low-rank map. |
| `--mixer-rank <r>` | 128 | Rank of each mixer's low-rank map. |
| `--mixers <list>` | the last layer of each quarter of the range | Layers a mixer runs before, comma-separated, inside the range; `none` for no mixers. |
| `--slots <n>` | 7 | Rows of the per-pass and passes-left gate tables. |
| `--passes <list>` | `2,3` | Pass counts drawn for each micro-batch, comma-separated, each 2 to `--slots` + 1. |
| `--steps <n>` | 1000 | Optimiser steps. |
| `--lr <x>` | 1e-4 | Base learning rate (the groups' multipliers apply on top). |
| `--warmup <n>` | 15 | Linear warm-up steps, then cosine to `--min-lr` × the rate. |
| `--min-lr <x>` | 0.1 | The cosine's floor, as a fraction of the rate. |
| `--seq <tokens>` | 2048 | The longest sequence: a micro-batch is one row, and longer text is cut into windows of this many tokens as `train` cuts it (a completion longer than this is refused, as `train` refuses it). |
| `--accumulate <n>` | 1 | Micro-batches summed into one step. |
| `--kl <x>` | 0.2 | Weight of the top-k KL to the base model's one-pass distribution. |
| `--stop <x>` | 0.15 | Weight of the stop-hazard loss; 0 turns it off. |
| `--top-k <k>` | 128 | Teacher tokens kept per row (the rest is one remainder bucket). |
| `--focal <γ>` | 0 | Focal weight `1 + γ·tanh(nll₁/2)` on the cross-entropy. |
| `--stop-tokens <ids>` | the model's end tokens | Token ids the stop hazard counts, comma-separated; `none` for none. By default the end tokens of `generation_config.json`, else of the model's config, with the tokenizer's end token (a chat turn's end) added. |
| `--eval-every <n>` | 25 | Held-out loss at 1, 2 and 3 passes every n steps (and at the abort check and the end). |
| `--abort-step <n>` | 75 | Step at which the abort rule is checked; 0 turns the rule off. |
| `--abort-gain <nats>` | 0.01 | The run stops at `--abort-step` if held-out `nll₁ − nll₂` is below this. |
| `--out <dir>` | `<container>/adapters/loops/<name>` | Where the adapter is written (`loop_adapter.json` + `loop_adapter.safetensors`, the format the inference side reads). |
| `--run <dir>` | `<container>/training/loops/<name>` | The run folder: status, log, checkpoints. |
| `--resume` | off | Continue the run in `--run` from its last checkpoint (the other options must match it). |
| `--seed <n>` | 1 | Seed for the bridge's start and the draw of passes. |
| `--gpu-memory <GB>` | the global default | Cap on device memory (the global option, as for every command). |
| `--cpu` | off | Run on the CPU (small models and tests only). |
| `--check` | off | Once the adapter is written, read it back and score the held-out rows through the inference side at 1, 2 and 3 passes, printed beside the trainer's numbers: on the GPU the inference engine (the trainer's frozen weights freed first), on the CPU the host runtime (`LoopAdapter.Unroll`, slow on a large model). |

**What the run leaves.** `<run>/loop_training.json`, rewritten at every held-out report and at the end:

```json
{ "state": "running|finished|aborted|failed|paused",
  "step": 50, "steps": 1000, "message": null,
  "heldOut": [ { "step": 50, "nll1": 2.31, "nll2": 2.27, "nll3": 2.26 } ],
  "adapter": "<out>" }
```

`adapter` is set only once the adapter is written. **Exit codes**: 0 the adapter was written; 3 the abort rule
stopped the run (nothing written to `--out`; the bridges stay in the run folder); 4 paused at its time limit
(resume with `--resume`); anything else, an error (the message on stderr and in `message`).

## Memory: a 35B-A3B-shaped NVFP4 model

Sizes from the local container `containers/Qwen4-35B-A3B-nvfp4-gptq` (its index and source config; shapes
only, not run): 40 layers, residual 4 × 2048 (width 8192), 256 experts a layer of 3.15M values in NVFP4
(0.453 GB a layer), about 32M NVFP4 and 13M BF16 dense values a layer, head 0.51B BF16, vocabulary 248,320,
full attention every fourth layer (16 query heads), the hashed n-gram embedding on layer 2 only. With the
published range (core 12–27, coda 28–39), the prelude, the embedding and the n-gram tables (41 GB in BF16)
are not needed at all once the boundary cache exists.

**Frozen weights held** (core and coda: 28 layers, the final read and the head):

| | as the trainer holds them today | BF16 kept as BF16 (not built) |
|---|---|---|
| experts (22.5B values, NVFP4 codes and scales) | 12.7 GB | 12.7 GB |
| dense NVFP4 (0.9B) | 0.5 GB | 0.5 GB |
| dense BF16 (0.36B, widened to f32) | 1.5 GB | 0.7 GB |
| head (0.51B, widened to f32) | 2.0 GB | 1.0 GB |
| **total** | **16.7 GB** | **14.9 GB** |

**Trained**: 12.8M values × 16 bytes (value, gradient, two f32 moments) = 0.2 GB. No optimiser state for
anything frozen.

**Activations**, per token, with every layer recomputed in the backward pass and the bridges inside the
segments: each kept layer input is one residual row, 32 KiB in f32 (16 KiB with `--precision bf16`). Kept:
`(T − 1) × 16` core inputs and 12 coda inputs (pass 0 keeps nothing): 28 at T = 2, 44 at T = 3, so 0.9 or
1.4 MiB a token in f32. On top, the one layer being recomputed: its hyper-connection and bridge intermediates
(estimated at 40–50 residual rows a token) and, on a full-attention layer, the attention probabilities and
their gradient (16 heads × N² × 8 bytes for N tokens; the trainer keeps the probabilities, it has no
flash-style backward). Gated delta-rule state checkpoints (32 KiB a token) and the chosen experts' rows
(48 KiB a token) are small beside these. The head adds one 64 MB chunk of logits.

Estimate, N tokens a micro-batch (computed from the shapes; phase B measures it):

| N | T | kept inputs (f32) | layer recompute | attention | with frozen 16.7 GB + 1 GB context |
|---|---|---|---|---|---|
| 2,048 | 3 | 2.9 GB | 3.0 GB | 0.5 GB | **24 GB** |
| 4,096 | 2 | 3.8 GB | 6.0 GB | 2.1 GB | 30 GB (28 GB with BF16 inputs) |
| 4,096 | 3 | 5.9 GB | 6.0 GB | 2.1 GB | 32 GB (29 GB with BF16 inputs) |
| 8,192 | 3 | 11.8 GB | 12 GB | 8.6 GB | 50 GB |
| 16,384 | 3 | 23.6 GB | 24 GB | 34 GB | 100 GB |

**On the RTX 5090** (32 GB, capped at 28 GB here, the desktop on it too): yes, at **about 2,048 tokens a
micro-batch** at T = 2 or 3 (24 GB), with accumulation for larger steps (the reference's 49K tokens a step is
24 micro-batches). 4,096 tokens does not fit under the cap as the trainer holds weights and activations today;
it might with BF16 kept inputs and BF16 frozen weights (about 27 GB), too close to promise. Time a step is
not estimated: phase B measures it.

**On a 128 GB unified-memory node** (GB10): 8,192 tokens a micro-batch at T = 3 fits with room (about 50 GB);
16,384 is about 100 GB, at the edge once the system takes its share; the reference's 24,576-token packs do not
fit without a memory-frugal attention backward. Its memory bandwidth is lower than the 5090's, so the same
micro-batch takes longer.

**The boundary cache on disk**: 32 KiB a token for the anchor in f32 (64 KiB with `s₀`), about 1 KiB a token
for the teacher rows. The reference's run (180 steps of 49K tokens, 8.8M tokens) would be 290 GB of anchors in
f32 (145 GB in BF16) and 9 GB of teacher rows: NAS NVMe territory (docs: /mnt/cluster), not the system drive.
Without the `s₀` cache a step runs pass 0's 16 layers forward without a tape, about 8% of a T = 3 step's
layer work.
