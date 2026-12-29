# Plan: LoRA bakes with exact gradients (2026-12-29)

Status: plan only, nothing built. Checked against the code by Fable 5.2 on 2026-12-29: its findings are folded in. Training-system work: Opus 5.5 writes, Fable 5.2 reviews each commit
(see "Rules" below).

## Why

A whole-prompt dynamic adapter has to stand in for the system prompt and tools in every layer. The LoRA trainer that
bakes today (`src/Amql.Merge/LoraTrainer*.cs`, device path `GpuEngine.LoraGrad.cs`) has an exact gradient only for the
top layer. Below that it follows the direct residual path and ignores what the update does to the layers above. A
gradient check on Qwen3.5-4B (2026-12-29) measured this against central differences:

| layer (of 32) | 31 | 30 | 24 | 16 | 8 | 2 |
|---|---|---|---|---|---|---|
| measured / predicted, gradient direction | 1.000 | 1.31 | 1.57 | 2.83 | 8.4 | wrong sign |

A bake over all 32 layers climbed from loss 0.60 to 3.3. The best top-4 bake reached 67% valid calls against the
gate's 90% (`docs/dynamic-prefix-learning-adapters.md`, "Bakes from samples"). The closed-form solve was tried
earlier and closes only 13-20% of the gap.

## What exists to build on

`Amql.Train` (the full trainer) already:

- builds a differentiable model from the same `ComponentOpPlan` the runtime executes (`TrainableModel`). It covers
  attention, the gated delta mixer (`Ops.Delta`), causal convolution, routed and shared experts, NVFP4 weights and
  multi-stream residuals, and refuses operators it does not cover (`Unsupported`);
- trains a chosen subset of weights (`TrainSelection`) with the rest frozen;
- can borrow the served engine's frozen weights instead of loading a copy (`ParameterSet.Borrow`, used by in-server
  training in `ModelHost.InSitu.cs`);
- recomputes each layer in the backward pass (`RecomputeLayers`), and has CPU and CUDA backends with existing
  gradient tests.

A LoRA on a down-projection is `y = W·a + s·B·(A·a)`. That is two more `Ops.Linear` calls on operators that already
have tested backward passes. Nothing about attention, the mixer or the experts needs a new gradient.

The hook is the down `Ops.Linear` in `DenseFfn` (`TrainableModel.cs:527`), which both sites use. The shared expert's
gate and a multi-stream residual's write gate are applied outside it. That is where serving adds the term too
(`GpuEngine.RowLora.cs`). Fable checked this against the code on 2026-12-29.

What does not exist yet, from the same check:
- Parameters that are not store operands. `ParameterSet` makes parameters only from operands, so `A` and `B` need
  their own tensors and optimiser state, as loop adapters have (`Loop/LoopOptimizer.cs`).
- An offline way to borrow weights. Borrowing is CUDA-only, not streamed, and wired only in the server. Offline the
  trainer would load a second copy.
- A bake mode that reads a saved sample set.

## Routes considered

1. **LoRA parameters in `TrainableModel`. Recommended.** Exact backpropagation through every layer above each
   LoRA, from code that already has references. The cost is a full forward and backward pass from the lowest LoRA
   layer up, so it is slower per step than today's trainer. Today's trainer keeps the lower layers' rows and runs
   only the top 4.
2. **A backward pass through each layer in `GpuEngine.LoraGrad.cs`.** This would write the autograd a second time
   natively, for attention, the delta mixer and the experts. Rejected: more new gradients, more to review, and it
   duplicates route 1.
3. **Soft targets (the teacher's top-k probabilities instead of its greedy token).** More signal per sample. It is
   independent of 1 and can come after it: a new loss on the backend (CPU and CUDA), with teacher logits from the
   serving engine running the full prompt. It is stage 6 below and is built only if stage 4 falls short.
4. **More LoRA sites (attention projections).** This needs serving-side support, which is native work in the engine.
   Not planned. Considered only if all-layer down-projection LoRAs with exact gradients still fall short.

## Stages

Each stage is one or a few small commits. Each is reviewed by Fable before the next starts. No stage changes what
existing training produces: full training and the current LoRA trainer stay bit-identical, and a test proves it.

### 0. A fixed benchmark

- The saved-sample mode is a new CLI option, never reachable from the server's sampler (`DynamicAdapterHost.Sample.cs`):
  the privacy rule forbids samples on disk on the cluster. On this PC the samples are the model's own replies to an
  invented workload.
- Freeze the 4B trial into a repeatable offline case:
  - the invented boatyard workload (1,949 tokens, 8 tools);
  - one saved sample set: the 640 teacher replies, written by the model itself on this PC, with no client data;
  - the hand-written held-out set (30 cases).
- Use an `amql-cli dynamic bake` mode that reads a saved sample set, so trainers are compared on identical data.
- Check: today's trainer reproduces the trial's numbers on it (head valid 67%, same scenario 56%, tail 86%, give or
  take run-to-run noise, measured over 3 runs).

Built (2026-12-29): the server's `--dynamic-keep-samples DIR` saves a sampled bake's set (`DynamicSampleFile`), and
`"samples_file"` replays one from that folder only. Measured: see "Stage 0 results" below.

### Stage 0 results (2026-12-29)

The set is in `D:\Dev\amql-bench\dynamic-whole`, outside the repo: the workload, the hand-written held-out set, the
scripts, and `479ab2051594f0a38631e97a-bake-0001-20261229T114430.jsonl`. That file holds 633 samples: 503 train, 130
held out. This is a new sample draw, so it differs from the trial's numbers above. On Qwen3.5-4B NVFP4 (5090, cap
10 GB), with today's trainer (top 4 layers, rank 16, 200 steps), the sampled bake and two replays of the file gave the
same result to the last digit:

| held out | n | valid | same scenario |
|---|---|---|---|
| head | 46 | 0% → 61% | 0% → 28% |
| tail | 81 | 100% → 94% | 100% → 90% |
| text (first 32 tokens) | 81 | 4% → 4% | |

Rejected: head valid 61% and same scenario 28%, against 90%. Training took 582-601 s, with loss 0.762 → 0.275. On the
same samples a bake is deterministic here, so a difference between trainers on this file is the trainers'. Between
sample draws the head moves a lot: 67%/56% on the trial's draw against 61%/28% here. Compare trainers on this one file.

### 0b. Trainer and engine agree on the base model

- Logits of `TrainableModel` with no LoRA against the serving engine's, on the 4B and on Qwen4: the same prompts,
  read the way serving reads them (its weight precision, its prompt and KV-cache settings).
- This fixes the tolerance that stage 2 uses. If the gap is large, it is the first problem: today's trainer reads its
  activations from the serving engine itself (`PrefillCapturing`), and the new one would optimise a different
  forward pass.
- Qwen4 needs native NVFP4 (`--nvfp4 native`). Without it, packed NVFP4 experts are refused and dense NVFP4 weights
  are widened to f32, which does not fit. Native mode refuses a start patch on code-held weights, and in-server runs
  pass the merged LoRAs as one (`ModelHost.InSitu.cs`). Decide here how a bake starts beside other LoRAs.

### 1. LoRA parameters in `TrainableModel`

- An optional LoRA at each site `LoraSites.Of` gives: a dense FFN's down-projection, or a shared expert's. It has
  trainable `A` (rank × inter) and `B` (hidden × rank), with scale `alpha/rank` and rank at most 64 (serving's limit).
- `DenseFfn` is also used for hybrid FFNs and under post-FFN norms, which serving refuses. Those are refused here
  too, and a test covers the refusal.
- `A` and `B` are their own tensors with their own Adam state, not store operands; every weight of the model stays
  frozen. Write down how they are saved at checkpoints and what a cancel keeps. `B` starts at zero, so step 0 is the
  base model.
- Checks:
  - With `B = 0`, the forward pass is bit-identical to the model without a LoRA.
  - With random non-zero `A` and `B`, the forward pass matches the base model with `W + s·B·A` merged into the
    weight (catches a wrong `A` path or scale, which `B = 0` cannot).
  - Central differences on `A` and `B`, at non-zero `B` (at `B = 0` the gradient on `A` is zero), at every LoRA
    layer. This runs on the CPU in f64 where the fixture allows, then checks that CUDA matches the CPU, the existing
    pattern (`TrainAutogradTests.cs`). It covers:
    - the tiny fixture;
    - a 2-layer slice of Qwen3.5-4B (attention and delta layers);
    - an arch-zoo family with a shared expert, routed experts and a multi-stream residual, as Qwen4 has, with
      expert choices replayed (`ChoiceLog`).
  - "Exact" means exact with the experts' choices held fixed. Routing is not differentiable, and serving does not
    differentiate it either.
  - The top layer's gradient agrees with today's `LoraTrainer`, which is exact there: an independent reference.
  - Full training with no LoRA stays bit-identical (existing tests, plus one comparing a run before and after).
- Each tolerance is stated in the test.
- Not checked here: routed experts' own down-projections (not a LoRA site in serving).

### 2. The same adapter in serving

- Export to the format serving loads (`TrainedLora.Save`, `DeviceLora`).
- Check: the serving engine with the exported LoRA gives the trainer's logits within the tolerance from stage 0b, on
  the tiny fixture, the 4B and Qwen4, on a few prompts. The difference the LoRA makes must be well above that
  tolerance, or the check proves nothing.

### 3. A bake trainer on it

- `AutogradBakeTrainer : IDynamicBakeTrainer`. It trains with `TrainableModel` (stage 1) and evaluates by greedy
  decoding on the serving engine with the adapter loaded, as `LeaseBakeTrainer` does, so the gate measures what
  serving will do.
- Borrowing the served weights is the point. If any weight is not borrowed, the bake refuses, with no quiet private
  copy. `FrozenRows` gives nothing for host-resident weights (expert offload), added deltas, a patch mismatch or a
  version change. The bake checks `SharedBytes` against what it expected and logs it.
- The server's lease comes first, since borrowing is wired there. The offline CLI either gets borrowing too or is
  documented as holding a second copy, used only on models that fit twice.
- While it borrows, `SwapWeights` answers 409 `training_busy`, so a LoRA or container change waits for the bake to
  end. State this in the docs, and keep bakes short enough that it does not matter.
- Governor: one autograd step is a long forward and backward pass that cannot be pre-empted. It waits for requests
  as training does, between steps. Measure reply latency next to a running bake on the 4B.
- `DynamicBakeSettings` gets the trainer choice. Whole bakes default to the autograd trainer on all LoRA-capable
  layers only after stage 4 shows it passes.
- Checks:
  - same report shape as today, so the gate and logs are unchanged;
  - memory stays under a stated budget on the 5090 with the 4B;
  - cancelling stops at a step boundary.

### 4. Measure on the benchmark

- All layers, rank 8 and 16, against stage 0's baseline.
- Report:
  - gate rates (head valid, same scenario, tail, text);
  - the hand-written set;
  - bake time;
  - peak memory;
  - a gradient check at every layer: measured over predicted within 2% in the gradient direction, CUDA against the
    CPU, as stage 1 states.
- Pass mark: the gate passes on held-out samples, and the served adapter scores within one case of the full prompt
  on the hand-written set (29/30).

### 5. Qwen4

- Qwen4-35B-A3B on the 5090, with memory capped and one model at a time. Or on a node, only with Simon's word. Host
  expert offload stops borrowing (stage 3), so it is not a way to fit here.
- Report bake time and memory; whether it fits beside serving decides if the server can run it.

### 6. Soft targets, only if stage 4 or 5 falls short

- The teacher's top-k logits (k about 32) per completion row, from the serving engine with the full prompt.
- A KL loss head on the backend, CPU and CUDA, checked by central differences and against a reference computed in
  f64 on the CPU.
- Teacher logits stay in memory only, the same privacy rule as the samples.

### 7. Turn it on

- Whole bakes default to the autograd trainer.
- Deploy to DGX-01/02 only on Simon's word, following the release steps.
- Measure on a node:
  - tokens saved per adapted request;
  - prompt time on cache misses;
  - decode speed beside the full-prompt baseline.

## Decisions for Simon

- **Production nodes.** Simon said (2026-12-24) not to use production models in in-server update mode. An autograd
  bake would borrow the served weights read-only and write only a LoRA, as today's bakes do. Is that allowed on
  DGX-01/02, or should it stay on throwaway models until stage 7?
- **Who writes.** The plan assumes the normal split: Opus 5.5 writes, Fable 5.2 reviews every commit, and findings
  are reported as they are.
- **Weight swaps during a bake.** A borrowing bake makes LoRA and container changes wait (409 `training_busy`) until
  it ends.
- **Scope cap.** If stages 1-4 do not reach the gate, stop and report before starting stage 6 or attention sites.

## Rules (from the project's training-code practice)

- Small commits, one reviewable piece each; no refactors of existing training code mixed in.
- Every new gradient checked against an independent reference on both backends, with the tolerance and what was not
  checked stated.
- Existing training stays bit-identical unless changing it is the stated purpose, proved by a test.
- No silent fallbacks, no skipped tests, no loosened tolerances.
- A second agent reviews each diff without the writer's conclusions; its findings go to Simon unedited.
