# Training

`amql-cli train` trains every weight of a model, or the ones you choose, with reverse-mode automatic
differentiation. It is written in C# with CUDA kernels; there is no Python anywhere in it, and no
PyTorch. It runs on the GPU when `amql_cuda` is built and a device is present, and on the CPU
otherwise.

```powershell
amql-cli train containers/qwen3.5-0.8b --data train.jsonl --eval eval.jsonl --out runs/docs --steps 200 --lr 1e-5 --batch 4 --accumulate 2 --seq-len 512
```

The console and `train.log.jsonl` show the loss in nats per token and in bits per byte (`bpb`; `eval` lines
`bits_per_byte`, `step` lines `bits_per_byte` and `eval_bits_per_byte`): loss · targets / bytes / ln 2, which
compares across tokenizers (docs/tokenizer-generator.md, "Re-training what changed").

When the run finishes, its weights go into the container it trained: `containers/qwen3.5-0.8b` is the
trained model from then on. One of three options chooses otherwise:

- `--in-place` (the default): the training is baked into the container itself. The weights it replaces
  are kept in the run folder (`patch.originals.bin`), and `amql-cli bake-patch <container> --restore
  <run>/patch.originals.bin` puts them back. Before any training the container's weight files are checked
  to be writable, so a container a server has open is refused at the start, not hours later. The bake is
  checked whole first (a dry run): a tensor it cannot write in place (F32, BF16 and NVFP4 can; MXFP4 and
  FP8 cannot) leaves every file as it was, keeps the patch and exits 1. Across machines (`--tp`),
  where each node trains from its own copy, the default is `--patch-only` instead.

  An NVFP4 weight is written as FP4 codes again: each element is rounded to the nearest code of its
  block of 16, and the tensor scale is kept. A block keeps its E4M3 scale unless a larger one holds the
  new values with less error. Elements the training did not change keep their codes. NVFP4's step is
  about a quarter of each value, so a delta much smaller than half a step is rounded away. On the Qwen
  3.5 4B NVFP4 container, a delta of 2% of a matrix's size everywhere kept 0.2% of itself, while large
  deltas on 1% of the elements kept 85%. The bake prints how much of each delta it kept, and says so
  when it kept less than half. The patch always keeps all of it. That is why NVFP4 weights train
  against their own codes by default (below): the codes the training ends on are written back as they
  are, and nothing is lost.
- `--bake <dir>`: a copy of the container with the training baked in, written to `dir`; the container
  trained is unchanged.
- `--patch-only`: only `runs/docs/patch.safetensors`, an ordinary weight patch every command takes with
  `--patch`.

The choice is recorded in `run.json`, so a resumed run ends as it was started to, unless the resume
names another. `train export <run>` writes a patch from any checkpoint and, with `--in-place` or
`--bake <dir>`, bakes it in the same ways (an export keeps the patch alone unless asked).

## From scratch

`train` starts from the weights in a container. `--new <spec.json>` starts from none: the model is
created, a tokenizer is found for it, and the ordinary training loop runs on the result — one command.

```powershell
amql-cli train --new spec.json --data corpus.txt --out runs/scratch --epochs 1
```

The spec is a JSON object whose members are `create-model`'s options, in the same spelling, all
optional with the same defaults (`hidden 768`, `layers 12`, `heads 12`, `kv-heads 2`, `head-dim 64`,
`intermediate 2048`, `context 2048`, `norm-eps 1e-5`, a tied head, `full_attention`), plus
`"tokenizer"` (a directory, relative to the spec file) and `"vocab"`:

```json
{ "name": "my-model", "hidden": 64, "layers": 4, "heads": 4, "kv-heads": 2, "head-dim": 16,
  "intermediate": 96, "context": 128, "layer-types": ["full_attention", "linear_attention"] }
```

`layer-types` is one value or a list, repeated to `layers` (a list longer than the model is refused).
Unknown members are refused by name. The container is created at `<out>/model`, and the three results
(`--in-place`, `--bake`, `--patch-only`) work on it as on any container: by default the trained weights
are baked into `<out>/model`, and `patch.originals.bin` in the run folder holds the random weights they
replaced. `--bake containers/my-model` writes the trained copy there instead.

### The tokenizer

The one `--tokenizer` (or `--model-dir`) names, the one the spec's `"tokenizer"` names — the two must
agree when both are given — or, when neither is named, **one is generated from the training data**
into `<out>/tokenizer` (docs/tokenizer-generator.md: stages, the sweet spot, a run folder of its own
that can be resumed). The generation uses the generator's defaults, sized for the model the spec
describes — `vocab` in the spec is its target size; the model is created at the size it really
reached. To steer the generation, run `tokenizer generate` first and name its folder with
`--tokenizer`. A generation already finished in `<out>/tokenizer` is used as it is; a partial one is
resumed.

### The initialisation

One scheme, per tensor kind, deterministic from `--seed` (the same seed that orders the data; default
1234). It is `create-model`'s, which `--new` shares rather than duplicating:

- **Every matrix**, the embedding (and the untied head) included: Xavier-uniform, U(±√(6/(rows+cols))),
  whose variance is 2/(rows+cols) (Glorot & Bengio, *Understanding the difficulty of training deep
  feedforward neural networks*, 2010).
- **The residual-output projections** — `o_proj` and `down_proj`, whose outputs add back onto the
  residual stream — scaled by 1/√(2·layers) (GPT-2's residual-output initialisation: Radford et al.,
  *Language Models are Unsupervised Multitask Learners*, 2019, §2.3), so the residual's variance stays
  flat as the stack deepens. The untied head is not scaled: it reads the final norm's output, not the
  residual.
- **Norms** at 1 (the identity), as RMSNorm starts (Zhang & Sennrich, *Root Mean Square Layer
  Normalization*, 2019).
- **Biases and gates**: none exist in the architecture a spec creates — the gated feed-forward's
  `gate_proj` is an ordinary projection above, there are no bias tensors, and a dense model has no
  router. A spec cannot ask for them.

The scheme and the seed are recorded in `run.json` (`"created"`), so the initial weights can be
rebuilt exactly: `ModelInitializer` with that record's spec and seed reproduces them bit for bit
(checked: `TrainFromScratchTests` against the weights the in-place bake kept).

### From-scratch defaults

Fine-tuning's `--lr 1e-5` with no decay barely moves a model that starts at random. When `--new` is
given and the command line does not name them, the run uses:

| option | value | reference |
| --- | --- | --- |
| `--lr` | 1e-3 | a small-model AdamW rate (nanoGPT's; GPT-3's 0.8B uses 6e-4) |
| `--min-lr` | `--lr`/10 | cosine to a tenth of the peak (GPT-3) |
| `--warmup` | 2% of the steps, at least 10, at most 500 | GPT-3 warms up ~2% |
| `--weight-decay` | 0.1 | GPT-3 |
| `--beta1`/`--beta2` | 0.9/0.95 — the trainer's own defaults, already the pretraining practice (GPT-3's β₂=0.95) | |

Each applies only when its option is absent, so an explicit `--lr` wins — and an optimiser with its
own rate still does (Sven's 0.1, SOAP-Muon's betas). A resumed run keeps the options it started with.
The warm-up is set once the steps are known, so `--epochs` gets its 2% too. The console states them:

```
scratch:   lr 0.001 (min 0.0001), warmup 10 of 60 steps, weight decay 0.1, betas 0.9/0.95 — from-scratch defaults
           (docs/training.md, "From scratch"); give --lr and the rest to override them
```

These are standard practice carried over, not rates tuned for a given size — measure on your own
model before trusting them.

### Pausing, resuming, and the model's life

A resume works exactly as for any run, and never re-creates: the container is taken from
`run.json`, the seed and spec are not read again (the console says so), and the run continues from
its checkpoint. Re-issuing the original command with `--resume` is fine; so is naming the created
model directly, as the pause hint prints it. A run whose model it did not create refuses `--resume
--new`. A run that died before its first checkpoint re-uses the model its first attempt created —
the same spec and seed would write the same weights — and refuses if the spec or seed changed.

### Routed experts

A model created from a spec is dense (attention or linear-attention layers; the spec cannot describe
experts). A routed-expert container trained from random weights — made some other way — starts with a
line on the console: the router's choice of experts is not differentiated and there is no
load-balancing loss, so the experts a token reaches are chosen by the router's random weights alone.
Some experts may never be chosen. No load-balancing is planned here; from-scratch MoE needs it built
first.

### What was measured

On the CPU (2 threads, the tiny fixtures of `TrainFromScratchTests`): a 4-layer, 64-hidden, 288-vocab
model made from a 3.3 KB text (its tokenizer generated from that text, 0.1 s) trains with the
defaults above to a loss of 2.97 nats a token in 60 steps (first step 5.725) against the uniform
baseline ln(288) = 5.66 — 1.55 after 200 steps; `--resume` from step 60 was used for the last 140.
A pause and a resume are bit-identical to an unbroken run, and the weights the in-place bake kept
match `ModelInitializer`'s rebuild from `run.json`'s record bit for bit. The baked container is
served by the runtime and matches the trainer's logits (worst difference 6e-7 over 24 positions; its
cross-entropy over the text 3.45 against the baseline 5.66 at 40 steps).

What was **not** measured: anything larger (losses, rates or stability on real models and GPUs),
untied heads and `linear_attention` layers beyond creation and the suite's checks, and
`--tokenizer` directories of the other tokenizers the generator writes. The statistics of the scheme
itself are checked per kind (variance within 3–15% of the formulas above, means at 0, norms at 1,
the exact tensor set), deterministically from a fixed seed.

## Data

One file, chosen by its extension (or plain data sorted by a classifier as the run goes: see
"Classifying plain data as the run trains"):

- **JSONL of `{"prompt", "completion"}`.** Only the completion is learned. The prompt is used as written,
  so render it with the model's chat template first (as for `lora-train`). A prompt too long for
  `--seq-len` loses its start; a completion never is cut (a completion longer than a sequence is refused).
- **JSONL of `{"text"}`.** Every token is learned. Text longer than a sequence is cut into windows that
  share one token, so every token is predicted exactly once.
- **Parquet** rows are read as the JSONL lines above (a `"text"` column, or `"prompt"` and `"completion"`).
- **Anything else** is read as plain text and windowed the same way.

A file may be a Hugging Face dataset, `--data hf://datasets/owner/name[?config=…&split=…]`, and so may
`--eval`. The dataset's files are streamed from the Hub as they are read, never saved, and `run.json`
records each one pinned to its commit so a resume reads the same bytes ([hf-datasets.md](hf-datasets.md)).

`--eos` ends each example with the end-of-sequence token from `generation_config.json`, so the model
learns to stop. `--eval` takes a file of the same kind, scored every `--eval-every` steps; the best
weights are kept in `<out>/best`.

### Several files

`--data` may be repeated: `--data basics.jsonl --data advanced.jsonl`. Each epoch then trains the
files in the order given, shuffling the sequences within each file only, so a curriculum stays in
order; `--data-mix` shuffles all of them together instead. `--epochs` counts every file's sequences.
One file behaves exactly as before (same order, same data hash, so older runs resume). A resumed run
keeps its files and ordering from `run.json`.

## What is trained

The model is built from the same operation plan (`ComponentOpPlan`) that the inference runtime
executes, out of differentiable operations, in the same order and from the same weights. So training
covers any family AMQL runs with these operators:

| Operator | Forward and backward |
|---|---|
| Token embedding (with its norm and scale) | gather / scatter-add |
| RMS and layer norms, per row or per head, `w + offset`, bias | exact, both backends |
| Softmax attention: GQA, causal or bidirectional, sliding window, softcap, q/k norms, the output gate, per-head gates, biases | probabilities kept, backward through cuBLAS |
| Rotary position: plain, partial, scaled (linear, llama3, yarn, longrope), zero-tail, interleaved | read off the runtime's own `Rope.Apply` |
| Gated delta-rule linear attention (Qwen 3.5): short conv, L2-normed q/k, decay and write gates, the recurrence, the gated norm | the state kept every 64 tokens and recomputed between |
| Gated short convolution (LFM) | exact |
| Dense FFN, gated or not: SiLU, GELU (tanh), ReLU | exact |
| Output head (tied or not), multiplier, final softcap, cross-entropy | a few hundred rows at a time, so `[rows, vocab]` logits never exist whole |
| Depth loops and visit schedules: a block of layers run several passes with the same weights | each visit is a layer over the whole sequence; a shared weight's gradient collects over every visit |
| Block residuals, depth mixes over the bank of block inputs, message gates from the previous pass | built from norms, row softmax and products; gradients reach the bank and the previous pass |
| Conditioned attention: separate q/k/v inputs, query channel scale, length clips, position log-scaling, key/value residual convolutions (static or token-dependent taps), relative score bias, sink logits, output gate projection | the bias and sinks inside the attention kernel; the clips exact (a kink at the threshold) |
| Routed experts: softmax or sigmoid scores, top-k, normalised over the chosen, route, expert and selection scales, router input norm and scale | the choice of experts is made on the host from the scores, as the runtime makes it, and is not differentiated; gradients reach the chosen experts and, through their weights, the router |
| Expert FFNs: per-expert or packed (one tensor per projection), gated or softcapped GLU; shared and gated shared experts; experts beside a dense FFN | each expert over the rows that chose it |
| Multi-stream gated residuals (hyper-connections), the final read in place of a final norm | exact |
| Hashed n-gram embedding: sharded tables, keyed gates per stream, dilated convolution | the hashing on the host |
| Block-sparse attention | the indexer's choice of key blocks made on the host as the runtime makes it, the other keys masked; the indexer's own weights take no gradient |

A plan with a depth loop, a block residual or a row-exact operator is trained as the runtime's
row-exact path computes it (one visit after another, each visit with its own cache slot), and is
refused where that path refuses it. Weights that only steer a choice (the experts' selection bias,
the sparse indexer) are carried but get no gradient. The runtime reads a hashed n-gram table a row at
a time and refuses a patch on it, so a run that trains those tables is served with `--bake`, or
freezes them (`--freeze ngram_embedding`; they are also most of such a model's optimiser memory).

`train check` names anything a model has that this does not yet cover; today that is masked diffusion,
experts with a clamped GLU gate, packed experts stored in a scaled low-precision format (NVFP4, MXFP8
stacks with their scales: training needs them widened first), gated ReLU, an unresolved position
policy, a residual convolution with token-dependent taps on a sub-block's output, and anything the
row-exact path itself refuses.

Coverage is tested on the arch-zoo models (`TrainArchTests`): a looped model with block residuals,
message gates and conditioned attention over sigmoid-routed packed experts; Mixtral, OLMoE, Qwen2-MoE
and Qwen3-MoE routing; experts beside a dense FFN; hyper-connections with an n-gram embedding and
block-sparse attention, in f32 and from NVFP4 storage. For each: the logits against the runtime's
(within 3e-5), every trained weight's largest-gradient element and one more against central
differences with and without recomputation (the choices replayed, so a probe does not straddle a
change of expert), CUDA against CPU, and a trained patch served by the runtime. The CUDA comparison
is skipped for the hyper-connection models, whose 16-wide delta-rule value heads the device kernel
does not take (it needs multiples of 32); their other operators are compared on the device one by one.

Every weight a step reads is made when the model is built, before the optimiser's state (`TrainLoadAllTests`
checks no weight is first read during a step, resident and streamed, and that the hashed n-gram tables are among
them). Gemma 4's per-layer output scale (`layer_scalar`) was the exception until 2026-12-21: it was first read in
the first step, so it trained without moments, a resident checkpoint crashed on it and a streamed run refused it.
It is now an ordinary trained weight, and differentiated: the layer's output is x times the scale as an operand
(∂s = Σ dy·x, checked against central differences as the `output-scale` op and in the gemma4-moe model gradient
check), so it is stepped by its gradient like any other weight (before, it was read as a host constant and would
have been moved by weight decay alone). Gemma 4 runs differ from before in that one scalar a layer (and every weight
it scales), and their checkpoints now save (they did not). `--freeze layer_scalar` keeps it as it was (frozen, it is
still read as a constant). The last layer's scale feeds the final norm, which ignores its input's scale apart
from eps: its true gradient is nearly zero (5e-6 on the gemma4-moe fixture, against 0.6-3.7 for the other
layers), and what is computed is mostly rounding (CPU and CUDA differ by 1.7% on it). AdamW normalises its step,
so that scale drifts by about the learning rate a step; this is output-neutral apart from eps.
`--freeze layer_scalar` stops it. The gradient checks against one node hold an output scale to 1e-4 of the
magnitudes its gradient sums (Σ|dy·x|), the error model the other weights' bound states, and every scale whose
terms do not cancel to the old bound as well. The same test covers inkling2 loop, qwen3.5 GDN, qwen4_exp GDN with hyper-connections and
the NVFP4-stored qwen4_exp; the arch zoo has no MLA family, so MLA is not covered.

Every weight is trained unless narrowed: `--train-only <regex>` and `--freeze <regex>` match the
weight's key (`objectId/tensorName`, as in a patch), and may be given several times. Freezing the
embedding (`--freeze embedding`) saves its gradient and both AdamW moments (under Sven, its gradient
and rows), which for a 250K-token vocabulary is most of a small model's optimiser memory.

`--train-rows new|<file>` narrows further, to listed rows of the embedding and an untied head: every other row
and weight is bit-identical after the run. `new` takes the ids a tokenizer change added
(`tokenizer-change.json`); see docs/tokenizer-generator.md, "Re-training what changed". One node only.

## How it works

**Autograd.** A `Tape` records, for each operation run, the kernels of its backward. `Backward` replays
them newest first; each one adds into its inputs' gradients. When an operation's backward has run,
nothing earlier can read its output or what it saved, so both are freed at once. Weights hold
persistent gradients that collect over the micro-batches of a step.

**Two backends, one contract.** `CpuBackend` is plain C# over a bounded number of threads (half the
cores by default, `--threads` to change); `CudaBackend` calls `native/amql_cuda/amql_train.cu`, with
products through cuBLAS in f32 by default (`--tf32` for tensor cores). The operation tests compare
forward and backward on both backends. CUDA also offers mixed precision.

### Mixed precision

`--precision f32|bf16` defaults to `f32`. A run records the choice in `run.json` and the options in
each checkpoint's `state.json`. Resume inherits it, rejects a different choice and reads an older
checkpoint as f32. `--tf32` is a separate product mode for f32 runs.

With `--precision bf16`, forward and backward matrix products use BF16 inputs, f32 accumulation
and f32 destinations. This includes the chunked head, expert slices, and the batched products
in ordinary and biased attention. A weight is rounded from its current f32 value for the product.
The weight gradient adds directly into f32, including across micro-batches. AdamW, master weights,
activation gradients, loss, cross-entropy, norms, softmax, reductions, gate arithmetic and the
delta-rule recurrence and its state checkpoints stay f32. The CUDA 13.3
[cuBLAS product table](https://docs.nvidia.com/cuda/archive/13.3.0/cublas/index.html#cublasgemmex)
lists this combination as `CUDA_R_16BF` inputs, `CUDA_R_32F` output and `CUBLAS_COMPUTE_32F`.

The tape rounds completed projections, residual additions, elementwise activations, gathered
and scattered rows (including experts), rotary and convolution outputs, attention outputs and
layer boundaries to BF16. It saves attention probabilities in BF16 after the f32 softmax.
Ordinary products can read packed inputs directly. Other kernels widen them into temporary
f32 buffers. Norm outputs and statistics, capped scores and convolution preactivations stay
f32. The same rounding runs on the first pass, on replay, with `--no-recompute` and in evaluation.
Backward passes through rounding unchanged. Rounding is nearest, ties to even. Very small values
can round to zero and the largest finite floats can round to infinity. There is no loss scaling
or saturation. The existing non-finite loss and gradient checks skip the affected step.

This mode supports resident AdamW on one NVIDIA GPU with f32 moments. It refuses CPU and HIP,
`--tf32`, `--nvfp4 native`, compact `--optimizer-state`, other optimisers, `--stream`, `--tp`,
`--dp` (including local variants), `--teacher`, `--persona`, `--classify` and `--train-rows`.
Preference and reward training (`--dpo`, `--reward`) and FP16 are unsupported.

#### Precision comparison on the RTX 5090

2026-12-22, Qwen 3.5 0.8B, AdamW, embedding frozen, 498,113,344 trained weights. The data
are the frozen Sven files (787 training windows and 110 evaluation sequences). The f32 run
was stopped after step 59 when GPU use rose during another workload. Its median and peak
below are partial. The peak counts live trainer allocations from the memory log, excluding
cached blocks and other processes. No speed or quality comparison is available yet.

| Mode | Median step | Trainer peak | Held-out loss at 0 | At 20 | At 40 | At 60 |
|---|---:|---:|---:|---:|---:|---:|
| f32, steps 1–59 | 1.293 s | 9,006 MiB | 3.746 | 3.097 | 2.998 | — |
| f32 with `--tf32` | — | — | — | — | — | — |
| `--precision bf16` | — | — | — | — | — | — |

To complete the comparison, run once per mode with a fresh output directory and an idle GPU.
Add `--tf32` or `--precision bf16` for the other two runs. The partial run used a 16 GiB cap.

```powershell
amql-cli train containers/qwen3.5-0.8b --device cuda --gpu-memory 12 --max-minutes 8 --threads 4 --patch-only --freeze embedding --data bin/sven-compare/data/train.txt --eval bin/sven-compare/data/eval.txt --out bin/precision/comparison-f32 --steps 60 --warmup 5 --batch 2 --accumulate 4 --seq-len 512 --eval-every 20 --lr 1e-5 --min-lr 1e-6
```

The model-free CUDA tests compared BF16 operation outputs and input gradients to CPU f32
within 2.5% of each reference tensor's peak plus 2e-6, including attention and replayed
expert rows. They also checked rounding, f32 accumulation and storage size. The full BF16
hybrid fixture, real-model BF16 training, GPU resume and NVFP4-aware BF16 remain unverified.

### Training passes and optimisers

**Recomputation.** By default each layer runs once without keeping its activations, and again during
the backward pass to back-propagate through it, so activation memory is one layer's, not all of them
(`--no-recompute` keeps them, about a third faster when memory allows).

**Optimiser.** AdamW with decoupled weight decay (`--weight-decay`, default 0), `--beta1 0.9
--beta2 0.95`, global-norm clipping (`--clip 1`), linear warm-up (`--warmup 10`) and then cosine,
linear or constant (`--schedule`) down to `--min-lr`. The loss of a step is the mean over every learned
token in all of its micro-batches (`--batch` sequences a forward pass, `--accumulate` passes a step),
so accumulation changes the memory, not the result. A step whose loss or gradient is not finite is
reported and not applied.

**Sven (`--optimizer sven`).** An alternative to AdamW: singular value descent, from Bright-Thonney,
Harvey, Lukas and Thaler, [Sven: Singular Value Descent as a Computationally Efficient Natural Gradient
Method](https://arxiv.org/abs/2604.01279) (arXiv:2604.01279). A step has B conditions α, each with a
residual R_α ≥ 0, and M is the B × P matrix whose row α is ∂R_α/∂θ. The update is δθ = −η M⁺R (the
paper's Eq. 7), M⁺ the pseudoinverse through a truncated SVD (Algorithm 1): of the singular values, the
`--sven-rank` largest are kept (0, the default, keeps all B), and of those only the ones above
`--sven-rtol` (1e-3) times the largest. It is computed in the Gram form (Appendix E, Eqs. 48-49,
Algorithm 2): G = M Mᵀ (B × B, in double on the host) is eigendecomposed by cyclic Jacobi, σ_i = √λ_i,
w = Σ over the kept i of u_i (u_iᵀR)/σ_i², and δθ = −η Mᵀw. To first order, every condition's residual
falls by the fraction η in one step (when M has full row rank and every direction is kept).

Here a condition is a micro-batch: B = `--accumulate`, and ℓ_α is that micro-batch's mean
cross-entropy over its own learned tokens (the paper's micro-batching, Eq. 52, with whole sequences
grouped by `--batch`). The residual is R_α = ℓ_α^(κ/2) with `--sven-kappa` κ (Eq. 8; default 2, so
R = ℓ), whose row is (κ/2)·ℓ_α^(κ/2−1)·∇ℓ_α. A micro-batch with no learned tokens is not a condition.
Each micro-batch's gradient is copied out whole after its backward pass (the paper's "full" path; its
hook-based Gram path is not used, because here a weight may be applied at many positions and shared
across visits, which that path excludes). So use several micro-batches a step, as in `--batch 1
--accumulate 8`; `--accumulate 1` is allowed and is then one condition, a step of η·R·g/‖g‖², and the
CLI says so.

Defaults and what differs from the paper: when `--optimizer sven` starts a run without `--lr` /
`--min-lr`, they are 0.1 and a tenth of the rate (the paper's η for language models is 0.1; AdamW's 1e-5 would barely
move). The warm-up and `--schedule` apply as for AdamW, which the paper does not have; `--schedule
constant --warmup 0` gives its constant η. `--weight-decay`, when above 0, decays the weights
(θ ← (1 − η·wd)·θ, decoupled, before the update); the paper uses none and this is ours. `--clip` is not
applied (the paper has no clipping; the truncation is its safeguard); there are no moments, betas or
epsilon. The step's reported loss is still the mean over every learned token of the step, so logs are
comparable with AdamW's; its `|g|` (the `gradNorm` of a step record) is instead ‖M⁺R‖ = √(wᵀGw), the
update's length before η. A `sven` log line each step gives the conditions, the rank kept, σ_1, the
smallest kept σ and that norm. A step whose loss or Gram matrix is not finite, or that keeps no
direction (a zero G), is reported as `skip` and not applied, like a non-finite AdamW step. NVFP4-aware
weights train as with AdamW: the update moves the master, which is rounded again.

The optimiser is fixed when a run starts (a resume that names another is refused; a run saved before
Sven existed resumes as AdamW); `--sven-rank`, `--sven-rtol` and `--sven-kappa` may change on resume.
Refused: Sven across nodes (`--tp`, `--tp-local`; not implemented) and with on-policy distillation
(`--teacher`; its loss is a policy-gradient surrogate, not a non-negative residual). Memory: the weight,
its gradient and B rows a trained parameter, (2 + B)·4 bytes, against AdamW's 16, so B = 2 matches AdamW
and more costs more; the gradient doubles as the scratch for G's products, so nothing else is
gradient-sized. Checkpoints hold no `optimizer.safetensors`. G's products are rounded to f32 element by
element and summed in double (on the CPU backend; the CUDA reduction's own precision is not checked
here).

Checked (`TrainSvenTests`): the Jacobi decomposition reconstructs random symmetric matrices with
orthonormal, sorted eigenvectors; with full rank, −Mᵀw solves M δ = −R and equals the minimum-norm
solution computed by elimination; a duplicated condition gives the same update as one; the rank and
rtol drop exactly the expected directions of a matrix with known singular values; κ scales the row and
residual as Eq. 8 and, with full rank, the update by 2/κ (Appendix O); on a small hybrid model on the
CPU, one trainer step equals the same arithmetic done on host copies of its gradients, and moves each
micro-batch's loss to (1 − η)·ℓ to first order, the departure shrinking about as η²; a run paused and
resumed is bit-identical to an unbroken one and writes no optimizer file; the option handling and
refusals; and in 30 steps the small model's loss over its own training sequences falls from 9.06 to 3.73
(ln 40 = 3.69 for its 40 tokens, so this is mostly losing a random model's overconfidence, not
learning).

Measured against AdamW, 2026-12-20, RTX 5090, Qwen 3.5 0.8B with the embedding frozen (498M weights
trained), 65 of these docs for training and two held out (`kv-cache.md`, `server.md`), `--steps 60
--warmup 5 --batch 2 --accumulate 4 --seq-len 512`, cosine to a tenth of the rate, one run each (one
seed); the held-out loss starts at 3.746:

| | held-out loss, step 20 | step 60 | a step | GPU in use (4 GB of it the desktop) |
|---|---|---|---|---|
| AdamW, `--lr 1e-5` | 3.097 | 2.967 | 1.16 s | not read |
| AdamW, `--lr 3e-5` | 3.127 | 2.930 | 1.15 s | not read |
| Sven, `--lr 0.1` | 3.310 | 3.186 | 1.31 s | 22 GB |
| Sven, `--lr 0.3` | 3.343 | 3.122 | 1.32 s | not read |
| Sven, `--lr 0.6` | 4.505 | 3.101 | 1.34 s | not read |

AdamW ended lower at both of its rates than Sven at any of its three, at every evaluation, with a step
about 13% shorter; Sven at 0.6 was unstable on the way (4.505 at step 20). So AdamW stays the default.
This is four conditions a step, where the paper uses 16 to 64: more did not fit beside the model
(each is another gradient-sized row), so whether Sven does better with many conditions on fewer
trained weights (`--train-only`) is not measured. Nor is Sven with NVFP4-aware weights.

**SOAP-Muon (`--optimizer soap-muon`).** A second alternative to AdamW, from Vyas, Zhao, Morwani, Kwun
and Kakade, [Improving SOAP using iterative whitening and Muon](https://nikhilvyas.github.io/SOAP_Muon.pdf)
(2025; code at [nikhilvyas/SOAP_Muon](https://github.com/nikhilvyas/SOAP_Muon), `nanogpt_optimizer.py`
and `olmo_optimimzer.py`). It applies SOAP ([arXiv:2409.11321](https://arxiv.org/abs/2409.11321),
[nikhilvyas/SOAP](https://github.com/nikhilvyas/SOAP) `soap.py`: Adam run in the eigenbasis of a
Shampoo preconditioner) on a weight's smaller side only, as GaLore does, and then Muon's Newton-Schulz
orthogonalisation to the preconditioned gradient.

Which weights: a trained weight whose stored shape has exactly two dimensions, each at least 2 and at
most `--soap-max-dim` (10000), is a matrix weight. Every other trained weight (norm scales, biases, a
convolution's taps, anything of another rank, and a side above the limit, such as a large vocabulary's
embedding or head) is stepped by the AdamW kernel exactly as `--optimizer adamw` steps it, with
`--beta1`, `--beta2`, its epsilon and `--weight-decay`. The note uses Adam for non-matrix parameters and
for the first and last layers; here the shape alone decides, so a small embedding is a matrix weight.

A matrix weight W, m × n, gradient G, k = min(m, n). When m ≤ n the basis Q (k × k) rotates rows:
project(X) = QᵀX, back(X) = QX, and the Gram matrix is GGᵀ; otherwise it rotates columns: XQ, XQᵀ, GᵀG.
The state is M (m × n, the running average of G in the original space, as `nanogpt_optimizer.py`
keeps it; `soap.py` keeps it rotated), V (m × n, the second moment in the rotated space), the running
Gram matrix GG and Q (k × k each), and one count t of updates for the run. The first gradient only
makes the basis: GG = (1 − β_s)·Gram, Q its eigenvectors in descending order of eigenvalue, and the
weight does not move ("first step is skipped so that we never use the current gradients in the
projection"; the AdamW weights do step). Every later step, in `nanogpt_optimizer.py`'s order:

1. gp = project(G); t ← t + 1; M ← β₁M + (1 − β₁)G; V ← β₂V + (1 − β₂)gp².
2. X = project(M) / (√V + ε), ε = 1e-15 (the published default, not AdamW's 1e-8).
3. Newton-Schulz in the rotated space: X ← X/(‖X‖_F + 1e-7); `--soap-ns-steps` (5) times
   X ← aX + b(XXᵀ)X + c(XXᵀ)²X with (a, b, c) = (3.4445, −4.7750, 2.0315); then twice
   X ← 1.5X − 0.5(XXᵀ)X (a tall X is iterated as its transpose).
4. X ← sign(X)·√|X|, the note's stabilising heuristic (§2.1); `--soap-no-sqrt` leaves it out.
5. X ← X·√(mn)/‖X‖_F: unit RMS (`olmo_optimimzer.py`'s scale; `nanogpt_optimizer.py` scales per layer
   shape instead). Ours as a choice: one `--lr` then serves these and the AdamW weights.
6. W ← W − lr·√(1 − β₂ᵗ)/(1 − β₁ᵗ)·back(X), then W ← W − lr·wd·W (decoupled, after the update, as
   published).
7. GG ← β_s·GG + (1 − β_s)·Gram with β_s = β₂ (the published `shampoo_beta = -1`).
8. When t is a multiple of `--soap-frequency` (10), the refresh of `soap.py`'s
   `get_orthogonal_matrix_QR`: est = diag(QᵀGG Q), V's rotated axis (rows or columns) and Q's columns
   reordered by est descending, and Q ← the Q of a QR of GG·Q (one power step).

The eigendecomposition and QR run on the device (cuSOLVER `syevd`, falling back to f64 if f32 does not
converge, and `geqrf` + `orgqr`) or, on the CPU backend, in double (cyclic Jacobi and Householder).
Everything else is the trainer's existing kernels: products, `Axpby`, the row and column gathers for the
permutation, and `SignedRoot` with no floor for the square root. Only V and Q's column signs are free in
this: V holds squares, and M is projected afresh each step, so the update does not depend on them.

What is ours rather than the paper's: the gradient is the step's after the trainer's global-norm clip
(`--clip`, as under AdamW; the published code has no clipping); the warm-up and `--schedule` apply as
for AdamW (the code has a constant rate); the AdamW/matrix split is by the shape rule above; the unit-RMS
scale of step 5; and a zero X (a zero gradient everywhere) moves nothing instead of dividing by zero.
When `--optimizer soap-muon` starts a run without `--beta1` / `--beta2` they are 0.95 and 0.98 (the
published defaults; AdamW's are 0.9 and 0.95), and they apply to the AdamW weights of the run too.
`--lr` keeps the trainer's default (1e-5), which is not tuned for this.

The optimiser, `--soap-no-sqrt` and `--soap-max-dim` are fixed when a run starts; `--soap-frequency`
and `--soap-ns-steps` may change on resume. `--soap-*` without `--optimizer soap-muon` is refused.
Refused: SOAP-Muon across nodes (`--tp`, `--tp-local`; not implemented). On-policy distillation
(`--teacher`) is allowed: its gradient is an ordinary one. NVFP4-aware weights train as with AdamW: the
update moves the master, which is rounded again. The step record's `|g|` is the gradient norm, as
under AdamW. A `soap` log line on each refresh gives the step, the matrix and AdamW weight counts and
the seconds the refresh took; an `optimiser` line at the start gives the counts, the range of k and the
extra memory. A checkpoint's `optimizer.safetensors` (format `amql-train-soap-muon-v1`) holds `m:` and
`v:` for every trained weight and `gg:` and `q:` (once made) for each matrix weight; t is `soapSteps` in
`state.json`, so a resumed run computes what an unbroken one does.

Memory: AdamW's two moments for every trained weight as before, plus GG and Q, 2k² floats, a matrix
weight, plus scratch made once for each distinct matrix shape, 3mn + 2k² + k floats. A run saved
before SOAP-Muon existed reads its options as their defaults.

A weight whose gradients span fewer than k directions (fewer distinct token positions in a step than
its smaller side, or inputs confined to a subspace, such as projections that read a small vocabulary's
embeddings) has a Gram matrix with a null space. There the basis is arbitrary, and the published update
divides a numerically zero M by a numerically zero √V with ε = 1e-15, so those directions get
unit-sized components that come from rounding. That is the published algorithm's behaviour, kept here;
it is not measured what it does to training.

Checked (`TrainSoapMuonTests`): QR gives an orthonormal Q with QᵀA upper triangular (also for a
rank-deficient A); the eigendecomposition reconstructs, sorts descending and reads only the upper
triangle; the elementwise kernels are their formulas; on the device each of these matches the CPU
(Q and the eigenvectors up to column signs, R's diagonal in magnitude), as does Newton-Schulz. Newton-Schulz
on X = U diag(s) Vᵀ with s in [0.1, 1] returns U diag(s') Vᵀ (off-diagonal of UᵀYV below 4e-7) with s' in
[0.974, 1.000] for wide, tall and square X, and equals the published iteration written in double. On a
small hybrid model on the CPU, eight trainer steps with refreshes at t = 3 and 6 match an independent
host implementation in double written in the test from the description above (Gram-Schmidt for its
QR, its own Jacobi): the first step moves no matrix weight; each later update of a matrix weight is
within 1.3e-2 (with the square root) and 4.1e-3 (without) of the update's RMS, most within 1e-3, V within
7.3e-5 of its largest element, the AdamW weights within 1e-6 of their change; left and right sides are
both exercised (13 and 11 weights). Two weights are not compared there, layer 0's projections from the
40-token embeddings, whose first Gram matrix is singular (see above); and where the refresh's estimates
tie within 1e-4 of the largest (once, two positions of one weight), the host takes the trainer's
order, which f32 cannot resolve. Every matrix update has RMS 1 before the rate (within 1.3e-7); a run
paused at step 2 and resumed is bit-identical to an unbroken one through two refreshes, and its
checkpoint holds the four kinds of entry and t; options, refusals, defaults and an old state; in 30
steps the small model's loss over its own training sequences falls from 8.77 to 0.07.

On the device the eigendecomposition runs in f64 (cuSOLVER's f32 `syevd` is accurate only relative to
the largest eigenvalue: its eigenvectors were 5e-2 off at 1e-6 of it), and matches the exact
eigenvectors within 1e-7 down to there, as the CPU backend does. A whole device run on the small test
model still parts from a CPU run (0.83 of the largest change after 7 steps, the same before and after
that fix), through the null-space directions described above, which turn the two backends' different
f32 rounding into different updates; that test is kept, skipped. On the real model below the device
run trains normally.

Measured against AdamW, 2026-12-21, RTX 5090, Qwen 3.5 0.8B with the embedding frozen (498M weights
trained: 186 matrix weights with k from 16 to 1,024 under SOAP-Muon, 133 others under AdamW), the same
data and settings as Sven's comparison above (`--warmup 5 --batch 2 --accumulate 4 --seq-len 512`,
cosine to 1e-6, the published betas 0.95/0.98, refresh every 10), one run each (one seed); the held-out
loss starts at 3.746:

| | steps | held-out loss at the end | a step | the steps in all |
|---|---|---|---|---|
| AdamW, `--lr 1e-5` | 60 | 2.967 | 1.16 s | 70 s |
| AdamW, `--lr 3e-5` | 60 | 2.930 | 1.15 s | 70 s |
| AdamW, `--lr 1e-4` | 60 | 3.098 | 1.10 s | 65 s |
| SOAP-Muon, `--lr 3e-6` | 60 | 3.065 | 1.56 s | 100 s |
| SOAP-Muon, `--lr 1e-5` | 60 | 2.912 | 1.54 s | 101 s |
| SOAP-Muon, `--lr 3e-5` | 60 | 2.993 | 1.56 s | 100 s |
| SOAP-Muon, `--lr 1e-4` | 60 | 3.406 | 1.57 s | 102 s |
| AdamW, `--lr 1e-5` | 84 | 2.919 | 1.08 s | 91 s |
| AdamW, `--lr 3e-5` | 84 | 2.872 | 1.09 s | 91 s |

Step for step, SOAP-Muon at its best rate ended 0.018 lower than AdamW at its best (2.912 against
2.930). A SOAP-Muon step is about a third longer (the orthogonalisation runs on every matrix weight
every step), and each refresh adds 0.5 to 0.8 s; given 84 steps, still less time (91 s against 101 s), AdamW ended 0.04
lower (2.872). SOAP-Muon is also the more sensitive to the rate. So neither wins on both counts, and
AdamW stays the default. It used 1.4 GB beside AdamW's moments; the run at 1e-5 had 20 GB of the GPU
in use, 4 GB of it the desktop. Not measured: more than one seed (0.018 may be within the noise),
longer runs, `--soap-frequency` above 10, the run without the square root, any task benchmark, and
SOAP-Muon with NVFP4-aware weights.

**Rowan (`--optimizer rowan`), the default since 2027-01-01.** A new run takes Rowan unless `--optimizer` says
otherwise, or it asks for something Rowan is not built for (`--tp`/`--tp-local`, `--precision bf16`,
`--optimizer-state 8bit`, `--nvfp4 native`), where AdamW stays the default. A resumed run keeps the optimiser its
checkpoint names; one saved before the field existed is AdamW's. A third alternative to AdamW, designed in this repository against the
trainer's own cost model (the design, its derivation and its review: `docs/rowan.md`): ROW-wise Adaptive
Nesterov. Where AdamW keeps a second moment per element, Rowan keeps one **per row** of a matrix weight
— the EMA of the row's mean squared gradient — and normalises the whole row by its root; the momentum
is stepped first and the direction taken one momentum-step ahead (the standard Nadam numerator's
bias-corrected Nesterov form). A per-row trust region caps the change at `--rowan-trust` τ (0.01, 0
lifts it) times the row's own norm plus a fixed RMS floor ω = 0.01, so a raised `--lr` cannot tear apart
small-norm rows; at the default rate the cap never binds.

Which weights: a trained weight whose stored shape has exactly two dimensions, each at least 2, held
whole, is a matrix weight (the SOAP-Muon rule without its side limit — there is no decomposition to
bound, so a large vocabulary's embedding is one, a row per token). Every other trained weight is stepped
by the AdamW kernel exactly as `--optimizer adamw` steps it. The state of a matrix weight is M (m × n),
r and h (1 × m each): h is the row sums of squares of the weight, accumulated by the apply pass from the
pre-update values (one step lagged, which moves the cap's λ by O(τ), measured 0.001 at τ = 0.01) and
checkpointed, so a resumed run's cap is exact. The whole step is one fused kernel a weight
(`IBackend.RowanStep`): the moments and look-ahead (kept per row — shared memory on the device while
cols ≤ 12288, a rented buffer on the CPU; wider rows recompute it in the apply pass), the row second
moment, the trust-capped scale (the only square roots, one a row) and the apply with h riding along.
Five array touches an element against AdamW's seven, no per-element transcendentals, no scratch tensors,
and the gradient is read only. A never-active row is exactly still (decoupled decay shrinks it as under
AdamW); after an impulse the momentum tail decays by β₁/√β₂ ≈ 0.923 an idle step at the defaults.
ε = 0 with an underflowed r moves nothing rather than dividing by zero.

Defaults are AdamW's (β₁ 0.9, β₂ 0.95, ε 1e-8, lr 1e-5), so a Rowan run is drop-in comparable; the
trainer's clip, warm-up and schedule apply as under AdamW. `--rowan-unit-gain` divides the look-ahead
numerator by 1−β₁^(t+1) instead of 1−β₁ᵗ, so a constant gradient has unit gain at every step rather
than the standard form's early overweight (up to 1+β₁); it is fixed when a run starts. The optimiser
is fixed when a run starts; `--rowan-trust` may change on resume (it changes no saved state's meaning);
`--rowan-trust` and `--rowan-unit-gain` without `--optimizer rowan` are refused. Refused: across nodes (`--tp`, `--tp-local`; a column-sliced weight's row
statistics would need a cross-node reduction — not implemented). On-policy distillation and `--classify`
streams are allowed: their gradients are ordinary ones. NVFP4-aware weights train as under AdamW (the
update moves the master, which is rounded again; not measured under Rowan). An `optimiser` log line at
the start gives the matrix and AdamW weight counts, τ and the persistent state bytes. A checkpoint's
`optimizer.safetensors` (format `amql-train-rowan-v1`) holds `m:` for every trained weight, `v:` for the
AdamW-stepped ones and `rv:` and `wn:` for each matrix weight; t is the trainer's step, already in
`state.json`. A run saved before Rowan existed reads its options as their defaults.

Memory: one moment a trained weight (4 bytes a parameter), a second for the AdamW-stepped ones, and
8 bytes a row of each matrix weight — for the embedding-frozen 498M-weight runs, moments of 1.99 GB
against AdamW's 3.98 GB, and the trained tensors all together 5.98 against 7.97 GB; the optimizer file
shrinks the same way. Checked (`TrainRowanTests`): the fused kernel is its formulas in double on
asymmetric shapes and matches on the device (including the wide-row recompute path); the
constant-gradient gain is (1−β₁^(t+1))/(1−β₁ᵗ) — 1.900/1.426/1.144/1.014 at steps 1/2/5/20; 101 steps of
never-active, impulse-then-idle, reactivated and always-active rows follow an independent double
recurrence (weights within 5.4e-10 of their unit) with the cap binding where due and a state round-trip
inside the idle interval changing nothing, and the β₁² ≥ β₂ stress stays finite and cap-bounded; a zero
row learns by at most τ·ω and τ = 0 is uncapped; eight trainer steps on the small hybrid model match an
independent host implementation in double (updates within 2e-3 of lr, most far closer); a run paused and
resumed is bit-identical through the cap; no dense V is held for a matrix weight, fresh or restored; the
options, refusals and an old state; and in 30 steps the small model's loss over its own training
sequences falls from 8.870 to 0.033. On an ill-conditioned quadratic with curvature spread across rows
(32×64, 1→1000, goal 1% of the initial loss, best of four rates), uncapped Rowan reaches the goal in 5
steps against AdamW's 35; the τ = 0.01 cap trades that transient for the relative bound (80 steps). The
optimizer kernel alone is 1.15–1.43× faster than AdamW's on the CPU backend.

Measured against AdamW, 2026-12-21, RTX 5090, the Sven protocol exactly (Qwen 3.5 0.8B, embedding
frozen, 498M weights trained, 65 of these docs — the manifest frozen before this section existed, so
the optimiser's own docs are not training data — and `kv-cache.md` + `server.md` held out, `--steps 60
--warmup 5 --batch 2 --accumulate 4 --seq-len 512`, cosine to a tenth, one seed; the AdamW rows re-run
on this revision, reproducing the published table to the third decimal):

| | held-out loss, step 20 | step 60 | a step | GPU peak (4 GB of it the desktop) | optimizer file |
|---|---|---|---|---|---|
| AdamW, `--lr 1e-5` | 3.090 | 2.969 | 1.20 s | 22.7 GB | 3.98 GB |
| AdamW, `--lr 3e-5` | 3.131 | **2.929** | 1.16 s | 23.4 GB | 3.98 GB |
| Rowan, `--lr 1e-5` | 3.097 | 2.966 | 1.20 s | **21.4 GB** | **2.00 GB** |
| Rowan, `--lr 3e-5` | 3.216 | 2.970 | 1.20 s | 21.4 GB | 2.00 GB |
| Rowan, `--lr 1e-4` | 4.409 | 3.288 | 1.20 s | 20.8 GB | 2.00 GB |
| Rowan, `--lr 3e-5 --rowan-unit-gain` | 3.197 | 2.960 | 1.09 s | 20.9 GB | 2.00 GB |
| Rowan, `--lr 1e-4 --rowan-unit-gain` | 3.907 | 3.190 | 1.09 s | 20.9 GB | 2.00 GB |

At the default rate Rowan is drop-in parity (2.966 against 2.969, one seed) with 1.3 GB less GPU peak
and half the optimizer checkpoint, at the same step time — the forward/backward dominates, and the
optimizer kernel alone is shape-dependent on the device: 1.32× AdamW on a tall embedding
(16384×1024), 0.40× on a 2048×2048 square (the row reductions cost more than the saved traffic when
the gradient stays in L2 between AdamW's single pass), 0.87× at 64×64. Raised rates hurt the standard
look-ahead: its 1.9× constant-gradient gain early overshoots (the step-20 damage above).
`--rowan-unit-gain` removes that overweight and halves the damage (4.409 → 3.907 at 1e-4), and at
3e-5 ends a hair ahead of the default-rate runs (2.960) — but still short of tuned AdamW's 2.929, so
no acceleration is claimed for either form. (The unit-gain runs' 1.09 s step is machine state, not
the bias correction: the arithmetic is the same cost.) With the embedding trainable (30 steps, full 752M weights), Rowan
ended slightly ahead — held-out 3.050 against AdamW's 3.062 — with 21.1 GB peak against 24.5 and a
3.02 GB optimizer file against 6.02: the sparse per-token rows behave as the recurrence says. AdamW
stays the default.

**NVFP4 weights.** A weight the container stores as NVFP4 (FP4 codes, an E4M3 scale per 16 values
and a tensor scale) trains against its own codes. It keeps an f32 master, and the forward pass reads
the master rounded to the nearest code under the container's own scales, which stay fixed. The
gradient against the rounded weight is applied to the master unchanged (the straight-through
estimator), and the master is held within each block's range. Small updates build up in the master
until they move a code, and they move it when that lowers the loss of the 4-bit model. The weights
written back are then exactly the codes the last step used, so an update in place loses nothing.
Checkpoints hold the masters (marked `nvfp4_aware`), so a resume is exact, and a patch exported from
one is rounded the same way. It costs one more f32 copy of each trained NVFP4 weight.
`--no-nvfp4-aware` trains them as plain f32 instead: the patch then holds the f32 result, but writing
it back as codes loses most of it. The choice is fixed when a run starts; a run saved before this was
the default resumes as plain f32. Across nodes (`--tp`) each node holds its slices of an NVFP4 weight
as masters with their share of the block scales (a slice of columns must start and end on a block of
16; one that does not is refused by name at the start), rounds them after its own step, and the checkpoint holds the
masters whole, as on one node. The block scales do not train: a block that is all zero stays zero.

On the Qwen 3.5 4B NVFP4 container, training the MLPs of the last two layers for 300 steps (lr 3e-5,
512 tokens × 4 per step, 1.2M characters of these docs) and measuring loss on six held-out docs:

| | held-out loss |
|---|---|
| the container as it was | 3.300 |
| plain f32, served as a patch on top (f32 weights) | 2.899 |
| plain f32, then written back as NVFP4 (loses 93–98% of each delta) | 3.118 |
| trained against the codes, written back as NVFP4 (loses 0.0%) | 2.950 |

So, for the 4-bit model that is served, training against the codes gains 0.350, against 0.182 for
training in f32 and rounding, and close to the 0.402 that the f32 weights themselves gain.

**Native NVFP4 training (`--nvfp4 native`).** The aware path above holds two f32 copies of every NVFP4
weight (master and rounded value), and every NVFP4 weight it does not train is widened to f32 too. The
native path holds each NVFP4 weight, trained or not, as its codes and E4M3 block scales alone (0.5625
bytes a value) and has no f32 copy of it between operations:

- *Forward and backward.* `Linear`, `LinearSlice` and `MatMul` decode the rows they read into a scratch
  tensor and free it; the gradient goes to the weight's *unit* (the whole weight, or one expert of a
  packed NVFP4 stack), made only when a backward reaches it. An expert no token chose holds no gradient,
  no moments and takes no step.
- *Step.* Each unit with a gradient is stepped alone, a pure function of its own bytes: decode (plus its
  residual) into a transient f32 tensor, AdamW, encode back into the codes, free. Encoding is unbiased
  stochastic rounding between the two neighbouring codes of the block's scale (`--nvfp4-round
  stochastic`, the default) or to the nearest (`nearest`). The draw is counter-based (splitmix64 keyed by
  seed, step, weight and element), so a run is deterministic, resumes on the same bytes, and the CUDA
  kernels give the host's bits.
- *Residual (`--nvfp4-residual none|e4m3|bf16`).* What rounding dropped, per value, in units of the
  value's code step, added back before the next step. BF16 carries updates down to about 1/256 of a step;
  E4M3 (stored as 128× the residual) is coarser and stalls for updates below about 1/16 of the residual
  it holds.
- *Scales.* The block and tensor scales are fixed (the container's). A value past its block's range is
  held at the largest code and counted (`nvfp4-step` in the log: codes changed, saturated); a block whose
  scale is zero stays zero.
- *Optimiser state (`--optimizer-state f32|bf16|8bit`, any AdamW run, and Rowan's moment under BF16).* BF16 moments (round to nearest
  even), or 8 bits a value: blockwise dynamic quantisation in blocks of 256 with a signed map for the
  first moment and an unsigned one for the second, after Dettmers et al., *8-bit Optimizers via
  Block-wise Quantization* (ICLR 2022). As bitsandbytes does, a weight of fewer than 4096 values keeps
  f32 moments, and so do the tables read by rows (the embedding, hashed n-gram tables) and the head, as
  its StableEmbedding does: their rows see sparse gradients of wide range, none at all for a token not in
  the batch (a native unit always takes the run's format). The 8-bit second-moment map has no 0: its
  lowest code reads as its smallest positive value (3.25e-7 of the block's largest), so a v that falls
  below it does not read back as 0 while m survives, which would step by m̂/ε. That floor only enlarges v:
  such elements step less than with f32 moments. BF16 moments are refused when 1 − β2 is below 0.01
  (β2 above 0.99): BF16's 8 significant bits round v·β2 back to v, so v would never decay (the default β2,
  0.95, is fine). Under Rowan the moment is BF16 only (8-bit's blocks misalign with a matrix's rows),
  the same 1 − β1 floor applies to it, and r and h stay f32 (docs/rowan.md, "Compact moments"). The
  default, f32, writes the same bytes as before this
  existed (checked by hash).
- *Checkpoints* hold the codes (U8) with the scales and globals beside them, and residuals and moments
  as their packed bytes, unit after unit; a resume is byte-exact. A patch decodes the codes, so writing it
  back as NVFP4 lands on exactly the codes trained (a zero may come back +0 where training kept −0).
- *Across nodes (`--tp`)* each node holds its slices as codes (a slice of columns on blocks of 16) and
  steps its own; packed state (moments, residuals) is saved node by node, as each node holds it, so a
  resume needs the same plan (as every resume across nodes does). Unlike one node, the checkpoint holds a
  native weight decoded, as f32 assembled from the nodes' slices, not as its codes: a resume rounds it
  to the nearest code, which gives back every code but may turn a −0 into +0, and a patch exported from
  it is that f32 (the same values one node's patch holds). Whether a weight keeps f32 moments for being
  under 4096 values is judged per slice, so a weight split across nodes can take a different format than
  on one node. Packed NVFP4 expert stacks are not sliced across nodes.
- *Read whole.* Only projections (`Linear`, `LinearSlice`, `MatMul`) decode codes. An NVFP4 weight read
  any other way (an embedding gathered by rows, the head's chunked product, a convolution kernel, a
  per-channel scale, any vector) is held widened and, if trained, trained in f32 as without the flag.
- *Not covered:* Sven, SOAP-Muon and Rowan (AdamW only), `--teacher`, `--train-rows`, a starting
  `--patch` on a native weight, and packed experts stored in another scaled format (MXFP8 and the like,
  refused by name). Bias correction uses the run's step count for every unit, also for an expert that
  stepped less often; a unit with no gradient takes no step at all (no moment decay, no weight decay).

The same experiment, native (one run each, CUDA on an RTX 5090; held-out loss is the
4-bit model as trained, so as served; peak is the trainer's own allocations, step time the median):

| | held-out loss | peak (trainer) | step |
|---|---|---|---|
| aware, above (not rerun: it does not fit in 16 GB) | 2.950 | – | – |
| native, stochastic rounding, no residual, f32 moments | 2.907 | 6.58 GiB | 1.89 s |
| native, stochastic, E4M3 residual, f32 moments | 2.970 | 6.72 GiB | 1.90 s |
| native, stochastic, BF16 residual, f32 moments | 2.903 | 6.85 GiB | 1.90 s |
| native, stochastic, no residual, BF16 moments | 2.907 | 6.06 GiB | 2.02 s |
| native, stochastic, no residual, 8-bit moments | 2.906 | 5.80 GiB | 1.90 s |
| native, nearest rounding, no residual, f32 moments | 3.300 (no code moved) | 6.58 GiB | 1.89 s |
| native, nearest rounding, BF16 residual, f32 moments | 2.951 | 6.85 GiB | 1.90 s |
| broader: MLPs of the last eight layers (566M values), stochastic, no residual, 8-bit moments | 2.851 (2.842 at step 150) | 8.23 GiB | 1.94 s |

Of the 6.6 GiB, 4.46 GiB is held from the load (the codes of all 248 NVFP4 weights, 1.87 GiB, and the
non-NVFP4 weights in f32) and the rest is activations, gradients and the head's chunks; the six trained
weights' moments are 1.06 GiB in f32, 0.53 in BF16 and 0.27 in 8 bits, which is the difference between
those rows. The whole process peaked at 14.4–15.5 GB: the CUDA context, and blocks the pool kept for reuse, which
`--gpu-memory` did not bound in these runs (it does now: with `--gpu-memory 10` tensors and kept blocks
stay within 10 GiB). The aware run reached 19.6 GB in its first steps and was stopped: it holds every NVFP4 weight of
the model in f32 (14.3 GB) before any state.

What this shows, on this one setting and seed:
- Stochastic rounding is what makes native training work. Rounded to the nearest, no update reached half a
  code step, so not one code moved in 300 steps. With it, the 4-bit model gained 0.393, more than the
  aware path's 0.350 and close to the 0.402 of the f32 weights served as a patch.
- The BF16 residual gained 0.004 more, inside what one run can tell apart, for 2 bytes a value. The E4M3
  residual lost 0.063: it moved about a hundred times as many codes a step (20.8M against 33K), which
  suggests the residual at that precision adds noise rather than carrying the update over (not tested further). Neither earns its bytes
  here; `none` is the default.
- Nearest rounding with a BF16 residual (in effect the aware path with a BF16 master) matched the aware
  path: 2.951 against 2.950.
- BF16 and 8-bit moments ended within 0.001 of f32 at a half and a quarter of the bytes (8-bit was 2.906).
- Four times the weights, with 8-bit moments, fit in 8.2 GiB of tensors (10.5 GiB for the whole process
  under `--gpu-memory 10`) and gained 0.449, with the held-out loss lowest at step 150 and flat after.
- About 8.1M of the 141.6M trained values were held at their block's largest code each step (5.7%; 1.1M
  with the BF16 residual). Rescaling blocks was not built, so whether it would help is not measured.

Not measured: more than one seed, GPU runs repeated (two GPU runs of the same settings are not
byte-identical, because device gradient sums are unordered; a host run is), rescaled scales, the fused
step, a packed-expert model, and training across nodes on real hardware (tested on the loopback rig).

## On-policy distillation

`--teacher <container>` trains the student (the container trained) toward a second model on the student's own
text, as in Lu et al., [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/)
(Thinking Machines Lab, 2025; after Agarwal et al. 2024 and Gu et al. 2024):

```powershell
amql-cli train containers/qwen3.5-0.8b --teacher containers/qwen3.5-4b-nvfp4 --data prompts.jsonl --eval held-out.jsonl --out runs/distil --steps 150 --batch 16 --samples 4 --max-new 256 --lr 1e-6 --patch-only
```

The data are prompts: JSONL with a `"prompt"` on each line, rendered with the chat template as for any training
data; a `"completion"`, if there is one, is ignored. Each step:

1. **The student samples.** For each of the step's prompts (`--batch` prompts a forward pass, `--accumulate`
   passes), `--samples` continuations (default 4) are drawn at temperature 1 from the whole distribution, until an
   end-of-sequence token of the student's tokenizer or `--max-new` tokens (default 256; the sequence length
   bounds both together, and a prompt too long for that loses its start). The sampler is the inference runtime
   (the device engine when training on CUDA) over the container with the trainer's current weights as a patch, put
   in place every `--sync-every` steps (default 1).
2. **The teacher grades every token.** It is run over each prompt and continuation, teacher-forced, and gives the
   log-probability of each token the student drew. It is never trained.
3. **The student learns from the per-token reverse KL.** Each drawn token's advantage is A = log π_teacher − log
   π_sampler, the negative of that token's reverse KL estimate, held fixed (no discount: each token answers for
   itself). The loss is the importance-weighted policy gradient: for each token, −A·exp(log π_θ − log π_sampler),
   averaged over the step's tokens. It needs no new kernel: its gradient on the logits is cross-entropy's at row
   weight A·ratio (`TrainableModel.PolicyRowWeights`). With the sampler holding the weights being trained, the
   ratio is 1 and the step's loss is the rollout's mean reverse KL; a stale sampler (`--sync-every` above 1) makes
   the ratio differ from 1, and it corrects for the lag.

The console and `train.log.jsonl` gain a `rollout` line a step: sequences, tokens, mean length, the share that
stopped on their own, the reverse KL, and the seconds spent sampling, grading and putting the weights in.
A `ratios` line gives the mean and largest |log r| over the step's tokens, where r is the trainer's probability
of a token over the sampler's: near 0 when the sampler holds the weights being trained (it computes in another
precision, so not exactly 0), larger between syncs. `--eval` is a prompts file too, and its score is the mean
reverse KL over `--samples` continuations a prompt with a fixed seed (lower is better; the best weights are kept
as before). An evaluation puts the current weights into the sampler, so it also restarts the `--sync-every`
count.

The teacher must use the student's token ids: the two tokenizers are compared id by id, and the teacher's head
must score every token the student's can; anything else is refused. The teacher can be any container the runtime
runs (a larger model, the same model in another precision, an earlier checkpoint baked to a container). On-policy
distillation runs on one node: `--tp` is refused with it. When training on CUDA, the student's sampler and the
teacher must both run on the device engine; a plan it refuses is refused (the managed runtime is only for
`--device cpu`, where it is slow). `--teacher`, `--samples` and `--max-new` are fixed when a run starts; a resume
keeps them and may change `--sync-every`. With `--sync-every 1` a resumed run samples as an unbroken one would;
above 1, the resumed sampler starts from the checkpoint's weights where an unbroken run would still be on its last
sync's, so the two differ. The teacher is named by its path: changing that container under a run is not noticed.

Memory and time: the student trains in f32 as always, its sampler holds the trained weights in f32 on the device
(a patch over every trained weight), and the teacher holds its weights as stored. The host keeps two f32 copies of
every trained weight to build the patch (the stored values and the delta). A 0.8B student (embedding frozen) with
a 4B NVFP4 teacher ran on a 32 GB card at `--batch 2 --samples 4 --max-new 64`; larger settings are not yet
measured. Each sync rebuilds every weight of the sampler (1.5 to 2 s for the 0.8B), and a continuation that stops
early keeps its place in its group of up to 8 sequences until the longest has finished.

Checked (`TrainOnPolicyTests`): the loss against the formula computed from the logits; its gradients against
central differences; at A = 1 and ratio 1, the gradient equals cross-entropy's on CPU and CUDA; CUDA against CPU;
the managed runtime's scores against the trainer's log-probabilities; and a 150-step run on the CPU in which a
small hybrid's reverse KL to a perturbed copy of itself falls by more than 40% (measured over 64 samples a prompt;
1.05 to 0.37 in 300 steps), with every token's |log r| below 1e-4. The device engine does not run that test model,
so there is no automated test of the device path; it was checked by hand on a real pair, Qwen 3.5 0.8B against the
4B NVFP4:

| Qwen 3.5 0.8B ← 4B NVFP4, RTX 5090, `--batch 2 --samples 4 --max-new 64 --lr 1e-6`, embedding frozen | |
|---|---|
| a step (8 sequences, 250–510 tokens): sampling, grading, sync, training | 2.4–4.7 s (sample 0.8–1.5 s, teacher 1.4–1.7 s, sync 1.5–1.8 s) |
| \|log r\| on synced steps, mean / largest token | 0.8–2.0e-4 / 2.7e-3 |
| \|log r\| on the one step a stale sampler drew (`--sync-every 2`) | 1.9e-2 / 0.32 |
| evaluation reverse KL (32 continuations), steps 0 / 6 | 0.757 / 0.627 |

The sampler's log-probabilities agree with the trainer's token by token when synced, and a resume (to step 10,
`--sync-every 2`) carried on from the checkpoint. Ten steps at this learning rate are not evidence of a better
model; the evaluation moves by about its own noise. Not yet measured: whether a long run improves a task
benchmark.

## Preference training (DPO)

`--dpo` trains on pairs of answers, one preferred to the other: direct preference optimisation, Rafailov et al.
2023, [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) (arXiv:2305.18290).

```powershell
amql-cli train containers/qwen3.5-0.8b --dpo --data pairs.jsonl --eval held-out.jsonl --out runs/dpo --steps 200 --batch 2 --accumulate 4 --lr 1e-6 --patch-only
```

The data are JSONL of `{"prompt", "chosen", "rejected"}`, the prompt rendered with the chat template as for any
training data. `--eos` ends both completions. A prompt that does not fit `--seq-len` loses its start, the same
tokens for both completions; a completion longer than a sequence is refused; a pair whose completions are the
same tokens is left out and counted. `--batch` counts pairs, each two sequences of a forward pass.

**The loss** (the paper's Eq. 7), averaged over the step's pairs, with log π(y|x) the sum over the completion's
tokens:

    m = [log π_θ(chosen|x) − log π_ref(chosen|x)] − [log π_θ(rejected|x) − log π_ref(rejected|x)]
    loss = −log σ(β·m)

`--dpo-beta` is β (default 0.1, the paper's). **The reference** π_ref is the weights the run starts from (with
`--patch`, the patch included). Only its log-probability of each whole completion is needed, and that never
changes, so no second model is held: the training forward pass runs once over every pair of `--data` and `--eval`
before the first step, and the sums are kept in `<run>/dpo-reference.json` with a hash of the pairs' tokens. A
resume reads that file. If it is missing, or the pairs of either file differ from it, the resume is refused, with
`--force` too: the trained weights cannot give the reference again. A new run always computes it.

**The gradient.** ∂loss/∂m = −β·σ(−β·m), so each token of a pair's chosen completion weighs +β·σ(−β·m) on
cross-entropy's gradient and each token of its rejected one −β·σ(−β·m), over the number of pairs. That scalar
needs the current log-probabilities of both sequences, so a pair is always in one micro-batch, and the scalar is
made inside it: the layers run forward once; the head runs over every target row for the log-probabilities
(`TokenBatch.Objective`, `TrainableModel.TargetNll`); the margins and weights are computed; the head runs again
with those weights and the backward pass follows as usual, layers recomputed or not. No new kernel.

**Cost.** Against supervised training on the same two sequences a pair: one more product of the target rows with
the head, and no more passes of the layers. Before the first step: one forward pass, without gradients, over every
pair of both files. An interruption during that is not resumed; it starts again.

**The log.** A `dpo` line a step (`step`, `pairs`, `loss`, `margin`, `accuracy`, `chosenShift`, `rejectedShift`):
the mean loss, the mean m, the share of pairs with m > 0, and the mean log π_θ − log π_ref of the chosen and of the
rejected completions. `--eval` is a pairs file, scored by the mean loss (lower is better), with the same fields in
a `dpo-eval` line. `dpo-reference` says how many pairs were scored and whether they were computed or read back.
The loss starts at ln 2 = 0.693, where every margin is 0. An accuracy of 0 at step 0 means that no pair has a
margin yet, not that all are wrong (and rounding can put a pair either side of 0 there); compare later values with
50%. Both shifts may fall while the margin rises: DPO asks only for the difference.

**What differs from the paper:** the optimiser and schedule are the trainer's (AdamW, `--clip`; the paper used
RMSprop, 1e-6 and 150 warm-up steps), and `--lr` keeps the trainer's default of 1e-5, which is not tuned for this.
Where there is no supervised model to start from, the paper first trains one on the chosen completions; here that is a
separate run before.

Checked on the CPU, on the small hybrid model (`TrainDpoTests`, `TrainObjectiveCliTests`): the loss against the
formula computed in double from the logits (0.80794804 against 0.80794800, margins 1, −4 and 5; the head in one
chunk and in chunks of three rows); the gradient against central differences at β = 1, recomputed and not (the
largest element of five weights within 0.03%); against cross-entropy's own path, half its chosen-minus-rejected
gradient times β at margin 0 (within 1.2e-6 of each weight's largest value) and in the limit β → 0 at other margins
(6e-4 at β = 1e-4, 0.6 at β = 0.1); three pairs in one micro-batch against three (3e-7); and a run paused at step 3
and resumed to 6, whose losses and patch are byte-identical to the unbroken run's. End to end: the chosen
completions sampled from a perturbed copy of the model and the rejected ones from the model itself, 512 pairs seen
once in 64 steps at β = 0.1, 128 pairs from other prompts held out:

| step | held-out loss | margin | accuracy |
|---|---|---|---|
| 0 | 0.693 | 0 | none (no margin) |
| 16 | 0.597 | 2.5 | 65.6% |
| 32 | 0.514 | 5.4 | 78.9% |
| 48 | 0.456 | 8.7 | 83.6% |
| 64 | 0.408 | 12.5 | 78.9% |

The true log-ratio of the two models orders 93.8% of those pairs, so that is the most to expect. On 48 pairs seen
ten times, the same run memorised them (98% on those, 62.5% held out): use `--eval`.

**Not verified:** no device run and no real model: nothing here has run on CUDA, at a real size, or been measured
on a task. NVFP4-aware weights, a compact `--optimizer-state` and the optimisers other than AdamW take the
gradient as they take any other and are allowed, but were not run with `--dpo`.

## Reward training (GRPO)

`--reward` trains the model on its own answers, scored: group relative policy optimisation, Shao et al. 2024,
[DeepSeekMath](https://arxiv.org/abs/2402.03300) (arXiv:2402.03300, §4.1).

```powershell
amql-cli train containers/qwen3.5-0.8b --reward expect --data prompts.jsonl --eval held-out.jsonl --out runs/reward --steps 200 --batch 1 --accumulate 4 --samples 8 --max-new 256 --lr 1e-6 --patch-only
```

Each step, for each of its prompts (`--batch` a forward pass, `--accumulate` passes), the model samples a group of
`--samples` continuations (default 8, one full pass of the device engine; the paper's is 64) of at most `--max-new`
tokens (256) at temperature 1. Sampling, putting the weights into the sampler (`--sync-every`, default 1) and the
importance ratio are on-policy distillation's (above). Each continuation gets a reward R; the advantage of all its
tokens is A = (R − mean)/(std + 1e-6) over its group (population standard deviation).

**The loss** is the paper's Eq. 3, negated. With r = exp(log π_θ − log π_sampler) for each token:

    loss = −mean over prompts, over the group, over the continuation's tokens, of
             min(r·A, clip(r, 1 − ε, 1 + ε)·A) − β·KL
    KL   = exp(log π_ref − log π_θ) − (log π_ref − log π_θ) − 1        (Eq. 4)

ε is `--grpo-clip` (0.2, PPO's usual value; the paper gives none that we found) and β `--grpo-kl`. A token's gradient
is cross-entropy's at row weight A·r (0 where the clipped branch is the smaller) − β·(1 − exp(log π_ref − log π_θ)),
over prompts × group × length, through the same `TokenBatch.Objective` as DPO, so also at one more pass of the head.

**`--grpo-kl` defaults to 0**, not the paper's 0.04. The penalty needs the log-probability the starting weights give
every sampled token, so it holds a second model for the whole run and runs it over each step's samples; without it
the run holds what `--teacher` holds less the teacher. Nothing then keeps the model near where it began but the
learning rate and the length of the run: watch `--eval`, and give `--grpo-kl 0.04` when the memory is there. The
reference is the container and any `--patch`, as they were when the run started; a resume with a KL weight is refused
if the container's weights have changed.

**With `--sync-every 1`, the clip never acts**: every step draws new samples from the weights being trained and takes
one update on them, so r = 1 (the paper too updates once a batch of samples). It bounds the update when the sampler
is stale. Unlike PPO's epochs, a larger `--sync-every` still draws new samples each step, from older weights.

**A group whose rewards are all equal** says nothing about which answer was better: its advantages are exactly 0 and
it contributes nothing (with a KL weight, only the penalty). Such groups are counted in the log, and stay in the
mean over prompts. When every group of a step is one, the gradient is 0 and AdamW still moves the weights by its
momentum. A reward that the model almost never, or almost always, earns gives little else: choose prompts it
sometimes gets right.

### Rewards

- **`--reward expect`** reads the data line: one of `"expect"`, equal to the completion after trimming, folding white
  space and ignoring case, or `"expect_regex"`, a .NET regular expression (culture-invariant, case-sensitive) found
  anywhere in it. 1 or 0. The completion is the decoded text without its final stop token, other special tokens
  included, so for a model that thinks before it answers use a pattern. `--reward-length-penalty p` takes off p times
  the share of `--max-new` used. Advantages are standardised, so in a group with no right answer, or only right ones,
  any penalty above 0 is all that differs and the group learns to be short at full strength.
- **`--reward command --reward-command "<command line>"`** scores outside the process. The command line is run by the
  system's shell (`cmd` or `/bin/sh`) in the current folder, once for all of a step's completions and once an
  evaluation. It reads one JSON object a line on standard input, `{"prompt": "…", "completion": "…"}` in UTF-8 (the
  prompt as the data has it), to the end of the input, and writes one finite number a line, `.` for the decimal
  point, in the same order; blank lines are passed over. It then exits 0. Diagnostics go to standard error.

**When a scorer fails** (another exit code, another number of lines, something that is not a finite number, or no end
within `--reward-timeout` seconds, 300, after which it and its children are killed) it is not tried again. Nothing of
the step is kept: the run pauses at the last finished step with a checkpoint and the reason, including the end of what
the scorer wrote to standard error, and exits 1. `--resume` draws the same samples and asks again. A failure in an
evaluation pauses the same way and that evaluation is not recorded; if it was the last step's, the run is finished
and a note says so. A pattern that takes over 5 s on one completion counts as a failure too.

**Data** is JSONL with a `"prompt"` a line; a prompt too long to leave `--max-new` tokens loses its start. **The log**
has a `rollout` line a step as `--teacher` has, without `reverseKl` (`scoreSeconds` is the rewards and the reference),
a `ratios` line, and a `grpo` line: `meanReward`, `minReward`, `maxReward`, `groups`, `zeroGroups`, `zeroShare`,
`clippedShare` and `kl` (the mean per-token estimate; null without a KL weight). The step's `loss` is near 0 whatever
happens, because a group's advantages sum to 0 and r is near 1: read the reward. `--eval` is a prompts file; its
score is the mean reward over `--samples` continuations a prompt with a fixed seed, in a `grpo-eval` line
(`meanReward`, `sequences`, `meanLength`). **Higher is better there**, so the `eval` line's `loss`, the step's `eval`
and `best eval` are a reward, and `best/` holds the weights with the highest.

**What differs from the paper:** β's default (above); the group size; no reward model of our own (a scorer may be
one); one reward a whole answer, not a reward a step of reasoning; 1e-6 in the advantage's denominator; and the
optimiser, clip and schedule are the trainer's.

Checked on the CPU, on the small hybrid model (`TrainGrpoTests`, `TrainObjectiveCliTests`): the loss against the
formula computed in double from the logits, with ratios from 0.55 to 1.65 and 3 of 14 tokens clipped, without KL
(0.22398840 against 0.22398834) and with β = 0.5 (0.24674870 against 0.24674862); the gradients of both against central
differences (the largest element of five weights within 0.1%); at A = 1, r = 1 and equal lengths, the gradient equals
cross-entropy's; clipped tokens and equal rewards give exactly 0; the scorer's contract, its three kinds of bad answer
and its time-out; and runs paused and resumed, byte-identical to unbroken ones, without KL, with KL 0.04, and after a
scorer's failure at step 4. End to end, 60 steps of 8 prompts, groups of 8, 6 new tokens, reward 1 for a completion
that holds the letter `a` (two of the 40 tokens), over 512 continuations of 16 held-out prompts:

| | mean reward before | after 60 steps | groups without a difference |
|---|---|---|---|
| `--grpo-kl 0`, `--sync-every 1` | 0.086 | 0.750 | 364 of 480 |
| `--grpo-kl 0.1`, `--sync-every 1` | 0.086 | 0.475 | 316 of 480 |
| `--grpo-kl 0`, `--sync-every 3` | 0.086 | 0.779 | 349 of 480 |

One seed each. With the sampler synced every step the largest |log r| was 1.5e-5; synced every third, 6.0, with up to
7.3% of a step's tokens clipped.

**Not verified:** no device run and no real model. The sampler's device path is the one `--teacher` was checked on by
hand, but nothing of `--reward` has run on CUDA, been timed, or improved a real task; the memory of the KL reference
is not measured. The `sh` side of the scorer was not run (the tests ran on Windows). As for DPO, NVFP4-aware weights,
compact optimiser states and the other optimisers are allowed and were not run with it.

### Both: options, resuming and refusals

`--dpo-beta`, `--reward`, `--reward-command`, `--reward-length-penalty`, `--grpo-clip`, `--grpo-kl`, `--samples` and
`--max-new` are fixed when a run starts; `--sync-every` and `--reward-timeout` may change on a resume. A resumed run
computes what an unbroken one does for `--dpo`, and for `--reward` with `--sync-every 1` and a scorer that gives the
same completions the same numbers. With `--sync-every` above 1 it does not: the resumed sampler starts from the
checkpoint's weights, where an unbroken run would still be on its last sync's (as with `--teacher`).

One objective a run, on one node: `--dpo` and `--reward` refuse each other, `--teacher`, `--persona`, `--classify`,
`--tp`, `--dp`, `--stream`, `--nvfp4 native`, `--optimizer sven` and `--train-rows`, by name, in the command line and
again in the trainer (`Trainer.ObjectiveRefusal`).

## Classifying plain data as the run trains

```powershell
amql-cli train containers/qwen3.5-0.8b --data dumps/chats-2026.csv --data dumps/more.jsonl.gz `
    --classify rules/refusals.classify.json --steps 20000 --out runs/refusals [--classify-server http://10.0.0.2:8000] `
    [--classify-model jev-1] [--classify-ahead 4096]
```

With `--classify` the `--data` files are plain data (CSV, TSV, JSON lines, JSON, gzipped or not) and a
classifier or decision model that an AMQL server serves sorts them as the run goes, by a rules file
(docs/classify.md). Rows the rules send to an output marked `"train": true` are rendered (`text`, or
`prompt` and `completion`), tokenised exactly as a JSONL line of `--data` would be (`--eos`, windows of
long text, a long prompt cut at its start) and stored in `<run>/classified/sequences/`; every output is
also written to `<run>/classified/` in blocks, as `amql-cli classify run` writes them. The trainer takes
the sequences in the order they arrive, waiting when it catches up; once every row has been read the
number of sequences is known and later epochs are shuffled as usual. `--classify-ahead` (4096) bounds how
many sequences classification may store past what training has asked for; `--classify-batch` and
`--classify-concurrency` override the rules' rows a request and requests at once. The length is `--steps`:
`--epochs` is refused, as are `--teacher`, `--tp` and `--data-mix`. A row whose completion is longer than
a sequence is counted (`unusable`) and noted, not fatal. The key is `--classify-api-key` or
`AMQL_CLASSIFY_API_KEY`, never written.

`train.log.jsonl` gains `classify` lines every 10 s (`step`, `rowsRead`, `kept`, `dropped`, `failed`,
`unusable`, `sequences`, `rowsPerSecond`, `waitedSeconds`, `finished`) and `classify-note` lines for rows
not trained on. If the classifier stops (50 failed requests in a row, the server gone), the run pauses at
the end of its step with a checkpoint and the reason and exits 1; `--resume` continues once the server is
back (`--classify-server` may name another). A resume replays nothing: training continues from its
checkpoint, classification from its manifest, and every position holds the sequence it held before. How
the store, the manifest and the checkpoint stay in step through a crash is in docs/classify.md, part B.

## Validating a corpus as the run trains

```powershell
amql-cli train containers/qwen3.5-0.8b --data train.jsonl --out runs/topics --steps 400 `
    --validate corpus/a.jsonl --validate corpus/b.csv [--validate-every 100] [--validate-class-field topic] `
    [--validate-classify rules/topics.classify.json] [--validate-fail-above 3.0]
```

`--validate` (repeatable) scores a corpus by class and by file before the first step, every `--validate-every`
steps (by default `--eval-every`) and at the last. It writes `validate` lines to the log, and a report and per-row
scores into `<run>/validation/`. Classes come from a field of each row, or from a classifier that runs once over
the corpus. The rows are frozen when the run starts, so every validation, and a resume, scores the same set. It
picks no weights; `--eval` does that. The same scoring runs on its own as `amql-cli validate`. Both are described
in [corpus-validation.md](corpus-validation.md).

## Pausing and resuming

The state is consistent only between optimiser steps: then the weights, both AdamW moments (Sven has
none) and the position in the data all describe the same step. That is the only place a checkpoint is taken.

- **Ctrl+C** asks for a pause; the run stops at the end of the step and saves. A second Ctrl+C stops at
  once without saving.
- **A file named `PAUSE`** in the run directory does the same (useful from another machine or a script).
- **`--max-minutes`** (the CLI's global time limit) pauses and saves instead of killing a training run.

A pause asked for in the middle of a step finishes the step when that takes at most `--pause-grace`
seconds (30). Otherwise the partial step's gradients are dropped (none of it was applied) and the run
stops at the last finished step, so no work of more than one step is lost and none is half-applied.

Checkpoints are also taken every `--save-every` steps (100) and at least every `--save-minutes` (30).
Each is written into `checkpoints/step-N.partial/`, renamed when complete, and only then pointed at by
`latest.json`: a crash or power cut while saving leaves the previous checkpoint as the latest.
`--keep` (2) checkpoints are kept, plus `best/`.

```powershell
amql-cli train containers/qwen3.5-0.8b --out runs/docs --resume
amql-cli train status runs/docs
amql-cli train export runs/docs --best --bake containers/qwen3.5-0.8b-docs
amql-cli train export runs/docs --best --in-place
```

A checkpoint holds `weights.safetensors` (the trained weights, f32), `optimizer.safetensors` (both
AdamW moments; not written under Sven, which keeps none; under SOAP-Muon also each matrix weight's GG
and Q; under Rowan one moment a weight, a second for the AdamW-stepped ones, and each matrix weight's
r and h) and `state.json` (the step, the epoch and position in the data, the options, the loss history).
The data order is a function of the seed and the epoch alone, so a resumed run continues on exactly
the sequences the unbroken run would have seen; the tests check that a run paused and resumed ends
with the same weights as one that was not. On resume `--steps`, the learning-rate settings and the
housekeeping options may change; the batch, accumulation, sequence length, seed and the selection of
weights may not (they would change which data each step sees). A changed data file is refused
unless `--force`.
A changed tokenizer is refused: `run.json` records the hash of the `tokenizer.json` the run started with.

## Across nodes

A model too large for one device trains across several, in one machine or many: each node holds a
share of every layer's attention (by KV-head groups) and FFN (by 32-row units), or whole operators
that do not divide, with their gradients and AdamW moments ([tensor-parallel.md](tensor-parallel.md)).

```powershell
amql-cli train containers/qwen3.5-0.8b --data train.jsonl --out runs/tp --steps 200 --tp-local 0,cpu
amql-cli tp-worker --listen 0.0.0.0:7400 --cluster-key K --train-device cuda   # on another machine
amql-cli train containers/qwen3.5-0.8b --data train.jsonl --out runs/tp --steps 200 --tp host:7400 --tp-key K
```

`--tp-local` starts a worker per entry (a device ordinal, or `cpu` for the managed backend);
`--tp-capacity GB,…` gives each node's share (the coordinator first), `--tp-plan` prints the plan
and stops. Recomputation, accumulation, `--freeze`/`--train-only`, evaluation, pausing and resuming
work as on one node; a resume needs the same nodes and capacities (the checkpoint records the shard
plan), and a checkpoint is the same files one node writes. A node lost mid-run stops the run; it
resumes from the last checkpoint. Plans that run by visit and multi-stream residuals are refused;
`train check <container> --tp-local …` prints what divides and compares the gradients across the
nodes with one node's. The reviewer's guide, with what is and is not verified, is
[tensor-parallel-training-review.md](tensor-parallel-training-review.md).

## Data-parallel

A model that fits on one node trains faster on several by splitting each step's data across them. The
node that runs `amql-cli train` is the head: it holds the base weights, the optimiser and its state, the
checkpoints and the data; every worker (a `tp-worker`, the same handshake, key and transport as
tensor-parallel) holds a whole replica of the model.

```powershell
amql-cli train containers/qwen3.5-0.8b --data train.jsonl --out runs/dp --steps 200 --batch 2 --accumulate 4 --dp-local 0,cpu
amql-cli tp-worker --listen 0.0.0.0:7400 --cluster-key K --train-device cuda   # on another machine
amql-cli train containers/qwen3.5-0.8b --data train.jsonl --out runs/dp --steps 200 --dp host:7400 --dp-key K --dp-capacity 1,3
```

**Allocation.** A step is `--batch × --accumulate` sequences, taken from the data as on one node. They
are split in order across the replicas by `--dp-capacity w0,w1,…` (the head first; equal by default; a 0
leaves the head only collating), by largest remainder with ties to the lower replica, so the split is
fixed by the data, the seed and the capacities. Each replica runs its share as micro-batches of at most
`--batch`. With `--dp-data local --dp-shard <file> …` (one file a worker, in order) each worker reads its
own pre-sharded file in its own shuffle (seeded from `--seed` and its position) and takes its share of
each step from it; the head trains its share from `--data` and only collates. The workers' positions are
saved in the checkpoint's `state.json`. `--dp-plan` prints the split and what crosses the wire a step,
and stops (it reads the model on the CPU to count the trained weights; no worker is started).

**`--dp-sync step` (the default).** Every replica computes its share's gradients at the weight of a target
of the *whole* step (1 / the step's learned targets), the head adds the workers' gradients into its own,
weight by weight in node order, and takes one optimiser step (AdamW, Rowan or SOAP-Muon; `--optimizer
sgd` too), clipping, decay, `--train-rows` and NVFP4 rounding as on one node; the new weights (masters
for NVFP4-aware weights, which each replica rounds the head's way) go back to every worker. The result is
one node's step with the gradient's sums in another order. Optimiser state lives on the head only, and
a checkpoint is exactly one node's: a step-mode run with the head's data resumes on any set of replicas
or on one node alone. With `--dp-data local` the checkpoint holds each worker's position, so it resumes
on the same number of workers (given the same `--dp-shard` files, in order), or on one node alone.
Nothing of the replicas is kept across a resume but the sync mode: `--dp`/`--dp-local`, `--dp-capacity`,
`--dp-wire`, `--dp-data` and `--dp-shard` are taken from the resuming command (capacities back to equal
and the wire to f32 unless given again).
Sven is refused here: its conditions are its micro-batches, held whole on one node, not a summed gradient.

**`--dp-sync every:K` (local SGD).** Each replica takes K steps from the base on its own share with its own
optimiser state (each worker's starts empty and is checkpointed beside the head's as
`replica-N.optimizer.safetensors`); then the head moves the base by the replicas' deltas, weighted by the
targets each trained in the round: the outer gradient is g = −Σ w_r(replica_r − base), and
`--dp-outer avg` applies base −= lr·g (lr 1 is plain averaging), `--dp-outer nesterov` applies SGD with
Nesterov momentum (u ← μu + g, base −= lr(g + μu); momentum in `dp-outer.safetensors`), defaulting to
DiLoCo's lr 0.7 and μ 0.9 (Douillard et al., [DiLoCo: Distributed Low-Communication Training of Language
Models](https://arxiv.org/abs/2311.08105), 2023). Every replica then starts the next round from the new
base. A replica that trained no targets in the round has weight 0 and is not asked for its delta; an outer
gradient with any non-finite value is not applied (the base and momentum stay as they were, and a `skip`
line names the weight), as step mode skips a non-finite step. The outer gradient is held as f32 beside
the base until it is checked, so the head keeps two f32 copies of the trained weights besides the model
(three with Nesterov's momentum). NVFP4-aware weights: the base is the master as rounding clamps it to
its blocks' range, on the head and on every worker, so a delta carries no clamp correction. One message a round instead of one a step. Each replica clips its own gradient, and its loss is the
mean over its own targets; the step record's loss and norm are the target-weighted means across replicas,
and the `dp` line is one a round. Checkpoints, evaluations, pauses and the time limit fall at round ends
(a pause asked for mid-round waits for the round). Sven is allowed (each replica runs it on its own
share); a classified stream, `--train-rows` and own-data runs with `--classify` are refused. A resume needs
the same number of workers, K and outer optimiser.

**On the wire.** Gradients (step mode) and deltas (local SGD) go f32, or bf16 with `--dp-wire bf16`
(round to nearest even); weights always go f32. A worker's sequences go in as many messages as they need. Everything moves a weight at a time (a large one in
ranges of one message): the head sums a weight as soon as every replica has sent it and sends weights
back one by one, so the transport carries one weight's worth at a time and a later streamed head can step
each unit on its own. Each step logs a `dp` line in `train.log.jsonl`: per replica its sequences, targets,
seconds, and bytes each way; the compute, gather and broadcast seconds (local SGD: outer and broadcast).

**Where a worker's weights come from.** Behind `IReplicaWeightSource` (`ReplicaWorker.cs`). Today
(`ContainerReplicaWeights`) each worker opens its own copy of the container (the handshake checks it is
the head's: identity, graph, build), loads the whole model, frozen weights included, and then the head
sends every trained weight (4 bytes each), so that a resumed run's or a started patch's weights are the
head's. So the startup cost today is one whole model load per worker from its own disk, plus the
trained weights once over the wire. A worker without a container copy, fed the weights by the head, fits
behind the same interface and is not built.

**Refused, by name:** `--dp` with `--tp` (one or the other), with `--teacher` (sampling and grading, most of
its step, run on the head) and with `--patch` (every worker would need the file). A worker lost mid-run
stops the run; it resumes from the last checkpoint (as above: step mode with the head's data on any
replicas or one node; own-data runs and local SGD on the same number of workers).

**Verified** (`TrainDataParallelTests`, `TrainDataParallelCliTests`: replicas over loopback TCP, CPU
workers in the test process or the CLI's own `tp-worker` host; four steps with clipping, decay, warm-up
and evaluation, against one node's run of the same data, seed and batch):

| | replicas, capacities | losses, worst relative difference | weights, worst difference / largest |
|---|---|---|---|
| qwen3 AdamW | 2, equal | 0 | 2.4e-9 |
| qwen3 AdamW | 3, 1:2:1 | 4.9e-8 | 8.2e-7 |
| qwen3 AdamW, a CUDA worker and a CPU worker | 3, equal | 9.3e-8 | 1.8e-5 |
| qwen3 Rowan | 2, equal / 3, 1:2:1 | 3.1e-9 / 5.1e-8 | 4.4e-8 / 1.5e-7 |
| qwen3 SOAP-Muon | 2, equal | 3.4e-8 | 1.2e-7 |
| qwen3 SGD | 3, equal | 0 | 0 |
| qwen3.5 gated delta rule, AdamW, the head only collating | 3, 0:1:1 | 2.3e-7 | 2.7e-6 |
| mixtral (routed experts), AdamW | 2, equal | 0 | 0 |
| qwen3 NVFP4-aware AdamW | 2, equal | 0 | (the worker's codes equal the head's, bit for bit) |
| qwen-lm-tiny through `amql-cli train --dp` | 2, equal | under 1e-5 (printed equal to 6 places) | |

The bounds asserted are 1e-5 on losses and 1e-4 of a weight's largest value (1e-3 for SOAP-Muon and the
CUDA worker). Why not exact: one node sums a step's micro-batches inside its backward kernels, the head
adds the replicas' gradients on the host, so the same terms are summed in another order, and AdamW's
division by √v̂ turns a rounding difference in a near-zero gradient into a visible fraction of a learning
rate (the tensor-parallel review reasons the same way). Where each replica's share is exactly one
micro-batch and the sum has two terms, the result can be exact (the 0 rows). After every step each
worker holds the head's weights bit for bit (checked). Also verified: `--dp-wire bf16` stays within
1.3e-4 of the f32 losses; a step-mode run paused and resumed on new replicas is bit-identical to an
unbroken one, and its checkpoint resumes on one node and on three replicas within the bounds above
(and through the CLI on one node); local SGD with K = 1, `avg` at lr 1 and SGD (clipping off) equals
step-mode SGD (losses 2.2e-8, weights 3.0e-7: the deltas pass through f32); a local-SGD run (Nesterov,
three replicas 1:2:1) paused and resumed is bit-identical to an unbroken one, and a resume with fewer
workers is refused, and the same holds with NVFP4-aware weights; with the inner rate at 0 no replica
moves, the Nesterov momentum only decays (bit for bit) and the base is a fixed point of rounding; Nesterov
with K = 1 and SGD inside matches a reference worked out step by step from one node's SGD steps (2.1e-7
over two rounds); a share larger than a message (8 KB messages) goes in pieces; with the head on CUDA and
a CPU worker, NVFP4-aware codes agree bit for bit; own-data workers train and resume bit-identically; a worker killed mid-run stops the
run with the failure named and one node resumes its last checkpoint. On the small model's own data, 24
steps took the loss from 6.08 to 0.25 in step mode, 0.64 under every:4 avg and 0.48 under every:4
Nesterov (0.7, 0.9). Single-node training is unchanged: the identity fixtures (AdamW from 2ee3fab; Rowan,
SOAP-Muon, Sven and NVFP4-aware AdamW pinned at 981347f) pass bit for bit.

**Measured by hand** (2026-12-21, one machine): Qwen 3.5 0.8B, the head on the RTX 5090 and one
`--dp-local cpu` worker (4 threads), `--train-only 23` (18.4M of 752M weights trained, 11 tensors),
`--batch 1 --accumulate 2 --seq-len 64`, two steps. The worker joined and loaded its replica from its own
copy of the container in 2.1 s (warm disk cache), weights sent included. Per step 146.8 MB moved (73 MB of
gradients in, 73 MB of weights out, f32), gathered in 0.16-0.18 s and sent back in 0.10-0.12 s over
loopback TCP (about 0.45 GB/s each way, one weight at a time). The step took 133 s, all of it the CPU
worker's forward and backward of one 64-token sequence through the whole model: a managed-CPU replica is
far too slow to help a GPU head, and capacities cannot fix a ratio like that (the head would have to take
nearly every sequence). This shows the mechanics on a real model, not a speed-up.

**Not verified:** no run across two real machines or two GPUs (every test is loopback in one machine,
and the GPU was shared, so no two-GPU run); a speed-up on any real model; local SGD's quality on a real
model and data; bf16's effect on a long run; RDMA links; Studio has no data-parallel controls yet.

## What runs together

| | resident | `--stream` | `--dp` step mode | `--dp` + `--stream` | `--dp-sync every:K` |
|---|---|---|---|---|---|
| f32 weights, AdamW/Rowan | yes | yes | yes | yes (AdamW tested) | yes |
| NVFP4-aware masters | yes | yes | yes | yes (not tested streamed + dp) | yes |
| `--optimizer-state bf16\|8bit` | yes | yes (AdamW; Rowan under bf16) | yes | yes | refused |
| `--nvfp4 native` (+ residual, compact state) | yes | yes (AdamW) | yes | yes | refused |
| `--tp` | yes | refused | refused | refused | refused |
| `--precision bf16` | NVIDIA, AdamW with f32 moments | refused | refused | refused | refused |
| `--persona` (all modes) | yes (NVFP4-aware tested; `--nvfp4 native` refused) | refused | refused | refused | refused |
| `--dpo`, `--reward` | yes (f32 AdamW tested; `--nvfp4 native` refused) | refused | refused | refused | refused |

`--persona` is also refused with `--tp`, `--classify`, `--teacher` and `--optimizer sven`; see docs/persona-vectors.md, "The trainer side".

*Native and compact, data-parallel (step mode).* A replica holds the codes its forward pass decodes and
the gradients of the units its share reaches, and keeps no residual or moments; it reports the units it
reached. The head sums, per unit, its own gradient (zeros where its share did not reach the unit) and
each reaching worker's in node order, steps every unit some share reached with one node's stochastic
rounding keys, and sends the stepped units' codes back. Refused under local SGD: each replica would keep
its own packed moments and residual, and the outer step needs an f32 base of every native weight on the
head; neither is built.

```powershell
amql-cli train containers/qwen3.5-4b-nvfp4 --data train.jsonl --out runs/s --nvfp4 native --optimizer-state 8bit --stream --stream-vram 4 --stream-ram 16 --dp host:7400 --dp-key K
```

*Streamed, data-parallel (step mode).* The head and every replica stream. A replica sizes its device and
host budgets on its own machine as a node sizes its own stream, unless the head's command gives
`--stream-vram`/`--stream-ram` (then those, on every replica); it spills to a directory of its own under
`%TEMP%/amql-dp-stream`, bounded by the free space there less a reserve (a tenth, at least 4 GiB), removed
when the replica ends; one a crashed replica left (its process gone) is removed when the next replica
starts. The head streams from its own store: a head with `--stream-head` is refused by the run itself, not
only the command line. A weight of more values than one array holds (2^31) is refused by name. A replica computes its share's
gradients through its stream and keeps them; with the data-parallel head every unit's gradient is taken
after the share's backward (no fused step), when the head knows which weights any share reached. The head
then adds, weight by weight, the gradients of the replicas whose shares reached it (node order), steps
every weight any share reached, catches up every lagging unit (a replica may read it next step), and sends
each weight it changed to every replica once (f32 exact: masters, values or codes). The replicas read what
the container still holds from their own copies (lazily, as a stream reads) and never write the head's
store; only the head checkpoints. A checkpoint is the head's streamed one, so a run resumes on new replicas
(the head sends every weight its store changed first) or on one node, streamed. A replica lost mid-step
stops the run before any unit is stepped; one lost while the changed weights go out stops it after the
head's step, and the last checkpoint resumes either way.

*Tolerances.* The data-parallel runs equal one node's resident run within 1e-5 relative loss and 1e-4 of
each weight's largest value (the gradient's sums are in another order: the bounds `TrainDataParallelTests`
uses); native codes bit-identical, except one case (`TrainDataParallelNativeTests`: BF16 residual with BF16
moments on three replicas, 1e-3 loss and 1e-3 of the code bytes, where BF16 moments turn a sum-order
difference into a different code); the packed-expert native case is checked for two steps (a looped routed
model turns sum-order differences into other expert choices from step 3, also with dense f32 weights). The
streamed runs (one node) equal resident bit for bit on the CPU; a pause and resume of a streamed
data-parallel run equals the unbroken run bit for bit. Streamed data-parallel native codes are held to one
node's exactly as well (0 code bytes differing, every case). The native expert cases assert that some unit was
reached by a worker's share and not the head's (stepped all the same), resident and streamed; the streamed
cases assert the replicas' own disk tier was used.

*Bytes.* At the start a resident head sends every trained weight (f32) to every replica, and again after
every step; a streamed head sends nothing at a fresh start (the replicas read their containers) and after a
step only what changed. In `TrainStreamDataParallelTests` (four steps): native `qwen3_moe` on two replicas
1.1 MB against 6.4 MB; with f32 experts 5.1 MB against 6.4 MB (every expert moves every step under AdamW,
so every one is caught up and sent). A replica's model is shells until read, so it starts without reading
or widening a weight.

*Measured, native streamed* (2026-12-21, RTX 5090, `--gpu-memory 12`, Qwen 3.5 4B NVFP4, MLPs of the last
eight layers, 566M values, `--nvfp4 native --optimizer-state 8bit`, no residual, `--batch 2 --accumulate
2 --seq-len 512`, the default clip, 8 steps; the streamed runs' losses equal the resident run's to the four
decimals printed at every step, 3.3345 at step 1, 3.5576 at step 8):

| | a step (median) | GPU above the desktop, peak | moved a step |
|---|---|---|---|
| resident | 1.70 s | 10.4 GB | |
| `--stream --stream-vram 4 --stream-ram 16` | 2.6 s | 9.4 GB | 16.5 GB in, 5.5 GB out of the device; no disk |
| `--stream --stream-vram 2 --stream-ram 3` | 16 s | 10.7 GB | 24.9 GB in, 6.2 GB out; disk 0.8 GB read, 0.7 GB written; 17 GB re-read from the container |

The store held the 70.8M-value layers' codes and 8-bit moments (0.14 GB a layer, against 0.57 GB with f32
moments). The GPU peak is not the stream's (2.4 GB of parts at most with `--stream-vram 2`): it is the
activations of a 4B model at 512 tokens and the pool `--gpu-memory` caps, so streaming this model saves
little device memory at this size; the frozen 2.5 GB f32 embedding (the tied head, widened: it is read by
rows) is what is re-read from the container in the 2 GB case. Not measured: streamed data-parallel on a GPU
(the replicas were CPU, in-process, over localhost TCP).

**Not verified:** no run across two machines (all data-parallel tests are loopback TCP in one process);
streamed data-parallel on CUDA; NVFP4-aware masters and Rowan under streamed data-parallel (they take the
same path, untested); a replica without a copy of the container (each still opens its own and reads what
the head never changed from it; serving those parts from the head is not built).

## Streaming

A model whose weights, gradients and optimiser state do not fit the device (or the machine) trains with
`--stream`: every trainable unit (a layer's dense weights, each routed expert on its own, the embedding,
the final norm, the head) lives in the cheapest tier with room (the container for weights never changed,
a disk store, host RAM, the device) and is read in when the walk needs it. The arithmetic is the resident
trainer's, kernel for kernel, so a streamed run computes the same weights.

```powershell
amql-cli train containers/qwen3.5-0.8b --data train.jsonl --out runs/s --steps 200 --stream --stream-vram 4 --stream-ram 16
amql-cli train containers/qwen3.5-0.8b --data train.jsonl --out runs/s --steps 200 --stream-plan   # units, tiers, bytes a step; stops
amql-cli train containers/qwen3.5-0.8b --data train.jsonl --out runs/s --stream --stream-disk D:\stream 200   # the store's directory and GB
```

| Option | Default | |
|---|---|---|
| `--stream` | off | stream the weights, gradients and optimiser state |
| `--stream-vram GB` | half of `--gpu-memory`, else 8 | parts the device may hold at once (activations are extra) |
| `--stream-ram GB` | a third of free RAM, at most 64 | host copies (pinned on a GPU) |
| `--stream-disk DIR [GB]` | `<out>/stream`, nine tenths of the drive's free space | the disk store: the run's canonical copy of every part it changed |
| `--stream-plan` | | print the plan and stop |
| `--stream-no-fuse` | | step every unit in a second pass, even without a clip |
| `--stream-head HOST:PORT` | | a worker of a head's store (below) |

**How a step goes.** The model's weights are storage-less until a scope reads them: the embedding, a layer's
forward pass, its recomputed backward pass (weights and gradients), a micro-batch's final norm and head.
When the device budget is full, the part whose next use in the walk (forward up the layers, backward down)
is furthest away goes first, its contents copied down only when no lower tier holds them; the next two layers'
dense units are read into host RAM in the background. A routed expert is read only when the router chose it.
With no clip (`--clip 0`) each unit is stepped in the last micro-batch's backward pass, as soon as its
gradient is whole (the step is fused); with the clip the global norm is needed first, so the units are
stepped in a second pass, the norm summed in the resident order. An expert no token chose in a step is not
read or stepped: the steps it missed are logged and replayed with a zero gradient (the resident trainer
steps it with a zero gradient every step; AdamW and Rowan keep moving such a weight) before it is next read or
checkpointed, so its values are the resident run's. A step whose loss is not finite is skipped as resident
training skips it; a gradient that is not finite after a fused step has already moved some units stops the
run at its last checkpoint (it cannot be undone).

**Checkpoints are the store.** A checkpoint writes no weight or optimiser file: `stream.json` names, for
every part, the store file holding it at that step (or that the container still holds it, or that it is
zero) with a 64-bit checksum. A file a checkpoint names is never written again (a later change goes to a
new file) and is deleted once no kept checkpoint names it, so the disk holds one copy of the trained parts
plus what changed since the oldest checkpoint kept. A resume deletes the files written after its checkpoint.
`train export` reads the store a weight at a time. A streamed run resumes only streamed, a resident one only
resident (each refuses the other's checkpoint).

**Native NVFP4 and compact state.** With `--nvfp4 native` a native weight's parts are its codes (the
weight part, read from the container until first stepped), its block scales (always the container's),
its gradient, its two moments in the run's `--optimizer-state` form and its residual (`--nvfp4-residual`):
0.5625 bytes a value of weights against 4, and 2, 4 or 8 bytes a value of moments. Each unit is stepped
by the same pure native step as resident (keys from the seed, the step and the weight), only when a
backward reached it: a native unit takes no catch-up (resident gives an unreached unit no step either).
`--optimizer-state bf16|8bit` on f32 weights packs their moments as resident does (a weight under 4096
values, the tables read by rows and the head keep f32). A streamed checkpoint records the form (state
format, native and its residual) and a resume in another form is refused; `train export` decodes the
codes under the container's scales. Native NVFP4 streams with AdamW only; a compact state streams with
AdamW (f32, BF16 or 8-bit) and Rowan (BF16).

**Refused:** `--tp`, `--teacher`, Sven and SOAP-Muon (AdamW and Rowan only), `--train-rows`,
`--no-recompute`, models that run by visit, Rowan with `--nvfp4 native` or 8-bit moments, `--dp-sync every:K`
(data-parallel in step mode runs: "What runs together"). Packed expert stacks stay one weight of their layer's unit.

### Across machines: the head streams to the workers

```powershell
amql-cli train serve-stream containers/qwen3.5-0.8b --out runs/head --listen 7410 --tp-key K --freeze embedding
amql-cli train containers/qwen3.5-0.8b --data train.jsonl --out runs/w --stream --stream-head head:7410 --tp-key K --freeze embedding
```

The head (`train serve-stream`, the same `--optimizer`, `--freeze`, `--train-only` as the workers) holds the
one canonical copy: the container plus its store, and the run's checkpoints (`train export runs/head`). A
worker reads every part from the head over an Amql.Cluster link (RDMA where both ends have it, TCP otherwise,
[cluster.md](cluster.md)), checksummed, authenticated with the cluster key, keeps the hot units in host RAM
within `--stream-ram`, and writes each changed part back when it leaves its RAM and at every checkpoint;
gradients mid-step stay on the worker (RAM, or `--stream-disk` as a spill directory). The worker reads no
weight from its own container (the test checks it reads none); today it still opens one for the plan and
shapes (a container holding only the index and segment headers is not built yet).

A head's store belongs to one run and one worker at a time. The worker names its run with an id it keeps in
`<out>/stream-run.json` (new for a fresh run, read back on `--resume`). The head takes a fresh run only when its
store is fresh (`train serve-stream --reset` empties it). It takes a resumed run only if the store holds that
run. A second worker is refused while the first holds the store. Its pruning of old checkpoints deletes only
the ones its run wrote. Head checkpoints are written to `NAME.partial` and renamed into place (`latest.json`
through a temporary file); a torn one is removed and reported when the head starts. The handshake proves the
cluster key both ways (the worker checks the head too). Every later message carries an HMAC-SHA256 under a
session key, over a per-direction sequence number, so a message altered, replayed or reordered is refused. A
message before the handshake may be at most 4 KiB.

### Data-parallel replicas

`--stream` with `--dp`/`--dp-local` (step mode): the head and every replica stream; see "What runs together".

### Verified

`TrainStreamTests` (CPU unless named): streamed equals resident bit for bit (every loss, gradient norm and
weight) on `qwen-lm-tiny`, `qwen3_moe`, `mixtral`, `qwen4_exp-tiny` (hyper-connections, n-gram table,
block-sparse attention) and `qwen4_exp-nvfp4-tiny` (NVFP4-aware masters), AdamW and Rowan, `--accumulate` 1
and 2, fused and clipped, with budgets (64 KiB device, 32 KiB host) that push every part through the disk
store; unchosen experts caught up exactly (one 3-token sequence a step); a run paused, resumed from an
earlier checkpoint (later files dropped) and ended equal to an unbroken one, its checkpoint exporting the
resident patch; a worker streaming from a head over localhost TCP equal to resident, reading nothing from its
container, the head's checkpoint exporting the resident patch, a wrong key refused. On CUDA the resident run
does not repeat itself bit for bit (atomic gradient sums), so the CUDA test asks the streamed run to sit
within two resident runs' spread (`qwen2_moe`, `qwen3_moe`, `mixtral`): it did, relative weight differences
around 1e-5 against 5e-6 to 9e-6 between resident runs.

`TrainStreamNativeTests` (the small hybrid model and `qwen3_moe`, quantised to NVFP4): streamed native and
compact-state runs equal resident bit for bit on the CPU (every loss, gradient norm, code and f32 weight)
for each residual (none, E4M3, BF16) and state format (f32, BF16, 8-bit), with and without a clip, one
micro-batch and two, through every tier; unchosen experts (native: no step; compact dense: caught up) equal
resident; a run paused and resumed from an earlier checkpoint ends on the resident bytes and exports the
resident patch; a worker streaming from a head equals resident, reading nothing from its container; a
resume in another form is refused. On CUDA the streamed run sits within three resident runs' spread
(relative loss under 1e-7, 2-4% of weight bytes differing, as between resident runs: stochastic rounding
turns a gradient a rounding apart into a different draw at a code boundary). One configuration is not in
the CUDA test: the hybrid model with an E4M3 residual, 8-bit moments and two micro-batches, where CUDA runs
(resident about one in ten, streamed about half) land on one of two trajectories 1.35e-3 apart in loss by
step 4; the CPU's exact run, streamed and resident alike, is on the second.

Measured 2026-12-21, RTX 5090 (`--gpu-memory 16`), Qwen 3.5 0.8B, embedding frozen (498M weights trained),
`--batch 2 --accumulate 4 --seq-len 512`, the default clip (so the two-pass step), 8 steps; every run's
losses equal the resident run's to the four decimals printed (3.5670 at step 1, 3.2569 at step 8):

| | a step | GPU above the desktop, peak | host copies, peak | moved a step |
|---|---|---|---|---|
| resident | 1.05 s | 11.9 GB | | |
| `--stream-vram 12` (all fits) | 1.07 s | 11.9 GB | 1.0 GB | nothing |
| `--stream-vram 4 --stream-ram 16` | 2.2 s | 8.5 GB | 6.3 GB | 21 GB in, 9 GB out of the device; no disk |
| `--stream-vram 2 --stream-ram 3` | 18 s | 6.4 GB | 3.0 GB | 28 GB in, 17 GB out; disk 10.6 GB read, 6.6 GB written; 7.6 GB re-read from the container |

The device figure includes the backend's pool of freed blocks (given back when an allocation fails) and the
activations; the store held 5.6 GB. Two things set the cost: every micro-batch reads the weights twice
(forward, recomputed backward) and moves its running gradient sums in and out, so traffic grows with
`--accumulate`; and the copies are synchronous with the kernels (the backend's uploads are blocking
`cudaMemcpy`; a copy stream with events would overlap them). In the 2 GB case the frozen 1 GB embedding (the
tied head) is evicted and re-read from the container several times a step. By hand on localhost: head on the
CPU, worker on the 5090 (`--stream-vram 2 --stream-ram 3 --seq-len 256 --accumulate 2`), 56 s a step: the
protocol asks for one part at a time and copies through managed arrays.

### A Qwen 4 35B-A3B-sized model (computed, not run)

From the segment headers of `containers/Qwen4-35B-A3B-nvfp4-gptq` (shapes only): 40 layers, 256 routed
experts a layer of 3.15M weights each (gate, up, down 2048×512: 32.2B in all), 45.9M dense weights a layer
(1.8B), embedding and head 0.51B each, and hashed n-gram tables of 20.5B. This trainer keeps f32 masters and
AdamW's two moments (16 B a weight with its gradient):

| | weights | f32 master | AdamW state | gradient |
|---|---|---|---|---|
| routed experts | 32.2B | 129 GB | 258 GB | while touched |
| dense layers | 1.8B | 7.3 GB | 14.7 GB | |
| embedding + head | 1.0B | 4.1 GB | 8.1 GB | |
| n-gram tables (freeze them) | 20.5B | 82 GB | 164 GB | |

With the n-gram tables frozen the store holds about 420 GB (masters and state), on NVMe. One layer computing
holds its dense unit and the experts its tokens chose, with their gradients: at most 6.8 GB (all 256), well
inside a 5090 or a GB10. Every expert used in a step is read for the forward pass and again for the backward
and has its state read and written for the step: with all experts touched, about 560 GB in and 420 GB out of
the lower tiers a step (with `--accumulate 1`), roughly two minutes a step at 7 GB/s of NVMe, most of it the
optimiser state. Fewer tokens a step touch fewer experts, and an untouched expert costs nothing until it is
next chosen (its missed steps are replayed then, in one read and one write). Two GB10 nodes (128 GB each)
could hold most of the 140 GB of masters in RAM between them; the state is what does not fit anywhere but disk.

The same model trained natively (`--nvfp4 native --optimizer-state 8bit`, no residual), from the same headers:
the 32.2B expert values are 18.1 GB of codes and scales (0.5625 B a value) and 65.4 GB of 8-bit moments
(2.03 B a value: a byte a moment and an f32 absmax per 256); the 1.28B NVFP4 dense values 0.72 GB and 2.6 GB;
the 0.52B BF16 dense values (attention norms, gates and the like, trained in f32) 2.1 GB and 1.1 GB; embedding
and head (tables read by rows and the head keep f32 moments) 4.1 GB and 8.1 GB, or nothing when frozen. With
the n-gram tables frozen the store holds about 102 GB (90 GB with embedding and head frozen too), against
about 420 GB above; an E4M3 residual adds 32 GB, a BF16 one 64 GB. With every expert touched (`--accumulate 1`)
a step reads the codes twice (36 GB) and the moments once (65 GB) and writes the moments and codes (83 GB):
about 185 GB of the lower tiers a step, under half a minute at 7 GB/s, against two minutes above. A layer's
experts at once are 0.45 GB of codes and 3.2 GB of f32 gradients. Computed from the shapes, not run.

### Not verified, not built

No run on two machines (the network tier ran over localhost TCP only; RDMA untested). No skeleton container
for workers. Copies are not overlapped with compute (no copy stream); the host-RAM prefetch runs in a
thread. The embedding and head are whole units (not split by row ranges). Gradient spill is f32 (BF16 would
break bit-identity).

## In AMQL Studio

The desktop app has a **Train** page (and the text UI the same page, Alt+4) that runs these commands for
you: pick the model, the data file and an optional held-out file, press **Start training**, and watch the
step, both losses, the speed and the time remaining, with a chart of the losses. **Pause** writes the
`PAUSE` file, **Resume** runs `--resume`, and **Check model** runs `train check`. **When it finishes** chooses
what becomes of the weights: the model trained is updated (the default), a new model is made in a folder
(`--bake`), or only the patch is kept (`--patch-only`). For a run that has stopped, **Update the trained model**
runs `train export <run> [--best] --in-place`, and **Make a new model** runs `train export <run> [--best] --bake
<folder>` and adds the result to the model list. Its settings start
at the defaults given here, and it shows the command line it runs. A run started in a terminal with `--out`
inside the app's runs folder appears in its list of runs and can be followed, paused and resumed from there,
because the app reads `train.log.jsonl` rather than the process. Several data files can be listed (each
becomes a `--data`, in order; **Mix the files** adds `--data-mix`). **Run on** is this computer unless a
remote server is chosen: then the server runs `amql-cli train` (`/amql/training`, see
[remote-training.md](remote-training.md)), optionally across its GPUs (`--tp-local`) and cluster partners
(`--tp`), and the app mirrors the run's log into its runs folder and fetches the results (latest checkpoint,
best weights; not the moments) so the export runs locally. See
[AMQL Studio ▸ Train](amql-studio.md#train). **On-policy distillation (teacher)** names a teacher container
(`--teacher`, above) with the continuations per prompt, new tokens and sync interval; the data files are then
prompts, and the progress line shows the latest rollout's reverse KL. It is for runs on this computer: a server
does not take a teacher yet. The page trains an existing model: it has no "from scratch" form yet — `--new`
(above) runs from the terminal until its page is built.

## Checking a model

```powershell
amql-cli train check containers/qwen3.5-0.8b "The quick brown fox"
```

compares the training model's logits with the inference runtime's on the same tokens, then compares
the gradient of a dozen weights of different kinds with central differences of the loss.

## Measured

2026-12-01, RTX 5090, Qwen 3.5 0.8B (its 24 layers: 18 gated delta-rule, 6 gated softmax attention).

**The training model against the runtime** (`train check`, 19 tokens of English, CUDA): the largest
logit difference from the inference runtime was 3.8e-5 on logits up to 20, with the top token the same
at all 19 positions. All 13 gradient probes (the embedding, MLP gate and up, the delta rule's output
projection, A_log, dt_bias, conv and gated norm, the attention q/k norms and o/v projections, spread over
the stack) agreed with central differences within 5%, most within 0.2%.

**A full-parameter run.** All 752 million weights, trained on 44 of this repository's docs
(200,279 tokens in 415 windows of 512) and evaluated on two docs held out (`kv-cache.md`, `server.md`):
`--steps 60 --lr 1e-5 --warmup 5 --batch 4 --accumulate 2`, cosine to 1e-6.

| Step | Training loss | Held-out loss |
|---|---|---|
| 0 | — | 3.735 |
| 1 | 3.824 | |
| 20 | 2.827 | 3.132 |
| 40 | 2.626 | 3.028 |
| 60 | 2.350 | 3.000 |

Each step (4,096 tokens) took 3.2 s (1.33 s since, see below), about 1,250 tokens a second, in f32 with layer recomputation, using
25.7 GB of the GPU. A checkpoint (3 GB of weights, 6 GB of moments) took 7 to 11 s to write. Asked
to continue `An AMQL container stores`, the base model repeats "stores data in a database"; with the
patch it writes in the docs' own manner about what a container holds and `config.json` (the style
learned, not necessarily the facts).

**Pausing.** The same run was paused with a `PAUSE` file at step 27 and resumed with `--resume`.
It ended identical to an unbroken run of the same settings: all 60 step losses the same to the
four places printed, and the same held-out loss. Running it twice from the start also gave identical
losses.

One defect was found and fixed by this run: renaming a freshly written 3 GB checkpoint directory was
refused by Windows (a scanner holding the new file) and stopped the run; checkpoint renames and
deletes are now retried for about half a minute.

**Where the time goes** (`--profile`, which synchronises the device after every kernel and prints
each kernel's share). The run above spent 64% of each step in the delta rule (47% backward, 17%
forward) and 12% in matrix products. The delta-rule kernels were then rewritten: one pass over the
state per token instead of two, single-precision sums in four chains instead of one double-precision
chain, and the per-key sums over columns shared between the lanes instead of made by one. Same
settings, same ten steps, losses identical to the four places printed:

| | Step | Tokens a second | Delta rule forward | Delta rule backward | Products |
|---|---|---|---|---|---|
| Before | 3.3 s | 1,230 | 9.3 ms a call | 51 ms a call | 0.46 s a step |
| After | 1.33 s | 3,040 | 1.1 ms | 12 ms | 0.45 s |
| After, `--tf32` | 1.2 s | 3,400 | 1.1 ms | 12 ms | 0.31 s |
| Keys split over 8 warps | 1.05 s | 3,900 | 0.9 ms | 4.3 ms | 0.46 s |

With `--tf32` the losses differ from f32 in the third or fourth decimal place over these ten steps.
The last row is a second change: each block of 32 state columns is worked by several warps that
split the keys between them (8 for 128 keys; 1, 2, 4 and 8 were timed, at 12, 7.6, 5.2 and 4.3 ms a
backward call), with the losses still identical. What is left is about 45% matrix products, 15% the
delta rule and 40% everything else, so the products are now the place to look: `--tf32` today, or
half-precision products.

Not yet measured: the CPU backend on a real model beyond its tests (it is checked against CUDA
operation by operation, and on a small hybrid model end to end), `--no-recompute`, longer
runs, and any task benchmark of a trained model.

## Memory

Full-parameter AdamW in f32 holds four copies of every trained weight (the weight, its gradient and
two moments): 16 bytes a parameter, 13.6 GB for Qwen 3.5 0.8B. Sven holds the weight, its gradient and
one row a condition: (2 + B)·4 bytes a parameter for B = `--accumulate`, so B = 2 matches AdamW.
SOAP-Muon holds AdamW's 16 bytes a parameter plus 2k² floats a matrix weight and scratch per matrix
shape (see "SOAP-Muon" above). Rowan holds 12 bytes a matrix parameter (the weight, its gradient, one
moment) plus 8 bytes a row, and AdamW's 16 for the weights it steps itself (see "Rowan" above):
10.2 GB for Qwen 3.5 0.8B full-parameter against AdamW's 13.6. Activations with recomputation are
one layer's at a time plus each layer's input; attention probabilities are `batch × heads × seq²`
values for the layer being recomputed. With `--precision bf16`, those saved probabilities and
the layer inputs take 2 bytes per element instead of 4. The f32 weight, gradient and moment
counts above are unchanged. Peak memory also includes temporary f32 outputs, widened inputs,
the f32 attention score and backward buffers, and BF16 product operands. In particular, a
chunk of head logits still needs the head weight packed for its product. These allocations
and the pool of reusable blocks count against `--gpu-memory`.

A looped model keeps each visit's input (and its bank of block inputs) rather than each layer's, so
a loop of 4 layers run 3 times holds 12 visit inputs. Attention with a relative bias or a sparse
key mask adds a `batch × seq × heads × extent` (or `× seq`) profile beside the probabilities. Routed
experts allocate per step only for the rows each chosen expert runs, but every expert's weights,
gradient and moments are held, used or not, except under `--nvfp4 native`, where an expert of an NVFP4
stack holds a gradient and moments only once a token has chosen it.

Native NVFP4 training holds, per NVFP4 value: 0.5625 bytes of codes and scales for every weight, trained
or not; for a trained one, the residual (0, 1 or 2 bytes), AdamW's moments (8 bytes in f32, 4 in BF16,
2.03 in 8 bits) and, from its backward to its step, an f32 gradient (4 bytes; one unit's f32 copy at a
time during the step). The aware path holds 4 bytes of value for every NVFP4 weight, trained or not, and
4 more of master, 8 of moments and 4 of gradient for a trained one. Every weight not stored as NVFP4 is
held in f32, trained or not.

For scale, the Qwen4 35B-A3B NVFP4 container (sizes from its index, not loaded): 33.50B values in
NVFP4 (32.21B of them in 10,240 experts of 3.1M values, 1.28B elsewhere), 22.02B in BF16 (20.48B of
them the hashed n-gram tables, 0.51B the embedding, 0.51B the head), 2.09 GB of E4M3 block scales. All
NVFP4 weights trained, everything else frozen except the n-gram tables, which are left out:

| | NVFP4 weights | residual | moments | gradient (all experts reached) | other weights (f32) | total |
|---|---|---|---|---|---|---|
| aware (f32 value and master, f32 moments) | 268.0 GB | – | 268.0 GB | 134.0 GB | 6.2 GB | 676 GB |
| native, f32 moments | 18.8 GB | – | 268.0 GB | 134.0 GB | 6.2 GB | 427 GB |
| native, BF16 moments | 18.8 GB | – | 134.0 GB | 134.0 GB | 6.2 GB | 293 GB |
| native, 8-bit moments | 18.8 GB | – | 68.0 GB | 134.0 GB | 6.2 GB | 227 GB |
| native, 8-bit moments, E4M3 residual | 18.8 GB | 33.5 GB | 68.0 GB | 134.0 GB | 6.2 GB | 261 GB |
| native, 8-bit moments, BF16 residual | 18.8 GB | 67.0 GB | 68.0 GB | 134.0 GB | 6.2 GB | 294 GB |

The n-gram tables would add 81.9 GB in f32 (they are widened like any other non-NVFP4 weight; 41.0 GB if
held in BF16, which is not built). Once native and compact, the gradient is the largest part: it is
held for every unit a backward reached until the step, and an expert stack touched by a batch of
thousands of tokens is reached almost whole. Stepping each layer's units as soon as its backward is
done (the brief's fused step, not built) would hold one layer's gradient at a time: 3.4 GB for this
model's largest layer (0.84B NVFP4 values).
