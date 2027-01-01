# Rowan — a row-wise adaptive Nesterov optimiser

**Algorithm author:** Simon Soanes

**AI disclosure:** This document was written by AI, with contributions from Ariadne, Qwen 4,
GLM 5.3, GPT-6.3 Astra and Deepseek Flash 4.1. Simon Soanes reports that Opus 5.6 declined
to contribute because it considered the work frontier AI development.

Status: built, checked and screened on the real model. **Rowan is the default since 2027-01-01** (Simon: "the
default for everything unless proven significantly worse"): for the block drafter (`drafter train` and the server's
drafter runs) and for `train` (AdamW stays the default where Rowan is not built: `--tp`/`--tp-local`, `--precision
bf16`, `--optimizer-state 8bit`, `--nvfp4 native`). `--optimizer adamw`, or `"optimizer": "adamw"` in a drafter run
request, is AdamW; a resumed run keeps the optimiser it started with, and a checkpoint that names none is AdamW's. In a single 60-step run with the embedding frozen, Rowan matched AdamW closely on
held-out loss at the default rate (2.966 vs 2.969), used 1.3 GB less peak GPU memory and halved
the optimiser checkpoint size. Both averaged 1.20 seconds per step. At higher rates, the unit-gain
variant (`--rowan-unit-gain`) improved on standard Rowan but fell short of tuned AdamW on held-out
loss. An external design review
(2026-12-21) is incorporated: the cost model, the sparse-row contract, the cap's semantics and the
memory labels below were corrected by it, and its P0/P1 tests are built.

## Why another optimiser

AdamW is the default. Its cost in this trainer (`Trainer`, `IBackend.AdamW`) is easy to state exactly:

- **State**: two moments a trained parameter, 8 bytes beside the weight and its gradient — 16 bytes a
  parameter in total for the trained tensors, 13.6 GB for Qwen 3.5 0.8B full-parameter
  (`docs/training.md`, "Memory").
- **Work**: every element, every step: two EMA updates, a square root, a division, and the weight
  update. Seven array touches (read g, m, v, p; write m, v, p). The step is bandwidth-bound, and the
  `sqrt`/divide are the only transcendentals in it.
- **Checkpoints**: the optimizer file is the two moments, ~6 GB for that model, 7–11 s to write.

The alternatives already here trade the other way: Sven keeps no moments but holds a gradient-sized
row per condition and measured worse than AdamW at every rate tried; SOAP-Muon adds Gram matrices,
eigendecompositions and Newton-Schulz products on top of AdamW's state. Rowan goes the other direction:
**less persistent state and less per-element work than AdamW**, with the convergence levers (Nesterov
look-ahead, a per-row trust region) fused into the same passes so they cost almost nothing.

## The idea, from the cost model

1. **The second moment does not need to be per-element.** In a transformer's weight matrices the
   gradient scale varies mostly *across output channels* (rows of the stored matrix): different
   neurons carry different activation scales, and a row of an embedding table is one token's whole
   gradient. Within a row the inputs are normalised activations of roughly comparable scale. So keep
   one second moment **per row** — the EMA of the row's mean squared gradient — and normalise the
   whole row by its root. That removes `v` (4 bytes a parameter), removes the per-element `sqrt` and
   divide (one root per row), and removes two array touches. For an embedding it is a per-token
   adaptive rate. The known cost: one unusually large input channel suppresses the update of every
   other channel in its row (measured on the column-scaled quadratic below; a factored column moment
   is the phase-4 candidate if a real run shows it hurting).
2. **Nesterov look-ahead is nearly free.** Step the momentum first, then evaluate the direction one
   momentum-step ahead: `U = (β₁M + (1−β₁)G)/(1−β₁ᵗ)` with `M` already updated. This is exactly the
   standard Nadam numerator's bias-corrected form (that ingredient is not a claim of novelty). For a
   constant gradient its gain over G is `(1−β₁^(t+1))/(1−β₁ᵗ)`: **1.900 at step 1, 1.426 at step 2,
   1.144 at step 5, 1.014 at step 20** — an early overweight of the current gradient, beside the
   warm-up's own ramp. Dividing the whole numerator by `1−β₁^(t+1)` instead gives unit gain at every
   step; that variant is ablated below and was not better, so the shipped formula keeps the standard
   form. It costs one extra multiply-add per element, fused into the momentum pass.
3. **A trust region per row makes higher rates safe.** With the row normalisation, the update's row
   RMS is ≈ 1 before the rate, so `lr` is almost exactly the *absolute* per-element step. Cap the
   change of each row: `‖ΔW_j‖ ≤ τ·(‖W_j‖ + ω√n)` (the adaptive part; decoupled decay shrinks beside
   it). This is a **floored relative bound, not a uniform one**: a row of RMS 0.01 at τ = ω = 0.01 may
   change by 2% of its RMS, a row of RMS 0.0001 by ~100% (the floor lets zero rows learn). At AdamW's
   default rates the cap never binds; it exists so `--lr` can be raised without small-norm rows being
   torn apart. The cap is a safety knob, not an accelerator: when it binds it limits the transient to
   ~τ relative per step (measured below).
4. **The trust region's weight norms ride along for free.** `‖W_j‖` is accumulated *during* the apply
   pass, from the pre-update values already in registers — one step lagged. The lag is harmless at
   small τ: against a current-norm oracle the cap's λ differed by at most **0.00105 over 30 steps at
   τ = 0.01** (measured, `The_Trust_Cap_Is_A_Floored_Relative_Bound`); in general the difference is
   O(τ + lr·wd), not an unconditional guarantee. The lagged norms are checkpointed (m floats a matrix),
   so a resumed run computes exactly what an unbroken one does.

What is ours is the combination and its fusion into one bandwidth-cheap kernel on this trainer's
backend contract; the ingredients resemble known families (row/factored second moments as in Adafactor,
layer trust ratios as in LAMB, Nesterov momentum as in Nadam) and this doc does not claim otherwise.
Nothing was copied from an implementation: the formulas below were derived from the cost model and are
what the code and the independent host references in the tests both compute.

## The algorithm

A trained weight whose stored shape has exactly two dimensions, each at least 2, held whole, is a
**matrix weight** (the SOAP-Muon shape rule without its `--soap-max-dim`: there is no decomposition to
bound). Every other trained weight (norm scales, biases, conv taps, anything of another rank) is
stepped by the **AdamW kernel unchanged**, with the run's `--beta1`, `--beta2`, epsilon and
`--weight-decay`. Matrices dominate the parameter count, so the savings below are essentially
whole-run.

For a matrix weight W (m × n), the step's gradient G (after the trainer's global-norm clip, exactly as
under AdamW), step number t, `bias1 = 1−β₁ᵗ`, `bias2 = 1−β₂ᵗ`:

State: `M` (m × n, zeros), `r` (`Parameter.RowV`, 1 × m, zeros — the row second moment), `h`
(`Parameter.RowW`, 1 × m — the row sums of squares of W, one step lagged; initialised from the weights
when the run starts, restored from the checkpoint on resume).

One fused kernel, per row j:

1. `M_jc ← β₁·M_jc + (1−β₁)·G_jc`; `U_jc = (β₁·M_jc + (1−β₁)·G_jc)/bias1` (the old G_jc on the right).
   U is kept per row — shared memory on the device, a rented buffer on the CPU — never written to
   DRAM. **G is read only.** `r_j ← β₂·r_j + (1−β₂)·mean_c(G_jc²)`; `Σ_c U_jc²` accumulated in the
   same pass.
2. `denom_j = √(r_j/bias2) + ε`; `λ_j = min(1, τ·(√h_j + ω√n)/(lr·‖U_j‖/denom_j))` when τ > 0 and
   `‖U_j‖ > 0`, else 1; `s_j = lr·λ_j/denom_j` (**0 when denom is 0** — ε = 0 with an underflowed r
   moves nothing rather than dividing by zero).
3. `W_jc ← (1−lr·wd)·W_jc − s_j·U_jc` (decoupled weight decay, the AdamW arithmetic);
   `h_j ← Σ_c (pre-update W_jc)²` for the next step.

Defaults: β₁ = 0.9, β₂ = 0.95, ε = 1e-8, lr = 1e-5 (the trainer's, so a Rowan run is drop-in comparable
with an AdamW run); **τ = 0.01** (`--rowan-trust`, 0 disables the cap) and **ω = 0.01** (an RMS floor,
fixed). At lr 1e-5 and typical weight-row RMS 0.01–0.1 the cap is inactive — it binds from roughly
lr ≥ τ·RMS(W), which is the point.

**Sparse rows.** A never-active row (G = 0, M = 0) is exactly still, except that decoupled decay
shrinks it as under AdamW. After an impulse, a row with G = 0 keeps moving on its momentum tail:
`U_t = β₁²·M_(t−1)/(1−β₁ᵗ)`, and once the bias factors settle the normalised tail scales by
**β₁/√β₂ ≈ 0.923** per idle step at the defaults — it decays. With β₁² ≥ β₂ (e.g. 0.98/0.95) the tail
can grow until ε or the cap dominates; the stress test keeps it finite and cap-bounded. Reactivation
behaves as the recurrence says (checked over 101 steps with a state round-trip inside the idle
interval, `Sparse_Rows_Follow_The_Momentum_Tail`). NVFP4-aware weights train as under AdamW: the update
moves the master (straight through) and `Parameter.Round` re-rounds it; h accumulates from the master.

## The kernel

`IBackend.Rowan.cs`, implemented by both backends (the CPU backend is the reference):

| op | contract |
|---|---|
| `RowSquares(x, row)` | `row[j] = Σ_c x[j,c]²`. Initialises h. |
| `RowanStep(p, g, m, rowV, rowW2, lr, β₁, β₂, bias1, bias2, ε, τ, ω, decay)` | the whole step above, one pass pair per row. |

CPU: one task per row (`For`), elementwise arithmetic f32, row sums double, U in an `ArrayPool` buffer.
CUDA: one block per row, double `block_sum` reductions; U in dynamic shared memory while
cols ≤ 12288 (48 KB, the default limit); wider rows recompute U in the apply pass from the updated M
and the untouched G — the same f32 arithmetic, two extra reads, no shared memory. One launch a matrix
weight a step, against AdamW's one.

**Cost a matrix parameter, against AdamW** (the review corrected an earlier 6-touch claim: the
intermediate U write/read of a split design would make it 7):

| | AdamW | Rowan (fused) |
|---|---|---|
| optimiser state | 8 B (m, v) | 4 B (m) + 8 B a row (r, h) |
| array touches a step | 7 | **5** (g read, m read/write, p read/write; U never leaves the row's working set) |
| transcendentals | sqrt + divide an element | one sqrt a row |
| optimizer checkpoint | 8 B a parameter | 4 B + 8 B a row |
| scratch | none | none |

Measured optimizer-only latency (`The_Optimizer_Kernel_Speed_Against_AdamW`, 40 iterations after
warm-up, synchronised): CPU (32 threads) 2048×2048 **1.15×**, 16384×1024 (a tall embedding) **1.18×**,
64×64 **1.43×** faster than AdamW. GPU numbers are in `docs/training.md` once the device run lands.
The forward/backward still dominates a real step, so the wall-time win per step is the optimizer's
share of it; the state win is headroom and faster checkpoints.

**Memory, correctly labelled** (the review corrected an earlier "8 → 6 GB of moments"): for the
embedding-frozen 498M-weight runs, *moments alone* are 3.98 GB under AdamW and 1.99 GB under Rowan;
the trained tensors all together (weight, gradient, moments) 7.97 → 5.98 GB. Full-parameter 800M:
12.8 → 9.6 GB. The whole-device reduction is smaller than 25%: frozen weights, activations and
workspace do not shrink. At n = 2 a matrix's saving is zero (4mn + 8m = 8mn); real matrices are wide.
Compressed momentum is built for its first rung — BF16 M (below); blockwise INT8 only after it;
r and h are not worth compressing (0.002 B a parameter at width 4096).

## Compact moments — BF16 M (`--optimizer rowan --optimizer-state bf16`)

The first rung of the compressed-momentum ladder (8-bit blockwise and FP4 M are the later, gated
rungs): Rowan's M rides the trainer's existing compact-state machinery, by AdamW's own rule — packed
**iff** the weight has ≥ `CompactMinimum` (4096) elements and is not `FullMoments`, so embeddings and
small weights keep f32 exactly as under AdamW. The AdamW-stepped weights' M and V pack the same way
and step through the unchanged `AdamWCompact` — on those weights a Rowan run is bit-identical to an
AdamW compact run. r and h stay f32 (8 B a row: nothing to gain, and r's decay would need BF16's
floor).

**Semantics.** The state *is* the quantised M: the kernel computes `mi = β₁·Q(M) + (1−β₁)·G` in f32,
stores `Q(mi)`, and evaluates U at the **stored** value — `U = (β₁·Q(mi) + (1−β₁)·G)/bias1`. That one
rule makes the shared-memory path, the wide-row recompute (cols > 12288) and the CPU's rented buffer
the same arithmetic, and keeps the trust cap's `‖U‖` the norm of the update actually applied. Per
element the step costs a decode and an encode (a shift and a round — `Nvfp4Codec`'s BF16,
bit-identical on both backends) and the moments' device bytes halve where the rule packs: for the
498M frozen run ~1.0 GB of moments, the optimizer file likewise, and the kernel's M traffic 4 → 2 B
a read and a write. No maps are read (BF16 does not use them).

**Gates.** BF16 only — 8-bit blockwise is refused with its own message (its Dettmers blocks of 256
misalign with rows: the absmax reduction would need a second grouping inside the row kernel; the
next rung, not built). Beside AdamW's `1 − β₂ ≥ Bf16StateMinimumDecay` (V of the AdamW-stepped
weights still exists under Rowan), a matrix M needs `1 − β₁` above the same floor: below it an idle
row's `M·β₁` rounds back to M and the momentum tail stops decaying. Still refused as before: native
NVFP4, tensor-parallel, `--train-rows`, and compact under local-SGD data-parallel (step mode only,
AdamW's rule).

**Checkpoint.** `amql-train-rowan-v1` gains the same `state_format` metadata key AdamW's file uses; a
packed `m:` (and `v:`, for the AdamW-stepped ones) is written as its packed bytes (U8), `rv:`/`wn:`
as f32 rows. A checkpoint saved before the key exists restores as f32 — a run keeps the format it
started with, resumed or not.

**The stream.** The same rule: a matrix weight's M slot holds the packed bytes (V only for the
AdamW-stepped weights), stepped by the BF16 kernel per unit; the stream's checkpoint stores parts as
raw bytes already, so nothing changes there beyond the gate.

## Trainer integration

- `Optimizer.Rowan`; `TrainOptions.RowanTrust` (τ; may change on resume — it changes no saved state's
  meaning, like `--clip`). ω is a constant of the algorithm.
- `Parameter.RowV`, `Parameter.RowW` (1 × m each, beside `M`; the SOAP `Gram`/`Basis` precedent).
  `Rowan` (the class, beside `SoapMuon`) owns the split and the step; the trainer's clip, schedule,
  warm-up, pause/grace and stream handling are untouched. No dense V is allocated for a matrix weight,
  fresh or restored (checked).
- Checkpoint `optimizer.safetensors`, format **`amql-train-rowan-v1`**: `m:` every trained weight, `v:`
  the AdamW-stepped ones, `rv:` and `wn:` each matrix weight. t is the trainer's step, already in
  `state.json`, so no new counter. Restore branches on the format; a run saved before Rowan existed is
  unaffected.
- Refused: across nodes (`--tp`, `--tp-local` — row statistics of a column-sliced weight would need a
  cross-node reduction; not implemented, the Sven/SOAP precedent). On-policy distillation and
  `--classify` streams are allowed: their gradients are ordinary ones.
- CLI `--optimizer rowan`, `--rowan-trust`, `--rowan-unit-gain` (the look-ahead's bias correction:
  ÷1−β₁^(t+1) for unit constant-gradient gain instead of the standard early overweight; fixed when a
  run starts), `--rowan-diag` and `--rowan-diag-every n` (the gradient-concentration diagnostic below;
  fixed when a run starts, since it changes what a run logs). The remote-training whitelists (server
  `TrainingRoutes`, Studio `RemoteOptions`) accept `--rowan-trust`, `--rowan-unit-gain`, `--rowan-diag`
  and `--rowan-diag-every`.
- **The diagnostic** (`--rowan-diag`, every `--rowan-diag-every` steps, default 100): after the step,
  read-only, `rowan.Diagnose()` reports per matrix weight how concentrated the step's gradient is within
  each row — the rows whose top element carries the largest share of the row's squared gradient, the
  share of the gradient that sits on a single element, and the share that survives after the row's
  largest element is removed. A row whose gradient is one element is the case the shared row scale
  handles worst ("Within-row outliers" below); a high share spread over many rows is the evidence for
  or against building the factored column moment.

## Phases

| phase | what | status |
|---|---|---|
| 1 | design doc; CPU kernel; `Rowan`; trainer/CLI/checkpoints; tests against independent host references | built, passing |
| 2 | CUDA kernel; CPU/device parity (incl. the wide-row fallback) | built |
| 3 | measurements: kernel microbenchmark, quadratics A/B, the real-model protocol below | done — numbers below and in `docs/training.md` |
| 4 | iterate on what phase 3 shows (candidates: a factored column moment if within-row outliers hurt — the
  `--rowan-diag` gradient-concentration diagnostic is now the evidence for or against it; BF16 M;
  τ/ω defaults; the unit-gain look-ahead — now `--rowan-unit-gain`, motivated by the raised-rate screen) | in progress |
| 5 | compact moments: BF16 M through `--optimizer-state` (the ladder's first rung; 8-bit blockwise and FP4 M later, gated on the screen) | built |

## Measurements so far (synthetic, CPU, `TrainRowanTests`)

- **Constant-gradient gain**: 1.9000 / 1.4263 / 1.1442 / 1.0138 at steps 1 / 2 / 5 / 20, as the formula
  says; the unit-gain variant's algebra is exactly 1.
- **Sparse rows**: 101 steps of never-active / impulse+100 idle / reactivation / always-active rows
  against an independent double recurrence: weights within 5.4e-10, M 2.7e-7, r 1.2e-7, h exact (of
  their units); the cap held on every row every step; a state round-trip at step 50 changed nothing.
  β₁ = 0.98, β₂ = 0.95 stress: max |w| 0.77 from a 0.37 start over 200 steps, finite and cap-bounded.
- **Cap semantics**: a zero row learns by at most τ·ω absolute RMS; τ = 0 is uncapped; lagged vs
  current-norm λ worst 0.00105 at τ = 0.01.
- **Quadratics** (32×64, curvature geometric 1→1000, start one unit from the target, goal 1% of the
  initial loss, 600-step cap, rates {0.003, 0.01, 0.03, 0.1}, best over the grid):

  | structure | AdamW | Rowan (τ=0) | Rowan (τ=0.01) | unit-gain (τ=0.01) | no look-ahead (τ=0.01) |
  |---|---|---|---|---|---|
  | curvature across **rows** | 35 steps | **5** | 80 | 80 | 80 |
  | curvature across **columns** | 35 | 25 | 85 | 85 | 90 |

  Uncapped Rowan is 7× faster to the goal on the row-scaled problem (the look-ahead's early gain plus
  exact row normalisation); the cap trades that transient for the relative bound, as designed, and
  under it the look-ahead variants are indistinguishable (the cap, not the momentum form, sets the
  pace). On the column-scaled counterpart Rowan still converged faster here, but the row share of the
  second moment is the wrong shape for that structure in general — the real-model screen, not this
  fixture, decides. Neither the unit-gain variant nor plain bias-corrected row momentum was better;
  the shipped formula stays. (No-lookahead ablation host-side in double; the rest on the CPU kernel.)
- **Short run** (the small hybrid model, 30 steps, lr 2e-3): loss 8.870 → 0.033 (ln 40 = 3.689;
  SOAP-Muon's published fixture run ended at 0.07).

## Real-model screen (2026-12-21, RTX 5090)

The Sven protocol (`docs/training.md`), re-run on this revision and device: Qwen 3.5 0.8B, embedding
frozen, a **frozen manifest** of 65 docs (excluding the held-out `kv-cache.md` and `server.md`, and
this doc and the review, so the optimiser's own docs are not training data), `--steps 60 --warmup 5
--batch 2 --accumulate 4 --seq-len 512`, cosine to a tenth, one seed. The AdamW baselines re-run
reproduced the published table to the third decimal (2.969 / 2.929 at step 60).

| | held-out @20 | @60 | a step | GPU peak | optimizer file |
|---|---|---|---|---|---|
| AdamW 1e-5 | 3.090 | 2.969 | 1.20 s | 22.7 GB | 3.98 GB |
| AdamW 3e-5 | 3.131 | **2.929** | 1.16 s | 23.4 GB | 3.98 GB |
| Rowan 1e-5 | 3.097 | 2.966 | 1.20 s | **21.4 GB** | **2.00 GB** |
| Rowan 3e-5 | 3.216 | 2.970 | 1.20 s | 21.4 GB | 2.00 GB |
| Rowan 1e-4 | 4.409 | 3.288 | 1.20 s | 20.8 GB | 2.00 GB |
| Rowan 3e-5, unit-gain | 3.197 | 2.960 | 1.09 s | 20.9 GB | 2.00 GB |
| Rowan 1e-4, unit-gain | 3.907 | 3.190 | 1.09 s | 20.9 GB | 2.00 GB |

**Decision (the review's rule, agreed before looking):** Rowan stays an opt-in memory saving — parity
at the default rate (2.966 vs 2.969, one seed), 1.3 GB less peak, half the checkpoint, same step time.
**No acceleration claim**: raised rates hurt the standard look-ahead, whose 1.9× constant-gradient
gain early overshoots (the step-20 damage). `--rowan-unit-gain` removes that overweight and halves the
damage (4.409 → 3.907 at 1e-4), and at 3e-5 ends a hair ahead of the default-rate runs (2.960) — but
still short of tuned AdamW's 2.929. Neither form beats tuned AdamW's time to a held-out target on this
protocol; longer paired-seed runs and a tuned τ are the remaining levers, not claimed results.

With the embedding trainable (30 steps, all 752M weights — the frozen screen cannot validate sparse
rows): Rowan held-out 3.050 against AdamW's 3.062, GPU peak 21.1 vs 24.5 GB, optimizer file 3.02 vs
6.02 GB. The per-token rows behave as the recurrence says.

Device kernel microbenchmark (optimizer only, 40 iterations, synchronised): Rowan 1.32× AdamW on
16384×1024 (a tall embedding), **0.40× on 2048×2048** — the row reductions cost more than the saved
traffic when the gradient stays in L2 between AdamW's single pass — and 0.87× at 64×64. CPU: 1.20× /
1.23× / 0.65× on the same shapes. Whole-step time is unchanged either way: the forward/backward
dominates. A warp-per-row device kernel for short rows was the phase-4 candidate if optimizer
latency ever matters — it was built and measured, and did not pay off (below).

The square case is covered by the device-parity tests (`The_Device_Kernel_Matches_The_Cpu` runs
6×9, 300×17, 2×13000 — the wide-row recompute path — and 64×64): the kernel launches one block a
row with 256 threads whatever the shape, there is no rows == cols special case in the kernel or its
launch, and a square weight steps exactly as a same-width rectangular one (checked against the CPU
reference on the device). The 0.87× at 64×64 above is the short-row cost, not a square-shape
regression — but the phase-4 warp-per-row kernel built to recover it did not (below).

**Phase 4 — the warp-per-row kernel, tried and measured (negative result).** The candidate above was
built as `native/amql_cuda/amql_rowan_warp.cu`: a standalone translation unit (its own compilation,
seconds not minutes, the block kernel in `amql_train.cu` untouched), one warp a row, eight rows a
block, no `__syncthreads` — the three row reductions become five warp shuffles each, and the
look-ahead U is recomputed in the apply pass (no shared memory). The arithmetic is the block kernel's
element for element; device parity against the CPU reference passed at ~1e-9 (tolerance 3e-5). It did
not make the square case faster. Isolated RTX 5090 runs, optimizer only, 40 synchronised iterations,
Rowan ms/step (warp vs block): 2048×2048 **0.066 vs 0.053 (1.25× slower)**, 16384×1024 0.254 vs
0.235 (1.08× slower), 64×64 0.011–0.019 vs 0.018 (within noise — the same kernel measured 0.011 and
0.019 on consecutive runs). The barrier count was not the bottleneck: at L2-resident sizes the cost
is FP64 throughput (1/64 rate on a GeForce) and memory touches, and the warp layout puts a 64-element
serial FP64 chain in each of 32 lanes instead of an 8-element chain in each of 256, and the U
recompute adds two reads an element — more work than the barriers it removes. So the square case is
not a thread-layout problem; Rowan's win there is memory (5 touches against AdamW's 7, half the
optimizer state), not optimizer-kernel speed, and no rearrangement of threads changes that while the
data is L2-resident. The kernel is kept in the tree as a reference artifact — **not in the build list,
not routed by the CudaBackend, not compiled** — to be revisited only if the FP64 strategy changes
(e.g. float per-thread partials within the parity tolerance) or for rows short enough that the block
kernel's 256 threads would mostly idle.

## Risks and limitations (what is not verified)

- **Within-row outliers.** One shared row scale lets a large channel suppress its row's other
  channels. The column-scaled quadratic shows the structure where this matters; the fix (a factored
  column moment, one more reduction and one multiply an element, still no per-element root) is
  designed for, not built.
- **The cap's transient cost.** When it binds, convergence is limited to ~τ relative per step — the
  synthetic 80 vs 5 steps is that cost. It is insurance for raised rates, not a speed feature.
- **The trust cap is a heuristic**: τ = 0.01 and ω = 0.01 are chosen to be inactive at the default
  rate and to bind gently above it; the raised-rate real runs are what justify them.
- **Convergence is not guaranteed** to beat AdamW step-for-step on a real model; the screen is the
  arbiter and nothing here claims a result before it is run.
- The one-step lag of h is exact on resume (checkpointed); its effect on the cap is O(τ + lr·wd)
  (measured 0.00105 at τ = 0.01), not an unconditional bound.
- No tensor-parallel support; no measurement yet on NVFP4-aware weights (rounding and master clipping
  are the AdamW path's, untested under Rowan), MoE experts at scale, or runs longer than 60 steps.
- Retention checks (coding, instruction-following, tool calls) after training are not run.
