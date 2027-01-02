# Generating a block drafter for a container

For the in-server workflow, see [Online DFlash2 drafter training](online-dflash.md).
It uses the loaded model to generate a question and answer, then updates a separate
candidate immediately with Rowan.

Design, 2026-12-27. Being built in the order of section 8; each section says what exists
and what was measured. It extends [block-drafter.md](block-drafter.md), which
describes the drafter, the engine side and the first attempt (`attach --block-from-mtp`,
`block-data`, `train-block`).

**Goal.** Any container can be given a block drafter (DFlash 2's design) made by AMQL itself,
inside `amql-server`, on the engine and weights the model already serves from. It is derived
from the parent's weights as far as that is possible and trained for the rest. A drafter is
put into service only when it is measured to be faster than what the model has now.

## 1. Can it be derived from the weights alone?

Not completely. Two reasons, both structural:

1. **The parent never computes what the drafter computes.** Row j of a block stands at a
   mask token and must name the token j places ahead without the tokens between. The parent
   only ever names the next token with every earlier token present. No tensor of the parent
   holds a multi-token-ahead prediction, so none can be copied out.
2. **Even the first draft is the whole parent.** The first draft is the parent's own choice
   after the anchor token, which is the parent's full pass at that position. A drafter of
   2–5 layers that reproduced it exactly would be a lossless compression of the model.

The measurement agrees: a drafter whose layers were copies of the MTP layer started at a
held-out loss of 11.7, about uniform over the vocabulary (block-drafter.md).

What the weights and a few thousand tokens of activations do give, without any gradient
step, is a **starting point and some exact pieces**. Section 3 lists them tensor by tensor.
Whether that starting point is worth anything is an open question, so the design measures it
(3.4) and does not depend on it. Training (section 4) is what is expected to produce a
drafter that pays.

## 2. Stages

```
derive  ->  train  ->  fit selector  ->  measure  ->  promote
(minutes)   (hours)    (minutes)         (minutes)    (one device turn)
```

Each stage reads and writes a run folder. Nothing touches the container until `promote`.
A run can start at `train` from the drafter the container already has (`"init": "current"`),
which is how a drafter is refreshed after the parent changes.

One library does the work (`Amql.Train.Block`, with container writes in `Amql.Merge`). The
CLI and the server are both thin callers of it, as the dynamic-adapter bake is.

## 3. Derive

### 3.1 Structure (exact, from the graph)

The policy is read from the parent's graph with the checks `BlockDrafterFromMtp` already
makes: heads, head width, KV heads, rotary width and theta, score scale, norm epsilon, mask
token. Defaults: 3 layers, block 8, window 2048 (was 512; see 3.3), conv group 16, top-k 16,
rank 0 until the selector stage. Taps: by default five spaced through the second half, and always including
the first transplanted layer (3.2). Nothing names a model family.

### 3.2 Starting weights (three candidates)

| Candidate | Layers start as | Needs |
|---|---|---|
| `mtp` | the MTP layer (as today) | an MTP layer |
| `tail` | the parent's last k layers | nothing |
| `plain` | scaled random projections, identity convolutions | nothing |

For `tail`, with the parent's layers N−k … N−1:

- **Context (exact for the first layer).** `fc` selects the tap at layer N−k and
  `hidden_norm` is that layer's input norm, so drafter layer 1's context keys and values
  equal the parent's own at layer N−k. For the later layers the ratio of their input norm's
  weights to layer N−k's is folded into the columns of `k_proj` and `v_proj`; what remains
  is the difference between the residual at their depth and at N−k, which is an
  approximation.
- **Attention.** Copied, as `--block-from-mtp` copies the MTP layer's.
- **MLP of a routed layer (least squares).** Take the E experts used most on the calibration
  tokens (by routed mass, not by router-row size), keep their `gate` and `up` rows, and
  solve `down_proj` by ridge regression against the layer's true MLP output on those
  tokens. This is linear in `down_proj`, so it is one normal-equations solve of width
  E × expert width. A dense MLP is copied.
- **Final norm.** The parent's final norm.
- **Convolutions.** Identity.
- **Mask rows.** Nothing to derive (section 1).

Calibration data is a few thousand tokens of the model's own replies with the layer inputs
and MLP outputs captured, made the same way as training data (4.1).

### 3.3 Reference study (first task, small)

For Qwen4 there is a working drafter that was trained by someone else. Before choosing
defaults, compare its tensors with the parent's: is `fc` close to selecting one tap, are its
attention projections close to any parent layer's (cosine after matching head order), how
far are its convolutions from the identity, what are its tap layers, depth and window.
This says which of 3.2's guesses match a drafter known to work. It is a report in this
document, not a feature, and RadixArk's drafter stays a measured reference only.

**Findings (2026-12-27).** RadixArk's checkpoint against the parent's BF16 source weights,
in f32 on the CPU (a one-off script, kept with the session notes, not in the repository).

*Structure.* 5 layers, block 8, window 2048 (every layer sliding), taps after layers
19, 23, 27, 31, 35 (AMQL's default spacing, `TapLayers` 20…36), conv group 16, a pair table
of rank 256 over the top 16, rotary theta 10⁷ as the parent's. Its attention is **not the
parent's shape**: 16 heads of 128 with 2 KV heads, no output gate and full rotary, where the
parent's full-attention layers have heads of 256, a sigmoid output gate and a quarter of each
head turned. Its MLP is dense and 6,144 wide (3 × hidden); the parent's layers are 256
experts of 512 and a shared expert of 512.

*`fc`* does not select a tap. Each tap's 2048 × 2048 block has no identity part (cosine with
I −0.0005 to 0.0003, as a random matrix) and a stable rank of 64–177; the deeper taps weigh
more (share of ‖fc‖²: 6%, 13%, 20%, 30%, 32% from the shallowest).

*Attention* is no parent layer's. Overlap of the top-64 subspaces of q, k, v (rows) and o
(columns) with each parent full-attention layer and the MTP layer, as the mean squared
cosine of the principal angles: 0.031–0.033 for every pair, where random subspaces give
0.031. The one exception is o of drafter layers 3 and 4 (0.069 with parent layer 27, 0.076
with the MTP layer). Its own layers' key subspaces overlap 0.10–0.33 with each other.

*MLP* is no expert's. A gate row's best |cosine| with any expert gate row of parent layers
36, 39 or the MTP layer has a median of 0.100–0.106, the same as random rows (0.100). The
exception is the last layer's `down_proj`: its top-64 column space overlaps the shared
expert's of parent layer 39 and of the MTP layer by 0.23 (random 0.03). The last layer
writes where the parent's last layers write, which is what the shared head reads.

*Norms.* `norm.weight` (mean 2.9) has cosine 0.94–0.95 with three of the four streams of
the parent's final norm, which runs over the 4 × 2048 hyper-connection streams (means 3.3,
2.3, 3.0; the fourth stream, mean 0.9, gives 0.71). `hidden_norm` is close to one (mean
0.95), unlike any parent norm.

*Convolutions* are close to the identity in their base (own tap 1.0 ± 0.1–0.3, previous tap
0.00 ± 0.1–0.3, the spread growing with depth to ±0.76 in layer 4's second half), but the
per-row additions are large: a unit-RMS row gets additions of norm 3–6 from
`kernel_projection`.

**What this changes in 3.1 and 3.2.**

- The working drafter derived nothing from the parent except the final norm and, in effect,
  the last layer's output directions. That is no evidence against 3.2's starts (it was
  trained from its own initialisation, which this cannot see), but none of `fc` selecting
  one tap, copied attention or experts is what a drafter known to work looks like. The
  tournament (3.4) decides; `plain` is a real contender.
- **Window: 2048, not 512.** The reference uses 2048. 512 was chosen for the trainer's
  memory, which the rectangular attention (4.3) removes, and the engine's draft cost grows
  little with the window.
- **Depth stays 3 by default**, an open choice: the reference has 5, and every layer costs
  draft time on every step (RadixArk's 5 take 1.3 ms at NVFP4 on the 5090). Depth is a run
  setting; whether 5 pays here is not measured.
- **Attention shape.** The derived candidates keep the parent's attention shape (heads,
  head width, gate, rotary), which `tail` and `mtp` need. A drafter of its own shape, as the
  reference's, is possible for `plain` but is not built: the engine supports both.
- **Final norm.** On a model whose final norm runs over several residual streams there is no
  hidden-wide norm to copy. The start is the mean over the streams of that norm's weights
  (the reference is 0.94 alike with three of them); a single-stream model's final norm is
  copied as it is.

### 3.4 Choosing the start

Each available candidate gets the same short budget (default 500 steps on the same stream
and seed) and is scored on the same held-out anchors: loss and drafts kept a block, at step
0 and at the end. The best continues. This costs a few minutes and replaces any argument
about which start is better, including mine. If `plain` wins, derive is reduced to 3.1 and
the document should say so.

## 4. Train

The first attempt's limit was data: 277K tokens were memorised in one pass, and taps cost
20 KB a token on disk. Three changes remove that limit.

### 4.1 Taps are streamed, never stored

Inside the server the model and its weights are already on the device. A producer makes
sequences on the served engine in guest turns, and a trainer consumes them from a buffer in
host memory (BF16 taps; a size limit in GB; oldest out first). Each sequence is drawn from
a limited number of times and then dropped, so the trainer keeps seeing new tokens. Nothing
is written to disk except checkpoints of the drafter.

### 4.2 Any text is training data (agreement masking)

Today the only data is the model's own greedy replies, which cost a full decode per token.
The verify rule shows what else is valid. With a sequence t and the model's top token ŷ at
every position (given t before it):

- row 1 of an anchor at s has target ŷ(s+1), always valid;
- row j has target ŷ(s+j), valid only if ŷ(s+i) = t(s+i) for every i < j, because only
  then is the text before it the model's own greedy path.

Rows that are not valid get weight 0. On a greedy reply every row is valid, so this is
today's loss exactly. On any other text it needs one prefill, not a decode, which on the
5090 is thousands of tokens a second against about 240.

Sources, mixed by a setting:

| Source | Cost a token | Later rows valid | Notes |
|---|---|---|---|
| The model's greedy replies to a prompt file | a decode + a prefill | all | on-policy; the held-out set is always this |
| A corpus through the chat template (a training dataset the server holds) | a prefill | where the model agrees with the text | cheap; rows ≥ 2 lean to easy continuations |
| Replies the server is serving anyway | nothing extra | where the sampled token was the top one | **off by default**; in memory only, never on disk or to a peer (the dynamic-adapter privacy rule). Simon decides whether it exists at all. |

The capture must give the model's top token at every position, which a prefill does not
compute today (it scores the last row only). Either the head runs over the chunk's rows at
capture, or the final residual is captured and the trainer scores it with the head it
already holds.

### 4.3 The trainer's memory

- **Rectangular attention.** `BlockDrafterTrainer` runs each anchor as one causal sequence
  of context then block, with zero queries for the context rows. Its scores are
  (window + block)² a head when only block × (window + block) are read: 65 times more than
  needed at window 512, block 8. That is why 64 anchors filled the 5090. A new operation
  takes the block's queries against context and block keys. It needs the same tests as the
  rest: a double-precision reference and central differences for every input, CUDA against
  the CPU.
- **A memory plan before the first step.** The run computes what it needs (parameters with
  AdamW state, the head, a step's activations for the chosen anchors) against what is free
  beside the loaded model and under the server's `--gpu-memory` limit, picks the anchors a
  step from that, and refuses to start under a floor. It must never rely on spill.
- **The head.** The trainer needs a dense head for the gradient. Use the engine's if it is
  dense on the device; otherwise one BF16 copy, counted in the plan.

**Built (2026-12-27).**

- `AttentionShape.Queries`: when set, only the last `Queries` rows of each sequence are
  queries, and the causal mask and window place query i at row `Seq − Queries + i`. The CPU
  backend and the CUDA kernels (`amqt_attn_rect_fwd/bwd`, the same GEMMs and softmax as the
  square attention with the query count apart) take it; the square attention is the case
  `Queries = Seq`. Tests: a double-precision reference in plain loops on both backends, the
  square attention's last rows, and the autograd cases `attn-rect*` (central differences for
  q, k and v; CUDA against the CPU) with a window that cuts into the context and a softcap
  (`BlockAttentionTests`, `TrainAutogradTests`). `BlockDrafterTrainer` now runs each anchor's
  block queries against its context and block keys; its tests against the engine's kernels
  are unchanged and pass.
- Validity weights (4.2): `BlockExample.Predicted`, the model's own top token at every
  position. Row j is scored against it and counts only if the model agreed with the text at
  every row before; with it absent the tokens are the targets (a greedy reply), which is the
  loss as before exactly. The reference loss in `BlockDrafterTrainerTests` applies the same
  rule, and the gradient is checked by central differences with disagreements present.
- `BlockDrafterMemory`: a step's device bytes from the trainer's shapes (fixed: parameters
  with gradients and moments, the f32 head, the rotary table; per anchor; per position of
  the sequence; the head's logit chunk). `BlockDrafterMemoryTests` holds it against the
  CUDA backend's measured peak: never under, at most twice what an anchor really adds.
  `AnchorsWithin(budget, positions)` picks a step's anchors.

**Measured** (RTX 5090 alone, nothing else loaded; the MTP start's shape: 3 layers, 16
gated heads of 256, 2 KV heads, MLP 4,608, window 2048, block 8, f32 head of 248,320 rows,
a sequence of 2,600 with every anchor past the window; peak device bytes of one step with
its update):

| Trainer | 1 anchor | 2 | 4 | 8 | 32 | 64 | Per anchor | Anchors in 28 GB |
|---|---|---|---|---|---|---|---|---|
| Square attention (before) | 6.85 GB | 7.97 | 10.21 | | | | 1.12 GB | ~19 |
| Rectangular (now) | | | | 5.82 | 6.86 | 8.29 | 0.045 GB | ~500 |

The plan counts 75 MB an anchor where 45 MB were measured, so it errs towards fewer
anchors. The fixed part, about 5.5 GB, is mostly the parameters with AdamW state (3.1 GB)
and the f32 head (2.0 GB); with the model loaded beside it, the head and the budget are
what limit, not the attention.

### 4.4 Loss and schedule

As now: cross-entropy against the model's choices, row j weighted exp(−(j−1)/γ), times the
validity weight of 4.2, normalised by the weight that is left. AdamW, warm-up, cosine.
KV rounding as the engine stores it. Checkpoints at step boundaries with pause and resume.
Held-out anchors are greedy replies to prompts that never enter the stream.

The default is still that loss. Other row weights and row losses from the papers exist as
options. They are mechanics for later: none has been measured on a run. The code is in
`src/Amql.Train/Block/BlockLoss.cs`, and `BlockLossTests` holds the formulas and central
differences for each.

**Row weights (`--weighting`).** `decay` is the default above. `dpace` is D-PACE
(arXiv 2605.18810), with α set by `--dpace-alpha`, 0.5 by default:

- q̃_j = (1 − α)·q_j + α, where q_j is the drafter's chance of the model's token at row j
  (exp(−ℓ_j) for cross-entropy). Under a soft loss, q_j is 1 − TV(p, q) at that row, which is
  D-PAL's acceptance (arXiv 2610.28355).
- w_j = Σ_{m≥j} Π_{i≤m} q̃_i, held constant (no gradient through w). Rows past the valid
  ones count as q̃ = 1 in the products and add nothing to the sums.
- The loss is the weighted mean Σwℓ / Σw.
- `dpace-cumulative` keeps only Π_{i≤j} q̃_i and `dpace-continuation` keeps only the suffix
  sum divided by it. These are the paper's two ablations.

**Row losses (`--token-loss`).** `ce` is the default above. The others compare the drafter's
distribution q with the model's full distribution p at the same position:

- `kl`: KL(p ‖ q).
- `tv`: TV(p, q).
- `lk`: LK (arXiv 2602.23881), L = λ·KL + (1 − λ)·TV, with λ = exp(−η·α), α = 1 − TV
  held constant, and η set by `--lk-eta`, 3 by default.
- `lk-alpha`: −log α.
- `renyi`: −2·log Σ√(pq), D-PAL's default.

The soft losses need the model's hidden rows. A run that uses one keeps them on each
sequence in BF16: one row of the hidden size per token, counted in the stream's bytes. The
loss rebuilds p from those rows through the model's head.

### 4.5 Sharing the device

Training and its producer run as guest turns with `training: true`: they wait while any
request is in flight and resume at once, as hot LoRA training does. If the model's weights
change during a run (a LoRA applied or removed, the container updated) the run ends, as hot
training does.

### 4.6 Path selector (DFlash 2's pair-score lattice)

A drafter can carry DFlash 2's path selector. RadixArk's does; ours had none. It is made by
`attach --block-plain --selector-rank R` or `attach --block-from-mtp --selector-rank R`. It
trains beside the layers, not after them as section 5 first planned.

**Score.** Row t has candidates b, the drafter's top k by its own logits. Each candidate's
score is S_t(a, b) = U_t(b) + ⟨A(a) ⊙ H·h_t, B(b)⟩, where:

- U is the drafter's logit;
- h_t is the drafter's final-normed row;
- H is `hidden_projection` [R, hidden];
- A is `predecessor_codebook` [V, R] and B is `successor_codebook` [V, R];
- a is the token before the row. That is the anchor's token for row 1. In training it is the
  model's own choice (teacher forcing); in the engine's walk (`amqe_candidate_walk`) and in
  the trainer's drafts it is the token the walk picked.

**Fresh selector.** It starts as SpecForge makes one. A is normal with deviation 0.02, B is
zero, and H is uniform in ±1/√hidden. B at zero makes the transition term zero, so a fresh
selector drafts exactly the drafter's own top choices. The codebooks are stored in BF16,
which the engine requires.

**Loss.** For each valid row whose model choice is among the k candidates, the selector adds
the cross-entropy over those candidates. Rows whose model choice is outside the top k add no
loss. Each row counts with its weight, as above, times the selector's coefficient.

**Coefficient and schedule.** The coefficient is `--selector-weight`, 1 by default. It is 0
for the first `--selector-warmup` share of the run, then ramps linearly over
`--selector-ramp`; both default to 0.0005. These are SpecForge's three settings. While the
coefficient is 0, the selector's tensors are not updated.

**Gradients.** Coupled by default, as in SpecForge: the selector's loss also reaches the
drafter through h and through U. `--selector-stop-gradient` keeps it to the selector's own
tensors.

**Tests.** `BlockDrafterTrainerTests` checks the loss and the walk against a double-precision
reference, central differences for every tensor (coupled and stopped), and CUDA against the
CPU. `BlockSelectorEngineTests` writes codebooks back into a small container. The engine's
walk then drafts the same tokens as the trainer's: 63 of 63, with 49 of them moved off the
drafter's top token by the selector.

**Not measured.** No run has trained a selector on the 35B. Whether it pays here is unknown.
RadixArk's codebooks add 2·V·256 parameters. That is why its checkpoint has 395M parameters
to our 267M.

## 5. Selector (pair table)

This is now built into the trainer: see 4.6. The first plan here trained the selector after
the layers were frozen, on cached top-k logits. There is no option for that order: the
trainer updates the layers and the selector together, as SpecForge does. As before, a selector is kept only if it raises drafts
kept a block on the held-out set.

## 6. Measure and promote

A drafter never changes output, only speed, so the gate is speed.

1. **Trainer against engine.** The candidate's drafts from the trainer and from the engine
   at held-out anchors (today's `--check`). Below 97% the same, the run fails: the trainer
   is not training what the engine runs.
2. **Bench on the served engine.** A fixed prompt set (code, JSON, prose; in the repo),
   greedy: plain decode, the drafter in service if there is one, the candidate. Every reply
   must equal plain decode token for token. The figure is tokens a second over the set.
3. **Gate.** The candidate is promoted only if it beats what is in service by a margin
   (default 3%), or plain decode by 10% when there is no drafter. Otherwise it stays in the
   run folder as `rejected`, with the figures.

Promotion:

- The container keeps the drafter it had as a version (tensors and policy), so
  `rollback` is one call. Then the new tensors and policy are written
  (`Attach.BlockDrafterWeights`, extended to write a policy when the structure is new).
- The engine swaps drafters in one device turn with no restart: upload, replace
  `BlockDrafterDevice`, drop every sequence's drafter ring. A sequence in flight drafts
  again once its ring has refilled from new taps; until then it decodes plainly. This does
  not move `WeightsVersion`, since the model's output is unchanged.
- Peers are offered a finished version only, as `ready`. Each node runs its own bench and
  gate before activating, because what pays depends on the device (a 5090 and a DGX Spark
  have different verify costs).

## 7. Server and CLI surface

Routes, in the pattern of the other run routes (`AdapterRunRoutes`, `TrainingRoutes`):

```
GET    /amql/drafter-runs
POST   /amql/drafter-runs/{name}            start: model, stages, init, sources, steps, limits
GET    /amql/drafter-runs/{name}            status: stage, step, loss, kept a block, memory plan, bench
GET    /amql/drafter-runs/{name}/log
POST   /amql/drafter-runs/{name}/pause | resume | stop
POST   /amql/drafter-runs/{name}/promote    only a run whose gate passed, unless "force"
DELETE /amql/drafter-runs/{name}
POST   /amql/models/{id}/drafter/rollback
```

Each needs its line in the MCP catalogue. CLI: `amql-cli drafter derive | train | bench`
over the same library, for a container that is not being served. The existing
`block-data` and `train-block` stay until the new path has matched them, then go.
Studio: Simon asked (2026-12-27) for drafter generation to be a stage of the AMQL Studio
pipeline and to be reachable from Studio's Tools menu as well. The page takes a Hugging Face
dataset as the conversations source (the same `hf://datasets/...` picker as the training pages),
so nothing has to be downloaded first, and starts filled with the default below. Both are
built on the server's `/amql/drafter-runs` routes once they exist (step 5), so the Studio,
the CLI and the server drive the same library.

Conversations source (built, 2026-12-27): `drafter train --data` takes local JSONL or
Parquet files or a Hub dataset (`hf://datasets/owner/name`), any number of times. Records
are `messages` (role, content) or `conversations` (from, value); the first user turn is the
prompt and the reply after it the text. A Hub dataset is not downloaded: Parquet is read one
row group at a time, a random group weighed by rows, into a pool of 8,192 records drawn at
random (`RecordSampler`), because datasets are often stored sorted by origin. With no
`--data`, the default is `hf://datasets/allenai/tulu-3-sft-mixture` (ODC-BY: chat, code and
maths replies), leaving out records whose `source` names wildjailbreak, wildguard, coconot or
aya (refusals and other languages); `--skip-source` replaces that list.

### 7.1 Built (2026-12-28)

Built out of order, ahead of steps 4–6, because Simon asked for drafter generation to be a
pipeline stage before the next DGX release. It is the surface only. It changes nothing about
what is known of training quality (step 3) or the 87.6% agreement.

**Routes** (`src/Amql.Server/DrafterRunRoutes.cs`, request in `DrafterRequest.cs`). Each has
an MCP catalogue line.

```
GET    /amql/drafter-runs
POST   /amql/drafter-runs/{name}            the request below; 201
GET    /amql/drafter-runs/{name}            status
GET    /amql/drafter-runs/{name}/log | output
POST   /amql/drafter-runs/{name}/pause | resume | stop
POST   /amql/drafter-runs/{name}/measure    the gate of section 6; 202
POST   /amql/drafter-runs/{name}/promote    refused unless the last measure passed (no "force")
DELETE /amql/drafter-runs/{name}
POST   /amql/models/{id}/drafter/rollback
```

**The request.**
- Fields, in snake case; an unknown field is refused:
  - `model`;
  - `data`, Hub datasets or files under the training folder, with the Tulu default above, and `skip_sources`;
  - `held_out`;
  - `start` (`mtp`, `plain` or `current`), `layers`, `window`, `selector_rank`;
  - `tokens`, `anchor_share`, `greedy_share`;
  - the rate and schedule;
  - `weighting` and `token_loss` (section 4.4);
  - the trainer's memory share;
  - `resume_after_restart` (false by default).
- There is no promote setting. A run never promotes itself: only a `promote` call does, or a pipeline step whose result is `promote` (off by default), after a passing measure.
- An `hfToken` is held in memory for the run only. It is never written.

**A run.**
- It reads the served engine as a guest: hot-training turns that wait for requests, as training does.
- Each trainer step and each greedy reply's 16 decode steps is a turn of its own.
- It writes only to its folder under `<train-runs>/.drafter-runs/{name}`:
  - `container/`, a copy of the served container with its segments hard-linked and the rest copied, where the start is made;
  - `state/`, the trainer state and `progress.json`;
  - `evals.jsonl`, `status.json`, `log.txt` and the `end.json` / `measure.json` / `promotion.json` records.
- Nothing the model serves changes while it trains.
- Pause saves at a step boundary. Stop saves nothing more. Resume goes on from the last save.
- After a restart, a run reads as `interrupted`. It resumes by itself only if its request said so.

**Status** has:
- the state;
- tokens seen of the budget, and anchors trained;
- the held-out curve, with drafts kept a block, per row and given the row before;
- the trainer's anchors a second and the data-making tokens a second, each over its own time;
- the trainer's memory;
- the measure and the promotion;
- a `note` with the agreement figure below.

**Measure.**
- It runs `amql-cli drafter measure` as a child process with a device-memory cap. The child:
  1. writes the trainer state into the run's container;
  2. loads it;
  3. measures engine-against-trainer agreement on the held-out prompts;
  4. benches a fixed set of generic prompts, greedy: plain decode, then the candidate, then the served container's drafter if it has one. Every reply must equal plain decode;
  5. judges the section 6 bars (`BlockDrafterGate`).
- Each figure is recorded with its bar and pass or fail.

**Promote.**
- It is refused if the served container changed since the run started, if the run trained after its measure, or if the model is served from a 4-bit copy rather than its store container.
- Otherwise it adds a version to the model store through the store's update path. The run's container is hard-linked in, and the model is reloaded.
  - It is always a reload (`reloadOnly`), never the store's in-place weight swap. That swap would otherwise be tried when only segments differ (`start: current`), and it has never been run on drafter tensors.
  - While the model reloads, its requests wait.
  - If the reload fails, the store puts the version before back and reloads the model from it. The promote then answers 422 `promotion_rolled_back`, and the run records `promoted: false, rolled_back: true`.
  - The version before is kept for 30 days.
- `rollback` reverts to that version, also by a reload.
- The reply says that the model reloaded, how long requests waited (`outage_ms`), and that only this node changed. Peers are not offered anything.
- **Kept conversations are not carried over.** The reload unloads the model. A kept state is saved to disk only where the model has a disk tier (`--kv-disk`, or `--kv-restart`; the DGX nodes have no disk tier). Even then, a saved state is keyed by a fingerprint of the container folder's files (`KvPageStore.Fingerprint`), and the new version's `index.json` differs. So each conversation's next turn reads its prompt again.
  - After a rollback, the files are version 1's again. States saved from version 1 could then match, but that has not been tried.

**Pipeline.**
- A pipeline step `kind: "drafter"` (`PipelineRoutes.cs`) starts a run with its request, follows it, measures, and promotes only when its `result` is `promote` and the gate passed.
- The step's own request is always sent with `promote: "never"`.
- A gate refusal ends the step as done, naming the failing figures; the pipeline goes on.
- Studio has the stage and a Drafter page, in WPF and on the web; see `docs/amql-studio.md`.

**Where this differs from section 6.**
- *Promotion is a reload, not a hot swap* (the swap is 7.2, next). The engine's `BlockDrafterDevice` is fixed when the engine is built, and woven into its CUDA graphs, scratch buffers and layer taps. Swapping it in one device turn is new GPU code that has never run. A store version and a reload reuse a path that is tested and has rollback built in. The cost is the outage of a model reload.
- *Measure loads a second copy of the model* in a child process. It does not wait for requests, and it is refused when the device lacks room for it. On a node where the served model fills the device it cannot run; that node needs a measure inside the served process, which is not built.
- *The bench is not run on the served engine.* LoRAs the served model applies are not in the child.

**Known, and stated in Studio.** The engine and the trainer agreed on 87.6% of drafts at
the last check (10,003 of 11,424), below the 97% bar. So today every measure fails its
agreement figure and promotion is refused. The gate is not loosened for it. The cause was
found on 2026-12-29 (section 8, "The engine-against-trainer gap found"): the two sides read
taps from differently chunked prefills. From the same taps they agree on 97.6%.

**Tested on the CPU.**
- `DrafterRunRoutesTests`:
  - the request's checks;
  - a run through a CPU device that trains the tiny drafter: pause at a step boundary with the state written, resume, finish, the status figures, list, delete;
  - stop, then resume;
  - the served-engine device refusing a model served on the CPU;
  - a failing measure refusing promotion with `gate_not_passed`;
  - a passing measure promoting a new store version that is served at once, the version before untouched, and rollback to it.
  - a promotion whose reload fails (a segment missing from the candidate): 422, the version before serving again, its files unchanged, nothing to roll back;
  - the promote reply's reload and kept-conversation text, and the two versions' fingerprints differing;
  - a whole run to a passing measure with no promote call, leaving the served container's files (its drafter's included), the host and its weights version as they were.
- `LinkedCopyTests`: attaching to the copy leaves the original's bytes as they were.
- `BlockDrafterRunTests`: pause, stop and resume of the run itself; the producer running out of data; the conditional rates; the gate's bars, with today's figure failing.
- `ServerPipelineTests`: the drafter step promoting, measuring only, the gate refusing, failing, pausing, a refused promotion, stopping, and parsing.

**Not run** (they need the GPU, which was not used for this work):
- `ServedDrafterDevice` on a CUDA engine: the guest turns while requests are served, the trainer's memory cap, the start made in the copy;
- `drafter measure` on any model;
- the greedy replies split into turns in `BlockTapSource`;
- a promotion's reload of a model with a block drafter on CUDA;
- the hard links on the DGX nodes' filesystem.

The training folder and the model store must be on one filesystem, or the run refuses to
start (`link_refused`).

### 7.2 Next: the swap in one device turn (not built)

Section 6 asks for the swap in one device turn. It was left out of 7.1 because it is
GPU-only code on the serving path, and it could not be tested while the GPU was in use
(TODO.md, "Serving"). What was found:

- **Where the drafter lives.** `GpuEngine._block` (`BlockDrafterDevice`) is readonly, set when the engine is built, and only the CUDA engine has one. Its buffers are written into the decode graphs, its scratch and the layer taps.
- **The plan.** Leave the object and its pointers as they are, and put the candidate's bytes into its buffers.
  - The candidate needs the same structure: layers, widths, taps, block, window, selector rank and weight formats.
  - Build the candidate's matrices into a shadow (as `PreparePatch` builds the scopes it replays), check that each one has the size and form of the one it replaces, then copy device to device in one turn.
- **Why the existing patch cannot be reused as it is.** `PreparePatch` / `ApplyPatch` replay only matrix leaves (`Matrix`, `Concat`, `Stack`). They decline a tensor read outside a leaf, and a trained drafter changes several of those: its RMS norms (`Norm`), the conv bases (`Vector`), and the inverse frequencies only if the policy's rope changes. So the swap needs these as leaves too, or a copy of its own for the drafter's few vectors.
- **Rings.** Each sequence's drafter caches (`BlockK/V`, from `BlockBase`) were made by the old K/V projections. They must be dropped in the same turn, and the ring refilled from new taps before the sequence drafts again. Until then it decodes plainly.
  - A stale ring would not change output, since every draft is verified, but it would lower speed and confuse the bench.
  - `WeightsVersion` does not move, because the model's output is unchanged.
- **Tests, all on CUDA:**
  1. drafts after a swap are verified as before;
  2. every reply equals plain decode token for token, before and after;
  3. a swap during a running reply is safe;
  4. a rollback swap restores the earlier tensors byte for byte, read back from the device.
- Then promotion and rollback call it in place of `reloadOnly`, and keep the store version so that a restart serves the same drafter.

## 8. Order of work and what decides each step

| # | Work | Decided by |
|---|---|---|
| 1 | Reference study (3.3) | report in this document |
| 2 | Rectangular attention, validity weights, memory plan (4.3, 4.2 loss) | gradient tests; anchors a step on the 5090 |
| 3 | Streamed taps and the three sources, CLI first (4.1, 4.2) | held-out drafts kept a block against tokens seen, to 5M tokens or more |
| 4 | Derive candidates and the short tournament (3.2, 3.4) | which start wins, and by how much |
| 5 | Server run, sharing, gate, promote, rollback, hot swap (4.5, 6, 7) | a run on a throwaway model on the 5090, requests served throughout. Surface built 2026-12-28 (7.1) with promotion by reload, not hot swap; the GPU run not done |
| 6 | Selector (5) | drafts kept a block with and without |
| 7 | Peers (6) | after Simon has seen 5 |

Step 3 is the decisive one. The bar is the reference drafter on the same held-out set,
through the engine (`drafter score`). As first written it was "well past 1.33 drafts kept",
a figure from other prompts, with RadixArk's 4.2 tokens a step on one code prompt as the
target. Neither was measured on equal terms; the measurement below corrects that. If a
trained drafter keeps less than 0.8 of the reference's drafts a block, the limit is not
data alone and the design needs another look before the server work.

### Step 3 measured (2026-12-28)

**Built.** `amql-cli drafter train` (CLI first; the server source is step 5) runs 4.1 and
the first two sources of 4.2 in one process on the 5090. A producer makes sequences on the
engine and a trainer consumes them from a host buffer (`BlockStream`, BF16 taps, 4 GB, oldest
out; each sequence drawn a limited number of times). `BlockTapSource` makes them: a greedy
reply to a dataset prompt, or a dataset reply through the chat template in one prefill. The
model's top token at every position comes from the captured final residual, scored by the
trainer's own head (the second option of 4.2). `BlockDrafterRun` is the loop: warm-up, then
cosine on the tokens made against the token budget, a held-out score every 250K tokens, and
the trainer's state saved every 1,000 steps (`--resume`).
Three changes came out of running it:

- **The engine is told the trainer's share.** The engine sizes its dense cache and how many
  expert stacks stay on the device from its working reserve. The run raises that reserve by
  the trainer's share (`--train-memory-gb`, default 8), so 71 of 80 expert stacks went to
  pinned host memory. Before that the engine filled the 22 GB cap and the first step had no
  room. The trainer's backend is then capped at what is left less a headroom, and its cached
  blocks are trimmed before each sequence is made. Without that, they grew into the room
  the engine's next sequence needed.
- **Anchors are a share of positions** (`--anchor-share`, default 0.25). Each sequence
  keeps a random quarter of its positions as anchors. The held-out set keeps every position.
  With every position, training was the slow side, at about 17 hours for 5M tokens. With a
  quarter, making the sequences is the slow side, so every token is still seen once.
- **Held-out prompts** are 32 first user turns from the dataset, left out of the stream. They
  are not the first attempt's prompts.

**The run.** Qwen4 on the 5090, `--gpu-memory 22`, starting from the MTP conversion
(3 layers, 16 gated heads of 256, MLP 4,608, window 2,048, block 8). Data: the default Tulu
mixture streamed from the Hub, 18 row groups read; a quarter of the tokens came from greedy
replies and the rest from dataset text. 5,000,180 tokens and 689,764 anchors were trained
in 17,140 steps (about 40 anchors a step) over 6 h 37 min, about 12,600 tokens a minute.
Device memory: the trainer had 4.13 GB, as planned, and the engine held 15.2 GB of its cap.
Held-out scores (32 greedy replies, 48 anchors each):

| Tokens seen | Held-out loss | Drafts kept a block | Rows 1…7 kept (%) |
|---|---|---|---|
| 0 | 11.82 | 0.00 | 0 0 0 0 0 0 0 |
| 250K | 6.44 | 0.32 | 25 5 1 0 0 0 0 |
| 500K | 6.10 | 0.41 | 31 8 2 1 0 0 0 |
| 1M | 5.63 | 0.60 | 38 14 6 2 1 0 0 |
| 2M | 5.14 | 0.83 | 45 20 10 5 2 1 0 |
| 3M | 4.73 | 0.95 | 48 24 13 6 3 1 0 |
| 4M | 4.48 | 1.08 | 51 27 15 8 4 2 1 |
| 5M | 4.30 | 1.24 | 56 31 19 10 5 3 1 |

**What it says on its own.** Kept drafts rise by about 0.2 for each doubling of tokens, from 1M
to 5M, with no sign of levelling off, although the learning rate had decayed to its floor by
the end. So more data does help: the first attempt's limit (277K tokens, memorised) was real.
Section 8 compared this result against RadixArk's 3.2 drafts kept on the code prompt, and
against a 1.33 measured on other prompts. Neither is a fair comparison. Its author, reviewing
the run, pointed out that RadixArk keeps only about 55% of first drafts on prose. So the
references were measured on the same held-out set before anything was redesigned.

**The references on the same held-out set** (2026-12-28). `amql-cli drafter score` scores any
attached drafter through the engine's own `Draft`, so a pair table takes part. It uses the same
32 prompts and the same anchors (the greedy replies decide them). `drafter train --score`
also compares the engine's drafts with the trainer's (section 6's check).

| Drafter | Drafts kept a block | Rows 1…7 kept (%) | Each row given the one before (%) |
|---|---|---|---|
| r1 (5M tokens), engine | 1.25 | 55 32 19 10 5 2 1 | 55 57 61 53 47 50 50 |
| r1, trainer | 1.24 | 56 31 19 10 5 3 1 | |
| RadixArk's, engine | 3.22 | 77 60 49 41 36 31 28 | 77 77 82 84 87 87 90 |
| First attempt's converted drafter | — | | |

- r1 keeps **0.39** of what RadixArk keeps on equal terms, so the gap is real. The doubt was
  reasonable, but RadixArk does not keep little more than 1.24 on this chat, maths and prose
  set: it keeps 3.22.
- The difference is in the later rows. r1 is right about 55% of the time at every row, whatever
  came before. RadixArk is right 77% of the time on the first row, and more often the further a
  block has held (90% at row 7). Its later rows follow from its earlier ones; r1's do not.
- Engine against trainer for r1: 9,427 of 10,752 drafts (87.7%) and 677 of 1,536 whole blocks
  are the same, and the kept rates agree (1.25 against 1.24). The first attempt's check had 83 of
  84 the same, over far fewer anchors. r1 was written in BF16, so 4-bit projections are not
  the cause. The cause was not looked for.
- The first attempt's converted drafter could not be scored: `D:/Temp/block-data` no longer
  exists.
- RadixArk's greedy replies came to 21,156 tokens against r1's 21,561. The engine was laid out
  differently (r1 was scored with the trainer's memory reserve, so more experts sat in host
  memory), and a few replies came out differently. Most anchors are the same; not all.

**Speed on the 5090** (`bench --draft 7 --steps 256`, 22 GB cap; every run matched plain decode
token for token). Plain decode here is about 150 tok/s against 240 in block-drafter.md. The
cap moved the n-gram table into host memory, so these speeds compare the three drafters with
each other only, not with that document's figures.

| Prompt | Plain | r1, best fixed | r1, server pacing | RadixArk, best fixed | RadixArk, server pacing |
|---|---|---|---|---|---|
| Python date parser (code) | 149.6 | 161.5 (2 drafts, 2.01 a step) | 168.8 (1.92) | 235.1 (3 drafts, 3.37) | 243.5 (4.76) |
| Lighthouse story (prose) | 150.0 | 134.8 (1 draft, 1.34) | 141.4 (1.31) | 158.2 (1 draft, 1.55) | 161.2 (1.71) |

The prose figures confirm the review's: RadixArk keeps 55–58% of first drafts on the story and
makes 1.55–1.90 tokens a step. On code r1 pays a little (+13% with pacing). On prose it costs
6%, which the gate would reject.

**The decision rule.** The review set it: if r1 kept at least 0.8 of RadixArk's drafts a block
on the held-out set, the method would stand and steps 4–6 would follow; otherwise, two 1M-token
runs on r1's stream and seed, then stop. At 0.39 it is the second. Section 8's bar is
corrected below either way: the reference drafter on the same held-out set.

**What the reference was trained with.** RadixArk's model card for the Qwen4 drafter gives
no training recipe. The nearest public one is SpecForge's DFlash 2 example for
Qwen3.6-27B:

- 512 anchors a step, up to 100K steps with 4 steps of accumulation (both caps);
- learning rate 6e-4 with 4% warm-up;
- ShareGPT-style "perfectblend" conversations up to 8,192 tokens;
- the target's activations captured online, as here.

If RadixArk used something like it, their drafter saw two to three orders of magnitude more
anchors than r1's 5M tokens. That is a guess from a different model's recipe, not a
measurement. It is the plainest explanation for the 0.39, and nothing here rules it out.

**The two 1M-token runs.** Both used r1's stream, seed and held-out set (21,561 tokens, the
same 1,536 anchors), measured by the trainer's eval:

| Tokens | r1 (MTP start, cosine over 5M) | r2 (own-shape `plain` start, cosine over 5M) | r3 (MTP start, constant rate) |
|---|---|---|---|
| 250K | 0.32 (loss 6.44) | 0.18 (7.10) | 0.29 (6.80) |
| 500K | 0.41 (6.10) | 0.23 (6.86) | 0.42 (6.18) |
| 750K | 0.52 (5.80) | 0.30 (6.58) | 0.52 (6.05) |
| 1M | 0.60 (5.63) | 0.34 (6.38) [24 6 2 1 0 0 0] | 0.57 (5.84) [36 14 5 2 1 0 0] |

- **The own-shape start is worse, not better.** It is 5 layers, 16×128 heads and an MLP of
  6,144 (about RadixArk's shape), from random projections. At 1M it keeps 0.34, against 0.60
  for r1, and its loss is 0.75 higher. The MTP start's head start is worth more at this
  scale than the shape. A shape that is closer to RadixArk's does not close the gap in 1M
  tokens.
- **A constant rate changes nothing that can be seen.** At 1M, r1's cosine over 5M is still
  at 0.91 of the peak rate, so r1 and r3 ran at nearly the same rate. Their 0.60 and 0.57 are
  within the noise of one seed. This run cannot say whether the cosine's later decay cost r1
  anything past 1M.
- **Neither explains the 0.39.** Both point to the amount of training, not the starting
  point or the schedule, as the thing left to test. Testing it means a run far longer than
  5M tokens, which is a decision for Simon. Steps 4–6 have not started, as the review
  required.

The runs are in `D:\Temp\drafter-gen\runs\r2-plain` and `r3-mtp-const`, with consoles
beside them. They took 106 and 73 minutes.

**Not measured.** Run-to-run noise (one seed each). The 1,536 anchors put a step of 0.02–0.03
in kept drafts within noise. `BlockTapSource`, `BlockDrafterRun`, `drafter score` and
`attach --block-plain` have no unit tests; only these runs exercise them. (The cause of the
12% engine-against-trainer difference was found later; see below.) r1's state is kept in
`D:\Temp\drafter-gen\runs\r1\state` (2.3 GB).

### The engine-against-trainer gap found (2026-12-29)

The gap is in the taps, not in the drafter: the trainer computes the engine's drafter. The
engine computes the same positions' taps differently in one prefill of the whole sequence
(what training reads) and in a prefill to each anchor (what the engine's draft reads).
`drafter train --score --score-taps [--score-exact]` makes the engine's draft once for each
anchor and the trainer's from four tap sets: the stored ones (whole prefill, BF16); the
same prefill in f32; the prefill to the anchor in f32; and that prefill rounded to BF16. Run
r1 (step 17,140), 32 held-out replies, 1,536 anchors, 10,752 drafts:

| KV, prompt passes | Stored | Whole, f32 | To each anchor, f32 | To each anchor, BF16 | Taps apart |
|---|---|---|---|---|---|
| NVFP4, BF16 GEMMs (as trained) | 87.6% | – | – | – | – |
| f32, BF16 GEMMs | 92.0% | 92.0% | 97.6% | 97.6% | 16.7% |
| f32, f32 (`ExactPrefill`) | 92.0% | 98.7% | 98.8% | 98.8% | 1.6% |
| NVFP4, f32 (`ExactPrefill`) | 87.8% | 92.9% | 97.6% | 97.7% | 11.4% |

"Taps apart" is the relative RMS between the prefill to each anchor and the whole prefill,
over the positions each anchor's window reads. The first row is the 2026-12-28 score, which
had 34 examples. The f32-KV, BF16-GEMM row also had the two long examples (1,585 anchors).
An exact prefill of the 3,000-token one failed in the expert kernels (`-101`, the grouping
kernel's shared memory), so the exact rows leave both long examples out.

- **Tap precision is not a cause.** BF16 against f32 taps changes nothing: 92.0% and 92.0%;
  97.6% and 97.7%.
- **Chunking is.** Once the trainer reads the taps the engine's draft read, agreement is
  97.6–98.8%. With f32 KV and f32 prompt passes, every row-1 difference left has a margin
  under 0.035: true near-ties. With NVFP4 KV the largest is 0.10 (0.23 from BF16 taps).
  By row, NVFP4 KV and taps to each anchor, f32:
  98.8 98.3 97.9 97.8 97.3 96.9 96.6%.
- **Two engine numerics depend on how a sequence is cut into chunks.** Neither is a fault
  in the trainer.
  - Prompt GEMMs round activations to BF16 from 9 rows a chunk (`GemmFrom`); shorter chunks
    and decode steps stay f32. The prefill to an anchor ends in a short chunk, which the
    whole prefill does not have. `ExactPrefill` removes this part: taps apart falls from
    16.7% to 1.6%.
  - With NVFP4 KV, where the chunks fall decides which earlier keys a position reads
    rounded. This part stays with `ExactPrefill` (11.4%).
- **What the gate should follow.** The agreement check asks whether the trainer computes the
  engine's drafter, so both sides should read the same taps: the engine's own at each
  anchor. Read that way, r1 is at 97.6% as trained (NVFP4 KV), just over the 97% bar,
  which is not moved. `drafter measure` still gives the trainer the stored taps, so it
  still reports about 88% until that changes. Whether to change it is the reviewer's call.
- **What training should read.** In serving, the drafter's context for a reply comes from
  decode steps and verify passes: 1–8 rows, f32 products, every earlier key rounded to
  NVFP4. Training reads taps from one large prefill with BF16 products. The two differ by
  11–23% relative RMS. That probably costs kept drafts, but it is not measured. Tapping
  for training the way serving taps is a separate change, and needs the `-101` above fixed
  first.

**Decided and built (2026-12-29).**
- **The gate compares from the engine's taps.** `DrafterJob.Agreement` gives the trainer the taps of
  the engine's prefill to each anchor, the ones its draft read. It also reports how far the taps
  of one prompt pass over the whole sequence (training's with `--taps whole`) are from them:
  `taps_apart` in `measure.json` (with `taps_apart_from: "whole"`), and a `taps:` line in the CLI.
  That figure is shown, not gated, whatever taps the run trained on. The 97% bar is unchanged.
- **Where training's taps come from** is `--taps` (`BlockTapMode`):
  - `whole`, as before;
  - `exact`, one prefill with f32 products;
  - `serving`: the prompt's taps from its prefill as served, a greedy reply's from its own
    decode steps (`GpuEngine.BlockStepTapProbe`), and a text's reply from passes of a verify's
    rows. This is free for greedy replies and slow for texts, which need many small passes. The
    prompt pass is a plain prefill: on a node serving with 4-bit prompts (`prompt_precision`), or
    with the chunk tuner, it is close to what serving does but not exactly it.
- **The `-101` is fixed.** An f32 prompt chunk longer than one expert grouping now runs as pieces
  of rows (`amql_moe.cu`).
- **Not measured yet: whether serving taps train a better drafter.** The A/B is two 500K-token
  runs from the MTP start with the same seed, greedy replies only, one on `whole` taps and one on
  `serving`, each scored by the engine's drafts kept a block. It is scripted in
  `D:\Temp\drafter-gen\ab\run-ab.sh` to run overnight.

Outputs: `D:\Temp\drafter-gen\runs\score-r1-f32kv.txt`, `score-r1-taps-f32kv.txt`,
`score-r1-taps-exact-f32kv.txt` and `score-r1-taps-exact-nvfp4kv.txt`.

## 9. Open decisions for Simon

- Whether serving traffic may ever be a training source (4.2). The design has it off and
  works without it.
- Whether a passing run promotes itself or always waits for `promote`. The design waits.
- The gate's margins (3% over the drafter in service, 10% over plain decode).
