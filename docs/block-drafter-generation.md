# Generating a block drafter for a container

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

Not in the first version: a soft target (KL to the model's top-k distribution). It is the
next thing to try if held-out loss stalls with data still streaming.

### 4.5 Sharing the device

Training and its producer run as guest turns with `training: true`: they wait while any
request is in flight and resume at once, as hot LoRA training does. If the model's weights
change during a run (a LoRA applied or removed, the container updated) the run ends, as hot
training does.

## 5. Selector (pair table)

RadixArk's drafter picks a path through each row's top-k with a low-rank pair table; ours
has none because the trainer refuses rank > 0. After the layers are trained and frozen:

- `successor_codebook` starts at zero, so the selector starts as no change.
- With the true previous token (teacher forcing), a candidate's score is its logit plus
  Σ_r pred[prev][r] · h[r] · succ[cand][r]; the loss is cross-entropy over the row's top-k
  where the target is among them. Only valid rows (4.2) count.
- It trains the two codebooks and the hidden projection only, on cached top-k logits and
  rows, so it is cheap.

This stage is kept only if it raises drafts kept a block on the held-out set.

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

## 8. Order of work and what decides each step

| # | Work | Decided by |
|---|---|---|
| 1 | Reference study (3.3) | report in this document |
| 2 | Rectangular attention, validity weights, memory plan (4.3, 4.2 loss) | gradient tests; anchors a step on the 5090 |
| 3 | Streamed taps and the three sources, CLI first (4.1, 4.2) | held-out drafts kept a block against tokens seen, to 5M tokens or more |
| 4 | Derive candidates and the short tournament (3.2, 3.4) | which start wins, and by how much |
| 5 | Server run, sharing, gate, promote, rollback, hot swap (4.5, 6, 7) | a run on a throwaway model on the 5090, requests served throughout |
| 6 | Selector (5) | drafts kept a block with and without |
| 7 | Peers (6) | after Simon has seen 5 |

Step 3 is the decisive one: if kept drafts a block do not climb well past 1.33 as tokens
grow, the limit is not data and the design needs another look before the server work.
The figure to reach on Qwen4 is RadixArk's 4.2 tokens a step and 423 tok/s on the code
prompt (5090).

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

**What it says.**

- Kept drafts rise by about 0.2 for each doubling of tokens, from 1M to 5M, with no sign of
  levelling off, although the learning rate had decayed to its floor by the end. So more data
  does help: the first attempt's limit (277K tokens, memorised) was real.
- By the measure section 8 sets, the step is not passed. At 5M tokens the drafter keeps 1.24
  drafts a block, which is not well past the first attempt's 1.33. That 1.33 was measured on
  other prompts, so the two figures are close, not exactly comparable. RadixArk's 4.2 tokens
  a step is 3.2 drafts kept. Carrying the rate on (an extrapolation, not a measurement), that
  would take about eight more doublings, over a billion tokens, which this way of making
  data cannot reach on one device. The design needs another look before the server work.
- Training loss in the log (weighted, a mix of text and greedy) ended at 2.3–3.3 against
  4.30 held out. No sequence is drawn more than a few times, so this is unlikely to be
  memorisation. More likely the agreement weights leave the easier rows of dataset text.
  That is a guess: held-out loss on dataset text was not measured.
- Things to look at, none tried:
  - The drafter's size: 3 gated layers with MLP 4,608, against RadixArk's 5 layers with a
    dense MLP of 6,144 and heads of 128 (3.3).
  - The soft target of 4.4, which is the next thing to try if held-out loss stalls.
  - A larger share of greedy replies.
  - A higher learning rate, or a schedule that does not decay over the budget.

**Not measured.** Engine speed with this drafter (it was not attached, so there is no tok/s
and no engine-against-trainer check). The first attempt's drafter and RadixArk's on this
held-out set. Run-to-run noise (one seed). The 32 prompts give 1,536 anchors, so a step of
0.02–0.03 in kept drafts is within noise. `BlockTapSource` and `BlockDrafterRun` have no
unit tests; only this run exercises them. The trainer's state is kept in
`D:\Temp\drafter-gen\runs\r1\state` (2.3 GB).

## 9. Open decisions for Simon

- Whether serving traffic may ever be a training source (4.2). The design has it off and
  works without it.
- Whether a passing run promotes itself or always waits for `promote`. The design waits.
- The gate's margins (3% over the drafter in service, 10% over plain decode).
