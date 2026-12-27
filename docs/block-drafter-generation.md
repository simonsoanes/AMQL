# Generating a block drafter for a container

Design, 2026-12-27. Not built yet. It extends [block-drafter.md](block-drafter.md), which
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
token. Defaults: 3 layers, block 8, window 512, conv group 16, top-k 16, rank 0 until the
selector stage. Taps: by default five spaced through the second half, and always including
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
A Studio page is not part of this.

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

## 9. Open decisions for Simon

- Whether serving traffic may ever be a training source (4.2). The design has it off and
  works without it.
- Whether a passing run promotes itself or always waits for `promote`. The design waits.
- The gate's margins (3% over the drafter in service, 10% over plain decode).
