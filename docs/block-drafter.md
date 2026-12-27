# Block drafter

A drafter that drafts a whole block of tokens in one pass (DFlash 2's design). It has no
embedding or head of its own: it reads the model's.

## CLI generation

`amql-cli generate` automatically uses an attached block drafter for greedy
single-GPU replies with row-invariant verification. Each draft must match
the target model's top token. A mismatch leaves the target logits ready
for the next step. Sampling, tracing, steering, `--logits` and `--logprobs`
keep the single-token loop. Set `AMQL_MTP_DRAFTS=0` to compare that loop
on the same prompt without unloading the drafter.

Use `bench --draft 7 --steps 512 --chat "your prompt"` to compare plain
decode with fixed draft counts and automatic selection. The last column
shows how many tokens match plain decode before the first difference.
Measure several kinds of replies. Regular JSON usually accepts longer
blocks than free-form writing.

## What it reads and keeps

- **Taps.** At every position the model keeps, the mixer input of a few of the model's
  layers is copied out: the gated residual's read on a model with hyper-connections, or the
  residual as the layer receives it otherwise. A checkpoint's `target_layer_ids` name the
  layers whose *completed output* it reads, so the tap is at the layer after each one.
- **Context.** The taps' concatenation goes through `fc`, then `hidden_norm`. From that, each
  drafter layer keeps a key (k_norm, then rotary at the row's position) and a value. Context
  rows do not pass through the layers.
- **Caches.** Each sequence has a ring of `3 × window + block` rows per layer, in the
  engine's KV format. Its first row stands for `BlockBase`. When the ring is full, the last
  window of rows moves to the front. A long prompt chunk keeps only its last window.

## A draft

1. The block's rows are the token chosen last, then `block − 1` mask tokens, embedded with
   the model's table.
2. Each layer: RMS norm, then the conv taps for this layer (`kernel_projection`). The
   attention runs between the two halves of a two-tap convolution. The block's rows attend
   causally over the ring and over each other. The MLP has its own conv in the same pattern.
3. The rows after the first go through the final norm and the model's head; each keeps its
   best `top_k` candidates.
4. A low-rank pair table picks one path, row by row. A candidate's score is its logit plus
   `Σ_r pred[prev][r] · h[r] · succ[cand][r]`. `h` is the selector's projection of the row,
   and `prev` is the token picked before it (the anchor before the first).

Every draft is verified, so a draft only changes speed, never output.

Replies running together can be drafted for in one pass (the model's `draft_together` setting; off on automatic), and the drafter keeps up through plain steps
([batched-speculation.md](batched-speculation.md#drafting-together-with-a-block-drafter-2026-12-23)).

## Containers

```
amql-cli attach <container> --drafter <DFlash 2 checkpoint> [--format nvfp4]
```

The facts are recorded as `block_draft` on a `block_drafter` component; the tensors go in
`drafter.block`. Without `--format`, the weights stay as stored. With it, the projections
are rounded to 4 bits, and the pair table, norms and conv bases stay as stored. When a
container has a block drafter it drafts instead of the MTP layer. `AMQL_BLOCK_DRAFTER=0`
uses the others. An int8 head is run over a block's rows or over 9, which takes the GEMM
rather than the GEMV: the faster is found by timing both at load, since an RTX 5090 is
quicker padded and a DGX Spark takes 4.3 ms padded against 2.3 ms
(`AMQL_BLOCK_HEAD_PAD=1` or `0` decides instead). On a device of 64 GB or more the drafter
reads a 4-bit copy of an int8 head, 1.3 ms on a DGX Spark, at the cost of half the head's
memory (`AMQL_BLOCK_HEAD_FP4=1` or `0`). Drafts are checked against the model's own head,
so replies do not change; on the 5090 as many drafts held (47% against 49% on code, 99%
against 98% on JSON) and the copy was no faster, so it is not used there.

## Measured (5090, Qwen4-35B-A3B NVFP4, RadixArk's DFlash 2, greedy, 256 tokens)

Every run matched plain decode token for token.

| Drafts a step | Python date parser | Story |
|---|---|---|
| none (plain) | 240.7 tok/s | 232.8 tok/s |
| 3 | 415.9 (3.51 a step) | 217.0 (1.82) |
| 4 | 426.6 (4.20) | 194.1 (1.88) |
| 7 | 375.9 (5.45) | — |
| server pacing | 400.7 (3.46) | 247.2 (1.55) |

These figures use the drafter's projections at NVFP4 (draft 1.3 ms). Kept at BF16, the
draft took 1.7 ms and acceptance was about the same. With the head's 7 rows on the GEMV,
it took 2.5 ms. The model's MTP drafter keeps the same share of the story's first drafts
(54%), so greedy prose is simply hard to draft. A verify grows from 4.1 ms (1 row) to
12.5 ms (8 rows), which is what limits a block of 7.

**How many drafts are checked.** The block costs the same however many drafts are taken, so
the server asks for all of them every step and decides only how many to check
(`DraftPace.Whole`): the first four while the drafter gives them, along with all before them,
at least a 35% chance of holding, and any past those at 70%, since their rows cost about
twice as much. A draft is worth its row while its chance is above the tokens the row's time
would give anyway. The table's "server pacing" is the rule before (at most 4 drafts, fewer
after misses, 45%), which suits a drafter that pays for each draft.

Verify time by rows on the model above, in ms: RTX 5090 4.2, 4.9, 5.8, 6.5, 8.1, 9.7 for 1 to
6 rows; DGX Spark about 15 for one, 2.6 for each further row up to 5, about 40 at 7.6 rows
(from the live server's own counters), with 7 a step outside the verify.

The rule was chosen by replaying four recorded replies (two code, two prose) against those
times. On the RTX 5090, in tok/s (`bench --draft`, "auto"; every reply the same as plain
decode's; runs vary by about 4%):

| Reply | Before | Now |
|---|---|---|
| Python date parser | 412.8 | 430.3 |
| C# downloader | 401.4 | 441.4 |
| Bridge (prose) | 255.6 | 284.3 |
| TypeScript hook, not used in choosing | 361.0 | 367.3 |
| Climates (prose), not used in choosing | 286.2 | 283.0 |

So the gain on this card is mostly on the replies the rule was chosen on; on the other two
it is within the noise. On the DGX Spark the replay predicts +12% (its figures for the old rule, 110.6 and 63.6,
match the 110 and 63 measured there). Not measured there yet.

## A block drafter of our own, from the model's MTP layer

A model with no block-drafter checkpoint can still get one: start from its own one-token
drafter (its MTP layer), then train it on the model's own replies.

```
amql-cli attach <container> --block-from-mtp [--layers 2] [--window 512] [--taps t,…] [--experts 8]
amql-cli block-data <container> --prompts benchmarks/drafter/train-prompts.txt --out <dir> [--max-tokens 768]
amql-cli train-block <container> --data <dir> [--steps 10000] [--anchors 32] [--lr 3e-4]
amql-cli train-block <container> --data <dir> --check 6
```

- **`--block-from-mtp`** writes a block drafter whose layers each start as a copy of the MTP
  layer:
  - **Attention.** Copied as it is, including a gated output and partial rotary.
  - **MLP.** A dense MLP: the shared expert at half, plus the `--experts` routed experts with
    the largest router rows at 1/top-k each. A dense MTP MLP is copied as it is.
  - **Convolutions.** They start as the identity, and `fc` reads the deepest tap alone.
  - **Pair table.** There is none (rank 0), so each row's draft is its best token.
  - **Norms.** Norm offsets are folded into the weights.
  - **Taps.** By default, five spaced through the model's second half (layers 20–36 on a
    40-layer model).
- **`block-data`** has the model answer each prompt greedily. It then runs prompt and reply
  through one prefill with every chunk tapped, and writes the tokens and taps (BF16, 20 KB a
  token on Qwen4).
- **`train-block`** trains every drafter tensor with AdamW. The model's embedding and head are
  frozen.
  - Each step draws one sequence and its anchors in the reply. Each anchor's attention is its
    last window of context, then its block, in one causal windowed sequence, so it sees what
    a draft sees.
  - The loss is cross-entropy against the model's own next tokens, row j weighted
    exp(−(j − 1)/7).
  - The trained drafter is written over the container's.
  - Keys and values are rounded as the engine stores them: in the model's KV format (f32,
    FP16, or NVFP4 rows with a per-head f32 scale, E4M3 block scales and E2M1 codes), after
    the key norm and rotation. The gradient passes straight through the rounding.
    `--kv-format` overrides the format.
  - `--check` compares the trainer's drafts with the engine's at held-out anchors. The engine
    goes first and the trainer reads the engine's own taps.
- The drafter's own cache follows the model's KV format: f32 rows, NVFP4 rows, or with the FP16
  format every row FP16. Before 2026-12-18 it was NVFP4 under the FP16 format too.
- The KV rounding is tested against the engine's cache: the engine's attention prep writes
  keys and values in each format, and the decoded bytes must equal training's rounding
  exactly (`KvRoundTests`), the CUDA rounding the managed one too.
- The training forward is tested against a double-precision reference written from the
  engine's kernels. That covers the conv layout, gated heads, partial rotary, the window and
  grouped KV heads. Its gradients are tested against central differences for every tensor,
  and CUDA against the CPU (`BlockDrafterTrainerTests`).

### What it reached on Qwen4 (2026-12-18)

- **Data.** 535 prompts, 277,538 tokens of the model's replies. Generation took 19 minutes on
  the 5090.
- **Training.** 10,000 steps of 32 anchors, 0.09–0.11 s a step, about 18 minutes.
  - Held-out loss went from 11.7 to 4.27. The first figure is close to uniform over the
    vocabulary, so the MTP weights gave little head start.
  - The drafts kept a block went from 0 to 1.33 (first row 52%).
  - Training loss fell to 1.9, so this much data is memorised.
- **Engine against trainer.** 83 of 84 drafts were the same at held-out anchors; the one
  difference was a near-tie.
- **Bench** (the code prompt, 5090, lossless throughout):

  | Drafter | Best | Tokens a step |
  |---|---|---|
  | Plain decode | 235 tok/s | 1 |
  | Converted and trained | 217 tok/s (server pacing) | 1.43 (1 draft), 1.68 (4 drafts) |
  | RadixArk's | 423 tok/s (4 drafts) | 4.20 |

  So at this scale the converted drafter costs more than it saves. RadixArk's stays the one
  to use for Qwen4.
- **Closing the gap** would take more data first: a few hundred thousand tokens are memorised
  within one pass. Many millions of tokens of taps means hundreds of GB on disk, or taps made
  on the fly beside training.
- **Memory.** Sixty-four anchors a step filled the 5090's memory, so the default is 32. The
  attention kept each anchor's [heads, window + block]² scores for its backward. Since
  2026-12-27 it keeps [heads, block, window + block] (the block's queries only), 45 MB an
  anchor instead of 1.12 GB at window 2048 ([block-drafter-generation.md](block-drafter-generation.md#43-the-trainers-memory)).
