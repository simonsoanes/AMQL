# Block drafter

A drafter that drafts a whole block of tokens in one pass (DFlash 2's design). It has no
embedding or head of its own: it reads the model's.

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

## Containers

```
amql-cli attach <container> --drafter <DFlash 2 checkpoint> [--format nvfp4]
```

The facts are recorded as `block_draft` on a `block_drafter` component; the tensors go in
`drafter.block`. Without `--format`, the weights stay as stored. With it, the projections
are rounded to 4 bits, and the pair table, norms and conv bases stay as stored. When a
container has a block drafter it drafts instead of the MTP layer. `AMQL_BLOCK_DRAFTER=0`
uses the others. An int8 head is run over 9 rows so it takes the GEMM rather than the
GEMV, which slows with every row (`AMQL_BLOCK_HEAD_PAD=0` turns that off).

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

The server starts a reply at its most drafts (4) for a block drafter, since a block costs
the same however many drafts are taken. It then paces and cuts on the drafter's confidence
as for any other drafter.
