# Batched speculative decoding (MTP under load)

Status: implemented and verified (2026-12-05). Goal: bring the MTP decode speedup
(2.1× prose, 4.4× predictable for a lone reply) to **concurrent** serving, not just
a lone reply. Companion to `docs/nvfp4-moe-perf.md`.

## Result

`BatchedSpeculationTests` (zoo, exact f32): a batched verify that rejects its draft
row reproduces plain batched steps on every family (llama, qwen3, qwen3_5-gdn,
qwen3_moe, olmoe, qwen4_exp-gdn-tiny, qwen4_exp-mtp-tiny), and a real
draft/verify/accept loop is lossless. On the real `Qwen4-35B-A3B-nvfp4-gptq`
(RTX 5090), **3 concurrent replies: plain 155 → speculative 222 tok/s (1.43×),
85% of drafts kept, lossless** (48 tokens each). Fewer replies get more draft room
and a larger gain; a full batch of `MaxBatch` falls back to plain steps.

## The precision cap (load-bearing)

A verify scores every draft row in one pass. Plain batched steps of `b < 9`
sequences run the projections through the **f32 GEMV**; a verify of 9+ rows crosses
into the **bf16 cuBLAS GEMM**, whose tiling rounds differently and moves a near-tie
token. The first real-container run diverged at token 22 for exactly this reason
(not a rollback bug — the indexer needs no snapshot, position rewind handles it).
So `SpeculateAll` budgets drafts to keep the verify within `MaxBatch` (8) rows —
the same f32-GEMV regime as plain batched steps — which makes batched speculation
**lossless in bf16**, matching the lone-reply path. `room = MaxBatch − active`,
split across the replies (remainder to the first); a full batch has no room and
falls back to `StepAll`. The engine's `VerifyMany` itself scores up to
`MaxBatch × (MaxDrafts+1)` rows (the logits buffers are sized for it), so an exact
f32 caller may verify more.

## The gap today

`ModelHost` speculates only when `active.Count == 1 && !Waiting && !WantsContrast
&& Drafts > 0 && HasDrafter`; otherwise `StepAll` runs plain batched steps (one row
per sequence, `StepInPlace`). So under any concurrent load MTP never fires. The
drafter itself is correct and lossless.

## Design

Speculate the whole batch in **one segmented verify pass**: each active sequence
contributes its chosen token plus its drafts as a contiguous segment of rows; the
projections/experts/head read every weight once for all rows (as `PrefillMany`
does for prompts), while attention, the indexer, Gated DeltaNet and the n-gram run
per segment over each sequence's own cache and state. Each sequence then accepts
the prefix of its drafts the reply would have chosen anyway (`Accept`), exactly as
the lone-reply `Speculate` does. Lossless: a draft only saves a pass when the reply
would have chosen it.

### Engine (`GpuEngine`)

1. `GpuSequence.VerifySegStart` — the sequence's row offset in the last verify pass
   (0 for a lone verify), so `CatchUp` reads its segment of `_tokens`/`_hfin`.
2. `Forward` head: when `segmented && allRows`, score **every** row (`headRows =
   rows`, `first = _x`) instead of gathering each segment's last row. A lone verify
   already scores all rows; a shared prefill still gathers last rows.
3. Segmented n-gram snapshots: `NgramHash` and the conv pass currently pass
   `IntPtr.Zero` for the tok/conv snapshots in segmented mode. Pass each sequence's
   `SnapNgramTok`/`SnapNgramConv` when `snap`, so a batched verify can roll back.
   (GDN snapshots are already per-segment.)
4. `VerifyMany(seqs, tokensPerSeq)` — like `SharedPass` but verify semantics:
   per-seq `EnsureKv`/`EnsureSnapshots(n_s−1)`/`Slide`/`ChooseRope`, segmented
   `Forward(head, allRows, hidden: drafting, snap)`, all-row logits to `_hostLogits`,
   per-seq `VerifyFrom`/`VerifyRows`/`VerifySegStart`/`Position`. Refuses (falls back
   to per-seq `Verify`) on visits/shard/probes/images, like `SharedRefusal`.
5. `CatchUp` offsets `_tokens`/`_hfin` by `seq.VerifySegStart`; lone `Verify` and
   `Prefill` set it 0.

### Server (`ModelHost`)

6. `SpeculateAll(active)`: per job choose the token (`Pending`/`Run.Next`), draft
   (`engine.Draft`, adaptive `DraftPace`), build `[token, ..drafts]`; `VerifyMany`;
   per job feed each row's logits to the reply and accept the matching prefix
   (`Accept`), the first other choice becoming `Pending`. Adapters ruled per row in
   parallel as `Speculate` does; a job that cannot rewind, or any contrasted reply,
   falls the whole batch back to `StepAll` (safe).
7. Scheduler: when `HasDrafter && Drafts > 0` and no contrast, run `SpeculateAll`
   instead of `StepAll` (the lone-reply `Speculate` path stays for `active.Count==1`
   or is subsumed). Sequences whose drafter has not caught up (`MtpValid` false)
   contribute a single row.

## Verification

- Engine: batched verify is lossless against plain batched steps on the arch-zoo
  families (incl. `qwen4_exp-mtp-tiny`), greedy tokens identical.
- Real container: `bench --batch N --draft` shows tokens/step > 1 and the same
  reply hash as plain, with a throughput gain under batch.
- The existing lone-reply `DraftBench` and shared-prefill suites still pass.

## Risks / limits

- Segmented verify with snapshots is a new combination; the n-gram snapshot fix and
  the all-rows head are the load-bearing parts. Losslessness tests gate it.
- Distributed (shard) and looped (visits) models keep the plain path.
- Contrast and non-rewindable adapters fall back to plain batched steps.