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

## Copy drafts and draft branches (2026-12-07)

A reply that repeats text from its context (a code edit, a tool call's arguments, a quoted
passage) is drafted from that context, and a reply may verify up to three drafts side by side.

**Copy drafts** (`CopyDraftIndex`, `src/Amql.Inference/CopyDraftIndex.cs`). Each reply keeps an
index of its prompt and every token run since: per position the hash of the `K` tokens ending
there, chained to the previous position with the same hash. Adding a token is O(K); the drafts
for the latest token walk the chain (at most 16 earlier occurrences, most recent first), measure
each match backwards (up to 32 tokens), and draft what followed the longest one, the most recent
of equally long ones. Taking tokens back pops the chains, so the index is always exactly its
tokens' index (a suffix automaton finds the longest match as cheaply but cannot take tokens back).
It replaces the earlier `SuffixDraft`, which scanned the whole context every step. The draft
length follows `CopyPace`: 4 to start, +2 while drafts are kept whole, cut to one past what was
kept when one breaks. Copy drafts are tried before the drafter, in the lone-reply and the batched
paths alike, and now on models without a drafter too (a step with no copy draft and no drafter is
a plain step). `--copy-draft K` / `AMQL_COPY_DRAFT` (default 8, 0 off; `AMQL_SUFFIX_DRAFT` is still read).

**Draft branches** (`DraftBranches`, `src/Amql.Inference/DraftBranches.cs`;
`src/Amql.Server/BatchScheduler.Drafts.cs`). With `--draft-branches 2` (or 3, the hard cap;
`AMQL_DRAFT_BRANCHES`, default 1 = one draft as before) a reply whose copy draft has a rival (the
drafter's draft when it is not a prefix of the copy, or another occurrence that went on
differently) verifies both in one segmented pass: the copy on the reply's own sequence (the lead),
the rival on a twin. The twin is a `GpuEngine.Fork` made once per reply and kept; before it runs
again `GpuEngine.Follow` brings it level with the lead, copying only what can differ (KV and index
rows from the position where they last agreed, the recurrent, conv and n-gram state whole, the
drafter's rows and pending hidden state), into buffers it already holds. Every branch starts with
the chosen token; the reply reads, row by row, the rows of a branch that still agrees with what it
chooses (`DraftBranches.Walk`), so every row it reads is the row plain decode gives there and the
reply is unchanged, greedy or sampled. The winning branch is accepted; when it was the twin's, the
lead follows the twin, so the lead keeps the reply's mark for prefix reuse.

Accounting. All branches' rows count against the precision cap: lead and twin rows together stay
within `MaxBatch` (8) rows (`Allot`: each rival keeps up to 2 drafts, the copy draft the rest).
Under load a twin gets only rows that no reply's own draft wanted (`room − Σ drafts`). A twin
costs a sequence's memory (its KV at the context's length, its recurrent state, a verify's
snapshots); none is made unless 4 GiB (`AMQL_DRAFT_BRANCH_RESERVE_GB`) of device memory stay free
beyond it. The drafter is asked for a rival only while the copy pace is below its top, so a reply
copying whole drafts does not pay a drafter pass every step. Branching needs a
single engine without windowed layers (`CanFollow`) and a pass that verifies sequences together
(no probes or hidden-state taps), and a reply without adapters or contrast. `BranchGate` switches
it off when it does not pay: over each window of 32 branched steps, the tokens the twins won
beyond what the lead alone kept, per extra verify row, must reach `AMQL_DRAFT_BRANCH_MIN_GAIN`
(0.25), or branching pauses for 64 chances, doubling to 4096, then tries again.
`GET /v1/models/{id}` reports the counts under `speculative_steps`.

Verification: `CopyDraftIndexTests` (the index against a brute-force reference through 4,000
random additions and rewinds at keys 2, 4 and 8; longest and most recent choice; branches; images;
the pace, the walk, the gate, the row allotment); `CopyDraftBranchTests` (llama, qwen3_5-gdn,
qwen4_exp-gdn-tiny and qwen4_exp-mtp-tiny, one reply and two in one pass, rivals planted so that
both the lead and the twin win: tokens equal to plain batched steps); `ServerCopyDraftTests` (the
scheduler on a chat fixture with and without a drafter, alone and four replies at once: replies
equal to plain steps).

Measured 2026-12-07 on the RTX 5090, Qwen4-35B-A3B nvfp4-gptq container with its drafter,
`amql-server --ngram-format nvfp4 --max-context 8192 --kv-gpu-budget 0.25`,
`AMQL_PROMPT_CHUNK=512`, one streamed reply at a time, greedy, best of 3 decode tok/s, nothing
else running on the GPU. Two tasks: *copy* (an edit of a 110-line C# file that renames two
identifiers, up to 900 tokens) and *prose* (a 400-word essay, up to 450 tokens). Every
configuration gave byte-identical output for each task (same hash as plain decode).

| config | copy tok/s | tokens/verify | prose tok/s | tokens/verify |
|---|---|---|---|---|
| plain (no speculation) | 140.0 | 1 | 147.9 | 1 |
| drafter only (`--copy-draft 0`, today's default before this) | 217.6 | 2.73 | 169.0 | 1.54 |
| copy only (`AMQL_MTP_DRAFTS=0`) | 293.9 | 8.33 | 148.4 | 1 |
| copy + drafter (new default) | 292.5 | 6.77 | 169.2 | 1.54 |
| copy (key 4) + drafter | 288.4 | 6.72 | 170.5 | 1.54 |
| copy + drafter, `--draft-branches 2`, reserve 3 GiB | 284.5 | 6.77 | 168.6 | 1.54 |

Copy drafts take the copy task from 217.6 to 292.5 tok/s (1.34x over the drafter, 2.1x over plain;
726 of 744 copy-drafted tokens kept) and cost nothing on prose, where they never fire (169.2 vs
169.0). They ship on. Between server loads the same configuration varies by up to about 5%
(an earlier run: drafter only 207.1 / 163.2, copy + drafter 295.1 / 157.7 on a pure-copy task).

Draft branches never branched on this model (`branched_steps` 0 in every run): the drafter's
draft was a prefix of the copy draft whenever one was asked for, and on a 24 GiB card with this
model loaded only about 3 GiB stay free, so a twin could not be made even with the reserve
lowered to 3 GiB. With branches on and
nothing branched, the copy task ran 284.5 vs 292.5 (about 3%, near noise). Branches stay opt-in
(default 1); their gain on a real model is unmeasured. They are lossless on the fixtures above.

## Recorded MTP draft and catch-up passes (2026-12-10)

The MTP drafter's draft run (`Draft`, 1 to 7 drafts) and its catch-up after `Accept` (1 to 8
rows) went through every kernel eagerly: a whole drafter layer per draft, plus the restricted
head and the device argmax. Both now run through the same `Pass(seq, key, launch)` the verify
and the cache-reading drafter use, so a draft call is one graph launch once recorded.

- Nothing that changes between calls is baked into a launch. The first draft's token is
  staged in the pinned `_hostDrafts` and copied in inside the pass; the drafter's position
  block is copied from the sequence's own (`seq.Pos`, which the verify graph advances and
  `Accept` resets) and moved with `amqe_advance`: one before it for the first draft, one more
  per draft, rows + 1 before it for a catch-up. The multi-stream drafter's rotary offset is
  copied from the sequence's block too. The host position still passed along is read only by
  prompt-sized (> 8 row) paths, which these passes never take.
- Keys: drafts `count + 40`, catch-ups `rows + 48` (verifies use n and n + 16, the
  cache-reading drafter count + 32). They are dropped with every other pass: on a sequence
  switch, on anything that clears the step's graph (KV growth, snapshots, `Slim`, row
  invariance), and now also when `DraftVocab` changes, when a sequence's rotary tables switch
  or its exact rows are laid out again while its passes are recorded.
- A pass is recorded the second time its key comes round, not the first: batched speculation
  drafts each sequence in turn and its segmented verify drops the passes every step, so it
  keeps running eagerly rather than paying for a capture it never replays.
- Uncaptured as before: prompt catch-ups, a segmented verify's later sequences (their rows sit
  at other offsets), a distributed coordinator, an n-gram table read on the host, and runs
  under a probe or tap. `AMQL_DRAFT_GRAPHS=0` (or `GpuEngine.DraftGraphs = false`) turns the
  recording off.
- `DraftReplayTests` holds recorded against eager over partial accepts, a mark and rewind, a
  switch to another sequence and back, and the caches growing after passes were recorded:
  identical drafts, draft shares to the bit and accepted rows, on a single-stream MTP layer and
  the multi-stream drafter.

Timings on the real model (Qwen4-35B-A3B NVFP4, RTX 5090, `bench --prompt-tokens 512 --text
corpus.txt --draft N`, `AMQL_NGRAM_FORMAT=q8`, one session, `AMQL_DRAFT_GRAPHS=0` against on, the
shared-x kernels on in both):

| | recorded off | recorded on |
|---|---|---|
| a draft call, 1 / 2 drafts (128 steps) | 0.57 / 0.93 ms | 0.53 / 0.81 ms |
| draft 1, 128 steps | 220.4 tok/s | 231.4 tok/s |
| draft 2, 128 steps | 195.6 tok/s | 176.5 tok/s |
| draft auto, 128 steps | 217.0 tok/s | 227.8 tok/s |
| draft 1 / 2 / auto, 640 steps | 249.8 / 251.2 / 255.9 tok/s | 259.2 / 251.1 / 267.5 tok/s |

Every run gave plain decode's tokens. Recording costs a one-off per sequence and key (a capture
of the drafter's layer, tens of ms in all): the two-draft run pays ~70 ms of it, which a
128-token reply does not earn back and a 640-token one only just does. Paced drafting, which
is what the server runs, gains 4-5% at both lengths. A reply too short to repay the recording
is the case `AMQL_DRAFT_GRAPHS=0` is for; why the two-draft run pays more than the one- and
three-draft runs was not found.

## Mixed workloads after scheduler deployment (2026-12-27)

Both builds used `draft_together=all` for Qwen4-35B-A3B NVFP4 GPTQ on each Spark.
The [48 batch measurements](../benchmarks/qwen4-spark-mixed-4663157b.csv) include one warm-up
per concurrency level, node and build. The table excludes those warm-ups. Values are median
aggregate completion tokens per second over the whole batch, including prompt processing.

| Node | Concurrent requests | f75634b0 | 4663157b | Change |
|---|---:|---:|---:|---:|
| DGX-01 | 2 | 92.3 | 91.1 | −1.3% |
| DGX-02 | 2 | 88.3 | 90.2 | +2.2% |
| DGX-01 | 4 | 132.9 | 134.4 | +1.1% |
| DGX-02 | 4 | 133.1 | 134.5 | +1.1% |

Each digit in the case identifies a concurrent chat prompt, temperature 0, seed 42, 192 tokens each.
Peer reply sharing was temporarily disabled. Run order was 02, 0123, 02, 0123, 03, 12, 02, 0123, 03, 12, 0123, 02.

0. Write a Python date parser with unit tests.
1. Write a Python CSV parser with tests.
2. Tell a story about a lighthouse keeper.
3. Explain the physics of clouds.

The non-copy counters are server deltas across each batch, including any single-reply tail.
Hashes cover JSON-encoded message content in prompt order. Text varied within and across
builds. Rate ranges overlap, so these measurements do not establish a consistent speedup.

## Concurrent Qwen4 checks on the Sparks (2026-12-27)

Live build `f75634b0`, Qwen4-35B-A3B NVFP4 GPTQ, normal adapters, peer reply sharing
temporarily disabled to keep each batch on one node. Rates are aggregate completion tokens
divided by wall time, including prompt handling. These numbers compare the live settings,
before the scheduler changes in this tree.

| Two simultaneous JSON replies, median of three | Previous auto | draft_together=all |
|---|---:|---:|
| DGX-01 | 92.5 tok/s | 169.0 tok/s |
| DGX-02 | 94.1 tok/s | 163.2 tok/s |

Each request used temperature 0, seed 42 and a 256-token limit. One requested consecutive
item IDs and double prices, the other sequential product SKUs and matching prices. Content
hashes matched across modes and nodes. Each drafted pair kept 378 of 384 non-copy drafts.
Two 192-token code replies gave smaller gains. Mixed code and prose sometimes slowed down,
and four concurrent mixed replies were close to baseline. Those replies varied even across
baseline repeats, so use the controlled GPU tests for exact parity.

## Drafting together with a block drafter (2026-12-23)

What kept replies that ran together from drafting with a [block drafter](block-drafter.md), and what made it slow:

- **Adapters.** Any reply with an Entail adapter sent the whole batch to plain steps. Now each adapter reads its reply's
  drafts while the device verifies them, and takes back those not kept, as for a lone reply.
- **Plain steps and shared prompts** passed the drafter by. A reply drafted again once it ran alone, but over a gap in
  what the drafter had read, which cost little: a long code reply joined for 24 tokens by another ran at 379-390 tok/s
  before and 365-391 now, a prose one at 226-239 and 246-248. Plain steps now keep their taps (up to 64 rows a sequence, 2.6 MB on Qwen4), which the drafter reads in one go; shared prompts are read as
  single ones are.
- **One pass drafts for every reply** (`GpuEngine.DraftMany`): the drafter's weights and the head are read once, and each
  block attends over its own sequence. 2.2 ms for two replies and 2.6 for four, where one alone takes 1.3 (RTX 5090).
- **The batched verify is recorded** by its rows a reply and replayed, as a lone one is: 8.7 to 4.7 ms for two replies
  without drafts, 14.4 to 11.5 at 4+4 rows. A reply checks no drafts or an even share of the
  rows left (all of them when no other reply drafts), to keep the mixes few.

The verify's rows (8 at most, for the reason above) go to the likeliest drafts of any reply.

**Automatic now tries block drafting alongside copies.** The earlier measurements below used copies alone by default.
The model's `draft_together` setting ([server.md](server.md#settings-a-model-carries)) also allows explicit
`all`, `drafter`, `copy` and `off` modes. In modes using a block drafter, **whether to draft is measured** (`BatchPace`).
During warm-up, four attempts without an accepted draft trigger backoff even when no verify was timed.
Each copy gets priority for one available draft slot. Only as many other replies as can fit are asked,
starting with those tried least often. A full eight-reply batch still steps normally. For each number of replies the server
times plain steps, verifies by their rows and what a drafted step takes besides; for each reply, what its own drafts bring.
A step asks only for the replies whose drafts make it 8% faster than a plain one, tries the others again now and then
(after 128 steps, then twice as long each time), and scales the drafter's chances by how that reply's drafts have held.

The first version kept no record by reply. On an RTX 5090:

| Replies (256 tokens each) | Before | Drafting always, unrecorded | First version |
|---|---|---|---|
| 2, code and prose | 387-395 tok/s | 299 | 361-382 |
| 4, two of each | 579-593 | 315 | 570-574 |

On a DGX Spark (Qwen4-35B-A3B NVFP4 with five adapters, the live service, 256 tokens a reply; medians of 3-5 rounds before
and of two such runs with it, then 1-2 rounds after going back):

| Replies | Before | Drafting | Back to before |
|---|---|---|---|
| 2, code | 97.8 tok/s | 109.7, 101.6 | 95.9 |
| 2, code and prose | 95.9 | 92.0, 86.9 | 94.1 |
| 2, prose | 97.8 | 95.4, 95.4 | 94.4 |
| 4, two of each | 139.0 | 132.5, 135.9 | 137.2 |

Only two code replies gained, and the trial was taken back. With results kept by reply, a server of its own beside the
live one on the same DGX Spark (no adapters; medians of 2-4 rounds, tok/s):

| Replies | Plain steps | Drafting, by reply |
|---|---|---|
| 2, code | 97.6 | 97.8 |
| 2, code and prose | 96.3 | 92.3 |
| 2, prose | 97.7 | 95.6 |
| 4, two of each | 139.1 | 134.6 |

A later pair gave 96-99 without and 100 with it for two code replies. Where the time goes there: a plain step of two
replies takes 20 ms; a drafted one 7.5 ms in the drafter and 4 + 4.8 a row in the verify, so four drafts must bring more
than two tokens to break even. The first run of each mix of rows is recorded and takes about 55 ms, some six for a pair of
replies. To gain here the drafter's pass, which is not recorded for several replies, and those first runs must get cheaper.

## Risks / limits

- Segmented verify with snapshots is a new combination; the n-gram snapshot fix and
  the all-rows head are the load-bearing parts. Losslessness tests gate it.
- Distributed (shard) and looped (visits) models keep the plain path.
- Contrast falls back to plain batched steps. An adapter that cannot rewind is stepped row by row after the verify.
