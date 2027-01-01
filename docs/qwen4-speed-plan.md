# Qwen4-35B-A3B: a plan for faster prompts, then faster decode

Status, 2026-12-22: changes 1-5 and the router are built, on by default and measured ([below](#built)).
The decode work is built too ([below](#decode)). 2026-12-25: 6 is built, and 7's experts are faster
([below](#gated-deltanet-and-4-bit-experts-2026-12-25)). 2026-12-28: the next phase is set —
**8,000 tok/s on the two DGX Sparks, 15,000 on the RTX 5090** —
([below](#8000-toks-on-the-sparks-15000-on-the-5090-2026-12-28)).
Companion to [nvfp4-moe-perf.md](nvfp4-moe-perf.md) (what has been tried) and
[gpu-performance.md](gpu-performance.md) (how the engine works).

## The plan in short

On the RTX 5090 a 1,024-row prompt chunk takes 114 ms early in a prompt (9,000 tok/s) and 137 ms at 32K
(7,500 tok/s), measured with the router GEMM on. Changes 1-5 should bring those to about 91 ms
(**11,200 tok/s, +25%**) and about 93 ms (**11,000 tok/s, +47%**), without rounding any weight or
activation to fewer bits.

| # | Change | Saves at 3K, ms of 114 | Saves at 32K, ms of 137 | Confidence | Output bits |
|---|---|---|---|---|---|
| 1 | Skip the last layer's unread work on intermediate chunks | 2.7 | 3 | high | same |
| 2 | Gated residual: read and write in two fused launches | 16 (10-18) | 16 (10-17) | medium-high | change by rounding |
| 3 | Fused prompt attention for NVFP4 KV rows | 4 (2-6) | none | medium | change by rounding |
| 4 | Attention past 8K: 16-row tiles on the tensor cores | none | 22 (15-25) | medium | change by rounding |
| 5 | Block selection without the per-head score buffer | under 1 | 3; about 6 at 64K | medium | near-ties may flip |
| 6 | Gated DeltaNet: less scratch traffic | about 4 | about 4 | low-medium | change by rounding |
| 7 | W4A4 experts in the layers that tolerate it | about 5 | about 5 | medium | change; needs the quality gate |

Order: 1 and stage 1 of 2 first (C# only). Then the kernels of 2-5 written together, so that one native
build covers them. Then a new profile to decide on 6 and 7.

## Built

A whole prompt on the RTX 5090, every arm alternated inside one process, nothing else on the GPU:

| Prompt | Before | After | Faster | Rounds won |
|---|---|---|---|---|
| 8,192 tokens | 862.5 ms, 9,498 tok/s | 721.3 ms, **11,358 tok/s** | **19.6%** | 8 of 8 |
| 32,768 tokens | 4,010 ms, 8,171 tok/s | 3,040 ms, **10,780 tok/s** | **31.9%** | 4 of 4 |

What each adds, in the order they were built (each against the arm before it, medians, so they do not sum exactly):

| Path | Turn off | Saves of 8K | Saves of 32K |
|---|---|---|---|
| Skip the last layer's unread work (change 1); down and inject stacked (stage 1 of 2) | `AMQL_SKIP_UNREAD=0`, `AMQL_HYPER_STACK=0` | 32 ms | |
| Gated read in three passes, the write before it fused in (`amqe_hyper_read_rows`) | `AMQL_HYPER_ROWS=0` | 15 ms | |
| A layer's last write left to the next layer's read (stage 3 of 2) | `AMQL_HYPER_DEFER=0` | 7 ms | |
| Block attention in 16-row tiles (`amqe_block_rows_tiled`; changes 3 and 4 in one kernel) | `AMQE_BLOCK_TILED_FROM=-1` | 42 ms | 488 ms |
| The router's scores as one f32 GEMM | `AMQE_MOE_ROUTE_GEMM=0` | 43 ms | |
| Block scores summed in registers (change 5) | `AMQE_INDEX_TILES=0` | 2 ms | 28 ms |

- **The gated residual gave less than planned:** 2.8 ms a chunk for the three passes, where the plan said to
  stop under 8. Kept because it won every round and costs nothing. The plan's estimate assumed time falls
  with the bytes moved; it did not.
- **Attention gave more.** One kernel serves every length: a block takes 16 rows by one KV head, so a cache row
  is read and decoded once for the 128 (row, query head) pairs that use it. It runs for NVFP4 caches only;
  the other formats were not timed.
- **The router's GEMM** had been measured before and dropped for +2.1% perplexity on one text
  ([nvfp4-moe-perf.md](nvfp4-moe-perf.md)). Over three texts it is no further from the f32 products than the
  one-block kernel. The bit-exact tiled router (`AMQE_MOE_ROUTE_TILE=1`) was 7 ms slower on 8K, and stays off.

On the DGX nodes (GB10), through the server's API, four fresh prompts a length, the build before (`a87fefe`)
against `b049b22`, median tok/s:

| Prompt | DGX-01 | DGX-02 |
|---|---|---|
| 8,000-9,000 tokens | 1,597 to **2,123** (+33%) | 1,583 to **2,172** (+37%) |
| 32,300-33,700 tokens | 1,543 to **2,147** (+39%) | 1,551 to **2,169** (+40%) |

### Quality

Contexts of 3,072 tokens read by each set of paths, then 128 tokens scored; 3,840 positions of prose, notes
and code. KL is from the same model with f32 products (`Prompt_Paths_Are_As_Close_To_F32_On_A_Real_Container`):

| Paths | KL from f32 | Mean loss over f32 |
|---|---|---|
| before | 0.0346 | -0.0006 |
| gated residual | 0.0341 | +0.0047 |
| router | 0.0336 | +0.0048 |
| block scores | 0.0356 | +0.0046 |
| attention | 0.0374 | +0.0033 |
| **everything on** | **0.0331** | **-0.0024** |

The skip changes no bits. The others round differently, not more.

Launches of the same build differ by up to 14% (8,200 to 9,380 tok/s), so only arms alternated inside one
process can show effects of this size: `Prefill_Switches_Alternated_On_A_Real_Container`.

### Gated DeltaNet and 4-bit experts, 2026-12-25

With experts and dense products at 4 bits both sides (`prompt_precision: all`) and 4,096-row chunks, as the
DGX nodes run. Kernels timed alone, one layer, 4,096 rows, synthetic input:

| Part | DGX (GB10) | RTX 5090 |
|---|---|---|
| Gated DeltaNet recurrence | 11.4 to **5.0 ms** | 1.85 to **1.19 ms** |
| Experts and their join | 14.9 to **6.9 ms** | not timed alone |

16,384 tokens of the real model on the 5090, whole prompts in one process: 1,061 to **830 ms**, 15,446 to
**19,744 tok/s** (+28%). The DGX figure for a whole prompt is still to be measured; the kernel times
suggest about 500 ms off a chunk of about 1.6 s.

- **Gated DeltaNet** (`amql_gdn.cu`, from 64 rows): convolution, norms and gates in one pass, then the
  recurrence with its state held in registers and shared memory. Output is as far from the old paths as they
  are from each other (1.5e-6). `AMQE_GDN_PROMPT=0` restores the old path.
- **A chunk's rows are sorted by expert in one go.** The sort held at most 1,568 rows for 256 experts, so
  a 4,096-row chunk ran as three, and each read the layer's ~450 MB of expert weights again. Now pieces of
  1,024 rows are ranked side by side and joined. Same order, same bits. 10.9 to 5.6 ms on the DGX.
- **The down product writes each row to its own slot**, not to a buffer that a second launch copies. Same
  bits. 14.0 to 10.9 ms on the DGX.
- The expert changes have no switch of their own: the model setting `prompt_precision` returns prompts to
  the 16-bit path, which they do not touch.

The gate (KL from f32 over 2,560 positions) with the new recurrence: 0.0395, against 0.0409 without it.

## 8,000 tok/s on the Sparks, 15,000 on the 5090 (2026-12-28)

Two targets, set for the Qwen4-35B-A3B NVFP4 container: **8,000 tok/s reading a prompt on the DGX
cluster (two Sparks, the split-read pipeline)**, or **15,000 on the RTX 5090**. The cluster is
DGX-01 and DGX-02 today; a third or fourth Spark may come later, so every change must leave that
door open. Four bits is wanted wherever it does not move the output (the task-answer parity and
perplexity gates); the layers that need fidelity keep 16.

### Where the numbers stand

| Path | RTX 5090 | DGX Spark, one node | Two servers, split |
|---|---|---|---|
| 16-bit | 11,358 tok/s at 8K, 10,780 at 32K (12-22 build) | 2,161-2,229 at 4.2K-16.8K (12-24 build) | ~3,500 by the stage-time fit; not measured apart |
| 4-bit everywhere | 19,744 at 16,384 (12-25 build) | 2,470-2,502 (12-24 build) | **5,417-5,486 at 29,250**; 4,852-4,976 at 42,800 (`d68f48bd`), on the path the nodes run |

The 12-25 kernels (Gated DeltaNet 11.4→5.0 ms a layer, experts and join 14.9→6.9, at 4,096 rows) have
**never been measured through a whole prompt on a Spark**: kernel times say a 4,096-row chunk went
1.6 s → about 1.1 s on the path they were timed on. **The nodes run the 4-bit prompt path**
(confirmed 2026-12-28), so that is the path the 5,417 comes from, and it fits: one node near
3,700 tok/s at the 73% pipeline efficiency below. The 16-bit path, for comparison, would sit near
2,400 on a node and ~3,500 two-server (the GDN kernel is the only one of the three 12-25 kernels
that touches it). Step 0 still measures it whole-prompt and pins the exact `prompt_precision` the
nodes run — but the branch below is decided: change 12 buys speed only on the 5090; on the nodes it
is the guard that says which layers get held back.

### Where a two-server read's time goes

A fresh 29,250-token prompt, chunk 4,096, both servers idle, on the path the nodes run:
`SplitRows` leaves 578 tokens local, the peer reads 28,672 rows in 7 chunks through layers 0-19
(`BatchScheduler.Split.cs`, `GpuEngine.Split.cs`), and the measured 5.39 s (5,417 tok/s) divides
roughly as:

| Part | Time | Share | Why |
|---|---|---|---|
| Ramp | ~0.65 s | 12% | the reader waits out the peer's first whole 4,096-row lower pass |
| Pipeline | 7 × ~0.55 s | 72% | the steady state, both halves busy |
| State tail | ~0.45 s | 8% | `SaveLower` → `TakeLower` of ~20 KiB a token (≈580 MiB) at the end |
| Local tail | ~0.16 s | 3% | 578 tokens read here through all 40 layers |
| Slack | ~0.13 s | 2-5% | transfer exposure, imbalance |

Ideal for two nodes is twice one node's 3.95 s: the read runs at ~73% of it. The cluster work is
about that 27%, then about the half-chunk itself.

### The changes

| # | Change | Where | Two servers | 5090 | Confidence |
|---|---|---|---|---|---|
| 8 | The last chunk through the peer as well | C#, `BatchScheduler.Split.cs`, `GpuEngine.Split.cs` | +0.1-1.0 s | — | high |
| 9 | A small first chunk (1,024 rows) | C#, `SplitAsk` | ~+0.4 s | — | high |
| 10 | The lower state streamed as it seals | C#, `HelpAsync`/`ReadSplit` | ~+0.4 s | — | medium |
| 11 | The cut placed by measured stage times | C#, `SplitLayer` | 2-4% | — | medium |
| 12 | Four bits in the layers the gate allows | engine + container | nothing (the nodes already run it); it names the layers to hold back | +7-10% | high (the kernels exist) |
| 13 | The gated residual in two launches (A/B) | `amql_hyper.cu`, `GpuEngine.Hyper.cs` | ~+5% a node | 5-10 ms a chunk | low-medium |
| 14 | GDN tiles; the 5090's chunk re-sweep with the cache freed | `amql_gdn.cu` etc. | +2-4% a node | 1-3 ms a chunk | medium |

Changes 8-11 are C# only: they land without a native build and carry most of the cluster gap.
Numbers 8-14 continue the list above; their expected end state is at the end of the section.

**8. The last chunk through the peer.** `SplitRows` keeps one to a whole chunk local
(`BatchScheduler.Restarts.cs`), and the reader reads it alone through all 40 layers — 0.16 s here,
up to ~1.1 s when the boundary lands badly (32,769 leaves one row; 32,768 leaves a whole chunk).
Instead the ask covers the prompt's end, and the reader's `ReadUpper` of the final frame produces
the logits: `PrefillCore` already takes `head: produceLogits && ends`, and the drafter's catch-up
runs on the reader as it does today. The peer may still stop after any chunk when it gets work of
its own — then the rest is read here exactly as now, so nothing new is relied on. Keep the local
path as the fallback and the test for it. Check: greedy replies and cache continuation equal to a
read made alone; the 32,768/32,769/32,777 boundary trio from
[dgx-inference-review.md](dgx-inference-review.md).

**9. A small first chunk.** The first frame the reader waits for is a whole 4,096-row lower pass.
Add `First` to `SplitAsk` (1,024): the peer's first turn is short, the reader is at its first upper
pass after ~0.15 s, and the rest run full. `AMQE_MOE_W4A4_FROM` is 1,024 and the GDN kernel takes
from 64 rows, so nothing falls off a fast path at the small chunk. An older peer ignores the field
and runs the first chunk whole — the ramp it costs today, nothing worse; both nodes run the same
build for the cut anyway.

**10. The lower state streamed as it seals.** The KV and index rows the peer writes for chunk *i*
are final the moment its lower pass ends; only the Gated DeltaNet state and the n-gram histories
(tens of MiB, the whole of them in the last frame) must wait for the end. Send the sealed rows
beside each chunk's residual rows (bounded buffering; the wire carries 128 MiB of rows + ~80 MiB
of state a chunk against 1.8-2.3 GB/s and a 0.55 s stage), and let the reader upload them during
the next upper pass. The state tail of ~0.45 s goes to what cannot stream. Discard incomplete
ranges on failure as the local replay path already does.

**11. The cut by measured stage time.** `SplitLayer` is the middle of the stack. The lower half
carries the PLE layer's host gather, the upper the head and final norm; log both stages' times
(the stage log of step 0 below) and record the cut per model, as `prompt_precision` is recorded,
once the medians say a layer or two of imbalance. Both peers must agree, which the ask's
validation already checks.

**12. Four bits where the gate allows.** The W4A4 kernels exist and are measured; what is missing
is the selection. Rank the 40 layers by the KL of switching that layer's experts (and dense, where
it pays) to 4-bit one layer at a time, and record the layer list in the container, as the KV format
is, so nothing is keyed to the model's name. On the nodes, which already run 4-bit everywhere, the
list is the **guard**: the layers whose KL says the model needs fidelity go back to 16-bit, at a
small speed cost, instead of paying the whole-path price blind. On the 5090, which runs 16-bit, the
same list is the **lever**: the tolerant layers switch on and take the prompt from ~11,900 toward
13,000 tok/s at 16-bit quality. The gate is the three-domain perplexity table, the 270-question
task check and the greedy generations of
[nvfp4-moe-perf.md](nvfp4-moe-perf.md#as-a-model-setting-2026-12-24); the 16-bit layers keep the
A16 path bit for bit. This is change 7 done per layer instead of all-or-nothing.

**13. The gated residual in two launches.** The shipped three-pass read (`amqe_hyper_read_rows`)
gave 2.8 ms a chunk on the 5090 where the plan hoped for 16, and a two-pass variant was parity on
the DGX — but that variant still stored the residual in a pass of its own, which costs ~1.2 ms a
site at 4,096 rows either way. The two-launch form (A: one read of `x + branch·inject`, one BF16
rounding, one partial sum a stream; B: the epilogue and the residual write fused) removes the extra
roundings and the norm's f32 read-write, ~381 → ~136 MiB a site at 1,024 rows. On the 5090 that is
worth 5-10 ms a chunk (uncertain); on the GB10, where the same bytes cross a seventh of the
bandwidth, 35-90 ms a half-chunk — the bytes allow the top of that range, the 12-22 experience
(the estimate that did not fall with the bytes) says to trust the bottom of it. This is now the
largest single kernel lever the cluster has left. Stop if it saves under 8 ms on the 5090's chunk
or 50 ms on the GB10's; the three-pass read stays either way. Do not revive `AMQL_HYPER_INJECT`.

**14. The smaller kernels.** GDN Q·Kᵀ and K·Kᵀ tiles on the tensor cores (5.0 → ~3.5 ms a layer at
4,096 rows on the GB10). Dense W4A4 needs no work on the nodes — their 4-bit-everywhere setting
already runs it, and its +6% is banked in the 5,417 — but on the 5090 it frees the 4 GiB dense
cache, so re-sweep `AMQL_PROMPT_CHUNK` at 2,048 there: the last sweep lost to scratch and
attention, not experts, and the experts are now half the time they were.

### Order and end state

0. **Measure first**: one node at 8K/16K/32K/124K, then two servers, fresh prompts, four a length,
   with the per-stage log (ramp, lower, blocked sends, upper, state, local tail) that
   [dgx-inference-review.md](dgx-inference-review.md) §1 asks for. The nodes' `prompt_precision`
   gets read out of their settings so the 16-bit arm is an arm, not a guess. **Profile the node's
   4,096-row chunk per call** (`bench --profile-at` on a Spark, 16K and 32K positions): with the
   branch decided, the attention and hyper shares on the GB10 are what chooses the kernel order,
   and today nobody has that table.
1. Changes 8-11 (C# only, one build, the cluster's 27% overhead).
2. Change 12 (the gate machinery, then the container setting: the guard for the nodes, the lever
   for the 5090).
3. Changes 13-14 in one native build, then a new profile of both devices.

Read as a pipeline — ramp + N·t + the last upper pass + what state is left, N ≈ 7.14 chunks of
4,096 at a 29K prompt, t ≈ 0.55 s at the 4-bit path the nodes run:

| Two Sparks | Now | After 8-11 | After 13-14 (13 at the bottom of its range) | If 13 lands at the top of its range |
|---|---|---|---|---|
| 29K prompt | 5,417 | ~6,000 | **~7,000** | **~7,300-7,500** |

That is the honest statement: the listed changes land **7,000-7,500** on two Sparks, and the last
500-1,000 tok/s to the target comes from somewhere this plan cannot yet name with confidence —
change 13 over-delivering (its estimate is the widest), the attention call the step-0 profile ranks
(on the 5090's table it is the largest call from 16K up; the GB10's table does not exist yet), or
the third Spark, which is worth ~2.3× one node whenever it arrives. The order above is chosen so
that each of those becomes a measured decision rather than a hope.

| Device | Now | After 12 | After 13-14 |
|---|---|---|---|
| 5090, 16-bit quality kept | 11,358 at 8K (~11,900 with the 12-25 GDN kernel) | ~13,000 | **~14,500-15,500 at 8-16K** |
| 5090, 32K | 10,780 | ~12,300 | **~13,800** (needs the attention step after the re-profile) |
| 5090, 4-bit everywhere | 19,744 | — | — |

So the honest reading of the two targets:

- **The 5090's 15,000 is reached** at 8-16K with 12-14 at 16-bit quality, and is already passed at
  4-bit everywhere (19,744). The 32K figure needs the attention call halved again, which the new
  profile chooses.
- **The cluster's 8,000 is not claimed by the changes as estimated.** With the nodes already on the
  4-bit path, 8-11 and 13-14 land at 7,000-7,500, and the plan's own ordering exists to turn the
  remaining gap into a measured choice: the hyper kernel's true worth on the GB10, the attention
  share the step-0 profile will rank, or the third Spark (worth ~2.3× one node whenever it comes).
  If none of those gives the last 500-1,000, the honest answer to "8,000 on two Sparks" is that it
  costs a third node — not that it costs quality.

**A third Spark later.** The split pipeline extends to S stages (a middle layer range, residual
forwarded stage to stage, state returned from each) at an ideal S·N/(N+S−1) — 2.3× at three stages
and seven chunks — but it is not built for now and does not gate the target. The TP path
(AMQLTP05) is not the way to read prompts on these links: it exchanges activations at every layer,
~80 exchanges and a few GB a chunk, where the split moves one residual a chunk. Keep TP for models
that do not fit one node.

### How these are accepted

The discipline of the changes above, plus: every split change keeps its old path behind a setting
and is benched with arms alternated on the live pair (four fresh prompts a length, medians), one
node and two, at 8K through 124K including the chunk-boundary lengths; a read made with a peer
equals a read made alone (greedy text, cache continuation, the failure and early-exit replays);
and no change may cost a lone node's prompt speed beyond noise.

## Where a chunk's time goes

`bench --profile-at`, RTX 5090, NVFP4 KV, `AMQE_MOE_ROUTE_GEMM=1`, 2026-12-22, one run each. Calls are
timed one at a time with a wait after each, so they sum to more than the chunk does; savings in this plan
are scaled by the ratio (0.87 at 3K, 0.91 at 32K).

| Part, ms waited | at 3,072 | 16,384 | 32,768 | 65,536 |
|---|---|---|---|---|
| Experts (A16) | 32.2 | 34.9 | 35.5 | 33.9 |
| **Block attention** | 11.7 | **35.1** | **36.2** | **36.3** |
| **Gated residual, 8 kinds of call** | **28.4** | **27.9** | **26.8** | **28.2** |
| Dense projections (`linear`, `qkv`, `o`) | 19.8 | 18.7 | 17.8 | 26.6 |
| Gated DeltaNet | 14.7 | 13.5 | 14.2 | 15.2 |
| **Block selection** (`index select`) | 1.0 | 3.5 | 5.7 | **11.5** |
| Shared expert | 9.5 | 4.5 | 4.2 | 5.3 |
| Router | 3.4 | 3.1 | 2.6 | 3.0 |
| All calls | 130.9 | 147.4 | 150.5 | 167.1 |
| **The chunk, without waits** | **114.2** | **134.0** | **136.9** | **147.5** |
| tok/s | 8,970 | 7,644 | 7,482 | 6,944 |

Single calls are noisy: a second run at 3,072 gave a 108.5 ms chunk but 168 ms of waited calls. The shared
expert's 9.5 ms is one such outlier, so it gets no change of its own.

The router GEMM landed in `b049b22` and is on by default (`AMQE_MOE_ROUTE_GEMM=0` restores the one-block
kernel). It took the route
from 10.1 to 3.4 ms and pp4096 from 8,830 to 9,378 tok/s (+6%).

## 1. Skip the last layer's unread work

`PrefillCore` runs `Forward` with `head: false` on every chunk but the last, and `Forward` still runs all
40 layers whole. On such a chunk nothing reads what the last layer writes to the residual. Only its
state matters: the KV rows and the indexer's keys, both made from the mixer's input.

So for the last layer of an intermediate chunk, stop after `attn prep` and `index prep`. That drops the
block selection, block attention, `o`, the gated write, the FFN's gated read, router, experts and shared
expert: 3.1 ms waited, 2.7 scaled. At 32K it is worth about 5 ms today and 3 once change 4 has landed.

- **Where:** `GpuEngine.Layer` and `PrefillCore`. C# only, no native build.
- **When not to:** the MTP drafter reads final hidden states (`hidden: true`), and so do `KeepHidden`,
  `PrefillHidden`, the residual and mixer taps, probes, Grams, steering and LoRA capture. Use one
  predicate for "someone reads the last residual", defaulting to yes. The block drafter's taps are at
  layers 20-36, so it does not block this.
- **Recurrent last layer:** its state update must run; only the work after it is skipped. Decide from
  the layer's structure, not from the model's name.
- **Check:** identical checksums at pp4096 and pp32000, then decode steps equal bit for bit.
- **Later:** on the last chunk only the final row is needed after the last mixer. That changes which
  kernels run, so it is not bit-identical and is left out here.

## 2. The gated residual in two launches

### Why it is slow

It is limited by bytes moved, not arithmetic. The residual is four streams of 2,048, so one f32 copy of a
chunk's rows is 32 MiB. Each read-and-write site moves:

| Call | Reads + writes, MiB |
|---|---|
| `hyper norm`: f32 in, f32 out | 64 |
| `hyper down`: round to BF16, then GEMM | 69 |
| `hyper mix` (activation) | 2 |
| `hyper up`: f32 gates out | 38 |
| `hyper inject`: round **the same rows** to BF16 again, then a 4-output GEMM | 64 |
| `hyper read`: normed rows and gates in | 72 |
| `hyper write`: residual in and out | 72 |
| **Total** | **381** |

Eighty sites make 32 GB a chunk. In 28.4 ms that is 1.1 TB/s, 63% of the card's 1.79 TB/s, for 8 MiB of
weights a site. (Some of it hits the 96 MB L2, so this is traffic, not pure DRAM reads.) Making each
kernel faster cannot gain much; moving fewer bytes can.

The GB10 agrees. At its ~240 GB/s the same 32 GB is ~130 ms of a ~550 ms chunk's worth of 1,024 rows.

### What to build

Decode already does this for 1-8 rows (`amqe_hyper_read`). This is the same algebra on tensor cores.

**Launch A, down and inject.** Read `x + branch · inject_old` once. Multiply by the norm's weight, round
to BF16 in shared memory, and run the 260 outputs (256 down, 4 inject) with **one partial sum a stream**.
Sum each stream's squares in the same pass. The norm's `1/rms` is one factor a stream and row, so it
applies to the partials afterwards and needs no pass of its own.

**Launch B, up, mean and write.** Finish the down projection from the partials (scale, sum, SiLU) into
shared memory. Tile the output by hidden column, with the same column of all four streams in one block:
128 rows × 32 columns × 4 streams is a 128 × 128 tile. The gates stay in registers; the epilogue reads
the four stream values, forms the gated mean and stores the updated residual.

Only B writes `x`, and each block owns its columns, so no block reads what another writes. A must copy
the old write gates before replacing them, as the decode kernel does.

This moves about 136 MiB a site. At today's rate that is 10 ms instead of 28: 18 waited, 16 scaled.

### Stages

1. **Stack inject under down** as one [260 × 8192] matrix at load, one GEMM and one rounding. This alone
   removes 64 MiB a site, about 4 ms, with no new kernel. It also proves the numerics change is harmless.
2. **Launches A and B**, with the write before the FFN's read fused in.
3. **Fuse the FFN's write into the next layer's read.** Fall back to a separate write before a layer with
   an n-gram embedding (layer 2 adds to every stream first), after the last layer, and wherever a tap,
   steering or a probe looks at the residual between layers.

- **Where:** `amql_hyper.cu` and `GpuEngine.Hyper.cs`. Keep it out of `amql_engine.cu`, the slow file to
  compile. Generic over streams, widths and rank; other shapes decline with -100 and take today's path.
- **Risk:** launch A's shape is awkward. K is 8,192 and there are few outputs, so either the weights or
  `x` are read again between blocks. The weights are 4 MiB and stay in L2. If A runs under 60% of the
  current byte rate, half the gain is gone.
- **Stop if** stage 2 saves under 8 ms on the chunk.
- **Do not revive** `AMQL_HYPER_INJECT=1`. It drifts by ~5% at width 8,192 for a reason never found.
  Stage 1 replaces it.

## 3. Fused prompt attention for NVFP4 KV

`flash_prefill` (commit 54ce893) keeps scores in registers and gave +14% on an 8K prompt on the GB10. It
**returns -200 for NVFP4 rows** (`amql_engine.cu`, "NVFP4 rows would be decoded a value at a time here,
not yet measured"). This container records `kv_format: nvfp4`, so Qwen4 never takes that kernel: its
prompts still widen the whole span to f32, write the scores to memory and run two GEMMs.

- **Build:** an NVFP4 branch in `fa_load_kv`. Load 16 bytes (32 values) a lane, expand through the
  16-entry table, multiply by the block and head scales, store FP16 in shared memory.
  `rows_listed_kernel` already decodes this way. Handle the exact-prefix rows per key, not per span.
- **Expect:** the GB10 result implies about 40% off the attention's time, so 4 ms here.
- **Check:** against the GEMM path on the same cache; block lists; spans crossing the exact prefix.

## 4. Attention past 8K positions

Agent conversations run at 50K-200K tokens, so this is likely the change users notice most.

Past 8,192 positions each row reads its own 2,048 listed keys in f32 on the CUDA cores
(`rows_listed_kernel`). That is the largest call from 16K up, about a quarter of the chunk. Neighbouring
rows choose mostly the same blocks and each reads them again: 1.24 GB a layer.

- **Build:** tiles of 16 rows, the mma's own row count. Each tile takes the union of its rows' blocks and
  tails (`rows_union_kernel` makes this already), stages those keys as FP16 with change 3's loader, and
  scores all 8 query heads of the KV head on the tensor cores. A bit a (row, block) masks the softmax.
- **Why it should win now:** the earlier union attempt used 64-row tiles, whose unions cover 60-90% of
  the span, gathered them to memory and called cuBLAS. At 16 rows the union is about 3x one row's list
  (measured), so 16 rows read 3 lists instead of 16: 0.23 GB a layer, 5.3x less. It does 3x the
  products, on cores with about 4x the FP16 rate of f32.
- **Expect:** 36 ms to about 12.
- **Risk:** the 3x is an average. Where a tile's union passes a limit (start at 6x), run that tile through
  the listed kernel.
- **Stop if** it does not halve the call at 32K.

## 5. Block selection without the per-head score buffer

`index select` is the one part that grows with context: 1.0, 3.5, 5.7, 11.5 ms, so about 23 at 128K if it
keeps doubling. `amqe_index_select_rows` writes every head's score of every block (rows × 4 heads × blocks
in f32, 268 MB a layer at 64K), and a second kernel reads them back to form the sum of relu.

- **Build:** score on the tensor cores with the four heads of a (row, block) in one tile, and form the
  relu sum in the epilogue. Only the summed scores are written, a fifth of the bytes written now.
- **Expect:** about half the call.
- **Risk:** FP16 inputs can flip blocks of nearly equal score. Count rows whose lists differ and hold the
  result to the KL limit below; keep the keys in f32 with TF32 products if it fails.

## 6-7. After a new profile

**6. Gated DeltaNet, 14.7 ms.** The chunked path writes three transposed key/query arrays, U, P and a state
snapshot a chunk to device memory, then reads them back: roughly 250 MB a layer. Try, in order:
computing a chunk's output in the block that already holds its state (drops the snapshots), then tensor
cores for the Q·Kᵀ and K·Kᵀ tiles. Keep the state in f32. Stop if the first saves under 2 ms, because it
trades parallel work for serial work.

**7. W4A4 where it is cheap.** Everywhere, it saves ~11 ms of expert time and costs 0.4-2.3% perplexity, so
it was rightly left opt-in. Measure the KL of switching one layer at a time, rank them, and enable the best
half. Record the layer list in the container as the KV format is, so nothing is keyed on the model.
If too few layers qualify, try two-term activations: quantise `x`, then quantise the remainder, two FP4
products against one weight read. An 8-bit activation is not an option with these weights, since the
hardware's block-scaled FP8 form takes one power-of-two scale per 32 values, not NVFP4's E4M3 per 16.

## Decode

Built 2026-12-22. On the RTX 5090, in tok/s (512-token prompt, 200 tokens of a code reply, two rounds of
separate launches in turn; at 8K, 128 tokens, best of 3):

| | Before (b9cd48d) | Router fix alone | All of it |
|---|---|---|---|
| Plain | 212-215 | 236-237 | **245-249** (+15%) |
| Block drafter, 2 drafts | 309-315 | 329-331 | **359-361** (+15%) |
| Block drafter, 3 drafts | 305-310 | 321-324 | **361-362** (+17%) |
| Plain at 8K, FP16 KV | 177.5 | | **214.4** (+21%) |
| Plain at 8K, NVFP4 KV | 170.3 | | **197.0** (+16%) |

**Part of this is a repair.** b049b22's prompt router returned before the split router's scores were
allocated. A captured step cannot allocate, so every step kept the one-block router (~19 µs a layer, not
~9), and plain decode lost about 10%. Against decode without that fault the new kernels give 4-5% plain
and 9-12% with drafts. Prompt speed is unchanged.

No output bit changes: checksums at 8K, reply hashes, and every draft run equal to plain decode.

- **Block attention** fetches eight keys ahead, and a key's scales with it. This is most of the gain at 8K.
- **Dense 4-bit products of 4-8 rows** use fewer blocks. Each block stages all of x, so more blocks than run
  at once read it again. 15-22% a call. The drafter's 6,144-wide product, too wide for eight rows
  together, runs as four and the rest (42 to 32 µs).
- **The DeltaNet scan** stages its rows in shared memory and forms their norms together: ~2 µs a layer.
- **Expert products** fetch the next run's weights and scales early; the **gated read** takes four
  outputs a warp at every row count. Under 1 µs a call each.
- **A rewind** is one launch (`amqe_copy_many`) in place of ~60 copies: 0.2-0.5 ms to ~0.1 ms a step.

**8-bit gated-residual weights: closed.** The MXFP8 read, timed alone, takes as long as BF16's (19.6 against
19.7 µs at one row, 25.6 against 24.8 at five), so half the bytes buy nothing.

**The KL limit of 0.01 cannot judge a weight that feeds the residual.** Moving one gated-residual weight in
1,000 by its last BF16 bit gives KL 0.063 and top-1 89.2% over 2,048 tokens; int8 rows give 0.087 and 87.4%,
MXFP8 0.081 and 87.4%. The unchanged weights reloaded give exactly 0. So most of that KL is this model
amplifying any change at all. Compare a candidate with such a control, and use perplexity over enough
text. The head's 0.0003 is small because nothing is computed after the head.

Left: a verify still grows from 4.2 ms at one row to 8.1 at five, mostly in the experts' and dense
products, which at five rows are near the memory's bandwidth.

Any new verify kernel must give each row the bits a one-row step gives. That is what keeps speculation
lossless, and it is where the tensor-core experts (`AMQE_MOE_TC`) failed.

## Already tried; do not repeat

| Idea | Result |
|---|---|
| Larger chunks on 32 GB | slower, and less than 3 GB left free. Sweep again after change 2 |
| Graph capture of prompt chunks | at most ~4% to gain, re-captured every chunk |
| Union attention at 64-row tiles through cuBLAS | no faster than the mask |
| Tensor-core experts for decode | verify 8.0 against 8.06 ms, and not lossless |
| 8-bit gated residual | no faster than BF16 (see Decode) |
| Gated residual in two passes, the norm folded into the down product | no faster on the DGX (3.64 against 3.65 ms at 4,096 rows): storing the residual costs 1.2 ms either way. Reading all four streams side by side was 2.8 times slower |
| Shrinking the dense cache to afford bigger chunks | loses more than it gains |

## How each change is accepted

1. **Same process, alternated arms**, nothing else on the GPU; separate launches vary by more than most of
   these changes save. Each change has an environment switch that restores the old path.
2. **Bits.** Change 1 must keep every checksum. The others change the order of sums, so they need the
   parity suites and a gate over whole prompt chunks: KL from the f32 products no larger than the old
   path's (`Prompt_Paths_Are_As_Close_To_F32_On_A_Real_Container`). `quantise compare` cannot serve: it
   reads 8 rows at a time, so it never runs the prompt kernels.
3. **Quality.** Change 7 also takes the three-domain perplexity gate in nvfp4-moe-perf.md.
4. **Memory.** At least 3 GB free on the 5090 after pp32000.
5. **Both devices.** Bench the GB10 before making a default: its chunks are 4,096 rows and its bandwidth
   is a seventh, so changes 2, 4 and 5 should gain more there.

## Sources

- Measurements: `.qwen/tmp/route-bench` and one `--profile-at` run over this folder's text (2026-12-22), nvfp4-moe-perf.md, gpu-performance.md, block-drafter.md.
- mma forms and scale types: [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html),
  [CUTLASS warp ops](https://docs.nvidia.com/cutlass/4.6.0/media/docs/pythonDSL/cute_dsl_api/cute_nvgpu_warp.html).
- RTX 5090 bandwidth and L2: [TechPowerUp](https://techpowerup.com/review/nvidia-geforce-rtx-5090-founders-edition),
  [HotHardware](https://hothardware.com/reviews/nvidia-geforce-rtx-5090-review?page=1).

## Checking drafts, 2026-12-25

Where a verified step goes on a DGX Spark (GB10), from the kernels timed one at a time on the node, for 5 and 8
rows (the model's 40 layers, 10 of them with indexed attention):

| Part | 5 rows | 8 rows | |
|---|---|---|---|
| Experts | 10.6 ms | 17.1 ms | at memory speed: 220 to 240 GB/s for the distinct experts read |
| Indexed attention, 2,048 keys, NVFP4 cache | 7.3 ms | 11.7 ms | now 1.3 and 1.9 ms |
| Gated residual reads | 4.2 ms | 5.9 ms | |
| Gated DeltaNet, with a state saved a row | 1.7 ms | 3.0 ms | 0.7 and 0.9 ms without the saved states |
| The drafter's head, before the verify | 4.3 ms | 4.3 ms | now 1.3 ms |

**Indexed attention.** The kernel had a block a query head, so the 8 query heads that share a KV head each decoded
the same NVFP4 keys and values. `block_attention_group_kernel` decodes each once for all of them: 6 times as fast
on the GB10 (1 row 156 to 38 µs a layer, 5 rows 727 to 130, 8 rows 1,168 to 195), values within 5e-7, and a row's
bits still do not depend on the rows beside it. `AMQE_BLOCK_GROUP=0` keeps the old kernel. It takes heads 128 or
256 wide, 4 or 8 to a KV head; any other shape runs as before. A context shorter than 2,048 tokens gains less,
having fewer keys.

**The recurrent state.** A verify saved every Gated DeltaNet layer's state after each row, 2 MB a layer and row, in
case the drafts after it were dropped. A row only turns the state S into decay·S + k·Δ, so the state before the rows
is saved once with each row's k, Δ and decay, and `amqe_gdn_restore` forms the state after the rows kept, for every
layer in one launch, with the bits the rows alone would have given. A running reply also holds about 370 MB less.
On the RTX 5090 a verify of 8 rows takes 11.5 to 11.7 ms instead of 11.8 to 12.0; it was not timed
alone on a DGX Spark.

On the RTX 5090 with a prompt of about 7,000 tokens (`bench --draft`, "auto", every reply the same as plain decode's):

| Reply | Before | Now |
|---|---|---|
| JSON from a table | 481 tok/s | 562 to 573 |
| C# class | 310 tok/s | 386 to 393 |

The code reply differs in its text from the old kernel's (rounding), so its two figures are not of the same tokens.
On a DGX Spark, through the live server (DGX-02, one reply at a time, 2026-12-25):

| Reply | Before (`983f9b55`) | Now (`d2a14394`) |
|---|---|---|
| JSON, short prompt | 128 to 140 tok/s | 140 to 157 |
| Code, short prompt | 106 to 109 tok/s | 124 to 130 |
| Prose | 68 tok/s | 72 to 73 |
| JSON after 29,800 tokens | 118 tok/s (51.4 ms a step) | 139 (45.4 ms) |
| Code after 29,200 tokens | 88 tok/s | 90 |
| Code after 5,200 tokens | 100 tok/s | 95 (fewer drafts kept) |

**Restart points and prompts read by two servers.** In `d2a14394` a shared read stopped at 20,480 tokens to keep a
restart point even when the rest was too short to share. `d68f48bd` stops only when the rest is shared too. Fresh
prompts on DGX-02 with both servers idle, three each:

| Prompt | `d2a14394` | `d68f48bd` |
|---|---|---|
| 29,250 tokens | 4,130 to 4,209 tok/s (DGX-01) | 5,417 to 5,486 |
| 42,800 tokens | 4,999 tok/s (DGX-01, one) | 4,852 to 4,976 |

The longer prompt still stops once for its point, so it is read as two shared reads.
