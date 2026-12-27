# NVFP4 MoE prompt and decode performance (Qwen4-35B-A3B)

Status: in progress (started 2026-12-05). Target model:
`containers/Qwen4-35B-A3B-nvfp4-gptq` (40 layers, hidden 2048, NVFP4-GPTQ routed
experts and dense projections, BF16 PLE n-gram tables, embedding and head).
Target device: RTX 5090, 32 GB. Companion to [gpu-performance.md](gpu-performance.md).

## Constraints

- **VRAM headroom.** The card is shared with the desktop. Keep at least ~3–4 GB
  free at all times; any new device cache is budgeted and evicts, never grows
  without bound.
- **Host RAM modest.** No whole-table or whole-model managed copies. The PLE
  tables stay in the container and are read row-wise (`GpuEngine.Ngram.cs`);
  keep it that way.
- **No new listening servers** while unattended (Windows firewall approval
  blocks them). Measure with `amql-cli bench` and the test suite only.

## What already exists (working tree, uncommitted at the start)

- Fused FP4 expert GEMM (`moe_fp4_gemm_kernel`, `amql_moe.cu`): packed NVFP4/MXFP4
  weights decoded into shared memory as BF16 and multiplied on WMMA tensor cores;
  no intermediate whole-expert decode, no cuBLAS trip. Off switch:
  `AMQE_MOE_FP4_GEMM=0`. Shape gate: `n % 64 == 0 && k % 64 == 0`.
- Prompt chunks sized for routed models (`GpuEngine.MoeChunkRows`): 4096 on
  ≥64 GB devices, else 1024; `AMQL_PROMPT_CHUNK` overrides (512–16384).
  Row-grouping splits at the device's shared-memory limit (`moe_group_rows`).
- Shared multi-prompt passes (`GpuEngine.PrefillMany`, `SharedPass`;
  server `AdmitTogether`): several prompts' rows share a chunk so each expert
  sees more rows at once; per-segment attention/indexer/GDN/n-gram.

## The model's shapes (from `source_config.json`)

40 layers: 30 Gated DeltaNet + 10 full attention, every 4th layer full. The full
attention is **block-sparse** (an indexer selects blocks, budget 2048, compress
ratio 4), so the dense score-materialising prompt attention path is not this
model's hot path. Hidden 2048, 256 experts, top-8, `moe_intermediate_size` 512,
shared expert 512. Expert GEMMs: gate·up 1024×2048, down 2048×512 — both pass the
fused kernel's `%64` gate. PLE n-gram is **one layer (layer 2)**; its ~40 GB BF16
table stays in the container (host row gathers), which is why decode steps run
uncaptured on a 32 GB card.

Device footprint estimate: experts ≈18 GB FP4, dense FP4 ≈0.8 GB, embedding/head
BF16 ≈2 GB, scratch ≈0.3–1.2 GB by chunk size. Dense FP4 decoded to BF16 would be
≈2.6 GB — a cache of that size fits the headroom budget.

Expert weight traffic per chunk (all 256 experts touched): ≈24 GB at chunk 1024
(~1 block of 32 pairs per expert). At chunk 4096 the fused kernel re-reads each
expert's weights ~4× (one CTA per 32-row block) — **weight-stationary reuse is
what makes larger chunks pay**, roughly halving per-token expert traffic.

## Phases

| # | Change | Status |
|---|--------|--------|
| 0 | Baseline + per-call profile on the real container (`bench --profile`, `--text`) | **done** (above) |
| 1 | Weight-stationary expert kernel: a CTA takes a run of up to R=4 row-blocks of one expert, decoding each weight tile once per K-step (`AMQE_MOE_WS`) | **shipped on** |
| 2 | Dense FP4 decode cache, budgeted with a device reserve (`AMQE_DENSE_CACHE_MB`) | **shipped on** |
| 3 | PDL on FP4 prompt passes only (decode keeps it off — measured loss there) | **shipped on** |
| 4 | Shared passes: head + logits download only when a prompt completes in the pass | **shipped on** |
| 5 | Hyper read for ≤8 rows in two multi-block launches (was: one block a row, slower) | **shipped on** (`AMQL_HYPER_FUSED=0` off); see "Decode: the gated read in two launches" |
| 6a | Router top-k by argmax rounds (was O(E²)) | **shipped on** |
| 6b | Inject dot kernel for prompt rows | opt-in (`AMQL_HYPER_INJECT=1`): diverges at width 8192, under investigation |
| 7 | PLE gather overlap: hash at pass start + event mark, host read overlaps layers 0–1 | **shipped on** |
| 8 | Chunk-size sweep with the weight-stationary kernel (`AMQL_PROMPT_CHUNK`) | measuring |
| 9 | Indexed attention at long context: per-row listed attention past 8K positions, the indexer's scores as one GEMM ([gpu-performance.md](gpu-performance.md#block-sparse-attention)); graph capture of the steady chunk measured not worth it (below) | listed attention built |
| 10 | Expert blocks planned on the device: no host sync in a routed layer (`AMQE_MOE_DEVICE_PLAN`) | **shipped on** |

## Baseline (2026-12-05, RTX 5090, working tree before this effort's changes)

`bench --text corpus.txt`, best of 2, idle GPU:

| Run | Prefill | Decode | Checksum |
|---|---|---|---|
| pp4096 (chunks 1024) | 3006 tok/s | 78.6 tok/s | `043998fcbf60a993` |
| pp512 | 5312 tok/s | 80.9 tok/s | `c4d9c6f7eb52bbad` |
| pp4096, `AMQE_MOE_FP4_GEMM=0` | 2655 tok/s | 74.9 tok/s | `d7d30f6132260bfe` |

Load + warm-up ~14 s; process private bytes ~26 GiB; the GPU is fully released
after the run. The fused expert GEMM already gives +13% at pp4096.

Per-call profile (`bench --profile`), 512-row prefill, 135 ms total:
experts 31 ms, **block attention 24 ms**, dense linear 13 ms, **hyper-connection
ops ~31 ms summed**, GDN 8 ms, route 5 ms, PLE host gather 5 ms, shared expert
7 ms. Decode step (profiled, uncaptured, 27 ms): **hyper ops ~12 ms (44%)**,
PLE gather 3.6 ms, experts ~3 ms, route 1.4 ms.

What the profile changed in the plan:

- The **hyper-connection read is 7 launches × 2 sites × 40 layers = 560 kernels
  a step**, launch/latency-bound at decode rows. A fused one-launch read for
  ≤8 rows (norm → down → silu → up → inject → gated mean, one block a row) is
  the biggest decode lever, ahead of the expert work.
- The router's top-k ranking was **O(E²)** per row (65k comparisons at 256
  experts); topK rounds of block argmax give the same choice and order at
  topK·E.
- The inject projection (4 output rows) is a shape cuBLAS handles poorly at
  prompt rows (~60 µs a site); a dot-a-(row,stream) kernel replaces it.
- pp512 outruns pp4096 per token because indexed attention grows with context
  (budget 2048 keys) and the fused expert kernel re-reads weights per 32-row
  block — the weight-stationary run kernel is what lets larger chunks pay.
- The PLE gather syncs the whole stream mid-pass. The hash depends only on the
  tokens and history, so it runs at the pass's start with an event mark; the
  host read then waits on the mark alone and overlaps the layers before the
  gather.

Batch 1 (prefill): weight-stationary expert runs (`AMQE_MOE_WS=0` off),
budgeted dense BF16 decode cache (`AMQE_DENSE_CACHE_MB`, 0 off, 2.5 GB device
reserve), head gating on shared passes, PDL on FP4 prompt passes only
(`AMQL_FP4_PREFILL_PDL=0` off). None of these changes the numerics: the bench
checksums must equal the baseline's.

Batch 2 (decode + hyper): fused small-rows hyper read, router argmax top-k,
inject kernel, PLE gather overlap. The fused read and argmax change reduction
order only (same products), so logits move by rounding at most; verified
against the managed path and the parity suites.

**A bug the parity suites caught:** the inject projection (`Inject_s`) is
*width*-wide (streams·hidden), but the first fused read and inject kernel
dotted only over stream `s`'s *hidden*-wide slice — a quarter of the row at
four streams. The down/up/read phases were correct (full width), so the error
was confined to the write gates; `GpuEngineTests`, `SharedPrefillTests` and
`HyperEngineTests` flagged it on the GDN/MTP/MXFP8 Qwen4 fixtures (6 failures).
Fixed to dot the whole width-wide normed row; **62/62 pass**.

## Verification

- `SharedPrefillTests` (arch-zoo families incl. `qwen4_exp-gdn-tiny`, `qwen3_moe`)
  and the existing `GpuEngineTests` parity suites, both prefill modes.
- `bench --compare` against the managed path (independent oracle) and the bench
  **checksum** before/after any change that claims not to alter numerics.
- Real-container shared-prefill test via `AMQL_SHARED_PREFILL_CONTAINER`.
- VRAM/RAM watch: `nvidia-smi` and the bench `memory:` line around every run.

## Measurements

Batch 1 (weight-stationary runs, dense cache, prefill PDL, head gating):
**the pp4096 and pp512 checksums are bit-identical to the baseline's**
(`043998fcbf60a993`, `c4d9c6f7eb52bbad`) across every A/B variant — the
changes move no numerics, as designed.

A caution on measuring: runs taken while nvcc compiles beside them lose
throughput to CPU contention (the MoE path syncs per layer for its counts,
and the PLE gather reads on the host). All figures below are from an idle
machine unless noted.

**Build mode matters.** The first incremental build compiled each source with
`-dc` (relocatable device code) for fast relinking. That produced a DLL ~23%
slower at pp4096 than the whole-program build of the *same numerics*
(checksums identical, every optimisation switch off): 2318 vs 3006 tok/s.
`-dc` keeps device symbols relocatable and optimises less. The incremental
build now compiles each file whole-program (`nvcc -c`, no `-dc`) — exactly
what the single-invocation `build-cuda.cmd` does per file — and links the
self-contained objects. Keep it that way.

**Chunk size changes the checksum, by design.** cuBLAS picks its kernel and
tiling by the row count, so a different prompt chunk changes the dense GEMMs'
reduction order: pp4096 at chunk 4096 checksums `2e0e45aa694565ef` against
`043998fcbf60a993` at chunk 1024, with every batch-1 switch off too. This is
config-inherent rounding, not a regression; the parity suites and `--compare`
guard quality across it.

Idle batch-1 reference (the `-dc` build): pp4096 2318, pp512 5072 — the
`-dc` penalty above, not a source regression (checksums identical).

## Results (whole-program build, idle RTX 5090)

Shipped defaults: weight-stationary expert runs, dense decode cache, prefill
PDL, shared-pass head gating, router argmax top-k, PLE gather overlap. The
fused decode read and the inject dot kernel are **opt-in** (see below).

| Metric | Baseline | After | Δ |
|---|---|---|---|
| pp4096 (chunk 1024) | 3006 tok/s | 3142 tok/s | +4.5% |
| pp512 | 5312 tok/s | 5531 tok/s | +4% |
| tg64 (best of 3) | 80.9 tok/s | 87.4 tok/s | +8% |

Decode gain is the router argmax top-k plus the PLE gather overlap (PLE overlap
alone ≈ +2.6 tok/s). Prefill gain is the dense cache + prefill PDL at chunk
1024; larger chunks with the weight-stationary kernel are swept below.

**Two experiments kept opt-in, not shipped on:**

- *Fused one-launch decode read* (then `AMQL_HYPER_FUSED=1`): correct — greedy decode
  matches the seven-launch path token for token on the real 35B — but **slower**
  there (tg64 ≈ 30 vs 87 tok/s). One block a row puts the down/up GEMVs on a
  single SM; the seven-launch path spreads them over many. **Replaced** (2026-12-07)
  by the two-launch multi-block read below, which ships on.
- *Inject dot kernel* (`AMQL_HYPER_INJECT=1`): matches the tiny fixtures but
  diverges from the cuBLAS GEMM on the real 35B at width 8192 (the
  real-container shared-prefill test catches a ~5% logit drift on long prompts).
  Root cause not yet found; the cuBLAS GEMM stays the default. The fused read's
  own inject phase is validated correct at scale.

(chunk sweep and gemma parity filled in below)

### Chunk sweep (pp4096 unless noted, idle, shipped defaults)

| Chunk | pp tok/s | Checksum |
|---|---|---|
| 1024 (default on 32 GB) | **3131** | `043998fcbf60a993` (= baseline) |
| 2048 | 3026 | `a5973cb0fc780dfc` |
| 4096 | 2968 | `2e0e45aa694565ef` |
| 4096, `AMQE_MOE_WS=0` | 2971 | `2e0e45aa694565ef` |
| 8192 prompt, chunk 4096 | 2629 | `8356b134f3523f98` |

Larger chunks are **slower** here, and the weight-stationary kernel makes no
measurable difference at chunk 4096 (2968 vs 2971 off). On this model the
experts are only ~23% of prefill; indexed attention and the hyper-connection
ops dominate, and a bigger chunk spends more on scratch and attention than it
saves on expert weight traffic. **Keep the 1024 default.** The weight-stationary
kernel stays (bit-identical, and it pays on models/configs where experts
dominate); the chunk default is unchanged. The next prefill lever is the
indexed attention and a *multi-block* hyper read, not bigger chunks.

### Parity

- Zoo suites (`GpuEngineTests`, `SharedPrefillTests`, `QuantisedCheckpointTests`,
  `HyperEngineTests`): **62/62**, including `gemma4-moe` (exact) and the Qwen4
  GDN/MTP/NVFP4/MXFP8 fixtures — the router argmax and weight-stationary kernel
  are held to the managed oracle there.
- Real-container shared-prefill (`AMQL_SHARED_PREFILL_CONTAINER`, exact f32):
  **passes** with the shipped defaults (worst share ≤ 3%).
- Greedy decode on the real 35B: fused read on/off give the **same tokens**.
- `bench --compare` on `gemma-4-26b-a4b-nvfp4-gptq` shows a GPU-vs-managed
  divergence (31% at step 1). This is **pre-existing**, not from this work: the
  changes that touch gemma (router argmax, weight-stationary, dense cache) are
  bit-identical and zoo-validated for `gemma4-moe`. Worth a separate look. Note
  the managed reference for a 26B model took ~47 GiB of managed heap (67 GiB
  process) — do not run `--compare` on large models unattended on a shared box.
## Decode: the gated read in two launches (2026-12-07)

### Where a decode step's time goes

Measured with Nsight Systems on the captured step (`nsys profile -t cuda
--cuda-graph-trace=node`, `bench --prompt-tokens 512 --steps 64 --text corpus.txt`,
`AMQL_NGRAM_FORMAT=q8`), per step over the last 60 steps. Tracing slows the step
(~7.2 ms against 6.8 ms untraced).

| | Seven-launch read | Two-launch read |
|---|---|---|
| step, first kernel to last | 7.19 ms | 6.40 ms |
| kernels | 1,199 | 796 |
| kernel time, summed | 6.29 ms | 5.62 ms |
| gaps between kernels | 0.91 ms | 0.79 ms |

**The step is not launch-bound**: kernels run for ~88% of it, the gaps between them
are ~0.8 µs each. The weights a token reads (~2.5–2.8 GB: the BF16 head ~1 GB, the
BF16 hyper weights ~0.65 GB, dense FP4 ~0.8 GB, eight experts and the shared expert a
layer ~0.3 GB) would take ~1.6 ms at the GEMV's 1.65 TB/s, so the time is in kernels
that run well below bandwidth, not in launches. The largest, by summed time on the
seven-launch path:

| Kernel | per step | count | each |
|---|---|---|---|
| dense GEMV (`gemv_kernel`, all shapes; 242 of the 415 were the hyper read's) | 2.91 ms | 415 | 7.0 µs |
| **router** (`moe_route_kernel`) | **1.14 ms** | 40 | 28.6 µs |
| expert mix + GEMV | 0.92 ms | 80 | |
| hyper read's other kernels (grouped norm, act, gated mean) | 0.39 ms | 326 | |
| block attention | 0.27 ms | 10 | 26.7 µs |
| GDN scan | 0.21 ms | 30 | 7.0 µs |

The hyper read was ~1.5 ms of kernel time a step (its three GEMVs and four small
kernels at 81 sites: 40 layers × 2 and the final mixer). The **router is the next
target outside the hyper path**: it runs one block a row, so at decode one SM streams
the whole 256 × 2048 BF16 router (1 MB) — 29 µs where a multi-block GEMV would take
~1–2 µs, ~1.1 ms a step (`amql_moe.cu`, not changed here).

### The two-launch read

`amqe_hyper_read` (`amql_hyper.cu`), for 1–8 rows (decode, batch decode, verify):

1. **down + inject, split by stream.** A block takes RW output rows (default 2,
   `AMQL_HYPER_RW`) and one stream's `h` columns; the grouped RMS norm is fused into the
   dot loop as the engine fuses an RMS norm (each warp sums x² and w·x·(g+off)), and the
   block writes one partial per (row, output, stream) plus each stream's Σx² to scratch.
   The four inject rows ride along as extra outputs. 520 blocks at one row.
2. **up + gated mean.** Each block first finishes the down projection from the partials
   (Σ_s rsqrt(ss_s/h+eps)·dot_s, silu(/S)) into shared memory, block 0 writing the
   write gates; then a warp a hidden column, its lanes split by stream, so the S gates of
   a column meet in one warp and the gated mean is the epilogue.

Opt-in (`AMQL_HYPER_FUSED_WRITE=1`): the mixer's gated write, which comes just before
the FFN's read, rides in it — launch 1 reads x + branch·inject for its sums and launch 2
(whose warps own a column of every stream) stores the same values into x. Bit-identical
to the separate write (the bench checksum does not move), but it saves one 0.75 µs
launch at 40 sites and measured no faster: tg128 163.1 tok/s apart against 163.0 fused,
alternated twice on a busier machine (each best of 3). Left off.

Each output's sum order depends on the shape only, never on the row count, so verify
rows equal one-row decode. Against the seven-launch path the products are the same in
another order.

Traced, the hyper read is now 4.6 µs (down) + 4.2 µs (up) a site, ~0.71 ms a step,
against ~1.5 ms; both kernels run at ~0.9–1 TB/s on 4 MB of BF16 each.

### Results (RTX 5090, idle, under the machine's heavy-job lock, best of 3)

`bench Qwen4-35B-A3B-nvfp4-gptq --prompt-tokens 512 --steps 128 --text corpus.txt`,
`AMQL_NGRAM_FORMAT=q8` (pinned Q8 table; the table's form does not change decode speed):

| | `AMQL_HYPER_FUSED=0` (seven launches) | two launches |
|---|---|---|
| tg128 | 148.4 tok/s (6.74 ms) | 166.4 tok/s (6.01 ms) |
| batch 1 / 2 / 4 / 8 (tok/s total) | 148.7 / 246.6 / 373.5 / 397.8 | 166.9 / 274.6 / 394.1 / 451.7 |
| verify, MTP drafts 1 / 3 / 7 (ms a verify) | 8.10 / 10.97 / 20.66 | 7.43 / 10.34 / 18.59 |
| MTP, drafts paced (`draft auto`) | 153.5 tok/s | 162.0 tok/s |
| checksum | `9e9de576dbd38cfb` (unchanged from before this work) | `fbf6212a7efddd33` |

Correctness: greedy decode over 128 steps after the 512-token corpus prompt gives the
seven-launch path's tokens exactly (worst logit drift 5.1e-5 of the peak logit;
`Few_Rows_Hyper_Read_Decodes_The_Same_Tokens_On_A_Real_Container`, run with
`AMQL_HYPER_READ_CONTAINER`); the draft bench's replies are the same hash on both paths
and every draft count gives plain decode's 128 tokens. Parity suites (`HyperEngineTests`
incl. the new `Engine_Few_Rows_Hyper_Read_Matches_Seven_Launches` over 1–8 prompt rows,
steps, a batch and a 4-row verify; `BatchedSpeculationTests`, `GpuEngineTests`,
`SharedPrefillTests`, `QuantisedCheckpointTests`, `Qwen4MtpTests`, `Fp4EngineTests`,
`TensorParallelHyperTests`): 96/96. Prompts (more than 8 rows) keep the seven-launch
path and its numerics.

The inject dot kernel (`AMQL_HYPER_INJECT=1`, prompt rows) is not used by this work and
stays opt-in; its divergence at width 8192 is still not found.



## Expert blocks planned on the device (2026-12-07)

**Where a chunk waited.** A routed layer's prompt rows (64 or more) grouped
their (row, slot) pairs by expert on the device (`moe_group_kernel`), then
`moe_experts_prompt` downloaded the per-expert counts and **synchronised the
stream** to lay out the expert GEMM's 32-row blocks, the weight-stationary runs
and (for the cuBLAS fallback) the pointer tables on the host, and uploaded them.
One sync per routed layer per grouping piece: 40 a 1,024-row chunk on this
model, 160 for a 4,096-token prompt. Measured on the host plan (pp4096, chunk
1024, timing events around the sync): the GPU sat idle **~65 µs a sync** (from
the count download's end to the next upload), while the CPU had been **~2.5 ms
ahead** when it blocked. An nsys trace of one pp4096 pass: GPU idle 42.0 ms of
488 ms, of which 21.0 ms in 280 gaps over 20 µs, mostly count download → table
upload → gather.

**What replaced it.** When both expert products take the fused FP4 GEMM
(NVFP4/MXFP4, `%64` shapes), `moe_plan_kernel` (one CTA) builds the same
layout from the counts in device memory: block scans of pairs, blocks and runs,
each expert's blocks and runs written at its offset, the tails zeroed. The
gather, GEMM (plain or weight-stationary), GLU and scatter kernels launch over
the most blocks the pairs can make (`(pairs + 31·min(experts, pairs)) / 32`) and
stop at the first empty one. The run length R is picked on the device as the
host did (from the mean blocks per expert used), capped by the template the
host launches (2, or 4 when the pairs exceed two blocks an expert). The blocks,
their order and the pairs in each are the host's, so every pair's output is the
same bits. `AMQE_MOE_DEVICE_PLAN=0` keeps the host layout. BF16 and MXFP8
experts, shapes off the `%64` gate and `AMQE_MOE_FP4_GEMM=0` still take the host
plan (the batched cuBLAS GEMM needs the counts on the host). Decode steps did
not sync before and are unchanged: up to 8 rows run a pair a group, and 9-63
rows group on the device with a fixed upper bound of groups.

nsys, same pp4096 pass with the device plan: GPU idle 28.1 ms of 470 ms, 7.7 ms
in 71 gaps over 20 µs; the remaining idle is ~20 ms of sub-5 µs kernel
boundaries (~9,800 kernels a 4,096-token pass, ~2 µs each).

**Checksums: unchanged.** pp512 `878eed699125e9cd`, pp4096 `e9e4f7dc168edef6`,
pp32000 `7af44eeedd057ec8`, before and after, in every run.

**Prefill, best of 3, `bench --text corpus.txt --steps 8`**, base and new DLL
in one lock session on a quiet machine:

| Prompt | Before | After | Δ |
|---|---|---|---|
| 512 | 7,495 tok/s | 7,578 tok/s | +1.1% |
| 4,096 | 8,613 tok/s | 8,841 tok/s | +2.6% |
| 32,000 | 4,407 tok/s | 4,533 tok/s | +2.9% |

The same new DLL with `AMQE_MOE_DEVICE_PLAN=0` (host plan, same session):
7,278 and 8,444 tok/s. Later sessions ran beside other work (CPU load 25-40%)
and swung ±10-20% run to run, more than the effect: base against device,
interleaved three times at best of 5, gave pp512 6,647/7,172/7,150 against
7,016/6,243/7,481 and pp4096 7,205/6,797/6,595 against 8,654/6,988/7,059. The
best of every session is the device plan's; no session shows it slower beyond
that noise. A busy CPU costs both paths far more than the sync did (pp4096 at
6,600-7,200 against 8,600 idle), so the busy-CPU sensitivity left after this
change is elsewhere (the PLE host gather, launch pacing), not in the experts.

**`MoeDevicePlanTests`** holds the device plan bit-for-bit to the host plan
(NVFP4 and MXFP4; spread and skewed routing, so runs of 2 and of 4 blocks; a
1,700-row chunk past one grouping; row scales; the softcapped GLU; a node's
range of experts) and one case to an f32 host reference. The arch-zoo fixtures
are too small for the fused GEMM's `%64` gate, so they do not reach this path.

**Graph capture of the prompt chunk: not built.** With the sync gone the CPU
stays ahead of the GPU (it was ~2.5 ms ahead even with the sync), so launch cost
is already hidden; what is left is ~2 µs a kernel boundary that a graph would
shrink only in part (PDL already overlaps launches on FP4 prompts). A chunk's
kernels also take its position and lengths as launch arguments and the PLE layer
reads the host mid-pass, so a graph would need re-capturing or updating every
chunk and splitting at the n-gram layer. At most ~4% of a pass is in play
against that cost; not worth it now.

**Chunk size on a 32 GB card: keep 1,024.** With the default dense cache the
model at chunk 1,024 already peaks at ~29.3 GB of device memory (~31.6 GB with
the desktop's share of the 32.6 GB card, ~1 GB free) at pp4096 and pp32000,
before and after this change; larger chunks add ~0.3 MB a row of scratch and
would leave less than the 3-4 GB headroom rule, so they were not run at the
default. Chunk 512 (default cache): pp4096 7,072 and pp32000 3,617 tok/s, ~20%
slower than 1,024. With the dense cache cut to 1 GB to make room
(`AMQE_DENSE_CACHE_MB=1024`), pp4096 gave 3,952 / 5,545 / 6,444 tok/s at chunks
512 / 1,024 / 2,048 (4,096 and every pp32000 run from 1,024 up passed a
29.6 GB guard and were stopped): the dense cache is worth far more than a larger
chunk here, so trading it for chunk size loses.

## Decode: what a verify row costs, and x in shared memory (2026-12-10)

**Where a verify row's time goes.** An nsys trace (`--cuda-graph-trace=node`) of
`bench --steps 64 --draft 3`, kernels summed per captured pass (836 kernels each):
a plain step 5.14 ms, verifies of 1 / 2 / 3 / 4 rows 5.16 / 6.35 / 7.43 / 9.23 ms.
Per kernel, a 1-row verify against a 4-row one (µs a pass):

| Kernel | 1 row | 4 rows | Growth |
|---|---|---|---|
| FP4 dense GEMV (`gemv_kernel`) | 831 | 2,234 | +1,403 |
| expert gate/up (`moe_gemv`) | 416 | 1,067 | +651 |
| block attention | 274 | 763 | +489 |
| expert down + mix (`moe_mix`) | 514 | 861 | +347 |
| gated DeltaNet scan | 188 | 525 | +337 |
| gated read, down | 454 | 747 | +293 |
| gated read, up | 337 | 617 | +280 |
| BF16 non-head GEMVs | | | +162 |
| GDN conv prep | 71 | 140 | +69 |

The BF16 head (~669 µs) and the router stay flat. The largest grower, the FP4
GEMV, was bound on reading x, not the weights: a lane takes 32 elements (16 bytes
of weights), so the lanes of a warp read x 128 bytes apart and every float4 load
of x touched 32 cache lines. Its cost grew with the rows; at 4 rows the GDN input
projection (12,352 × 2,048) took 40 µs a call against 15 at one row.
Changing `AMQE_GEMV_RW` did not help (2: verify 6.49 / 7.71 / 9.27 ms against
6.65 / 7.67 / 9.13; 1: worse, 10.33 ms at 3 drafts), which pointed at x rather
than the weights.

**What changed.**

- `gemv_sx_kernel` (amql_engine.cu, NVFP4 only, 1 to 8 rows): the activation
  rows are staged in shared memory, each row's float4 `u` stored at
  `u ^ ((u >> 3) & 7)` so the lanes hit distinct banks; the first weight fetch is
  issued before the PDL wait and the next run's weights are fetched while the
  current one is summed. Every output keeps the old summation order (the same
  lane columns, the same group-of-8 dot, the same butterfly through a transposed
  `multi_warp_sum` with the same xor pairs, the same split combine), so the bits
  are the old kernel's at every row count and the split rule (row invariance
  included) is unchanged. It declines for other norms, x over 96 KB, odd strides
  or alignments. `AMQE_GEMV_SHARED_X=0` keeps `gemv_kernel`.
- `moe_gemv_sx_kernel` and `moe_mix_sx_kernel` (amql_moe.cu, 4-bit experts,
  decode: one pair a group, no ordering): the pair's x row (gate/up) or the topK
  GLU rows (down) staged the same way. The mix computes each (slot, output)
  partial on its lanes as before, then sums the slots in order and reduces the
  lanes with the same xor tree as `warp_sum`. Bit-exact against the old kernels
  at the real sizes (256 experts, hidden 2,048, inter 512, top 8) in a
  microbench at rows 1, 2, 4, 8; mix 12.5 / 13.8 / 19.8 / 31.7 µs to 6.9 / 7.6 /
  12.5 / 21.1 µs, gate/up 8.9 / 15.5 / 24.6 / 45.6 to 8.0 / 11.5 / 20.2 / 36.9 µs.
  `AMQE_MOE_SHARED_X=0` keeps the old kernels.
- The shared expert of a decode step (up to 8 rows, no dense FFN beside the
  experts) runs on the side stream beside the router and the routed experts and
  joins before the finish: it reads only the experts' input, written before the
  fork, and writes only its own scratch. `AMQE_SIDE_SHARED=0` runs it after them.
  Where neither the mixture nor the dense branch is normed and the finish cannot
  fuse the norms, the join adds the dense branch itself (the same single add);
  `AMQE_JOIN_DENSE=0` keeps the separate add. This model takes the fused finish,
  so that one does not run here.

**The FFN tail fold (task: six launches after the experts): not done.** At one
row the tail after the routed experts is shared up 5.2 µs, shared down 3.2,
`gate_rows` 2.0, `moe_finish` 1.3 (the add and the gated write are already
inside it on this model); ~4.6 µs of small kernels a layer, ~0.18 ms a step.
Running the shared expert beside the experts hides most of that instead, with
no change to any kernel or sum (measured below); a fused shared-expert kernel
would win little more.

**Results, one session, RTX 5090, `bench --prompt-tokens 512 --steps 128 --text
corpus.txt`, `AMQL_NGRAM_FORMAT=q8`**, the new DLL against the same DLL with all
three switches off (the old kernels and order), alternated, best of the runs:

| | Off | On |
|---|---|---|
| plain tg128 | 190.7 tok/s (5.24 ms) | 209.9 tok/s (4.76 ms) |
| draft 0, verify | 5.26 ms | 4.78 ms |
| draft 1: tok/s, draft / verify | 199.4, 0.61 / 6.44 ms | 222.1, 0.59 / 5.67 ms |
| draft 2 | 177.2, 0.98 / 7.40 ms | 197.3, 0.98 / 6.49 ms |
| draft 3 | 148.7, 1.38 / 9.11 ms | 170.8, 1.37 / 7.68 ms |
| `--batch 4` | 444.4 tok/s (9.00 ms) | 529.9 tok/s (7.55 ms) |
| batch 2 | 314.3 tok/s | 359.1 tok/s |
| pp512 | 8,074 tok/s | 8,062 tok/s |
| pp4096 | 9,456 tok/s | 9,438 tok/s |

A verify row past the first now costs ~0.85-1.2 ms against 0.95-1.7 ms. Every
draft run decoded 128 of 128 tokens as plain decode; the bench checksums are
unchanged (pp512 `fbf6212a7efddd33`, pp4096 `149561a8552ce5a6`). Prefill does not
take these kernels. Single runs per switch, same session: the GEMV alone took
the 3-draft verify 9.16 to 8.37 ms; the experts' kernels on top, 8.13 to 7.68 ms
(plain 199.7 to 207.2); the shared expert beside, 7.88 to 7.68 ms (plain 201.1
to 207.2).

**Tests.** `Fp4EngineTests.Shared_X_Kernels_And_The_Shared_Expert_Beside_Change_No_Bit`
(qwen3_5-gdn, qwen2_moe, qwen4_exp-gdn-tiny at NVFP4): prompts of 1 to 8 rows,
steps and verifies of 1 to 8 rows, all switches on against all off bit for bit,
each verify row equal to its step. The fixtures' expert width (32) is below what
`moe_mix_sx_kernel` takes, so that kernel is held only by the microbench and by
the real container's tokens and checksum.

**Done since (2026-12-22),** with block attention, the scan and the gated read's shape:
see [the speed plan's decode section](qwen4-speed-plan.md#decode). As it stood on 2026-12-10:
block attention (+0.49 ms over 3 extra rows) is latency-bound,
one block a (head, row, split) with a serial pass over the keys, and wants a
rewrite; the GDN scan's growth is mostly its per-row state snapshots for the
rewind; the gated read's down and up kernels (+0.57 ms together) are the next
candidates, untried here (`AMQL_HYPER_RW` not swept).

## Prompt experts at four bits both sides: W4A4 (2026-12-17)

**What.** A prompt chunk's NVFP4 experts can run with NVFP4 activations on the
FP4 tensor cores (`mma.sync kind::mxf4nvf4.block_scale`, m16n8k64): each token
is rounded once to E2M1 codes with an E4M3 scale per 16 values and an f32 scale
a row (amax / 2688), the gate/up product gathers its rows from those planes by
the plan's pair order, the GLU is rounded the same way as it is formed, and the
down product reads it straight. Weights are read as stored (no BF16 widening);
a CTA takes a run of up to R blocks of one expert against 128 weight rows, K in
stages of 128 values through a three-deep cp.async ring. The plan, the raw
products' layout and the scatter are the A16 path's. The fragment and scale
layouts follow basalt's NVFP4 expert GEMM (github.com/jesdga95/basalt, MIT).

**Opt-in.** Rounding the activations changes numerics: `AMQE_MOE_W4A4=1` takes
it for chunks of `AMQE_MOE_W4A4_FROM` rows or more (1,024); `amqe_moe_w4a4`
switches it for A/B tests. The instruction needs an architecture-specific
build: `build-cuda.cmd` / `build-cuda.sh` now build sm_120 and sm_121 as
sm_120a and sm_121a (`AMQL_ARCH_GENERIC=1` keeps the portable target, which
keeps the A16 path).

**Results, RTX 5090, Qwen4-35B-A3B NVFP4 GPTQ, `AMQL_NGRAM_FORMAT=q8`:**

| | A16 | W4A4 |
|---|---|---|
| pp4096 (`bench --prompt-tokens 4096`, best of 2) | 9,805 tok/s | 11,038 tok/s (+12.6%) |
| 1,024-row chunk at 3,072 (`--profile-at`) | 110.4 ms | 97.8 ms |
| its experts | 32.6 ms | 20.9 ms |
| perplexity, `context bench --plain` on corpus.txt, 4,096 / 28,672 | 3.535 / 3.272 | 3.466 / 3.300 |

corpus.txt holds 28.7K tokens, so the perplexity rows are one text; a wider
quality check is still to do before this could be the default.

**Tests.** `MoeW4a4Tests` holds the device to a host emulation of the same
rounding (products summed in double) at runs of 1, 2 and 4 blocks, row scales,
the softcapped GLU and a node's range of experts: relative RMS 0 to 4e-9, no
value past f32 agreement; two runs give the same bits.

**What is left in the chunk** (W4A4, ms of 97.8): experts 20.9, gated DeltaNet
13.7, dense projections ("linear", BF16 cuBLAS over the decoded cache) 13.6,
block attention 13.1, route 8.0, the hyper-connection kernels ~25 together,
shared expert ~5.2. At 1,024 rows an expert holds ~32 pairs, so its weights
(~18 GB a chunk over 40 layers, ~10 ms at full bandwidth) bound the experts;
longer chunks would spread that read over more rows.

### The quality gate: W4A4 stays opt-in (2026-12-22)

The check above was one text. The wider gate — perplexity at two context
lengths on three domains (literary prose `corpus.txt`, real code
`src/Amql.Inference` as a directory, this repo's `docs` as a directory), the
current defaults (the NVFP4 n-gram table) both sides, plus greedy generation
(128 steps) on four fixed prompts:

| Text | A16 ppl, 4,096 | W4A4 | A16, 24,576 | W4A4 |
|---|---|---|---|---|
| prose | 3.617 | 3.700 (+2.3%) | 3.636 | 3.668 (+0.9%) |
| code | 2.229 | 2.238 (+0.4%) | 1.766 | 1.788 (+1.2%) |
| docs | 16.479 | 16.684 (+1.2%) | 7.817 | 7.829 (+0.15%) |

The four greedy generations (a code answer, a factual completion, a JSON
completion, a two-sentence explanation) came out **byte-identical** under both.
So the +12% prompt speed costs 0.4–2.3% perplexity, worst at short context on
prose: a real, consistent cost — the single-text measurement that had W4A4
*ahead* at 4,096 was one-text noise (and an older n-gram table form). The
default stays A16; `AMQE_MOE_W4A4=1` remains the documented opt-in for the
speed, with this table as its price label. The same gate applies to the dense
W4A4 variant below, whose cost was larger.

### As a model setting (2026-12-24)

The model setting `prompt_precision` turns both switches on for a model's prompts (`experts`: the experts; `all`: the
dense projections too) without the environment variables. Checked on tasks with one right answer, the same questions under each
at temperature 0, prompts of 4.2K tokens (Qwen4-35B-A3B NVFP4 GPTQ, RTX 5090). They follow links between records,
add up rows of a table, or trace calls through code, so the answer depends on details read from the prompt:

| Right answers | 16-bit | 4-bit experts | 4-bit everywhere |
|---|---|---|---|
| answered straight away (210) | 76 | 69 | 84 |
| worked through first (60) | 59 | 58 | 60 |
| right only here / only at 16-bit | | 17 / 25 | 28 / 19 |

Neither differs from 16-bit by more than chance (sign tests, p = 0.28 and 0.24), and a loss of a few points in a hundred on
the first kind would not show in this many. The wording changes: 16-bit repeats its own text exactly, and the others give the same text
in about half of the short replies and a fifth of the long ones.

Prompt speed on a DGX Spark (tokens a second to the first token, medians of 3, arms taking turns; one run each at 124K):

| Prompt | 16-bit | 4-bit experts | 4-bit everywhere |
|---|---|---|---|
| 4.2K tokens | 2,161 | 2,341 (+8%) | 2,470 (+14%) |
| 16.8K | 2,229 | 2,418 (+8%) | 2,502 (+12%) |
| 31.5K (2 runs) | 2,184 | | 2,443 (+12%) |
| 124K | 2,119 | | 2,315 (+9%) |

## The prompt rows' router, tiled — three ways (2026-12-22)

One block a row re-reads the whole router from L2 for every row: a 1,024-row
chunk moves ~1 GB through L2 a routed layer, and the profiled route call
measured **7.9–10.1 ms a chunk** (~8% of it). Three ways to read the router
once instead were built and measured; none is a default yet.

**1. One SGEMM over the widened weight (cuBLAS, not shipped).** The router
widened to f32, the score product as one `cublasGemmEx` (the same FFMA pairs in
cuBLAS's own summation order), the picks from the scores by the same
`moe_route_pick`. Route a chunk **10.1 → 3.4 ms** and pp4096
**8,830 → 9,362 tok/s (+6%)** — but the summation order flips near-tie picks on
the real model's clustered scores: perplexity 3.617 → 3.695 (+2.1%) at 4,096 on
corpus.txt, a cost the W4A4 table above pays for a bigger gain. Not kept in the
code; the numbers are the record.

**2. Rows tiled a block, the weight through L1 (shipped, opt-in).** A block
takes 8 rows and every warp an expert-quad, each score keeping the one-block
kernel's arithmetic exactly — the same lane-strided chunks of K, the same fma
sequence, the same `warp_sum` butterfly, the picks from shared — so the picks
and weights are **the same bits** (`RouteTileTests`, bit for bit at the model's
own shape; perplexity 3.617 with the tile on and off, every digit). But 32
warps' distinct quads stream 512 KB through L1 at once and evict each other:
the weight is re-read from L2 much as before, and the route measured 7.8 ms —
parity, not a win.

**3. The quads' tiles and the rows' x staged in shared (the shipped
kernel's form).** The weight tiles (16 KB) and the x tile (8 KB) stage per
256-value slice of K with a barrier each: no L1 thrash, but the 128 blocks
leave the GPU at an eighth of a block an SM and the staging latency is
barrier-serialised — the route measured **8.7 ms, slower than one block a
row**. `AMQE_MOE_ROUTE_TILE=1` (from `AMQE_MOE_ROUTE_TILE_FROM` rows, 9) takes
it; it is off by default.

**What would make the tiled kernel win:** the arithmetic is right and its bits
are the one-block kernel's; the structure needs a real GEMM's pipelining —
`cp.async` double-buffered tile stages, more blocks an SM (smaller row groups),
a warp per (row-slice, quad) rather than the barrier per tile. That is a tuning
pass on a correct base, not a redesign; until it lands, the router stays as it
was and the SGEMM's numbers above are the speed that is on the table for a
2% quality price.

## Dense prompt projections at W4A4, and int8-row weights (2026-12-17)

**What.** `AMQE_DENSE_W4A4=1` runs a prompt chunk's NVFP4 dense projections
(attention q/k/v/o, the gated DeltaNet's in/out projections) on the experts'
W4A4 kernel in a dense mode: the tokens are rounded once as above, the weights
are read as stored, and the usual epilogue adds bias, GLU, activation and
residual. It takes chunks of `AMQE_DENSE_W4A4_FROM` rows or more (1,024) and
matrices with K a multiple of 128 and N of 16; others keep the A16 path. It
needs no BF16 copy of the weights, so the dense cache (up to 4 GB) is not used.

`quantise --dense int8` (from a BF16 container, with `--reuse` for the rest)
writes the decoder's dense projections as int8 with an f32 scale per row
(weight type 5). Decode reads them in the GEMV; a prompt rounds each token to
int8 with a scale per row and runs cuBLAS int8 into int32. It is kept for later
use; no container has been made with it yet.

**Results, RTX 5090, Qwen4-35B-A3B NVFP4 GPTQ, `AMQL_NGRAM_FORMAT=q8`,
`--gpu-memory 26`, `AMQE_DENSE_CACHE_MB=0`** (why the cache is off: below):

| | A16 | W4A4 experts | W4A4 experts + dense |
|---|---|---|---|
| pp4096 (`bench --prompt-tokens 4096`, best of 2) | 8,418 tok/s | 9,237 tok/s | 11,206 tok/s (+33%) |
| tg8 | 171.5 | 168.9 | 169.9 |
| perplexity, `context bench --plain` on corpus.txt, 4,096 | 3.535 | 3.466 | 3.526 |
| the same at 28,672 | 3.272 | 3.300 | 3.310 |
| checksum | 22c5159b79b35ae9 | 715b126942aa7e9a | 8cc238f099866e6f |

Earlier today, with memory to spare, the dense cache made A16 9,805 and W4A4
experts 11,038 tok/s: dense W4A4 runs about as fast as cuBLAS over the cached
BF16 copy, without its 4 GB. Its cost in quality is the 4,096 rise (3.466 to
3.526); at 28,672 it is 0.01. One text again, so not yet a default.

**The dense cache can push the device into WDDM spill.** With the cache on and
3.5 GB of the 5090 held by desktop programs, the A16 baseline ran 3,500-4,900
tok/s prefill and 78-155 tok/s decode, varying run to run, with the device at
30.4 of 32 GB; the cache off, 8,400 and 171, steady. The cache keeps an eighth
of the device free, but that did not prevent it here: the OS pages a process
out once it passes the budget it is given, which is less than the device's free
memory when other programs hold video memory. And `--gpu-memory` did not bound
the cache.

Fixed since: the cache keeps its reserve of the WDDM budget too (DXGI
`QueryVideoMemoryInfo` for the adapter the CUDA device's LUID names), and takes
no more than `--gpu-memory` leaves after the weights (`amqe_dense_cache_cap`).
It also no longer evicts a copy to admit another: a cache short of the whole
set freed and allocated copies every chunk, which cost more than none (1,500
MB: 5,860 tok/s against 7,960 with the cache off). It now fills once and the
rest decodes into scratch. Same conditions as the spill, A16: cache on 9,165
tok/s prefill and 165-181 decode, with `--gpu-memory 26` 9,189, cache off
8,464; the checksum is unchanged.

Changed since (2026-12-27): `--gpu-memory` caps everything the process holds,
not the weights alone, and the cache gets what the cap leaves beside what the
process holds and a working reserve, not "cap less the weights" (which let the
cache fill to the cap and put scratch, KV and the runtime on top of it). See
"Device memory under --gpu-memory" in [gpu-performance.md](gpu-performance.md).

**Tests.** `DenseW4a4Tests` holds the dense mode to the host emulation at
weight rows that are not a multiple of 128 and token counts that do not fill a
block, with GLU, bias and residual: relative RMS under 4e-8. `Int8LinearTests`
covers the int8 GEMV (1, 4, 8 rows) and GEMM (9 to 1,024 rows); an engine test
quantises a small model with `--dense int8` and matches the CPU path.
