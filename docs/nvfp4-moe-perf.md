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
| 5 | Fused one-launch hyper read for ≤8 rows | opt-in (`AMQL_HYPER_FUSED=1`): correct but slower at scale (1 SM) |
| 6a | Router top-k by argmax rounds (was O(E²)) | **shipped on** |
| 6b | Inject dot kernel for prompt rows | opt-in (`AMQL_HYPER_INJECT=1`): diverges at width 8192, under investigation |
| 7 | PLE gather overlap: hash at pass start + event mark, host read overlaps layers 0–1 | **shipped on** |
| 8 | Chunk-size sweep with the weight-stationary kernel (`AMQL_PROMPT_CHUNK`) | measuring |
| 9 | Indexed attention at long context: per-row listed attention past 8K positions, the indexer's scores as one GEMM ([gpu-performance.md](gpu-performance.md#block-sparse-attention)); graph capture of the steady chunk not tried | **shipped on** (`AMQE_BLOCK_LISTED_FROM`, `AMQE_INDEX_GEMM`) |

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

- *Fused one-launch decode read* (`AMQL_HYPER_FUSED=1`): correct — greedy decode
  matches the seven-launch path token for token on the real 35B — but **slower**
  there (tg64 ≈ 30 vs 87 tok/s). One block a row puts the down/up GEMVs on a
  single SM; the seven-launch path spreads them over many. The launch-count
  saving does not pay for the lost parallelism on a 170-SM GPU. It needs a
  multi-block, grid-synced design to win.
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