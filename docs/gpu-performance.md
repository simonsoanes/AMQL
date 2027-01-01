# GPU inference performance

## Automatic local prompt chunk tuning

Independent GPU engines tune server prompt slices by default. To opt out,
set `AMQL_PROMPT_AUTOTUNE=0` before loading the model. The server times
full intermediate text slices inside the engine, excluding queue time.
No prompt is replayed. Images, exact mode, distributed engines, visit schedules,
direct prefill calls and trainer passes bypass tuning.

The allocation stays fixed until reload. A container's `prompt_chunk` sets the
ceiling in tokens (512–16,384, multiples of 64). For example, use
`amql-cli settings containers/Qwen4-35B-A3B-nvfp4-gptq prompt_chunk=4096`.
Use `--unset prompt_chunk` to return to the default. Explicit settings take
precedence over `AMQL_PROMPT_CHUNK` and automatic sizing, so allow enough
memory for the larger scratch buffers.

Without a container override, dense models use 512 rows. Routed models use
`AMQL_PROMPT_CHUNK` when set. Otherwise they use 4,096 rows with a GPU budget
of at least 64 GiB and 6 GiB available after weight placement, or 1,024 rows
with less memory. Tensor-parallel nodes use the total budget alone and must
agree on the chunk size. Changing boundaries can change floating-point results.
The tuner starts at
the ceiling and tries the next smaller power of two. It stops at 512 rows,
or 128 for engines starting at 512, including dense models.

Each comparison takes up to eight eligible slices. The first pair warms both
shapes. The next three pairs alternate order. The smaller chunk must reduce
the median paired time by at least 5% before the tuner tries a smaller one.
Two initial losses above 10% end the comparison early. The choice is logged
to stderr and lasts for the engine lifetime. Short cache misses provide no
samples. Calibration can temporarily slow a request and changing chunk
boundaries can change logits and generated tokens.

To repeat the GPU comparison, set `AMQL_TEST_TUNER_MODEL` to a local container
and `AMQL_TEST_TUNER_TEXT` to a long text file such as `corpus.txt`, both absolute
paths. Run `dotnet test tests/Amql.Tests --filter FullyQualifiedName~PromptTuningGpuTests`
with a matching native library. The test compares fresh paired sequences,
checks greedy next tokens and reports median time after calibration.

The server omits vocabulary scoring on intermediate slices and at internal prefix
marks. It still advances state and runs the final head for the next token.


How fast the generic runtime serves one request on an NVIDIA GPU once a model is
loaded, how that compares with llama.cpp's CUDA backend, and how the device engine
(`GpuEngine`, `native/amql_cuda/amql_engine.cu`) gets there.

## The device engine

`DecodeSession` runs a sequence on the device engine when the CUDA backend is
present and the plan is within the engine's reach. Otherwise it runs on the managed
path described in [cpu-performance.md](cpu-performance.md).

What the engine does:

- **Weights are uploaded once.** They go up as BF16 when stored as BF16 and nothing
  changes them, otherwise as f32 (a patch, an added delta or an f32 container).
  Weights that share an input are stacked into one device matrix: q/k/v, an FFN's
  gate and up, and the four Gated DeltaNet in-projections. A weight used exactly
  as stored (BF16, raw NVFP4/MXFP4) is read from the drive straight into its
  device allocation, unbuffered, with no managed copy on the way
  ([cluster.md, Loading](cluster.md#loading); `AMQL_SEGMENT_IO=mmap` for the
  old path).
- **Everything stays on the device.** Activations, the KV cache and the recurrent
  state never leave it.
- **Each decode step is one CUDA graph.** The token id goes up, every layer runs,
  and the logits come back. The graph is captured once and replayed. Kernels read
  the position from a device counter, so the same graph serves every step. It is
  recaptured only when the KV cache grows.
- **Prompts run in chunks of up to 512 rows.**
  - Projections are BF16 tensor-core GEMMs (`cublasGemmEx`): the activations are
    rounded to BF16, the weights are used as stored, and products accumulate in f32.
  - Attention is two strided-batched GEMMs per KV-head group (S = Q·Kᵀ, O = P·V, in
    TF32) around a masked softmax kernel.
  - The conv and q/k normalisation run in parallel over rows.
  - From 256 rows the Gated DeltaNet recurrence runs in its chunked (WY) form, 64
    rows at a time (below). Shorter prompts scan it position by position, one
    64-thread block per (value head, 8 columns).

The engine covers:

- dense FFNs (gated or not, SiLU, GELU, ReLU, biases)
- softmax attention: GQA, the Qwen 3.5 output gate, QK norms per head or over the
  row, rotary (half-split, interleaved, partial, and scaling that does not depend on
  sequence length), sliding windows and softcaps
- Gated DeltaNet linear attention
- block-sparse (indexed) softmax attention: an indexer selects each query's blocks of
  the past, and the attention reads only those and the tail (see
  [Block-sparse attention](#block-sparse-attention)); not with a sliding window, and a
  prompt with images through such a layer is refused
- RMSNorm and LayerNorm in every placement (pre, post, sandwich, parallel)
- residual scaling, embedding scale, logit multipliers and softcaps, tied or untied
  heads
- routed experts (MoE), alone or beside a dense FFN or a sigmoid-gated shared expert,
  in BF16, NVFP4, MXFP4 or MXFP8 as stored ([Routed experts](#routed-experts-on-the-device-engine))
- the multi-stream gated residual (hyper-connections), its final mixer and the hashed
  n-gram embedding that Qwen4 uses ([qwen4-device-tp.md](qwen4-device-tp.md))
- MXFP8 projections held as stored, a byte an element
- looped stacks: each visit of a shared layer with its own cache slot
  ([depth-ops.md](depth-ops.md), [inkling-2.md](inkling-2.md#gpu-path))
- MTP drafters, including Qwen4's multi-stream drafter, and batched speculative
  decoding ([batched-speculation.md](batched-speculation.md))
- images through a vision tower, with multi-axis rotary positions

These stay on the managed path:

- the LFM short conv
- masked diffusion
- length-dependent rope (dynamic, longrope)
- an embedding norm
- any runtime with a trace, capture or residual patch set

The same sources build for AMD GPUs with HIP ([hip.md](hip.md)).

The engine is also not used with the `mxfp4` or `disk` working sets, under `--cpu`,
or with `AMQL_GPU_ENGINE=0`. The session's `Backend` and `GpuRefusal` properties say
which path ran and why (`bench` prints them).

**Numerics:** decode steps use f32 activations and accumulation and the container's
weights exactly. The reduction order differs from the managed kernels, so the two
agree to rounding, not bit for bit.

Prompts, by default, round their activations to BF16 for the projections and use
TF32 for attention. On Qwen 3.5 0.8B this moves the largest logit by ~0.04, about
0.3% of the largest logit. Greedy decoding still agrees token for token over 64
steps after prompts of 32, 512 and 1,300 tokens. After the 2,000-token prompt it
parts at step 5, where the managed path's top two logits are 0.0012 apart.
The f32 mode agrees there.

`AMQL_GPU_PREFILL=f32` (or `DecodeSession.ExactGpuPrefill = true`) keeps prompts at
f32: FP32 SGEMM over widened weights and FP32 attention GEMMs. The largest logit
difference is then about 2e-5 (logits up to ~20). `GpuEngineTests` checks every dense
arch-zoo family against the managed path in both modes.

## Device memory under --gpu-memory

`--gpu-memory GB` (env `AMQL_GPU_MEMORY_GB`, a global option of `amql-cli` and of `amql-server`) is the most device
memory the process may hold: weights, the dense BF16 cache, every sequence's KV cache, prompt scratch, cuBLAS
workspaces and the CUDA runtime's own. Until 2026-12-27 it capped the weights alone (expert placement, the n-gram
table) and gave the dense cache "cap less the weights", so a 35B NVFP4 model under `--gpu-memory 26` filled the cap
with weights and cache and put scratch, KV and the runtime on top: about 31 of the 5090's 32 GB with the desktop's
5, and WDDM spill.

How it holds now (`src/Amql.Inference/DeviceBudget.cs`):

- **One measure of room.** `GpuEngine.DeviceMemory()` reports, under a cap, the smaller of the device's free memory
  and what the cap leaves beside what the process holds now, and a total no more than the cap. Everything sized from
  free memory goes through it: expert stacks (device or pinned host), the n-gram table, a prompt's borrowed chunks,
  the server's KV budgets and kept conversations, staging beside the weights, draft branches.
- **What the process holds** is the OS's own count under Windows' WDDM (DXGI `QueryVideoMemoryInfo`, the figure Task
  Manager shows as dedicated GPU memory), through the native export `amqe_process_memory`. Elsewhere, or with a
  native library built before that export, it is estimated as device memory in use now less what was in use when the
  first engine was made; the log marks it "estimated".
- **Weights that cannot fit are refused** as they are placed, before the device overfills, naming the cap, what is
  held and what the next buffer needs (`GpuMemoryCapException`). A refusal does not fall back to the CPU: a model too
  big for the cap would otherwise load whole into host memory.
- **The dense cache** gets what the cap leaves past what is held and a working reserve (a sixteenth of the cap,
  512 MiB to 2 GiB; `AMQL_GPU_RESERVE_GB` overrides it), set once the weights are placed and again once the scratch
  is. With the native library built from this change, the cache also keeps that reserve under the cap as it fills,
  and gives copies back when anything else needs the room.
- **A hard guard in the allocator** (native, from this change): an `amqe_alloc` that would take the process past the
  cap first empties the dense cache and then fails as it would on a smaller device, where WDDM counts the process.
  Allocations the managed side borrows for speed (a longer prompt chunk) already fall back to the engine's own size
  on such a failure.
- **After a load** the process logs `gpu: holding X GiB of the Y GiB --gpu-memory cap, Z GiB of it weights; the OS
  lets this process have B GiB before it pages video memory to RAM`, warns when it holds more than the cap, and warns
  when the cap is past the OS's budget for the process (on a GPU that drives a display, the desktop's share comes off
  that budget: a 26 GiB cap beside 5 GiB of desktop on a 32 GiB card leaves next to nothing).
- **Room for requests.** On a card with its own memory, a load under a cap estimates what the engine allocates after
  its weights (`DeviceNeeds.cs`, `GpuEngine.Headroom.cs`): the scratch of a prompt chunk, what the native library adds
  on the first prompts, and 8 replies of 4,096 positions with their state, marks and drafter rows. Expert stacks and
  the n-gram table leave that room and the working reserve free. After the load a warning says when less than the 8
  replies need is left, and names the cap that would do. Longer replies and kept conversations draw on the working
  reserve. Models whose layers run visit by visit, divided models, and engines built beside one that is serving keep
  the fixed reserve. Most of the native library's scratch is allocated outside the guard above, so it can still take
  the process past the cap when the room is short.
- `--gpu-memory 0` is not a budget: it keeps every weight on the host, as before.

### Expert stacks that do not fit

A layer's routed experts are the one large weight a pass reads only in part, so they are placed last, stack by
stack (`GpuEngine.HostExperts.cs`):

1. **On the device** while the stack fits beside `AMQL_GPU_RESERVE_GB` (default the larger of 2.5 GiB and an eighth
   of the device; under `--gpu-memory` what the engine is going to allocate, see "Room for requests" above) and the
   staging below. A wide model with long prompt chunks can need several GiB, so a cap puts more stacks on the host
   than it did before 2027-01-01.
2. **In pinned host memory** while the host keeps the larger of 8 GiB and an eighth of its memory free. A short pass
   (a decode step) gathers its picked experts into a staging buffer on the device, inside the captured step; a pass
   that picks at least as many experts as the layer has copies the stack there whole.
3. **In the container** (`GpuEngine.DiskExperts.cs`), for experts stored as one tensor in the form the device takes:
   the latent experts of a multi-stream residual, as MXFP4, BF16 or f32. Each pass reads back which experts were
   picked and copies them out of the container's memory map, through a pinned buffer of up to 64 MB, to the staging.
   The page cache keeps what was read lately. The read-back means no captured step, and a batch steps its sequences
   in turn. Experts stored one tensor each have no such form: past the host's room they go on the device, as before.

On a unified-memory device host memory is the device's, so such a stack goes on the device or stays in the container.
`AMQL_EXPERTS=device|host|disk` forces a place; the load prints what went where, and `expert_memory` in
`GET /v1/models/{id}` reports it. No place changes a bit of the logits (`LatentExpertPlacementGpuTests`,
`Fp4EngineTests.Expert_Stacks_In_Host_Memory_Change_No_Bit`). Weights cannot be swapped in place while a stack is off
the device.


```bash
amql-cli bench <container> --prompt-tokens 32 --steps 256 --repeat 3
amql-cli bench <container> --prompt-tokens 512 --steps 128 --repeat 3 --compare
```

`--compare` runs the same greedy request on a managed-path session. It reports how
many tokens agree and the largest logit difference.

llama.cpp was measured with `llama-server -ngl 99 -fa on` (the LM Studio CUDA 12
build) on the same model exported with `amql-cli to-gguf` (F16 weights). It used the
`timings` from requests with `cache_prompt: false`, best of three.

## Results

All measurements are on one workstation: an AMD Threadripper with an NVIDIA RTX 5090
(32 GB, 170 SMs, ~1.79 TB/s), Windows 11.

### Across the models AMQL serves

Single request, one RTX 5090, best of three, after the model has loaded. The rows come
from the pages linked; see each for how they were measured and what was compared.

| Model | Weights on the GPU | Decode | Prompt | Page |
|---|---|---|---|---|
| Qwen 3.5 0.8B | BF16 | 679 tok/s | 64,310 tok/s (512 tokens) | below |
| Qwen 3.5 4B | BF16 | 275 tok/s | | [gemma-4.md](gemma-4.md) |
| Gemma 4 26B A4B | NVFP4 GPTQ, 14.5 GB | 266 tok/s; 331-391 with its drafter | | [gemma-4.md](gemma-4.md) |
| Inkling-2-Mini (looped, 48 layer visits) | NVFP4 + MXFP8 experts as stored, 17.6 GiB | 81-110 tok/s | 1,800-2,000 tok/s from 4K to 64K | [inkling-2.md](inkling-2.md) |
| Qwen4-35B-A3B | NVFP4 GPTQ, n-gram table pinned in host memory | 154-156 tok/s | 8,272 tok/s (4,096 tokens), 4,695 (32,000) | [Qwen4](#qwen4-35b-a3b) |
| nomic-embed-text-v1.5 | F32 | 5-14 ms an embedding, ~31 ms for a long input | | [embedding-models-nomic-embed-text.md](embedding-models-nomic-embed-text.md) |

### Qwen4-35B-A3B

The released Qwen4 (`qwen4_moe`): 40 layers (30 Gated DeltaNet, 10 block-sparse
attention), 256 routed experts (top 8) and a shared expert, a four-stream gated
residual, and a hashed n-gram embedding whose BF16 table alone is 38 GiB. The figures
here are for one RTX 5090 and an NVFP4 GPTQ container
([nvfp4-moe-perf.md](nvfp4-moe-perf.md), [qwen4-device-tp.md](qwen4-device-tp.md)).

- **The n-gram table does not fit beside the model**, so it is pinned in host memory
  mapped into the device's address space and gathered inside the captured step
  (`--ngram-pin auto`). Decode went from 95 tok/s (the host reading the rows each pass)
  to 155. `--ngram-format q8|nvfp4` shrinks the pinned copy to 21.5 or 11.9 GiB at the
  same speed.
- **The gated residual's read runs as two multi-block launches** for a step's few rows,
  where it took seven: decode 148 to 166 tok/s (`--ngram-format q8`, tg128 after pp512;
  [nvfp4-moe-perf.md](nvfp4-moe-perf.md#decode-the-gated-read-in-two-launches-2026-12-07)).
  A traced step is ~88% kernel time: what is left is kernels below bandwidth (the
  one-block router is the largest), not launches.
- **Routed experts are read at 4 bits** by a fused FP4 tensor-core GEMM that decodes
  each weight tile into shared memory: a 512-row chunk's experts take 34 ms instead of 84.
- **Block-sparse prompt attention** runs through cuBLAS with each row masked to its
  blocks: 3,158 to 8,272 tok/s at 4,096 tokens. Past 8K positions each row attends over its
  own listed keys, so a chunk's cost stops growing: 4,152 to 4,493 tok/s for a 32K prompt
  (NVFP4 KV), and a 48K prompt fits at 4,655
  ([Block-sparse attention](#block-sparse-attention)).
- **Its MTP drafter** runs on the device, and replies running together speculate as one
  verify: three concurrent replies 155 to 222 tok/s, lossless
  ([batched-speculation.md](batched-speculation.md)).
- **The prompt-prefix cache** keeps conversations on a card with ~2 GB free: the next turn
  after an 8K history starts in 54 ms instead of 1,163 ([server.md](server.md)). A frequent
  system prompt is kept on disk too: after a model reload a new conversation with a 7K-token
  system prompt starts in 236-292 ms instead of 1,023-1,474.

### Qwen 3.5 0.8B against llama.cpp

Qwen 3.5 0.8B (24 layers: 18 Gated DeltaNet + 6 gated softmax attention, a 248k
vocabulary, tied head). RTX 5090 (170 SMs, ~1.79 TB/s), Windows 11, driver 617, CUDA
13.3.

| | prefill pp32 | prefill pp512 | prefill pp2000 | decode tg128 |
|---|---|---|---|---|
| AMQL before (per-operator CUDA path) | — | — | — | ~41 tok/s |
| **AMQL device engine** (BF16 prompts, the default) | **7,956 tok/s** | **64,310 tok/s** | **63,354 tok/s** | **679 tok/s** |
| AMQL device engine, `AMQL_GPU_PREFILL=f32` | 6,045 tok/s | 31,784 tok/s | 30,795 tok/s | 682 tok/s |
| llama.cpp, CUDA, F16, flash attention | 1,930 tok/s | 20,728 tok/s | 26,491 tok/s | 438–497 tok/s |

How to read this:

- **Decode stays flat with context.** It is ~610 tok/s after a 512- or 2000-token
  prompt. llama.cpp drops to ~460 after 512.
- **Exact prompts trade speed for f32.** The f32 mode runs at about half the
  default's prompt speed. It is still ~15% ahead of llama.cpp at 2,000 tokens, and
  the default ~2.4×.
- **The two AMQL rows come from a later session than llama.cpp's.** In that
  session the engine without the chunked recurrence ran at 8,205, 58,115 and 58,324
  tok/s (pp32, pp512, pp2000) and decoded at ~672. That is ~5% above the earlier
  session's 7,472, 55,354 and 53,755 tok/s and 655 tok/s on the same code, so
  compare rows from different sessions with that margin in mind.
- **Measured on an idle machine.** Best of three runs each. The engine's decode
  varies by about ±1% between runs and llama.cpp's by more (438 and 497 tok/s on
  two sessions).
- **Long prompts hold their speed.** Prefill at 2,000 tokens is within ~2% of 512,
  since attention is a small share of a prompt's time at these lengths.

**Where a decode step goes:** about 1.45 ms on the GPU, plus ~70 µs for the graph
launch, the logits copy and the argmax.

- **Matrix-vector products: ~1.15 ms.** The model streams ~1.5 GB of BF16 per token.
  The 508 MB head reaches ~1.65 TB/s (92% of peak); the smaller projections reach
  1.2–1.4 TB/s.
- **Everything else: ~0.3 ms.** That is the GDN conv and recurrence, attention, and
  the q/k prep.

## What makes it fast

- **One graph per step.** A step is ~150 kernels, so launching them one by one would
  cost more than running them.
- **GEMV that saturates memory.**
  - One warp streams 16-byte runs of a weight row against up to eight activation
    rows.
  - Each warp carries two rows when decoding, so the loads of both are in flight.
  - Split-K across warps. For one or two activation rows (decode), four warps share
    each output row, and eight when the matrix is so narrow (n = 1,024) that four
    leave fewer than ~24 warps per SM. A sweep of 1/2/4/8 warps per row, 1/2/4
    output rows per warp, and prefetch on or off, over every Qwen 3.5 0.8B and 4B
    projection on an RTX 5090, found this within 2% of the best for each shape.
    From three rows the FMAs per weight grow, and fewer warps per row win (about
    32 warps per SM). `AMQE_GEMV_SPLIT=1|2|4|8` fixes it.
  - A grid-stride loop for the 248k-row head.
  - Epilogues fused in: bias, activation, the gate·up product, and the residual add,
    done in place.
- **Norms fused into the projection that reads them.**
  - An RMS norm without a bias is applied inside the dot loop. Each warp reads x and
    the norm's weights from cache and sums x² over its own columns, alongside the
    products. 1/rms is one number per row, applied in the epilogue. Nothing waits on
    a block-wide pass before the weights start streaming.
  - Staging the normalised rows in shared memory first, as every block used to,
    cost 13% of these projections' bandwidth.
  - Any other norm (LayerNorm, or one with a bias) is still staged that way.
- **What the GEMV reaches** on Qwen 3.5 4B at one row, with the RTX 5090 otherwise
  idle. It is measured over weight copies too big for L2, as one graph of
  back-to-back projections.

  | Projection | Before | Now |
  |---|---|---|
  | GDN in (norm fused) | 1,425 GB/s | 1,664 GB/s |
  | Attention qkv (norm fused) | 1,481 GB/s | 1,658 GB/s |
  | FFN gate·up (norm fused) | 1,397 GB/s | 1,661 GB/s |
  | FFN down | 1,477 GB/s | 1,641 GB/s |
  | Out projections | 1,650 GB/s | 1,670 GB/s |
  | Head | 1,683 GB/s | 1,706 GB/s |

  Across a token's projections that is 5.7 ms → 5.05 ms. With a game sharing the
  card, the served model decoded at ~85 tok/s against ~68 tok/s on the old kernels,
  measured old and new alternately under the same load.
- **Programmatic dependent launch.** Every kernel lets the next one start early. A
  projection prefetches its first weight rows into L2 before waiting on the kernel
  before it (`griddepcontrol.wait`), so DRAM keeps streaming across kernel
  boundaries.
  - Decode gains ~12% (`AMQE_PDL=0` and `AMQE_GEMV_PREFETCH=0` turn it off for
    comparison).
  - A separate prefetch stream was tried as well. It helped only at one block count
    and hurt once other kernels changed, so it was dropped.
- **Tensor cores for prompts.** The projections read the BF16 weights straight into
  `cublasGemmEx`, with no widened f32 copy written and read back per chunk. Attention
  is two cuBLAS GEMMs per KV-head group rather than a scalar kernel, which took it
  from ~50 ms to a few ms of a 2,000-token prompt.
- **The Gated DeltaNet recurrence in chunks.** Over 64 rows the delta rule unrolls
  to a triangular system, (I + A)·Δ = β·V − β·e^G·K·S₀. Its W and U factors, the
  decayed keys and the masked, decayed Q·Kᵀ depend only on the chunk's own rows.
  - The first kernel builds them for every chunk at once. It solves the triangle in
    16-row blocks, one column per thread.
  - The second kernel carries the state between chunks: Δ = U − W·S, then
    S ← e^(G_C)·S + K̃ᵀ·Δ. That is two small products per chunk instead of 64
    dependent steps. The next chunk's W and keys load (`cp.async`) while the current
    one computes.
  - The third kernel forms every chunk's outputs at once from the chunk's starting
    state and Δ.

  Decays stay in log space, so no ratio of two underflowed products forms. All of
  it is f32 on CUDA cores. At 512 rows the three kernels take ~90 µs per layer
  against ~140 µs for the row scan, which makes 512-token prompts ~11% faster. Below
  256 rows a single block's latency outweighs that, and the row scan is kept
  (`AMQE_GDN_CHUNK` moves the threshold; `0` turns the chunked form off).
- **A prompt scan built for latency.** Short prompts scan the recurrence position by
  position, so each step's latency is what counts.
  - Eight lanes share a value column (16 key rows each), which halves the dependent
    FMA chains.
  - Eight columns per block puts four times the blocks on the SMs.
  - The next row's q, k, v, decay and β are loaded before this row's arithmetic.

  Together these make the scan ~2× faster.
- **Decode attention split by key.** Each 32-key slice is a block, and a second pass
  merges their softmaxes. The grid is sized by the cache's capacity, so the graph
  stays valid as the sequence grows.
- **Gated DeltaNet without barriers in the loop.**
  - Four lanes share a value column, each holding a quarter of its key rows in
    registers.
  - When decoding, the conv, the q/k L2 norm and decay/β are one kernel, and the
    recurrence and the gated RMSNorm are another.

## Speculative decoding

A model that ships an MTP drafter (Qwen 3.5's `mtp.*` tensors: one decoder layer, a
projector and three norms) drafts tokens ahead, and the model checks them all in one
pass. Decode reads every weight once per pass whether it has one row or eight, so
each draft the model would have chosen anyway is a token for the price of a GEMV row.

- **The drafter** runs on the device with a KV cache of its own. It reads the
  final-normed hidden state at position t beside the embedding of token t+1,
  `fc([norm(embed(t+1)) ; norm(h_t)])`, and through one layer, its norm and the
  shared head predicts t+2. Each draft is fed back for the next. It catches up on
  every prompt chunk and every kept verify row, so its cache holds every true pair.
- **A draft reads 32k of the head's 248k rows** (`AMQL_MTP_VOCAB`; a BPE vocabulary
  runs roughly from common to rare). As many drafts hold as with the whole head, at
  ~0.37 ms a draft instead of ~1.05 ms.
- **The verify** is the chosen token and the drafts as rows of one pass, each row's
  logits kept. With `RowInvariant` (on with a drafter) the GEMV's split no longer
  depends on the row count, a fused RMS norm runs in the dot loop at any row count,
  and the Gated DeltaNet takes its one-launch path up to 8 rows, so each row's logits
  are bit for bit what a one-token step gives. Attention already was.
- **A miss** keeps the rows before it: each Gated DeltaNet layer saved its state and
  conv history after every verify row, `Accept` restores the one at the last row
  kept, and the position moves back. The KV cache needs nothing; later rows are
  overwritten.
- **Suffix drafts** (server): when the reply's last 8 tokens appeared earlier in the
  context, what followed them there is drafted instead. These cost nothing to make
  and suit an agent copying paths and code.

Qwen 3.5 4B, RTX 5090, greedy code generation (300 tokens, `GpuEngine` alone):

| Drafts per step | tok/s | Tokens per step | Draft | Verify |
|---|---|---|---|---|
| none | 174 | 1 | | 5.7 ms |
| 2 | 303 | 2.56 | 0.78 ms | 6.85 ms |
| 3 | 325 | 3.02 | 1.11 ms | 7.42 ms |
| 4 | 330 | 3.38 | 1.43 ms | 7.95 ms |

Served (3 drafts, thinking on, idle GPU), the replies are identical to those without
speculation, greedy and seeded sampling alike. A 400-token essay runs 1.38–1.41×
faster and a 600-token sampled reply to a real 23k-token agent request 1.65×. Prose
under sampling keeps about half the drafts.

Since then verifies are captured as graphs and the number of drafts follows the reply, for this drafter and for
those that read the model's caches ([gemma-4.md](gemma-4.md#the-drafter)): 365 tok/s on prose and 380 on code
at NVFP4, against 332 and 339 with three drafts every step. `bench --draft N` measures it.

`AMQL_MTP_DRAFTS` (a fixed number, 0 off), `AMQL_COPY_DRAFT` (context drafts keyed on the last N tokens, default 8, 0 off; `AMQL_SUFFIX_DRAFT` is
still read), `AMQL_DRAFT_BRANCHES` (drafts verified side by side, default 1, at most 3),
`AMQL_MTP=0` (no drafter, and no row invariance). Speculation runs while one reply
runs alone. A batch step passes the drafter by, and that sequence drafts again only
after a reset or a rewind.

### A drafter for a model that ships none

`amql-cli distil drafter` fits one by calculation and attaches it. It is one matrix and no layer:

```
ŷ = W [ norm(e) ; norm(norm(h_t)) ]        then the final norm and the model's head
```

where `h_t` is the model's last hidden state and `e` the embedding of the token just chosen. `W` is the
ridge least-squares fit of `ŷ` to the residual the model had at the next position. The engine runs it on
the path of the model's own MTP drafter with the layer and its cache left out, so a draft is an embedding,
two norms, one projection and a slice of the head.

```powershell
amql-cli distil drafter <dir> --prompts benchmarks/drafter/prompts.txt
```

- **Fitted on the model's own replies.** `--prompts` has the model answer each question and fits on what
  it wrote, which is the text it will be drafting. Fitted on a novel and source files instead, the same
  drafter kept 42% of first drafts on code and 19% on prose, against 53% and 30%.
- **Fitted on its own output too.** The later drafts of a step read the drafter's own `ŷ` in place of
  `h_t`. The second fit (`--rounds 2`, the default) adds every position again with that as input. Second
  drafts went from 11% kept to 28% on code.
- **How sure it is, set by what a check costs.** A draft is checked when its share is over a fixed floor.
  The drafter's own norm is scaled so that the floor falls where checking pays (`--row-cost`, the cost of
  a verify row as a share of a step). Its choices do not change.

Qwen 3.5 0.8B with its own drafter taken out and this one fitted, greedy, 300 tokens, prompts not among
those fitted on. The replies are token for token those of plain decode.

| | First draft kept | Second | Tokens a step (auto) |
|---|---|---|---|
| Code | 53% | 28% | 1.58 |
| Prose | 30% | 5% | 1.28 |
| Code, the model's trained drafter | 76% | 53% | 2.03 |
| Prose, the model's trained drafter | 75% | 42% | 1.47 |

A draft takes 0.12 ms against 1.4 ms for a step, and a verify of two rows 1.6 ms. On a quiet GPU code ran at
837 tok/s against 693 plain with an earlier fit; the table's fit has not been timed on a quiet GPU. A
trained drafter keeps more, so this is for a model that has none. It is not yet run on models that step by
visits, which have no verify.

Where the shape came from: `amql-cli distil lens` fits a linear map from the residual at each depth to the
last and counts, on held-out text, how often the token read there is the model's own choice. On Qwen 3.5 4B
(32 layers) the first 4 layers give it 25% of the time on prose and 33% on code, 24 layers about 50%, and
30 layers 70%: leaving out even the last two layers loses three choices in ten, so a model not trained to
exit early cannot draft for itself from its first layers at a profit. With `--previous` the map also gets
the last position's final state, which a draft has for nothing, and then the embeddings alone (no layers)
give 36% on code. A copy of a late layer after the map, which `generate-mtp --fit` builds, held 15–17% on
the 0.8B where the map alone holds 34% on the same kind of text: the layer expects the residual of a
position the model has worked through.

## 4-bit weights (NVFP4, MXFP4)

Decode reads every weight once a token, so it runs as fast as the weights are
small. The engine runs projections stored at 4 bits as they are stored.

- **Compile once.** `amql-cli quantise <container> --out <dir> --format nvfp4|mxfp4`
  writes every projection of the decoder stack and the MTP drafter as FP4 E2M1
  elements with their block scales. That is q/k/v/o, the Gated DeltaNet's
  in- and out-projections, the FFN and the drafter's fc. NVFP4 has an E4M3 scale
  per 16 and an F32 tensor scale; MXFP4 has an E8M0 scale per 32. The embedding,
  the head, norms and convolutions stay as they were. On Qwen 3.5 4B the stack
  and drafter go from 7.38 GB to 2.08 GB (NVFP4) or 1.96 GB (MXFP4), in about 80 s.
- **A stopped run carries on.** Each weight is saved under `<dir>/.quantise` as
  it is rounded, so Ctrl+C (which stops after the weight in hand), a second
  Ctrl+C or a killed process loses at most one weight. The same command into the
  same folder then carries on: weights already rounded are read back, and the
  model is loaded onto the GPU only if some are left. A rerun with other
  settings is refused. `index.json` is written last and `.quantise` is removed
  after it, so a folder with `index.json` and no `.quantise` is finished. Until
  then, the saved weights take about the size of the 4-bit stack again on disk.
- **Every runtime then multiplies by the same weights.** The operand store
  decodes them for the managed path, and the GPU engine reads them as stored. The
  two agree to f32 rounding, as at full precision (tested on both formats). An
  Entail adapter runs its own program over the token stream at full precision,
  whatever the model's weights are. A drafter's acceptance measured on the 4-bit
  model holds wherever it runs.
- **Or quantise at load.** `AMQL_GPU_FORMAT=nvfp4|mxfp4` (`--gpu-format` in
  `amql-cli`) quantises an ordinary container's projections as the engine uploads
  them. It uses the same quantiser on the same set, so the engine's logits are bit
  for bit those of the compiled container. The managed path still reads the
  originals. `AMQL_GPU_FORMAT_HEAD=1` quantises the head as well (the engine only).
- **An int8 head by default, and 8-bit hyper-connections opt-in** (the engine
  only). A head of its own (not the embedding table) goes to the device as int8
  rows (a byte an element, peak / 127 a row), in place of its BF16 copy, so it
  takes half the memory. A tied head stays BF16: the table stays on the device for
  lookups, and an int8 copy would be extra; `AMQL_GPU_FORMAT_HEAD=int8` makes it
  int8 too, and `AMQL_GPU_FORMAT_HEAD=bf16` keeps every head as stored. A head
  stored in fewer bits keeps its form. `AMQL_GPU_FORMAT_HYPER=mxfp8` holds the
  gated residual's mixes as MXFP8. Qwen4-35B-A3B NVFP4 GPTQ on the 5090, `quantise compare` over
  4,096 tokens of corpus.txt against the stored model, KV pinned to nvfp4 (a second
  load in one process without `@kv=` does not get the container's KV format, and
  differs by KL 0.083 from that alone):

  | | perplexity | KL mean / p95 | top-1 | tg128 (best of 3) |
  |---|---|---|---|---|
  | stored (BF16 head and mixes) | 8.799 | 0 | 100% | 210.5 tok/s |
  | `HEAD=int8` | 8.807 | 0.0003 / 0.0010 | 98.8% | 221.1 tok/s |
  | `HYPER=mxfp8` | 8.912 | 0.083 / 0.314 | 87.9% | |

  The int8 head is nearly free; the MXFP8 mixes are not (basalt reports ~0.002 for
  FP8 rows with a scale a row). Neither int8 rows nor MXFP8 is worth building there: the
  8-bit read is no faster, and most of that KL is what any last-bit change to these weights
  gives ([measured](qwen4-speed-plan.md#decode)).
  `quantise compare` takes `<dir>@head=int8|nvfp4|bf16` and `<dir>@hyper=mxfp8|bf16`, and
  `<dir>@experts=N` and `<dir>@cover=S` ([expert limits](expert-limits.md)).
- **Decode** decodes FP4 in registers. A lane loads 16 bytes (32 elements) a step,
  and a byte permute turns four elements at a time into f32s: E2M1's magnitudes
  are f32s whose low two bytes are zero. There are no conversion instructions,
  which run at a fraction of the integer rate. The block scale multiplies each
  8-element partial sum, and the tensor scale multiplies each output row's sum.
  Stacked weights (q/k/v) keep each part's own tensor scale per row.
- **Short rows are costly.** A 4-bit row of 2,560 columns is only 1,280 bytes, so
  a row's fixed cost (the warps' reduction, the epilogue) weighs four times as
  much. A warp takes four output rows, and rows under 4,096 wide take one warp
  each (four from 4,096).
- **Code size matters at several rows.** Past one activation row, the 4-bit step
  loop is not unrolled. Unrolling it thrashed the instruction cache: two rows cost
  twice one.
- **Prompts** decode the weight to BF16 (exact: element × block scale has at most
  6 significant bits) for the BF16 tensor-core GEMM, and apply the tensor scale in
  the epilogue. With `ExactPrefill` they decode to f32 for the SGEMM instead.
- **Verify rows stay bit-identical to steps** over 4-bit weights: the split rule
  is fixed per shape, never tuned by timing, so a reply is the same from run to run.

Qwen 3.5 4B decode GEMVs on an RTX 5090, per token (all of them, head included):

| Weights | 1 row | 4 rows |
|---|---|---|
| BF16 | 5.06 ms (1,661 GB/s) | 5.40 ms |
| NVFP4 | 2.36 ms (1,002 GB/s) | 4.76 ms |
| MXFP4 | 2.46 ms (906 GB/s) | 4.67 ms |

Qwen 3.5 4B end to end: compiled containers (the head stays BF16), greedy code
generation (`GpuEngine` alone, idle GPU). Quality is teacher-forced on 4,095
tokens of this repo's docs and C#:

| Weights | Decode | With 2 MTP drafts | Perplexity | Top-1 as BF16 |
|---|---|---|---|---|
| BF16 | 169 tok/s | 316 tok/s | 7.54 | — |
| NVFP4 | 272 tok/s | 348 tok/s | 7.86 (+4.3%) | 90.4% |
| MXFP4 | 267 tok/s | 345 tok/s | 8.24 (+9.4%) | 88.0% |

Speculation gains less at 4 bits, because each verify row costs about 1 ms against
0.2 ms at BF16. Two drafts do best.

### Rounding: GPTQ

Rounding each weight to its nearest 4-bit value keeps the *weights* close.
What matters is the *layer's output*. With `--calibration <file-or-folder>`,
`amql-cli quantise` rounds by GPTQ (Frantar et al., 2022):

- The source model reads the calibration text on the GPU one layer at a time.
  For each input a projection reads, it collects H = XᵀX. Those inputs are the
  normed residual for q/k/v, the GDN in-projections, gate and up; the attention
  context or GDN output for o/out; and the gated activation for down.
- Each row is rounded a column at a time. Every column's rounding error is
  carried onto the columns still to come, weighted by H⁻¹, so the output over
  those inputs moves least. Rows are independent: a thread takes one row of a
  32-column block, and a cuBLAS rank-32 update carries the block's error on.
- Each block's scale is chosen when the block is reached, from its corrected
  values. NVFP4 tries six E4M3 scales around the peak's and MXFP4 tries two
  powers of two; the one with the least weighted error wins.
- `--rounding search` does the scale search alone, without calibration.
- On the 4B the whole thing takes about 70 s: 1.2 s of Grams per layer, H⁻¹ and
  rounding on the GPU. The stored layout is unchanged, so every runtime reads it
  as before. `index.json` records the rounding used.

`amql-cli quantise compare <reference> <candidate>... --text <file> [--tokens 4096]`
measures a quantisation where it matters. For each candidate it reports the KL
from the reference's next-token distribution at every position, perplexity, and
top-1 agreement. Perplexity alone hides a lot: a model can keep its average loss
while changing its choices.

GPTQ is the default. `amql-cli quantise` uses it without being asked,
calibrating on a built-in text (this repository's docs and C#, which
carried over to Python it never saw) unless `--calibration` names your own.
Asking to *run* at 4 bits (`--gpu-format nvfp4`, `AMQL_GPU_FORMAT`, or
`"format": "nvfp4"` for a model in amql-server's `--config`) loads the
container's GPTQ copy, `{container}-nvfp4-gptq`, built beside it the
first time (about a minute for the 4B) and reused while it is newer than
the container. Rounding each weight to nearest as it loads is what is left
for a container GPTQ cannot calibrate.

Qwen 3.5 4B, calibrated on 32k tokens of this repo's other docs and C#.
Evaluated on 4,096 tokens of held-out docs and C#, and on 4,096 tokens of
Python (vLLM model code, a domain the calibration never saw):

| Weights | Docs/C#: perplexity | KL | Top-1 as BF16 | Python: perplexity | KL | Top-1 |
|---|---|---|---|---|---|---|
| BF16 | 7.533 | — | — | 3.352 | — | — |
| NVFP4, nearest | 7.856 (+4.3%) | 0.046 | 90.4% | 3.517 (+4.9%) | 0.054 | 92.4% |
| NVFP4, searched scales | 7.790 (+3.4%) | 0.038 | 91.7% | 3.485 (+4.0%) | 0.042 | 93.4% |
| NVFP4, GPTQ | **7.618 (+1.1%)** | **0.013** | **95.3%** | **3.395 (+1.3%)** | **0.019** | **95.4%** |
| MXFP4, nearest | 8.240 (+9.4%) | 0.081 | 88.0% | 4.062 (+21%) | 0.167 | 86.5% |
| MXFP4, GPTQ (16k tokens) | 7.691 (+2.1%) | 0.027 | 92.5% | 3.492 (+4.2%) | 0.042 | 93.8% |

GPTQ cuts the KL to a third on NVFP4 and MXFP4 alike, on the held-out domain as
well as the calibrated one. The worst position's KL falls from 5.3 to 0.5. Decode
speed is that of the format: the weights are the same size and are read the same
way. Calibration on 16k tokens instead of 32k gave KL 0.0149 / 0.0211.

The 4-bit kernels move fewer bytes per second than BF16: the decode is work BF16
does not do. A 4-bit row also finishes in a quarter of the time, so its fixed
costs show.

## Routed experts on the device engine

The device engine runs routed (MoE) layers itself where every expert fits the GPU
([gemma-4.md](gemma-4.md)): the router on the device, prompts gathering each expert's
rows for tensor-core GEMMs, and the step captured in one graph. Packed NVFP4 and MXFP4
experts go through `moe_fp4_gemm_kernel`, which decodes each 64-column tile into shared
memory as BF16 and multiplies it on the tensor cores, so the weights are read once at
4 bits (`AMQE_MOE_FP4_GEMM=0` keeps the older decode-then-cuBLAS path). A run of an
expert's 32-row blocks shares one decoded tile, and a dense FP4 projection's BF16 copy is
kept in a budgeted cache (`AMQE_DENSE_CACHE_MB`). On that path the blocks and runs are
laid out on the device from the per-expert counts, so a routed layer no longer stops the
stream to download them (`AMQE_MOE_DEVICE_PLAN=0` keeps the host layout; bit-identical,
+1-3% prefill on Qwen4-35B-A3B, [nvfp4-moe-perf.md](nvfp4-moe-perf.md#expert-blocks-planned-on-the-device-2026-12-07)). Prompt chunks for routed models are
sized by the [prompt chunk policy](#automatic-local-prompt-chunk-tuning), and the server
reads waiting prompts together in shared passes so each expert sees more rows.

### Grouped launches on the managed path

What follows is the managed path, which runs the rest, with every expert held on the GPU done in one call
(`amql_cuda_ffn`). That call used to run expert by expert: six launches each
(gather, gate, up, SiLU, down, scatter), so a decode token on Flash-Next's
geometry (10 experts routed of 512, 48 layers) took ~2,900 launches, each too
small to fill the GPU.

Following NVIDIA's grouped GEMM for dropless MoE (one kernel over every
expert's actual rows, no padding to a capacity, no per-expert host
round trip), when every expert is NVFP4 with at most 32 rows (decode, small
batches) a layer now runs as five launches whatever the expert count:

- one gather of every expert's rows;
- one launch of every expert's gate and up products. A task is one product over
  up to 8 rows; `blockIdx.y` picks the task and the warps of `blockIdx.x` its
  output rows;
- one SiLU over every hidden unit;
- one launch of every down product;
- one combine that adds each row's experts in the order the per-expert scatter
  did.

Each warp does `nvfp4_gemv`'s arithmetic term for term, so the output is
bit for bit the per-expert path's (tested). Products that share an input
(q/k/v, the GDN's in-projections) group the same way when all are NVFP4.
`AMQL_GROUPED_FFN=0` turns both off.

A routed layer at hidden 2560 with experts 640 wide, top 10 of 64, NVFP4, timed
end to end through `FfnKernel.Routed` (routing on the host included, Debug build):

| Rows | Per expert | Grouped | Speed-up |
|---|---|---|---|
| 1 (decode) | 566–595 µs | 181–194 µs | 3.1x |
| 4 | 2.28–2.50 ms | 306–331 µs | 7.5x |
| 8 | 3.40–3.70 ms | 507–545 µs | 6.8x |

The weights the 1-row case reads (30 matrices of 0.9 MB) take ~15 µs at the
card's bandwidth, so the remaining ~180 µs is fixed cost. That is the next
target: routing on the host, three uploads and a download, and a stream
sync each layer.

## Block-sparse attention

A softmax layer with a `SparseIndexerOp` (`GpuEngine.Indexed.cs`,
`native/amql_cuda/amql_sparse.cu`) computes what `GenericRuntime.SparseAttention.cs` does:
the indexer projects the attention's normed input to `Heads` query heads and one key head;
its raw keys are kept per sequence, one row a position; every `CompressRatio` positions a
block completes and its key (the mean of the block's raw keys, RMS-normed, rotated at the
block's first position) is kept beside them. A query at position p sees nb = (p + 1) / ratio
complete blocks: all of them when nb ≤ `BlockTopK`, else the `BlockTopK` that score highest
(the sum over its heads of relu(q·block key) / √d; ties to the lower block), plus the tail.

The layer runs, after the usual q/k/v projection and prep (which append its KV rows):

- `amqe_index_prep`: the indexer's queries (per-head norm, the attention's rotary on the
  indexer's head), the raw key appended at the row's position, and the key of every block the
  rows complete;
- `amqe_index_select`: scores, then a radix top-k per row, into a block list
  (`[rows × topK]` int32, ascending, -1 past a row's count);
- `amqe_block_attention`: attention over each row's listed blocks and tail, split by keys and
  merged like the decode attention, for one sequence (prompt rows in groups) or a batch, over
  f32, FP16 and NVFP4 caches.

A prompt chunk (more than 8 rows of one sequence, its span within 64K positions) attends
instead through the cuBLAS prompt attention (`amqe_attention_rows`) with the block lists
set by `amqe_set_block_list`: dense scores, each row's softmax masked to its listed blocks
and tail. The keys are the same; the GEMMs run on tensor cores (TF32, or FP32 with exact
prompts) where the block kernel re-reads every key per row and head. On
Qwen4-35B-A3B (NVFP4 GPTQ, RTX 5090) prefill went from 3,158 to 8,272 tok/s at 4,096
tokens and from 2,185 to 4,695 at 32,000. `AMQE_BLOCK_ROWS=0` keeps the block kernel;
`AMQE_BLOCK_ROWS_KEYS` lowers the span limit.

**Long context** (`GpuEngine.LongContext.cs`). The masked attention's scores cover the
whole span, so its cost grows with the position though each row reads a fixed budget; so did
the indexer's scoring kernel, which read every block key again for each row. Past
`AMQE_BLOCK_LISTED_FROM` positions (8,192) a chunk attends row by row over each row's own
listed keys (`amqe_block_rows_listed`: one CTA a row and KV head, 256 keys a pass, the group's
query heads scored together with an online softmax, f32; NVFP4 values through a 16-entry
table and block scales worked out once a key). Its work is the budget, whatever the position.
The indexer's block scores for a chunk are one FP32 GEMM (`amqe_index_select_rows`,
`AMQE_INDEX_GEMM=0` keeps the kernel), and the top k's histogram adds are warp-aggregated
(`AMQE_SELECT_AGGREGATE=0`). The same block lists and keys, summed in another order. A
1,024-row chunk on Qwen4-35B-A3B (NVFP4 GPTQ, RTX 5090, `bench --profile-at`, ms):

| Chunk after | Before: chunk / block attention / index select | After |
|---|---|---|
| 4,096 (NVFP4 KV) | 209 / 16.2 / 3.8 | 200 / 16.1 / 1.3 (the masked path still) |
| 16,384 (FP16 KV) | 245 / 51.1 / 12.5 | 210 / 25.7 / 2.9 |
| 16,384 (NVFP4 KV) | 247 / 51.8 / 12.4 | 224 / 39.2 / 3.1 |
| 32,768 (NVFP4 KV) | 304 / 97.8 / 27.5 | 228 / 39.9 / 6.1 |
| 49,152 (NVFP4 KV) | did not fit (the masked path's scratch) | 225 / 39.7 / 8.8 |

Below 8K the masked path is faster (every row sees most of the span). The rest of a chunk
(the projections, experts and hyper-connections, ~185 ms here with a 256 MB dense decode
cache) does not grow with the position. A tiled variant over each tile's union of blocks
(`amqe_block_rows_attention`, opt-in with `AMQE_BLOCK_UNION_FROM`) gathers 60-90% of the
span at 64-row tiles and measured no faster than the mask. `AMQE_BLOCK_LISTED_CHECK=1`
runs each listed chunk through the mask as well and prints the difference by layer (at 32K,
NVFP4 KV, exact prompts: at most 4e-5 of outputs up to 9).

Selection and attention are separate launches with the list between them, so a node can
attend under a list another node chose (tensor parallelism divides this attention by head that
way). Grids depend on the cache capacity or the budget, never on the position, so the decode
step is captured as usual. The indexer's rows are append-only like the KV cache: mark, rewind,
verify/accept and reset need nothing; growth, fork and saved marks carry them. A layer without
an indexer launches exactly what it did before (`scripts/tp-local-path-check.sh`: the same
checksums and speeds on qwen3.5-0.8b and 4b).

**Checks** (`GpuIndexedAttentionTests`, exact prompts, f32 KV unless said): arch-zoo qwen3
and qwen3_5-gdn (output gate, partial rotary, linear attention between) with an indexer on
every softmax layer, two blocks of four a query: prompts of 1 to 800 tokens and 9 greedy steps
within 3.7e-6 of the managed path's largest logit; every row's block list equal to the managed
path's (4,960 rows over 800- and 40-token prompts, most dropping blocks, none differing) and
each layer's attention output within 2.4e-6; rewind across a block boundary, verify of four
rows and accepting two, a batch of three, a fork, a saved mark restored (bit-equal to the
rewound sequence) all within 2.4e-6; a budget covering every key equal to the model without
an indexer to 2.2e-6 (f32), 1.2e-5 (FP16), 1.5e-6 (NVFP4); NVFP4 prompt at once against
stepped 1.5e-6. FP16 KV is 1.2e-3 from the managed path's f32; NVFP4 KV moves this tiny
fixture's logits by 0.85 of the largest (0.25 without the indexer: fewer keys, each weighs more).

**The planner** accepts block-sparse attention with or without a multi-stream gated
residual; Qwen4 runs it on the device with the rest of its layers.

**Speed** (RTX 5090; Qwen3.5-0.8B with a random indexer of 4 heads × 128 on its six
full-attention layers, 64-token blocks, a budget of 2,048 tokens; the same container without
the indexer declared for comparison; `bench --steps 128 --repeat 3`, best):

| Prompt | Block-sparse: prompt / decode tok/s | Without the indexer | Managed path on the CPU (`--cpu`, 32 steps), sparse / dense |
|---|---|---|---|
| 512 | 37,776 / 609 | 59,988 / 642 | 670 / 39.9 · 629 / 35.3 |
| 4,096 | 14,131 / 526 | 57,652 / 638 | |
| 16,384 | 11,225 / 522 | 41,954 / 537 | |

Decode on the device is 3-18% slower than the dense model at these lengths (the indexer's
projection, prep, scoring and selection are five more launches a layer, and 16K positions are
not yet long enough for reading 2,112 keys instead of every one to pay), and 15x the managed
path on the CPU (and 56x on a 512-token prompt). The prompt rows in this table were taken
with the decode-style block kernel; prompt chunks now go through the masked cuBLAS
attention described above, which more than doubled Qwen4's prefill.

## What would go further

- **A W4A4 expert GEMM.** The fused FP4 expert kernel widens its tiles to BF16;
  one W4A4 launch over a ragged batch on the FP4 tensor cores would read and
  multiply less.

- **Faster 4-bit GEMVs.** They reach 0.9–1.0 TB/s against 1.66 for BF16, and
  each extra activation row costs ~0.6 ms a token, where BF16 hides it under
  memory. The kernel is bound by issue and latency, not bandwidth. Candidates are
  fewer registers per warp (more warps to hide latency), the RMS norm applied once
  per row outside the dot loop, and packed half2 products.

- **A cheaper verify.** A row costs ~0.55 ms: four rows run at 7.4 ms against 5.7 ms
  for one. Part of that is the decode split rule at 3+ rows, and part is a verify
  launched kernel by kernel rather than from a captured graph.

- **Closer 4-bit weights.** GPTQ calibrates each layer on the full-precision
  model's inputs. Calibrating on the inputs the already-quantised earlier layers
  produce would let each layer correct what came before it. Past that,
  distillation from the BF16 model (training the 4-bit model's scales or a
  low-rank correction against BF16 logits) is how NVIDIA's QAD checkpoints get
  within noise of full precision.

- **Smaller weights.** Decode is bound by the bytes streamed per token. 8-bit or FP4
  weights read in the GEMV would roughly halve or quarter them, at the cost of
  exactness.
- **Device-side sampling.** It would skip the 1 MB logits copy per token. That would
  mean returning a token rather than logits from `Step`.
- **Tensor cores in the chunked recurrence.** Its products run as f32 on CUDA cores,
  and each kernel has only one block per (head, chunk) or (head, column slice).
  - The chunk products, Q·Kᵀ and K·Kᵀ, take ~90 µs per layer at 512 rows, about a
    fifth of the prompt's time.
  - In the default mode, TF32 `mma` tiles could cut most of that. The f32 mode would
    keep the present kernels.
- **Fused prompt attention.** The GEMM attention writes its scores to a scratch
  buffer, falling back to the tiled kernel past a 1 GiB budget. A tensor-core flash
  kernel would avoid both.
