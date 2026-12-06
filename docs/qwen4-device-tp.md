# Qwen4 on the device engine and across nodes (tensor parallelism)

**Status:** design accepted 2026-12-03; phases below marked as they land.
**Scope:** close the refusals that keep Qwen4 (`qwen4_exp`, Qwen3.8-Flash-Next) off the
GPU device engine, off tensor-parallel inference and off tensor-parallel training.
The managed (CPU) path, the lean working set and single-node training already run it
(see [export-qwen3.8-flash-next.md](export-qwen3.8-flash-next.md) §0).

## 1. What is refused today, and why

| Path | Refusal | Site |
|---|---|---|
| Device engine | `FinalMixer` → "a multi-stream gated residual"; `Ngram` → "n-gram embedding"; `SharedExpert` → "a shared expert"; `SigmoidGate` → "sigmoid-gated linear attention" | `GpuEngine.Unsupported` |
| TP inference | gates on `GpuEngine.Unsupported(full)`; `ShardSlicer` also drops the hyper ops, the final mixer and the n-gram embedding from every sliced plan | `TpCluster.FormAsync`, `GpuEngine.CreateShard` |
| TP training | `TrainShard.Refusal` names hyper-connections and the n-gram embedding (the slicer would silently lose them) | `src/Amql.Train/Distributed/TrainShard.cs` |

QSA (block-sparse attention) already runs on the device (`GpuEngine.Indexed.cs`,
`native/amql_cuda/amql_sparse.cu`). The four operators above are the whole gap.

## 2. The mathematics (the managed path is the contract)

Transcribed from `GenericRuntime.HyperConnection.cs` and `GenericRuntime.cs`; the
engine must match it to rounding, as every other engine operator does.

**Gated residual read** (`HyperConnectionOp`, residual `x` is `[rows, S·h]`):
1. grouped RMSNorm: each `h`-wide stream slice normalised on its own, weight slice `w[s·h..]`, offset `NormWeightOffset`;
2. `mix = silu((Down·normed) / S)` — `Down [lowrank, S·h]`;
3. `gates = Up·mix` — `Up [S·h, lowrank]`;
4. `read[i] = Σ_s sigmoid(gates[s·h+i]) · normed[s·h+i] / S` — one hidden-wide row;
5. with `Inject [S, S·h]`: `inject[s] = 2·sigmoid((Inject·normed)[s] / S)`.

**Gated residual write:** `x[s·h+i] += out[i] · inject[s]` on every stream.

**Final mixer:** the same read over the last residual, in place of the final norm;
the head reads its output. The embedding starts every stream as a copy of itself.

**N-gram embedding (PLE)** on its layer, added to every stream before the mixer read:
hashed rows (`NgramHashing`, pure 64-bit integer arithmetic) gathered from the table
shards → `embedding [rows, embedDim]`;
`key = groupedNorm(KeyProj·embedding)`, `value = ValueProj·embedding`,
`query = groupedNorm(x)`; per stream
`g = sigmoid(sign(d)·sqrt(max(|d|,1e-6)))`, `d = dot(key_s, query_s)/√h`;
`gated_s = g·value`; `convIn = groupedNorm(gated)`; dilated depthwise causal conv
(dilation = n-gram size, kernel `ConvKernel`, history = last `(K−1)·n` rows of conv
input, carried across passes) → `out = gated + silu(conv(convIn))`.

**Shared expert:** a dense FFN over the same input the routed experts read, scaled by
`sigmoid(gate·x)` when `SharedExpertGate` is present, added to the expert mixture.

**Sigmoid GDN gate:** the Gated DeltaNet's z-gate is `sigmoid(z)` where
`LinearAttentionOp.SigmoidGate` (Flash-Next ships sigmoid; Qwen3.5 silu).

## 3. Device engine design

New native source `native/amql_cuda/amql_hyper.cu` (added to the CUDA and HIP builds),
simple elementwise/reduction kernels in the engine's style (`launch()`, PDL, HIP-safe):

| Export | Computes |
|---|---|
| `amqe_norm_grouped` | RMSNorm of each `group`-wide slice of a `width`-wide row, one launch |
| `amqe_act_scaled` | `y = postScale · act(preScale · x)` in place (silu/sigmoid) |
| `amqe_hyper_mix` | the read's gated mean: `out = Σ_s sigmoid(g)·n / S` |
| `amqe_hyper_write` | `x_s += out · inject_s` |
| `amqe_repeat_streams` | `[rows,h] → [rows,S·h]`, every stream a copy (embedding) |
| `amqe_ngram_hash` | `NgramHashing.Rows` on the device: per-sequence token history (device ints, eos-initialised), multipliers/head sizes/offsets uploaded; writes each row's hashed ids and carries the history |
| `amqe_ngram_gather` | row ids → shard (binary search over uploaded `ShardStarts`) → table rows widened into `[rows,embedDim]` (BF16/f32 tables) |
| `amqe_ngram_gate` | the signed-root sigmoid gate times the value, per stream |
| `amqe_ngram_conv` | dilated depthwise conv + silu + add, per-sequence history buffer, rows within a pass read earlier rows |
| `amqe_gate_rows` | `out_r *= sigmoid(dot(input_r, gateW))` (shared expert gate) |

Projections reuse `amqe_linear` (GEMV/GEMM, fused norms, BF16/f32/NVFP4/MXFP4 weights).
The GDN kernels gain a `gateAct` flag (silu → sigmoid at the three z-gate sites).

C# side (`GpuEngine.cs` + new partial `GpuEngine.Hyper.cs`):
- `Unsupported` lifts the four refusals (a hyper layer with post/parallel norms or a
  hybrid dense FFN is still refused by name — `qwen4_exp` has none).
- Scratch: `_x` becomes `rows × ResidualWidth`; new `_hyNormed/_hyGates` (residual-wide),
  `_hyMix` (lowrank), `_hyInj` (streams), n-gram scratch. Uploads: per-layer
  `HyperDevice` (Down/Up/Inject/Norm), the final mixer, `NgramDevice` (projections,
  norms, conv, hash constants, table shards as device matrices).
- `Forward`: embed → repeat streams; final mixer read → head; drafter hidden state
  reads the mixer too. `Layer`: n-gram add → hyper read → mixer → hyper write →
  hyper read → FFN → hyper write. `RoutedFfn` gains a hyper input (read/output apart,
  no norms) and the shared expert (its `dense` slot in `amqe_moe_finish`).
- Sequence state: n-gram token history and conv history per sequence, carried through
  mark/rewind and verify/accept exactly as the GDN state and conv history are
  (`SnapState`/`SnapConv` pattern). Everything stays device-side so decode graphs
  capture as before.
- N-gram tables are placed after every other weight (`GpuEngine.NgramPlace.cs`):
  1. **On the device** when they fit in the free memory less a reserve (4 GiB or an
     eighth). On a unified-memory GPU (integrated, or pageable access through host page
     tables, as on a DGX Spark) this is the only copy: nothing is loaded twice.
  2. **Pinned in host memory, mapped into the device's address space**, when the host
     has the room (`--ngram-pin auto`, the default; `on` pins whatever the host's free
     memory says). The gather kernel (a warp a row) reads the rows over the bus inside
     the captured step.
  3. **Read from the container each pass** otherwise (`--ngram-pin off`, or when
     pinning fails). The device still hashes; the host waits for the ids, reads just
     those rows (`WeightLoader.ReadRows`) and uploads them. These passes wait for the
     device mid-way, so steps, verify passes and tensor-parallel segments run uncaptured.
     `GpuEngine.NgramTablesOnHost` forces it (tests).

  `--ngram-format stored|q8|nvfp4` (`AMQL_NGRAM_FORMAT`) quantises the rows on the
  device as they load, with no prepared copy: Q8 is a byte a value and an f32 scale a
  row, and NVFP4 has the NVFP4 KV rows' layout (rows a multiple of 16 values). With the
  stored form and `auto` pinning, a table that fits nowhere as stored tries Q8, then
  NVFP4, before the slow path.

  Qwen4-35B-A3B (NVFP4 GPTQ container, 38.1 GiB BF16 table) on an RTX 5090, pp512 / tg128:

  | Table | Decode | Prefill |
  |---|---|---|
  | read from the container each pass | 95.3 tok/s | 7,343 tok/s |
  | pinned, BF16 (38.1 GiB) | 155.5 tok/s | 7,561 tok/s |
  | pinned, Q8 (21.5 GiB) | 156.3 tok/s | 7,702 tok/s |
  | pinned, NVFP4 (11.9 GiB) | 153.9 tok/s | 7,703 tok/s |

  Once the rows are read inside the step, the table's form does not change the speed.
- MXFP8-stored projections (the NVFP4-QAD checkpoint's attention, GDN and indexer
  projections) stay MXFP8 on the engine: weight type 4, E4M3 bytes and an E8M0
  exponent per 32, decoded in registers by the GEMV and widened to BF16 for the
  prompt GEMM, as the 4-bit types are. Parts that share an input stack as MXFP8 when
  all are. Routed experts, routers, the embedding and tensor-parallel slices still
  widen from MXFP8 as before. `Engine_Runs_Mxfp8_Projections_As_Stored` holds the
  GDN fixture with MXFP8 projections to the managed path.

## 4. Tensor-parallel inference

The coordinator holds the residual (today: hidden-wide; now: `S·h`-wide), every norm,
the embedding and the head; workers hold sliced operators and exchange **hidden-wide**
inputs and partials. The hyper read/write, the final mixer and the n-gram embedding are
coordinator-only — they sit exactly where the norms sit today, so the wire protocol is
unchanged:

- `ShardSlicer`: node 0 keeps `MixerHyperConnection`/`FfnHyperConnection`/`Ngram` per
  layer and `FinalMixer`; worker plans carry `FinalMixer` for `HiddenSize`/`ResidualWidth`
  only (as they carry `FinalNorm` today without loading it).
- `ShardPlanner`: the new operands costed coordinator-only (never divided).
- `GpuEngine.Shard.cs`: the coordinator's exchange reads its hyper-read output as the
  operator input and hyper-writes the summed partials; workers unchanged.
- `TpCluster`/`CreateShard` gates pass once `Unsupported` accepts the model.
- The shared expert already goes to the first expert holder (`ExpertShare`); it runs
  there inside the worker's `RoutedFfn`.

## 5. Tensor-parallel training

Single-node training already computes the hyper forward and backward
(`TrainableModel.Hyper.cs`, finite-difference verified). Distributed training keeps the
same division: the coordinator's `TrainableModel` runs the hyper ops, the n-gram
embedding (table coordinator-only, rows gathered as today) and the final mixer; workers
run their sliced operators unchanged (`TrainShard.Slice` already strips everything but
the token mixers and FFNs). `TrainShard.Refusal` drops the hyper/n-gram refusals once the
slicer carries them; coordinator-only weights train locally exactly as the embedding,
norms and head do today — no reduction change. QSA selection and expert routing stay
non-differentiated, as single-node.

## 6. Phases and verification

Each phase is held to an independent oracle: the managed runtime (itself held to
transformers' `qwen4_exp` logits on the arch-zoo fixtures), never the engine's own math.

| Phase | Deliverable | Oracle | Status |
|---|---|---|---|
| 1 | hyper read/write + final mixer, sigmoid GDN gate, shared expert on the engine | a PLE-off variant of `qwen4_exp-gdn-tiny` (config `ple_layer_ids: []`), engine vs managed, prefill + decode + reset | done |
| 2 | n-gram embedding on the engine (device hash/gather/conv, sequence state) | full `qwen4_exp-gdn-tiny` in the zoo sweep (engine vs managed) and the transformers golden via managed | done |
| 3 | TP inference: slicer/planner/coordinator exchange | 2/3-node cluster vs the single engine on `qwen4_exp-gdn-tiny`: prompts, steps, mark/rewind, verify/accept, fork, batch, restored mark (`TensorParallelHyperTests`) | done |
| 4 | TP training: `TrainShard` refusal lifted, coordinator hyper ops | 2/3-node cluster vs single-node loss + every gradient (CPU backends, `TrainTensorParallelTests`) | done |
| 5 | docs/CHANGELOG status updates; NVFP4 fixture's engine refusal re-named (weight format) | — | done |

A new fixture `qwen4_exp-gdn-tiny` (`make_qwen4_exp_gdn_tiny.py`) is the original
tiny Qwen4 at a Gated DeltaNet geometry the device kernels run (key/value heads 64
wide; the original's 16-wide heads are the managed path's alone). It carries the
transformers golden, so the managed oracle stays anchored.

### Two kernel bugs found and fixed on the way

- **The sigmoid GDN gate's batched kernel** (`gdn_scan_batch_kernel`) kept `silu(z)`
  while the single-row kernel took the `gateAct` flag: a sigmoid-gated model (Flash-Next)
  decoded correctly alone but wrong in a batch. The flag now reaches all three z-gate
  sites. `Engine_Batch_Decode_Matches_Single` holds it.
- **Programmatic dependent launch.** The new hyper/n-gram kernels carry persistent
  per-sequence state (the token and conv histories) across passes; with the engine's
  early dependent-launch trigger they raced the producer of their inputs on the
  captured decode step. They now `pdl_wait()` only (dependents launch at their
  completion), which is correct for stateful kernels and costs these tiny launches
  nothing measurable.

## 7. Risks and limitations

- **The real ~360 GB checkpoint is still untried** (as before this work). Fixture parity
  is the evidence; the lean path remains the way to run the real checkpoint on one machine.
- **MXFP8 projections** run as stored on one node; a tensor-parallel slice of one is
  widened (BF16/f32) on its node. The **51B n-gram table** is read from the host each pass (above): it costs a
  device wait and a host read per pass, and the steps lose graph capture.
- **HIP:** the new kernels compile under HIP (no CUDA-only intrinsics beyond what
  `amql_engine.h` already guards); verified on the CUDA build here, HIP build kept in sync.
- **Speculation:** MTP drafters need a final norm (`MtpDevice.TryUpload`), so Qwen4 keeps
  none; self-speculation (verify/accept) carries the n-gram histories like the GDN state.
- **Precision:** hyper reads accumulate in f32 as the managed path does; BF16-stored
  weights widen in the GEMV as elsewhere. Parity tolerance: the engine's usual ~2e-5.
