# Dynamic Prefix Learning Adapters (DPLA)

Status: **first slice built and measured** (2026-12-19): the per-sequence seam on the
device engine, recording and serving in the server, the offline bake with its
verification gate, and the candidate store with its clean-up. See
[As built](#as-built-2026-12-19) for what exists, where it departs from the design
below, and the measurement; the phases table marks each phase. Target model:
`containers/Qwen4-35B-A3B-nvfp4-gptq` (40 layers, hidden 2048, NVFP4-GPTQ routed
experts and dense projections, BF16 shared expert / embedding / head), RTX 5090
32 GB. Companions: [entail-adapter.md](entail-adapter.md),
[entail-strategies.md](entail-strategies.md), [nvfp4-moe-perf.md](nvfp4-moe-perf.md),
[batched-speculation.md](batched-speculation.md), [server.md](server.md),
[cluster.md](cluster.md).

## The idea

A deployment has a **static prefix**: a fixed system prompt and a fixed toolset.
The requests that arrive against that prefix are not uniform — a few call
scenarios dominate traffic (a Pareto head), and a long tail is rare. Today every
request carries the full tool schemas in context, and the model re-reads them on
every decode step. The KV prefix cache makes the *prefill* of that prefix ~free on
reuse, but it does not remove the recurring **decode attention** over the cached
schema tokens, nor the KV memory they pin.

DPLA progressively **learns the head of that distribution into weights**, from the
deployment's own tracked traffic, and serves it **per request** through an additive
LoRA seam on the device engine — so the common scenarios no longer need their
schemas in context at all. The tail stays in context, revealed just-in-time by an
Entail trigger. As the head is baked, the context prefix shrinks; the model
"knows" its deployment's common calls without being told them each time.

Three mechanical capabilities make this work, and none exists in full today:

1. **A per-sequence additive LoRA seam on the device engine** — different requests
   in one batch route through different pre-baked adapters, with the base weights
   frozen and no weight swap. (Today: a per-instance compose-and-swap, or a
   managed-path-only additive seam.)
2. **GPU training** — the LoRA trainer's backward pass moves onto the device, so a
   bake is fast enough to run frequently and in the background. (Today: ~1 s/step,
   CPU-bound.)
3. **Zero-copy factor loading** — adapter factors load drive-to-device through the
   existing storage engine (GPUDirect Storage on Linux, the IoRing pinned pipeline
   on Windows) or a memory map, never widened through a managed array. (Today:
   mmap-read then copied into `float[]`.)

Around these sits a **promotion loop**: track validated calls → cluster the head →
promote a scenario when it pays → bake on the GPU → verify against an independent
oracle → register by scenario hash → serve per request. This is the mechanical
foundation for *dynamic model learning*. The classification system that decides
**what** is worth storing is deliberately future work (§6); this design starts with
a simple frequency threshold so the mechanics can be built and measured first.

### Why this is an advancement

Most inference platforms either swap a whole-model LoRA (serialized, per-instance,
idle-window gated) or keep tool schemas in context permanently. DPLA combines, in
one engine:

- **Per-sequence** additive LoRA on a device-resident, graph-captured engine — not a
  whole-model swap. The base GEMM stays shared and batched; only a low-rank addend
  is segmented per adapter (the S-LoRA/punica shape, realized inside AMQL's own
  device engine rather than a separate serving layer).
- **Traffic-driven offline promotion** with independent tail verification, not
  hand-authored policies (which [entail-strategies.md](entail-strategies.md#why-policies-lose)
  already showed lose to the model's own calibrated evidence).
- **Zero-copy drive-to-device factor loading** reusing AMQL's existing GDS/IoRing
  storage stack.
- **Unification with Entail**: host-side per-sequence programs for the cheap
  "when/which" decision and JIT schema reveal of the tail; weight-side adapters for
  the baked head. One request, two adapter kinds, both per-sequence.

## What already exists (grounded)

**Two LoRA mechanisms.**
- *Compose-and-swap (serving)* — `ModelHost.Adapters.cs:226` `SwapLoras` composes
  `LoraAdapter.Compose` into a `WeightPatch` and swaps it into the weights in one
  device turn under `_loraLock` (`AddLora:176`, `RemoveLora:203`). Per-instance,
  serialized; the live `PUT …/adapters?when=idle&within_s` path waits for an idle
  window and returns `409 model_busy` if it cannot catch one.
- *Additive seam (managed path)* — `GenericRuntime.cs:247`
  `if (FfnAdapter?.Invoke(layer, hf) is { } extra) AddInPlace(ffnOut, extra)` after
  the base FFN; `FfnAdapter` is `Func<int, Tensor2D, Tensor2D?>`
  (`GenericRuntime.cs:1134`). The base weights stay frozen; the LoRA is a separate
  low-rank f32 addend. The trainer wires it at `LoraTrainer.cs:432` and sets
  `AllowGpuEngine = false` (`LoraTrainer.cs:429`, `OpenSession:422`) because *"the
  device engine has no seams to add a LoRA through."*

**Entail adapters are already per-sequence.** They run on the host beside the
model, over that sequence's tokens and logits — per-sequence program state, not
weights. The speculation path runs them per sequence with `Rewind`. Per-request
selection is a routing change, not an architectural one.

**The LoRA trainer** (`src/Amql.Merge/LoraTrainer*.cs`): no autograd; exact backward
through the output head + final RMSNorm (`HeadLossGrad:520`), direct-residual
approximation for earlier layers (`LoraGrads:591`, comment 593–595); cached prefix
(`Prefix:450`, cached at 244); per-step upper re-run (`RunUpper:469`); anchors
(232–243), spike guard (312–325), early-stop on exact decode (362–366), KeepBest
(357–380), finite-difference `GradCheck:645`. Targets the FFN down-projection — a
dense FFN's, or a routed FFN's **shared expert** (`SiteOf`, `LoraTrainer.Sites.cs:22`);
routed experts are frozen and never take a LoRA. A last-layer step is ~1 s for one
680-token example; the prefix ~55 s; GPU is *"no faster yet"* because attention,
Gated DeltaNet and the head backward still run on the CPU
([entail-strategies.md:78–96](entail-strategies.md)).

**A full GPU backward suite already exists** — `native/amql_cuda/amql_train.cu`,
flat `amqt_*` exports: `amqt_gemm:287`, `amqt_norm_fwd/bwd:369/375`,
`amqt_glu_bwd:190`, `amqt_attn_fwd/bwd:540/572`, `amqt_gates_fwd/bwd:721`,
`amqt_delta_fwd/bwd` (Gated DeltaNet backward, export 997), `amqt_cross_entropy:1039`,
`amqt_adamw:1074`, `amqt_nvfp4_round:1090`, `amqt_kv_round:1120`. Bindings in
`src/Amql.Train/Backend/CudaBackend.cs` (`TrainNative`). This is the separate
fine-tune trainer (`Amql.Train`), **not wired to `LoraTrainer`** — but head/norm/GLU/
attention/GDN backward and AdamW on GPU are already implemented and can be reused.
The two engines use separate CUDA contexts/streams (`amqt_init` vs `amqe_create`),
so buffer sharing needs design work (§3).

**Device weight-patch machinery** (the closest analog to a device LoRA seam):
`GpuEngine.Patch.cs` records every weight build leaf as a `WeightScope`,
`PreparePatch:155` rebuilds only touched scopes in a shadow engine, `ApplyPatch:285`
copies device-to-device between steps. `GpuEngine.ShardPatch.cs` does the two-phase
cluster patch, sending the LoRA's **factors** to workers (`TpPatchWire`,
`WeightPatch.Factors`). This is *per-engine, whole-buffer, serialized* — there is
**no per-sequence weight or activation seam** in `GpuEngine` today. The only
per-pass observation seams are download-only taps (`TapResidual:3563`,
`TapMixerInput:3542`, last row only) and pinned-host `KeepHidden`
(`GpuEngine.Hidden.cs`).

**Storage engine — not mmap by default, and not DirectStorage.** One-shot and
device reads go through `Amql.Cluster.Storage.StorageEngine`: unbuffered, many
requests in flight (Windows IoRing, Linux io_uring), the drive writing into the
destination itself where alignment allows; a GPU destination is filled without the
bytes passing through a managed array (`SegmentIo.cs:22–35`,
`GpuEngine.Direct.cs:9–15`). Repeated reads copy from a lazy memory map
(`Segment.cs:271–328`); `AMQL_SEGMENT_IO=mmap` maps every segment. **GPUDirect
Storage (cuFile) exists and is already used** for GPU-destined reads on Linux
(`src/Amql.Cluster/Storage/CuFile.cs`, `StorageEngine.cs:75–105`, `AMQL_GDS=0`
disables); Windows GPU destinations use the pinned pipeline. **DirectStorage is
deliberately not used** — *"D3D12-only and not part of the OS"*
([cluster.md:186](cluster.md)). LoRA factor files, by contrast, **are** mmap-read
(`SafetensorsFile.Open:59` → `MemoryMappedFile.CreateFromFile`) but **copied out**
into managed `float[] A, B` (`LoraAdapter.Load:93–106`, `DecodeF32:233`).

**The prefix cache** is dynamic-budget, LRU-evictable
([kv-prefix-cache docs](server.md)); KV grows geometrically per sequence. **A
primitive promotion loop already ships**: `swe-bench improve` trains a LoRA on the
model's own replies in *passed* attempts. The server has adapter runs, `PUT`/`DELETE
…/adapters`, the state fingerprint, fold, and peers.

## Architecture

```
                         ┌─────────────────────────────────────────────┐
   request ─────────────►│ scenario hash (canonical prefix + toolset +  │
   (static system        │ clustered call shape; NOT arg values)        │
    prompt + tools)      └───────────────┬─────────────────────────────┘
                                         │ lookup
                                         ▼
                          ┌──────────────────────────────┐
                          │ adapter registry (hash → dir) │◄── promote/bake loop
                          └───────────────┬──────────────┘         ▲
                                          │ per-request adapter id │
                 ┌────────────────────────┼────────────────────────┼─────────┐
                 ▼                        ▼                        │         │
   ┌───────────────────────┐  ┌────────────────────────┐          │         │
   │ device: per-sequence  │  │ host: Entail program   │          │         │
   │ additive LoRA seam    │  │ (when/which decision,  │          │         │
   │ (baked head; schemas  │  │  JIT reveal of tail,   │          │         │
   │  dropped from context)│  │  integrity guards)     │          │         │
   └───────────┬───────────┘  └───────────┬────────────┘          │         │
               └────────────┬─────────────┘                       │         │
                            ▼                                      │         │
                       reply + tool_calls                         │         │
                            │                                      │         │
                            ▼                                      │         │
                  client executes tools ──► results ──► next turn  │         │
                            │                                      │         │
                            ▼                                      │         │
                  track validated calls ──► cluster head ──► promote ──► GPU bake
                  (schema validator = label)                 (anchors, --over)
                                                                   │
                                                                   ▼
                                                  independent eval (held-out
                                                  call-success + schema, incl.
                                                  tail) ──► keep / rollback ──┘
```

The context prefix shrinks as the head is baked: full schemas of baked tools leave
the prompt (a name + one-liner remains so the model knows the tool exists); rare
tools are spliced in on the Entail trigger. The execution round-trip (server returns
`tool_calls`, client runs them) is irreducible and unchanged.

## 1. Per-sequence additive LoRA seam (device engine)

**The seam.** A per-row *adapter-id* array (length = chunk rows) selects, for each
row, which resident adapter's low-rank factors add to that row's FFN down-projection
output. The base GEMM stays shared and batched; only the addend is segmented. This
is the device realization of the managed `FfnAdapter` seam, extended from
per-batch to per-row.

**Hook points** (verified):
- *Shared-expert down* — add into `_branch2` **between `GpuEngine.cs:4127` (shared
  down) and `:4130` (`amqe_gate_rows`)**. The existing gate kernel then applies
  `sigmoid(gate·input)` to base+addend in one pass, exactly matching merged-weight
  semantics and the trainer's `LoraPath` (which multiplies by `SharedExpertScale`
  itself). Adding after the gate would require scaling the addend by the gate
  separately.
- *Dense FFN down* — after `GpuEngine.cs:3886`. In the common `ffnDirect` case the
  down-projection fuses the residual add into the GEMM epilogue (`residual: _x`), so
  the addend goes into `_x` right after; otherwise into `_branch2` before
  `JoinResidual` (`:3920`, `amqe_add_scaled`).
- *Eligibility* — the same sites `SiteOf` allows (dense FFN / shared-expert down, no
  post-FFN norm, no routed experts). The fused `moe_finish_kernel`
  (`amql_moe.cu:1449`) applies norms that would rescale an addend injected into its
  `dense` input, so injection is only valid at the same eligible sites; refuse the
  rest by name, as `SiteOf` and `PreparePatch` already do.

**New native primitive.** `amqe_add_scaled` (`GpuEngine.cs:5228`) is whole-buffer; a
per-row addend needs a row-indexed variant — call it `amqe_lora_add(engine, y,
adapterIds, rows, hidden, factorTable)`: for each row, gather its adapter's `A`/`B`
from a resident factor table, compute `scale·B(A·act)` and add into `y[row]`.
`amqe_gate_rows` (decl `GpuEngine.cs:5380`) is the closest per-row kernel template.
`act` (the FFN intermediate) must be available at the hook — for the shared expert
it is `_ffn` after the up/gate pass; the seam reads it rather than recomputing
(the managed `LoraPath` recomputes `Intermediate` today, a second up-pass the device
seam should avoid).

**Row → adapter mapping.** Decode batch: one row per sequence (`GpuEngine.cs:3045`),
row `s` → sequence `s`'s adapter. Segmented prefill/verify (`PrefillMany`,
`VerifyMany:2181`): sequence `s` owns rows `[_segStart[s], +_segRows[s])`
(`GpuEngine.Many.cs:7–28`), constant within a segment. Upload a per-pass adapter-id
array alongside `_batchTable` (`UploadBatchTable:2970`). FFN/MoE calls are
row-agnostic, so the seam maps cleanly onto the existing layout.

**Resident factors.** Each adapter's `A`/`B` factors live in device buffers,
uploaded once; a factor table maps adapter-id → pointers. Rank-8 factors are small
(a few MB per adapter across the targeted layers). The factor cache is **budgeted
and LRU-evictable by scenario hash**, exactly like the dense BF16 decode cache
(`AMQE_DENSE_CACHE_MB`, `dense_cache_yield`, `amql_engine.cu:1284–1402`) and the KV
prefix cache — it yields to active work, never grows without bound.

**Not a weight patch.** The base weights stay frozen; this is an activation addend,
distinct from `PreparePatch`/`ApplyPatch` (which rebuild weight buffers). It
coexists with weight swaps and with the FP4 packed experts (the addend is BF16/f32
beside the packed base, never merged into it). `PreparePatch` refuses patches
touching host-held expert stacks (`Patch.cs`); the additive seam reads `_branch2`
and is unaffected by host-vs-device expert placement.

**Speculation.** Adapters keep the lone-reply path today (batched speculation falls
back). The per-sequence seam should compose with `VerifyMany` — each verified
segment carries its own adapter id — so a baked-head reply still speculates. Entail's
`Rewind` already handles per-sequence draft take-back.

**Managed parity.** Extend the managed `FfnAdapter` to per-row first (phase 1) so the
device seam has a reference to test against; the single-adapter case must also match
the compose-and-merge reference (an independent oracle, §7).

## 2. GPU training (move the backward pass to the device)

The missing seam, in the trainer docs' own words: *"hand out the FFN input at the
LoRA layers and add the LoRA's output, keeping the final residual for the backward
pass"* ([entail-strategies.md:93–96](entail-strategies.md)). Concretely:

**Reuse, don't rewrite.** `amql_train.cu` already implements head/norm/GLU/attention/
GDN backward, cross-entropy and AdamW on GPU (`amqt_*`). The LoRA-specific pieces
(`LoraGrads` outer products `gB += scale·g⊗u`, `gA += scale·gu⊗act`) are GEMMs
(`amqt_gemm`). The work is wiring these into `LoraTrainer`'s step, not writing kernels.

**Context bridge (the real engineering).** `Amql.Train` (`amqt_init`) and `GpuEngine`
(`amqe_create`) use separate CUDA contexts/streams. Two options:
- (a) Add the needed backward kernels to the `amqe_*` engine context, reusing the
  `amql_train.cu` kernel bodies, so training runs in the same context as the forward
  and shares buffers directly. Preferred — keeps the cached prefix and captures
  device-resident.
- (b) Share buffers across contexts (CUDA IPC / primary-context retention). More
  fragile; keep as fallback.

**Device-resident captures, not download-per-layer.** `TapResidual` downloads the
last row per layer — that would kill the speedup. Add device-resident capture
buffers for (i) the FFN input at each LoRA layer (all rows, not just the last) and
(ii) the **final pre-norm residual**. Note `Forward`'s hidden path keeps the
*final-normed* state (`ApplyNorm(_x, _hfin)`, `GpuEngine.cs:3125`; `KeepHidden`); the
trainer needs the *pre-norm* residual (`RunUpper`'s `Slice(x, rowStart, rows)`), so a
raw-`_x` keep is a new variant.

**What moves to the device:** the per-step upper re-run (`RunUpper`, including the
attention/GDN *forward* that is the CPU cost today), the head + final-norm backward
(`HeadLossGrad`, row-at-a-time → batched `amqt_*`), `LoraGrads` (→ `amqt_gemm`), and
`AdamStep` (→ `amqt_adamw`). The cached prefix (`Prefix`) runs once per example on
device.

**What stays unchanged (semantics):** exact-for-last-layer / direct-residual-for-
earlier gradients; the finite-difference `GradCheck` (now against the device
forward); anchors; spike guard; early-stop on exact decode; KeepBest. `Evaluate`'s
greedy decode runs on the device engine.

**Expected effect (estimate, to measure):** the ~1 s/step CPU bound is the forward
re-run + row-at-a-time head backward; moving both to the GPU should cut a step
substantially. The prefix's 55 s is one-time per run. No number is claimed until
measured (phase 4 acceptance). Watch the bf16-GEMM near-tie divergence
([memory](#risks--limitations)): training in f32/TF32 vs serving in bf16 can move a
near-tie token; the grad-check and exact-decode eval guard this.

## 3. Zero-copy factor loading (mmap + storage engine, not DirectStorage)

**Today:** `SafetensorsFile.Open` mmap-reads the factor file, then `DecodeF32`
**copies** each tensor into a managed `byte[]`/`float[]` (`ReadBytes:200`,
`LoraAdapter.Load:105–106`). For many resident adapters this widening is wasteful.

**New path:**
- A pointer/span API on `SafetensorsFile` exposing the payload at
  `PayloadStart + DataStart` (offsets it already parses) without copying.
- For device-resident factors: upload straight from the drive through the storage
  engine, mirroring `GpuEngine.Direct.cs` — **cuFile GDS on Linux**, the **IoRing
  pinned pipeline on Windows** — into the factor-cache buffers, no managed array.
- For host-side reads (cluster-worker compose, repeated reads): the existing lazy
  mmap (`Segment.cs` repeated-read path; `AMQL_SEGMENT_IO=mmap`).

**DirectStorage is deliberately not used.** It is D3D12-only and not part of the OS
([cluster.md:186](cluster.md)); AMQL's storage engine (IoRing/io_uring + cuFile) is
the better, already-proven path. "Direct storage where possible" is honored via GDS
on Linux and the pinned direct-to-device pipeline on Windows — not the DirectStorage
API. This is a conscious deviation from the literal request, for a better mechanism.

**Format unchanged.** `amql-lora-v1` (`adapter_config.json` +
`adapter_model.safetensors`) stays as is; the change is a *load path*, not a format.
`patch.safetensors` (`WeightPatch.Load:124`) gets the same span/GDS treatment.

**Cluster.** Factors already ship to workers (`TpPatchWire`, `WeightPatch.Factors`,
`ShardPatch.cs:14`). The per-sequence seam on a tensor-parallel model needs per-node
adapter tables; Entail stays coordinator-only (it runs over tokens/logits). Each
worker's FFN seam reads its own shard's factors; the coordinator broadcasts the
per-pass adapter-id array.

## 4. The prefix-learning loop (promotion pipeline)

Generalizes `swe-bench improve` (trains on passed attempts) from benchmark tasks to
production traffic:

1. **Track.** Log calls that **validated and succeeded** — the schema validator is
   the label — with their scenario fingerprint and argument shape.
2. **Scenario hash.** Canonical system prompt + toolset + clustered call shape (tool
   name + argument *structure*), **not** request-specific argument values (those
   vary and would make every request miss). Canonicalize (sort tools, normalize the
   prompt) with the same discipline as the state fingerprint (which sorts adapter
   files by path before hashing).
3. **Cluster the head.** Group by tool + argument shape; a few patterns dominate.
4. **Promote.** Queue a bake when a scenario has *N* varied real examples and
   `token-savings × frequency > amortized bake cost`. **Start with a simple frequency
   threshold**; the richer classification system is future work (§6).
5. **Bake.** GPU `lora-train` with **anchors** (the model's own replies on non-target
   prompts, so the tail is not forgotten) and `--over` (compose on existing LoRAs).
   Offline / background — latency is amortized, not per-request.
6. **Verify against an independent oracle.** Not the trainer's self-reported loss
   (the self-consistent-check trap): a **held-out call-success eval plus schema
   validation, including tail scenarios**. KeepBest; **rollback** if the tail
   regresses (adapter versioning + the live apply path).
7. **Serve.** Register the adapter by hash; the per-request seam routes each
   sequence's rows through it. Two serving modes:
   - *Union head (default):* one always-on LoRA covering the whole common head — no
     per-request switching at all; the hash lookup is then only for toolset/tenant
     variants.
   - *Per-scenario:* distinct adapters selected per request by hash — the seam makes
     this cheap (no swap), at the cost of segmented-GEMM overhead when many distinct
     adapters share a batch.
8. **Shrink the prefix.** As the head is baked, drop full schemas of baked tools from
   the context (keep name + one-liner); reveal the tail just-in-time on the Entail
   trigger.
9. **Drift.** Re-bake on a cadence; watch call-success/confidence on baked scenarios
   as the drift signal. A static toolset bounds this, but usage patterns still shift.

## 5. Entail per-request selection (host side)

Entail is already per-sequence host state. Expose **per-request adapter selection**
in the request (a routing change): a request names the Entail programs to run, or a
scenario hint selects them. The JIT-reveal trigger (`call-when-likely` + per-tool
selection lanes, `decide … times prior`) reveals a rare tool's schema at the first
reply token; the server splices it and re-prefills from the cached shared prefix.
General integrity guards compose freely (template hygiene / no phantom calls;
tool-call JSON + closure guard — see
[entail-general-purpose suggestions](entail-strategies.md)).

## 6. Data model, and what is deliberately future work

**Unchanged:** `amql-lora-v1`; the Entail program format; the chat template; the
execution round-trip.

**New:**
- *Scenario registry* — `hash → { adapter dir, frequency, token-savings estimate,
  held-out eval scores, trained_over, last-baked, drift signal }`. A server-side
  store, keyed like the adapter registry; survives restart.
- *Per-pass adapter-id table* (device) and a *resident factor cache* (budgeted, LRU).
- *Request extension* — optional adapter selection / scenario hint; a per-reply
  fingerprint note (the model-level `system_fingerprint` does not capture a
  per-request adapter set).

**Future work, explicitly scoped out of this design:**
- **The classification system** that decides *what* is worth storing — richer
  scenario clustering, value estimation, and promotion policy beyond a frequency
  threshold. The user's framing: this design is *"a nice mechanical implementation
  to start things off"*; the classifier is the next layer. DPLA exposes the hooks
  (track, hash, promote, eval) so a classifier can replace the threshold without
  reworking the mechanics.
- **Truly dynamic online learning** — promoting from live traffic continuously,
  with drift adaptation. DPLA's offline/background bake is the first step; online
  promotion raises interference and verification questions this design does not
  yet answer.

## Phasing

| # | Phase | Status |
|---|-------|--------|
| 0 | This design doc | **done** |
| 1 | Per-row additive seam, **managed path** (`RowLoraPath`, on `FfnAdapter`) | **done** (the reference the device seam is tested against) |
| 2 | **Device** seam (`amqe_lora_add`) + factors held on the device; parity vs managed and vs the merge | **done**; one launch per run of rows with the same adapter instead of an id table |
| 3 | Zero-copy factor load | **not built**: a rank-8 adapter over four layers is about 0.5 MB, loaded once per version; nothing to gain yet |
| 4 | **GPU training** | **done** for the LoRA's own passes: forward, head, loss and backward on the device engine (`lora-train --device`, the bake's `--device`, or an engine lent by its owner); Adam on the host |
| 5 | Scenario registry + tracking + frequency promotion + independent held-out eval + rollback | **done** (`DynamicAdapterStore`, `amql-cli dynamic-adapters bake`) |
| 6 | Per-request selection + prefix shrink | **done** in the server (`--dynamic-adapters on`); JIT reveal of a schema is not built |
| 7 | Cluster/TP per-sequence seam | not built; a distributed engine refuses a LoRA beside the weights |
| 8 | Classification system / online promotion | **future work** (§6) |

Each phase is independently useful and independently testable; 1–4 are the
mechanical core, 5–6 the loop, 7 the distributed case.

## Risks / limitations

- **Tail regression.** A LoRA shifts weights globally; baking the head can subtly
  degrade rare calls. Mitigation: anchors + a held-out eval that **includes the
  tail** + rollback. This is the main risk to engineer around.
- **Distribution drift.** The baked head reflects past traffic; usage shifts even
  with a static toolset. Mitigation: re-bake cadence + drift signal.
- **Segmented-GEMM overhead.** Many distinct adapters in one batch break the
  single-weight-read efficiency for the addend (the S-LoRA scaling limit). The base
  GEMM stays shared; low rank keeps it cheap. The union-head default avoids
  per-request diversity entirely.
- **Factor memory residency.** Bounded and evictable, but many active scenarios
  pressure device memory; the cache must yield to active work like the dense cache.
- **Context bridge.** Unifying `amqt_*` and `amqe_*` contexts (or sharing buffers) is
  real engineering; risk of subtle numeric divergence. The grad-check and
  exact-decode eval are the guards.
- **bf16 near-tie divergence.** Training in f32/TF32 vs serving in bf16 can move a
  near-tie token (a known AMQL effect). Exact-decode early-stop and the held-out
  eval catch it; do not assume training-loss parity implies serving parity.
- **Speculation interaction.** Adapters keep the lone-reply path today; the seam
  must compose with `VerifyMany` to keep the MTP speedup for baked-head replies.
- **Quantized targets.** LoRA sits on the BF16 shared expert / dense down-projection;
  routed NVFP4 experts are frozen (`SiteOf`). The device addend is BF16/f32 beside
  the packed base, never merged into FP4. `ValidateLiveMerge` already refuses
  quantized targets for the swap path; the additive seam inherits the same site
  eligibility.
- **Independent oracle is essential.** A verifier written from the same assumptions
  as the loader/trainer proves nothing (the Q4_0 nibble-pairing lesson). Parity must
  be against an external reference: compose-merge for the single-adapter seam,
  managed `DecodeF32` for the zero-copy loader, finite differences for gradients,
  schema validation + held-out call-success for promotion.
- **Real ~360 GB Flash-Next checkpoint untried.** The device seam's VRAM budget and
  the factor cache are designed against the 32 GB 5090 target; the large checkpoint
  remains unverified.
- **Naive promotion at first.** A frequency threshold will promote some scenarios
  that do not pay and miss some that do; acceptable for the mechanical first slice,
  replaced by the classifier later.

## Acceptance / verification

- **Seam parity (phase 1–2):** per-sequence seam logits match the managed per-row
  `FfnAdapter`; the single-adapter case matches the compose-and-merge reference
  (independent oracle) to the bf16 rounding floor. Fuzz over adapter-id layouts
  (decode batch, segmented prefill, verify).
- **Zero-copy load (phase 3):** device-loaded factors bit-match managed `DecodeF32`
  (independent oracle); GDS path on Linux, pinned pipeline on Windows.
- **GPU training (phase 4):** `GradCheck` ratio ~1.0 on device (existing check);
  exact-decode early-stop reached; losses match the managed trainer to the reported
  tolerance; step time measured against the ~1 s CPU baseline.
- **Promotion (phase 5):** held-out call-success + schema validation **including the
  tail**; rollback fires on a deliberately regressing bake; scenario-hash
  canonicalization fuzz (formatting variants and other argument values give the
  same hash; another tool or another set of argument names gives another).
- **End-to-end (phase 6):** a static-toolset deployment shrinks its context prefix
  as the head is baked, with no tail regression and no client schema round-trip;
  measure decode tok/s and KV memory before/after.

## As built (2026-12-19)

### Where things are

Dynamic adapters and their candidates live apart from the adapters people make and
maintain (`<container>/adapters/<name>`, uploads under `<container>/adapters/models/<model>/<name>@<time>`),
which stay where they are. Each model has one folder, by default
`<container>/adapters/models/<model>/dynamic-adapters` (`--dynamic-adapters-dir` moves it):

```
dynamic-adapters/
  registry.json                         which version each prefix serves, and the one before it
  adapters/<prefix>/<vNNNN>/            amql-lora-v1 adapter + dynamic.json (what it bakes, how it verified)
  candidates/<prefix>/prefix.json       the system prompt and tools the hash stands for
  candidates/<prefix>/<scenario>/       scenario.json + <time>-<seq>.jsonl segments, one request a line
```

That is the store with `--dynamic-candidates disk`, which offline bakes use. A server
keeps candidates in memory by default and writes no text a client sent or the model
replied: `candidates/` does not exist, `counts/<prefix>.json` holds the prefix's hash,
its count and its scenarios' hashes and counts, and a version's record names its tools
by hash. A prefix is only a hash and a count until it has been seen
`--dynamic-collect-after` times (20). From then its system prompt, tools and requests
are held in memory: a request for `--dynamic-candidate-minutes` (30), and all of a
prefix's text until it has not arrived for `--dynamic-prefix-minutes` (10), when it
goes back to its counts. A bake reads what is held. `docs/server.md` has the detail
under "What is kept, and where". An adapter's weights are trained on those requests.

A prefix is the hash of the system prompt and the tools (canonical JSON, sorted by
name). A scenario is the prefix plus the tools called and the names and types of
their arguments, not their values. A candidate holds the request's messages, the
reply as generated and its token ids, the calls, and what the prompt was rendered
with.

**Clean-up.** The store trims as it writes (`DynamicAdapterLimits`): at most
`--dynamic-candidates-mb` (256) of candidates for a model, 512 a scenario, 256
scenarios a prefix, 32 prefixes; the oldest segments and the scenarios and prefixes
longest unseen go first. Two versions are kept for a prefix (the active one and the
one to roll back to). Run on the real model with a 1 MiB limit: 1,400 requests
recorded, 1,016 kept, 1.03 MB on disk.

### The loop

1. `amql-server --dynamic-adapters record` keeps each finished tool request as a
   candidate. Replies that were cut short, cancelled, redone, or whose call fails the
   schema check (`ToolCallCheck`) are not kept.
2. The bake, in the serving process: `POST /v1/models/{id}/dynamic-adapters/bake`
   (`amql-cli dynamic-adapters bake --server ...`). The trainer is lent the engine
   the server decodes with and takes one short turn at a time between the batch's
   iterations, so there is one copy of the weights and requests keep being answered.
   Tools called alone at least `--min-seen` times are the head; the training prompts
   are rendered with the head's schemas cut to a name and one line (`PrefixShrink`),
   the targets are the model's own full-prompt replies, and every scenario of the
   prefix takes part so that the tail is held where it was. A fifth of each scenario
   is held out. Training stops at the first evaluation where the gate passes with a
   margin (`--stop-margin`), with `--steps` as the ceiling. The gate reads the calls
   out of the greedy decode on the held-out requests and checks them against the full
   schemas and the recorded scenario, for the head and the tail apart; a bake that
   fails is rejected and the version before it stays. The same bake runs offline
   (`amql-cli dynamic-adapters bake <container> --root <folder> --device`) with the
   server stopped.
3. Serving. A bake is for one prefix. One started over the API ends **ready**:
   saved and verified, not served, until `POST .../{prefix}/activate` (or
   `"activate": true` on the request). With `--dynamic-adapters auto` the server
   starts a bake itself for a prefix whose traffic promotes new tools after
   `--dynamic-bake-after` candidates, and serves it when its gate passes. A request
   whose prefix has an active version is rendered with the shrunk tools and its
   sequence runs the adapter beside the weights; the decode-time grammar and the call
   parser still use the full schemas. Usage reports `dynamic_saved_tokens`;
   `--dynamic-control F` serves a fraction as before.
4. Peers. A finished version (ready, active, deactivated) is repeated on every peer
   that serves the same container, clustered or not, and `.../sync` repairs a peer
   that missed it. Candidates and a bake in progress stay on the server that has them.

**While a bake runs.** The adapter being trained is on the trainer's own sequence
under a private name; no request runs it, whatever its prefix. `--dynamic-bake-share`
(0.2) is the part of the device the bake takes while requests run or wait; an idle
server bakes back to back.

### Departures from the design above

- **No adapter-id table.** Rows of a pass that run the same adapter get one launch
  of `amqe_lora_add`; which rows run which adapter is frozen into a captured pass and
  `SetLora` drops the graphs. With one adapter per prefix that is one launch a site.
- **KV state is per adapter.** A kept sequence is reused only by a request that runs
  the same adapter, and an adapted sequence is never paged to disk or published as a
  shared prefix: its state is not the weights' alone.
- **GPU training without the autograd context.** The device engine runs the forward
  pass with the LoRA beside its weights and keeps the completion's rows on the device;
  the head (read as stored, multiplied at f32), the cross-entropy, the backward pass
  through the head and the final norm or multi-stream read, and each site's dA and dB
  follow on the same stream (`GpuEngine.LoraGrad.cs`, `amql_lora_train.cu`). The same
  formulas as the host's `HeadLossGrad`/`LoraGrads` (exact for the last layer, the
  direct-residual approximation below it), which stay the reference the device is
  tested against. A pass returns each row's loss and argmax; the gradients are read
  once a step and Adam runs on the host. Device mode opens no managed runtime.
- **Evaluation from the training pass.** A greedy decode reproduces the completion
  exactly when every teacher-forced row's argmax is its target, so exactness and the
  first wrong token come from the pass that gives the loss; only a miss the report
  keeps is decoded (`LoraTrainOptions.DecodeMisses`), and under the target loss an
  evaluation comes at most every `TargetEvalGap` steps.
- **Training on a serving engine.** `LoraTrainer.Train(LoraEngineLease, ...)` trains on
  an engine its owner keeps serving from: the LoRA is loaded under a private name on
  a sequence of the trainer's own, every piece of device work is one call of the
  lease's `Turn`, and both are freed at the end, cancelled or not.
- **No zero-copy load, no JIT reveal, no cluster seam** (see the phases table).
- Superseded adapters stay on the device until the model is unloaded (at most 64
  loads a model load).

### Measured (Qwen4-35B-A3B-nvfp4-gptq, RTX 5090)

A made-up depot assistant: one system prompt, eight tools with full schemas, 1,909
prompt tokens. 400 recorded requests, five tools promoted, rank 8 on the last four
layers, 80 steps over 231 examples, 63 held out.

Seam on the tiny fixtures (`RowLoraSeamTests`): against the same update merged at
f32, logits agree to 5.7e-6 where the update moves them by 0.5 to 7; a row in a mixed
batch of 8 is bit-identical to the same adapter alone, and a row with no adapter to
an engine with none loaded.

Bake gate, held out, greedy decode without the grammar (before = shrunk prompt
alone, after = with the adapter):

| group | n | valid call | same scenario | exact arguments |
|---|---|---|---|---|
| head | 58 | 60% -> 98% | 38% -> 93% | 36% -> 93% |
| tail | 5 | 100% -> 100% | 100% -> 100% | 100% -> 100% |

Served, 96 fresh requests (temperature 0, thinking off), each condition at 1, 4 and
8 requests at a time:

| prompt | prompt tokens | exact calls of 96 (1 / 4 / 8) | requests a second (1 / 4 / 8) |
|---|---|---|---|
| full | 1,909 | 92 / 91 / 93 | 2.09 / 3.72 / 3.92 |
| shrunk by the client, no adapter | 967 | 5 / 5 / 5 | 3.16 / 5.34 / 5.74 |
| shrunk by the server, adapter | 967 | 87 / 89 / 89 | 2.62 / 4.83 / 5.10 |

So each adapted request holds 939 fewer tokens of context (49%), which is KV memory
saved once per request in flight, and the server answers 26 to 30% more requests a
second. With the prefix already cached the saving is not in prefill (all but 34 to 110
prompt tokens were reused in every condition) but in decoding over a shorter context.

What it costs and what is not shown:

- **Accuracy is a little lower, not equal.** The adapted misses are mostly
  `reschedule_delivery` requests answered with another tool (4 to 6 of 27); the full
  prompt gets 26 of 27 right. The gate passed at 93% and the served rate is 91 to 93%.
- **The first bake took 2 h 7 min** offline, with the backward pass on the host and
  an evaluation at every step late in the run. See the timings below.
- **The tail is 5 held-out requests**: enough to catch a collapse, not a small
  regression.
- **The gradient check on the real model is loose** (last layer 0.72 and 1.37 where
  1.0 is expected, at a loss of 0.06). On the tiny fixtures the device forward pass
  gives 1.0000 on the last layer in every precision tried, and its losses and
  gradients match the managed trainer's (to 2e-6 at f32, to 2e-2 with BF16 prompt
  activations; `LoraTrainerDeviceTests`). The likely cause on the large model is the
  finite difference itself, taken through a head held at FP16; emulating that on the
  fixtures gives ratios as loose. That explanation has not been confirmed on the
  35B model. Below the last layer an NVFP4 KV cache makes the check too noisy to
  read, and the gradient there is the direct-residual approximation in both modes.
- One workload, one model, one seed of requests; no multi-turn conversations, no
  thinking, no streaming. Other adapters (the entail ones) were loaded throughout.
- The hold-out also picks the step that is kept, so it is not fully independent of
  training; the served measurement above is.

### Bake time, and baking while serving (same model, same 400 candidates)

| | offline, host backward | in the server, device backward | + prefix read once, early stop |
|---|---|---|---|
| load the model | ~2.5 min | none | none |
| training | ~48 min (80 steps, 26 s a step, with gradient checks) | 4 min 43 s (80 steps, 3.5 s) | 1 min 38 s (70 steps, 1.4 s) |
| evaluation | ~77 min (65 points) | 1 min 50 s (5 points) | 43 s (7 points, held-out only) |
| restart to serve | ~50 s | none | none |
| total | 2 h 7 min | 6 min 33 s | 2 min 22 s |

Keeping the output of the layers below the lowest LoRA layer for the run (36 of 40
here) made the same bake 1 min 22 s: training 50 s (a step 1.41 s -> 0.62 s once an
example's rows are kept), evaluation 31 s, with the same losses, stop and gate. It
kept 894 MiB (511 on the device, the rest in host memory); device memory peaked at
30.8 of 32.6 GB with requests running. The estimate had been ten times less forward
work; the step is 2.3 times faster because the loss and backward work remain.

The last column is an idle server; the middle one had requests running for half of
it. The last bake stopped itself at step 70 of up to 120, when the held-out head
passed the gate by the margin (95% right scenario, tail 5 of 5). Activated by the
API call and served without a restart: 96 of 96 right tool and 90 to 92 of 96 exact
at 1, 4 and 8 requests at a time (full prompt: 91 to 93), 967 prompt tokens.

Requests on another prefix during a bake, one at a time, temperature 0: 144 of 144
identical to idle in this run and 192 of 192 in six earlier ones, with the server's
device calls (drafter passes, verifies, captured graphs) the same call for call. An
earlier run of 48 had two differing answers; it did not reproduce and its cause is
not known. Two at a time, a near-tie request can differ between two idle runs too,
which is batch composition and not the bake. Throughput during a bake at the default
share: 2.29 -> 1.84 requests a second one at a time, 3.50 -> 3.21 two at a time; the
bake then takes about twice as long.

Auto mode on this model, candidates in memory: 750 requests at four at a time, the
server started a bake by itself at 200 held candidates, passed the gate (held-out
head 37% -> 95% exact, tail 3 of 3) and served the version with no call from outside;
the store then held the registry, one counts file and the adapter, and none of them
contains a tool name or request text. That bake took 6 min 50 s: it ran beside the
requests, and the server's default batch is every example a step where the runs above
used 24. Served afterwards: 96 of 96 adapted, 93 right tool, 82 exact, against 90 to
92 exact for the version baked from 400 candidates, so 200 is a low trigger for this
workload.

Not done or not shown: examples are one a pass; with a quantised KV cache and a
recurrent mixer the pass after a reused prefix differs measurably from the whole pass
on the tiny fixture (loss 3e-2), as serving's own reuse does; peers were tested as
three servers in one process on the tiny fixture, not across machines; a real attached
drafter with the kept lower layers is untested.

One-shot solve, an experiment that is off (`--solve layers|local` on the offline bake,
`LoraTrainOptions.Solve`, `LoraTrainer.Solve.cs`): each LoRA layer solved in closed form
as reduced-rank ridge regression of the student's residual onto the full-prompt
model's, then truncated to the rank. It recovers a known low-rank update on a
synthetic teacher to rounding, and does not help the bake. On this model with no
gradient steps the head reaches 57% right scenario (38% with no adapter, the gate
needs 90%; 67% at rank 64); as a start it stops at step 50, not 70, but the solve
takes 61 s, so training is 159 s against 104 s and ends at 93% against 95%. The best
linear update removes 13 to 20% of the gap at full rank and rank 8 keeps 19 to 47% of
that. Each variant ran once; matching logits, not residuals, was not built.

Next stage, not started: training that changes any weight or embedding, from an empty
model too, in the serving process on the loaded weights. Today that is `amql-cli
train` in its own process with its own copy. Sharing the engine needs the trained
tensors kept beside the served ones until an explicit switch, as ready and activate do
for an adapter; the kept lower layers do not apply once a lower weight can change, and
the trainer already refuses them then.

### Bakes from samples (2026-12-29)

The auto bake above never ran on the DGX nodes. With candidates held in memory (the privacy rule), each is kept for
30 minutes and a prefix's for 10 after its last request, and a bake needed 200 held at once. On DGX-01 the busiest
prefix had about 600 sightings over three days. Across every prefix there were about 80 an hour.

Now the trigger is the count kept on disk. When a prefix's sightings reach `--dynamic-bake-after` and it comes
again, the server bakes it from samples of that one prompt (`DynamicAdapterHost.Sample.cs`).

**What it bakes: the whole prompt.** The first version of this (af936d3b) baked the tools the traffic called, as
the bakes above do, and wrote user messages from the client's prompt. That missed the point. The prefix is the
static part of every request on it: the system prompt and the tool list. A version baked from samples carries all
of it. A request whose prefix has such a version is rendered with its leading system message left out and no tools
at all (`DynamicTurn.Render`), so its prompt is the conversation alone. The call grammar, the call parser and the
agent rules still use the full tools. The version is marked by the reserved name `*prefix*`
(`BakedTools.WholePrefix`) in its baked tools, kept by name or as its hash like any tool, so the registry, the
status and the peers carry it unchanged. An active whole version counts as up to date for any of its tools, so a
bake from held candidates never replaces it with a tool-only one.

**Where the user turns come from: never from a client.** The user turn is not what the adapter learns, so no
client's turn is used:
1. **Opening turns** of a public post-training set: the first user message of each record, from the model's
   example source (`"dynamic_examples"` per model, `--dynamic-examples`; default
   `hf://datasets/allenai/tulu-3-sft-mixture`). A source is a Hugging Face dataset or a local file or folder (Parquet,
   JSONL, JSON, CSV), streamed: `DynamicExampleTurns` reads 20,000 records in stretches of 2,000 from random places
   (Parquet skips to them by row group) and keeps a pool of 4,000 in memory for the process; each bake draws 64.
   20,000 Tulu 3 records read in 1.7 s from the NAS and 6,000 in 1.9 s from the Hub.
2. **Tool requests** the model writes for each of the prefix's tools (12 each, the most called first), and 16
   messages for this assistant that need no tool. The writer is shown the system prompt. A prefix with more than 48
   tools, or a tool named like a reserved mark, is not baked.

A named example source that cannot be read, or gives no turn, bakes nothing (tried again an hour later): without the
general turns nothing would show what the system prompt does for them.

**Who answers: the model, with the full prompt.** Each turn is sent with the exact system prompt and tools to the
server's own chat route, so it is rendered, generated, parsed and checked as a client's request is. A per-process
secret in the body sends the reply to the bake's sink instead of the store; such a request is not counted, adapted
or handed to a peer. The adapter is trained on the model's own replies with the full prompt, from the same turn
with no system prompt and no tools: it learns what the prompt did and nothing else, so the model's behaviour is
what it keeps.

**The gate.** Every tool leaves the prompt, so each must be called at least twice in the samples, or nothing is
baked. Held out, a fifth of each tool's single calls and of the rest. The head is every single call of one of the
prefix's tools: valid and the same tool and argument shape at least 90%. The tail is every other reply: the same
scenario at least 90% (a plain reply must stay a plain reply). The call checks cannot see what a plain reply says,
so the samples are answered greedily and the held-out plain replies are compared token by token, teacher-forced: at
least half must give the first 32 tokens as the full prompt did, and no fewer than without the adapter (on the tiny
model's scripted test, 0% before, 100% after). Both thresholds are first guesses, not measured on a real model.

**Later turns, to the depth trained.** After the opening turns are answered, up to 96 of the conversations are
taken a turn further in each of three more rounds, as an agent loop goes on: a reply with calls gets a result for
each call, written by the model from the tool's definition and the arguments (about one in eight an error or nothing
found), and a plain reply gets the user's next message, also written by the model. The model answers again with the
full prompt. Half of each round's continuations are replies with calls and half plain replies; only replies whose
calls fit their tools go on. Each depth (assistant turns before the reply) is its own group in the split, so it is
held out too. A version serves a depth only when that depth and every one below it has at least 8 training examples
and passes the gate on its own held-out cases. The pooled rates are mostly first turns. The result is
`info.max_turns`, with each depth's rates in `info.later`. A request deeper than that, or of a shape never trained, is
served in full and counted as `whole_too_deep`. Untrained shapes are a second system message, two user messages in
a row, a tool result with no assistant turn before it, and an assistant message last. A version from before this has
no `max_turns` and serves first turns only.

**Capacity.** A whole bake trains the top 4 layers at rank 16 (scale 2) for up to 200 steps at 2e-3. A tools bake
uses rank 8 for up to 120 steps. More layers do not help with this trainer. Below the top layer its gradient is the
direct residual path only (`GpuEngine.LoraGrad.cs`), and a gradient check on Qwen3.5-4B put it at the true value on
the top layer, 1.3× at the next, 1.6× at layer 24, 2.8× at 16, 8× at 8 and the wrong sign at 2. A bake over all 32
layers at 3e-4 climbed from loss 0.60 to 3.3.

**Trial (Qwen3.5-4B NVFP4, RTX 5090, 2026-12-29).** The workload is a boatyard assistant: a 2,868-character system
prompt and 8 tools, 1,949 prompt tokens in all. The trigger came after three requests. The samples came from Tulu 3
on the NAS: 640 answered with the full prompt, 638 kept, 503 trained on, 135 held out. That took about 6 minutes.
Training took 513 s. Held out, with the system prompt and tools removed, before (no adapter) → after (adapter):

| | valid | same scenario |
|---|---|---|
| head (single calls) | 0% → 67% | 0% → 56% |
| tail (everything else) | 100% → ~88% | 100% → 86% |
| plain text, first 32 tokens | 1% → 2% | |

The gate rejected it, and nothing was served. Earlier runs, each once: the top 4 layers at rank 8 on 320 samples
reached head valid 37%, head same scenario 19% and tail 71%. All layers diverged. The full-prompt model on its own
got 29 of 30 on a hand-written held-out set (16 first-turn calls, 8 plain answers with facts, 6 later turns).

**What it would save.** Same server, warm cache, prompt with and without the static part, median of 7:

| static prompt | time to first token | decode |
|---|---|---|
| 1,948 tokens | 27 ms → 57 ms (noise: both read ~30 new tokens) | 317 → 336 tok/s |
| 76,330 tokens | 1,139 ms → under 0.1 s | 66 → 236 tok/s |

With the prefix cache warm, a ~2K static prompt costs almost nothing, so an adapter for it gains about 6% in decode.
At tens of thousands of tokens it is worth 3.6× in decode, plus the prompt time of every cache miss.

**What would make it pass.** Exact gradients through the layers above each LoRA, so every layer can carry part of
the prompt. Context distillation in the literature trains every layer. That means backpropagation through attention,
the recurrent mixer and the experts. `Amql.Train` has an autograd tape and frozen parameters, but no LoRA. Matching
the teacher's logits instead of its greedy text (a soft target) would give each sample more signal; the loss is on
the device (`amql_lora_train.cu`). Both are training-system work, not started.

**No client turns at all.** In auto mode the old bake from held candidates is off, since it trains on clients'
turns. A version that bakes tools never replaces a whole one that became active while it trained (unless forced).

Tested with the tiny model (`A_prefix_seen_often_enough_is_baked_from_samples_of_its_prompt_and_the_samples_count_no_sighting`,
`A_version_of_the_whole_prefix_serves_its_requests_with_neither_the_system_prompt_nor_the_tools`,
`A_bake_of_the_whole_prefix_trains_on_prompts_with_neither_the_system_prompt_nor_the_tools`): the trigger, opening
turns from a file, written requests per tool, answers through the route, nothing counted, held or written; a whole
version served with the prompt of a request with no system message and no tools, and its LoRA running. The tiny
model calls no tool, so nothing was trained there. Not yet run on Qwen4: on the 5090 a 35B bake peaked at 30.8 GB,
and other programs held 7.3 GB, so the run waits for a card with the room.

Reviewed independently (Fable 5.2). Fixed from it: tools past the cap were removed from the prompt untrained; plain
replies were unmeasured; later turns were served by an adapter trained on first turns; held-candidate bakes on client
turns still ran; the Parquet probe read a whole row group for its row count; an unreadable source still baked.
Left: early stop never fires for a whole bake (it runs every step).

Later turns, reviewed independently (Fable 5.2). Fixed from it:
- `max_turns` counted candidates that never became examples.
- Calls crowded plain follow-ups out of the continuations.
- Later turns were not gated on their own.
- The count of assistant turns let untrained shapes through.
- A reply the sink skipped could become history.
- A reply with an id or name that was not text threw.

Left: a whole bake replaces a caller's rank, alpha, steps and rate with its own (layers still win).


## Reproducing the groundwork

The mechanics build on shipped commands: `amql-cli lora-train` (anchors, `--over`,
`--layers --rank --steps`), `entail adapter` / `entail bench --watch`, the server
adapter routes (`PUT`/`DELETE …/adapters`, adapter runs, fold), and `swe-bench
improve` (the primitive promotion loop). The device seam and GPU training extend
`GpuEngine` / `amql_engine.cu` / `amql_moe.cu` and reuse `amql_train.cu`; the
zero-copy load extends `SafetensorsFile` and the `Amql.Cluster` storage engine.