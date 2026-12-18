# Dynamic Prefix Learning Adapters (DPLA)

Status: **design / proposed** (2026-12-18). Nothing here is built yet; the phases
table marks what exists today and what each phase adds. Target model:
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
| 1 | Per-row additive seam, **managed path** (extend `FfnAdapter` per-row) + parity tests vs compose-merge | proposed |
| 2 | **Device** seam (`amqe_lora_add` row-indexed) + resident factor cache + per-pass adapter-id table; parity vs managed | proposed |
| 3 | Zero-copy factor load (`SafetensorsFile` span API + storage-engine/GDS upload); mmap for host reads | proposed |
| 4 | **GPU training** seam (device-resident captures + reuse `amqt_*` kernels + context bridge); grad-check + exact-decode parity; measure speedup | proposed |
| 5 | Scenario registry + tracking + simple frequency promotion + independent tail eval + rollback | proposed |
| 6 | Per-request selection API + JIT reveal + prefix shrink | proposed |
| 7 | Cluster/TP per-sequence seam (per-node adapter tables, coordinator adapter-id broadcast) | proposed |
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
  canonicalization fuzz (formatting variants hit, arg-value variants miss).
- **End-to-end (phase 6):** a static-toolset deployment shrinks its context prefix
  as the head is baked, with no tail regression and no client schema round-trip;
  measure decode tok/s and KV memory before/after.

## Reproducing the groundwork

The mechanics build on shipped commands: `amql-cli lora-train` (anchors, `--over`,
`--layers --rank --steps`), `entail adapter` / `entail bench --watch`, the server
adapter routes (`PUT`/`DELETE …/adapters`, adapter runs, fold), and `swe-bench
improve` (the primitive promotion loop). The device seam and GPU training extend
`GpuEngine` / `amql_engine.cu` / `amql_moe.cu` and reuse `amql_train.cu`; the
zero-copy load extends `SafetensorsFile` and the `Amql.Cluster` storage engine.