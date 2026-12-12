# Answers for Ariadne's model self-improvement (S6 and the four questions)

Companion to `docs/ariadne-self-improvement.md`. Everything here was checked by **reading** the source and docs
in this worktree (no model loaded, no GPU run, no measurement taken); where a number is a measurement it is
cited to the doc that records it, not re-measured. Line numbers are against the working tree at the time of
writing. **No container index is present on disk in this worktree** (`containers/**` and `**/index.json` match
nothing), so claims about a specific container's stored formats rest on the container-writing code and the
model docs, and the gaps are named as experiments rather than guessed.

## Part 1 — S6: a shadow model for testing

### A second id of the same container: device memory, and whether weights can be shared

**A second id is a full, independent load.** `PUT /v1/models/{id}` takes `path`, `adapters`, `adapters_exact`,
`loras` and `"load": true` (`ConfiguredModel`, `src/Amql.Server/ServerConfig.cs:10-35`; parsed at
`ServerConfig.cs:324-351`). Loading it calls `ModelHost.Load` → `LoadEngines`, which opens **its own**
`Vindex3Container.Open(path)` (`ModelHost.cs:221`), its own `OperandStore` and `Planner.Plan`
(`ModelHost.cs:313`), its own `DecodeSession`/`TextGenerator` (`ModelHost.cs:386-388`) and its own `ModelHost`
(`ModelHost.cs:408`). Nothing is keyed by container path for reuse across ids. (read)

**The serving GPU engine allocates its own device weight buffers per engine.** Every weight reaches the device
through `GpuEngine.Upload`/`UploadFloats` → `Alloc` → `amqe_upload(_engine, …)` (`GpuEngine.cs:4649-4675`,
`Alloc` at `4677+`), recorded in that engine's `_weightAllocations` list (`GpuEngine.Refresh.cs:38`, summed by
`WeightBytes` at `41-42`). The staged weight swap copies device-to-device between **two engines' own buffers**
and checks them buffer-by-buffer (`GpuEngine.Refresh.cs:104-130`), which only works because each engine owns its
pointers. So two ids of one container hold two full copies of the device weights, plus two sets of KV cache,
scratch and captured graphs. (read)

**There is a name-keyed device cache, but not on the serving path.** `CudaShim._deviceWeights` is a
process-global static dictionary keyed by `(objectId, tensorName)` (`CudaShim.cs:207`, `TryGetDeviceWeight` at
`223`, `UploadWeightF16`/`UploadRawF16` at `241`/`293`). It is used by the **managed/lean** `WeightLoader` path
(`MatrixOnDemandBf16`, `WeightLoader.cs:269-285`), not by the batched serving `GpuEngine` (which uses its own
`Upload`). A patched tensor gets a distinct key tagged by the patch's process-unique id so it is never shared
with an unpatched reader (`WeightPatch.cs:46-49`, `PatchedDeviceKey` at `WeightLoader.cs:1246-1249`). So even
where a cache exists, equal-LoRA sharing across ids is not what the serving engine does. (read)

**Device memory a second id needs ≈ the first id's whole footprint again.** For the target model the docs
estimate experts ≈18 GB FP4 + dense FP4 ≈0.8 GB + embedding/head BF16 ≈2 GB + scratch 0.3–1.2 GB
(`docs/nvfp4-moe-perf.md:43-44`, an estimate, not a measurement). A measured per-model example: a distributed
Qwen 3.5 4B left an RTX 5090 at 7,002–7,004 MiB unloaded and 16,016 MiB loaded, four times
(`docs/server.md:262-264`, measured; ≈9 GB per model incl. weights, KV and scratch). A second id of the same
container costs roughly that again, since nothing is shared. `--gpu-memory` sets the weight budget
(`ComputeBudget.GpuMemoryBytes`, `src/Amql.Server/Program.cs:134`); it budgets the lean working set, it does not
deduplicate across engines. (`ServerMemory.cs` is unrelated to weight memory — it is the `--memory-pack` λ-prior
store, `ServerMemory.cs:8-13`.) (read; the 4B figure is a doc measurement)

**Sharing is not possible today; what it would take.** To let two ids with equal LoRA sets share read-only
weight memory you would need: a process-global pool of device weight buffers keyed by container identity **and**
LoRA-set fingerprint (the S2 fingerprint is exactly this key), ref-counted across engines; engines that
*reference* shared pointers instead of `Alloc`-ing their own; and copy-on-write — before a LoRA swap on one id,
that id must take a private copy of every buffer it will change, because the staged swap's `CheckLayout` /
`ApplyWeights` assume per-engine ownership and overwrite in place (`GpuEngine.Refresh.cs:104-130`). KV cache,
scratch and captured graphs stay per-engine (they are per-sequence state, not weights). **Entail differences
cost nothing** to share: Entail adapters run on the host beside the model, over its tokens and logits, and are
not weight patches (`docs/server.md:375-378`; loaded at `ModelHost.cs:375-381`), so two ids differing only in
Entail adapters could share all device weights. None of this is built; it is outlined, not implemented. (read)

### `POST /v1/models/{id}/unload` freeing it fully

**What the code releases.** `ModelHost.Dispose` (`ModelHost.cs:488-538`) frees, each part even if an earlier one
fails: the n-gram library (`NGram`), the generator (its session and device engine — weights, KV cache, graphs),
the embedder, the decision engine, the Entail adapters (`live.Clear()` or each fixed adapter), the operand store
(`_store`), the container (`_container`), every staged weight container/store from past updates (`_swapped`,
`ModelHost.cs:524-528`), and the device gate. The KV page store and prefix store go with the generator's batch
scheduler; kept prompt state is written to disk first. The drafter and vision tower are part of the engine's
weights/state and go with it. (read)

**What the docs record as measured.** "The batch thread is stopped first … then the generator's session and its
device engine (weights, KV cache, graphs), the embedder's session, the adapters, the KV page store (kept state is
written to disk first …), the operand store and the container" (`docs/server.md:257-259`). Measured: the
distributed Qwen 3.5 4B unloaded/loaded four times returned the card to 7,002–7,004 MiB each unload
(`docs/server.md:262-264`). (doc measurement)

**What is not released / caveats.** The model stays *listed* (its `Spec`); unload is not `DELETE`
(`docs/server.md:253-254`). If the batch thread does not stop within 10 s its engine is **left allocated** and
logged, because freeing it under a running step would crash (`docs/server.md:259-261`). The managed-path
name-keyed device cache (`CudaShim._deviceWeights`) is process-global and cleared only at CudaShim teardown
(`CudaShim.cs:185-189`), not per unload — but the batched serving engine does not use it, so it does not hold a
served model's weights. A part that fails to free (e.g. an engine whose cluster ended) no longer keeps the rest:
the container and store are freed anyway (`docs/server.md:264-265`, `ModelHost.cs:494-535`). (read)

## Part 2 — the four questions

### Q1. Does `Qwen4-35B-A3B-nvfp4-gptq` take a hot LoRA?

(Updated 2026-12-12: S10 is built. The paragraphs below were re-checked against the shipped code; the original
reading predates `CanMergeLive`, `SiteOf`'s shared-expert site and the up-front `lora_target_format` refusal.)

**When `lora_fixed` is null.** `LoraChangeRefusal` = "only a chat model…" if no generator, else
`WeightSwapRefusal` (`ModelHost.Adapters.cs:106`). `WeightSwapRefusal` = "it runs across nodes" if distributed,
else "only a model served by the batch scheduler…" if no batch, else `batch.WeightSwapRefusal`
(`ModelHost.cs:435-438`) = `_engine.WeightRefreshRefusal` (`ModelHost.cs:2471`). That is null only when the
engine is not a distributed shard, not disposed, and has recorded weight buffers (`GpuEngine.Refresh.cs:45-49`).
So `lora_fixed` is null for a **non-distributed, batched, CUDA chat model** — the engine *can* swap weights in
place. Whether a *particular* LoRA goes in then depends on its target tensors' stored format (below). (read)

**Which stored formats can take a hot merge: plainly stored BF16 or F32.** One place decides, for the add
path, a load, a weight swap and a fold alike: `WeightLoader.CanMergeLive` (`WeightLoader.Merged.cs`) accepts a
2-D matrix stored plainly (no block scales) as BF16 or F32, and refuses anything else naming the tensor and
its stored format. A keep-precision patch on a **BF16-stored** tensor stays BF16 on the device, rounded after
the delta is added, so the layout never changes: `PatchKeepsBf16` requires `DtypeOf == BF16` and
`KeepStoredPrecision` (`WeightLoader.cs:1326-1328`), and `Compose` sets `keepStoredPrecision: true`
(`LoraAdapter.cs`, `Compose`). An **F32-stored** matrix is held f32 with the delta added, also keeping its
form. A quantised target is refused **up front, before any weights are built**: `AddLora` calls
`lora.ValidateLiveMerge(store)` (`ModelHost.Adapters.cs:172`), which throws `LoraMergeException`
(`LoraAdapter.cs:141-149`), and the adapters route turns that into **409 `lora_target_format`**
(`AdapterRoutes.cs:88-91`). The older mid-swap refusal still exists for other layout changes: a patched
FP4/MXFP8 tensor cannot stay packed (`StoredFp4`/`StoredRawFp4` return null under a patch), the engine would
upload an F32 buffer of a different size, and the staged swap's `CheckLayout` throws `WeightLayoutException`
(`GpuEngine.Refresh.cs`), which the route turns into 409 `adapters_fixed` — but a quantised LoRA target no
longer reaches that path. A fold applies the same rule through `CanMergeLive` and refuses with 400
`fold_refused` (`ContainerFold.cs`, `Merged`). (read; updated for S10)

**What `lora-train` targets.** The down-projection a LoRA can sit on in a layer, decided by
`LoraTrainer.SiteOf` (`LoraTrainer.Sites.cs`): either a **dense FFN** reaching the residual without a post-FFN
norm (`PredicateBaker.IsEligible`, as before), **or a routed FFN's shared expert**, whose output (times its
gate, when it has one) is added to the routed experts' sum and the total to the residual — directly, or
through a multi-stream residual's write gates. Anything else between the down-projection and the residual is
refused by name: no FFN, a post-FFN norm, routed experts with no shared expert, a hybrid dense FFN beside the
experts, experts on another node, a scaled or attention-joined output. The trainer takes the site's `Down`,
shaped `Hidden × Inter`, default the last layer; the backward pass follows the shared-expert gate and the
write gates (`LoraTrainer.Sites.cs`, `OutputGrad`). (read; updated for S10)

**Are those tensors mergeable for this model? The shared expert's down-projection is — that is S10, built.**
The model is "NVFP4-GPTQ routed experts **and dense projections**, BF16 PLE n-gram tables, embedding and head"
(`docs/nvfp4-moe-perf.md:4-5`); 40 layers, hidden 2048, 256 experts top-8, `moe_intermediate_size` 512, shared
expert 512 (`docs/nvfp4-moe-perf.md:34-39`). The routed experts and dense projections are FP4-stored → a LoRA
naming one is refused (409 `lora_target_format`). But `quantise` — which builds the GPTQ 4-bit copy
(`{dir}-nvfp4-gptq`, `Program.cs:3881-3885`) — rounds only the projections in its per-layer set: the dense (or
hybrid dense) FFN, attention, and each routed expert's gate/up/down (`QuantiseContainer.cs`, the `projections`
builder and `Quantisable`); the **shared expert is not in that set**, so it stays as stored — BF16 in the
source container. `SiteOf` targets its down-projection (2,048 × 512, ≈2 MiB BF16 against ≈0.56 MiB at 4 bits),
`CanMergeLive` accepts it, and it goes in and out while the model serves as on any BF16 weight; a change
rewrites only the device buffers it touches (`GpuEngine.Patch.cs`, the answer's `weights.mode = "patched"`).
The docs state the same rule (`docs/server.md`, "LoRAs on a 4-bit container"). **Still a gap:** no container
index is on disk here, so the production container's actual stored dtypes were not read; that check and the
tokens-per-second cost are part of the GPU verification in progress. Not with `--gpu-format nvfp4|mxfp4`,
which rounds BF16 projections at load — the patched shared expert would be rounded too. (read; updated for
S10, gap named)

**The two ways out, compared — the first was chosen (S10).**
- *Hold the targeted tensors as BF16.* **Chosen, and no re-encode was needed:** `quantise` already leaves the
  shared experts as stored, and `SiteOf` targets the shared expert's down-projection. `PatchKeepsBf16` keeps
  the BF16 device layout, so the hot merge works with no engine change, and a LoRA change rewrites only the
  buffers it touches (`GpuEngine.Patch.cs`). Memory cost: BF16 is 2 B/element vs NVFP4's 0.5625 B/element
  (`docs/nvfp4-moe-perf.md:24`) — ≈3.6× the device bytes for a tensor held BF16 rather than 4-bit (a 2048×512
  down-proj: 2 MiB BF16 vs ≈0.56 MiB NVFP4); the shared expert is already stored BF16, so nothing was widened
  for S10. The host holds one f32 delta per updated tensor (Q4). (read; arithmetic shown; updated for S10)
- *A served low-rank side path* (as `GenericRuntime.FfnAdapter` in training): the LoRA runs as its own f32
  low-rank product `scale·B·(A·act)` beside the frozen base weights, no merge, so no stored-format constraint
  (`LoraTrainer.cs`, `OpenSession`/`LoraPath`). Training uses it on the **managed** path because "the device
  engine has no seams to add a LoRA through" (`AllowGpuEngine = false`, `LoraTrainer.cs`, `OpenSession`).
  **Not chosen for serving:** it would mean adding that seam to the serving device engine (a per-layer
  low-rank branch in the captured step) — substantially more than the BF16 path, which needed no engine
  change. Memory cost had it been chosen: only the A/B factors plus per-token low-rank compute, no full
  `rows×cols` delta tensor and no BF16 upgrade of the base. (read; updated for S10)

### Q2. A model spread across nodes takes no LoRA — is the production model one? (it takes them now: S12)

**Superseded by S12 (2026-12-12): a distributed model now takes LoRAs.** At load the coordinator composes them
(`ModelHost.DistributedLoraPatch`, a quantised target refused before the cluster forms) and every node's shard is
built under the patch; while serving, `lora_fixed` is null and a change goes to every node in place, all of them
switching between the same two passes (`GpuEngine.ShardPatch.cs`). A container update of a distributed model
still reloads. What follows was the state when this was first answered: `ModelHost.Load` refused LoRAs on a
distributed model, and `WeightSwapRefusal` ("it runs across nodes") and the engine's `WeightRefreshRefusal` (a
shard) made `lora_fixed` non-null. (tested: see S12)

**Is production distributed? Cannot see production — here is what decides it and what to check.** A model is
distributed iff it has a cluster spec: `ConfiguredModel.Distribution` / `ClusterSpec` (`ServerConfig.cs:24-25`),
set by `"cluster"` in `--config`/`PUT /v1/models/{id}` or by `PUT /v1/models/{id}/cluster`
(`docs/server.md:318`). To check the live model: `GET /v1/models/{id}` (its `distributed` field),
`GET /v1/models/{id}/cluster`, or the manager's instance configuration. I cannot read production from here.
(read; production state not observable)

**Entail adapters run on the coordinator and are unaffected — confirmed.** "A model's Entail adapters run beside
it on the coordinator, over its tokens and logits, as for a local model; nothing of them goes to the nodes. A
distributed model supports them, batched per request as usual" (`docs/server.md:375-378`). They are loaded in
`LoadEngines` regardless of `distributed` (`ModelHost.cs:375-381`), and `EntailChangeRefusal` is null whenever
the generator has a live set (`ModelHost.Adapters.cs:100-104`), which a batched coordinator does. They are not
weight patches, so the distributed weight-swap refusal does not touch them. (read) Since tested (S12): an Entail adapter put into and
taken out of a model spread over two servers changes its replies as on a local server with that adapter, and the
fingerprint changes and returns; with a drafter, not tested.

### Q3. Entail with the drafter — which is current?

**The changelog is current; the doc was stale.** `IEntailAdapter` declares `RewindLimit`, `CanRewind(drafts)`
and `Rewind(tokens)` (`src/Amql.Entail/EntailSparseAdapter.cs:4`, `19-29`); the sparse adapter implements them,
keeping `MaxRewind = 16` positions past the current one in its ring (`EntailSparseAdapter.cs:100`, `106-134`).
The speculative feed reads the token and every draft while the GPU verifies, and rewinds the drafts not kept:
`bool ahead = adapters.All(a => a.CanRewind(rows.Length - 1))` then `adapter.Rewind(rows.Length - kept)`; an
adapter that cannot rewind that far is stepped row by row after the verify (`ModelHost.cs:2855-2918`). The
changelog records it measured: "with a drafter, adapters read the token and its drafts … and take back the drafts
not kept (`IEntailAdapter.Rewind`). Gemma 4 26B with five adapters, one reply: 163–218 to 254–411 tok/s, against
274–433 with none, the same replies" (`CHANGELOG.md:64`). (read; the tok/s is a doc measurement)

`docs/entail-adapter.md:242` said "Not built … an adapter can only `Reset` today" — **stale**. I corrected that
paragraph to describe the built `Rewind`/`CanRewind` path, the 16-position ring, the row-by-row fallback, and the
changelog measurement. (This is the one doc edit made.)

### Q4. Memory: host f32 delta per LoRA'd tensor, and the chain length

**What is held, per tensor.** `LoraAdapter.Compose` allocates **one f32 delta per distinct updated tensor**
(key `objectId/tensorName`): `new float[checked(t.Rows * t.Cols)]` (`LoraAdapter.cs:134-151`, allocation at
`143`), and sums every adapter's `weight·scale·B·A` into it (`AddTo`, `LoraAdapter.cs:13-31`). The deltas live in
a `WeightPatch` (`WeightPatch.cs:36-58`) with `KeepStoredPrecision = true` (`LoraAdapter.cs:150`). So the host
delta is **`Rows × Cols × 4` bytes per distinct tensor**, independent of how many LoRAs target it. The docs say
the same: "Each updated tensor's delta is held in f32 on the host while the LoRA is in (rows × cols × 4 bytes)"
(`docs/server.md`, LoRA paragraph). (read)

**For how long.** The composed patch is held by the weight loader for the life of the loaded weights; it is
rebuilt on every LoRA add/remove (`SwapLoras` → `Compose`, `ModelHost.Adapters.cs:210-225`, `Compose` at `221`)
and freed when the model unloads or no LoRAs remain (`Compose` returns null then, `LoraAdapter.cs:148`). Separately, each loaded
`LoraAdapter` keeps its factors in host memory: `A` is `rank × cols` and `B` is `rows × rank` f32
(`LoraAdapter.cs:8-9`, `96-104`) = **`rank × (rows + cols) × 4` bytes per target per adapter**, held while that
adapter is in `_loras`. (read)

**The chain length (number of LoRAs N).** Because `Compose` sums all LoRAs into one delta per tensor, the delta
memory **does not grow with N** — it is `T × rows × cols × 4` for `T` distinct targeted tensors, whatever N is.
What grows linearly with N is the stored A/B factors: `N × T × rank × (rows + cols) × 4`, plus the rebuild cost
of re-summing on each swap. (read; arithmetic)

**Worked arithmetic** (down-projection `rows = hidden`, `cols = inter`; hidden = 2048 is the model's,
`docs/nvfp4-moe-perf.md:35`; `inter = 512` is used here only as an illustration — the shared-expert intermediate,
`docs/nvfp4-moe-perf.md:38` — not asserted as a dense FFN's size, which needs the container plan):
- delta per tensor = `2048 × 512 × 4` = 4,194,304 B = **4 MiB**; for `T = 4` layers = **16 MiB**, for any N.
- factors per LoRA per tensor (rank 8) = `8 × (2048 + 512) × 4` = 81,920 B = **80 KiB**; `N = 100` over `T = 4`
  = `100 × 4 × 80 KiB` ≈ **31 MiB**.
- A larger tensor matters more than a longer chain: a `2048 × 2048` delta is `2048 × 2048 × 4` = **16 MiB per
  tensor** on its own. So the f32 delta "matters" at large tensor shapes (tens of MiB per tensor), while the
  chain length matters for factor storage and swap-rebuild time, not for the delta. The real targetable shapes
  come from the container plan (no index on disk here to read them). (read; arithmetic shown, illustration labelled)

## Files changed

- `docs/ariadne-self-improvement-answers.md` — this file (new).
- `docs/entail-adapter.md` — corrected the stale "Roll back with speculative decoding. Not built" paragraph
  (Q3) to describe the built `Rewind` path.
- 2026-12-12: Q1 re-checked and updated for the built S10 (`CanMergeLive`, `SiteOf`'s shared-expert site,
  `quantise` leaving shared experts as stored, 409 `lora_target_format`, the patched-buffer swap).
