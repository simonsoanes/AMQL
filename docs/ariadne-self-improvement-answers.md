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

**When `lora_fixed` is null.** `LoraChangeRefusal` = "only a chat model…" if no generator, else
`WeightSwapRefusal` (`ModelHost.Adapters.cs:106`). `WeightSwapRefusal` = "it runs across nodes" if distributed,
else "only a model served by the batch scheduler…" if no batch, else `batch.WeightSwapRefusal`
(`ModelHost.cs:435-438`) = `_engine.WeightRefreshRefusal` (`ModelHost.cs:2471`). That is null only when the
engine is not a distributed shard, not disposed, and has recorded weight buffers (`GpuEngine.Refresh.cs:45-49`).
So `lora_fixed` is null for a **non-distributed, batched, CUDA chat model** — the engine *can* swap weights in
place. Whether a *particular* LoRA goes in then depends on its target tensors' stored format (below). (read)

**Which stored formats can take a hot merge: BF16 only.** A keep-precision patch on a **BF16-stored** tensor
stays BF16 on the device, rounded after the delta is added, so the layout never changes: `PatchKeepsBf16`
requires `DtypeOf == BF16` and `KeepStoredPrecision` (`WeightLoader.cs:1323-1328`), and `Compose` sets
`keepStoredPrecision: true` (`LoraAdapter.cs:150`). A patched **FP4/MXFP8** tensor cannot stay in its packed
form: `StoredFp4`/`StoredRawFp4` return null when a patch covers the tensor (`WeightLoader.cs:1399-1402`,
`1429-1432`), so `GpuEngine.Fp4Of` falls through to `DeviceSource`, which (not BF16) returns f32 and the engine
uploads an F32 buffer (`GpuEngine.cs:4507-4511`). That buffer is a different size from the NVFP4 packs, so the
staged swap's `CheckLayout` throws `WeightLayoutException` (`GpuEngine.Refresh.cs:104-118`), which the adapters
route turns into **409 `adapters_fixed`** ("load the model with it instead"). The docs state the same rule
(`docs/server.md`, "Adapters at run time", LoRA paragraph: "A weight stored as BF16 keeps BF16 … a LoRA on a
weight the device would then have to hold differently is refused with 409 `adapters_fixed`"). (read)

**What `lora-train` targets.** The **dense FFN down-projection** of a layer whose FFN reaches the residual
without a post-FFN norm: `IsEligible(layer) = layer.Ffn?.Dense is not null && layer.PostFfnNorm is null`
(`PredicateBaker.cs:243-244`); the trainer takes `plan.Layers[l].Ffn!.Dense!.Down`, shaped `Hidden × Inter`
(`LoraTrainer.cs:13`, `156`, `162-171`), default the last layer. It refuses a layer with no such dense FFN
(`LoraTrainer.cs:156`). (read)

**Are those tensors mergeable for this model? Not as stored, and possibly not targetable at all.** The model is
"NVFP4-GPTQ routed experts **and dense projections**, BF16 PLE n-gram tables, embedding and head"
(`docs/nvfp4-moe-perf.md:4-5`); 40 layers, hidden 2048, 256 experts top-8, `moe_intermediate_size` 512, shared
expert 512 (`docs/nvfp4-moe-perf.md:34-39`). So a down-projection that *is* targetable would be FP4-stored →
cannot take a hot merge (above). Whether the layers even expose an eligible **dense** FFN is not settled by what
I read: the shared expert is described apart from a dense FFN ("no dense FFN beside the experts",
`docs/nvfp4-moe-perf.md:459`), and there is no container index on disk here to inspect. **To settle it:** read
the container's `index.json` / `system_graph.json` (which tensors are `Dtype.BF16` vs `FP4`, and whether a
`Dense` FFN op exists per layer), or run `amql-cli lora-train --layers …` against it — it names the ineligible
layer (`LoraTrainer.cs:156`). I did not load weights or run it. (read; gap named)

**The two ways out, compared.**
- *Store those tensors as BF16.* Then `PatchKeepsBf16` keeps the BF16 device layout and the hot merge works with
  no engine change. Code cost: a container re-encode that keeps the chosen down-projections BF16 (the GPTQ
  import already keeps embedding/head BF16, so the mechanism exists). Memory cost: BF16 is 2 B/element vs
  NVFP4's 0.5625 B/element (`docs/nvfp4-moe-perf.md:24`, `WeightLoader.cs:725`) — ≈3.6× the device bytes for
  those tensors (e.g. a 2048×512 down-proj: 2 MiB BF16 vs ≈0.56 MiB NVFP4). (read; arithmetic shown)
- *A served low-rank side path* (as `GenericRuntime.FfnAdapter` in training): the LoRA runs as its own f32
  low-rank product `scale·B·(A·act)` beside the frozen base weights, no merge, so no stored-format constraint
  (`LoraTrainer.cs:185-186`, `LoraPath` at `651`). Training uses it on the **managed** path because "the device
  engine has no seams to add a LoRA through" (`AllowGpuEngine = false`, `LoraTrainer.cs:176-179`). Code cost:
  add that seam to the serving device engine (a per-layer low-rank branch in the captured step) — substantially
  more than re-encoding. Memory cost: only the A/B factors plus per-token low-rank compute, no full `rows×cols`
  delta tensor and no BF16 upgrade of the base. (read)

### Q2. A model spread across nodes takes no LoRA — is the production model one?

**Where the refusal is.** At load: `ModelHost.Load` throws "LoRA adapters are not added to a model that runs
across nodes" when `distributed && loras.Count > 0` (`ModelHost.cs:142-145`). While serving:
`WeightSwapRefusal` = "it runs across nodes" when `Distributed` (`ModelHost.cs:436`), and the engine's
`WeightRefreshRefusal` = "a node of a distributed model (its slices are the cluster's)" when `_shard is not null`
(`GpuEngine.Refresh.cs:46`). So `lora_fixed` is non-null for any distributed model. (read)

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
weight patches, so the distributed weight-swap refusal does not touch them. (read)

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
