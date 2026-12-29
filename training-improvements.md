# Hot training improvements

Shared handoff. Numbers follow the original architecture review. Update your own row and append notes with the scope, verification and commit when handing off. Coordinate before editing shared paths. Keep unrelated changes out of each commit.

| # | Work | Owner | Status |
|---|---|---|---|
| 1 | Share immutable frozen weights with inference | Codex | Implemented |
| 2 | Reuse frozen lower layers | Codex | Implemented |
| 3 | Keep patches in native representation | Codex | Implemented for resident NVFP4 matrices |
| 4 | GPU resource governor | Separate agent | Governor, server and trainer side done, merged in 705ce95: pacing between kernels, memory reported and optimiser state to the host under pressure, the trainer on its own lowest-priority stream and serving streams at the highest, training (in-server runs and hot LoRA runs) waiting while any request is open and going on as the last ends, measured (docs/gpu-governor.md). Dynamic bakes keep running beside requests at --dynamic-bake-share (Simon's decision, 2026-12-24: a net benefit long term); priority measured neutral |
| 5 | Publish changed expert blocks | Codex | Implemented |
| 6 | Separate completion from promotion | Codex | Implemented held-out checkpoint selection |
| 7 | Preserve exact training state across runs | Codex | Implemented for hot-run checkpoint continuation |
| 8 | Immutable weight generations | Codex | Implemented for hot promotion, discard and rollback |
| 9 | Share compatible patched frozen weights | Codex | Implemented in 5bf24db |
| 12 | Share physical expert blocks | Codex | Default where supported in c867ccf |
| 10 | Reuse frozen activations by example | Codex | Implemented in 4e5659d |
| 11 | Streamed and packed native patches | Codex | Implemented in 300d964 |
| 14 | Generation-specific KV and prefix storage | Codex | Implemented in 1fa9b04 |
| 15 | Retention guard on promotion | Codex | Default with validation data in b6af7a8 |
| 17 | Asynchronous incremental checkpoints | Codex | Default for resident single-model runs in 7a7efc0 |

## Promotion API

For a loaded model, POST to `/amql/training/runs/{name}` with the usual data and arguments. For example, after uploading training and held-out files, include these fields.

```json
{
  "over": "model-id",
  "apply": "memory",
  "promotion": "validated",
  "min_eval_gain": 0.01
}
```

- `latest` is the existing default. `best` selects the trainer's saved best eligible trained step. Both `best` and `validated` require eval data and an evaluation after step zero. Enable evaluation with a positive `--eval-every`.
- `validated` also requires a finite positive improvement over step zero of at least `min_eval_gain` (absolute score units, default 0). The trainer supplies the metric direction. This uses the training evaluation, with no additional deployed-model or general-capability evaluation.
- On refusal the latest export remains available, the current server weights stay in place and `applied.json` records the reason. On selection the export uses the selected checkpoint. `apply: none` skips publication. Policy and threshold persist on resume. Set the threshold back to 0 when switching away from validated promotion.
- Check the run's `applied` object for the selected step and scores. The latest optimiser checkpoint remains the source for resume.

## Checkpoint continuation

Keep `training-start.safetensors` with the run when it exists. A new hot run saves the composite starting overlay once, including frozen LoRA and prior training changes. Native replacements keep their codes. The checkpoint's `Origin` binds the overlay digest, model weights, container index, graph, component and starting fingerprint. The parameter selection and optimiser remain in the checkpoint. The run records the adapter names, hashes, multipliers and prior run.

Resume restores the overlay before the mutable tensors and optimiser moments. A changed served overlay disables borrowing and promotion. A missing or altered required snapshot, incompatible base, or missing resident optimiser file for a stateful optimiser stops the resume. Older runs without an origin can be upgraded on the original serving fingerprint. Use resume to continue optimiser history. Independent new runs start a new optimiser.

## Work log

- **#10 made exact (2026-12-29).** On the RTX 5090 a frozen layer's output for one sequence changed in its last bits with the batch's row count (cuBLAS picks its kernel by size; F32: a batch of 1 against 2 at seq 16, 2 against 3 at seq 8) and, for some shapes, with the sequence's place in the batch (BF16: place 2 of 4 at seq 30, up to 0.125 at its last tokens), never with the other sequences' values. #10 reused a sequence across both and read a mixed batch's misses as a smaller batch, so a hot run over 3 frozen layers trained a patch 1.1e-3 (of a largest change 0.595) away from the same run without the reuse. Routed experts can also make a sequence's output depend on what it is read beside (each expert runs over the rows the batch sends it). A batch is now put together only when every sequence was kept from one earlier read at its place, i.e. it is that read again; any other batch is read whole. 16 example hits in that run and a patch equal value for value. A batch rearranged, reshaped or re-paired does not reuse, so under shuffling the reuse mostly pays the device-to-host copy of each read for little: worth measuring before keeping it on by default (review finding).

- Four checkpoint writer tests passed in a separate CPU run. Stopped the independent whole Qwen4 35B comparison under concurrent GPU load after 19 of 80 expert stacks spilled to host memory. No conclusion from that run. Repeat on an idle 5090 for independent confirmation of the earlier full-model results below.

- **Release validation on RTX 5090.** 136 focused tests passed, including frozen reuse, native and streamed resume, concurrent serving, retention and rollback, patch swapping, KV paging and prefix storage. The four-layer Qwen4 expert generation check passed against a fresh load with mapping disabled and enabled (12 mapped stacks per engine when enabled). Eight local split-read cases passed. Local split reads exercise sequence reconstruction without measuring inter-node behaviour.

- **Independent RTX 5090 check.** On Qwen3.5 0.8B, layer 23, 16 steps, saves every two, keep one, writer budgets 0/64/64/0 MiB, elapsed from first completed step to finish averaged 2.751 s synchronous and 1.689 s asynchronous (39% shorter for this save-heavy interval). All four runs finished at loss 3.5481 with identical SHA-256 hashes for each final checkpoint file and patch across runs. Normal dense updates reused no blocks. A near-zero learning rate control skipped 73,411,936 bytes per save on steps 6 and 8.
- [DGX inference review](docs/dgx-inference-review.md) covers the two-node limit, pipeline drain, generation and proposed cluster experiments. No cluster access. Earlier static-only notes below describe the implementation stage.

- **Defaults after measurement (2026-12-24, RTX 5090).** #12, #15 and #17 are now on by default.
  - #12: expert stacks are mapped in shared blocks unless `AMQL_EXPERT_VMM=0`. Qwen4 35B, loaded in turn six times each way in one process: prompts 10,025 tok/s both ways, decode 168.3 against 167.4, load 27.3 s against 26.3 s, the same bits. A generation with one expert changed in each of 40 layers needs 647 MiB of its own against 5,847 MiB, which does not fit beside the model on a 32 GB card.
  - Found on the way and fixed: a generation read the n-gram table from the container again and held a second copy, and its unchanged expert stacks went to host memory for want of the device's reserve. The fork above took 35 to 63 s; it takes 0.5 s. A generation now reads its parent's table where the rows are unchanged, and shared stacks stay on the device. The mapping calls bind the device first, so a release from another thread cannot leave blocks held.
  - #17: `AMQL_CHECKPOINT_ASYNC_MB` defaults to 64; `0` is the old path. See `docs/remote-training.md`, "Checkpoint I/O". A killed run's scratch folder is removed by the next run. Not tested: a disk that fails mid-write.
  - #15: a run over a loaded model with a validation corpus is checked at 0.5 nats a token unless the request gives a limit, or null for none. See "Retention check" for the measurements behind the figure.
  - Not measured on a DGX: the mapping on unified memory falls back to ordinary buffers where the driver refuses it.

- #17 **Bounded asynchronous incremental checkpoints**. AMQL_CHECKPOINT_ASYNC_MB=0 disables the writer. Resident single-model snapshots are copied on the training thread and queued to a writer. Skip matching 1 MiB blocks in files recycled from expired checkpoints of this run. Final save and pause wait for completion. Best-only, streamed and distributed saves are unchanged. Verify resume equivalence, write failures, pruning, pause and reusedBytes before relying on it. #15 committed as dd84195. Static review only.

- #15 **Guard against forgetting**. Override max_validation_loss_increase at start with a separate validate corpus. Compare the actual selected checkpoint with step zero overall, per file and per class. Missing or mismatched scores block promotion. The limit is in nats/token. The export remains available. #14 committed as 1fa9b04. Static review only.

- #14 **Generation-aware disk KV and frequent prefixes**. Supersedes #8's disk bypass. Trained stores have fingerprint-specific directories and record keys. Idle swaps drain old writers before reopening, and rollback can reuse saved state. Base folders stay compatible. Budgets are per folder, so retained generations can increase disk usage. #11 committed as 300d964. Static review only.

- #11 **Preserve streamed and packed NVFP4 patches**. Streamed 2D weights read checksummed codes directly. Resident packed 3D experts carry per-expert factors through training origins, managed execution and CUDA visit loads. Scales and globals must match at use. The portable F32 export remains. This does not add streamed training of packed 3D models. #10 committed as 4e5659d. Static review only.

- #10 **Reuse individual frozen examples**. Cache fully padded token sequences by exact content within the run. A mixed batch evaluates only misses and restores the original order. FrozenHits now counts examples. Different padding lengths miss. Compare mixed batches, repeated ids and MoE numerics when permitted. #12 committed as 240d90a. Static review only.

- #12 **Share expert blocks across generations**. Disable before model load with `AMQL_EXPERT_VMM=0` on 64-bit CUDA. Contiguous virtual stacks share untouched 16 MiB allocations. Native code ranges and BF16 expert projections use #5's change analysis. Unsupported allocations use ordinary buffers. A failed fork drains readers. Check driver support, memory peaks, rollback and unload before enabling broadly. #9 committed as 5bf24db. Static review only.

- #9 **Share patched frozen weights**. Exact overlay comparison allows native NVFP4 and unrounded F32 loans. Rounded BF16 and mismatched overlays stay private. #8 committed as 77ad357. The historical #3 slice issue was fixed in fe933a5. All seven follow-ups are implemented.

- #8 shares reference-counted, unchanged matrix allocations between compatible local GPU hosts. One prior host can drain while new requests use the promoted host. Each has its own scheduler, KV, captures and speculative state. Disk KV and prefix reuse are off for trained or overlapping loads. The fallback waits up to five minutes for readers before swapping. Existing reload opt-in still applies.
- GET `/amql/models/{id}/trained` shows the current and previous fingerprints. POST `/amql/models/{id}/trained/rollback` exchanges them. History holds one patch in memory and expires on unload. Trained fingerprints now use patch content, so older trained fingerprints may fail the resume promotion guard. See `docs/remote-training.md`.
- #8 static review only. When permitted, verify concurrent streams, reader retirement, low memory, cancellation, changed adapters, rollback to base, repeated swaps and unload. The old mid-reply swap test expects the previous scheduler's discard counter and needs review for the new behavior.
- #7 committed as `09a8913`.

- #7 static review only. When permitted, compare uninterrupted and resumed weights, loss and moments with a frozen LoRA, prior native patch and tied embedding. Exercise changed adapters and missing snapshots.

- #6 committed as `fd9cf7e`. Promotion is opt-in. Check absent eval, baseline wins, minimum gains in both metric directions, pauses and a changed serving version when permitted.
- #5 committed as `7000b79`.
- Historical #3 compile issue (resolved in fe933a5): `src/Amql.Train/Model/Parameters.cs` lines 483, 484, 498 and 499 use `raw.Elements` / `raw.Scales` on a nullable (`raw!.Value.` builds). Left for Codex: with a replacement those lines should perhaps slice `codes` / `scales` instead, since `raw` is null then.
- #4 is in `src/Amql.Inference/Scheduling` and `src/Amql.Server/BatchScheduler.Governor.cs`. A weight swap now runs inside `GpuGovernor.Hold(Publication)`. 240 server, cache, swap and bake tests pass on this base with the four lines above patched locally. The trainer side will touch `CudaBackend`, `Tape`, `ServedTraining` and `amql_train.cu`.

- #5 stages changed 4 KiB pages of native NVFP4 expert codes (including undo) or individual changed BF16 expert projections. Uses the existing full leaf replay for unsupported layouts. Check page boundaries, unrelated experts, mixed changes, rollback and device digests against a fresh load when permitted.
- #3 committed as `f84d86c`.

- #3 keeps resident 2D NVFP4 checkpoint matrices with matching fixed scales as codes in the live patch. Dense differences are lazy. The portable v1 export still writes F32 deltas. Other formats, packed 3D and streamed latest checkpoints use that existing path. A streamed run's best weights-only checkpoint can use the native path. Dense native swaps invalidate decoded prompt weights. Older native builds disable that cache on dense native publication. Verify apply, undo, repeat training and fold when permitted.
- #2 committed as `c832b40`.

- #2 uses a per-run host LRU of exact batches including all residual streams, and discards the lower tape layer by layer even on a miss. `AMQL_FROZEN_CACHE_MB` defaults to 256, zero disables. Bypasses streams, shards, visits, taps and choice tracing. Compare loss and gradients with caching off, including tied embeddings, trainable experts, reordered batches and Qwen 4. No measurements yet.
- #1 committed as `2136025`.

- Starting revision `17ad420`. Static review only per user instruction. No builds, tests or benchmarks run by Codex. Performance claims need measurement.
- #1 shares compatible unpatched CUDA matrix ranges (F32, stored BF16 and native NVFP4 including stacked expert rows). Private fallback for other layouts, CPU, streaming, host stacks and overlays. The server holds a single run per model and rejects swaps with HTTP 409 while buffers are borrowed. Training drains before release. Set `AMQL_SHARE_FROZEN=0` to opt out. Check sharing bytes, logits, gradients, cancellation and concurrent swaps when testing is permitted.
