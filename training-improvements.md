# Hot training improvements

Shared handoff. Numbers follow the original architecture review. Update your own row and append notes with the scope, verification and commit when handing off. Coordinate before editing shared paths. Keep unrelated changes out of each commit.

| # | Work | Owner | Status |
|---|---|---|---|
| 1 | Share immutable frozen weights with inference | Codex | Implemented, static review only |
| 2 | Reuse frozen lower layers | Codex | Implemented, static review only |
| 3 | Keep patches in native representation | Codex | Implemented for resident NVFP4 matrices, static review only |
| 4 | GPU resource governor | Separate agent | Governor, server and trainer side done on branch `claude/governor-trainer-2ce07f` (unpushed): pacing between kernels, memory reported and optimiser state to the host under pressure, the trainer on its own lowest-priority stream and serving streams at the highest, training (in-server runs and hot LoRA runs) waiting while any request is open and going on as the last ends, measured (docs/gpu-governor.md). Open: dynamic bakes still run beside requests at --dynamic-bake-share (Simon to decide); priority measured neutral |
| 5 | Publish changed expert blocks | Codex | Implemented, static review only |
| 6 | Separate completion from promotion | Codex | Implemented held-out checkpoint selection, static review only |
| 7 | Preserve exact training state across runs | Unassigned | Review only. Check frozen overlays on resident resume |
| 8 | Immutable weight generations | Unassigned | Proposed |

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

## Work log

- #6 committed as `fd9cf7e`. Promotion is opt-in. Check absent eval, baseline wins, minimum gains in both metric directions, pauses and a changed serving version when permitted.
- #5 committed as `7000b79`.
- **`main` does not compile since #3 (`f84d86c`)**: `src/Amql.Train/Model/Parameters.cs` lines 483, 484, 498 and 499 use `raw.Elements` / `raw.Scales` on a nullable (`raw!.Value.` builds). Left for Codex: with a replacement those lines should perhaps slice `codes` / `scales` instead, since `raw` is null then.
- #4 is in `src/Amql.Inference/Scheduling` and `src/Amql.Server/BatchScheduler.Governor.cs`. A weight swap now runs inside `GpuGovernor.Hold(Publication)`. 240 server, cache, swap and bake tests pass on this base with the four lines above patched locally. The trainer side will touch `CudaBackend`, `Tape`, `ServedTraining` and `amql_train.cu`.

- #5 stages changed 4 KiB pages of native NVFP4 expert codes (including undo) or individual changed BF16 expert projections. Uses the existing full leaf replay for unsupported layouts. Check page boundaries, unrelated experts, mixed changes, rollback and device digests against a fresh load when permitted.
- #3 committed as `f84d86c`.

- #3 keeps resident 2D NVFP4 checkpoint matrices with matching fixed scales as codes in the live patch. Dense differences are lazy. The portable v1 export still writes F32 deltas. Other formats, packed 3D and streamed latest checkpoints use that existing path. A streamed run's best weights-only checkpoint can use the native path. Dense native swaps invalidate decoded prompt weights. Older native builds disable that cache on dense native publication. Verify apply, undo, repeat training and fold when permitted.
- #2 committed as `c832b40`.

- #2 uses a per-run host LRU of exact batches including all residual streams, and discards the lower tape layer by layer even on a miss. `AMQL_FROZEN_CACHE_MB` defaults to 256, zero disables. Bypasses streams, shards, visits, taps and choice tracing. Compare loss and gradients with caching off, including tied embeddings, trainable experts, reordered batches and Qwen 4. No measurements yet.
- #1 committed as `2136025`.

- Starting revision `17ad420`. Static review only per user instruction. No builds, tests or benchmarks run by Codex. Performance claims need measurement.
- #1 shares compatible unpatched CUDA matrix ranges (F32, stored BF16 and native NVFP4 including stacked expert rows). Private fallback for other layouts, CPU, streaming, host stacks and overlays. The server holds a single run per model and rejects swaps with HTTP 409 while buffers are borrowed. Training drains before release. Set `AMQL_SHARE_FROZEN=0` to opt out. Check sharing bytes, logits, gradients, cancellation and concurrent swaps when testing is permitted.
