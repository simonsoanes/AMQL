# Hot training improvements

Shared handoff. Numbers follow the original architecture review. Update your own row and append notes with the scope, verification and commit when handing off. Coordinate before editing shared paths. Keep unrelated changes out of each commit.

| # | Work | Owner | Status |
|---|---|---|---|
| 1 | Share immutable frozen weights with inference | Codex | Implemented, static review only |
| 2 | Reuse frozen lower layers | Codex | Implemented, static review only |
| 3 | Keep patches in native representation | Codex | Reviewing patch and checkpoint compatibility |
| 4 | GPU resource governor | Separate agent | Reserved. Codex will not implement this |
| 5 | Publish changed expert blocks | Codex | Queued after 3 |
| 6 | Separate completion from promotion | Codex | Queued after 5 |
| 7 | Preserve exact training state across runs | Unassigned | Review only. Check frozen overlays on resident resume |
| 8 | Immutable weight generations | Unassigned | Proposed |

## Work log

- #2 uses a per-run host LRU of exact batches including all residual streams, and discards the lower tape layer by layer even on a miss. `AMQL_FROZEN_CACHE_MB` defaults to 256, zero disables. Bypasses streams, shards, visits, taps and choice tracing. Compare loss and gradients with caching off, including tied embeddings, trainable experts, reordered batches and Qwen 4. No measurements yet.
- #1 committed as `2136025`.

- Starting revision `17ad420`. Static review only per user instruction. No builds, tests or benchmarks run by Codex. Performance claims need measurement.
- #1 shares compatible unpatched CUDA matrix ranges (F32, stored BF16 and native NVFP4 including stacked expert rows). Private fallback for other layouts, CPU, streaming, host stacks and overlays. The server holds a single run per model and rejects swaps with HTTP 409 while buffers are borrowed. Training drains before release. Set `AMQL_SHARE_FROZEN=0` to opt out. Check sharing bytes, logits, gradients, cancellation and concurrent swaps when testing is permitted.
