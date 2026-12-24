# Qwen4 on DGX Spark

This is a code review and experiment plan. The [existing measurements](server.md#long-prompts-on-two-servers) on two Sparks put 4-bit time to first token at 12.9 → 8.9 s for 31.5K and 53.5 → 31.5 s for 124K (one run per arm at 124K). The proposals below have no new cluster timings.

## 1. Eliminate the local tail and measure pipeline balance

The 16,384-token gate applies to the rounded split range. With 4,096-row chunks, 16,384 remaining tokens give 12,288 eligible rows and no split. At 16,385 the eligible range reaches 16,384. Benchmark both. [ModelHost](../src/Amql.Server/ModelHost.cs) can stop reads at cache marks, so log the actual read range as well as the total prompt length.

[The scheduler](../src/Amql.Server/BatchScheduler.Split.cs) leaves between one and a whole chunk for local processing. With 4,096 rows, a cold 32,768-token prompt leaves 4,096 tokens, whereas 32,769 leaves one. Measure both plus 32,767. Preserve the original chunk boundaries and let [ReadUpper](../src/Amql.Inference/GpuEngine.Split.cs) produce final logits on the last chunk. Start with the normal state handoff before exposing a token. Later overlap sampling with the handoff if recovery preserves the sampled result and random state.

Log lower compute, residual copies, blocked sends, upper compute, state drain, restore and local tail separately. Compare 1K, 2K and 4K chunks at several context lengths. Choose the cut once per request by measured stage time, constrained by the first drafter tap. Both peers must agree on supported cuts. Include startup, drain and lost batching opportunities when deciding whether to split.

## 2. Hide state transfers and keep follow-ups near their cache

Residual writes already overlap the next lower pass. A 4K residual is 128 MiB, roughly 58–75 ms at the recorded single-stream rate. Measure exposed waits before replacing HTTP. The final SaveLower sends the accumulated state after the last residual. Stage sealed KV pages during compute with bounded buffering, prioritising residual traffic. Transfer the mutable tail and final recurrent state together at a confirmed token boundary. On interruption discard incomplete ranges and retain the current local replay path.

For warm requests, include the cost of sending the initial lower state to the helper. [Peer lookup](../src/Amql.Server/KvPeers.cs) already finds cached conversations. Compare queue plus remaining compute on the cache owner against migration plus local compute and split setup. Prefer routing to the owner when cheaper. Require the same weight generation, adapters, precision and compatible cache layout. Measure 0%, 50% and 90% warm prefixes.

## 3. Reduce generation overhead on each Spark

For one reply, [DraftPace](../src/Amql.Inference/DrafterPlan.cs) adapts to confidence but uses fixed whole-block thresholds of 0.35 and 0.70. Record elapsed verify time by row count and context length on GB10. Choose the prefix maximising expected emitted tokens divided by draft plus verify time, including a plain step as a candidate. Calibrate confidence against observed acceptance, retain the current thresholds for sparse data and avoid extra synchronisation. This only changes how much to verify. Keep the existing lossless verification and sampling rules.

[Paired code](batched-speculation.md) reached 109.7 and 101.6 tok/s against 97.8, but mixed pairs fell from 95.9 to 92.0 and 86.9. Prioritise capturing the paired drafter pass and reusing common verification graphs. Charge the roughly 55 ms first capture against expected remaining accepted tokens in the batch decision. Test a small set of frequent shapes before reserving memory for more. Retain the ordinary path for short or low-acceptance replies.

Measure cold and warm graphs, accepted tokens per verification, aggregate output tok/s and p95 inter-token gaps for 1, 2 and 4 replies with code, prose and mixed traffic. For independent replies compare one per Spark against co-location. Split prefill ends before generation, so adding helpers alone cannot accelerate a single ongoing decode.

## 4. Extend beyond two nodes only for long cold prompts

MostSplitAsks limits sequential attempts. Each successful split has one helper and one decoder. The distributed model path is separate. For three or four simultaneous stages add a middle layer-range pass, direct residual forwarding to the next stage and state return from each stage to the decoder. Keep drafter taps on the decoder. Track committed progress per stage and bound in-flight buffers. Exercise a departing middle peer before enabling this for live traffic.

For S balanced stages and N chunks, the ideal compute-only speedup is S × N / (N + S − 1). Four stages give 2.91× at eight chunks and 3.64× at thirty. Account for shared links, state fan-in and uneven stages. Compare against two independent pairs under load.

## Decision criteria

On matching builds benchmark 8K through 124K, including chunk boundaries. Alternate control and candidate runs, reporting median and p95 first-token time and impact on unrelated requests. Check cache continuation and greedy output after handoff and failure. Require bitwise equality for unchanged arithmetic and evaluate logits and held-out quality separately for changed chunking or precision. Keep each optimisation independently switchable.
