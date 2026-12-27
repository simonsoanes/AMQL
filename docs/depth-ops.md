# Depth and conditioning ops

Generic operations for stacks that loop their layers, mix their residual over
depth, and condition their attention without a rotary embedding. Each is a
structural fact on the execution surface (`system_graph.json`), planned by
`Planner` into `ComponentOpPlan` / `LayerPlan` ops, and run by
`GenericRuntime`. Nothing here names a model family: a checkpoint's spellings
live in its layer role map (`execution.roles`), written by its config adapter
on import, and both runtimes, the CPU's and the device engine's, run the plan. Inkling 2 looped is the first stack described this way
([inkling-2.md](inkling-2.md)).

## Surfaces and plan ops

| Surface (execution) | Plan op | What it computes |
|---|---|---|
| `depth_loop {start, end, passes}` | `ComponentOpPlan.DepthLoop`, `.Visits` | Layers `[start, end)` run `passes` times. The plan's visit schedule lists each run of a physical layer with its own cache slot (pass 0 in the layer's slot, later passes past the last layer); weights are shared. A later pass restarts from the state (and bank) saved before `start`. |
| `block_residual {block_size, eps, query_object, mixer_queries[], ffn_queries[], output_query}` | `BlockResidualOp`, `LayerPlan.MixerInputMix`, `.FfnInputMix`, `.OpensBlock` | A bank of block inputs: a layer whose index is a multiple of `block_size` adds its input to the bank and restarts the residual from the mixer's output. A sub-block's input is a depth mix `Σ softmax(q·rms(s)/√d) rms(s)` over bank + current state; three mixer queries give the attention separate q, k, v inputs; the final norm reads the `output_query` mix. |
| `message_gates {rank, eps, skip_blocks, sites[]}` | `LayerPlan.MessageGates` (`MessageGateOp`) | On a looped layer in a later pass, each input site (q, k, v, ffn) is gated on a message from the previous pass: `(1 − tanh(F·g))·h + tanh(G·g)·m`, `g = D·[rms h; rms m]`, `m` the site's depth mix over the previous pass's bank (past its first `skip_blocks`) and output. |
| `residual_conv {kernel}` | `ResidualConvOp` on `LayerPlan.MixerOutputConv`, `.FfnOutputConv`, `AttentionOp.KeyConv`, `.ValueConv` | Short causal depthwise convolutions with a residual, `(Σ taps·x + x)/√(n + 1)`: static taps `[C, 1, K]` (n = K), or on keys/values dynamic taps `static[lag, c] + (P·input)[head, lag]` (n = 2K). Histories are per cache slot. |
| `attention.qk_clip`, role `q_channel_scale` | `AttentionOp.QkClip`, `.QueryChannelScale` | Per-channel query scale, then each query and key head L2-clipped. |
| `attention.log_scaling {floor, alpha, layers}` | `AttentionOp.LogScaling` | Queries and relative states × `1 + α·ln(max(1, (t+1)/floor))` on the listed layers. |
| `attention.relative_bias {rank, clip}`, roles `rel_proj`, `rel_channel_scale`, `rel_table` | `RelativeBiasOp` | A learned score bias over backward distance δ < extent (the table's width): `r·T[:, δ]`, `r` a clipped, scaled projection of the query input. Stands where rotary would (position `none`). |
| `attention.sink_logits` (`static` / `projected`), roles `sink` / `sink_proj` | `AttentionSinkOp` | A per-head logit in every softmax that takes mass without a value. (The legacy `attention.sinks` JSON stays refused.) |
| `attention.separate_output_gate`, role `out_gate_proj` | `AttentionOp.OutputGateProjection` | Context × `sigmoid(G·q_input)` before the output projection (the existing `output_gate` is the gate folded into `q_proj`). |
| roles `q_in_norm`, `k_in_norm`, `v_in_norm` | `AttentionOp.SeparateInputs`, `LayerPlan.Q/K/VInputNorm` | q, k and v are projected from separately normalised inputs. |
| `attention.parameter_free_qk_norm.v` | (existing) | Values RMS-normalised per head without a gain — after the value conv. |
| `ffn.moe.routing_policy: sigmoid_normalised_over_selected`, `selection_bias`, `route_scale` | `RoutedFfnOp.RoutingPolicy`, `.SelectionBias`, `.RouteScale` | Sigmoid scores; the router bias only chooses the experts; chosen scores normalised (sum + 1e-20) × route scale. |
| `ffn.gate_policy {kind: softcapped_glu, gate_cap, up_cap}` | `RoutedFfnOp.GatePolicy` | `cap(g)·sigmoid(g)·cap(u)`, `cap(x, c) = c·tanh(x/c)`. |
| `ffn.moe.packed_experts`, `gate_up_layout: interleaved_rows`, roles `packed_experts_gate_up` / `_down` (parts `weight`, `scale`, `amax`, `denominator`) | `PackedExpertsOp` | One tensor per projection for all experts, each layer in its stored format (plain, NVFP4, MXFP8); only the chosen experts' rows are decoded. |
| `head.embedding_norm.weight`, `head.embedding_weight`, `head.unpadded_vocab_size`, `norm.final_norm_weight` | `EmbeddingOp.NormWeight`, `OutputOp.TableRows` | A weighted embedding RMS norm; tensor names other than `weight`; a head with more rows than the vocabulary (the padding is never scored). |

All fields are optional: graphs without them read and plan as before, and the
schema stays 7.

## Runtime: the row-exact path

A plan with a depth loop, a block residual or one of these layer ops
(`ComponentOpPlan.RunsByVisit`) runs on `GenericRuntime`'s row-exact path
(`GenericRuntime.Visits.cs`, with `DepthMix`, `RowAttention`, `ResidualConv`
and `PackedExperts` beside it): one token at a time through the visit
schedule, every product accumulated in double row by row, large BF16 matrices
kept as their bits and expert stacks as stored (`RowOperands`). Prefill is
position by position; `RunLayerInternal` refuses such a plan, and the final
norm reads one row (the depth bank is the last token's). `RowPathRefusal`
names anything else in the plan the path does not implement (rotary, post
norms, dense FFNs, …).

On the tiny looped fixture the planned path's logits equal those of the
dedicated runtime it replaced bit for bit at every step of a 12-token prompt
and 8 greedy tokens, and so do all 400 visit outputs; on Inkling-2-Mini every
logit of a 58-token prompt and 8 greedy tokens did too. Its logits are held to
transformers' goldens in `ArchZooTests`, and the session's prefill and steps
to the runtime's own in `DepthOpsTests`.

## Runtime: the device engine's visit path

`GpuEngine` runs the same plan (`GpuEngine.Visits.cs`, over the primitives of
`native/amql_cuda/amql_depth.cu`); `GpuEngine.Unsupported` takes such a plan
when `RowPathRefusal` does and the geometry fits the kernels (head dim up to
128, a relative bias of rank up to 32, up to 512 experts and top 32, at most
nine blocks in the bank). The C# side walks `plan.Schedule` the way
`GenericRuntime.StepVisits` does and calls one primitive per op:

| Plan op | Primitive (amqe_*) | What it fuses |
|---|---|---|
| `EmbeddingOp` (+ `NormWeight`) | `embed_rows` | the norm in the gather |
| `DepthMixOp`, `BlockResidualOp.OutputQuery` | `depth_mix` | each thread holds a float4 of every state in registers; the softmax in one warp; the norm that follows (q/k/v input norms, the FFN norm, the final norm) in the same kernel; a step's message mixes for a whole pass of the loop in one launch (every loop layer's gate queries share the pass's bank) |
| `MessageGateOp` | `message_gates` | the q, k and v gates batched; a step's down projection norms `[h; m]` itself (two normed segments, from the loads it makes anyway); a chunk's `F g` and `G g` as the engine's GEMMs, then the gates |
| `LayerPlan.Q/K/VInputNorm`, `PreFfnNorm` | `projections_normed` | a step's GEMVs take the input raw and its gain, the sum of squares from their own loads; the router's leaves the normed row for the experts; a chunk's inputs normed first (`rms_rows`) |
| projections sharing an input | `projections` | up to eight in one launch (a layer's q, rel, sink, gate, k, v and tap projections): a step's GEMVs split over the columns for short matrices, several loads in flight a lane; the engine's GEMMs (`amqe_linear`) for a chunk |
| `OProj` + `MixerOutputConv` + the join | `projection_conv` | a step's conv and residual add in the GEMV's epilogue |
| `QueryChannelScale`, `QkClip`, `LogScaling`, `RelativeBiasOp` coefficients; `AttentionOp.KeyConv/ValueConv` (static or dynamic), key clip, `ParameterFreeQkNorm.V` | `step_prep` (`head_prep`, `kv_prep`) | a step's queries, coefficients and the new key and value rows (conv, clip, norm, stored as f32, FP16 or NVFP4) in one launch; a chunk's rows all at once, the histories after |
| attention with `RelativeBiasOp`, `AttentionSinkOp`, `OutputGateProjection` | `depth_attention_merged` | a step: split-key flash decoding, a lane four channels of a row and a warp four keys a turn; past 1,024 keys a block takes a key head for all its query heads, so its rows are read once (`AMQE_ATTN_GROUP_FROM`); the last split block merges the splits with the sink and the sigmoid gate (a counter, the same order every time); a chunk: FlashAttention-2 on the tensor cores (FP16 tiles, f32 sums), the bias as a table first, then the merge |
| `FfnOutputConv`, the residual join | `residual_conv_parts` | the experts' weighted sum and the conv; a chunk's tokens all at once |
| `SigmoidNormalisedOverSelected` + `SelectionBias` + `RouteScale` | `packed_experts` (`route_sigmoid_selected`) | each expert's place is the number of keys that beat it, the whole block counting; a step routes inside its first expert kernel |
| `PackedExpertsOp` + `ExpertGateSoftcappedGlu` | `packed_experts` | a step: NVFP4 and MXFP8 rows read by lane groups (8 lanes a gate/up row of 1,152 bytes, 4 a down row of 576), the input staged in shared memory in the groups' order (`AMQE_STEP_EXPERTS=engine` keeps the engine's decode kernels); a chunk: grouped by expert, each decoded to BF16 once, on its tensor cores (`amqe_moe_experts_paired`); f32 prompts: f32 kernels |
| `OutputOp.TableRows`, softcap | `projections`, `softcap` | only the vocabulary's rows of a padded head are read |

- **Weights once.** Each physical layer's weights go up once and every visit
  of it reads them: large matrices as stored (BF16) or f32, small tensors f32,
  packed experts as stored (NVFP4 with the per-expert factor as a row scale,
  MXFP8, plain).
- **Slots.** A sequence holds every cache slot of the schedule: a windowed slot
  is a ring of its window and a chunk more (f32 rows), so a chunk's rows never
  overwrite keys its own earlier rows read; a full slot holds every position in
  the requested KV format (`f32`, `fp16`, `nvfp4`; `GpuEngine.RequestedKvFormat`,
  `AMQL_KV_FORMAT`). Full slots grow by doubling, keeping their rows. Each slot
  has its convolutions' histories.
- **A step** reads its token and position from device memory, so its launches
  are captured once per sequence as a CUDA graph (`amqe_pass_*`) and replayed.
  While a step's small kernels run, the matrices it reads next come into L2 on
  a side branch of the graph (the next visit's attention projections after the
  experts, the output projection after them; `amqe_l2_prefetch`,
  `GpuEngine.PrefetchWeights`, `AMQL_GPU_PREFETCH=0` turns it off).
  **A prompt** runs in chunks of 512 tokens (`GpuEngine.DepthChunk`), and a
  longer one borrows a chunk of up to 1,024 rows (the prompt rounded up to 64)
  while the device's free memory holds it with 1 GiB to spare: a larger chunk
  decodes each chosen expert once for more tokens. The borrowed scratch and its
  attention partials are freed when the prompt ends, so decode and long
  contexts keep their memory; a step always runs, and its graph is captured, on
  the engine's own scratch. A windowed slot that has not wrapped grows to its
  window and the chunk (those rows stay); one that has wrapped bounds the chunk
  to its rows past the window, so a chunk never overwrites keys its earlier rows
  still read. Memory short, the engine's own chunk. `AMQL_DEPTH_CHUNK` (a
  multiple of 64 up to 1,024) fixes the chunk, `GpuEngine.BorrowChunks = false`
  turns borrowing off, and `LastPromptChunk` says what the last prompt used.
  convolutions and cache rows take all of a chunk's tokens at once, each
  token's lags read from the chunk's own rows, the histories advanced after.
  `ExactPrefill` (`AMQL_GPU_PREFILL=f32`) keeps a chunk at f32 (SGEMMs, the
  f32 expert kernels, the per-query attention); `AMQL_TILED_ATTENTION=0` keeps
  the per-query attention only.
- **Batches** (`GpuEngine.VisitBatch.cs`, `GpuEngine.VisitRows.cs`,
  `VisitBatchGpuTests`). `Step` takes up to eight sequences. A row of a batch is
  the lone step to the bit for sequences that hold the same rows (an
  attention's split count follows a slot's capacity), and a lone sequence runs
  the lone step's code. A batch step takes one of three forms:
  - **Shared** (the default for a looped or block-residual plan). The
    sequences' tokens walk the schedule together as rows 0..B-1 of the engine's
    scratch, row order fixed by when a sequence first stepped in a batch. One
    launch for the B rows: the embedding, every depth mix with the norm fused
    after it, the message gates, the attention's projections, the output
    projection with its residual conv, the router's projection, the final
    norm, the head and its softcap. The projections run on the B-row form of
    the step's GEMV (`k_gemv1<S, U, NB>`, exports `amqe_steps_projections`,
    `amqe_steps_projection_conv`, `amqe_steps_message_gates`): a warp loads a
    weight chunk once and dots it with every row's input, keeping each row's
    sums apart and adding them in the lone step's order (the same split of a
    matrix's rows over warps), with the input norm, the two-segment gate input
    and the conv epilogue per row; the conv reads and advances row b's own
    sequence's history at its own position. One launch a sequence, on its row
    of the scratch, with the lone step's own kernels: the queries' prep with
    the key and value rows (their convs, the slot's write), the attention over
    the slot (its own split count and partials), the experts (routing inside
    their first kernel) and the FFN's residual conv with its history. Each
    row's position is read from a device buffer of the batch. A set of
    sequences runs its launches directly the first time and from a captured
    graph from the second (up to 12 sets kept; a sequence whose rows move, or
    that is released, drops the graphs that hold its buffers). A shape the
    step GEMV does not take runs each row through the lone step's kernel.
    `GpuEngine.ShareBatchRows = false` (`AMQL_GPU_SHARED_STEPS=0`) turns it off.
  - **Queued**, for a plan the shared walk does not take
    (`SharedBatchRefusal`: single-branch layers or a state loop, a multi-stream
    residual), under residual steering, or with sharing off: each sequence's own
    captured step queued on the stream in turn (its token and position, its
    graph, its logits to host row i) and one wait. Every weight is read once a
    sequence, so device time per token is the lone step's.
  - **In turn**: a step with `--loop-exit`, a tap, calibration or a
    response-only steering table waits inside the step, so a batch of those
    runs its sequences one after another; each then takes its own number of
    loop passes. So a per-token loop exit is not shared between rows: rows that
    leave after different passes would have to drop out of the later passes'
    launches (not built).
  `GpuEngine.VisitRows.cs` mirrors the step's launches in `DepthVisit`,
  `DepthVisits` and `DepthHead`: a change to a step's launches in those needs
  the same change in the rows' walk, and the tests hold the two equal to the bit.
- **Marks.** `Mark` and `Rewind` (two marks a sequence) copy the sequence's
  carried state and each windowed slot's window rows; full slots need no copy.
  No forks, saved or restored marks (`SavesMarks` is false: no disk tier, peers
  or stored prefixes), restart points, drafts or verifies. `BatchRefusal` is
  null unless an op names itself in `VisitBatchRefusal`.
- **What an op on this path must keep to, to be batchable.** (1) Everything it
  carries from one token to the next is a device buffer of the sequence
  (`SeqAlloc`), passed to the kernel on every call: nothing in the engine, the
  scratch or native statics. (2) That state is either rows by position or
  fixed-size state allocated with `SeqCarried`, which marks copy whole.
  (3) Scratch is written before it is read within a step. (4) The position is
  read from device memory (`const int* pos`). For the shared form: (5) output
  row r depends on input row r and that row's sequence only, and ops take
  scratch by pointer; (6) a row's arithmetic does not depend on how many rows
  the launch has; (7) host decisions inside a step are per sequence. (8) An op
  that cannot keep 1-4 names itself in `VisitBatchRefusal`; one that keeps 1-4
  but is not in the shared walk names itself in `SharedBatchRefusal` and its
  plan's batches run queued.

Held to the planned CPU path (`DepthGpuTests`): on the tiny fixture, plain and
with NVFP4, MXFP8 and plain experts mixed in the loop, every position of 3-,
21- and 200-token prompts and greedy steps, to 1e-3 of the largest logit with
f32 rows and f32 prompts and 2e-2 with FP16 rows (NVFP4 rows by the decision);
a replayed step graph equals its direct launches bit for bit; a 600-token
prompt in chunks matches the same tokens stepped. On the tiny fixture
the visit path also gave exactly the logits of the dedicated GPU path it
replaced, at every position of 3-, 40- and 600-token prompts and a step after
them, in all three KV formats, with BF16 and f32 prompts.

On Inkling-2-Mini (RTX 5090, 2026-11-28; `LoopedCheckpointTests`):

- f32 rows and f32 prompts against the planned CPU path: the top five at all
  614 positions of four prompts (5, 7, 20 and 582 tokens) in set and order,
  worst logit difference 2.6e-4, the greedy continuations the same; BF16
  prompts (the default): the same top token at 614 of 614.
- Decode about 175 tok/s from a 5-token prompt (142 before the fusions above),
  118 after a 64K-token prompt (101; with nvfp4 rows 114, from 63), prompts
  3,300-3,900 tok/s from 512 to 64K tokens (1,800-2,000 with chunks of 256 run
  token by token); table in [inkling-2.md](inkling-2.md#on-the-gpu).

## Loop depth: fewer passes, more, or per token

Every token pays for every pass of a depth loop, and the loop's passes are
what bounds decode on a looped model (no drafts on the visit path). Whether a
token needs them all has not been measured on any model yet; this is the
tooling to measure it and the mechanisms to act on it. Nothing below has run
on a real checkpoint or on a device.

**What the plan allows.** The visit schedule (`LoopDepth.Visits`, the
planner's own) puts pass 0 of loop layer l in slot l and pass p > 0 in slot
`layers + (p − 1)·core + (l − start)`. A visit's attention, key and value
convolutions and output convolutions read and write only its own slot, and a
later pass restarts from the state and bank saved before the loop, its gates
reading the pass before. So:

- **A static count** (`LoopDepth.WithPasses`, `--loop-iterations N`) is a
  different schedule and nothing else. Fewer passes leave the skipped visits'
  slots unwritten and unread, more passes take slots past the declared ones
  (the formula continues; both runtimes size their slots from the schedule),
  and every weight is the layer's own. The count must hold for a sequence's
  whole life. A token's first k passes are the same at any count of k or more.
  `Planner.Plan` applies it to a looped plan and refuses it for a model
  without a loop; a schedule that is not the planner's is refused.
- **A per-token exit** (`--loop-exit T[:min]`, `LoopExitOptions`) is not a
  schedule: a token that leaves after pass k writes nothing in the slots of
  passes k+1.., and a later token that runs those passes attends over every
  position there. The token's state is carried forward: each skipped visit is
  taken to be the token's last visit of the same layer, its key and value rows
  and its convolutions' history entries copied into the skipped slot. That is
  what a token at a fixed point of the loop would write, so the cache is
  exact at convergence and well defined, the same on both runtimes, before it.
  Recomputing the skipped visits' projections from the stopped state was the
  other way; it needs each skipped visit's input (the depth mixes and message
  gates of a pass that did not run), so it is no more exact, and it costs
  projections where the copy costs a few rows.

The test: after pass k ≥ min (2 by default; pass 1 has nothing to compare),
the token leaves when `‖h_k − h_{k−1}‖/‖h_k‖ < T`, h the loop's output (its last
layer's visit output). Strict, so T = 0 never exits. The tail and the head then
run from pass k's state and bank.

| | static count | per-token exit |
|---|---|---|
| CPU row path | `WithPasses` plan | `GenericRuntime.LoopExit` (`GenericRuntime.LoopExit.cs`) |
| device engine | `WithPasses` plan, nothing else | `GpuEngine.LoopExit` (`GpuEngine.LoopExit.cs`), steps only |
| options | `--loop-iterations N` (amql-cli, amql-server) | `--loop-exit T[:min]` (amql-cli, amql-server) |

**On the device.** A captured graph cannot branch on the test, so with the
exit on a step is cut at the pass ends into segments captured one by one (per
sequence, the first time each runs): the embedding, the layers before the loop
and the first `min` passes; each later pass; and the tail with the head, one
graph for each pass a token can end on. Between segments the host waits for
the stream, downloads the last two pass outputs (two rows) and decides; on
leaving, the copies (`amqe_copy_async`, about ten a skipped visit: K and V
rows, FP4 scales, history rows, at addresses that follow the position) run
uncaptured before the tail's graph. The cost against one graph a step: a round
trip a pass that can be left, a graph launch a segment, and the copies. A
prompt's chunks run every pass (an exit per row would split a chunk); a token
stepped runs the test. A CUDA conditional node (an IF node set by a reduction
kernel) would keep the step in one graph with no round trip; that needs a
native change and is not written. The step's segments come from the same
launches as the whole step (`DepthEmbed`, `DepthVisits`, `DepthHead` over a
`DepthWalk`), and with the exit off the step is the one graph it was.

**Measuring first.**

```
amql-cli distil loop-depth <container> (--text <corpus.txt> | --prompts <file>) [--counts 1,2,3,4]
    [--thresholds 0.005,0.01,0.02,0.05,0.1,0.2] [--cosines 0.999,0.995,0.99] [--min-passes 2] [--sample 4096]
```

Stopping after pass k means running whatever follows the loop from there: the
tail's layers (Inkling 2 has six) and a final norm that reads a mix over the
bank. The host cannot run a tail, so each count is run through the engine as a
static count (one model load a count, the trained count first, every
position's distribution with `PrefillAll`). The passes' outputs are read from
the run with the most passes (`VisitOutput` of each pass's last visit), which
gives every k's change exactly. A model whose loop ends in a gated-residual
mixer would need that mixer's read on the host; the planner refuses a loop over
gated-residual layers, so there is none. Without a GPU it runs on the planned
CPU path (a check on a fixture, not a measurement of a real model).

Reported: per count, how often its choice is the trained count's, the mean KL
to the trained distribution (over its top 256, the rest one outcome: a lower
bound), and both split by the trained count's confidence (settled ≥ 0.9,
leaning, uncertain < 0.5); per threshold, the share stopping at each pass, the
mean passes and visits, agreement and KL with each token given its stopping
count's choice, agreement among those that stopped, and the share still
moving at the last trained pass with how often one more pass changes their
choice. A threshold's row is an estimate: it leaves out what carried rows do to
later tokens, which only a run with `--loop-exit` shows. Whether a pass more
*helps* is a question for a benchmark, not for agreement:

```
amql-cli entail bench <container> --suite hard --loop-iterations 2
amql-cli entail bench <container> --suite hard                      # the trained 3
amql-cli entail bench <container> --suite hard --loop-iterations 4
amql-cli entail bench <container> --suite hard --loop-exit 0.05
```

With either option the bench prints the loop's count, and with the exit how many passes the steps
ran on average.

Held on the tiny looped fixture's CPU path (`LoopDepthTests`): the trained
count through `--loop-iterations` equals no count at every logit; a pass's
output is the same at counts 1-4; an exit at threshold 0 never leaves and is
bit-identical; every token leaving at pass 2 equals the count of 2, with the
third pass's slots holding the second's rows; a median threshold leaves some
tokens early and some not, every slot has a row at every position, and two
runs agree bit for bit; the measurement's count-2 choices are those of an exit
at 2. The report's arithmetic on synthetic runs: `LoopDepthReportTests`. The
fixture's random weights never settle (every change above 0.5), so it says
nothing about a trained model. Not yet run: the measurement on Inkling-2-Mini,
any count but 3 on the device, and the device's exit path at all.

## Containers encoded before these surfaces

A graph written by an older build records facts this build does not read
(Inkling 2's config facts under `execution.inkling2`, from before these
surfaces). The planner refuses any surface key it does not read, naming it,
with the command that fixes it:

```
amql-cli graph upgrade <container> [--out <dir>] [--dry-run]
```

It rebuilds the execution surface from those facts (`Amql.Hf.GraphUpgrade`,
through the config adapter that wrote them) — exactly what a fresh encode
writes — and leaves the tensors, the index and every other file alone, keeping
the old graph as `system_graph.json.pre-upgrade` (or writing to `--out`). It
reads only `index.json` and `system_graph.json`, so it works on a copy without
segments.
