# Tensor parallelism

**Status (2026-12-02):** inference is built — the split, capacity planning, the node service
and command line, and the distributed engine (see [Built](#built-2026-12-02) at the end for what
exists, what deviates from this design and what was measured). The server routes are separate
work. Training is built on the command line (`train --tp/--tp-local`): see
[Training, built](#training-built-2026-12-02) and the reviewer's guide,
[tensor-parallel-training-review.md](tensor-parallel-training-review.md).

| Section | Status |
|---|---|
| The split | done (`ShardPlanner`, `ShardSlicer`, `WeightLoader.WithSlices`) |
| Capacity | done (`ShardPlanner.Build`, `ShardPlan`, `--tp-plan`) |
| Nodes and transport | node service and command line done (`TpNode`, `TpCluster`, `tp-worker`, `--tp`, `--tp-local`); the `amql-server` routes are separate work |
| Inference | done, uncaptured steps (as planned for the first version) |
| Training | done on the command line (`TrainCluster`, `ShardWorker`, `TrainableModel.Shard.cs`, `train --tp`); see [Training, built](#training-built-2026-12-02) |

One model, run across several GPUs at once: in one machine (local) or in several (network), on
identical or different hardware. Each node holds a share of every layer in proportion to the
capacity it was given, and the nodes exchange activations through `Amql.Cluster` links
([cluster.md](cluster.md)). The same split serves inference and training.

## The split

A layer's two large operators are sums over an inner dimension, so they divide exactly:

| Operator | Inner dimension | A node's shard |
|---|---|---|
| Softmax attention | KV-head groups (a KV head and the query heads that read it) | rows of Q, K, V (and the output gate, head gate) for its heads; the columns of O for its query heads; the KV cache of its heads only |
| Dense FFN | intermediate rows | rows of up and gate; columns of down |

Each node computes `partial = O_shard · attend(QKV_shard · h)` or `partial = Down_shard · act(Up_shard · h)`.
The sum of the partials over the nodes is the operator's output. Biases that are added once (O, down)
belong to the coordinator's shard.

An operator that does not divide this way is placed **whole** on one node (a shard that is everything
on one node and nothing on the others): gated delta-rule linear attention, short convolutions, routed
experts, attention whose q/k norm spans all heads or which has an indexer. Dividing those (experts by
expert, linear attention by head) is later work; placing them whole is already correct and still
spreads the model, a layer's operator at a time.

Nothing in the kernels changes. A shard is an ordinary plan with fewer heads and a narrower FFN whose
weights are slices of the stored tensors, so the inference engine and the training backends run it
with the kernels they already have. No operator, path or option is named after a model family.

What stays on the coordinator: the embedding, every norm, the residual stream, the final norm and the
head, sampling. The residual never leaves it; workers see an operator's (normed) input and return
their partial output.

Plans that run by visit (depth loops) are refused in the first version, with the reason.

## Capacity

Each node states a capacity in bytes: by default the free memory of its device when it starts, less a
reserve; `--capacity` overrides it (that is the knob for a slower card: give it less). The planner:

1. counts the bytes of every placeable piece: fixed pieces (embedding, head, norms: coordinator),
   whole operators, and the divisible operators per unit (per KV-head group including that group's KV
   cache at the planned context; per 32 FFN rows);
2. gives each node a target of `capacity / Σ capacity` of the total, and fails with the numbers if
   the total exceeds the sum of capacities;
3. places the fixed pieces, then whole operators largest first on the node furthest below its target,
   then fills the divisible operators so each node ends as near its target as the units allow
   (largest remainder; FFN rows in multiples of 32 so 4-bit block scales stay aligned; a node may
   hold none of an operator and is then not called for it).

The result is a `ShardPlan`: for each node, for each layer's mixer and FFN, its range (or all, or
none). It is deterministic from the plan and the capacities, so every node can derive or check it,
and it is printed (`--tp-plan` prints and exits).

## Nodes and transport

Clustering is a **runtime property**, not a way of starting a process. Every inference host
(`amql-server`) is an ordinary server that can be joined to a cluster for a task and released from it
again, through its API, while it runs:

A cluster belongs to **a model**, not to a host. Each model a host can load has its own
distribution: none (it loads on this host alone, as now), or a node set. Model X may be spread over
nodes N[], model Y loaded locally, and model Z spread over a different set N1[], on the same host at
the same time; a node may hold shards for several clusters, coordinate one model while being a member
for another, and keep serving its own local models beside them. Nothing is exclusive except memory.

- **Set:** `PUT /v1/models/{model}/cluster` on the host that will coordinate that model, with the
  other nodes' addresses, optional capacities (per node, for this model), the context to plan for
  and the **shared key**. `DELETE /v1/models/{model}/cluster` removes it (the model is local again);
  `GET` reports the node set, the shard plan and each node's state; `GET /v1/cluster` lists every
  cluster this host coordinates or is a member of. The distribution can also be given in the server's
  model configuration, which is the same setting made at start.
- **Load:** the distribution takes effect when the model is loaded (on the request that needs it, or
  at once with `"load": true`). The coordinator connects to each node's cluster endpoint, they prove
  knowledge of the key to each other (a challenge and response over the link, HMAC-SHA256; the key
  itself is never sent), agree the container's identity and the shard plan, and load their shards.
  A model with no distribution loads exactly as before.
- **Use:** requests for the model go to its coordinator's normal endpoints (chat, completions) and
  run across its nodes. Other models on every node are served as usual.
- **Release:** unloading the model, deleting its distribution, or `DELETE` of that membership on a
  member node (the cluster then ends, since a model with a shard missing cannot run) frees that
  model's shards on every node; nothing else on those nodes is touched. A link that drops, or a
  coordinator that disappears, releases the members' shards for that model after a timeout, so a
  node is never left holding them.

`amql-server` already serves any number of models per process, each under its own id, but the set
is fixed at start: every `--model` is loaded and warmed then, and there is no route that loads or
unloads one. This design needs both at run time (`POST /v1/models/{model}/load` and `/unload`, and
a model added with `PUT /v1/models/{model}` giving its container), for local models as much as for
distributed ones; that is part of this work.

Capacity is per node **per cluster**: what a node offers model X is stated when X's distribution is
set (default: its free device memory at load time, less a reserve), so shards of several models and
the node's own models share the device by the amounts given. A join that does not fit is refused
with the numbers; a node may unload idle local models to make the room it agreed to give, and reloads
them on demand as it would after a start.

A node accepts a join only when a key has been set on it (`--cluster-key`, the environment, or
`PUT /v1/cluster/key` from the local machine) and the caller proves the same key; nodes sharing a
key are a group from which any model's node set can be drawn. A distribution may name its own key,
so two groups can overlap on a node without trusting each other. The key authenticates membership;
it does not encrypt the links, which belong on a trusted network.

The same node service runs outside the server for the command line: `amql-cli tp-worker` is a
process that only waits to be joined (training uses it), and `--tp host:port,...` / `--tp-local 1,2`
on `generate`, `bench` and `train` form a cluster for the life of the command and release it at the
end. Local tensor parallelism is nodes on the other GPUs of the same machine, started by the
coordinator and reached over loopback; a second instance on the *same* GPU (`--tp-local 0`) is the
test configuration when there is only one card. One GPU per process needs no multi-device change in
the native engine, and a fault in one device's process does not take the others' state with it.

Every node loads its shard from its own copy of the container, reading only the byte ranges it holds
(row slices are contiguous file ranges and go disk → GPU directly; column slices are gathered a block
of rows at a time). The handshake compares the containers' identity (hashes of `index.json` and the
system graph) and the shard plan. Sending weights to a node that lacks the container is not done.

All communication is `Amql.Cluster`: control as small messages (`SendAsync`/`ReceiveAsync`),
activations as notified writes between registered buffers (GPU memory where the link can reach it,
otherwise the link stages). f32 on the wire.

## Inference

Per layer the coordinator: norms the residual; sends the mixer input to each node that holds part of
the mixer; computes its own partial while they compute theirs; adds the partials; applies the post
norm and residual; the same again for the FFN. A decode step is two exchanges of one hidden row per
layer; a prefill chunk two exchanges of `rows × hidden`.

Workers hold per-sequence state (their heads' KV cache, positions, any whole operator's recurrent
state), so the coordinator mirrors sequence operations to them: new, release, reset, reserve, mark,
rewind, window slide, advance. Operations with no mirror are refused under tensor parallelism in the
first version, by name: saving and restoring marks (KV paging), KV downloads, the drafter and MTP
head, calibration (Grams), residual taps.

The whole-step CUDA graph cannot span an exchange, so a *distributed* model's steps run uncaptured
in the first version; capturing the segments between exchanges is the known next optimisation.

**A model that is not distributed is untouched.** It keeps the whole-step captured graph, the fused
norms and the projections that write straight into the residual, exactly as today: the distributed
path is chosen per engine when its model has a node set, and the local path's launches, captures and
kernel arguments do not change. This is a requirement with a check, not an intention: decode
tokens/s and the per-step profile of a local model are measured before and after the change (the
0.8B and the 4B, single sequence and a batch), and any difference beyond run-to-run noise is a
defect to fix before the work is accepted.

Checks: logits equal to the single-engine run within summation-order tolerance for every split
tested (2 and 3 nodes, uneven capacities, a node with no share of some operator, whole operators on
a worker), greedy text equal on the test prompts, marks and rewinds under speculation, a batch of
sequences.

## Training

Workers run the same differentiable operators over their shard (`TrainableModel` on the sliced
plan), with their own tape, gradients and AdamW moments, on either backend (so a CPU node can take a
share).

- **Forward:** the coordinator's tape has one operation per exchange. It sends the input, the worker
  runs its partial and keeps its tape, the coordinator adds the partials.
- **Backward:** that operation's backward sends the output's gradient; the worker back-propagates its
  tape (its weight gradients accumulate locally) and returns the gradient on the input, which the
  coordinator adds. With recomputation the forward is replayed with recording on, as locally.
- **Step:** the coordinator gathers each node's sum of squared gradients for the global-norm clip and
  the finite check, then every node applies AdamW with the same learning rate and clip scale. A
  non-finite step is dropped everywhere.
- **Pause, checkpoint, resume:** at step boundaries only, as now; each node writes its shard's state
  on the coordinator's command and the run directory records the shard plan. A resume needs the same
  shard plan.
- **Export:** the coordinator collects the trained shards' deltas and writes one ordinary patch.

Checks: gradients of every trained weight equal to single-node training within tolerance, a few
optimiser steps giving the same loss curve, pause and resume across nodes, the exported patch served
by a single engine.

## Built (2026-12-02)

### Code

| Piece | Where |
|---|---|
| Planner: `ShardPlanner.Build(plan, capacities, options)` → `ShardPlan` (`Describe()`, `Fingerprint`, `ToJson`/`FromJson`) | `src/Amql.Inference/Distributed/ShardPlan.cs`, `ShardPlanner.cs` |
| A node's sliced plan and the tensor slices it stands for: `ShardSlicer.Slice` | `Parallel/ShardSlicer.cs` |
| Slices served on every device read path: `WeightLoader.WithSlices` | `src/Amql.Inference/WeightLoader.Slices.cs`, `OperandStore.ReadStoredRangeToAsync` |
| The distributed engine: a `GpuEngine` with a `ShardRole` | `src/Amql.Inference/GpuEngine.Shard.cs` |
| Links at run time: operations, operator inputs, partials | `Parallel/TpLinks.cs`, `TpTransport.cs` |
| The node service (`TpNode`) and the coordinator's handle (`TpCluster`) | `Parallel/TpNode.cs`, `TpCluster.cs` |
| `amql-cli tp-worker`, `--tp`, `--tp-local`, `--tp-key`, `--tp-capacity`, `--tp-context`, `--tp-plan` | `src/Amql.Cli/Program.TensorParallel.cs` |
| Tests | `tests/Amql.Tests/TensorParallelTests.cs` |
| Checks on real models | `scripts/tp-local-path-check.sh` (the local path before/after), `scripts/tp-check.ps1` (clusters of local workers) |

**How a distributed engine is used.** `TpCluster.FormAsync(container, options, peers, key, plannedContext)`
returns a cluster whose `Engine` is an ordinary `GpuEngine`: `NewSequence`, `Prefill`, `StepInPlace`
(batches of up to 8), `Verify`/`Accept`, `Mark`/`Rewind`, `Reserve`, `Fork` all work on it. A
`DecodeSession` runs on it through `DecodeSession.UseDeviceEngine(engine, owns: false)`
(`TpCluster.OpenSession()` does this); the server's scheduler can take it the same way. Disposing
the cluster frees every node's shard.

**Slicing.** A node's shard is the model's own plan with its attention cut to its KV-head groups
(`NumQHeads`, `NumKvHeads`, and the output-gate rows, which sit beside each head's query rows) and its
dense FFNs cut to its rows; operators it does not hold are absent. The slices are ordinary operand
reads through a sliced `WeightLoader`, so the engine's upload code is unchanged:

- row slices (Q/K/V, gate, up, their biases) of stored BF16 and raw NVFP4/MXFP4 are one contiguous
  range of the file each (elements and block scales), read straight into the device allocation;
- column slices (O, down) are gathered a block of rows at a time on the host (64 MiB blocks) and
  written to the device; a 4-bit column cut must fall on a block boundary (head widths and 32-row
  FFN units make it so) and is refused by name otherwise;
- f32, FP8 or patched tensors take the managed path: rows read through the map, a patch's delta cut
  the same way (patches are sliced; `--tp` with `--patch` is refused in the CLI only because the nodes
  would each need the patch file);
- quantising at load (`AMQL_GPU_FORMAT` over a BF16 container) is refused: a slice's NVFP4 scales
  would differ from the whole tensor's.

**The engine.** `Layer()` is not touched. `Forward` calls `ShardLayer` instead when the engine has a
role; the coordinator there norms, `Exchange`s the operator (input to the holders, its own partial
meanwhile, the partials added), and joins the residual with the same post-norm and residual
kernels as `Layer`. `MixerPartial` and `FfnPartial` are the mixer's and FFN's kernels with the
same arguments as `Layer` but no fused norm and no residual epilogue. A worker holding routed
experts whole receives the residual and returns the FFN's normed branch (`RoutedFfn(partial: true)`).
Workers mirror every sequence operation (`TpCall`): new, release, reset, reserve, plan, exact rows,
mark, rewind, accept, fork, prefill, step, verify and the prefill precision; each runs the same
bookkeeping on its own engine (KV growth, window slides, positions, snapshots), so none of it is
sent.

**The wire.** Setting up uses two-sided messages; running uses notified writes between registered
pinned buffers: an operation (worker acknowledges unless it is a pass it takes part in), then per
held operator the input rows (f32) and the partial back. An idle coordinator pings every 10 s; a
worker leaves a membership whose link drops or whose coordinator is silent for 60 s. Any failure in
a pass marks the cluster failed (a worker left mid-pass cannot be put back in step).

### Deviations from the design

- **Biases added once** belong to the node holding the operator's first unit, not the coordinator:
  a coordinator holding none of an operator would otherwise need a broadcast add of its own.
- **The namespace `Amql.Inference.Distributed`** hides `System.Threading.Tasks.Parallel` inside
  `Amql.Inference`, so eleven files there now write `System.Threading.Tasks.Parallel.For` in full.
- **A worker holding a whole routed FFN** gets the residual, not a normed input: the router reads
  the residual and the FFN's own norms run on the holder. Only the joined branch comes back.
- **Uneven bytes per unit:** a whole attention (q/k norm over every head, sinks, a relative bias, an
  indexer, any conditioning) is planned as one unit of its weights plus its whole KV cache.
- **Not in this version:** capturing graphs between exchanges; mirroring `SaveMark`/`RestoreMark`
  (refused); a coordinator-side `--patch` (refused in the CLI). The node's container is found by its
  path, then by folder name under `--containers` (`TpNodeOptions.ContainerRoots`).

### Measured

The local path before (the design's base commit) and after, `scripts/tp-local-path-check.sh`,
RTX 5090, 2026-12-02 (bench: 64-token prompt, 256 greedy steps, best of 5; batch: 256 steps;
checksum: the bit patterns of the prefill and last-step logits):

Before was run twice (before and after the after-run), to show the noise:

| Model | | before | before, again | after |
|---|---|---|---|---|
| qwen3.5-0.8b | checksum | `61903d9638b2ebf0` | `61903d9638b2ebf0` | `61903d9638b2ebf0` |
| | decode, tok/s (5 runs) | 651.7-669.8 | 655.8-676.5 | 650.1-669.5 |
| | batch 1/2/4/8, tok/s | 690 / 1282 / 1891 / 1737 | 690 / 1283 / 1893 / 1760 | 685 / 1278 / 1880 / 1753 |
| | profiled step (`--profile`) | 2.83 ms | 2.84 ms | 2.76 ms, the same calls |
| qwen3.5-4b | checksum | `0ba346f870114499` | `0ba346f870114499` | `0ba346f870114499` |
| | decode, tok/s (5 runs) | 169.4-170.5 | 170.3-171.2 | 170.2-170.9 |
| | batch 1/2/4/8, tok/s | 172.3 / 322.8 / 578.6 / 690.0 | 172.9 / 323.4 / 581.7 / 693.1 | 173.0 / 323.7 / 580.6 / 692.9 |
| | profiled step (`--profile`) | 6.68 ms | 6.63 ms | 6.63 ms, the same 17 calls |

The final build (with the transport tuning) gave the same four checksums again (4B decode
170.0-171.2 tok/s, profiled step 6.68 ms). Before and after interleaved on the 0.8B batch bench,
two rounds: before 676-686 / 1250-1277 / 1884-1891 / 1737-1746 tok/s for batches of 1 / 2 / 4 / 8,
after 682-688 / 1265-1275 / 1880-1882 / 1746-1755.

Clusters on the one GPU (RTX 5090), workers started with `--tp-local` and reached over Windows
loopback TCP (8 stripes), `scripts/tp-check.ps1`, 2026-12-02. *Greedy* is the chat prompt "Explain
in two sentences why the sky is blue.", 60 greedy tokens on the single engine and on the cluster;
*top logit* is the largest difference of the chosen token's logit over them. With the defaults
(BF16-rounded prompt GEMMs, FP16 KV) a different split rounds differently; with
`AMQL_GPU_PREFILL=f32 AMQL_KV_FORMAT=f32` the logits agree to the printed 1e-4.

| Model | Nodes (`--tp-local`, `--tp-capacity`) | Greedy, defaults | Top logit, defaults | Exact prefill, f32 KV | bench pp64 / tg128, tok/s | Exchange, µs (decode) |
|---|---|---|---|---|---|---|
| qwen3.5-0.8b (single engine: 14,000 / 660) | 2 (`0`) | 60/60 | 0.026 | | 1,003 / 49.9 | 315 |
| | 3 (`0,0`) | 60/60 | 0.020 | | 732 / 43.9 | 402 |
| | 3 (`0,0`, `-,2,1`: workers 0.10 and 0.05 GB) | 60/60 | 0.031 | | 1,527 / 76.2 | 430 |
| qwen3.5-4b (single engine: 6,200 / 170) | 2 | 60/60 | 0.020 | | 617 / 34.5 | 375 |
| | 3 | 60/60 | 0.013 | | 425 / 28.8 | 482 |
| | 3 uneven (`-,2,1`) | 60/60 | 0.061 | 60/60, 1e-4 | 728 / 46.6 | 482 |
| gemma-4-26b-a4b-nvfp4-gptq (routed experts whole, NVFP4 slices) | 2 | 60/60 | 0.43 | 30/30, 0 | 474 / 41.0 | 423 |
| | 3 | 57/60 | 0.43 | 60/60, 1e-4 | 352 / 33.1 | 505 |

Batches work as on one engine; the 4B over two nodes: 31.9 / 61.2 / 109.5 / 174.3 tok/s for 1 / 2 /
4 / 8 sequences (one engine: 172 / 323 / 579 / 690).

**Where an exchange's time goes** (`AMQL_TP_TIMING=1`, the 0.8B over two nodes, a decode step's
1-row exchange): the coordinator waits ~110 µs for its own queued kernels before the input can
leave (the sync before the copy out), then ~260 µs for the partial, of which the worker spends
~170 µs launching and running its uncaptured kernels and ~45 µs each way is the link. A 512-row
prompt exchange (2 MB each way): ~2 ms on the wire each way, ~3.6 ms of compute.

So a distributed decode step on one machine is bound by launches and round trips, not by the wire:
the next steps are capturing each node's operators between exchanges as graphs (the design's known
next optimisation; it would take most of the ~170 µs and ~110 µs above) and a lower-latency link
(RDMA, or TCP writes posted on the caller's thread, see [cluster.md](cluster.md#not-done-yet)).
A 4-to-26B model gains nothing from splitting over one GPU, which is what these runs are for: the
same code spreads a model that does not fit one card over several.

**Tests on the GPU** (`TensorParallelGpuTests`, in-process nodes over loopback): qwen3 over 2, 3
(one node with no attention heads) and uneven nodes, qwen3_5-gdn (linear attention whole on a
worker, the output gate cut per head), llama-bias (biases added once), gemma4-moe (routed experts
beside a dense FFN, whole), qwen3 at NVFP4; for each, prompts of 5 and 700 tokens (two chunks), 4
greedy steps, mark and rewind, a 3-row verify and accepting 2, a batch of 3, a `DecodeSession` over
the cluster, refusals; all within 2e-3 of the single engine at exact prefill and f32 KV.

The same GPU test set run together (`GpuEngineTests` after `KvPagingTests`/`KvFormatTests` in one
process) fails 43 tests with a sticky illegal address in `ministral` on the design's base commit as
well as here; each class passes alone. That is an existing isolation problem between those tests,
not this work.

## Training, built (2026-12-02)

`amql-cli train <container> … --tp host:port[,…] | --tp-local d|cpu[,…] [--tp-key K]
[--tp-capacity GB[,…]] [--tp-plan]` trains across `tp-worker` processes (a worker trains on
`--train-device auto|cpu|cuda`); `train check … --tp-local …` compares the gradients across the
nodes with one node's and prints which operators divide. The invariants, the wire, the order of a
step, the tests and their tolerances, and what is not verified are in
[tensor-parallel-training-review.md](tensor-parallel-training-review.md). In short:

- the coordinator's tape has one operation per exchange (`TrainCluster.Pending`); each worker
  keeps a tape per recorded operator until its backward; recomputation, accumulation, `--freeze`
  and `--train-only` (applied by every node from the same patterns), and evaluation work as on one
  node;
- the capacity plan is `ShardPlanner` with training costs (16 bytes an element trained, 4 frozen;
  no KV); activations are not planned;
- a step sums each node's Σg² for the clip and the finite check, and every node applies the
  coordinator's clip scale, learning rate and bias corrections; a non-finite step is dropped on
  every node;
- checkpoints are the single-node files (every weight and moment whole, assembled by the
  coordinator) plus `shard-plan.json`; a resume needs the same plan;
- the export is one ordinary patch.

Deviations from the design above: **every layer norm stays on the coordinator, including a routed
FFN's on a worker** (inference sends such a worker the residual; training sends it the normed
input, and the residual too when the experts sit beside a dense FFN), so no layer norm is held by
two nodes; **per-head q/k norm weights of a divided attention are replicated** (each holder has
them whole; their gradients are summed into the lowest holder before the clip and its value and
moments copied to the others after the step), which the design did not mention; **each node's
state crosses the wire to the coordinator for a checkpoint** rather than being written by each
node, so the checkpoint is one atomic directory in the single-node format and works without a
shared file system.

## Not in the first version

Finding nodes automatically (addresses are given to the API; the key decides who may be joined);
encrypted links; dividing routed experts and linear attention inside a layer; visit plans; CPU inference workers;
weights streamed to a node without the container; a shared-memory link for local workers; captured
graphs between exchanges; half-precision activations on the wire.
