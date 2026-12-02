# Tensor parallelism

**Status (2026-12-02):** inference is built — the split, capacity planning, the node service
and command line, and the distributed engine (see [Built](#built-2026-12-02) at the end for what
exists, what deviates from this design and what was measured). The server routes are separate
work; training is not started.

| Section | Status |
|---|---|
| The split | done (`ShardPlanner`, `ShardSlicer`, `WeightLoader.WithSlices`) |
| Capacity | done (`ShardPlanner.Build`, `ShardPlan`, `--tp-plan`) |
| Nodes and transport | node service and command line done (`TpNode`, `TpCluster`, `tp-worker`, `--tp`, `--tp-local`); the `amql-server` routes are separate work |
| Inference | done, uncaptured steps (as planned for the first version) |
| Training | not started |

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

## Not in the first version

Finding nodes automatically (addresses are given to the API; the key decides who may be joined);
encrypted links; dividing routed experts and linear attention inside a layer; visit plans; CPU inference workers;
weights streamed to a node without the container; a shared-memory link for local workers; captured
graphs between exchanges; half-precision activations on the wire.
