# Tensor-parallel training: a reviewer's guide

This is for someone checking the tensor-parallel training code line by line. It says what each
node owns, what crosses the wire and when, the order of a step, where each rule is enforced, which
test checks it and with what tolerance, and — as plainly — what is not checked. The design is
[tensor-parallel.md](tensor-parallel.md) ("Training"); single-node training is
[training.md](training.md).

A wrong gradient or optimiser update still gives a falling loss, so nothing below relies on "it
trains". What each kind of check is independent of, precisely:

- **Single-node training on the same batch** shares the operator code (`TrainableModel`'s
  `Mixer`, `DenseFfn`, `RoutedFfn`, the backends' kernels) with the distributed run. It is
  independent of the *distribution layer* only (slicing, the exchange, the replicas, the step's
  hooks, assembly), and is the check for that layer; it cannot catch an error in an operator that
  both runs share.
- **Central differences of the distributed loss** are independent of every backward kernel and of
  the exchange's backward: they check the distributed gradient against the distributed forward.
  They do not check the forward itself (single-node training and, for the forward, the runtime's
  logits in `TrainArchTests` do).
- **An unbroken run** (pause/resume, a lost node) checks that a resumed distributed run is the same
  computation as an unbroken distributed one.
- **Given identical gradients**, the optimiser step on every node is compared bit for bit with
  single-node training's (`Apply_Is_Bit_Identical_To_One_Node_Given_The_Same_Gradients`).

## The pieces

| File | What it is |
|---|---|
| `src/Amql.Train/Model/TrainableModel.Shard.cs` | A node's shard as a `TrainableModel`; the coordinator's layer loop across nodes (`ShardHidden`, `ShardLayer`, `Exchange`); one operator over a node's share (`Operator`, `WorkerOperator`) |
| `src/Amql.Train/Distributed/TrainCluster.cs` | The coordinator: forming, the weight catalogue and its checks, requests, the exchange operation (`Pending`), reading and writing one weight on one node, assembling whole weights |
| `src/Amql.Train/Distributed/TrainCluster.Step.cs` | Σg² across workers, the step on every worker, replicas copied |
| `src/Amql.Train/Distributed/TrainCluster.State.cs` | Checkpoint entries (whole weights), restore, export |
| `src/Amql.Train/Distributed/ShardWorker.cs` | A worker: its shard, its open tapes, the request loop |
| `src/Amql.Train/Distributed/ShardWire.cs` | The request kinds and their headers |
| `src/Amql.Train/Distributed/TrainShard.cs` | Refusals, the planner's training costs, each node's plan, coverage for `train check` |
| `src/Amql.Train/Model/Parameters.cs` | `LoadSlice`: a parameter that is a slice of the stored tensor |
| `src/Amql.Train/Training/Trainer.cs` | The hooks: zero, reduce, norm, step, checkpoint, restore, export |
| `src/Amql.Inference/Distributed/TpNode.Training.cs`, `TpTraining.cs`, `TpTrainChannel.cs` | The node service's training membership (the inference handshake, then a channel) |
| `src/Amql.Cli/Program.TrainParallel.cs` | `train --tp/--tp-local`, `train check --tp…`, `tp-worker --train-device` |

No native kernel, nothing in `src/Amql.Server`, and nothing in the inference engine
(`GpuEngine*`) changed. In the inference node service and the CLI, additively:

- `src/Amql.Inference/Distributed/TpNode.cs`: the class is `partial`; `TpNodeOptions.Training`
  (TpNode.cs:63); in `Serve`, a join whose `Kind` is `train` is handed to `ServeTraining`
  (TpNode.cs:209-214), before the inference join's patch receive and checks; `TpJoin` gains `Kind`,
  `Training`, `MessageBytes`, `IdleSeconds`.
- `src/Amql.Inference/Distributed/TpCluster.cs`: the class is `partial` (TpCluster.cs:89); the
  training connect (`ConnectForTrainingAsync`, which reuses `ConnectAllAsync`) is in
  `TpTraining.cs`.
- `src/Amql.Cli/Program.TensorParallel.cs`: `StartLocalWorkers` takes extra arguments; `tp-worker`
  sets `Training` and, with `--train-device cpu`, offers the host's memory by default.

## What each node owns

- **Node 0, the coordinator**, holds `ShardSlicer`'s node-0 plan unchanged
  (`TrainShard.Slice`, TrainShard.cs:113): the embedding (and its norm), **every layer norm**, the
  final norm, the head, the residual stream and the loss; plus its own share of each operator, as
  the plan gives it (possibly none). Its optimiser state is for those weights only.
- **A worker** holds only its share of the operators: the slicer's plan for that node with every
  layer norm, the layer scale, the embedding and the head removed (TrainShard.cs:113-136). Its
  weights, their gradients and both AdamW moments; nothing else. It never sees the residual except
  as the second input of experts that sit beside a dense FFN (below).
- **A divided operator's weights** are slices of the stored tensor (`Parameters.LoadSlice`,
  Parameters.cs:159): Q/K/V (and the output-gate rows beside each head's query rows), gate and up,
  and their biases by rows; O and down by columns. A bias that is added once (O's, down's) is held by
  the node holding the operator's first unit (`ShardSlicer`), so it is added exactly once.
- **Replicated weights.** A divided attention's per-head q/k norm weights are inside the operator
  and every node holding part of it has them whole. These are the only weights held by more than one
  node. `TrainCluster.Catalog` (TrainCluster.cs:272) finds them (a key held whole by more than one
  node, TrainCluster.cs:312) and makes the lowest-numbered holder the **owner**.
- **No node holds more than its share.** The catalogue check (TrainCluster.cs:272-345) refuses to
  form unless, for every weight, its trained/frozen state is the same on every holder, it is held
  either whole or as slices (never both), and its slices lie on one axis, are disjoint and cover the
  axis exactly (TrainCluster.cs:339).

Tests: `Each_Node_Holds_Exactly_Its_Slices` (every node's copy is bit for bit the slice of the
weight single-node training loads; assembled, the whole; the embedding, head, final norm and every
layer norm only on node 0 — norms *inside* an operator, such as the experts' own norms beside a
dense FFN, go with the operator to its one holder), `Selections_Apply_On_Every_Node` (each holder's
trained flag is the selection's).

## Routed experts on a worker (a deviation from inference)

Inference sends a worker that holds a routed FFN whole the residual and lets it apply the FFN's
pre and post norms (so those norms are held twice). **Training keeps every layer norm on the
coordinator**: the worker is sent the normed input, and returns the FFN's branch before the post
norm, which the coordinator applies. When the experts sit beside a dense FFN (the router reads the
residual) the residual is sent as a second input. `ShardLayer` (TrainableModel.Shard.cs:127) is
`Layer` line for line with only the mixer and the FFN replaced by `Exchange`, and `Operator`
(TrainableModel.Shard.cs:200) is the same FFN dispatch as `Layer`; so a layer computes the same
function on any split. Test: `gemma4-moe` in `Gradients_Match_Single_Node_Cpu` asserts that a
worker holds a routed FFN whole, and its gradients and central differences pass.

## The wire

Joining is the inference handshake (`TpCluster.ConnectForTrainingAsync`: the shared key proved
both ways, the build and the container identity in the query, then a join whose `Kind` is `train`;
TpNode.cs:209 hands it to `ServeTraining`, TpNode.Training.cs:19). A training join gets the same
computation checks as an inference join (TpNode.Training.cs:33-55): the build, the container's
identity, its system graph (as trained) and the settings that change a node's arithmetic
(`TpComputation`); a weight patch or a context extension on a training join is refused. The worker
builds the training shard plan itself from the coordinator's capacities and selection patterns and
refuses unless its fingerprint equals the coordinator's (ShardWorker.cs:90). Then a
`TpTrainChannel` (two-sided messages, one send and one receive buffer each side of
`max(16 MiB, 2 × rows × hidden × 4)`, a larger message refused by name) carries strict request and
reply. Every request is answered by exactly one `Ok` or `Error`; after an error a worker answers
every later request with the same error (ShardWorker.cs:126-170). Training does not use main's
`PatchChunk` messages, the device gate or `MakeRoom` (amql-server's).

### Matching answers to requests

Every frame carries a sequence number and, on an answer, the kind of the request it answers
(TpTrainChannel.cs). The coordinator numbers each request to a worker; the worker's `Ok` or `Error`
echoes the request's kind and number. `Post` (TrainCluster.cs:394) refuses to send while that
worker's previous answer is unread; `Answer` (TrainCluster.cs:420) refuses an answer to anything but
the outstanding request, by kind and number. Either refusal fails the cluster. Every entry point
(the exchange's begin, end and backward; `BeginPass`; `ZeroGrads`, `Choices`, `ReduceReplicated`,
`SumSquares`, `Apply`; `Read`, `Write`, `Assemble`; `Restore`, `ExportPatch`) runs under `Guard`
(TrainCluster.cs:374): it refuses on a failed cluster, and any exception out of it fails the
cluster (`Fail`, TrainCluster.cs:370); the coordinator's own part of an operator, computed while the
workers' answers are unread, fails it too (TrainableModel.Shard.cs:181). A failed cluster refuses
every later call and is released by closing the links. Tests:
`A_Failure_In_The_Coordinators_Own_Part_Fails_The_Cluster`, `A_Mismatched_Answer_Is_Refused`
(wrong kind; wrong number), `A_Node_Of_Another_Build_Refuses_A_Training_Join`.

| Request | When | Payload out | Answer |
|---|---|---|---|
| `Params` | once, when forming | — | the worker's weights (key, shape, slice, trained) |
| `BeginPass` | start of every forward pass (`ShardHidden`) | — | rewinds replayed expert choices |
| `Forward` | each operator a worker holds part of, each pass (twice per micro-batch under recomputation) | the operator's input rows (1 or 2 inputs), f32 | the partial, f32; whether the worker kept a tape |
| `Backward` | that operator's backward on the coordinator's tape, to the workers that kept a tape | the gradient on the summed output | the gradient on each input the coordinator wants |
| `EndPass` | when the pass's tape is disposed | — | drops tapes never back-propagated |
| `ZeroGrads` | start of a step; after a dropped or skipped step | — | |
| `Get`/`Set` | replicated gradients (each step), replicas (each step), checkpoints, restore, export, tests | a range of one weight's value, gradient or moment | |
| `SumSquares` | each step | — | Σg² over the worker's trained weights, as double bits |
| `Apply` | each step | clip flag and scale, lr, β1, β2, ε, weight decay, both bias corrections, as float bits | |
| `Choices` | finite-difference tests | record / replay / off | |
| `Release` | when the run ends | — | the worker frees its shard |

The coordinator sends an operator's input to every holder, computes its own part while they compute
theirs, then reads the partials (`Exchange`, TrainableModel.Shard.cs:168; `Begin`,
TrainCluster.cs:504; `Pending.End`, TrainCluster.cs:539).

## The exchange operation, forward and backward

`Pending.End` (TrainCluster.cs:541) sums the workers' partials on the host in node order (f32),
uploads the sum, and records **one tape operation** for it. Its output wants a gradient exactly when
a holder kept a tape; a worker keeps one only when its tape records (`ForwardHeader.Record` is the
coordinator's `tape.Recording`) and its output wants a gradient (an input the coordinator wants a
gradient for, or a trained weight on that node) (ShardWorker.cs:267). This mirrors a local
`Linear`, whose output wants a gradient when its input or its weight does.

Its backward (TrainCluster.cs:583) sends the output's gradient to the holders that kept a tape;
each back-propagates its kept tape from that gradient (its weight gradients add into their
persistent ones) and returns the gradient on each wanted input (ShardWorker.cs:309); the coordinator
sums those in node order and adds them into the inputs' gradients. The coordinator's own part is
ordinary operations on the same tape, added to the workers' sum with `Ops.Add` (own first).

Recomputation: the first, unrecorded pass sends `Record = false` (workers keep nothing); during the
backward the segment runs again on a recording tape, which sends `Record = true`, and immediately
back-propagates it. A worker refuses a second recorded forward of the same operator without a
backward between (ShardWorker.cs:277). Without recomputation all operators are recorded first and
back-propagated in reverse order. `EndPass` drops any tape a pass did not back-propagate (as local
training's tape disposal drops unrun entries).

Tests: `Gradients_Match_Single_Node_Cpu` (both recomputation settings, a second micro-batch
accumulated), `Selections_Apply_On_Every_Node` (including an operator whose input wants no gradient
but whose weights do, and one that wants no backward at all), `Gradients_Match_Central_Differences_On_Every_Node`.

## The order of a step

`Trainer.Run` (Trainer.cs), with `cluster = model.Cluster` (null for single-node training, where
none of these lines does anything):

1. zero the coordinator's gradients, then every worker's (Trainer.cs:220);
2. for each micro-batch, `model.Step`: the forward pass across the nodes and its backward
   (gradients accumulate on every node);
3. `ReduceReplicated` (Trainer.cs:248, TrainCluster.cs:666): each replicated weight's gradient is
   summed over its holders in node order into the owner and **zeroed on the others**, so the norm
   counts it once and a second call (or more micro-batches before one) still counts each
   contribution once;
4. the norm: the coordinator's Σg² (its weights, in its order) plus each worker's Σg² (node order)
   (Trainer.cs:250, TrainCluster.Step.cs:8); a non-finite norm or loss skips the step on every node
   and zeroes every node's gradients (Trainer.cs:255);
5. the clip scale `(float)(clip / norm)`, computed once on the coordinator; the coordinator clips
   and steps its own weights, then `Apply` sends the same float bits (clip flag, scale, lr, β1, β2,
   ε, weight decay, both bias corrections) to every worker, which runs the same kernels per weight
   (`Axpby` then `AdamW`, ShardWorker.cs:339) (Trainer.cs:281);
6. each replicated weight's value and both moments are copied from its owner to the other holders
   (TrainCluster.Step.cs:27), so replicas stay identical whatever backend each holder runs.

The learning-rate schedule, warm-up and weight decay are computed once, on the coordinator, by
the unchanged code.

Tests: `Steps_Match_Single_Node` (four steps, clipping every step, weight decay, warm-up,
accumulation of two micro-batches, evaluation; losses, norms, weights and both moments against
single-node training; replicas bit-identical; qwen3, qwen3_5-gdn, llama-bias, mixtral, and
gemma4-moe with AdamW ε = 1e-4, see "AdamW and small gradients" below),
`Apply_Is_Bit_Identical_To_One_Node_Given_The_Same_Gradients` (weight decay 0.5, clipped, two steps),
`Updates_With_Large_Weight_Decay_Match_Single_Node` (weight decay 0.5; each weight's update over the
run compared relative to the update's own size), `A_Non_Finite_Step_Is_Dropped_On_Every_Node` (the
loss itself not finite), `A_Non_Finite_Gradient_On_A_Worker_Alone_Drops_The_Step_Everywhere` (a
worker's gradient made NaN after its backward, the loss finite),
`Steps_On_Mixed_Backends_Keep_Replicas_Identical`. A worker that dropped the weight decay
(mutation, re-run): the exact test fails at the first weight, the update test at 0.56–0.60 of the
largest update (tolerance 0.03), `Steps_Match_Single_Node` on 4 of 5 models.

## Checkpoints, resume, a lost node, export

- **Checkpoint** (Trainer.cs:383-400): the coordinator assembles every trained weight and both
  moments whole from the nodes (`TrainCluster.Entries`, TrainCluster.State.cs:32; `Assemble`,
  TrainCluster.cs:789) and writes the same files single-node training writes, plus
  `shard-plan.json`; the directory is written and renamed atomically as before. **Deviation from the
  design**: nodes do not write their own state; it crosses the wire to the coordinator, which
  works without a shared file system and keeps one atomic checkpoint, at the cost of moving every
  node's state (12 bytes a trained element) over the links and holding one whole weight at a time
  in the coordinator's host memory.
- **Resume**: the run is planned on the checkpoint's capacities (`ResumePlan`,
  `ResumeCapacities`, TrainCluster.cs:231; the CLI passes the checkpoint's `shard-plan.json` on
  `--resume` unless `--tp-capacity` is given), after checking that it has as many nodes and that
  each offers at least what that plan gives it (each refusal names the counts, or the node, its
  offer and its need, and `--tp-capacity`); the plan built must have the checkpoint's fingerprint
  (TrainCluster.cs:161). `Restore` (Trainer.cs:464) refuses a checkpoint without a shard plan or
  with another fingerprint, naming both plans' nodes and capacities; a single node refuses a
  checkpoint with a shard plan (Trainer.cs:493). Every node is sent its part of each weight and
  moment (TrainCluster.State.cs:40).
- **A lost node**: the coordinator's next request to it fails; the run stops with a `TpException`
  and nothing more is written or applied (a checkpoint in progress is left as `.partial`, which
  `latest.json` never points at). The surviving nodes' state at the last finished step cannot be
  completed without the lost node's, so the run resumes from **the last checkpoint**, not the last
  finished step. The CLI says which (Program.Train.cs).
- **Export** (`TrainCluster.ExportPatch`, TrainCluster.State.cs:65): every trained weight
  assembled whole, minus the container's stored values, as one ordinary patch.

Tests: `Pause_And_Resume_Across_Nodes_Is_Exact` (qwen3, mixtral, gemma4-moe: a PAUSE after step 2,
the cluster released, a new one formed and resumed: every loss, weight and moment bit-identical to
an unbroken run; another split and a single node both refuse the checkpoint; the ordinary `train
export` reads it), `A_Resume_Plans_On_The_Checkpoints_Capacities` (nodes offering more and in other
proportions: planned on their offers the resume is refused with both plans named, on the
checkpoint's capacities it ends bit-identical; fewer nodes and a node offering too little refused by
name), `A_Lost_Node_Ends_The_Run_At_The_Last_Checkpoint` (a worker leaves after step 2, while step
2's checkpoint is being written: the run throws, `latest.json` still names step 1, a resume from it
ends bit-identical), `A_Node_Lost_During_Apply_Resumes_From_The_Last_Checkpoint` (a worker dies
before answering its second `Apply`, after the coordinator stepped its own weights: the run throws,
the step-1 checkpoint is byte-identical to an unbroken run's, a resume ends bit-identical),
`Exported_Patch_Equals_Single_Node_And_Serves` (patched weights within 1e-4 of the weight, the deltas
themselves within 3e-2 of the delta, served logits within the runtime rule).

## Single-node training is unchanged

`TrainLocalIdentityTests.Local_Training_Is_Bit_Identical_To_The_Base_Commit`: four runs on the
managed backend (qwen3 recomputed with clipping; qwen3_5-gdn kept, with a frozen embedding;
qwen2_moe; mixtral), four steps each, two micro-batches a step, weight decay, warm-up and
evaluation. The fixture `tests/Amql.Tests/fixtures/train-local-identity.json` holds every step's
loss and gradient norm as the bits of the double and a SHA-256 of the bits of every trained weight
and both moments after the run. It was written by that test, on the base commit 2ee3fab, in the
first commit of this work, before any training code changed (and written twice, identical). It was
run and passed on each commit that changes the training path (LoadLayer, the exchange, the step, the checkpoints) and on the final tree. This is sound for the managed backend because every tensor of these models
is under the backend's 16,384-element split, so each reduction is one ordered sum and the run is
deterministic. The CUDA backend is not covered by it (see below).

What the local path now executes differently, by reading the diff: `LoadAll`'s loop body moved
into `LoadLayer` (same calls, same order); `Hidden` has an early return taken only when the model
is a shard; `Trainer.Run` gained `cluster?.…` calls and keeps `Math.Sqrt(squares)` (the same
double); `clip`/`clipScale` locals; `Save`, `SaveWeightsOnly`, `Restore` and `ExportPatch` take the
old branch when the model is not a shard (and `Restore` now refuses a checkpoint that has a shard
plan). `ParameterSet`'s existing constructor is unchanged; slices come only through the new one.

## Tolerances

The only legitimate difference between a distributed and a single-node computation is the order
of sums: partials added over nodes, a divided product's inner sum in pieces, the norm's Σg² over a
different grouping.

| Check | Tolerance | Why |
|---|---|---|
| Gradient of each trained weight vs one node, same backend (`GradTolerance`) | 1e-4 × the weight's largest \|gradient\| + 1e-7 | the n·u bound for a recursive f32 sum: inner dimensions up to 128 in these models and a backward chain about ten products deep: 6e-8 × 128 × 10 ≈ 8e-5 |
| Loss vs one node, same backend | 1e-5 relative | the same bound on logits, the loss summed in double |
| Gradient, distributed with one device node vs one node on either backend (`CrossBackend`) | 5e-4 × largest \|gradient\| | the summation-order bound (8e-5 for four layers, ~1.5e-4 for gemma4-moe's six with experts) plus a few ulps of difference in exp, tanh and sigmoid between backends; observed 2.8e-6 to 1.3e-4 |
| Weights, moments, patched weights after steps | 1e-4 × the weight's largest \|value\| + 1e-6 | as gradients; see AdamW below |
| A weight's update over a run (after − before), a moment, a patch's delta (`UpdateTolerance`) | 3e-2 × that update's (moment's, delta's) own largest \|value\| | empirical, not a bound: see AdamW below. Observed 2.8e-3 to 1.0e-2; a worker without weight decay is off by 0.56–0.68 |
| The optimiser step given the same gradients | bit-identical | the same kernels per element on the managed backend |
| Loss and gradient norm per step | 1e-4 relative | |
| Central differences | 2e-4 + 3e-2 × \|numeric\|, retried with a ten-times step, at most max(1, 1%) failures | `TrainArchTests`' rule, unchanged |
| Resume, lost node | bit-identical | the same distributed computation in the same order |
| Served logits from the exported patch | 5e-4 + 1e-4 × \|logit\| | `TrainArchTests`' rule for a served patch |
| `train check --tp` on a real model | 1e-3 × largest \|gradient\| per weight, loss 1e-4 relative | wider inner dimensions (up to 3,584) and depth (24 layers): the same n·u bound is ≈1e-2 worst case |

**AdamW and small gradients.** AdamW's update m̂/(√v̂ + ε) is scale-free in the gradient, so an
element's update carries its gradient's relative error, ~1e-6·max|g|/|g_i|, without bound as
|g_i| → 0 (in the extreme a sign flipped by rounding moves it by 2·lr a step). Relative to the weights
this stays within 1e-4; relative to an update or a patch's delta (about a learning rate in size)
the runs differ by up to ~1% (observed 0.36%, 0.72%, 1.03% of the deltas), which is why
`UpdateTolerance` is 3e-2 and empirical. The update rule itself is checked exactly by giving every
node the same gradients. On gemma4-moe with the default ε = 1e-8, elements whose gradient is about
ε in size (|g| < 3e-8, where the two runs' rounding of g is as large as g) were up to 1.25e-3 apart
after one step, with no expert choice changed (1,440 checked) and gradients within 8.4e-5 given the
same weights; that put the step-2 gradient norms 3.4e-4 apart, beyond 1e-4. So
`Steps_Match_Single_Node` runs gemma4-moe with ε = 1e-4 (the update's sensitivity lr·δg/ε then
bounded); the default-ε difference is this paragraph's measurement, not an assertion.

### Observed (CPU + CPU, managed backend on every node; 2026-12-02)

| Model | Nodes (capacities) | Worst gradient Δ / largest \|g\| | Loss Δ |
|---|---|---|---|
| qwen3 | 2 (1,1) | 2.5e-6 | 1.8e-7 |
| qwen3 | 3 (1,1,1), one node with no attention | 2.9e-6 | 1.3e-7 |
| qwen3 | 2 (3,1) | 2.1e-6 | 8.4e-8 |
| qwen3_5-gdn | 2 (1,1) | 1.9e-6 | 7.0e-8 |
| qwen3_5-gdn | 3 (0.6,1,1), linear attention whole on workers | 2.1e-6 | 2.1e-7 |
| llama-bias | 2 (1,1) | 2.6e-6 | 1.9e-7 |
| gemma4-moe | 3 (1,1,1), routed experts whole on a worker | 2.9e-5 | 1.2e-6 |
| mixtral | 2 (1,1) | 2.6e-6 | 2.8e-7 |

Central differences, 0 of 168 (qwen3), 170 (qwen3_5-gdn), 230 (llama-bias), 548 (gemma4-moe), 182
(mixtral) probes outside tolerance, on every node. Four steps: weights within 6.4e-5 (absolute),
first moments 4.8e-8, second 2.6e-10; losses within 7.1e-6.

### Observed with the device (RTX 5090; 2026-12-02)

In-process, one node on CUDA and the others managed (`TrainTensorParallelCudaTests`), worst
gradient difference relative to the weight's largest gradient, against single-node training on the
managed / on the device backend: qwen3 (1,1) device coordinator 4.1e-6 / 4.3e-6, managed coordinator
with a device worker 3.0e-6 / 5.3e-6; qwen3_5-gdn (0.6,1,1) device coordinator 2.8e-6 / 1.1e-5;
qwen3_5-gdn (0.6,1) device worker 1.1e-5 / 4.4e-6; gemma4-moe (1,1,1) device coordinator 6.5e-5 /
1.3e-4 (tolerance 5e-4). Four steps with a device coordinator and two managed workers: losses within
6e-7, replicas bit-identical on both backends.

Worker processes, `containers/qwen3.5-0.8b` (24 layers: 18 linear attention whole, 6 softmax
attentions divided by KV-head groups, 24 dense FFNs of 3,584 rows divided; 752 M weights):

| Run | Result |
|---|---|
| `train check … --tp-local 0` (device coordinator, a device worker process on the same GPU; 18 tokens) | loss 2.963500 vs 2.963501; 320 of 320 weights' gradients within 1e-3, worst 1.4e-5 of the weight's largest gradient |
| `train check … --tp-local cpu --tp-capacity -,1.5` (a managed worker holding 43 M weights) | loss 2.859794 vs 2.859792; 320 of 320 within 1e-3, worst 8.6e-6 |
| `train … --steps 4 --batch 2 --accumulate 2 --seq-len 128 --tp-local 0` against the same without `--tp-local` (data: docs/training.md) | the four losses equal to the four places printed (4.1224, 4.4728, 3.7234, 4.4011) and the gradient norms to three; step-4 checkpoint weights within 1.7e-5 and moments within 1.9e-5 of each weight's largest value (1.6e-6 absolute); patches within 1.6e-6 absolute (up to 7% of the embedding's largest *delta*, on elements of tiny delta: AdamW, above) |

`train … --tp-local 0 --save-every 2`, paused (PAUSE) after step 3, then `train --out … --resume
--tp-local 0`: planned on the checkpoint's capacities (the same plan) and finished; step-4 weights
within 2.5e-6 and moments within 1.2e-5 of each weight's largest value of the unbroken distributed
run (not bit-identical across processes on the device). `--tp-plan` printed the plan and wrote
nothing; `--tp-capacity 9,4` planned and trained on 9 GB and 4 GB. After merging main (7043bf8),
`train check … --tp-local 0` again: 320 of 320 within 1e-3, worst 1.4e-5.

Speed: the distributed run took 1.5–2.6 s a step against 0.2 s on one node (the worker on the same
GPU, every exchange through host memory and loopback TCP, uncaptured, no backward overlap). On one
GPU this is a correctness configuration, not a speed-up.

The local `train check` probe of `17.linear_attn.A_log[15]` with the second prompt is outside its 5%
(analytic −0.00285, numeric −0.00305); that check is single-node code unchanged by this work, and
the gradient across the nodes agreed with the single-node one to 8.6e-6.

## Not verified, and known limitations

- **CUDA on every node in one process is not tested**: the training kernels keep one native context
  per process, so in-process tests put one node on the device and the others on the managed
  backend (both ways). Device on every node is exercised only through worker processes
  (`train check --tp-local` and `train --tp-local`), see the measured runs above. The device tests
  are reported as skipped without a device; `AMQL_TEST_REQUIRE_GPU=1` makes them fail instead.
- **A full CLI training run with a managed (`cpu`) worker** was not run; `train check` with one was.
- **gemma4-moe's multi-step trajectory with the default AdamW ε** differs from single-node training
  beyond 1e-4 by step 2 (above); it is measured, not asserted.
- **Resuming on the device across processes** matched the unbroken run within 2.5e-6, not bit for
  bit; bit-identical resume is checked on the managed backend.
- **The CUDA backend's bit-identity** to the base commit is not checked (the fixture is managed
  backend only).
- **Activation memory is not planned**; the planner counts weights, gradients and moments (16
  bytes a trained element, 4 frozen), and counts norms and biases at its own fixed 4 bytes an
  element (an under-count of 12 bytes an element for a trained norm or bias).
- **A lost node loses the steps since the last checkpoint** (above). There is no heartbeat: a worker
  waits up to `WorkerIdle` (30 minutes by default; at least the node's own `--timeout`) for the
  next request; a coordinator waits `ReplyTimeout` (10 minutes) for an answer. A dropped link is
  seen at once.
- **No overlap in the backward**: the exchange's backward waits for the workers before the
  coordinator's own part back-propagates (the forward does overlap).
- **Checkpoints move every node's state over the links** and the coordinator holds one whole
  weight at a time in host memory; `Get`/`Set` of a weight larger than a channel message download
  the whole tensor once per chunk.
- **Refused**: plans that run by visit (depth loops, block residuals, row-exact operators), multi-
  stream residuals (hyper-connections) and n-gram embeddings (the slicer does not carry them),
  a starting `--patch` with `--tp` (still refused by name after the merge: main's patch transfer
  serves inference joins; for training the start patch would have to be sliced on every node and
  the export kept relative to the container, which is not built).
- **A training membership on an amql-server node** does not take the server's device gate and does
  not ask it for room (`MakeRoom`); the CLI's `tp-worker` has neither.
- **Weights the coordinator first touches during a forward pass** (a layer's output scale) are not
  in the catalogue: they are never trained (the gradient through a scalar read on the host is not
  taken, as on one node), not checkpointed and not exported; on one node the same weight makes the
  first checkpoint fail with a null first moment (a pre-existing defect: `gemma4` models cannot
  save a checkpoint on one node at 2ee3fab; it is why the identity fixture uses qwen2_moe instead).
- **Expert choices across nodes**: each node chooses its experts from its own (identical) scores; the
  choices are not differentiated, as on one node.
- Not tested: more than three nodes; a remote (other-machine) worker; RDMA links; NVFP4/BF16
  storage sliced for training (the arch-zoo models are f32; `LoadSlice` reads through the same
  widening as a whole read, which the slice test checks bit for bit only for f32); `--tf32`.
