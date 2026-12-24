# The GPU governor

Speech, replies and training can share one GPU in one server process. The governor (`GpuGovernor`, in
`src/Amql.Inference/Scheduling`) decides how much of it training may use, from what the other two need.

It sits above the CUDA rules for sharing a context (no device-wide wait while another thread records a graph:
`amql_capture_enter` in `amql_engine.cu`) and does not replace them.

## What it knows

| Input | From |
|---|---|
| Speech and transcription, waiting or running | `ModelHost.EnterAsync` / `Exit` |
| Replies queued, being read (tokens left) and answering | the batch scheduler (`BatchScheduler.Governor.cs`) |
| Cache memory the open replies will still take | `GpuEngine.CacheBytes` / `GrowthBytes`, up to each reply's planned length |
| Free device memory and the reserve for active work | the driver, and the largest `KvBounds.Floor` of the loaded models |
| Time to first token | short prompts, from queueing |
| Time between tokens | the batch's own pace, by the number of replies running together |
| Memory for weights being published | `Hold(GpuHold.Publication, bytes)` around a weight swap |

Kept conversations count as room: they leave when active work needs the memory.

## What it answers

| Condition | Share of the time | Queued at once | |
|---|---|---|---|
| `idle` | all | 100 ms | a new request waits at most about this long for training's queue |
| `replies` | none | | the default: any request open, from its arrival to its last token |
| `light` | up to `--training-share` | 40 ms | with `--training-share` |
| `latency_sensitive` | the same share | 10 ms | with `--training-share`: a first token is awaited, or tokens come late |
| `long_prompt` | none | | 4,096 tokens or more to read |
| `speech` | none | | and for 0.3 s after |
| `memory_pressure` | none | | and training is asked to free memory |
| `publishing` | none | | and training is asked to free memory |

By default inference comes first: while any request is open, batch work waits, however long that is, and the governor
wakes it the moment the last one ends, with no poll (after speech, once its 0.3 s quiet time is over, within 50 ms). A
server that is never idle never trains, and a waiting run keeps what it holds: its device memory (handed back only
under memory pressure), the engine's weights it borrows (so a LoRA apply or a container update of that model is
refused, `training_busy`, until it pauses or ends), and its clock (`--max-minutes` counts the wait). A hot LoRA run
(`/amql/adapter-runs`) waits before each of its turns the same way. What the governor is not told of does not stop it:
reading part of another node's split prompt, and shard work for a remote coordinator, open no request here.

With `--training-share F` it runs beside replies instead, as follows; memory pressure and publication come first either
way. `--training-slowdown`, `--training-pause`, `--token-target` and `--first-token-target` act only with it.

The share starts at 0.1 and moves by itself. When tokens come more than `--training-slowdown` times slower than the same
number of replies got with no training beside them, it is halved (every 250 ms, down to 0.02); otherwise it grows by
0.02. `long_prompt` and `speech` let one small unit through after `--training-pause` seconds, so a busy server does not
stop a run for good. `memory_pressure` and `publishing` do not.

## How batch work follows it

Batch work owns a `GpuPacer` and calls `Point(drain)` wherever it could stop. Most calls return at once. When its unit is
up, or the foreground changes, the pacer waits for the work's own queue (`drain`) and then for as long as the governor
says. It learns how many points make a unit from the time they took on the device.

This is what gives responsiveness. A stream's priority only orders work that is waiting: a kernel that has started runs to
its end, and so does everything already queued ahead of a request on a full device. The longest wait is the unit or the
longest single kernel, whichever is longer.

Bakes of dynamic adapters take turns between the batch's steps and keep their own `--dynamic-bake-share`, beside
replies too: they do not wait for requests.
That is deliberate: a bake is short, and the adapter it makes saves work on later requests, so it does not pause for
them as training does.

## How training follows it

A run over a loaded model (`POST /amql/training/runs/{name}` with `"over"`) on the GPU owns one pacer. Every kernel,
copy and fill the CUDA training backend queues is a point (`CudaBackend.Check`): forward, backward, the optimiser,
evaluation and checkpoints alike. The drain is `amqt_sync`, a wait for the stream the trainer queues on and no other.
The run's stop ends a wait within 50 ms, so a pause is not held up behind the foreground; what the run does after its
stop (the rest of the step, its checkpoint, the export) is no longer held back. Only the thread that set the pacer is
paced.

Its memory (`GovernedMemory`):

- After every drain it reports what it holds: its optimiser state on the device as `OptimizerState`, everything else
  (weights it trains, gradients, activations, kept blocks) as `TrainingActivations`. They show in `/amql/system`; they
  do not change the governor's decisions.
- Before it takes more memory from the driver it asks `Fits`, and when the answer is no it hands back its kept blocks
  first.
- When the governor asks for memory (`memory_pressure`, `publishing`), the kept blocks go back at once. If the device
  is still short half a second later (`Fits(0)` is false: a publication that fits leaves the state alone), the
  optimiser's state (AdamW's moments, Rowan's and SOAP-Muon's) goes to the host, and the run waits until it would fit
  again. The run is drained at that moment, so no queued kernel reads it. Each tensor comes back by itself when a kernel
  next reads it (its address is resolved at each call, as a BF16 tensor's widening is); a checkpoint reads it where it
  is. Nothing is moved while a kernel's arguments are being read (`NoStops`). Not on a device whose memory is the
  host's, where it would only move.
- `TrainPacingTests` sends the state to the host at random points of a run (AdamW with f32 and 8-bit state, Rowan,
  SOAP-Muon) and gets the unpaced run's files byte for byte. Native NVFP4 units' moments and BF16 training are covered
  by the code, not by that test.

Pacing decides when work is queued, never what it computes: over the same steps the trained weights are bit for bit
those of an unpaced run (`TrainPacingTests`). A run bounded by time (`--max-minutes`, `--save-minutes`) is not: the
waits count against its clock, so it ends, or saves, at another step.

`--training-ungoverned` turns it off, for comparison. A run of `amql-cli train` from the command line, or on the CPU, is
never paced.

`amql-cli train --profile` prints the longest single call of each kernel after the first step (from the end of the
call before, so the host's time between two calls, a checkpoint's disk writes for example, counts too). A kernel that
has started runs to its end, so the longest ones are part of what a request can wait behind, whatever the unit. On
Qwen3.5-0.8B (BF16, two sequences of 512 tokens, the upper 12 layers trained, AdamW, RTX 5090) none passes the 10 ms
unit: the head's GEMM 6.1 ms, cross entropy 4.6 ms, the delta rule's backward 3.6 ms, a fill 2.1 ms. The head's GEMM
and cross entropy grow with the tokens of a micro-batch and would pass 10 ms at about 1,700 of them; none is split,
since a GEMM split by rows may get another cuBLAS algorithm and other bits.

Its stream: every kernel, cuBLAS and cuSOLVER call, copy and memset of the trainer (`amql_train.cu`) is queued on one
non-blocking stream of its own, made at the device's lowest priority, so it neither waits for nor holds up the legacy
stream, and `amqt_sync` waits for that stream alone. A copy to or from the host waits for it, as `cudaMemcpy` did; a
free waits for it first. Weights it borrows from the engine (`GpuEngine.Frozen.cs`) are written, with the host waiting,
before they are lent, and the loan ends after `amqt_sync`. The trained bits are those of the legacy stream: four runs
(AdamW f32 and 8-bit, Rowan, SOAP-Muon) on the test model give the same files byte for byte before and after.

### Measured

Training beside replies, with the share (`--training-share 0.5`, then the default; measured before waiting for requests
was the default). One `amql-server` on the RTX 5090 (`--gpu-memory 14`), a throwaway Qwen3.5-0.8B container (BF16), two
clients each streaming one reply after another (a 40 to 400 word passage to summarise, 64 tokens out, temperature 0), 90 s a state.
The training run is in the server over the same model: two sequences of 512 tokens a step, the upper 12 layers, AdamW,
constant learning rate. Measured 2026-12-24 with the trainer on its own stream.

| State | Replies | Errors | First token p50 / p90 | Between tokens p50 / p90 / p99 | Training steps/s |
|---|---|---|---|---|---|
| No training | 1,051 | 0 | 34 / 49 ms | 2.79 / 4.57 / 19.8 ms | — |
| Training, sharing | 932 | 0 | 36 / 58 ms | 2.83 / 5.31 / 22.6 ms | 0.63 |
| Training, `--training-ungoverned` | 322 | 0 | 63 / 125 ms | 4.55 / 24.0 / 86.3 ms | 4.68 |
| No training, again | 1,012 | 0 | 35 / 52 ms | 2.88 / 4.94 / 20.3 ms | — |

Sharing, replies are close to those with no training, and training gets 13% of the steps it gets ungoverned: with
two clients always asking, the device is rarely idle, and the light share is what it has. While it trained the run held
2.0 GB of optimiser state and 9.5 GB of the rest, kept blocks included. One run of each, on one machine: not a spread.

Waiting for requests (the default), the same server and run, 90 s a state. "Busy" is the two clients above; "sparse"
is one client that waits 0.5 s after each reply, so training runs between replies.

| State | Replies | Errors | First token p50 / p90 | Between tokens p50 / p90 / p99 | Training steps/s |
|---|---|---|---|---|---|
| Busy, no training | 1,060 | 0 | 33.5 / 48.6 ms | 2.78 / 4.55 / 19.3 ms | — |
| Busy, training | 1,065 | 0 | 32.5 / 50.1 ms | 2.82 / 4.60 / 18.7 ms | 0.10 |
| Sparse, no training | 148 | 0 | 26.0 / 42.1 ms | 1.71 / 2.71 / 6.84 ms | — |
| Sparse, training | 145 | 0 | 29.6 / 78.0 ms | 1.69 / 2.34 / 6.72 ms | 4.17 |

Busy, replies are as fast as with no training, and training gets only the gaps between replies. Sparse, it trains at 89%
of the 4.68 steps/s it gets alone and ungoverned; the time between tokens is unchanged, and the first token is slower
at p90 (42 to 78 ms): a request that arrives while training has queued its unit (up to 100 ms when idle) waits for it.

Engine streams at the highest priority (now one below it, see next), the trainer's at the lowest, against all of them at the default: plain serving
(busy, no training), six runs of 90 s each, interleaved, is 983 replies on average without and 980 with, first token
p50 36 to 38 ms and between tokens p99 about 20 ms both ways. It costs nothing measurable and showed no gain either:
sparse with training, first token p90 was 78 ms without and 93 ms with, one run each: not enough to tell either way.

Three levels: micromodels (`amql_micro.cu`) at the device's highest priority, the language models and speech one below,
the trainer at the lowest. A micromodel's tick is tiny and something waits on it, so its waiting blocks go before a
language model's. Its online training shares the stream, and so the priority: the next tick waits for it. On a device with
fewer than three levels micromodels and language models share the highest.

A tick (256 agents, 16x64x64x4, training on, 200 a second) beside an engine kept busy with matrix products, RTX 5090,
three interleaved runs each way; before is the micromodels' stream at the lowest priority:

| Engine's kernels | Tick p50 / p99 before | after | Engine's products a second |
|---|---|---|---|
| about 2 ms each | 1,416 / 1,948 us | 101 / 248 us | 465 before, 465 after |
| about 0.15 ms each | 94 / 161 us | 94 / 172 us | 6,627 before, 6,580 after |

With short kernels a tick hardly waits either way. Alone it takes about 65 us.

## Weight publication

A swap that needs a second copy of the weights sets that memory aside first. If it fits only without the kept
conversations, they leave, and the swap is staged rather than written over the serving weights.

## Watching it

`GET /amql/system` has `gpu_governor`: the condition, training's share and unit, the requests, the cache memory still to
come, the room left, the memory held, the time to first token and the slowdown.

## What is not covered

- A priority orders only blocks that wait: a kernel of training's already started, and what it queued in its last unit
  (up to 100 ms when idle), still run when a request arrives. The same goes for a micromodel's tick and a
  language model's kernel that has started.
- A streamed run (`--stream`), and work a run queues from threads other than its own, are paced only at its own
  thread's kernels.
- Under pressure only the optimiser's state leaves the device. Activations of the step in progress, the weights and
  their gradients, and the frozen-layer cache stay: the run waits, holding them, until the pressure ends. A streamed
  run's state is the stream's own and does not leave. An allocation that still fails when the state comes back ends
  the run, as any out-of-memory does.
- Work that does not go through the training backend is not paced: an on-policy run's teacher and sampler run on a
  device engine of their own. The pacer measures a unit by wall time since its last drain, so after such a stretch,
  or a checkpoint written to disk between two copies, the wait it owes is that much longer.
- Training in a process of its own (a run over a container) is not governed.
- Work on other nodes of a cluster is not governed.
