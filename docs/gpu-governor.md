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
| `light` | up to `--training-share` | 40 ms | |
| `latency_sensitive` | the same share | 10 ms | a first token is awaited, or tokens come late |
| `long_prompt` | none | | 4,096 tokens or more to read |
| `speech` | none | | and for 0.3 s after |
| `memory_pressure` | none | | and training is asked to free memory |
| `publishing` | none | | and training is asked to free memory |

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

Bakes of dynamic adapters take turns between the batch's steps and keep their own `--dynamic-bake-share`.

## Weight publication

A swap that needs a second copy of the weights sets that memory aside first. If it fits only without the kept
conversations, they leave, and the swap is staged rather than written over the serving weights.

## Watching it

`GET /amql/system` has `gpu_governor`: the condition, training's share and unit, the requests, the cache memory still to
come, the room left, the memory held, the time to first token and the slowdown.

## What is not covered

- **The trainer does not call the pacer yet.** Until it does, a run over a loaded model competes as before.
- Training in a process of its own (a run over a container) is not governed.
- Work on other nodes of a cluster is not governed.
