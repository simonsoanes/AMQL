# Training on a remote server or cluster (design, 2026-12-09)

AMQL Studio's Train page runs `amql-cli train` on this machine. That stays the default and does not
change: no server is needed to train. For larger runs the page can instead **run the training on a
remote amql-server** (one added with *Connect to remote server*), which may spread it across nodes
with the tensor-parallel training already in `amql-cli train --tp/--tp-local`
([tensor-parallel.md](tensor-parallel.md), "Training, built"). The coordinator (the remote server's
`amql-cli train` process) already gathers every node's weights and moments into one checkpoint; Studio
then fetches the results to its own machine (the head node), where Export/"Make a model from this"
works as for a local run.

No training mathematics changes: the server only launches and supervises `amql-cli train`. So
nothing here touches src/Amql.Train or the native kernels.

## Server: `/amql/training` (src/Amql.Server/TrainingRoutes.cs)

On by default (runs live in `<folder>/<name>/`, the folder being `--train-runs <folder>`, else
`train-runs` beside `--state`, else `%LOCALAPPDATA%/amql/train-runs`); with `--no-train` every route answers
501 `no_training`. Containers are named by model-store folder name (`--model-store`, the same name
SendModelDialog uploads under), never by a path the client chooses. amql-cli is `AMQL_CLI` when set, else
the one next to the server executable, else PATH; one run at a time per server (409 `training_busy`).
All routes need the server's API key like the other `/amql` management routes. Run names:
`[A-Za-z0-9._-]{1,64}`, no `..`.

| Route | Does |
|---|---|
| `GET /amql/training` | `{ enabled, cli, runs: [RunInfo] }` |
| `PUT /amql/training/runs/{name}/data/{data\|eval}` | streams the body to `<run>/input/<data\|eval>.<ext>` (`?ext=jsonl\|txt`, default jsonl; several training files: `?index=N`, 0-based in training order, stored as `data`, `data-1`, …, all passed as repeated `--data`); answers `{bytes, sha256}` |
| `POST /amql/training/runs/{name}` | starts a run. Body `{ container, arguments: [..], tp?: {...} }` (below). Server builds `train <store>/<container> --data <run>/input/data.* [--eval …] --out <run> …arguments` |
| `POST /amql/training/runs/{name}/resume` | `train <container> --out <run> --resume` (+ the same tp block, optional) |
| `POST /amql/training/runs/{name}/pause` | writes `<run>/PAUSE` |
| `POST /amql/training/runs/{name}/stop` | kills the process tree (no save) |
| `GET /amql/training/runs/{name}` | RunInfo |
| `GET /amql/training/runs/{name}/log?from=N` | bytes of `train.log.jsonl` from byte offset N (`text/plain`, header `X-Log-Length` = file length) |
| `GET /amql/training/runs/{name}/output?from=N` | `{ next, lines[] }` of the process's stdout/stderr (in memory, last 2,000 lines, N is a line number) |
| `GET /amql/training/runs/{name}/files` | the run's result files: `[ {path, bytes} ]` (see "Results") |
| `GET /amql/training/runs/{name}/files/{**path}` | one of those files, with Range support |
| `DELETE /amql/training/runs/{name}` | removes a run that is not going |

`arguments` is checked against an allow-list of the options the Train page writes
(`--epochs --steps --lr --seq-len --batch --accumulate --eos --freeze --train-only --device --warmup
--schedule --min-lr --weight-decay --clip --eval-every --save-every --save-minutes --keep --seed
--tf32 --no-recompute --threads --max-minutes --component --data-mix`); anything else, or anything naming a
path (`--data --eval --out --patch --tp*`), is 400 `invalid_argument` naming it.

RunInfo: `{ name, state: new|starting|running|pausing|paused|finished|failed|stopped|interrupted,
container, step, totalSteps, checkpointStep, exitCode?, message?, started, nodes? }`; state comes from
the process when this server launched it, else from the run folder (as Studio's `TrainingRuns.Describe`
reads it: latest.json, state.json, the log). `new`: a run folder with inputs uploaded and nothing trained yet.

`tp` (optional; absent = the server trains alone on its own device):
`{ local: ["0","1","cpu"], nodes: ["host:port", …], capacities: [GB, …], component? }` →
`--tp-local`, `--tp` and `--tp-capacity`. Remote `nodes` are `amql-cli tp-worker`s or amql-servers'
cluster endpoints; the key is the server's own cluster key (`PUT /v1/cluster/key`), passed to the child
as `AMQL_CLUSTER_KEY`, never sent back. No key with `nodes` → 409 `no_cluster_key`.

The process is a child of amql-server at below-normal priority; stopping the server stops it (the
run then shows *interrupted* and resumes from its checkpoint). A served model and a run share the GPU:
the server does not refuse it, the page warns (GPU memory from `/amql/system`).

## Results (fetched to the head node)

The files listed by `/files`: `run.json`, `train.log.jsonl`, `latest.json`, `patch.safetensors`
(if written), and of the latest checkpoint and `best/`: `state.json`, `shard-plan.json`,
`weights.safetensors` — not `optimizer.safetensors` (moments stay on the server; a resume happens there).

## Studio

- `TrainingSettings.Target`: empty = this machine (default, behaviour unchanged byte for byte: same
  command line, same code path), else a remote server's id from `RemoteServers`.
- A **Run on** choice at the top of the Train page (GUI and TUI): *This computer* first, then each
  remote server. With a remote server: the container must be in its model store (else offer
  *Send model…*, the existing SendModelDialog); data/eval files are uploaded; **Nodes** section:
  devices on that server (`--tp-local`, from its `/amql/system` GPUs plus cpu) and cluster partners
  (`host:port`), capacities optional. A local run may also use `--tp-local` devices (this exposes the
  existing CLI option; empty = single device as today).
- The run is mirrored into the local runs folder `<runs>/<name>/` with `remote.json`
  (`{ server, run }`). `train.log.jsonl` is appended from `/log?from=<local length>` and output lines
  from `/output`, so `TrainLogReader`, `TrainingProgress`, the chart and the runs list work unchanged.
  Pause/Resume/Stop call the routes. A mirrored run in the list shows its server name and can be
  followed again after Studio restarts.
- **Fetch results** (automatic when the run finishes or pauses, and a button) downloads the result
  files into the mirror, resumable by Range, and rewrites `run.json`'s container to the local
  container folder of the same name (if Studio has it) so `train export … --bake` runs locally.
- Errors from the server are shown as its `error.message`, as the remote server page does.

## Tests

Server: routes with a fake cli (a script that writes a log and checkpoint), argument allow-list,
name checks, one-at-a-time, pause file, files listing excludes moments, Range. Studio: local command
line unchanged for default settings (golden), tp arguments, mirror log append across restarts, run.json
rewrite, remote.json round trip.
