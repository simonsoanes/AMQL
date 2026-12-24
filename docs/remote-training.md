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
`.train-runs` in the model store); with `--no-train` every route answers
501 `no_training`. Containers are named by model-store folder name (the store is the folder the served containers are in unless `--model-store` names one; the same name
SendModelDialog uploads under), never by a path the client chooses. amql-cli is `AMQL_CLI` when set, else
the one next to the server executable, else PATH; one run at a time per server (409 `training_busy`).
All routes need the server's API key like the other `/amql` management routes. Run names:
`[A-Za-z0-9._-]{1,64}`, no `..`.

| Route | Does |
|---|---|
| `GET /amql/training` | `{ enabled, cli, runs: [RunInfo] }` |
| `PUT /amql/training/runs/{name}/data/{data\|eval}` | streams the body to `<run>/input/<data\|eval>.<ext>` (`?ext=jsonl\|txt\|parquet`, default jsonl; several training files: `?index=N`, 0-based in training order, stored as `data`, `data-1`, …, all passed as repeated `--data`); answers `{bytes, sha256}` |
| `PUT /amql/training/runs/{name}/dataset/{data\|eval}` | a Hugging Face dataset in place of a file (`?index=N` as above): body `{ dataset }`. The server looks it up with its own token and stores only `<run>/input/<stem>.hf`, the files pinned to a commit; the trainer streams them, so the data takes no disk here ([hf-datasets.md](hf-datasets.md), "On a server"). Answers `{ dataset, commit, files, bytes, config, splits }`; 400 `dataset_unreadable` when the server cannot read it |
| `POST /amql/training/runs/{name}` | starts a run. Body `{ container, arguments: [..], tp?: {...} | dp?: {...} }` (below). Server builds `train <store>/<container> --data <run>/input/data.* [--eval …] --out <run> …arguments` |
| `POST /amql/training/runs/{name}/resume` | `train <container> --out <run> --resume` (+ the same tp or dp block, optional; a `dp` run with `sync: every:K` needs it, since each worker holds optimiser state) |
| `POST /amql/training/runs/{name}/bake` | the run's weights into the store (below, "Bake"). Body `{ as?, best?, container? }`; answers `{ name, staged, path?, files: [{path, bytes, sha256}] }` |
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
--tf32 --no-recompute --threads --max-minutes --component --data-mix --optimizer --sven-rank --sven-rtol
--sven-kappa --soap-frequency --soap-ns-steps --soap-no-sqrt --soap-max-dim --rowan-trust
--rowan-unit-gain`, and the persona options `--persona-mode --persona-share --persona-gate --persona-lambda
--persona-mu --persona-taps --persona-hold --persona-hold-gain --persona-hold-max --persona-measure-every
--persona-reextract-every`); anything else, or anything naming a
path (`--data --eval --out --patch --tp* --persona --persona-data`), is 400 `invalid_argument` naming it.

**A persona** (docs/persona-vectors.md, section 5): `PUT /amql/training/runs/{name}/persona/{path}` sends
the spec and the files of its folder (paths of up to six names of letters, digits, `.`, `_`, `-`; nothing
outside), and a start with `"persona": true` passes `--persona <the one *.persona.json at the top>` (a spec
an earlier attempt left is never taken without it). Persona options without a spec, two specs, and
`--persona-mode teacher` (local only, as `--teacher` is) are 400 `invalid_argument`; a spec that reaches
outside its folder is 400 `invalid_spec` (as for persona runs, below). **Until `amql-cli train` takes
`--persona`**, `"persona": true` and every `--persona-*` option are 400 `persona_not_supported`
(`TrainingRoutes.TrainerTakesPersona`): train ignores options it does not know, so the run would train without
the persona and not say so.

**Persona runs** (`src/Amql.Server/PersonaRunRoutes.cs`), for the Persona page's Profile, Measure, Bake and
Flag, in `<--train-runs>/.persona-runs/<name>/`, under the same supervisor (one run of any kind at a time):

| Route | What it does |
|---|---|
| `GET /amql/persona-runs` | the runs: `{ name, command, container, judge, state, exitCode, message, started }` |
| `PUT /amql/persona-runs/{name}/input/{path}` | the spec and its folder, or flag's `data.jsonl` |
| `PUT /amql/persona-runs/{name}/dataset` | flag's data as a Hugging Face dataset, streamed by the run: `{ dataset, hfToken? }` ([hf-datasets.md](hf-datasets.md), "On a server") |
| `POST /amql/persona-runs/{name}` | `{ command: profile\|measure\|bake\|flag, container, arguments[], judge?: "<server>[:model]", judgeKey?, hfToken? }` → 201 (`hfToken` reaches the child in `HF_TOKEN` only) |
| `GET …/{name}`, `…/output?from=N`, `…/files`, `…/files/{path}`, `POST …/stop`, `DELETE …/{name}` | as training runs |

The server writes the paths: the store's container, `--spec input/<spec>`, the output in `result/`
(`profile: <container>.persona-profile.json`, `measure: measure.json`, `bake: persona.safetensors`, `flag:
flagged.jsonl`). `arguments` has an allow-list per command (equal to Studio's `PersonaCommands.RemoteOptions`,
held together by a test); `judge` must be http(s) with no `user:password@` (the key goes in `judgeKey`), and its
host one the server's **`--judge-hosts`** allows (400 `judge_not_allowed` otherwise): a comma-separated list of
host names, addresses and CIDR ranges, by default the server itself only (`localhost,127.0.0.0/8,::1`).
Link-local addresses (169.254.0.0/16, fe80::/10) are never allowed; a listed name that resolves to a loopback or
private address (10/8, 172.16/12, 192.168/16, 100.64/10, fc00::/7) needs that range listed too. The server checks
at start; the run's CLI gets `--judge-hosts` and checks again on every connection, on the address it connects to
(no second lookup, so a name that re-resolves elsewhere is refused). Under `--confine` the output says only
"unreachable or refused" for a judge that fails, never its error text, reason phrase or body;
`judgeKey` reaches the child as `AMQL_JUDGE_API_KEY` only, and no inherited judge or generator key does. Exit
code 1 from measure (a failing row) is *finished*; from any other command, *failed*. A failed run's `message` is
the CLI's last `error:` line.

The uploaded spec is checked before anything runs (`Amql.Persona.PersonaPaths`): every path it names
(`neutral`, `prompts.*`, `vectors.file`, `guard.suite`, `train.data`, each trait source's `file`, `positive`,
`negative`, `probe`, `vectors`), and every file the guard suite names (a check's `cases` or `prompts`), is relative,
without `.`, `..`, a drive, a backslash, a Windows device name or a trailing `.` or space, and inside `input/`; its
name and its traits' are plain names (they become folders); `train` holds only known keys; and it names no
`judge.server` (the request chooses the judge). The check and the start happen under the run's gate, which every
upload into the run takes too: an upload while the run starts or goes, or into a run that has run, is 409, and a
start while an upload is in flight is 409 `upload_in_progress`.
Otherwise 400 `invalid_spec`. The server also passes `--confine <run folder>`, so the CLI itself refuses a spec,
a path it names, or a path option outside the run, follows no redirect from a judge or generator, and repeats
no server's error body in its output. Studio uploads every file the spec names (those outside its folder as
`files/<n>-<name>`) with a copy of the spec rewritten to them, fetches the results to where a local run writes
them (everything else under `<folder>/.remote/<run>/`, tree kept), and deletes the server's run once fetched
unless "Keep server runs" is on. A judge on Studio's own computer cannot be used for a run elsewhere.

RunInfo: `{ name, state: new|starting|running|pausing|paused|finished|failed|stopped|interrupted,
container, step, totalSteps, checkpointStep, exitCode?, message?, started, nodes? }`; state comes from
the process when this server launched it, else from the run folder (as Studio's `TrainingRuns.Describe`
reads it: latest.json, state.json, the log). `new`: a run folder with inputs uploaded and nothing trained yet.

`tp` (optional; absent = the server trains alone on its own device):
`{ local: ["0","1","cpu"], nodes: ["host:port", …], capacities: [GB, …], component? }` →
`--tp-local`, `--tp` and `--tp-capacity`. Remote `nodes` are `amql-cli tp-worker`s or amql-servers'
cluster endpoints; the key is the server's own cluster key (`PUT /v1/cluster/key`), passed to the child
as `AMQL_CLUSTER_KEY`, never sent back. No key with `nodes` → 409 `no_cluster_key`.

`dp` (optional, in place of `tp`; both → 400): a whole copy of the model on each worker beside the
server's own (docs/training.md, "Data-parallel").
`{ local: ["1","cpu"], nodes: ["host:port", …], capacities: [weight, …], sync?: "step" | "every:K",
outer?: "avg" | "nesterov", outerLr?, outerMomentum?, wire?: "f32" | "bf16" }` → `--dp-local`, `--dp`,
`--dp-capacity` (relative shares of a step, the server's own first; 0 or more), `--dp-sync`, `--dp-outer`,
`--dp-outer-lr`, `--dp-outer-momentum` and `--dp-wire`. At least one of `local` and `nodes` names a worker.
The key is found and passed as for `tp`. Workers are sent their sequences by the head (`--dp-data head`);
shard files are paths and are not taken. Which combinations amql-cli runs (Sven with `every:K` only, no
teacher, no persona) is amql-cli's to refuse: its message is in the run's output.

The process is a child of amql-server at below-normal priority; stopping the server stops it (the
run then shows *interrupted* and resumes from its checkpoint). A served model and a run share the GPU:
the server does not refuse it, the page warns (GPU memory from `/amql/system`).

A run here always ends with its patch alone: the server adds `--patch-only` to the command lines above, so
a container of the store changes only by a commit, never under a model served from it.

## Bake

`POST …/bake` makes the run's weights (its latest checkpoint, or `best/` with `"best": true`) part of a
container of the store, by `amql-cli train export <run> [--best] --container <newest version> --bake
<target>`, at below-normal priority, while the request waits. The container is the one the run trained
(from its `run.json`, or `container` by store name), at its newest version.

- `as` left out (or the container's own name): an update of the container is staged, as fold stages one: an
  upload every byte of which has arrived. `POST /amql/containers/{name}/commit` with `"update": true` and the
  files answered puts it in place, and models served from the container are given the weights (swapped
  when only weights differ). 409 `upload_exists` while another upload of it waits.
- `as` another name: a new container under it; the one trained is unchanged. 409 `container_exists` when
  the store has one of that name.

409 `training_busy` while the run goes, `no_checkpoint` / `no_best` when it has nothing to bake;
500 `bake_failed` with amql-cli's last lines when the export fails, and nothing is left staged.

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
- **Use more devices to** in the Nodes section chooses what the devices and partners are for: one
  model spread across them (`tp`, the default) or a copy of the model on each (`dp`). For copies the
  section also takes each one's share of a step, when they are brought together (every step, or after K
  steps each: the averaging, its rate and momentum), and what they send (f32 or bf16). A local run of
  copies passes `--dp-local` and the rest; Studio keeps its devices in `<run>/studio-nodes.json` and
  passes them again on a resume, since amql-cli saves how copies are averaged, not which devices they were.
- The run is mirrored into the local runs folder `<runs>/<name>/` with `remote.json`
  (`{ server, run }`). `train.log.jsonl` is appended from `/log?from=<local length>` and output lines
  from `/output`, so `TrainLogReader`, `TrainingProgress`, the chart and the runs list work unchanged.
  Pause/Resume/Stop call the routes. A mirrored run in the list shows its server name and can be
  followed again after Studio restarts.
- **Fetch results** (automatic when the run finishes or pauses, and a button) downloads the result
  files into the mirror, resumable by Range, and rewrites `run.json`'s container to the local
  container folder of the same name (if Studio has it) so `train export … --bake` runs locally.
- **When it finishes** (`remote.json`'s `result`, `newModel`): when Studio sees the run finish it asks for
  `…/bake`; for *update* (the default, also for links written before there was a choice) it then commits
  the staged update with `"update": true`; for *new model* it passes `as`; for *patch* it asks for
  nothing. **Update the trained model** on a stopped run does the same with the best weights.
- Errors from the server are shown as its `error.message`, as the remote server page does.

## Tests

Server: routes with a fake cli (a script that writes a log and checkpoint), argument allow-list,
name checks, one-at-a-time, pause file, files listing excludes moments, Range. Studio: local command
line unchanged for default settings (golden), tp arguments, mirror log append across restarts, run.json
rewrite, remote.json round trip.
