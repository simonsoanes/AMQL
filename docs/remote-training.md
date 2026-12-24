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
| `POST /amql/training/runs/{name}` | starts a run. Body `{ container, arguments: [..], tp?: {...} | dp?: {...} }` (below). Server builds `train <store>/<container> --data <run>/input/data.* [--eval …] --out <run> …arguments`. With `over` (a loaded model) in place of `container`, the run trains that model in the server's own process, from the weights it serves, and its result goes into them when it finishes (below, "Training the loaded model") |
| `POST /amql/training/runs/{name}/resume` | `train <container> --out <run> --resume` (+ the same tp or dp block, optional; a `dp` run with `sync: every:K` needs it, since each worker holds optimiser state). A run started with `over` resumes over the same model, in the server's process |
| `GET /amql/models/{id}/trained` | the weights a model was trained to in the server and serves without having saved them: `{ trained: { run, tensors } \| null, training }` |
| `DELETE /amql/models/{id}/trained` | takes them out of the served weights (back to its container's, with its LoRAs), by the same swap or reload that put them in; `?reload=true` allows the reload where a model on a GPU needs one |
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
--persona-reextract-every`), and the validation options `--validate-every --validate-fail-above --validate-limit
--validate-class-field --validate-text-field --validate-class-by --validate-classify-model`; anything else, or anything naming a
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

**Validation** (docs/corpus-validation.md, "On a remote server"): a training run takes validation files at
`…/data/validate` and `…/dataset/validate` (`?index=N`), rules at `…/validate-rules`, the `--validate-*`
options above, and `validate: { classifyServer?, classifyKey? }` in the start; `/files` lists its
`validation/step-*` reports. Validations on their own are `/amql/validation-runs` (`src/Amql.Server/ValidationRunRoutes.cs`),
in `<--train-runs>/.validation-runs/<name>/`, under the same supervisor.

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

## Pipelines: `/amql/pipelines` (src/Amql.Server/PipelineRoutes.cs)

A server can orchestrate a series of training stages handed to it by Studio's Pipeline page
([amql-studio.md](amql-studio.md), "Pipeline"), so they go on with Studio closed. Each step names the server it trains
on (this one or another), its run there (Studio has already sent the run's data, as for any remote run), the body
that starts it, and what is made of its result. The server starts a step's run with `POST /amql/training/runs/{run}`
on that server, follows it with `GET` every 3 s until it is no longer going, bakes it (`POST …/bake`) and commits a
staged update (`POST /amql/containers/{name}/commit` with `"update": true`), then starts the next. A run that fails,
is stopped or pauses ends the series there; a bake refused fails the step. Behind the management key, and the
training runs folder (501 with `--no-train`).

| Route | Does |
|---|---|
| `GET /amql/pipelines` | `{ pipelines: [Pipeline] }` |
| `PUT /amql/pipelines/{name}` | starts one. Body `{ steps: [{ id, title?, url, key?, run, start, result: update\|new\|none, container?, as?, best? }] }`; 409 `pipeline_busy` while one of that name is going. Answers Pipeline (201) |
| `GET /amql/pipelines/{name}` | Pipeline: `{ name, state, message, created, updated, steps: [{ id, title, run, url, state, message, started, ended, model, step, totalSteps }] }`; a pipeline is running, pausing, paused, finished, failed, stopped or interrupted, a step waiting, starting, running, baking, done, paused, failed, stopped or interrupted |
| `POST /amql/pipelines/{name}/pause` | the step going is followed to its end and baked; no more start |
| `POST /amql/pipelines/{name}/stop` | asks the step's server to stop its run (no save) and ends the pipeline |
| `DELETE /amql/pipelines/{name}` | forgets one that is not going |

A step's `key` (its server's API key) and `start` (which can hold a Hugging Face token or a validation classifier's
key) stay in the server's memory: `<train-runs>/.pipelines/<name>.json` holds the steps' states only. A pipeline that
was going when the server stopped reads back as interrupted, its going step too: the run is not stopped at its own
server, only no longer followed from here; Studio hands what is left over again. Pipelines that have ended keep no key.

## Training the loaded model

`POST /amql/training/runs/{name}` with `"over": "<model id>"` in place of `"container"` trains a model the server has
loaded, inside the server: no child process, and the weights are not read from disk again. The run takes the
model's open container and store, the files its engines already read through the page cache, and starts from the
weights it serves: the container's, plus its LoRAs and any weights trained here earlier and not yet saved. It is
`amql-cli train` itself, run on a thread of its own at below-normal priority, so every option, its log, checkpoints,
`…/pause`, `…/output` and the results are as for any run. The model goes on serving meanwhile, and is not unloaded
for being idle while the run goes. On a GPU the trainer still holds its own copy of the weights it trains, with
their gradients and optimiser state, beside the ones the model serves. Full training needs that copy; a LoRA run
with `"hot": true` (`/amql/adapter-runs`) is the way to train on the served engine itself.

Two things spare a run work and memory, both on by default and both only for a run over a loaded model. Frozen
matrices the engine holds in a form the trainer can read are read in place, not copied (`AMQL_SHARE_FROZEN=0` on
the server turns that off). And when the lowest weight the run trains is in layer k, the layers below are run
without keeping anything for a backward pass, and their output is kept in host memory per batch of token ids, so a
batch seen again (a later epoch, the eval rows) skips them (`AMQL_FROZEN_CACHE_MB`, 256 by default; 0 turns it
off, and the run then takes the ordinary path through every layer). The run's output says `frozen: <n> lower
layers, <m> batch cache hits`. Not used when the embedding or anything else outside the layers is trained below
them, nor by a looped stack. Tests compare steps and a whole run with it off and on
(`TrainFrozenReuseTests`): the same on the CPU, and within run-to-run differences on a GPU.

The trainer and the engine share the device and take turns on it by its own scheduling, so requests are slower
while a run goes, and the run is slower for them. The trainer waits only for its own work (its stream), never for
the whole device: CUDA refuses a device-wide wait while the engine is recording a pass, and the pass is then
lost. The few device-wide waits left in the server (a cached weight copy freed for room, an engine's libraries
closed at an unload) wait for a pass being recorded to end and hold the next one off meanwhile.

Body: `{ over, arguments?, apply?, reload?, hfToken? }`. `apply` is `"memory"` (the default) or `"none"`; `reload`
(false unless given) allows the model to be loaded again where the result cannot go in while it serves, see below.
Refused: `tp` or
`dp` (400; train the container across nodes instead), a persona run (400; its loss confines files for the whole
process, so it trains in a process of its own over `container`), a model that is not loaded (409
`model_not_loaded`), and one that runs across nodes or does not generate text (409 `in_situ_refused`).

When the run finishes with `apply: "memory"`, its patch goes into the served weights:

- **Overlapping generations.** With active requests and sufficient GPU memory, a compatible local batch engine
  shares unchanged device matrices with a second engine. Existing requests finish on the old host. New requests
  acquire the new host after publication. Each host owns its KV, speculative state and graph captures. The old
  engine retires when its last request ends. Trained disk KV and frequent-prefix stores use separate
  `generations/<fingerprint>` folders. Rollback can reuse matching records. Disk budgets apply per folder,
  so old generations can occupy space after retirement. The run reports `mode: "generation"` and `shared_weight_bytes`.
- **An exclusive swap.** Without overlap, the server pauses admission and waits up to five minutes for existing
  requests to finish. It then patches or replaces the buffers and drops old prompt states before admitting work.
  The trained weights are held on the device in the form the model's own are: a matrix stored as BF16 is rounded
  to BF16 once its trained change is added, as under a LoRA, so every device buffer keeps its size. (The run's
  `patch.safetensors` stays exact f32.)
- **A reload, for a model that always needs one.** A model not served by the batch scheduler (on the CPU, or with
  `--no-batch`) builds its weights once, at load, and is loaded again with the trained ones. Requests wait
  meanwhile, as for a container update, and a load that fails puts the weights it had back. `not_swapped` in the
  answer says why.
- **On a GPU, a reload only when asked for.** Trained weights may not fit the device buffers a model has: a matrix
  stored as 4- or 8-bit blocks (NVFP4, say) is held as its values once it is changed, eight times the size of 4-bit
  blocks. Such a model can take them only by being loaded again: an outage, and more device memory afterwards.
  That is done only when the request said `"reload": true`, and only when the device has room for it (free memory
  beside what requests are kept, and under `--gpu-memory`). Otherwise the run finishes with its patch kept,
  `applied: false`, and a `reason` with the code `reload_needed` or `reload_would_not_fit`; the model serves what
  it served, untouched. Weights that change form are never built over the old ones: where there is no room to
  build them beside, the answer is the same refusal. `DELETE /amql/models/{id}/trained` follows the same rule
  with `?reload=true` (409 without it, the model still serving the trained weights). A model on a GPU whose
  weights cannot be swapped at all (expert stacks held in host memory, say) is refused when the run starts (409
  `reload_needed`) unless the request has `"reload": true` or `"apply": "none"`. A resumed run keeps the
  `reload` it was started with unless the resume gives another.

The weights must not have changed since the run started, by a LoRA change, a container update or another run
applied first. Otherwise nothing is applied (`weights_changed`), and the patch stays in the run. `<run>/applied.json`
and the run's `applied` report `{ applied, mode: "generation"|"patched"|"staged"|"overwritten"|"reloaded", held_ms,
tensors, not_swapped?, reason?, code? }`. `RunInfo` also gains `over` and `apply`, and `container` names the model's container.

The trained weights are kept as a patch over the container, beside the LoRAs; a later LoRA change keeps them. The
model's fingerprint changes with them, and an unload (for being idle, say) and the next load keep them. Only a
server restart loses them, as does a container update, which brings new weights. A second run over the model
trains from them, and its result replaces the tensors it trained. `DELETE /amql/models/{id}/trained` takes them
out.

**Checkpoint I/O.** A full checkpoint of a resident, single-model run is copied on the training thread
and written by a background writer, through a queue of up to 64 MiB of snapshot chunks.
`AMQL_CHECKPOINT_ASYNC_MB` on the training process sets the queue's size; `0` writes on the training
thread as before. Tensor downloads still happen on the training thread. A full queue slows the
producer, and pause and completion wait for publication. Best-only, distributed and streamed saves keep
their existing paths. On an RTX 5090 with Qwen 3.5 0.8B trained whole (6 GB a checkpoint, one every four
steps), 24 steps took 58 s through the queue against 62 to 71 s without it; the files are the same
bytes either way (`TrainCheckpointWriterTests`).

Each checkpoint is independently readable. Once a periodic checkpoint written by this run ages out of
retention, its tensor files become scratch space for the next save. The writer compares 1 MiB blocks and
skips identical writes. Check `reusedBytes` in the checkpoint log: a run that trains every weight reuses
none, and reads the old file for nothing (no slower in the run above). A run that is killed leaves the
scratch folder (`checkpoints/.reuse-*.partial`) behind; the next run over the folder removes it.

**Retention check.** Upload a separate regression corpus to the run's `data/validate` endpoint before
starting. The run's result is then put in place only when no group of the corpus (the whole, each file,
each class) lost more than a limit, in nats per token of loss against step zero. The limit is
`"max_validation_loss_increase"` in the start request, 0.5 when the request names none (and the result is
to go into the served weights: `"apply": "memory"`), and `"max_validation_loss_increase": null` turns the
check off. It survives resume. A new best checkpoint
gets its own validation even between scheduled checks. Missing or incomparable scores prevent
publication. The exported patch remains available.
See `worst_validation_group` and `worst_validation_loss_increase` in the application record.

How much a run costs is not what the held-out loss shows. Qwen 3.5 0.8B trained whole on this
repository's documents for 60 steps, with 15K tokens of a novel, a licence text and unrelated C# as the
corpus (RTX 5090, one run each):

| `--lr` | held-out loss (3.746 before) | whole corpus | worst file |
|---|---|---|---|
| 1e-5 | 2.967 | +0.06 | +0.32 |
| 3e-5 | 2.930 | +0.28 | +0.89 |
| 1e-4 | 3.098 | +1.09 | +2.46 |
| 3e-4 | 3.573 | +2.61 | +4.09 |

Every one of them beats the starting weights on held-out data, so `validated` promotion alone would
publish all four. The default limit passes the first and refuses the rest. The worst group is usually a
small one the model knew nearly by heart (the licence here: 0.52 nats a token before): give a larger
limit, or a larger corpus, where that is too strict.

**Rollback.** `GET /amql/models/{id}/trained` returns `generation` and `previous_generation`. Managers can
`POST /amql/models/{id}/trained/rollback` to exchange them, including a return to the untrained base.
Use `?reload=true` to allow a GPU reload. Only one previous patch is retained in host memory.
An unload or a changed fingerprint can make rollback unavailable (409 `no_previous_generation`).

**Saving them to the container**: `POST /amql/containers/{name}/fold` with `{"model": "<id>", "trained": true}`
writes them into a staged update of the container. Adapters may be named with them; see server.md, "Folding
adapters into the container". Each trained tensor is its stored values plus the delta, stored as before: a BF16
matrix is rounded as the device holds it, and a norm or other vector is added and rounded to its own format. Then
`POST /amql/containers/{name}/commit` with `{"update": true, "files": <the answer's files>}` puts the update in
place, and the model serves the same weights from its files; the trained patch leaves it in the same step. `…/bake`
works for such a run too, but it writes the run's weights as the run left them, the LoRAs it trained over
included; the fold writes what the model serves.

A resume of such a run (`…/resume`, no `container`) trains over the same model in the server's process. Its result
is applied only when the model serves what it served when the run started, judged by its fingerprint. Stopping
(`…/stop`) or unloading the model pauses the run at the end of its step with a checkpoint; unloading waits up to
five minutes for it. A run that has not paused by then still reads the model's files and, on a GPU, the engine's
own weight buffers (the frozen weights it borrows rather than copies), so the unload goes no further than taking
the model out of service: its engines, weights and files stay, and are freed when the run ends. The log says both.
Until then the device memory is not free for another model.

**In Studio**, the Train page (desktop and terminal) offers this with a remote server chosen under **Run on**:

- **Train the model the server has loaded** trains the model it serves from the chosen model's container, in the
  server. **Loaded model** names it when more than one is loaded from that container; left empty, Studio finds the
  one loaded (`/v1/models` and the store listing), and refuses to start when none or several are.
- **When it finishes** then means:
  - **Update**: `apply: "memory"`, and with **Save the weights it is given into its container as well** (on by
    default), Studio folds them (`"trained": true`) and commits the update once the run finishes. Off, they stay in
    the model's memory alone.
  - **New model**: `apply: "none"` and the usual bake into a new container.
  - **Patch only**: `apply: "none"`, nothing more.
- The run's `remote.json` keeps `over` and `saveTrained`. A resume goes over the same model. The page's message
  says how the weights went in (swapped, or the model loaded again with them) and whether they were saved.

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
