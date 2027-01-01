# AMQL Studio

AMQL Studio (`amql-gui`) is the desktop app for running models locally. It starts and stops
[`amql-server`](server.md) with the models you choose, shows what the server is doing while it runs, lets you
chat with a model or send any API request to it, fine-tunes a model on your own examples, makes or changes a
model's tokenizer, runs the whole training of a model as a pipeline of those stages, and puts every `amql-cli` command behind a form.

It needs nothing set up first. It finds `amql-cli` and `amql-server` itself, finds the containers on disk, and
remembers what you chose for next time. Everyday choices are up front. Everything else is under **Advanced**.

```powershell
dotnet build src/Amql.Gui
```

```powershell
.\bin\win-x64\Release\amql-gui.exe
```

(The output folder follows `src/Directory.Build.props`. `dotnet run --project src/Amql.Gui` also works.)

The same app runs as a text UI in a terminal: on Linux, where there is no desktop window to open (a DGX Spark
reached over SSH, say), and on Windows with `--tui`. See [Text UI](#text-ui-linux-dgx-spark).

## Home

![Home](../screenshots/AMQL%20Studio%20-%20Home.png)

The three steps to a running model: pick models, start the server, use it. Below them are shortcuts to common
jobs (import from Hugging Face or GGUF, benchmark, generate, make a 4-bit copy, export). Each one opens that
command's form on the Tools page. **This computer** shows the GPU and its free memory, installed RAM, and
which `amql-cli` and `amql-server` builds the app will run.

The server's state is always in the bottom-left corner, with **Start**/**Stop** and **Monitor** buttons, on
every page. **About AMQL Studio**, below it, shows the version, copyright and a link to the project.

## Server

![Server](../screenshots/AMQL%20Studio%20-%20Server.png)

**Models to load** lists every container found in the model folders. The repository is searched by default;
**Add folder** adds more, and **Add model** adds a single container. **Where AMQL Studio looks for models**
lists the searched folders and the models added one at a time. Each shows how many models it holds (or that
it is no longer found), a button to open it in File Explorer, and one to take it off the list. Removing a
folder deletes nothing; models from it that you ticked to serve stay listed.

The bin button on a model deletes its container from disk, after a warning that names the folder, its file
count and size:

- **Local model:** it goes to the Recycle Bin. If it is too large for the Recycle Bin, Windows asks before
  deleting it for good.
- **Network share** (such as a NAS other servers load from) **or Linux:** it cannot be undone, so the
  model's name must be typed first, and the warning says other machines lose it too.
- **Refused:** a model the running server has loaded, a folder that is not a container, and a searched
  folder itself.
- **Also warned:** when the model is on the server's list (it is taken off), and when it holds the original
  bytes of a baked patch (the bake can no longer be undone).

**Model settings** (the sliders button) opens what the model carries in its container: which drafter to load and what helps
a reply alone or several at once, sampling and thinking, context and memory formats, and the rules for tool calls. When this
machine's server lists the model the change goes through it and is used at once; **Save and load again** is there for the
settings read as a model loads. The same window opens from a remote server's page, the monitor's right-click menu and the
Explorer, and in the text UI with `s` on a model ([docs](server.md#settings-a-model-carries)). What was set for this
server's own entry (**Options**) comes before what the model carries, and the window says so.

The rename button gives a container's folder a new name in the same place: the folder is moved, nothing is
copied. The name is checked as it is typed, and the settings that named the old path follow it: the added
models, the server's list (with adapters inside the container) and the Train page's form. A model the server
names by its folder (no name of its own in its options) is then asked for by the new name, and the dialog says
so. Scripts, remote servers and training runs that name the old path are not changed. Refused: a model the
running server has loaded, a folder that is not a container, a searched folder itself, and a name already
taken. A rename that only changes letter case works on Windows too.

In the terminal UI, **Folders**, **Rename** and **Delete** do the same.

Each container's kind is read from its system graph, the way the server decides what to serve it on:

| Badge | Served on |
|---|---|
| Chat | `/v1/chat/completions`, `/v1/responses` |
| Embeddings | `/v1/embeddings` |
| Classifier | `/v1/classify` |
| Decisions | `/v1/decisions`, `/v1/systemone`, `/api/v1/decisions` |
| Not servable | nothing. The reason is shown (no tokenizer, no chat template, a bare encoder…) |

Outlined pills beside the badge give the inputs the model takes: **text** for every servable model, then each
modality a perception component of its graph declares (**image** for a vision tower; **audio** and **video**
when a container records them). The terminal UI lists them before the size (`text · image`).

Tick any mix of them. They load together, each under its own name, behind one endpoint, and requests choose
one with `"model"`. **Start server** writes them to a `--config` file and starts `amql-server`. The status
card shows each model as it loads, then the endpoint URL to copy into any OpenAI-compatible client. If the
server stops on its own, the card says why and the server's output opens under Advanced.

The ⚙ beside a model sets its options. The search icon opens it in the Explorer.

![Model options and memory](../screenshots/AMQL%20Studio%20-%20Server%20options.png)

- **Name**: the id requests use (default: the folder name).
- **GPU format**: serve the container's GPTQ-rounded NVFP4 or MXFP4 copy, built beside it the first time.
- **Reasoning, max reply tokens, temperature, top-p, top-k**: this model's defaults for requests that leave
  them out.
- **Entail adapters**: adapter folders run beside a chat model.

**Memory and device**:

- **Limit system memory (RAM)**: a slider from 2 GB up to the installed RAM. It sets `--max-ram`, so the
  server streams weights through a cache sized to fit. That is slower, but runs models larger than memory or
  leaves room for other work. With no limit, models are held in memory whole. The page warns when the chosen
  models will not fit comfortably.
- **Limit GPU memory**: caps how much of the GPU the weights take (`--gpu-memory`). The rest stay on the
  host. At 0, every weight stays on the host and the GPU only computes. With no limit, the server takes the
  GPU's free memory, less a margin.
- **CPU only**: runs on the CPU even when a GPU is present (`--cpu`).

**Advanced** holds the port, listening on the network, the API key, stopping the server when the app closes,
the server-wide request defaults and GPU format, every optional serving behaviour (batching, prefix reuse,
BF16 batches, the loop guard, tool-call rules…), the thinking budget, the agent rules (stall rule,
check-before-finish, seen values), context contrast, fork-and-vote answers, loop passes for looped models,
n-gram and memory packs, extra arguments, the exact command line, and the
server's own output for diagnosing a start that fails.

Changes are saved straight away. While the server runs, the page notes that they take effect on restart.

### Running a model across servers

A chat model can be spread over the GPUs of several machines, each running its own AMQL server
([Clusters](server.md#clusters), [Tensor parallelism](tensor-parallel.md)). The server you start here
coordinates: it holds a share of the model and the others hold the rest. The **Clusters** card on the Server
page (the **Clusters** tab in the terminal UI) manages it.

**Once, on every machine:**

1. Open **This server in clusters** and tick **Accept cluster joins**. The listen address (0.0.0.0, every
   interface) and port (7100) are the defaults; open the port in the firewall for the other machines. With
   this on, a server may start with no models of its own.
2. Set the **cluster key**, the same secret on every machine. The key is never shown, logged or written to
   the settings in clear. On Windows it is kept encrypted with DPAPI for your Windows account (only that
   account on that machine can read it back); on Linux, where there is no DPAPI, it is kept in
   `cluster-key` beside the settings, readable by you alone (mode 0600). The server gets it in
   `AMQL_CLUSTER_KEY` when the app starts it, never on its command line; set while the server runs, it is
   also set on the server at once (`PUT /v1/cluster/key`, which answers only this machine).
3. **Capacity** (optional) is what the machine gives a cluster that does not say; empty, it gives its free GPU
   memory less a reserve.
4. Start the server.

**On the machine that coordinates:**

1. **Add server** for each other machine: a name for people and its cluster address, `host:port` (its
   listen address above). Each row shows what the server's probe found: reachable or not, its build and
   whether it matches this one, its GPU and its free memory. Refresh asks again.
2. Press the network button beside a chat model under **Models to load** (`c`, or **Across**, in the terminal
   UI). Tick the servers to use. That is all the typing the default needs: capacities per server, this
   server's own, and the context to plan for are optional.
3. The **plan** follows the ticks: the bytes each server would hold of what it gives, what is divided
   between the servers (attention by KV-head group, FFNs by row blocks, routed experts by expert, a divided
   head) and what one server holds whole, what stays on this server alone (embedding, head, norms, and a
   drafter's and the staging buffers' bytes when the plan has them), and each server's problem if it has one:
   unreachable, wrong key, another build, the container missing, not enough room, in the server's own words.
   **The plan, layer by layer** shows the server's own text. A preview changes nothing: a model the server
   lists is planned by its id (`POST /v1/models/{id}/cluster/plan`), one it does not list yet by its container
   (`POST /v1/cluster/plan`), so nothing is added to the server until Apply.
4. **Apply** sets the distribution and loads the model (`PUT /v1/models/{id}/cluster` with `"load": true`).
   A model the server does not list yet is added first (`PUT /v1/models/{id}`, with the options set for it
   on this page). Forming the cluster and loading every share can take minutes. When a server is not there
   yet, the distribution is still set: the model waits for it, and the card says why.

**Models across servers** then shows each distributed model: its state (`forming`, `ready`, `waiting`,
`unloaded`), each server's state (`ready`, `lost`, `unreachable`, `refused`, `failed`), its error and the bytes it
holds, and while it waits, the reason as the server gives it and the time to the next attempt; a refusal that
waiting will not heal (a wrong key, another build) is marked so, since a server must be fixed (the coordinator
still retries it every 30 s). **Retry now** forms it at once, **Run locally** removes the distribution (the model is
unloaded and loads on this server alone next time) and **Unload** unloads it (its shards are released on
every server; it stays set to run across them). Below it are the shares this server holds for other
servers' models. The card reads the server once a second while the page shows, as the Monitor does.

Errors are shown as the server words them. A server of an older build may lack the probe, the plan preview
(or the preview of a model it does not list) or the retry: the card then says so (“this server's version has
no cluster probe”), leaves out what needs it, and the rest still works: Apply without a preview, and Retry as
a load. A server without a CUDA device says clusters are not available, with its reason. **Remove** clears
the key the app set (the server's `default` key, `DELETE /v1/cluster/key?name=default`); keys set on the
server some other way are left.

`StudioClusterProcessTests` drives this card's logic against two real servers on one machine (one started as
a node-only server the way the app starts one, its key in the environment): probe, preview, Apply, a reply
equal to the local model's, the node stopped and restarted, a wrong key, Retry now, Run locally, Unload and
the key set and removed. The window and the terminal view themselves are not exercised by it.

## Remote servers

AMQL Studio can manage `amql-server`s on other machines without running a server on this one. **Connect to
remote server** on the Home page takes a name, the server's URL (its `--urls`, such as
`http://10.0.0.2:8000`) and its API key, asks the server, and adds it under **Remote servers** in the rail on
the left. The key is kept as the cluster key is (DPAPI on Windows, a file of mode 0600 elsewhere). This
machine's own server is unaffected: it can still be started, stopped, given models and joined to clusters as
before.

The remote server must listen on the network and, to be changed from here, have an API key: with none, a
server lets only its own machine manage it (it can still be watched). Models sent to
it go in the folder its own containers are in; `--model-store <folder>` names another. For example:

```powershell
amql-server --urls http://0.0.0.0:8000 --api-key <key> --model-store D:\models --cluster-listen 0.0.0.0:7100
```

Each remote server's page shows:

- **The machine**: host, OS, CPU use and memory, every GPU (use, memory, temperature, power), the server
  process and the store's disk, from the server's `GET /amql/system`, every two seconds. **AMQL version**:
  the build it runs (version, commit, when built) from `GET /amql/version`, with **Check for updates** (the
  server fetches its branch and says how many commits are newer, listing them) and, on a server that can
  update itself, **Update now…** ([Versions and update checks](cluster-update.md#versions-and-update-checks)).
  The Server page shows the same for this computer's server while it runs.
- **Models**: what the server lists, with Load or Unload, Run across servers (chat models) and Remove (the
  container stays on disk).
- **Containers on the server**: its model store, with **Add as model…** (a name, and whether to load it),
  Delete, uploads in progress (sending again resumes one; Discard drops it), and **Send a model from this
  computer…**.
- **Clusters**: the same card as on the Server page, over this server: its own list of cluster partners, the
  probe, the models it runs across servers with their state and actions, and the shares it holds for others.
  A server's key and listen address are set on its own machine, so that part of the card is left out.

**Monitor** opens the Monitor window over the remote server (with a Host CPU tile and every GPU), and
**Playground** opens the playground on it; the playground's **Server** list chooses between this computer and
each remote server. The pencil edits the name, URL or key; the bin takes the server off the list, and nothing
on the server changes.

### Sending a model

**Send to remote servers…** (the arrow beside a model on the Server page, or the button on a remote server's
page) copies a container folder to the stores of the servers you tick. Each file's SHA-256 is worked out
as it is first read and kept in the container (`file-hashes.json`), so sending it again, or an update of it, reads and
sends only what changed. The files go to each server in turn in 64 MiB pieces, with its own progress and speed; each
server checks every file against the hashes before the container appears in its store. A piece that fails is
sent again from where the server says the file stopped, and a send that was stopped (the Stop button, the
dialog closed, the network lost) carries on from there when sent again. The container's `kv-cache` folder
stays behind.

A model run across servers needs the same container on every one of them (a node loads its shard from its own
copy): tick the server that coordinates it and each of its partners, and keep the name in the store the same,
since a node finds the coordinator's container in its store by that name. **Add it as a model on** then adds it
on the coordinating server with this computer's settings for it (format, context, sampling defaults; adapters
are folders on this machine and are left out), loaded or not. A container of the same name is replaced only
when **Replace** is ticked, and one a model serves is never replaced.

`StudioRemoteServerTests` drives the transfer and the store against an in-process server: a container sent in
pieces and compared byte for byte, a broken-off upload resumed, a damaged file refused and sent again, replace,
paths and names outside the store refused, a model added from the store with its settings and its container
kept while served, and the machine's report. The window itself is not exercised by them, and the text UI has
no remote servers yet.

### Micromodels

A [micromodel](micromodels.md) is listed with the other models, with an orange **Micro** badge and its
shape (inputs → outputs, kind), on the Server page (from the model folders), on a remote server's page (its
models and the containers in its store) and in the text UI. It is served, sent to other servers, removed and
deleted like any model.

- **New micromodel** makes an empty one: name, feature and output names, kind (continuous, binary gate,
  scores), hidden layers, device (auto, CPU, GPU) and the learning settings, checked with the server's own
  rules before anything is made. On the Server page it is made as a container in one of the model folders;
  tick it to serve it. On a remote server's page it is made in that server's model store and loaded
  (`POST /amql/micromodels`; the server needs `--model-store`).
- The gauge button beside a served micromodel (on this computer while the server runs, or on a remote
  server) opens its window, polled every second: shape and device, ticks a second, training steps, growths,
  observations and predictions a second, the replay buffer, loss and average error, latency per call (p50 and
  p99), its last error; its versions with **Promote** and **Roll back to it**, **Snapshot**, **Snapshot and
  promote**, **Checkpoint** (write the live weights into the container, before sending it), **Delete…**; and
  **Try it**: one row of features predicted by the live model, the promoted version or a numbered one.

`StudioMicroModelTests` covers the form, recognising a micromodel's container, the window's numbers, and
Studio's calls against an in-process server (create, the micro marker in the model and store lists, the live
counters after learning, snapshot, promote, roll back, try, delete). The windows themselves are not
exercised by tests.

## Monitor

![Server Monitor](../screenshots/Server%20Monitor.png)

The Monitor is a separate window, so it can sit on another screen. It shows what the server is doing now,
not a log to scroll through. It reads the server's `GET /amql/status` once a second and the GPU through
`nvidia-smi`:

- **Headline numbers**: requests generating now (per model), output speed in tokens per second (now and over
  the last minute), request count, the server's memory, and GPU utilisation and memory.
- **Trends**: tokens per second and GPU utilisation over the last five minutes (server CPU use when there is no
  GPU). Hover over a chart to read a point.
- **Models**: per model: busy or idle, requests, tokens out, average decode speed, last used.
- **In progress**: each running request, with elapsed time, tokens so far, live decode speed and time to
  first token.
- **Recent requests**: the last 50: model, endpoint, status and finish reason, prompt and reply tokens,
  time to first token, decode speed and total time.

**Pause** freezes the view. **Keep on top** keeps it over other windows. If a server is already answering on
the port when the app starts (one started outside it, say), the app watches that one. It can be monitored and
chatted with. When it runs on this machine (its `/amql/system` names this host and an amql-server process), the
start button reads **Stop server…** and asks whether to stop it or only forget it, which leaves it running. A
server elsewhere, or one too old to report its process, can only be forgotten.

## Playground

![Playground](../screenshots/AMQL%20Studio%20-%20Playground.png)

**Chat** talks to a chat model on the running server. Replies stream in, and under each one are its token
count, decode speed, time to first token and prompt size. **Think before answering** turns on reasoning and
gives the reply a 4,096-token budget, since thinking takes far more tokens than an answer. The thinking is
shown in italics unless **Show the thinking** is off. A reply cut off by the token limit says so. Under
**Advanced** are the temperature, max tokens, and an option to show each request's JSON.

**API request** sends any body to `/v1/chat/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/classify` or
`/v1/decisions`, and shows the response and how long it took. Choosing a model or an endpoint fills in a
working example. A model that does not chat opens this tab.

## Pipeline

A training pipeline is the whole run from corpus to model as one board of stages: make a tokenizer, clean the
corpus, score it, pre-train, fine-tune, check the result. Each stage is a block showing its state, its key number
and a tick once it has completed; arrows run from one stage to the next. The pipeline is saved, opened again and
run from where it was left: all stages one after another (**Run all**), or one at a time (**Continue**, or a
stage's **Run this stage**).

**New pipeline** starts from that template (the scoring stage is off until switched on); **Empty pipeline**
starts with none, and **Add a stage** adds a tokenizer, classify, validate, training or drafter stage anywhere. A stage's
options name what it takes from earlier stages: **Model from** (a tokenizer's or a training stage's model) and
**Data from** (what a classify stage marked to train on), put into its form as it starts.

Click a stage to open it. **Settings** is the stage's own page (Train, Tokenizer, Classify or Validate), the same
page as in the navigation, holding the stage's settings rather than the page's own: changes are saved with the
pipeline, and what you set on the page itself is left as it was. A stage's runs go in its folder in the pipeline,
and its page lists them as its runs. A run started from the stage's page counts as the stage's run too.
**Results** (where a completed stage opens) shows each run: its state, numbers (steps, loss, best held-out loss,
rows, scores), the model or data it left, and **Show on the page** to see it there with its chart and log.

A stage left running when Studio closed is followed again when the pipeline is opened. With Run all on, the next
stage starts when one completes. A paused stage, or one that failed, waits: **Continue** resumes a paused run from
its checkpoint, **Run again** starts it afresh. A tokenizer stage set to **Put it in the model when made** puts the
tokenizer into its model before the stage counts as done.

### Where it runs

Each training stage trains where its page's **Run on** says: this computer or a remote server (Classify and
Validate likewise use the servers their pages name). **Orchestrated from** chooses what starts each stage when the
one before it completes:

- **AMQL Studio**: Studio does, while it is open. Closing Studio with Run all on asks first; opened again, it
  carries on.
- **This computer's server**, or **a remote server**: the training stages that run on remote servers go to it
  together, a series at a time. Studio sends each stage's data to its server first (as for any run there), then
  hands the steps to `PUT /amql/pipelines/{name}` on the orchestrating server, which starts each run in turn,
  bakes and commits its result into the store, and starts the next, with Studio closed. While open, Studio
  follows it: each stage takes its state from that server, and the run going is shown on the Train page.
  **Stop on the server** stops the run going there (without saving) and starts no more; **Stop run all** lets the
  stage going there finish and starts no more. The other stages (tokenizer, classify, validate, training on this
  computer or over a model a server has loaded) still run from Studio while it is open, between the series.

The keys of the servers a pipeline trains on go to the orchestrating server in the request and stay in its memory:
what it saves (`<train-runs>/.pipelines/<name>.json`) is the steps' states only. If it restarts, the pipeline reads
as interrupted there (the run going carries on at its own server, unfollowed); continue it from Studio to hand what is
left over again. Closing Studio when it stops this computer's server on exit asks first. A stage paused on its server is
resumed from Studio (the run is Studio's again, and Studio bakes it). A stage that trains a model made by an
earlier stage of the same series takes it from the server's store, so it needs no copy on this computer.

What it does not do yet: the text UI has no pipeline page (its stages' pages work as before); a training stage on a
server whose store does not have the model yet says so, and the model is sent from the stage's page (**Send
model…**), not by the pipeline.

The pipeline's folder holds `pipeline.json` (its stages, their settings, runs and results) and `stages/<id>/` (each
stage's runs). New pipelines go in the repository's `pipelines\` folder (as training runs go in `runs\`; `Documents\AMQL\pipelines` when
Studio is not run from a checkout), or the folder chosen with **Change folder…**.

## Train

Fine-tunes a model on a file of your own examples with [`amql-cli train`](training.md), without the command
line. Choose three things and press **Start training**:

- **Model**: any container the app knows. Training never changes it; the result is a new model.
  **Check model** runs `train check` first, so a model with a part that cannot be trained yet is reported
  before a run is started, in the CLI's own words.
- **Training data**: one file or several (**Add…**, **Dataset…**, **Remove**, **Up**, **Down**). **Dataset…** adds a
  Hugging Face dataset, streamed from the Hub as the run reads it and never saved ([hf-datasets.md](hf-datasets.md));
  a run on a server refuses one. Each epoch trains the files in
  the list's order, each shuffled within itself; **Mix the files** (`--data-mix`) shuffles them all together
  instead. One file gives exactly the command line it always did. Each file is JSONL of `{"prompt", "completion"}` (only the completion is learned; render the
  prompt with the model's chat template first), JSONL of `{"text"}`, or anything else as plain text. Once
  chosen, the page says which kind it is and how many examples it holds.
- **Held-out data** (optional): a second file of the same kind that the model is not trained on. Its loss is
  scored as the run goes, and the weights that scored best are kept.

**Validation** (optional, after *Model and data*) scores a corpus as the run goes, row by row, summed by class
and by file ([corpus-validation.md](corpus-validation.md)). Add the files (**Add…**, **Dataset…** for a Hugging
Face dataset, streamed from the Hub as it is scored, **Remove**), and optionally a class field
(`--validate-class-field`; empty is `class`, then `label`), a rules file whose classifier sorts the rows into
classes once (`--validate-classify`), the classifier's server and model (`--validate-classify-server`,
`--validate-classify-model`; *The rules file's own* leaves them to the rules; a server Studio knows sends its key in
`AMQL_CLASSIFY_API_KEY`, never on the command line, and it must be the same key as the data's classifier's when a
run classifies both), how often
(`--validate-every`; empty is as often as the held-out loss), a limit for failing rows (`--validate-fail-above`)
and a cap on the rows (`--validate-limit`). Without files it adds nothing. The run panel then shows a
**Validation** section under the loss chart: a table with one row per class and *All* (rows, loss at step 0, the
latest loss, the change, bits per byte, failing rows), **Classes** / **Files** to switch to one row per file, and
a chart of each one's loss over the steps. It reads the `validate` lines of `train.log.jsonl`, so a run started in
a terminal shows it too. A run on a remote server validates too: each file is sent beside the data
(`PUT …/data/validate?index=N&ext=E`, the extension the CLI reads it by), a dataset is named
(`PUT …/dataset/validate?index=N`, streamed by the server, never sent), the rules go to `…/validate-rules`, the
other options are in `arguments`, and the classifier's server and key are the start body's `validate` block. The
run's mirror fetches its `validation/step-*.json` reports with its other results. A run over a loaded model takes
field classes only (no rules). The text UI has the same fields under *Validation* (with *Add a Hugging Face
dataset…* in the files list) and the table in a *Validation* tab.

The run is named after the model and the file and goes in the runs folder (`runs/` in the repository, else
`Documents\AMQL\runs`; **Change folder…** moves it).

**How to train** has the few choices that matter first: how long (epochs, 3 unless changed, or steps), the
learning rate (1e-5), the sequence length (512), what to train (everything, everything but the token
embedding, or weights chosen by pattern) and batch × accumulation. Each step learns from batch × accumulation
sequences however that number is split; the split changes the memory used, not the result. Everything else
(`--device`, warm-up, schedule, weight decay, clipping, checkpoint and scoring intervals, seed, a time limit,
a patch to start from, TF32, extra arguments) is under **Advanced**, with the command line the page will run.
Every setting starts at `amql-cli train`'s own default, and one left there adds nothing to the command line.
The length is the exception: the CLI has no default for it, and the page starts at 3 epochs.

**Run on**, at the top, is *This computer* unless changed: the run is `amql-cli train` here, exactly as
before, and no server is needed. For a larger run, choose a remote server (one added with *Connect to remote
server*; its training must not be turned off with `--no-train`). Then the model must be in that server's model store
(**Send model…** puts it there; the page says whether it is), the data files are uploaded, and the server runs
`amql-cli train` from its store copy ([remote-training.md](remote-training.md)). **Nodes** lists that server's
GPUs (from its `/amql/system`, with the memory in use: a served model shares the GPU with the run) and takes
**Devices** (`--tp-local`, such as `0,1`), **Cluster partners** (`host:port`, reached with the server's own
cluster key) and optional **Capacities** in GB. **Devices** and **Capacities** apply to a run on this
computer too; left empty, a run uses one device as always.

A remote run is mirrored into `<runs>/<name>/` with `remote.json` (`{ server, run }`): its log is appended
from the server's, its output shown as it comes, so the numbers, the chart and the list of runs work as for a
local run, and it can be followed again after Studio restarts (**Follow** in the list). Pause, Resume and
Stop go to the server; closing Studio leaves the run going there. **Fetch results** (automatic when the run
pauses or finishes) downloads its log, latest checkpoint and best weights (never the optimiser moments, which
stay on the server for a resume), carrying on where an interrupted fetch stopped, and points `run.json` at the
local container of the same name, so **Make a model from this** runs here.

**Classify plain data during training with another model** (the card below on-policy distillation, off unless
ticked) turns the data files into plain data (CSV, TSV, JSON lines or JSON, any size) that a classifier or decision
model a server already serves sorts as the run goes (`train --classify`, [classify.md](classify.md)). It takes the
**Server** (this computer's server, a remote server Studio knows, or an address), the **Model** (listed from the
server, those that classify or decide; it can be typed when the server cannot be reached), the **Rules file**
(**New** and **Edit…** open the rules editor with the columns detected in the data files, **Open…**, **Save as…**;
a summary of the classifier's input, each output with its format and whether it trains, and the number of rules
is shown under it), and **Read ahead** (`--classify-ahead`, 4096 rows). A server's API key goes to amql-cli in the
environment (`AMQL_CLASSIFY_API_KEY`), never on the command line. With it on, each data file is described by
detection (format, delimiter, header, columns, rows sampled), the length is steps (epochs are turned off and the
page says why: the number of rows the rules keep is not known until the classifier has seen them all), and it
cannot be combined with a teacher, a run on a server or **Devices**. While the run goes, tiles show the rows read,
kept for training, dropped and failed, rows a second, and how long the trainer waited for data.

**Earlier** and **Later**, under the page title, step through the configurations kept so far
(`training-history.json` beside `settings.json`, the newest 200): the settings each run was started with
("started run x"), and the form as it was left changed, when the page is left or Studio closes ("edited").
Stepping loads one into the form; a form changed since the entry it shows is kept first, so nothing is lost, and
an old entry is never rewritten. With classification on, an entry keeps the rules file's text too; stepping to
one whose rules differ from the file asks whether to write them back or save them under a new name. The text UI's
Train page has the same fields (the rules file by path, with its summary) and the same stepping, under *History*.

While a run goes the page shows the step, the training loss, the held-out loss, the speed and the time
remaining, and a chart of both losses over the steps (hover for the values at a step).

| Button | What it does |
|---|---|
| **Pause** | Stops at the end of the current step and saves. Nothing is lost, and **Resume** continues exactly there. |
| **Resume** | Continues a paused or interrupted run from its latest checkpoint, with the options it was started with. |
| **Stop** | Stops at once without saving, after asking. At most the steps since the last checkpoint are lost. |

If amql-cli fails, everything it said is shown, and its whole output is under **What amql-cli printed**.

**Runs** lists the runs in the runs folder with their state: finished, paused at a step, interrupted (the
process was stopped or the machine restarted; it resumes from the last checkpoint), or running. **Show** puts
a run's numbers and curve back on screen. Closing the app while a run goes asks whether to pause it or leave
it training. A run left going, or one started in a terminal, shows as running: the page follows it again when
it opens, and **Follow** does the same from the list.
The app follows a run from its `train.log.jsonl`, not from the process, which is why this works.

**When it finishes**, beside the run name, says what becomes of the weights: *Update this model with what it
learned* (the default: they go into the model trained, whose replaced weights are kept in the run folder), *Make a
new model* (a copy in the folder given, `--bake`), or *Keep only the weight patch* (`--patch-only`). For a run on
a server, *update* has the server update its store's copy (staged, then committed, so models it serves from it
are given the weights) and *new model* names a new container in its store; Studio asks for it when it sees the
run finish.
A model of NVFP4 weights is updated in place like any other: those weights train against their own 4-bit codes
(see [training](training.md)), so what is written back is what was trained.

When a run has finished (or is paused), **Update the trained model** bakes the best held-out weights (when the
run had held-out data, else the latest checkpoint) into the model trained (`train export <run> [--best]
--in-place`; for a server's run, its store's container, as above). **Make a new model** writes a copy with them
instead (`train export <run> [--best] --bake <folder>`); the page says where it is, and it appears in the model
list on the Server page.

The Tools page still has `train` as a form with every flag.

## Tokenizer

Makes the tokenizer a new model is pre-trained with, or changes a trained model's, with
[`amql-cli tokenizer`](tokenizer-generator.md), without the command line. It sits after Train in the rail.
Choose a mode at the top:

- **New tokenizer (before pre-training)**: a tokenizer from the data, for a new, untrained model. The
  **Model** is optional (a `create-model` container; **New empty model…** opens that form on the Tools page).
  With one, the estimates are for its real size and the tokenizer can be put in it at the end.
- **Adjust a trained model's tokenizer**: the model's tokenizer is the start. **What to change** grows it,
  shrinks it, takes it to a size or to the sweet spot, or keeps the size and changes only the settings; it adds
  (`--pin`) or removes (`--ban`) tokens; and it changes the model (**Undo** puts it back) or writes a new one.
  The model's embedding and head are re-calculated to match, and the page then says what to re-train.
  Adjusting continues a tokenizer the generator made, so the model must have a `tokenizer_spec.json`; when it
  has none the page says so before anything starts (make a new tokenizer for it instead and put that in).
  The level starts at the model's own, and `--level` is passed only when it is changed. **Check first** runs
  `tokenizer apply <model> --tokenizer <model> --dry-run` on the model's own tokenizer: it shows the refusals
  (a drafter on the same vocabulary, a packed embedding, a file a server holds open, a new folder that is not
  empty) and what would be left stale, before anything is generated or written. Starting an in-place
  adjustment asks first, naming the files that will be rewritten and saying that Undo restores them.

**Data** is one file or several, of the kinds `train` takes (plain text, `{"text"}` or `{"prompt",
"completion"}` JSONL or Parquet), or a Hugging Face dataset added with **Dataset…** and streamed from the Hub: use what the model will be trained on. The run is named after the model and the data
and goes in the Train page's runs folder.

**Settings** has the choices that matter first. **Level** is a slider from *Bytes* to *Phrases*, with a line
under it saying what a token can be at that level. **Size** is *Find the sweet spot* or a number. The sweet
spot is the size where the work to read or write a byte of text is least for this model, unless the rarest
tokens could not be learned, or the embedding would take too much of the model, first. **Split** is *Modern*,
*Whitespace*, *None* or a custom regular expression. **Extra splitters**, **System tokens** and **User tokens**
follow. Everything else is under **Advanced**: the smallest and largest size, the longest token at each level,
the digit group, hard splitters (empty means none, `--no-hard-splitters`), the least count, support (a count,
with k, M or G as the CLI takes them: `2k`, `1.5M`), the largest embedding share, training tokens and epochs
(a decimal, `2.5`), patience, the normaliser, reserved slots, how a new token's row starts when the tokenizer
goes into a trained model (`--init`: the mean, first or last of its pieces' rows, or random), keeping removed
tokens' rows (`--keep-removed`), detaching a drafter that reads the same vocabulary instead of refusing
(`--drop-dependents`), a table of
**Stages** (say characters to 1,000, subwords to 8,000 with 8-byte tokens, then words to the sweet spot),
extra arguments, and the command line. Without a model chosen, Advanced also takes the model the estimates
are for: the hidden size with the other weights (`--body-params`) or the number of layers (`--layers`), an
untied head and the context length. The sweet spot needs a model, so without one, or these numbers, the size
must be a number. Every setting starts at the CLI's own default, and one left there adds nothing to the
command line.

**System tokens** are the tokens the chat template and the model's configs are written from: end of text,
the turn and role markers, thinking, tool calls and so on. The page says what they are guaranteed: each is
always exactly one token at every level, bytes and characters included. Their groups, purposes, default
texts and meanings come from the generator itself (`SystemTokens` in `Amql.Hf`), not from a copy in the app.

- Each group (*core*, *chat*, *thinking*, *tools*, *vision*, *audio*) has a switch. The first four are on by
  default, and *core* cannot be turned off.
- Each token shows its purpose, what it means, its text (which can be edited) and **Remove**. End of text
  cannot be removed.
- **Add system token** adds one of your own (a text with no purpose). **Add a purpose…** adds a purpose that
  is not in the list, at its default text.
- **Load from file…** uses a JSON list instead (`--system-tokens`). The file replaces the list and the
  switches, and **Use the editor again** goes back.
- The list is checked with the generator's own rules. A text must not be given twice, be empty, be the same
  as a byte, or be both a system token and a user token, and end of text must be there.
- The command line carries only the difference to the defaults: `--system-token-group`,
  `--no-system-token-group`, `--no-system-token <purpose>`, `--system-token <purpose>=<text>` and
  `--system-token <text>`.

**User tokens** (`--token`) are a separate list. They are always one token as well, but they are not
special: the model reads and writes them as text.

In **Adjust** mode the editor shows the model's own system tokens, read from its `tokenizer_spec.json`.
Tokens can be added, and each one added takes a reserved slot, so no id moves. The page says how many slots
are free. Removing or renaming a trained model's system token is not offered, because the model has learned
what each one means. A model whose tokenizer was not made by `amql-cli tokenizer` has no `tokenizer_spec.json`,
so none can be added to it.

**Estimate** runs `tokenizer estimate --json` on a sample of the data (16 MB unless changed) and draws the
curve and the sweet spot before anything is started. No files are written.

While a run goes the page shows the size, bytes per token, the tokens the data comes to, the model's size
(parameters and bytes, with the embedding's share), the compute per byte relative to the bytes-only
tokenizer, the memory training would need and how much text the context reaches. A chart draws, over the
size, bytes per token, compute per byte (its minimum marked) and the embedding's share, with lines where
each bound of the sweet spot falls, the best size so far and the target (hover for the values at a size).
Under it are the newest tokens and the longest.

**Live adjustments** are written to the run's `control.json` and answered by the run between merges. Each
request has a number (`seq`), and the run's answer names that number, the fields it applied and the reason
for each it refused. Each answer is shown under the controls. Nothing is written before the run has logged
its start, because a `control.json` already there when a run starts is ignored. Settings that need the data
read again (the split, the splitters, the normaliser, the system and user tokens, the digit group, reserved
slots) cannot be changed live.

| Control | What it does |
|---|---|
| **Target size** | A slider and a number, or **Auto** for the sweet spot. |
| **Level** | Changes the level from the next merge on. |
| **Limits** | The longest subword and word, the pieces a phrase spans, support and the largest embedding share. Lowering one does not remove tokens already made: **Roll back** does. |
| **Pause** / **Continue** | Holds after the current merge and carries on from exactly there. |
| **Stop here** | Finishes at the current size and writes the tokenizer. |
| **Stop at the best so far** | Finishes at the best size so far (the merges past it are rolled back) and writes the tokenizer. |
| **Roll back to…** | Click a point on the chart (or type a size): the merges past it are removed and the run continues from there. |
| **Ban token**, **Pin token** | Removes a token and never makes it again; makes a text into a token now. |
| **Snapshot** | Writes `tokenizer.json` for the current size and carries on. |
| **Stop now** | Ends the process at once, after asking, without writing the tokenizer. The saved merges stay, and **Resume** continues from them. |

When a **new tokenizer** finishes:

- **Check first** runs `tokenizer apply <model> --tokenizer <run> --in-place --fresh --dry-run --json` and
  shows the report, or why amql-cli would refuse. Nothing is written.
- **Put it in the model** asks first, naming what is rewritten: the embedding (and an untied head's)
  segment, `index.json`, `system_graph.json`, `config.json`, `generation_config.json` and the tokenizer
  files. Every file replaced is kept in `tokenizer-undo/`. Then it runs the same command without
  `--dry-run`: the embedding and head are made the new size and initialised as `create-model` does. The
  report it prints is shown, with anything left stale and the pre-training amql-cli recommends. If the
  tokenizer went in with `generate --apply`, the page reads the same report from the model.
- **Start pre-training…** opens the Train page with the report's own stage 3 arguments (its learning rate,
  run folder and data).
- **Undo** puts the model back.

When an **adjustment** finishes, the page reads `tokenizer-change.json` from the changed model, by the field
names amql-cli writes. It shows:

- the old and new sizes, the tokens kept, new, dropped and moved;
- any new system tokens, the tokens a byte of the data takes before and after, and the share of the data's
  tokens that are new;
- what no longer matches the model and was left as it was (`stale`: caches, GPU-format copies, adapters),
  and any component detached by `--drop-dependents`.

Then it lists the re-training the report recommends, one row a stage with amql-cli's reason (`why`), its
command, and a button that opens the Train page filled from the stage's own `args`. So what runs is what
amql-cli recommended: the run folder, learning rate, warm-up, `--train-rows new` and `--train-only`
patterns, as given. The rule below is used only for a report without recommendations, and a fresh model
gets stage 3 alone:

| Stage | When | What it trains |
|---|---|---|
| 1 | Any new token | Only the new tokens' rows of the embedding and head (`--train-rows new`, `--lr 1e-3`, no warm-up). |
| 2 | More than 5% of the data's tokens are new | The whole embedding and head (`--train-only` the model's own head objects, `--lr 1e-4`). |
| 3 | More than 25% are new, or the level or split changed | Everything (`--lr 1e-5`). |

The Train page's *Train only* and *Keep fixed* boxes take several patterns, separated by commas, and each
pattern is passed as its own option. **Undo** runs `tokenizer apply --restore <undo>` when the model was
changed in place.

A training run writes its result into the model, so once a stage has run, the restore is refused so that
the training is not lost. The page then says why and asks before running it again with `--force`.

**Runs** lists the tokenizer runs in the runs folder: running, paused, finished, failed or interrupted.
**Show** puts a run's curve back on screen. **Follow** shows one another process is running, so a run started
in a terminal can be watched and steered here. **Resume** continues a stopped one from its saved merges. As
with training, the page follows a run from its `tokenizer.log.jsonl`, not from the process. Closing the app
while a run goes leaves it running, after asking. The run outlives the app: it was checked by killing the
process that started it, and the run kept writing its log, took a stop through `control.json`, and wrote its
files. `tokenizer status` cannot tell a run that is going from one that was interrupted, so the page decides
that itself, from whether the log is still being written.

The Tools page has `tokenizer generate`, `estimate`, `status`, `inspect`, `apply`, `adapt` and `diff` as
forms, with every option the CLI has:

- `generate`: the system-token options, `--no-hard-splitters`, `--layers`, `--context` and `--apply`.
- `apply`: `--fresh`, `--in-place` or `--out`, `--init`, `--keep-removed`, `--drop-dependents`, `--data`,
  `--dry-run`, `--json`, and `--restore` with `--force`.
- `adapt`: `--grow`, `--shrink` or `--vocab`, `--level`, `--stage`, `--pin`, `--ban`, the system tokens,
  `--retrain`, and the same re-map options as `apply`.
- `diff`: `--data`, `--top` and `--json`.

`create-model` takes `--tokenizer`.

## Validate

Scores a model on files of text with [`amql-cli validate`](corpus-validation.md), without training it: how well it
fits each class and each file. It sits after Classify in the window's rail, and last in the text UI's list (Alt+V).

- **Run on**: *This computer* (the default), or a remote server Studio knows, as on the Train page. See *On a
  server* below.
- **Model and weights**: a model the app knows, and its own weights or a training run's (from the Train page's
  runs folder): the latest checkpoint (`--run`), the best held-out weights (`--best`) or a chosen checkpoint
  (`--checkpoint`). Choosing a run chooses its model. A weight patch (`--patch`) is optional. On a server: a
  container of its model store, or one of its training runs (its own container when the model is left empty) and
  which of its weights; the lists come from the server.
- **Text to validate**: the files (`--data`, each read as training data is; CSV and TSV one row a line; **Dataset…**
  adds a Hugging Face dataset, `hf://datasets/…`, streamed from the Hub as it is scored), the text field
  (`--text-field`), the class field (`--class-field`) and `--eos`.
- **Classes from a classifier** (optional): a rules file (`--classify`), and the server and model that classify
  (`--classify-server`, `--classify-model`; *The rules file's own* leaves them to the rules). A server Studio
  knows sends its key in `AMQL_CLASSIFY_API_KEY`, never on the command line. `--class-by label` uses the label.
- **Scoring**: a baseline (`--baseline`, an earlier validation's `report.json`; on a server, another of its
  validations), fail above (`--fail-above`),
  sequence length and batch, rows at most (`--limit`), the device and GPU memory (`--gpu-memory`), extra
  arguments and the folder (`--out`). The folder is named after the model and the time, in `validations/` beside
  the runs folder (**Change…** moves it); each Validate takes a fresh one unless one was typed.

**Validate** runs the command line shown under the form; **Stop** writes a `STOP` file and the validation ends
after its batch, with a report of the rows scored. Progress comes from the `progress` lines of
`validate.log.jsonl`. When it is done the page shows the whole set (loss, bits per byte, perplexity, failing
rows), a table by class (or, with **Files**, by file) with the median and 90th-percentile row loss and, with a
baseline, the change, and the 50 worst rows from `rows.jsonl`. **Earlier validations** lists the folder: **Open**
shows one again, **Use as baseline** puts its `report.json` in the form. The text UI has the same settings, and
the report, worst rows and list in its *Results* and *Earlier* tabs. A validation started here is asked to stop
when the app closes.

**On a server** ([corpus-validation.md](corpus-validation.md), "On a remote server"): the run is named after its
folder here. Each file is sent with `PUT /amql/validation-runs/{name}/data?index=N&ext=E` (E is the extension the
CLI reads it by: `jsonl`, `jsonl.gz`, `json`, `ndjson`, `parquet`, `csv`, `csv.gz`, `tsv`, `tsv.gz`, else `txt`; a
`.gz` of anything else is refused before anything is sent), a dataset is named with `PUT …/dataset?index=N` and
never sent, and the rules go to `PUT …/rules`. `POST /amql/validation-runs/{name}` starts it with the container,
the run and its weights, the baseline, the allow-listed options as `arguments` (no path, no key), and the
classifier's server and key and the Hugging Face token in the body (the token only for a dataset, and only to a
server set to receive it). The page follows `…/log?from=<local length>` into the folder's `validate.log.jsonl` and
shows `…/output`; **Stop** is `POST …/stop`. When it ends, `report.json`, `rows.jsonl` and `set.json` are fetched
through `…/files` into the folder, so the report and the worst rows read as for a validation here (the report names
the files as the server stored them, `data[-N].E`). The folder's `remote.json` (`{server, run}`) lists it under
**Earlier validations** and lets **Follow** pick it up again after a restart; a validation on a server goes on
when the app closes. A weight patch cannot be sent. The text UI has the same *Run on* choice, the server's lists
and *Add a Hugging Face dataset…* in the files list.

## Drafter

Trains a block drafter for a model a server has loaded. The server's `/amql/drafter-runs` routes do the work; see
[block-drafter-generation.md](block-drafter-generation.md), section 7.1. The page opens from the **Tools** page (the
**Drafter** button, or **Drafter runs…** in its menu) and is also a pipeline stage's settings page.

- **Server and model**: a loaded model on this computer's server or a remote one. The run reads the model as it serves,
  between its requests, and changes nothing the model serves.
- **Data**: a Hugging Face dataset (`hf://datasets/owner/name`), by default
  `hf://datasets/allenai/tulu-3-sft-mixture`, with its refusal and other-language parts left out, so nothing has to be
  downloaded. Or files already in the server's training folder. A Hugging Face token is sent with the request only and
  never saved.
- **Token budget**, **Start** (the model's one-token drafter, a fresh one, or the block drafter it serves) and a
  held-out file of prompts (optional). **Advanced** has the selector rank, layers, window, anchor share, row weighting,
  token loss and learning rate.

The results card shows:
- the state, and the tokens seen of the budget;
- anchors trained, the held-out loss and drafts kept a block, with the per-row rates given the row before;
- the trainer's anchors a second and the data-making tokens a second, shown apart;
- the trainer's memory;
- after **Measure**, the gate: each figure with its value, its bar and pass or fail.

The page always shows the server's note: the engine and the trainer agree on 87.6% of drafts today, below the gate's
97%, so a measure fails and promotion is refused until the cause is found.

A run never promotes itself. Its drafter stays in its folder on the server, and the card says where. **Promote** (only
after a passing measure) is its own confirmed step. It makes a new model-store version of the served container and
reloads the model: its requests wait for the reload, its kept conversations are not carried over, and only this node
changes. A reload that fails puts the version before back, and the card says so. **Roll back drafter** goes back to the
version a promotion replaced.

In a pipeline, a drafter stage takes its model from an earlier stage (no data from earlier stages) and gives none to later
ones. It ends once its run is trained and measured. **Promote if the gate passes** is off by default, and off in pipelines
saved before it existed; ticked, it asks first. A drafter stage runs from Studio, or on the orchestrating server as a
`kind: "drafter"` step.

Not seen yet: the page's windows were built and unit-tested but not opened, and no run has gone against a live server.
The web Studio has the same page (**Training → Drafter**) and stage.

## Classify

Sorts plain data (CSV, TSV, JSON lines or a JSON document, plain or gzip, of any size) with a classifier or
decision model that a server already serves. Rules say which output each row goes to. Each output is written in
blocks you can train on. It runs [`amql-cli classify run`](classify.md) and follows its log.

**Data:**

- Add one file or several (**Add…**, **Remove**, **Up**, **Down**). They are read in order as one stream.
  **Dataset…** adds a Hugging Face dataset in place of a file: its files are streamed from the Hub as the run goes,
  so only the outputs take disk ([hf-datasets.md](hf-datasets.md)).
- Each file is detected: its format, delimiter, header, columns with their kinds and fill rate, and size. The
  selected file's first rows are shown in a grid.
- **Read as**, **Delimiter**, **Header** and **Record path** override detection when it guesses wrong. They are
  kept in the rules.

**Classifier:**

- **Server:** this computer's server when it runs, a remote server added with **Connect to remote server**, or
  another server by its address. A server's API key goes to amql-cli in its environment
  (`AMQL_CLASSIFY_API_KEY`). It is never on the command line or in the output.
- **Model:** listed from the server, kept to the models that classify (or that answer decisions, for decision
  rules). You can also type a name.

**Rules:**

- **New** starts from one of these:
  - **Sort by label:** an output for each label you name, and `other` for the rest.
  - **Keep or drop:** rows at or above a confidence, optionally with one label, go to `keep`, marked for
    training; the rest are dropped.
  - **Empty.**
- **Open…**, the recent list (**▾**), **Save** and **Save as…** work on `*.classify.json` files. The file name says
  *changed, not saved* while the rules shown differ from the file.
- The rules shown are kept between sessions even when unsaved. A run uses a copy, so the file changes only when
  you save.

**The rules editor** has these cards:

- **Classifier:** the kind (classify, or decisions with a state and questions), the input text with
  **Insert ▾** for the columns, the batch size and the other numbers.
- **Rules:** before-rules, rules and otherwise, each an ordered list. A rule is conditions (all or any) on columns,
  labels, confidence or answers, and an outcome: an output, or drop.
- **Outputs:** name, format, whether it trains, and the record written.
- **Blocks:** how large a block grows.

Problems are listed where they are. Preview and Start wait until there are none. The Train page's classification
card opens the same editor in a window.

**Preview** classifies the first rows of the selected file (20 unless changed) and shows, for each row: the label,
the confidence, the rule that matched, where it would go, and the record that would be written. Nothing is
written.

**Output:**

- The run is named after the rules and the first file. It goes in the runs folder (`classify-runs/` in the
  repository, else in the workspace; **Change…** moves it).
- **Advanced** overrides the rules for this run: rows a request, requests at once, block rows, block megabytes,
  and **Pause after (rows)**.
- The command line is shown, with **Copy**.

**Start**, **Pause**, **Resume** and **Stop** are in the header.

- **While a run goes:** tiles show rows read (and how much of the data), decided (and how many by before-rules or
  dropped), failed, rows a second, and time left. Under them are the counts by output and by label, the blocks
  written, the latest errors, and amql-cli's own output.
- **Pause** writes the `PAUSE` file. The run finishes the rows in flight, closes every block and exits.
- **Stop** ends it at once after asking. What was committed is kept.
- **Resume** continues from the last commit with the rules and data the run was started with.
- **Closing Studio** during a run it started pauses the run.
- **Opening the page** while a run is still being written (left going, or started in a terminal) follows it.
- **After a finished or paused run:** **Train on <output>**, for each output marked `train`, puts that output's
  blocks into the Train page's training data in place of what is there, and opens the Train page. Its
  classification card is left off: the blocks are ordinary JSON lines.

**Runs** lists the runs in the folder, newest first, each with its state and counts. Each has **Resume**,
**Show** (or **Follow** for a run another process is writing), **Train on this** and **Open folder**.

**Earlier** and **Later**, under the page title, step through the configurations kept so far
(`classify-history.json` beside `settings.json`, the newest 200). An entry is kept:

- when a run starts ("started run x")
- when the page is left changed, or rules are opened or made over changed ones ("edited")

An entry holds the data files, server, model, overrides and the rules' content. Stepping loads one without
recording. A configuration changed since it was shown is kept first.

The text UI's Classify page has the same settings and run, with the rules by path:

- a summary of the rules and their problems, on the **Rules** tab
- **New** with the same starting points, **Reload** for a change made by hand, and **Save**
- the preview as a text table
- no sample grid

Rules are edited in the desktop window or by hand.

## Tools

![Tools](../screenshots/AMQL%20Studio%20-%20Tools.png)

Every `amql-cli` command is a form, grouped by job, with a search box over names and descriptions. This
includes the subcommands (`entail …`, `ngram …`, `quantise compare`, `distil …`, `swe-bench …`).
**Teaching (distil)** holds the model-as-its-own-teacher tools (`distil loop`, `answers`, `capture`, `fit`,
`trace`, `ask`, `locate`), the refusal tools (`distil direction`, `ablate`, `refuse`, `refusals`), probes and
steering (`distil probe`, `probe-read`, `steer`), fact edits (`distil fact`), an Entail program as teacher
(`entail oracle`, `distil oracle`), the checks on an edit
(`distil copy`, `check`, `protect`), the measurements and what they led to (`distil lens`, `drafter`,
`loop-depth`, `sharpen`) and `bake-patch`. **Memory Packs** holds `memory build`, `eval`, `info` and `bench`;
`swe-bench run` and `swe-bench check` are under benchmarks. **Ingest & Verify** has `bootstrap`, for an
architecture this build has not seen.
Required fields (marked `*`) come first.
The rest are under **Advanced options**, which opens by itself when one of them is set. **Run** (F5) checks the
required fields, then streams the output. The progress bar follows the CLI's `--progress` protocol.

**Run settings** holds the CLI's global options: device, a RAM limit slider (`--max-ram`), a GPU memory slider
(`--gpu-memory`), `--gpu-format`, `--fp4-prefill`, `--verbose` and `AMQL_WEIGHTS`. The exact command line is
shown below the form.

Form values and the run history (status, exit code, duration and an output tail per run) live in a project. A
default project is opened and saved automatically. The ⋯ menu creates, opens or saves projects as
`.amqlproj` files, and sets project defaults (container, tokenizer, patch, component) that fill empty fields.

### Importing a model from Hugging Face

![Import from Hugging Face](../screenshots/AMQL%20Studio%20-%20Import%20from%20Hugging%20Face.png)

**encode** (Home ▸ *Import from Hugging Face*) takes a checkpoint from either of two places:

- **Folder on this computer**: a checkpoint folder holding `config.json`, `*.safetensors` and the tokenizer files.
- **Hugging Face**: paste the model page's URL, or type `owner/name`. Add `@revision` for a branch, tag or
  commit; `/tree/<revision>` URLs work too.

For a Hugging Face model, the form says where the download will go, and fills an empty output folder with one
in the repository's `containers` folder, so the new container shows on the Server page. **Run** downloads the
checkpoint, then encodes it. The download is resumable and checked against the Hub's SHA-256 for every large
file. It is kept, so encoding again does not fetch it again.

The download takes the safetensors weights, config, tokenizer and chat-template files. It skips copies of the
weights in formats the encoder does not read (PyTorch `.bin` when safetensors exist, TF, Flax, ONNX, GGUF,
`original/`). A `.pt` beside the safetensors, such as Von's `option_marker.pt` head, is kept.

**Access token** is only needed for gated or private models. It is passed to that run as `HF_TOKEN` and not
saved. With it empty, a token from `HF_TOKEN` or from `huggingface-cli login` is used. A gated model whose terms
have not been accepted fails with a message linking to its page.

Under **Advanced options** are `--revision`, `--download-dir` (default:
`%LOCALAPPDATA%\AMQL\hf\<owner>--<name>\<revision>`, or `AMQL_HF_CACHE`) and `--all-files`. The separate
**download** command fetches a model without encoding it.

## Explorer

![Explorer](../screenshots/Model%20Explorer.png)

The container explorer shows index facts, components, per-layer attention policies and the object graph. Its
tensors open in a value grid. **Run and display inference…** runs a prompt and fills in the
[inference visualiser](inference-visualiser.md) live. **Open a saved trace…** opens a `--trace-json` capture.

A model a server runs (the search icon beside it) shows every adapter it has, with a box to tick for each: those it runs;
**Not running**, those switched off, those the container carries that it was not given, and those a finished build made for it;
and **Dynamic, learned while serving**, the versions of its [dynamic adapters](server.md#dynamic-adapters). Ticking one
runs it and unticking keeps it for later, once you confirm, on [peers](server.md#adapters-on-every-peer) too
([docs](server.md#switching-an-adapter-off-and-on)). In the text UI, it is an action of the adapter's row. A container on this
machine lists what servers gave its models, to look at only.

**Expert map…** shows what each expert of a mixture-of-experts model is for, for a container with an
[expert map](expert-hints.md#the-map), here or on a server. Every expert is a cell and a layer is a row. Choose a concept to see
which experts its text uses more (blue) or less (red) than usual, or leave it on what each expert is most
for, where a stronger blue is an expert further ahead for one concept than for any other. Click a cell to
list every concept for that expert. The tree's **Experts** branch lists each concept with the ten experts it uses most; the
text UI has the branch, and an action that lists what one expert is for. Studio in a browser draws the same map.

**Run and display inference…** on a server's model or stored container runs there, on its CPU beside the served model, and
draws here as it arrives. The model's adapters are not applied ([docs](server.md#tracing-a-prompt)).

## Text UI (Linux, DGX Spark)

`amql-gui` built for Linux has no WPF window, so it always opens the text UI. It has the same pages and options,
on the same settings and project files: Home, Server, Playground, Train, Tokenizer, Classify, Validate, Tools and Explorer, plus the Monitor and the
inference Visualiser, which are windows of their own on the desktop and pages here. On Windows, `amql-gui --tui`
(or `AMQL_STUDIO_UI=tui`) opens it in a console window of its own.

Build it for the Spark (linux-arm64), on the Spark or from Windows, as one self-contained folder with
`amql-server` and `amql-cli` beside it:

```bash
scripts/publish-linux.sh                    # → bin/linux-arm64/Release   (RID=linux-x64 for x86-64 Linux or WSL)
```

```powershell
scripts\publish-linux.ps1                   # the same from Windows; copy bin\linux-arm64\Release to the Spark
```

On the Spark, build the CUDA library and put it beside the server (it picks `sm_121` from the GPU itself):

```bash
CLI_OUT=bin/linux-arm64/Release bash native/amql_cuda/build-cuda.sh
bin/linux-arm64/Release/amql-gui                     # in a terminal: ssh -t, tmux, a console
```

The folder needs no .NET install. Run it inside `tmux` to keep the server running when the SSH session drops:
the server is a child of the app, so it ends with the session otherwise (or when the app quits, unless
**Stop the server when AMQL Studio closes** is off under Server ▸ Advanced).

What changes in a terminal:

| On the desktop | In the text UI |
|---|---|
| Navigation rail | The page list on the left, or Alt+1 … Alt+9 and Alt+0. The server's state and Start/Stop stay in view below it. |
| Forms of text boxes, check boxes and combo boxes | A list of settings: Enter changes the selected one (a prompt, a choice, a path), Space flips a switch or steps a choice, and the selected setting's help is shown underneath. |
| Expanders (Advanced, Run settings) | Tabs (Ctrl+PgUp / Ctrl+PgDn, or click), or sections of the settings list. |
| Folder and file dialogs | A path prompt: type or paste it (`~` is your home folder), or Browse… for the file dialog. |
| Right-click menus | Enter on the selected item opens the same choices. |
| Sliders | A number of GB, checked against the same range. |
| Chat bubbles | A transcript; thinking is shown with a `┊` margin. |
| Monitor charts | Sparklines of block characters, five minutes wide when the terminal is. |
| The Train page's loss chart | Two sparklines, training and held-out loss, each between its lowest and highest value. Runs and the output are tabs. |
| The Tokenizer page's chart | Three sparklines over the size: bytes per token, compute per byte (with where it is least) and the embedding's share. The live adjustments, what follows a finished run, the runs and the output are tabs; Roll back picks a size from a list of the points. |
| Visualiser's zoomable map | A grid: one row per kind of operator, one column per layer, coloured on the same ramps. Arrows move, `[` `]` step, Enter offers the edit commands. |
| Copy to clipboard | The terminal's clipboard through OSC 52, so it works over SSH in terminals that allow it. Text boxes show the command as well. |

Keys: F1 help, F2 start or stop the server, F5 run the Tools command, F7 the Monitor, Ctrl+Q quit. In a
multi-line prompt Enter adds a line and Ctrl+S accepts.

On the GB10 the GPU shares the system's memory and `nvidia-smi` reports no memory of its own. The Server page
and the Monitor show the machine's memory for it, marked *shared*.

`amql-gui --tui-snapshot <dir>` draws every page off-screen into `<dir>/<page>.txt` and exits: a check that the
text UI starts and lays out on a new machine (on Linux it still needs a terminal; `script -qec` provides one).
`AMQL_TUI_TRACE=1` writes key and focus changes to stderr.

## How it finds amql-cli and amql-server

There is no setting for where the executables are. AMQL Studio looks beside itself, in the folder above it, in
the repository's build folders for its own runtime, `bin/win-x64/Release` and `bin/win-x64/Debug` (or
`bin/linux-arm64/…` on the Spark), and `bin-dev` (found by walking up to `AMQL.slnx`), and on `PATH`. It uses the most recently built copy. A copy whose libraries are missing from its
folder (a partial build output) is skipped. On Linux it looks for `amql-cli` and `amql-server` without the
`.exe`. With no build at all but a repository present, it runs the
project from source with `dotnet run`. The Home page and the Server page show which build is in use. The Tools
page's ⋯ menu looks again after a rebuild, and starting the server always looks again.

## Where settings live

On Linux `%LOCALAPPDATA%` is `~/.local/share`.
`AMQL_STUDIO_SETTINGS=<folder>` puts all of these in that folder instead (a test or snapshot run that must not
read or change your own settings).

| What | Where |
|---|---|
| Model folders, server setup, playground choices, window position | `%LOCALAPPDATA%\AMQL Studio\settings.json` |
| The cluster key | in `settings.json` encrypted with DPAPI (Windows); `~/.local/share/AMQL Studio/cluster-key`, mode 0600 (Linux) |
| Remote servers (name, URL, their cluster partners) | `settings.json`; each API key encrypted with DPAPI (Windows) or in `remote-<id>.key`, mode 0600 (Linux) |
| The server's model list as last started | `%LOCALAPPDATA%\AMQL Studio\server-models.json` |
| The Classify page: data files, rules file and the rules shown, server, model, runs folder, overrides | `settings.json`, as `classify` |
| The Classify page's history of configurations | `%LOCALAPPDATA%\AMQL Studio\classify-history.json` |
| Rules shown on the Classify page but not saved, as a run reads them | `%LOCALAPPDATA%\AMQL Studio\classify\working.classify.json` |
| The Pipeline page: the pipelines folder, the one open, recent ones | `settings.json`, as `pipeline` |
| A pipeline: its stages, their settings, runs and results | `pipeline.json` in the pipeline's folder |
| Tool form values and run history | the open project (`%LOCALAPPDATA%\AMQL Studio\Default.amqlproj` unless you chose another) |
