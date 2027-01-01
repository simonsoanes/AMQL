# amql-server — HTTP endpoints for AMQL containers

`amql-server` loads one or more VINDEX3 containers and serves each on the endpoints its recorded facts say it
can answer. Nothing is guessed from a model's name: a container that cannot serve an endpoint is not offered
on it, and the startup log says why.

```bash
dotnet build -c Release src/Amql.Server
./bin/win-x64/Release/amql-server --model von=<von-container> --model chat=<qwen-container> --model emb=<embedding-container> \
                          --urls http://127.0.0.1:8000 [--api-key KEY] [--max-tokens N] [--no-warm] \
                          [--adapter [id=]<dir>[,<dir>…]] [--think] [--temperature T] [--top-p P] [--top-k K] \
                          [--vote K] [--vote-temperature T] \
                          [--config <models.json>] [--state <file>] [--cluster-listen IP:PORT] [--cluster-name NAME] [--max-ram GB] [--gpu-memory GB] [--cpu] [--no-batch] [--batch-bf16]
```

[AMQL Studio](amql-studio.md) starts and stops the server with the models you choose and shows what it is
doing; everything below applies whichever way it is started.

| Container | Endpoints |
|---|---|
| Von decision model (ModernBERT + option-marker head) | `POST /v1/decisions`, `POST /v1/systemone` (OpenJEV's path), `POST /api/v1/decisions` (jevai.org's `{ code, message, data }` envelope) |
| Generative or readout decision model with a `decision.json` (KnowLine, Tev1, d3; [docs](decision-models-tev1.md)) | the same three decision endpoints; decisions only, never chat |
| Embedding container (`convert-to-embedding`, an `embedding` surface) | `POST /v1/embeddings` |
| nomic-bert embedding model (nomic-embed-text-v1.5) | `POST /v1/embeddings`, on the GPU when there is one ([docs](embedding-models-nomic-embed-text.md#65-serving-the-dedicated-nomic-bert-encoder)) |
| Generative decoder with a chat template | `POST /v1/chat/completions`, `POST /v1/responses`, streaming (SSE) or not, with the reasoning and tools its [template](#chat-templates) writes |
| Every model | `GET /v1/models`, `GET /v1/models/{id}` (with `capabilities` and `container`, and for chat models `context_length`, `tools`, `thinking`, `adapters` and `defaults`), `GET /health` |
| The server itself | `GET /amql/status`: what it is doing (see [Status](#status)) |
| Studio | `/studio/`: [AMQL Studio in a browser](#studio-in-a-browser), and `GET /amql/nodes`, `GET /amql/status/stream` |
| Agents | `POST /mcp`: every operation as a [Model Context Protocol](#mcp) tool |
| Management | `PUT`/`DELETE /v1/models/{id}`, `POST /v1/models/{id}/load`, `/unload` (see [Models at run time](#models-at-run-time)); the cluster routes (see [Clusters](#clusters)) |

A sequence classifier or a bare encoder loads but is offered no endpoint (the log notes `amql-cli classify`).

## As a systemd service (Linux)

A host that only serves (an inference node, a cluster node) can run `amql-server` on its own as a systemd
service, without [amql-manager](manager.md); a host that wants managed models, jobs and release updates
installs the manager's service instead (`install-linux.sh`), not both on one port.

```bash
sudo scripts/service/install-server-linux.sh dist/amql-1.1.0-linux-arm64.tar.gz      # or a published folder
sudo URLS=http://0.0.0.0:8000 MODELS="chat=/srv/models/qwen3.5-4b" SERVER_ARGS="--gpu-memory 20" \
     scripts/service/install-server-linux.sh dist/amql-1.1.0-linux-arm64.tar.gz
sudo CLUSTER_LISTEN=0.0.0.0:7100 CLUSTER_KEY_FILE=key.txt [CLUSTER_CAPACITY=12] [ADD_FIREWALL_RULE=1] \
     scripts/service/install-server-linux.sh dist/amql-1.1.0-linux-arm64.tar.gz
sudo scripts/service/install-server-linux.sh --uninstall                             # PURGE=1: data and settings too
```

| Path | What |
|---|---|
| `/opt/amql-server/bin/` | the release folder (`ROOT`); the one before an upgrade is kept in `bin.previous` |
| `/etc/amql-server/amql-server.env` | the settings: `AMQL_URLS`, `AMQL_API_KEY`, `AMQL_SERVER_ARGS` (models and any other arguments), `AMQL_CLUSTER_ARGS`, `AMQL_CLUSTER_KEY`. Mode 600, root only (systemd reads it before dropping to the service user). Written once; edit it, then `systemctl restart amql-server` |
| `/var/lib/amql-server/` | `containers/` (the [model store](#the-model-store)), `state.json` (models [added at run time](#settings-that-survive-a-restart)) (`DATA`). Training runs are in `containers/.train-runs/` |

- **Models:** without `MODELS` the server starts empty; models put with `PUT /v1/models/{id}` or sent to the
  store are kept in the state file, so they come back after a restart. The service user (`amql`, added to
  `video` and `render` for the GPU) must be able to read any model folder named outside the store.
- **Key:** generated on the first install and printed once (`API_KEY=none` serves without one; then only this
  machine may add or remove models). A rerun keeps the settings file and changes only what it is given.
- **The unit:** `Type=notify` (the server says it is ready once it listens; `START_TIMEOUT`, 30 minutes by
  default, covers loading big models first), `Restart=on-failure` except for exit 2 (a refused start: bad
  arguments, or `--cluster-listen` without a GPU), `LimitMEMLOCK=infinity` for pinned host memory and RDMA.
  Logs: `journalctl -u amql-server -f`.
- **Self-update:** `POST /amql/update` ([cluster updates](cluster-update.md)) works under the service: the server
  hands systemd its successor as the main process (`MAINPID=`), so the service stays up through the swap, and
  the successor keeps the same `--state` file. A later restart of the unit runs `/opt/amql-server/bin` again:
  install a release there to keep an update.

## Several models

One server serves any number of models, each under its own id, and a request picks one with `model`. Give them
as `--model id=<dir>` (repeatable), or in a `--config` JSON file, where each model also gets its own adapters
and defaults. Paths are relative to the file, comments and trailing commas are allowed, and an unknown setting
is refused at startup:

```jsonc
{
  "models": [
    { "id": "qwen-think", "path": "qwen3.5-0.8b", "adapters": ["adapters/stop-circling"],
      "think": true, "temperature": 0 },
    { "id": "qwen", "path": "qwen3.5-0.8b", "think": false, "max_tokens": 1024 }
  ]
}
```

`"kv_dir"` gives a model its own folder for paged-out prompt state (see [Concurrency](#concurrency)).
A model's own settings (`think`, `max_tokens`, `temperature`, `top_p`, `top_k`) come first, then the server's flags,
then the built-in defaults; a request's own fields override all of them. A model that thinks by default gets
4096 tokens unless something says otherwise. The same container may be served under several ids, here with and
without adapters; each loads its own copy. `GET /v1/models` lists every model with what it serves and the
defaults it applies, and `GET /v1/models/{id}` returns one (404 `model_not_found` otherwise).

## Routing, concurrency, auth

- A request's `model` names a loaded model by id (`--model id=<dir>`, default: the directory name). An unknown
  id is a 404 `model_not_found`; a model that does not serve the endpoint is a 400 `model_not_supported`.
  Omitting `model` is allowed when exactly one loaded model serves the endpoint. For decisions, `model` names
  TypeSafe's hosted Jev (`openjev`, `typesafe-ai/jev`), so any unmatched name falls back to the sole Von model;
  the response reports the version actually served.
- A chat model on the GPU engine batches its requests (see [Concurrency](#concurrency)).
  Prompt-only models can batch decision questions. Independent decision and embedding queues
  can run alongside generation. Models using shared CUDA staging buffers take turns to avoid
  overwriting each other's activations. On CPU, different models run in parallel. Generation runs off the request thread,
  streams through a channel, and stops at the next token when the client disconnects, streamed or not, a reply
  regenerated by an agent rule and a vote's answers included. A request whose client went while it waited is
  not started. A prompt being read is given up between slices of a long prompt in a batch; a prompt read in
  one piece (a model served one request at a time, or a contrast's second sequence) is read whole first.
- `--api-key` (or `AMQL_API_KEY`) requires `Authorization: Bearer <key>` on `/v1/*`, `/api/*`, `/amql/*` and `/mcp`;
  `/health` is open. Without a key the server logs that it is unauthenticated — bind it to loopback.
- Weights are warmed at startup (one short forward pass per model) so the first request does not pay for
  widening them; `--no-warm` skips that.

## MCP

`/mcp` is a [Model Context Protocol](https://modelcontextprotocol.io) endpoint (Streamable HTTP, no sessions): every
operation of this API as a tool, for an agent such as Claude Code. It is always on, and a tool call can do exactly what
the same caller can do over HTTP.

```bash
claude mcp add --transport http amql http://127.0.0.1:8000/mcp --header "Authorization: Bearer KEY"
```

- **The tools are the server's routes.** Each route is one tool (`chat_completion`, `list_models`, `put_adapter`,
  `start_training_run`, …), and its description names the route, so the rest of this page describes it. A route's
  path and query values are arguments; a JSON body goes in `body`, with the fields the route takes.
- **Fewer tools.** There are about 160, near 100 KB of descriptions, which is more than some clients take. The address
  chooses: `/mcp?groups=inference,models` offers those groups, `/mcp?read_only=true` only tools that change nothing on the server.
  What is not offered cannot be called either. This narrows one connection; it is not a permission, since whoever holds
  the key can leave it out. The groups are `inference`, `models`, `adapters`, `containers`, `training`, `micromodels`,
  `voices`, `cluster`, `compute`, `system` and `internal` (what servers ask of each other). `/mcp?groups=compute` gives a
  model's agent host just the two [checked expression](#checked-expressions) tools.
- **Who may.** `--api-key` applies as on `/v1`. A call carries its caller's address, so with no key only this machine
  may change the server, and cluster keys are set only from it. With no key, a browser's request is refused (403
  `origin_not_allowed`) unless its page is from this machine or a plain IP address, so that a web site cannot reach the
  endpoint through a name of its own.
- **Files.** What a route takes as bytes is given in `content` (text) or `content_base64`; a form (`transcribe`,
  `add_voice`) in `form` and `files`. Audio and images come back as such, other binary files as a resource. An answer is at
  most 48 MiB: result files of runs are read in pieces with `offset` and `length`. A container of any size is better sent over HTTP
  (AMQL Studio does), since every byte here passes through the client as base64.
- **One answer to a call.** Chat, responses, speech and transcription answer whole, whatever `stream` says. A client that asks for
  progress is told every 5 seconds that the call is still going. One that goes away ends its call, as over HTTP.
- **Failures** are tool results marked as errors: `HTTP 404: {"error": …}`, with the route's own error.
- **Not tools:** `/amql/status/stream`, which never ends (`get_status` gives the same), and the two WebSockets,
  `/v1/realtime` and `/amql/micromodels/stream`. `transcribe`, `chat_completion` and
  `speak`, and `micromodel_predict` and `micromodel_observe`, do the same work a request at a time.

In the log and in `GET /amql/status` a call appears as the request to its route that it is. A new route is a tool
without further work, named after its path; `McpCatalog` gives it its name, arguments and description, and
`McpServerTests` fails until it does.

## Studio in a browser

Open `http://host:8000/studio/` (or `http://host:8000/`) on any machine, a phone included: AMQL Studio, served by the
server itself, with nothing to install. It has the Dashboard (this server and its [peers](#peers)), the Monitor, the
cluster, and a Server page (version, updates checked and rolled out, the machine); the models with their settings,
adapters, dynamic adapters, trained weights and explorer; the model store (send a container folder from the browser, as a
new one, a replacement or an update of the served one; versions; folding adapters in); micromodels; a Playground (chat
with thinking, images and tools, and any API request); and training: runs followed live, Train, Validate, pipelines,
adapter builds, optimise and persona runs. [AMQL Studio on the web](studio-web-ui.md) says what is in it and what stays
in the desktop app.

- **Keys.** The page asks for the `--api-key` once and keeps it until the tab closes, or on that browser when told to. A
  server with no key is only watched from other machines; it is changed from its own, as over the API. The key travels as
  the server is reached: over plain `http` anyone on the path can read it.
- `--no-studio` serves no page. `GET /` then answers 404 to a browser too, as it always does to an API client.
- **A Hugging Face token** for datasets is kept as the key is and sent only with what reads a dataset. Anything that
  deletes, stops, replaces or restarts asks first, naming the thing and the server.
- `--studio-origins http://host:port,…` names other servers whose page may call this one, and which this one's page may
  call: a **Server** list then chooses between them. Name each on the other. Peers need none of it on the Dashboard, since
  the server asks them itself. A page from another origin may read `X-Log-Length` and `Content-Range` (a log followed
  from where it was read to, part of a file) and send `Range`.

`GET /amql/nodes` is the Dashboard's answer: `nodes`, this server first (`self`), then each peer, asked with this
server's key: `url`, `reachable` (`error` when not), `host`, `build`, `uptime_seconds`, `generating`,
`tokens_per_second`, `totals`, `models` (`id`, `state`, `active`), `cpu_percent`, `memory`, `gpu_percent`, `gpus` and
`history` ([Status](#status)). `?peers=false` leaves the peers out. A caller who may not read `GET /amql/peers` gets
this server alone, and `peers_hidden` says how many there are. `GET /amql/status/stream` sends the status document once
a second as Server-Sent Events, until the reader leaves or the server stops.

## Memory and device

- `--max-ram GB` is the RAM the process aims to stay under. It selects the lean working set, as
  `amql-cli --max-ram` does, unless `AMQL_WEIGHTS` chose a mode: weights stream through a cache sized to fit.
  That is slower, but it serves models larger than memory.
- `--gpu-memory GB` caps the GPU memory the process may hold: every model's weights, dense cache, KV caches and
  scratch, and the runtime's own. What can be sized (KV budgets, expert stacks, the n-gram table, the dense cache,
  conversations kept on the device) is sized under it; weights that cannot fit stop the load with the cap and the
  need named; after a load the server logs what it holds beside the cap, and warns when a full batch of 8 replies
  would not fit in what is left. 0 keeps every weight on the host. Without
  it the loader takes the device's free memory, less a margin. See "Device memory under --gpu-memory" in
  [gpu-performance.md](gpu-performance.md).
- `--cpu` serves on the CPU even when a GPU is available.
- Without `--kv-format`, a model's KV cache is stored in the format its container records it was tuned with
  (`kv_format` in the index's `quantisation` record, written by `amql-cli quantise --kv-format nvfp4`), so a
  model tuned for an NVFP4 cache gets one unasked. A container that records none gets FP16.
- Without `--ngram-format`, a model's n-gram table rows are held in the form its container records
  (`ngram_format` in the same record: `stored`, `q8` or `nvfp4`; `amql-cli --ngram-format nvfp4 quantise …`
  writes it). The table stays in the container as it was trained and is rounded as it loads, so the record
  names what the model was measured with and what a machine has to hold: Qwen4-35B-A3B's table is 38.1 GiB
  of pinned host memory as stored (BF16), 21.5 GiB at Q8 and 11.9 GiB at NVFP4. On that model the three
  gave the same perplexity on four 4,096-token texts (within 2%, in both directions) and 79 or 80 of 80 on
  the hard reasoning suite. A container that records none holds the rows as stored.
- The GPU engine's KV cache is otherwise FP16 (`--kv-format fp16`): half f32's memory (32 KiB a token on
  Qwen 3.5 4B), a little faster decode at long contexts, and on the 4B no measurable difference from f32
  (perplexity 10.325 against 10.326, the same top token at all 8,192 positions). Paged-out files are half the size
  too. `--kv-format f32` (or `AMQL_KV_FORMAT=f32`) keeps the values as computed.
- `--max-context N` (`1M`, `512K`, a token count; `"max_context"` per model in `--config`) serves a model at a
  context length other than its own. A conversation that fits the trained length runs exactly as before; one
  that will go past it runs extended rotary frequencies (`--rope-extend`). Past 256K, use `--kv-format nvfp4` and
  a `--kv-gpu-budget` that holds the state (about 11 GB at 1M on Qwen 3.5 4B), or it is released after each
  reply. Reading 1M tokens takes about half an hour. See [Running a model past its trained
  context](context-extension.md).
- `--kv-format nvfp4` stores the GPU engine's KV cache as NVFP4: ~7x less memory a token on Qwen 3.5 4B
  (592 bytes a position instead of 4,096), faster decode at long contexts, and paged-out files 7x smaller.
  Replies differ slightly from f32 KV's (perplexity +0.4%, KL 0.008 on the 4B). See [The KV cache](kv-cache.md).
  With it, each conversation's system prompt, tools and first user message stay out of the 4-bit rounding
  (`--kv-exact-prefix auto`, the default; `N` tokens, or `0` for none), so the instructions every later token
  reads keep their precision (at most 16,384 tokens of them, so a document as the first message does not fill
  the GPU). They are kept at FP16 by default: half f32's memory, and on the 4B no measurable
  difference from f32 (KL under 0.00005, the same top token at all 8,192 positions). `--kv-exact-format f32`
  keeps them at f32, bit for bit an f32 cache's.

## Status

`GET /amql/status` reports what the server is doing, for a monitor to poll. AMQL Studio's Monitor reads it once
a second. It returns:

- `process`: pid, working set, private bytes, managed heap, CPU seconds, and whether the GPU is in use.
- `totals`: requests and failures since start, and requests and completion tokens over the last minute,
  `prompt_tokens_read` (prompt tokens computed since start, embeddings and decisions included, those found in a cache
  not; it grows while a prompt is read, so two polls give the rate) and `prefill_tps_last_minute` (the last minute's
  prompt tokens over the time spent reading them).
- `history`: the last hour, one array of 60 a figure, oldest minute first, the last entry being the minute under way
  (`minute`, UTC): `requests`, `failures` and `completion_tokens` of requests that finished in it, and the means of
  `active` (requests in flight), `gpu_percent` and `cpu_percent`, sampled every 15 seconds (null where nothing was).
- `models`: for each model, its capabilities, the requests in flight, requests, errors, prompt and completion
  tokens, mean decode and prompt tokens/s (`mean_decode_tps`, `mean_prefill_tps`: the last five requests), last use, context length, adapters and load notes.
- `active` and `recent` (the newest 50 of 200 kept): each request's path, model, status, prompt and
  completion tokens (streamed so far for an active one), seconds, `ttft_seconds` (time to first token, from
  when generation starts), `decode_tps` (tokens after the first over the time after it),
  `prefill_tps` (prompt tokens read over the time reading them, without the wait for a turn; an embedding request
  has this and no `decode_tps`) and finish reason.
  A request sent with an `X-Request-Id` header (or `X-Correlation-Id`, `X-Client-Request-Id`; the first one
  present, at most 128 characters) carries it as `client_request_id`, so a client can find its own.
  `GET /amql/status?client_request_id=<id>` keeps both lists to the requests sent under that id, the recent
  ones out of all 200 kept.

Health checks, `/v1/models` and status polls are left out of the counts and lists. The endpoint needs the API
key when one is set. Each model also reports its `state` (see below), and `error` when it failed.

### The host

`GET /amql/system` reports the machine the server runs on, for a monitor on another machine (AMQL Studio's
remote servers), which cannot run `nvidia-smi` there itself: `host`, `os`, `architecture`, `processors`,
`cpu_percent` (the whole host, measured between two calls: null on the first), `memory` (`total_bytes`,
`available_bytes`), `gpus` (each GPU nvidia-smi lists: `index`, `name`, `memory_total_bytes`,
`memory_used_bytes`, `utilization_percent`, `temperature_c`, `power_watts`, and `unified` for a GPU that shares
the system's memory, whose figures are then the machine's), `process` (`pid`, `working_set_bytes`,
`cpu_seconds`, `gpu_bytes` where the driver reports memory per process, not under WDDM), `uptime_seconds` and,
with a model store, `store` (`path`, `free_bytes`). nvidia-smi runs at most once every two seconds whatever the
number of callers; without it `gpus` is empty. The endpoint needs the API key when one is set.

## The model store

The model store is a folder of containers that another machine can list, send to and delete from over HTTP, so a
server can be given a model without a share or a copy by hand. AMQL Studio's *Send to remote servers* uses it.
It is on by default: the folder the first model's container is in (`--model D:\models\qwen` makes it
`D:\models`), else `containers` beside the `--state` file, else `%LOCALAPPDATA%/amql/containers`.
`--model-store DIR` (or `AMQL_MODEL_STORE`) names another. The server prints which it uses as it starts. Servers
that serve containers of one folder share the store: an update sent to one can delete a superseded version
another still serves, so give each its own, or `--model-store`, where that matters. The routes
change the host's disk, so they follow the model routes' rule: the API key when one is set and, with none,
callers on this machine only (403 `management_needs_api_key`).

The store also holds [micromodels](micromodels.md#in-the-model-store) (`POST /amql/micromodels` makes one
there): their containers are listed with `kind: "micromodel"` and travel, back up and provision like any other.

A container is sent, backed up and published to Hugging Face with its adapters: the built-in ones and those
[added to a model](#where-added-adapters-are-kept), which run on the other machine as they did here under the same
model id. What stays behind is its `kv-cache/` and the text a dynamic adapter store recorded from requests and
replies. An export to a Hugging Face checkpoint or GGUF has no adapters in it.

| Route | Body | Does |
|---|---|---|
| `GET /amql/containers` | | `{store, free_bytes, data: [{name, path, bytes, files, models, versions, kind}], incoming: [{name, bytes, received}]}`; `models` are the ids that serve each container; `versions: [{version, path, retained_until, models}]` its version folders, oldest first |
| `POST /amql/containers/{name}/upload` | `{"files": [{"path", "bytes"}, …], "replace"?: false}` | begins an upload, or resumes the same one (the same manifest); answers each file's `received` bytes. 409 `container_exists` without `replace`; 507 `insufficient_storage` when the disk lacks the room left to send plus 1 GiB |
| `PUT /amql/containers/{name}/files?path=&offset=` | the bytes | writes a piece of a file from `offset` (the file is cut there first, so a piece sent again replaces itself); 409 `upload_gap` past the file's end; answers `received` |
| `POST /amql/containers/{name}/commit` | `{"files": [{"path", "sha256"}, …], "replace"?: false}` | checks each file's size and SHA-256 (reading back what was sent or changed; an unchanged file's hash is kept, see below), then moves the folder into the store: 201 `{name, path, bytes, files}`. A file that differs is discarded (422 `upload_corrupt`) and the upload resumes without it |
| `POST /amql/containers/{name}/files/base?path=` | | an update's file: seeded from the store's current copy, answers each block's SHA-256 (see below) |
| `POST /amql/containers/{name}/fold` | `{"model", "adapters": [names], "as"?}` | writes the container with some of the model's adapters folded in (see *Folding adapters into the container*): staged as an update of `{name}`, or a new container `as` |
| `POST /amql/containers/{name}/versions/{n}/retain` | `{"until": "<ISO 8601 time>"}` | keeps version `n` from being swept until then (see *Keeping an old version*) |
| `DELETE /amql/containers/{name}/versions/{n}/retain` | | keeps it no longer; it goes at once unless it is the newest or served (`deleted`) |
| `DELETE /amql/containers/{name}/upload` | | drops an upload in progress |
| `DELETE /amql/containers/{name}` | | deletes a container; 409 `container_in_use` while a model's path is it |

A name is one folder name (letters, digits, `.`, `_`, `-`, `+`, not starting with `.`); a file's path is
relative and `/`-separated, with no `..`, drive or root (400 otherwise). Uploads in progress are kept under
`.incoming` in the store, so one broken off by a dropped connection or a restart resumes where it stopped.
Replacing a container that a model serves is refused (409 `container_in_use`) unless it is sent as an update.

### Updating a container in place, even while it is served

An upload begun with `"update": true` (it implies `replace`) is a new version of the container the store holds
under that name. Its answer marks each file the current container also has with `"base": true` (as does the answer to an
upload with `"replace": true` when the store holds the container); for each,
`POST /amql/containers/{name}/files/base?path=` copies the current file into the upload (cut or grown to the
manifest's size) and answers `{seeded, bytes, block_bytes, blocks}`, the SHA-256 of each 16 MiB block. The sender
compares those with its own blocks and sends only the ones that differ, as `PUT …/files?path=&offset=&patch=1`
(written over the seeded copy, nothing cut). Files the current container lacks are sent whole as usual. All of
this happens beside the served files: the models keep serving.

**Unchanged files are not hashed again.** A container keeps its files' hashes in `file-hashes.json` in its folder: for
each file its size, modified time, SHA-256 and the SHA-256 of each 16 MiB block. Both ends have one: the sender's is
written as a file is first sent, the store's as it is committed. An update compares the two records, so a file that did not
change is neither read by the sender, nor sent, nor hashed by either (the server still copies it into the new
version). A file whose size or modified time differs from its entry has changed: it is hashed again and its entry
replaced. Hashes that are missing (a container from before they were kept, or put in the store by hand) are taken the
first time they are wanted, and kept. The commit reads back and hashes what was sent or changed; for a file taken over
unchanged it trusts the record, so it does not notice a copy damaged on the disk since: delete `file-hashes.json` to have
everything read again. The record describes the files on one disk and never travels with the container.

The commit with `"update": true` checks every file's SHA-256 as any commit does. A container nothing serves is
simply swapped. When models are served from it, the new files become a **new version folder** beside the served
one (`{name}@2`, `{name}@3`, …; the store lists the container once, as its newest version), so nothing is moved
under files an engine has open, and each model is updated one of two ways:

**Weights swapped in place (no reload).** When the only files that differ are weight segments (`index.json`
compared without the segments' hashes; tokenizer, template and config the same) and the model is loaded and
served by the batch scheduler on one GPU, the new weights replace the old under the running engine:

1. the engine's own plan is built again over the new files into a *staging* engine (its own device memory,
   stream and caches) while the model goes on serving; each device buffer must match the serving engine's in
   size and order (when they do not, the model is reloaded instead);
2. between two steps, the staged buffers are copied over the serving ones device to device, and the device is
   held only for that copy (milliseconds); the pointers do not change, so captured graphs stay valid;
3. when the device lacks room for a second copy of the weights, they are built straight over the serving ones
   instead, the device held for the whole build (seconds), with no reload or warm-up.

Requests in flight are not stopped: their next token reads the new weights (their keys and values so far were
computed with the old ones). Prompt states kept for reuse, and the disk tiers of paged and frequent prefixes, are
dropped until the model is next loaded. The model's path now names the new version; the old version is deleted
once nothing has it open (on Windows, when the model is next unloaded; a sweep runs at each listing).

**Reloaded.** Otherwise (more than the weights changed, a distributed model, an embedder, a model not loaded
yet, or a swap that failed):

1. each model stops taking new requests; they **wait**, they are not refused, and those in flight finish;
2. the models are unloaded, pointed at the new version, and loaded and warmed again;
3. if a model does not load, every model is unloaded, pointed back at the old version and loaded again, and the
   commit answers 422 `update_failed` (the new files go back to the upload, to be mended and committed again).

The answer adds `swapped` (`[{model, mode: staged|overwritten, built_ms, held_ms, not_staged}]`), `reloaded`
(model ids) and `outage_ms` (the longest any model's requests were held). A cluster node looking for a
coordinator's container by folder name also tries every version of that name, the identity check picking the
coordinator's.

**Dropping adapters with the update.** The commit may add `"drop_adapters": ["r-…", …]`: adapters (LoRAs or
Entail adapters, by the names `GET /v1/models/{id}/adapters` gives) that leave the models served from the
container in the same step as their weights change, so an adapter folded into the new files (below) does not go on
twice. Each name must be one a model served from the container runs, and the commit must be an update of a
served container (400 otherwise, before anything moves; the upload is kept). A dropped LoRA leaves the model's
list. A dropped Entail adapter in a list of the model's own is replaced in its place by the new container's adapter
of that name when the container carries one, and leaves otherwise; a model with no list of its own runs the
container's adapters, which now include the folded ones. A weight swap in place builds the new weights without the
dropped LoRAs and the list loses them only once those weights are in place; dropping an Entail adapter makes the
model reload instead. On a reload the changed lists go with the new path, and a failed reload puts the old path
and the old lists back together (422 `update_failed`).

The guarantee is **per model**: a model's weights and its adapter lists change together or not at all. Across the
models of one commit it is not all-or-nothing — an in-place swap cannot be rolled back once it has happened. The
models that need a reload go first (together, and a failure rolls every one back before any swap, so that common
case is all-or-nothing); the in-place swaps go last. A swap that fails leaves that model on its old weights and tries
a reload of it alone; if that too fails the model stays on its old files. The answer's `model_states: [{model, state,
detail?}]` says, per model, `changed` / `reverted` / `failed`, so a partial result is reported truthfully rather than
as a bare error (`revert_to` reports the same).

**`effective_weights_unchanged`.** The answer to an update adds `dropped_adapters` and, for each model served from
the container, `effective_weights: [{model, unchanged, device, managed, first_difference}]`, compared before
anything is swapped: the old files with the model's LoRAs at their weights, against the new files with those LoRAs
left after the drop. Every tensor of every weight object is compared: a segment whose recorded SHA-256 is the same
in both indexes and that no LoRA touches is taken as the same bytes; any other tensor no LoRA touches is compared
byte for byte; a tensor a LoRA touches on either side is built as each path holds it and compared bit for bit,
`device` as the device engine holds a merged LoRA (a BF16-stored matrix rounded back to BF16) and `managed` as the
managed path does (f32, unrounded). `unchanged` is true only when both are. `effective_weights_unchanged` is
true only when every model was compared and is unchanged, false when any differs, and null when none serves the
container, or one could not be compared (`not_compared` says why: for instance a model served from a copy
converted at load by `--gpu-format`). It covers the weights alone, not Entail adapters, the tokenizer or the
template. The cost is reading the segments that changed, and building the tensors LoRAs touch; it runs off the
request thread.

### Folding adapters into the container

`POST /amql/containers/{name}/fold {"model": "<id>", "adapters": ["r-…", …], "as"?: "<name>"}` takes the named
adapters of those the loaded model runs now (LoRAs at the weight they are served at, Entail adapters in the order
named) and writes the container the model is served from (a version of `{name}`) with them made part of it, as
`amql-cli fold` does (README): each LoRA added into the stored F32 or BF16 matrices as the device engine holds the
live merge, each Entail adapter attached under `adapters/` after those carried, every other file and tensor byte for
byte, and an entry appended to `index.json` `"folded"` (LoRA names, weights, `adapter_sha256` (the adapter
identity the adapters list gives) and the SHA-256 of each of their files; Entail names and `adapter_sha256`; each
tensor changed and its stored format; each adapter's `path` is the folder it was folded from, which a revert can
name). With `as` another name the result is a new container in the
store (409 `container_exists` when the name is taken). Without it, or with `{name}` itself, it is staged as an
update of `{name}` (409 `upload_exists` when one is in progress): a complete upload, ready to commit with
`{"update": true, "files": <the answer's files>, "drop_adapters": <the adapters folded>}`, which swaps the weights in
place when only weights changed (the `"folded"` record does not count as a change) and drops the adapters in the
same step. The fold runs off the request thread and the answer (201 `{name, staged, path, loras, entail, tensors,
adapters_carried, notes, files: [{path, bytes, sha256}]}`) comes when it is written. Refused: an adapter the model
does not run (400 `adapter_not_found`), a model not served from `{name}` or not loaded (409), and whatever the fold
refuses (400 `fold_refused`: a target stored in another format, a matrix of an object with more than one
representation, an Entail name the container already carries). A BF16-stored target is rounded once after the
update is added, as on the device; the managed path holds a live merge unrounded, so there the folded weights
differ by that rounding, a near tie can flip, and the answer's `notes` say so.

`"trained": true` folds the weights the model was trained to in the server and serves unsaved ([remote-training.md](remote-training.md),
"Training the loaded model"), alone (`adapters` may then be left out) or with the adapters named. They are added
before the LoRAs, as the server builds its weights. A matrix is written as a LoRA's is; any other tensor (a norm's
scale, a bias) gets its stored values plus the delta, rounded to its stored F32, BF16 or F16. `index.json`'s entry
records the run and the tensors under `"trained"`, and the answer gains `trained` (the run). 409 `no_trained` when
the model serves none. The commit (`"update": true`) then serves them from the files, and the trained patch leaves
the model.

A fold reproduces the **default** device merge (weights held fp16/bf16). A model served from a copy converted at
load by `--gpu-format` holds its weights in that format instead, so a fold of its adapters is outside what it
computes: the commit's `effective_weights` marks such a model `not_compared` (it will not claim
`effective_weights_unchanged` for it), and `amql-cli fold` — which has no serving context — likewise writes the
default form. Fold for a model served as stored, or re-encode after folding.

### Keeping an old version

A version folder no model is served from is swept (deleted) at the next listing, commit or revert, unless it is
the newest. `POST /amql/containers/{name}/versions/{n}/retain {"until": "<time>"}` keeps version `n` (the plain
folder is version 1, `{name}@n` version n) until that time: it answers `{version, path, retained_until, models}`,
400 for a time that has passed, 404 `version_not_found`. Retention is kept in the store's `.retained.json`
(`{"<folder>": "<until>"}`, beside `.incoming`), read at each sweep, so it survives a restart. When `until`
passes the version is simply no longer kept: it goes at the next sweep if nothing serves it (an entry whose time
has passed is dropped from the file when it is next written). `DELETE …/versions/{n}/retain` ends it at once and
sweeps. A version is also kept while a model's settings name an adapter folder inside it (an Entail adapter it
carries that a model runs after a revert). Deleting the container deletes every version, kept or not.

**Going back.** A commit with `{"update": true, "revert_to": n}` and no upload puts every model served from the
container onto version `n`, by the same steps as an update (`files` is not needed): a weight swap in place where
only weights differ from the version a model serves and its adapters change at most by LoRAs leaving, else a
reload of all the rest, which on failure puts every model back on its old version **with its old adapter lists**
(422 `update_failed`): both change or neither. The answer is `{name, path, version, swapped, reloaded, outage_ms,
dropped_adapters, effective_weights, effective_weights_unchanged}` (200), the flag meaning what it does for an
update. The adapters after the revert:

- with neither list, each model keeps its own; an Entail adapter of a list of its own is taken from version `n`
  when it carries one of that name, else stays where it is;
- `"drop_adapters": [names]` as for an update;
- `"adapters": [names]` is each model's whole list after the revert, in order (not with `drop_adapters`). Each
  name is, in turn: a LoRA the model runs now (at its weight), an Entail adapter version `n` carries, one the model
  runs now, one another version of the container carries (newest first), or a LoRA folded into a version (the
  `path` and `weight` its `"folded"` record gives, while that folder is there); else 400 `adapter_not_found`,
  before anything moves. So a fold committed with its adapters dropped is undone by reverting to the version
  before it with the adapters it folded.

The version reverted from is swept like any other unless it is retained or still holds an adapter a model runs;
retain it first if it may be wanted again. 409 `container_not_served` when no model is served from the container.

## Training runs

Training runs are on by default: a remote client (AMQL Studio's Train page, *Run on* a server) may run
`amql-cli train` here, over `/amql/training` (routes, shapes and checks in [remote-training.md](remote-training.md)). Each run
lives in `DIR/<name>/`, where `DIR` is `--train-runs DIR`, else `.train-runs` in the [model store](#the-model-store) (made at the first run). Runs in
the folder older versions used (`train-runs` beside the `--state` file or in `%LOCALAPPDATA%/amql`) stay there, and
the server says so as it starts; `--train-runs` goes on with them. Containers are named by their folder in the model
store, never by path; the client's
options pass an allow-list and the server alone chooses `--data/--eval/--out`. One run at a time (409
`training_busy`). The child is amql-cli (`AMQL_CLI`, else beside the server, else PATH) at below-normal
priority, killed with the server (a job object on Windows), so an interrupted run resumes from its
checkpoint. With `tp.nodes`, the server's cluster key goes to the child as `AMQL_CLUSTER_KEY` only. The
results (`/files`, Range supported) are the log, `latest.json`, `patch.safetensors` and the latest
checkpoint's and `best/`'s weights, state and shard plan; `optimizer.safetensors` stays on the server.
A run here ends with its patch alone (`--patch-only`); `POST /amql/training/runs/{name}/bake` puts it into the
store: by default an update of the container it trained, staged for a commit with `"update": true` (as a fold
is), or with `"as"` a new container ([remote-training.md](remote-training.md), "Bake").
With `--no-train` every route answers 501 `no_training`. The folder name `.adapter-runs` is the adapter runs'
(below), not a training run's.

## Adapter build runs

Beside training runs, under the same `--train-runs DIR` (in `DIR/.adapter-runs/<name>/`), with the same auth,
run names, log and output paging and **the same supervisor: one run of either kind at a time** (409
`training_busy` for an adapter run while a training run goes, and the other way round). A run builds an adapter
over what a served model runs **now**, and records that model's state fingerprint when it started
(`over_fingerprint`), so a client can refuse a result whose model has changed since.

| Route | Does |
|---|---|
| `PUT /amql/adapter-runs/{name}/input/{file}` | streams an input file (a plain name); answers `{bytes, sha256}`; 409 while the run goes |
| `POST /amql/adapter-runs/{name}` | starts it (bodies below): 201 with its state; 409 `run_exists` once it has run (delete it to run again). `data`, `eval`, `anchors`, `cases` and `silence` may name a Hugging Face dataset (`hf://datasets/…`, read with `hfToken` when sent) in place of an input file ([hf-datasets.md](hf-datasets.md), "On a server") |
| `GET /amql/adapter-runs[/{name}]` | `{name, kind, state, step, total_steps, message, started, finished, over, over_fingerprint}`; `state` is `running`, `finished`, `failed`, `stopped`, `interrupted` (the server restarted meanwhile) or `new` |
| `GET /amql/adapter-runs/{name}/log?from=N`, `/output?from=N` | as training runs: the run's JSONL log from a byte, the child's console lines from a line |
| `POST /amql/adapter-runs/{name}/stop` | kills it (`stopped`); 409 `not_running` |
| `GET /amql/adapter-runs/{name}/files[/{path}]` | `adapter.zip`, `report.json`, the log (`run.log.jsonl`; a LoRA run's training log is `trained/train.log.jsonl`) |
| `DELETE /amql/adapter-runs/{name}` | 409 while it goes |

**Where a run executes, and what it costs.** In a child `amql-cli --cpu adapter-run <run-dir>`, as training
runs are, never in the server process: stopping is killing it, a crash takes nothing down, and it gets no device
memory at all. The server writes the run's `spec.json` when it starts: the served model's container (its stored
files, `spec.Path`), its Entail adapters' folders in order and its LoRAs' folders and weights as the loaded model
has them, and the inputs already rendered with the model's own chat template. The child reads the container's
files itself, on the CPU's managed path: a second copy of the model's weights, in RAM, not on the device. An
**Entail** run widens them to **f32**, a quantised container too (only the device engine reads it as stored, and the
child has none): the server refuses up front (507 `insufficient_memory`) one whose f32 weights exceed this host's
memory budget. A **LoRA** run holds them in f32 when they fit and otherwise **as stored** (lora-train's lean working
set: BF16 bits and 4-bit packs, experts and large tables read from the container as used, what is kept bounded by
`AMQL_MAX_RAM_GB`, 10 GiB by default); the server refuses it only when neither fits, and the child refuses, before it
reads a weight, when its examples' cached prefixes would not fit beside them (`report.json` is not written then; the
run fails with that message). A model served from a copy converted
at load (`--gpu-format`) is run from its stored container, so its numbers are the stored weights', not the
converted copy's. Speed is the CPU's: fine for small models, slow (minutes and more per case) for large ones.

**Entail** body: `{"kind": "entail", "over": "<model id>", "program": "<input>", "constants"?: {"NAME": value},
"cases"?: "<input>", "silence"?: "<input>", "chat"?: true, "think"?: <the model's default>, "max_tokens"?: 64}`.

1. The program is compiled against the tokenizer of `over`'s container, as `amql-cli entail adapter` does (marks
   filled, then each constant set). A compile error ends the run `failed`, its message as the run's `message`
   and in `report.json` `{"compiled": false, "error": {"message", "line"}}` (the line the compiler names; it
   gives no column).
2. Each line of `cases` (`{"id", "prompt" | "messages", "expect", "must_fire"?, "max_tokens"?}`) is answered
   greedily beside everything `over` runs: its Entail adapters in order, this program last, its LoRAs merged into
   the weights at their weights, as `entail bench`/`eval` run a partner beside adapters (`SideBySideSession`).
   `messages`, or a `prompt` when `chat`, is rendered with the model's template and `think`; a `prompt` otherwise
   is used as it is. A case is `right` when the reply, trimmed, begins with `expect`, trimmed. `fired`: this
   program's own verdict was not silent at some position of the reply; `conflict`: two adapters demanded
   different tokens, or the rules left nothing (the first listed wins); `provenance`: the reply as spans
   `{text, source: model|narrowed|said, by}`, `by` naming the adapters (by folder name, this one as `this`)
   whose verdict was not silent there.
3. `silence` (a `.txt` is one prose text; a `.jsonl` gives one text a line, `{"text"}` as it is or
   `{"prompt"|"messages"}` rendered as a chat prompt) is read through this program alone, token by token:
   `positions` read, `spoke` (it said or preferred a token) and `narrowed` (it allowed or banned tokens).

`report.json`: `{compiled, error?, cases: [{id, right, fired, must_fire, conflict, output, provenance}], right, of,
fired_when_silent_expected (cases with must_fire false that fired), silence: {positions, spoke, narrowed},
conflicts (cases with a conflict), ms_per_token}`. `adapter.zip` holds the adapter's files at its root, the folder
`PUT /v1/models/{id}/adapters/{name}` takes as a zip.

**Self-train** body: `{"kind": "self-train", "over": "<model id>", "programs": ["<input>", …], "interfaces"?: ["<input>", …],
"seed"?: 1234, "train_count"?: 44, "dev_count"?: 12, "test_count"?: 36, "arguments"?: [...]}` (always hot; `"hot": false` is
400). The server generates the examples from the programs alone ([entail-self-train.md](entail-self-train.md)) with the
model's own container, before it answers; a program that cannot be taught is 400 with the inspection output. The run is
then a hot LoRA run on train, scored on dev and test at the first and last step only. Besides the LoRA files it serves
`report.md` (the sealed test before and after), `self-train.log` and the generated data under `self-train/`.

**LoRA** body: `{"kind": "lora", "over": "<model id>", "data": "<input>", "eval"?: "<input>", "anchors"?:
"<input>", "hot"?: false, "arguments"?: [...]}`. `arguments` passes only `--layers --rank --alpha --lr --steps --eval-every --clip
--weight-decay --target-loss --seed --anchor-tokens --anchor-weight --batch --keep-best --no-decode
--optimizer --rowan-trust` (anything else, or an option without its value, is 400 `invalid_argument`). The run is `lora-train` over the model's
current LoRAs (`--over`, frozen); a model serving a LoRA at a weight other than 1 is refused (409
`over_unsupported`: lora-train trains over LoRAs at weight 1 only). Data lines may give `{"messages": […],
"completion"}` for `{"prompt", "completion"}`; the prompt is then rendered with the model's template and `think`
(anchors likewise). A line whose `messages` end with the assistant's reply (its `tool_calls` too) and no
`completion` is cut there: the prompt is the conversation before the reply, with the line's `"tools"`, as a
request renders it, and the completion is the reply as the template writes it (a call in the model's own call
syntax); a template that does not write the conversation as that prompt followed by the reply is 400
`invalid_argument`. `report.json` is lora-train's (loss and exact match before and after, per case, for train and
eval, and the LoRAs trained over with their `adapter_sha256`) plus `anchors: {of, measured, drifted, cases: [{id,
lossBefore, lossAfter, kept, after}]}`: whether the model still writes its own reply to each anchor (with
`--batch`, only anchors among the first 64 training examples are measured). `adapter.zip` holds
`adapter_config.json` and `adapter_model.safetensors`.

`--optimizer` is `rowan` ([docs](rowan.md)) or `adam`; `report.json` names it. Every run takes `rowan` unless told,
hot or in a child, and so do dynamic bakes (since 2027-01-01; before, a child kept `adam`). Rowan's row cap (`--rowan-trust`) is off for a LoRA: on a small model 60 steps with the full
trainer's 0.01 left the loss at 7.5 from 8.7 whatever the rate, where without it Rowan ended a little below Adam at
each of four rates (0.47 against 0.60 at `--lr 0.02`, 3.7 against 4.1 at the default 0.002).

**Hot: a LoRA trained on the serving model.** `"hot": true` runs it in the server, on the device and the weights the
model answers from, instead of in a child on the CPU: nothing is loaded a second time, and requests go on. Its device
work takes turns with the batch scheduler, as a [dynamic bake](dynamic-prefix-learning-adapters.md)'s does, at most
`--dynamic-bake-share` of the device's time while requests run. The LoRAs a model serves are merged into its weights,
so it is trained over them as it stands. Nothing it does reaches a reply until its `adapter.zip` is `PUT` to
`/v1/models/{id}/adapters/{name}`, which merges it into the weights being served, here and at the peers. The files, log,
report, states and routes are those above; the differences:

- `--layers` not given is the bake's default, the last four layers a LoRA can sit on; its output is the run's console.
- It ends `failed` when the model's weights change under it (a LoRA applied or removed, a container updated): run it again.
- Stopping it, or unloading its model, ends it at its next turn on the device (`stopped`). A model being trained is not
  unloaded for idleness, and no dynamic adapter is baked on it.
- 409 `hot_training_refused` when the model has no batch scheduler or its engine cannot lend itself (the message says
  why); 409 `training_busy` while a dynamic bake runs on it. `GET /v1/models/{id}/adapters` says beforehand, as
  `hot_training: {available, reason}`.
- Only a LoRA is trained hot: `"kind": "entail"` with it is 400.

## Authoring runs

`/amql/author-runs` turns a contract into a qualified Entail program, asking a served model for each rule
and plan and checking every one; in process, on the CPU, under `<train-runs>/.author-runs/`. Routes,
bodies and the run folder are in [entail-authoring.md](entail-authoring.md#on-a-server).

## Checked expressions

Exact computation for a model that calls the server as a tool: arithmetic, counting, comparing and true/false
logic it would otherwise do in its head. The model writes one expression in Python-style notation; the server
reads it with its own small parser (nothing is ever run as code), checks its types, and evaluates it exactly.
No model is asked, none need be loaded, and nothing is kept between calls. The code is in
`src/Amql.Entail/Expressions/`.

```
POST /amql/expressions/evaluate      MCP tool evaluate_expression
{"expression": "(price * qty) // 100 if qty >= 10 else price * qty", "inputs": {"price": 1250, "qty": 12}}

{"object": "expression_value", "ok": true, "type": "int", "value": 150,
 "expression": "((price * qty) // 100) if (qty >= 10) else (price * qty)"}
```

`expression` in the answer is the expression written back with every operand in brackets: how it was read.

- **The language.** Whole numbers (64-bit; `1_000` is allowed) and `True`/`False`; an input's name; `+ - * // %`;
  `== != < <= > >=`, which chain as in Python (`0 <= x < 10`); `and or not`; `min(…)`, `max(…)`, `abs(x)`;
  `x if cond else y`; brackets. `//` and `%` round down as Python's do (`-7 // 2` is `-4`, `-7 % 2` is `1`).
  `and`, `or` and the conditional evaluate only the side they need, so `y != 0 and x // y > 1` is safe.
- **Two types and no conversion between them.** `int(flag)` gives 1 or 0 and `bool(n)` is `n != 0`; `a + flag`
  is a type error. An input's type is that of its JSON value: a whole number, or `true`/`false`.
- **Errors are answers.** An expression that cannot be read, typed or evaluated is a 200 with `"ok": false` and
  `"error": {"kind", "message", "position", "in"}`: `kind` is `syntax`, `type`, `unknown_name`, `limit`, `overflow`,
  `divide_by_zero` or `out_of_range`, `position` the 0-based character, and the message says what to write
  instead (for `total + late`: ``position 6: '+' needs ints, but its right operand `late` is a bool; write int(late)
  to count True as 1 and False as 0``). A result outside 64 bits is `overflow`, never a wrapped number. A request that is misshapen
  (an unknown field, a value that is neither a whole number nor a Boolean) is a 400 like any other route's.
- **Limits.** 8,192 characters, 1,000 nodes (a sum of 500 numbers), brackets nested 100 deep, 16 inputs, 32 definitions, and 50 million steps for one
  call, which bounds its time (a second or two at the very most).

```
POST /amql/expressions/check         MCP tool check_expression
{"expression": "min(a, b, c)",
 "inputs": [{"name": "a", "type": "int", "min": 0, "max": 9}, {"name": "b", "type": "int", "min": 0, "max": 9},
            {"name": "c", "type": "int", "min": 0, "max": 9}],
 "cases": [{"inputs": {"a": 1, "b": 2, "c": 3}, "expected": 2}],
 "equals": "a + b + c - min(a, b, c) - max(a, b, c)"}

{"object": "expression_check", "ok": true, "passed": false, "type": "int", "expression": "min(a, b, c)",
 "cases": {"total": 1, "failed": 1},
 "exhaustive": {"tuples": 1000, "failed": 855, "errors": 0, "min": 0, "max": 9},
 "counterexamples": [{"from": "case", "index": 0, "inputs": {"a": 1, "b": 2, "c": 3}, "expected": 2, "got": 1},
                     {"from": "exhaustive", "index": 11, "inputs": {"a": 0, "b": 1, "c": 1}, "expected": 1, "got": 0}, …]}
```

- `inputs` declares each input: `type` is `int` or `bool` (`bit` and `digit`, an int from 0 to 9, are accepted as
  in an authoring contract), and `min`/`max` bound an int. `output` may say the type the result must have.
- `cases` are examples. `equals` (a second expression over the same inputs) and `table` (one expected value per
  tuple, the last input changing fastest) are tested on **every** tuple of the declared ranges, up to 100,000
  tuples; `"equals": "True"` asks that a condition always holds. `"exhaustive": true` alone walks every tuple
  to see that each evaluates (no overflow, no division by zero) and to report what the expression gives: `min`
  and `max`, or how often it is `true`. An expression that is never true shows there even when most tuples agree.
- The answer has `passed`, the counts, and the first five counterexamples in order: cases first, then tuples.
  A tuple that cannot be evaluated carries an `error` in place of `got`. The pass over tuples stops at 1,000
  such errors (`"complete": false`).
- `definitions` (both routes) are named expressions that the main one, and later definitions, may call:
  `[{"name": "clamp", "inputs": [{"name": "x", "type": "int", "min": -9, "max": 18}], "expression": "max(0, min(9, x))",
  "cases": […]}]`. One can call only those before it, so none calls itself and every call ends. `check` runs a
  definition's own `cases` first, and a definition that fails them is the answer (`failed_definition`); a call
  with an argument outside the range a definition declares is `out_of_range`. `evaluate` reads `cases` and does
  not run them.

From the command line, on the same JSON: `amql-cli entail expr evaluate "<expression>" --set price=1250 --set qty=12`
(or `--request <file.json>`) and `amql-cli entail expr check <request.json>`; exit 0 for a value or a pass, 2 for a
request that is not valid, 3 for a wrong expression or a failed check.

What it does not do:

- No fractions, decimals, dates, strings, lists, loops or recursion, and no powers: scale amounts to whole units
  and write products out.
- `check` tests an expression against what the caller says is expected. It cannot tell whether the cases, the
  table or the reference expression are right, and a domain above 100,000 tuples is not walked: only its cases.
- Nothing is stored: a definition lives for one request. Nothing here becomes an Entail program or an adapter;
  that is [authoring](entail-authoring.md), whose own expression grammar (bits and digits, lowered to Entail
  rules) is separate from this one.
- A model has to choose to call the tool. Whether a given model does, and writes expressions that parse, has not
  been measured here.
- JSON numbers above 2^53 are exact on this server; a client that reads them as doubles loses digits.

## Models at run time

The models a server lists can change while it runs. `--model` and `--config` fill the list at start and load
each model then, in order, exactly as before (a model that fails to load there stops the start, exit 1, except a
distributed one, which waits for its nodes: see [Clusters](#clusters)); the routes below change the same list, and
`--state <file>` keeps those changes across restarts (see [Settings that survive a restart](#settings-that-survive-a-restart)).

| Route | Body | Answer |
|---|---|---|
| `PUT /v1/models/{id}` | a `--config` model entry (`path` required, `id` optional and equal to the route's; `adapters`, `loras`, `kv_dir`, `max_context`, `format`, defaults, `cluster`), and `"load": true` to load it at once | the model as `GET /v1/models/{id}` gives it; 201 added, 200 replaced |
| `DELETE /v1/models/{id}` | | `{"id", "object": "model", "deleted": true}` |
| `POST /v1/models/{id}/load` | | the model, loaded; 503 `model_load_failed` with the reason |
| `GET`, `PUT`, `DELETE /v1/models/{id}/adapters[/{name}]` | see [Adapters at run time](#adapters-at-run-time) | |
| `POST /v1/models/{id}/unload` | optional `{"if_idle": true}` | the model, unloaded; 409 `model_busy` with `if_idle` while requests are in flight. A distributed model is no longer wanted (no more attempts to form it) |

Relative paths in a `PUT` body are taken from the server's working directory. `PUT` on a listed id replaces its
settings: a loaded model is unloaded (after its requests in flight) and the next load uses the new ones.

`GET /v1/models` and `GET /v1/models/{id}` give each model's `state` and `in_flight` (requests holding it),
`error` when it failed, and `cluster` when it has a distribution (see [Clusters](#clusters)):

- `unloaded`: listed, nothing held. The next request that names it, or `POST …/load`, loads it.
- `loading`: its engines are being built (and its cluster formed). Every request for it waits for this one
  load; none starts a second.
- `loaded`: serving.
- `unloading`: it takes no new requests and is freed when those in flight have finished.
- `failed`: the last load of a model without a distribution failed; `error` says why. The next request tries the
  load again.
- `waiting`: a distributed model that is wanted but not formed (its nodes cannot be reached, refuse, or lack room;
  or its cluster ended). The server tries again in the background; a request gets 503 `model_waiting_for_cluster`
  at once, with `Retry-After` and the reason (see [Clusters](#clusters)).

An unloaded model reports what it served when it was last loaded; one never loaded yet reports no capabilities,
so a request that leaves `model` out is routed only among models whose capabilities are known (start models
always are). A request that names an unloaded model loads it and is then served; it waits for the load (warming
included). If it waited on a load that failed it gets 503 `model_load_failed`.

**Unloading with requests in flight.** Unloading never frees an engine a request is using. A request holds its
model from routing until its response has ended (streamed replies included); an unload marks the model
`unloading`, so no new request reaches its engines, and frees them once the last hold is released. The `POST`
returns then. A request that arrives meanwhile waits for the unload to finish and then loads the model again: an
explicit unload is not a ban, `DELETE` is. With `{"if_idle": true}` an unload is refused instead (409) while any
request is in flight.

**What is freed.** The batch thread is stopped first (it owns the engine), then the generator's session and its
device engine (weights, KV cache, graphs), the embedder's session, the adapters, the KV page store (kept state
is written to disk first, as at shutdown), the operand store and the container. If the batch thread does not
stop within 10 s its engine is left allocated and the log says so, since freeing it under a running step would
crash. Von decision and classifier engines hold no device memory of their own and go with the container.
On an RTX 5090 it does: a distributed Qwen 3.5 4B unloaded and loaded four times left the card at
7,002-7,004 MiB each time it was unloaded and 16,016 MiB each time it was loaded (the end-to-end run in
[Tensor parallelism](tensor-parallel.md#end-to-end-through-amql-server-rtx-5090-2026-12-02)). A part that fails to
free (an engine whose cluster has ended) no longer keeps the rest: the container and store are freed anyway.

**Authorisation.** These routes, and every route below that changes something, need the API key when one is
set, as every `/v1` route does. With no key set they answer only callers on this machine (loopback); others get
403 `management_needs_api_key`. A reverse proxy on the same machine counts as loopback: put a key on a server
that one forwards to. AMQL Manager forwards only its own list of inference paths, none of these.

## Clusters

A model can be spread over the GPUs of several hosts, the design in [Tensor parallelism](tensor-parallel.md#nodes-and-transport).
Clustering is a property of a model at run time: each model has a distribution (its node set) or none, and
loads through the cluster when it has one, on this host alone when not. Models with different node sets and
local models live side by side.

**The engine.** On a host with a CUDA device the backend is the tensor-parallel engine (`TpClusterBackend` over
`TpCluster` and `TpNode`, [Tensor parallelism](tensor-parallel.md)). Without one (`--cpu`, no device, no native
library) it is `NoClusterBackend`: every route in this section answers 501 `cluster_not_available` with the
reason, `--cluster-listen` and a model's `"cluster"` in `--config` stop the start with that error, and the server
behaves exactly as before.

**What a distributed model does not do.** It is a chat model served by the batch scheduler like a local one
(continuous batching, prompt prefixes kept and rewound, fork-and-vote, contrast, Entail adapters, tools,
constraints, memory packs, `--kv-format`, prompt state paged to disk, and speculative decoding when the model has a
drafter), with these exceptions, each also listed under `distributed.not_supported` in `GET /v1/models/{id}` (with
`"images": false`):

- speculative decoding is served as on a local model: a reply running alone drafts and verifies, batched replies
  step. The drafter (an MTP layer, or one [attached](gemma-4.md#the-drafter)) runs whole on the coordinator, which
  plans room for it; `GET /v1/models/{id}` reports `"speculation": true` when it runs (`false` without a drafter or
  with `AMQL_MTP_DRAFTS=0`), and the load notes say so. See
  [Tensor parallelism](tensor-parallel.md#built-speculative-decoding-2026-12-02) for what it costs on a cluster;
- no images: the vision tower does not run across nodes (the model loads, reading text);
- not served a request at a time: with `--no-batch`, or an adapter that cannot run once per request, the load
  fails with the reason (a request held for its whole length would hold the device lock across link waits);
- embeddings, classification and decisions models do not distribute (the load fails with the reason).

### A model's distribution

```jsonc
// PUT /v1/models/{id}/cluster, or "cluster" in a --config model entry
{
  "nodes": ["10.0.0.2:7100", { "address": "10.0.0.3:7100", "capacity": "12GiB" }],
  "capacity": "8GiB",      // what this host (the coordinator) gives the model; default: its own default
  "context": 32768,        // tokens of KV cache to plan for; default: the model's context
  "key_name": "lab",       // one of this host's keys; or "key": "<secret>", the distribution's own
  "load": true             // PUT only: load now
}
```

Sizes are bytes or text (`"12GiB"`, `"512MB"`; GB and GiB are both 2^30). A node's capacity is what it gives
*this* model; left out, the node gives its default (its free device memory at the join, less a reserve, or its
`--cluster-capacity`).

- `PUT /v1/models/{id}/cluster` sets it; a loaded model is unloaded (after its requests) so the next load forms
  the cluster. Answers as `GET`.
- `GET /v1/models/{id}/cluster`: `model`, `state`, `error`, `distribution` (the nodes, capacities, context,
  which key: `"own"`, or the key's name, never the secret; `formed`, and each node's `state`, `bytes_held` and
  `capacity` while formed), and while formed `plan` (the shard plan as JSON) and `plan_text`. 404
  `no_distribution` when the model has none.
- `DELETE /v1/models/{id}/cluster` removes it: the model is unloaded (its shards released on every node) and
  loads on this host alone next time.

At load the coordinator forms the cluster (connects, proves the key, agrees the container and the shard plan,
loads every node's shard), then builds the model over it as over a local engine: tokenizer, template, adapters
and batch scheduler as usual. Unloading, deleting the model or removing its distribution releases the shards on
every node.

**Desired state.** A distributed model that was asked to load (at start, `POST …/load`, `"load": true`, a request)
stays *wanted* until it is unloaded (`POST …/unload`), deleted, or its distribution removed; the server keeps trying
to bring it to that state, so a cluster survives being started in any order and a node being restarted with no one
calling the API.

- **It never stops the start.** If its nodes cannot be reached, refuse, or lack room (at start or at a load), the
  model goes to `waiting` with the reason and the server serves everything else.
- **Retry.** While wanted and not formed it is tried again in the background: 1 s, doubling to 30 s, ±20% jitter.
  Each attempt first probes the nodes (as `POST /v1/cluster/probe` does) and forms only when every node is
  reachable and accepts; a change in the nodes' reachability, and a change in the reason, is logged once, not at
  every attempt.
- **A request for a waiting model** gets 503 `model_waiting_for_cluster` at once, with `Retry-After` (seconds to the
  next attempt) and the reason; it does not block for the retry. `POST …/load` on a waiting model tries now and
  waits for that attempt.
- **A cluster that ends on its own** (a link drops, a node fails or restarts, a member leaves): the requests in
  flight fail with the engine's error ("node 1 (10.0.0.2:7100): the link dropped …"), every shard it can reach is
  freed, and the model goes back to `waiting`; the retry forms it again when every node is back. No request is
  needed. The coordinator watches its links, so a node that goes while the model is idle is noticed within a
  second.
- **Refusals that cannot heal by waiting** (another build, a container that differs or is missing, a key the node
  does not hold, no key on this host, a model that cannot batch) are retried at the 30 s rate and reported with
  `"refused": true`, since an operator may fix the node; they never stop the server.
- **Explicit actions end the wanting:** unload, delete, or removing the distribution (`DELETE …/cluster`). Setting
  another distribution (`PUT …/cluster`) on a wanted model forms it again over the new nodes, in the background.
- `POST /v1/models/{id}/cluster/retry` tries now (and makes the model wanted).

**A restarted node** holds nothing and needs only its start settings (`--cluster-listen`, its key): the coordinator's
retry joins it again. **A restarted coordinator** comes back with its models (from `--config`, or its state file)
and forms them again; a node that still holds a membership for the same model from the coordinator's previous life
frees that shard before loading the new one, rather than waiting out the 60 s silence. "The same coordinator and
model" is all of: the coordinator's lineage (`--cluster-name`, by default the machine's name and `--urls`), the
model's id, the key it proved (by the node's name for it), and the address its link comes from as the node's socket
sees it (not as the coordinator names itself). A coordinator elsewhere, even with the key, cannot evict another's
membership by naming its lineage: its address differs. Two servers on one machine must not share a `--cluster-name`.

**What every node must share.** Beyond the key and the container (hashes of `index.json` and the system graph),
the join carries and checks: the AMQL build (a node of another build refuses, naming both), the model as it
runs (the system graph after the context extension, which the coordinator sends: a node runs the coordinator's
`max_context`, whatever its own `--max-context` says), the settings that change a node's arithmetic
(`--batch-bf16`'s `AMQE_GEMM_FROM`, `AMQE_ATTN_ROWS`, `AMQL_RESIDENT_BF16`, `AMQL_GPU_FORMAT` and the like: a
difference is refused, naming each), the shard plan (KV format and planned context included) and a weight
patch's hash. The planner counts the bytes a tensor takes on the device (an FP8 or patched tensor as f32).

**Adapters.** A model's Entail adapters run beside it on the coordinator, over its tokens and logits, as for a
local model; nothing of them goes to the nodes. A distributed model supports them, batched per request as
usual, and they are added and taken away while it serves as a local model's are
([Adapters at run time](#adapters-at-run-time)).

Its **LoRA adapters** are distributed to the nodes. Given at load (`"loras"`), the coordinator reads them, checks
them against the container (a target held quantised is refused here, before any node is asked; the model waits,
refused) and composes them into one weight patch; the cluster is formed under it: every node's shard is built under
the patch, which the coordinator sends at the join as the LoRAs' low-rank factors (each node composes the same patch
from them, bit for bit, and slices it with its shard). Added, replaced or taken away while the model serves
(`PUT`/`DELETE …/adapters/{name}`), the change reaches every node in place, without a reload: each node builds the
buffers it changes beside its serving weights, then all of them put them in place between the same two passes, so no
pass runs some nodes on the old weights and some on the new (see [Tensor parallelism](tensor-parallel.md#weight-patches)).
While the workers build, the model's passes wait (a local model's build runs beside its replies). A node that cannot
take the change (its buffers would change form, no room to build them) declines and every node keeps the old
weights (409 `adapters_fixed`, as for a local model). A container update of a distributed model is not sent to the
nodes: it reloads.

### This host as a node

- `--cluster-listen IP:PORT` opens the node endpoint, so other hosts' coordinators can join this one. Off by
  default: without it the server opens no cluster port (it can still coordinate its own models).
- `--cluster-capacity GB`: what this node gives a cluster that does not say.
- A node accepts a join only when the coordinator proves one of its keys. `--cluster-key KEY` or
  `AMQL_CLUSTER_KEY` sets the key named `default`; `PUT /v1/cluster/key` `{"key": "<secret>", "name"?: "lab"}`
  sets one at run time and `DELETE /v1/cluster/key[?name=lab]` clears one (or all). The key routes answer only
  callers on this machine, whatever the API key. With no key set every join is refused. Named keys let two
  groups overlap on a node without trusting each other; a distribution names the one it uses (`key_name`), gives
  its own (`key`), or uses `default`.
- Keys never appear in an answer or a log line: reports name them, request bodies on these routes are never
  written to `AMQL_SERVER_DUMP`, and a body that is not JSON is refused without quoting it.
- `GET /v1/cluster`: `listening` (the node endpoint, or null), `keys` (names only), `coordinating` (each model
  with a distribution, as `GET /v1/models/{id}/cluster`) and `memberships` (each cluster this host holds a shard
  of: `id`, `model`, `container`, `coordinator`, `bytes_held`, `capacity`, `key` (name), `since`).
- `DELETE /v1/cluster/memberships/{id}` leaves one: its shard is freed here and that cluster ends (its coordinator
  puts the model back to waiting, as above, and its retry may join this host again while the model is wanted).
  A link that drops or a coordinator that goes releases a membership after the backend's timeout (60 s of
  silence), or at once when the same coordinator joins again after a restart.

**Memberships and this host's own models.** Being a member never blocks the host's own models; only memory is
shared. When a join needs room the backend asks the server to unload idle local models, least recently used
first, one at a time until its device has the room: never a model with a request in flight, never a distributed
one. They stay listed and load again on their next request. A join that still does not fit is refused with the
numbers.

**Nomic embeddings.** On CUDA devices with stream priorities, Nomic uses its own low-priority
non-blocking stream and cuBLAS handle. A separate semaphore serialises all Nomic hosts that
share encoder scratch and captured graphs. Each input in an array takes a separate turn.
When foreground work is active, the first embedding can run immediately. Subsequent inputs
wait up to 24 times the previous embedding duration, capped at 100 ms per turn, to protect
generation throughput. Idle time counts toward this pause. This wait is included in the
`queue` field of `Server-Timing`. Set `AMQL_NOMIC_INDEPENDENT=0` before model load to
restore shared scheduling. Older native libraries and session-based embeddings retain
shared scheduling on the GPU.

**Decision reads.** Local dense prompt-only engines that can run independently use
a low-priority CUDA stream and their own decision queue. Each turn reads up to eight
prompts. While foreground work is active, the next turn allows a pause of up to 24 times
the preceding turn's duration, capped at one second. Idle time counts toward it, and the
pause ends when foreground work stops. Set `AMQL_BACKGROUND_READS=0` before loading to
use the shared gate. Devices without stream priorities and older libraries also use
the shared gate, where decisions retain urgent admission. See the
[decision timing fields](decision-models-tev1.md#requests-together).

**The device gate.** On a CUDA build, other models that do not batch take turns on the device through one process-wide
lock (`ModelHost.DeviceGate`): a request holds it for its whole length. A batching model's scheduler holds it
around each device call (a step, a prefill, a mark, a rewind, a fork…), so models interleave a step at a time.
Nothing else takes it: loads, warm-up, unloads and sequence releases run without it, for local and distributed
models alike. That is unchanged for local models. With clusters:

- the scheduler takes the lock through `ModelHost.DeviceTurns` (a `TpDeviceGate` over the same semaphore), which
  records which thread holds it;
- a distributed engine lets the lock go around every wait on a link (an operator's partial, a worker's
  acknowledgement, the links' own lock while the heartbeat has them) and takes it back after, when the waiting
  thread is the one holding it; the device work between waits is done under it;
- a member's shard work takes the lock around each operation it runs, and lets it go while it waits for an
  operator's input.

So the lock is never held while a link is waited on: two hosts that each coordinate a model the other is a member
of would otherwise each hold their lock waiting for the other's shard. `ServerClusterTests` runs exactly that, in
one process (both servers share the one lock, the harder case): with the release removed it deadlocks (the test
times out after 3 minutes); with it, every request finishes. Holding the lock for a whole request is why a
distributed model is never served a request at a time. A model's device work that runs without the lock (its
load, its warm-up) runs beside other models' as it always has.

### A model's cluster state

`GET /v1/models/{id}` (and each entry of `GET /v1/models`) gives a distributed model's `cluster`, one shape in
both: the distribution (`nodes`, `capacity`, `context`, `key` as `"own"` or a name, never the secret; `formed`) and
where it is. `node_states` (with `bytes_held`, the coordinator first, while formed) is still given but
**deprecated**: read `nodes[]`.

| Field | |
|---|---|
| `state` | `forming` (an attempt under way), `ready` (formed and serving), `waiting`; when the model is not wanted (explicitly unloaded, or never loaded), `unloaded`; also `unloading` while it goes |
| `attempts` | attempts since it last began waiting (while ready: the attempts it took) |
| `next_attempt_in_s` | seconds to the next attempt while waiting; null otherwise |
| `last_error` | why the last attempt failed or why the cluster ended; null once formed |
| `since` | when the cluster's current state began (ISO 8601, UTC) |
| `refused` | the last failure cannot heal by waiting (retried at the 30 s rate) |
| `nodes[]` | each other node, in the distribution's order: `address`, `node` (its number in the cluster; the coordinator is 0), `capacity` (the distribution's, else what it offered or was planned), `state` (`ready`, `lost`, `unreachable`, `refused`, `failed`; null before anything is known), `error`, `bytes` (held while formed, else null) |

```jsonc
// GET /v1/models/big  (a model waiting for one of its nodes)
{
  "id": "big", "object": "model", "state": "waiting", "in_flight": 0,
  "error": "10.0.0.3:7100 cannot be reached: cannot connect: No connection could be made …",
  "cluster": {
    "nodes": [
      { "address": "10.0.0.2:7100", "capacity": 13421772800, "node": 1, "state": "ready", "error": null, "bytes": null },
      { "address": "10.0.0.3:7100", "capacity": 12884901888, "node": 2, "state": "unreachable", "error": "cannot connect: …", "bytes": null }
    ],
    "capacity": 8589934592, "context": 32768, "key": "default",
    "state": "waiting", "attempts": 4, "next_attempt_in_s": 6.3,
    "last_error": "10.0.0.3:7100 cannot be reached: cannot connect: …",
    "since": "2026-12-02T09:14:03.1200000+00:00", "refused": false, "formed": false
  }
}
```

A request for it:

```
HTTP/1.1 503 Service Unavailable
Retry-After: 7

{"error": {"message": "the model 'big' is waiting for its cluster: 10.0.0.3:7100 cannot be reached: …",
           "type": "server_error", "param": null, "code": "model_waiting_for_cluster"}}
```

### Cluster routes

| Route | Body | Answer |
|---|---|---|
| `GET /v1/models/{id}/cluster` | | the distribution and its state (above), the plan while formed |
| `PUT /v1/models/{id}/cluster` | a distribution, `"load"`? | as `GET` |
| `DELETE /v1/models/{id}/cluster` | | the model, now local |
| `POST /v1/models/{id}/cluster/retry` | | 202 with the model's `cluster` object as it is now; the attempt runs in the background (poll `GET /v1/models/{id}`) |
| `POST /v1/models/{id}/cluster/plan` | a distribution (none: the model's own) | the plan it would get and each node's probe; changes nothing |
| `POST /v1/cluster/plan` | `{"container": "<folder>", …a distribution}` | the same for a container the server does not list; adds nothing to the server |
| `POST /v1/cluster/probe` | `{"nodes": [...], "key_name"?, "key"?, "container"?}` | each node, without joining it |
| `GET /v1/cluster` | | this host: `listening`, `keys` (names), `coordinating`, `memberships` |
| `DELETE /v1/cluster/memberships/{id}` | | leaves one |
| `PUT /v1/cluster/key` | `{"key", "name"?}` | sets a key (callers on this machine only, whatever the API key) |
| `DELETE /v1/cluster/key[?name=lab]` | | clears one key, or all (callers on this machine only); 404 `key_not_found` when there is none |

Every 404 these routes give for something that does not exist (`model_not_found`, `no_distribution`,
`membership_not_found`, `key_not_found`) carries the usual JSON `{"error": {…}}` body; an empty-bodied 404 or 405
means the route itself is missing (an older server). A server started with only `--cluster-listen` (no model) is a
valid node and lists no models.

**Retry now.**

```bash
curl -X POST http://127.0.0.1:8000/v1/models/big/cluster/retry
# 202 {"nodes": [{"address": "10.0.0.2:7100", "node": 1, "state": "unreachable", …}], "capacity": …, "context": …,
#      "key": "default", "state": "forming", "attempts": 5, "next_attempt_in_s": null, "last_error": "…", "since": "…",
#      "refused": false, "formed": false}
```

**Probe** asks each node what it is, without joining it: connects, proves the key both ways (the key named by
`key_name`, else the distribution-style `key` given here, else the default key), and asks. `container` is optional:
a model id this server lists (preferred: its container is used) or a container folder on this host; with one, each
node says whether it holds the same container (by identity, as a join checks), and `has_container` is null without
one. Every entry carries the `address` as asked, in the order asked. Nothing on the node changes.

```bash
curl -X POST http://127.0.0.1:8000/v1/cluster/probe -H 'Content-Type: application/json' \
     -d '{"nodes": ["10.0.0.2:7100", "10.0.0.9:7100"], "container": "big"}'
```

```jsonc
{
  "build": "1.4.0+6609eb8",             // this host's
  "nodes": [
    { "address": "10.0.0.2:7100", "reachable": true, "key_ok": true, "version": "1.4.0+6609eb8", "same_build": true,
      "device": "CUDA device, 31.84 GiB", "free_bytes": 30064771072, "capacity": 29527900160, "has_container": true,
      "state": "ready", "error": null },
    { "address": "10.0.0.9:7100", "reachable": false, "key_ok": null, "version": null, "same_build": null,
      "device": null, "free_bytes": null, "capacity": null, "has_container": null,
      "state": "unreachable", "error": "cannot connect: …" }
  ]
}
```

A node with another key answers `"key_ok": false` (and no version: it says nothing more before the key is proved);
one with no key set refuses the hello (`"key_ok": false`, "this node has no cluster key set …"); one of another
build `"same_build": false` with both versions in `error`; one without the container `"has_container": false`.
`capacity` is what the node offers a cluster that names none.

**Plan** gives the shard plan a distribution would get from what its nodes offer now (the nodes are asked, as a
join's first step, and nothing is joined or loaded), with the probe of the model's container on each node beside it
(the plan route always checks the container itself). `POST /v1/cluster/plan` takes the same body plus
`"container"` (a folder on this host) for a model the server does not list yet:

```bash
curl -X POST http://127.0.0.1:8000/v1/models/big/cluster/plan -H 'Content-Type: application/json' \
     -d '{"nodes": ["10.0.0.2:7100"], "capacity": "8GiB", "context": 32768}'
```

```jsonc
{
  "model": "big",
  "distribution": { "nodes": [{"address": "10.0.0.2:7100", "capacity": null}], "capacity": 8589934592, "context": 32768, "key": "default" },
  "plan": { … },                        // ShardPlan.ToJson, as GET …/cluster gives while formed; null when it cannot be made
  "plan_text": "node 0 …\nnode 1 …",    // null when it cannot be made
  "nodes": [ { "address": "coordinator", "node": 0, "bytes": 4363145216, "capacity": 8589934592, "error": null },
             { "address": "10.0.0.2:7100", "node": 1, "bytes": 4637851648, "capacity": 29527900160, "error": null } ],
  "probe": { "build": "…", "nodes": [ { "address": "10.0.0.2:7100", "reachable": true, "key_ok": true, … } ] },
  "error": null
}
```

When the plan cannot be made (a node unreachable or refusing, the model does not fit, no such key here) `plan` and
`plan_text` are null, `error` says why, and a node's `error` says what that node answered when it is the cause; the
answer is still 200. A 4xx is only a malformed request (400) or an unknown model (404).

### Settings that survive a restart

Models and distributions given at start (`--model`, `--config`) are there at every start. Changes made at run time
are written to the state file when the server has one (`--state <file>`; AMQL Manager gives each server one) and
applied at the next start, after the start settings:

- a model added at run time (`PUT /v1/models/{id}`), with its settings;
- a start model whose settings changed at run time (a distribution set or removed): its new settings;
- a start model deleted at run time: not listed at the next start (`PUT` it again to bring it back);
- whether each model is wanted loaded: a model loaded when the server stopped loads again, one unloaded stays
  unloaded (a start model too), a distributed one waits for its nodes as above;
- the peer list set at run time (`PUT /amql/peers`, [Peers](#peers)): an optional top-level `"peers"` array, written
  only once a list is saved and removed again by `DELETE /amql/peers`. When present it wins over `--peers`,
  `AMQL_PEERS` and `"peers"` in `--config`.

Keys are never written: a key comes from the start settings (`--cluster-key`, `AMQL_CLUSTER_KEY`). A distribution
that had its own key (`"key"`) is written without it and waits after a restart, refused, until it is given again
(`PUT …/cluster` with `"key"`, or use `"key_name"`). Writes are atomic (a temporary file beside it, flushed, then
moved over it) and made only when something changed. A state file that cannot be read (not JSON, another version)
is reported at start, kept beside it as `<file>.unreadable`, and ignored; a missing one is an empty one. Neither
stops the start.

```jsonc
// the state file
{
  "version": 1,
  "models": [
    { "id": "local", "source": "config", "wanted": true },
    { "id": "big", "source": "runtime", "wanted": true,
      "model": { "id": "big", "path": "D:\\models\\qwen3.5-4b",
                 "cluster": { "nodes": ["10.0.0.2:7100"], "capacity": 8589934592, "context": 32768 } } }
  ],
  "removed": [],
  "peers": ["http://10.0.0.3:8010"]   // only when a list was saved through PUT /amql/peers
}
```

A state file written before `"peers"` existed loads as before (no saved list: the start settings' list applies). One
written by this build loads in an earlier one, which ignores the field, but an earlier build that rewrites the file
drops it.

### The seam

`IClusterBackend` (`StartNodeAsync`, `FormAsync`, `Memberships`, `LeaveAsync`, `MembershipEnded`, `Listening`,
`Available`, and `ProbeAsync` and `PlanAsync`, which a backend may leave out: the server then forms without
probing first and the plan route answers with the reason) and `IDistributedModel` (`PlanJson`, `PlanText`, `Nodes`, `CreateSession`, `Ended`,
`ReleaseAsync`, `RunsOnBatchScheduler`) are what the engine is adapted to; `IClusterHost` (`UnloadIdleModelAsync`)
and `ClusterKeyRing` are what the server gives it. `CreateSession(plan, store)` returns the session the model's
generator runs on in place of the local one; `ModelHost.Load(..., sessions)` takes it. `ClusterBackends.Create`
picks `TpClusterBackend` (`src/Amql.Server/TpClusterBackend.cs`) when the engine can run. The route and state
tests drive an in-memory backend (`ServerModelRegistryTests`); `ServerClusterTests` drives the real one (GPU).

## Concurrency

A chat model the GPU engine runs is served by **continuous batching**. One thread owns the engine; each request
gets a sequence of its own on it (its own KV cache, recurrent state and position, over the one uploaded copy of
the weights), is prefilled when it arrives, and then joins the running batch: every step advances up to 8
requests by one token in a single pass, and a request leaves the batch the moment it finishes, so a waiting one
takes its place at once. Up to 64 requests per model are accepted; past 8 they wait their turn.

- **A long prompt does not hold the others up.** A prompt is read in slices of about 4,096 tokens. Between slices the
  server takes in waiting requests that have at most half as much left to read, when there is memory for them, and the
  running replies get a turn. The long prompt keeps at least half the time, so it ends later.
- **Replies beside a long prompt keep a share of the time** (the model setting `reply_share`, in percent; 50 unless set).
  Each slice read while replies run earns them a turn in that proportion, of 250 ms at least and 5 s at most: at 50 a turn
  lasts as long as the slice before it, so a reply is written about half as fast as alone. While replies run the slices
  are also cut to what the last one's rate reads in half a second (whole chunks, or steps of 1,024 rows where a chunk is
  longer; longer slices for a share under a third, each of which must earn the 250 ms), so that a reply never stands still for the seconds a whole slice takes on a slow device. With no reply
  running the prompt is read in whole slices as before. The prompt loses only the time the replies use: replies that
  end before it is read cost it what they did before, sooner, and with replies running throughout it takes at most
  twice as long at 50 (1 / (1 - share)). `0` is the old division: 250 ms after each whole slice, which on a device that
  takes 1.6 s a slice left a reply an eighth of its speed. Estimated from the code, not yet measured on a device.
- **A client that leaves** frees its place at once when its request was waiting, after the current step when it was
  replying, and at the end of the current slice when its prompt was being read. What was read of the prompt is kept and
  marked, so the same conversation sent again goes on from there. Measured on Qwen 3.5 4B at 4 bits (RTX 5090,
  5,900-token prompt, 70,000-token prompt of another conversation being read, 2026-12-25; time to the first token):

  | Before the request | Until then | Now |
  |---|---|---|
  | nothing dropped | 8.9-9.3 s | 0.77-0.96 s |
  | one dropped after 0.3 s | 8.5-8.8 s | 0.41-0.66 s |
  | four dropped after 0.05 s each | 8.6-8.8 s | 0.69-0.79 s |

  The long prompt took 10.1 s instead of 10.0 s on average.
- **One log line per request:** `request 19: session ce79312f44d5, waited 45 ms (45 ms queued), prompt 5928 tokens, 1832 read,
  4096 reused, first token after 232 ms, 1006 ms in all; cancelled at 23:40:50.632, stopped 8 ms later while it replied`.
  The session is a hash of the id the client sent, so one conversation can be followed without its id being in the log.
- **The same answers.** A request's tokens do not depend on what else is running: the projections share each
  weight read across the batch's rows, but every row keeps its own accumulation order, and attention and the
  Gated DeltaNet recurrence run per sequence. Tests hold batched logits to each sequence alone (within 1e-4,
  sequences joining and leaving), and many requests at once to the same answers as one at a time, greedy and
  seeded sampling alike.
- **Per step:** the GEMVs take up to 8 rows; attention and the recurrence take the whole batch in one launch each
  (per-sequence cache, state and position pointers in a table the captured graph reads); the head writes every
  row's logits to pinned host memory, and each request samples from its row in place, on its own core.
- **Entail adapters** run per request (each request gets its own copy), so `stop-circling` and `no-copy` batch
  too. The dense adapter form, which cannot be copied on the GPU, falls back to one request at a time.
- `--no-batch` turns it off. `--batch-bf16` runs batches of 4 or more on tensor cores (cuBLAS, activations
  rounded to BF16, as prompts already are): about 1.6x the throughput at 8, but a reply then depends slightly
  on what shares its batch.
- **Speculative decoding.** A reply running alone on a model with a drafter (Qwen 3.5's MTP layer, or one
  [attached](gemma-4.md#the-drafter) to its container) takes several tokens a step. The drafter proposes as many
  as have been holding, or the context does when the reply's last 8 tokens appeared in it before. The model runs them as rows of one pass, and the reply takes each row exactly as a plain step would:
  adapters, constraints and the sampler, in order, for as long as it chooses the next draft. The replies are
  the same token for token, greedy or sampled with a seed; on Qwen 3.5 4B they come 1.4–1.65x faster.
  `AMQL_MTP_DRAFTS=0` turns the drafter off, `--copy-draft 0` (`AMQL_COPY_DRAFT=0`) the context's drafts, and
  `AMQL_SERVER_TIMING=1` logs drafts kept and where a step's time goes. Context drafts also run on models without
  a drafter and for every reply in a batch; on Qwen4-35B-A3B they take a copy-heavy edit from 218 to 293 tok/s
  and cost nothing on prose. `--draft-branches 2` (or 3; `AMQL_DRAFT_BRANCHES`, default 1) verifies a rival
  draft beside the context's on a twin sequence, off by default ([details](batched-speculation.md#copy-drafts-and-draft-branches-2026-12-07)).
  `GET /v1/models/{id}` reports the counts under `speculative_steps`. See [GPU inference performance](gpu-performance.md#speculative-decoding).
  A [distributed model](#clusters) speculates the same way, its drafter on the coordinator.
- **Expert memory.** For a mixture of experts on a GPU, `GET /v1/models/{id}` reports `expert_memory`:
  `device_stacks`, `host_stacks` (pinned host memory) and `disk_stacks` (read from the container each pass)
  with their bytes, `mapping` (whether the engine asks for mapped blocks;
  `AMQL_EXPERT_VMM=0` turns it off), and `mapped_allocations` and `mapped_bytes`, what is in mapped 16 MiB
  blocks that a new generation of the weights shares. `mapping` true with nothing mapped means the driver
  refused and the stacks are ordinary buffers.
- **4-bit weights.** Point a model's `path` at a container compiled with `amql-cli quantise --format nvfp4` (or
  `mxfp4`) and the GPU engine runs its projections at 4 bits. On Qwen 3.5 4B decode is ~1.6x faster, and perplexity
  rises ~4% (NVFP4). Entail adapters are unaffected: they run their own programs over the tokens.
  `AMQL_GPU_FORMAT=nvfp4|mxfp4` quantises an ordinary container at load instead, the same weights the compiled
  container holds. See [GPU inference performance](gpu-performance.md#4-bit-weights-nvfp4-mxfp4).
- `/v1/models` gives each chat model's `concurrency` (8 when it batches, else 1) and, when it does not batch,
  why (`batching`). `AMQL_SERVER_TIMING=1` logs where a batch step's time goes; `AMQL_GPU_ENGINE_TIMING=1` the
  engine's launch, wait and copy.

Qwen 3.5 0.8B on an RTX 5090, agent-sized prompts with 12 tools, 128 to 256 tokens a reply:

| Clients | One at a time (`--no-batch`) | Batched, exact | Batched, `--batch-bf16` |
|---|---|---|---|
| 1 | 547 tok/s | 579 tok/s | 557 tok/s |
| 2 | 496 | 875 | 890 |
| 4 | 524 | 1,251 | 1,228 |
| 8 | 528 | 1,520 | 2,016 |
| 16 | 527 | 1,594 | 2,218 |

Mean latency at 8 clients drops from 1.7 s to 0.9 s (0.7 s with `--batch-bf16`), at 16 from 3.1 s to 1.4 s.

With Qwen's recommended sampling (temperature 0.6, top-p 0.95, top-k 20), exact: 315 tok/s for one client and 866
at 8, against 290 at any count one at a time, after a rewrite of the top-p filter (it ranked and hashed the whole 248k vocabulary each token; it now ranks
only the top-k survivors, with the same draws). The softmax over the whole vocabulary that remained has gone
too: with top-k up to 256, the sampler finds the k largest logits and the softmax's denominator in vectorised
passes (skipping blocks more than 30 below the largest, under float rounding of the sum) and gives a probability
only to the survivors; top-p and the draw then run over those, in the same order and with the same full-vocabulary
normalisation, so the draws match the whole-vocabulary path (`Sampler.SampleWholeVocabulary`, held to it seed for
seed in `SamplerTopKTests`). On a 248k vocabulary a draw takes 64 µs instead of 1,099 µs. An Entail adapter's
choice no longer walks the vocabulary with two set lookups per token, nor sums its softmax in scalar doubles:
on Qwen 3.5 4B, choosing a sampled token went from ~1,150 µs to 120-330 µs of a ~7 ms step, and in an agent's
tool calls from ~2,350 µs to 340-880 µs. The engine alone (`amql-cli bench <container> --batch 8`) does 668 tok/s at 1 sequence and 2,256 at 8,
3,577 with tensor-core batches.

**Prompt prefixes are reused.** An agent's calls share all but their last few hundred tokens: Hydra sends an
18k-token system prompt and tool list, and each call adds a reply and a tool result. Qwen 3.5 4B prefills such a
prompt in 1.5-2.9 s on an RTX 5090, which was half of every call. So the scheduler keeps finished sequences,
each with its prompt and the recurrent state saved at that prompt's mark (`GpuEngine.Mark`). A new prompt that
agrees with a kept one up to its mark rewinds that sequence there (`GpuEngine.Rewind`: the Gated DeltaNet
state and conv history are copied back, and the KV entries before the mark were never overwritten) and
prefills only the rest.

- **Two marks.** The first is at the prompt's second-last `<|im_start|>`. The last opens the reply's turn. The message
  before it is the newest, and an agent may move it: Hydra sends its notes as a user message after the
  newest message, so in the next call that position holds the reply instead. Everything before the mark is
  the same from one call to the next. The second is at the last `<|im_start|>`, after the newest message
  (`PromptMark.Late`): a client that keeps its messages where they were reads on from there, and only the last
  reply and the new message are read. With the first mark alone every turn read the message before again, and
  the second turn of a conversation its whole first message. A prompt goes back to the later mark it agrees with.
  A mark splits the read, and a short piece costs a pass of its own, so one that would save fewer than 256
  tokens (`BatchScheduler.MarkSpan`) is not made: a short chat turn is read as before. The second mark holds one
  more copy of the recurrent state. The disk tier stores the first.
- **A conversation keeps its state when another opens with the same system prompt.** A prompt that shares only the
  system block with a kept sequence gets a sequence of its own: a block under 256 tokens is read again, a
  longer one copied on the device (`GpuEngine.Fork` at the first mark). Before, it took the kept sequence, and the
  conversation that sequence belonged to started again from the system prompt. A distributed model still takes it.
- **What the second mark saves:** Qwen4-35B-A3B on an RTX 5090, mean time to first token after the first turn:

  | Conversation | One mark | Two |
  |---|---|---|
  | Two taking turns, messages of about 4,000 tokens | 2,051 ms | 1,091 ms |
  | The same with a shared system prompt of about 1,500 tokens | 1,989 ms | 969 ms |
  | An agent, results of about 3,000 tokens | 1,520 ms | 818 ms |
  | Short chat, about 40 new tokens a turn | 82 ms | 83 ms |

- **What it saves:** replaying eight calls of a Hydra turn on the 4B, prefill went from 1.5-2.0 s to 125-212 ms
  for every call after the first (17-20k tokens reused of 18-21k), and a 64-token reply from 2.2-2.8 s to 0.8 s.
- **Kept by time and memory, not by count.** Every finished sequence is kept, so any number of conversations
  pick up where they left off, until it has sat unused for `--kv-idle` seconds or the device
  needs the memory. Left unset, the idle time is 300 seconds with the disk tier (`--kv-disk`), where the state then
  moves to disk, and `--kv-expire`'s 1,800 without it, where there is nowhere for it to go: at 300 a conversation
  picked up after six minutes read every token again, whatever memory was free. Where a limit holds for the whole
  machine's memory (below) and there is no disk tier, the time alone releases nothing: a conversation past it leaves only once less than
  15% of the memory is free, so one can be taken up hours later. Giving `--kv-idle` or `--kv-expire` brings the
  time back. A model that is loaded makes room first. By default the cache is **dynamic**: it grows into whatever GPU memory is free beyond
  `--kv-gpu-reserve` GiB kept for active work, and releases least-recently-used sequences as active
  work takes it — so a server with memory to spare (a DGX) keeps many more prompts warm, and one under load
  gives the memory back. The reserve defaults to a quarter of the memory free once the model loaded, at least
  1 GiB and at most 4 GiB. A fixed 4 GiB kept nothing for Qwen4-35B-A3B on a 32 GB card, which has about 2 GB
  free after loading, so every turn read its whole conversation again. A request that needs more memory than
  is free still evicts kept prefixes first. The reserve is for replies that are running: with none running on
  any model of the server, nothing leaves for it, and when a reply starts, what is kept beside its own
  sequence gives the reserve back before its prompt is read. Before that, one long conversation that took the
  free memory below the reserve was released after every reply and read again from its first token on the
  next turn (an agent session past about 185,000 tokens on that card spent most of each turn doing so),
  though the turn needs the same memory either way. A kept sequence also drops its verify snapshots (several copies of
  every Gated DeltaNet layer's state, most of a hybrid model's sequence) until it generates again.

  **Common rows are kept once.** Conversations that wait for their next turn and begin with the same tokens (a system
  prompt and tools, an earlier copy of the same conversation) share the memory of what they have in common. After 20
  seconds unused, and only while no reply runs, a sequence's cache rows are moved into blocks of 1,024 positions, each
  known by all the tokens up to its end; a block that is there already is not stored again, and the room a cache keeps
  for growth is given back. That is done where at least 4,096 tokens are shared or 256 MiB of such room is freed. The
  next turn copies the rows back into a cache of its own first, inside the device's memory; a peer can be sent one that
  waits in blocks. On a DGX Spark, four conversations of 25,750 tokens that share the first 23,100 went from 3.2 GB to
  0.64 GB, in 15 to 46 ms each, and one was back in its own cache in 40 ms. The recurrent state is each conversation's own and is not shared, nor are conversations with images
  or a LoRA beside the weights, windowed caches and models split across servers. `--no-kv-share` turns it off. The log says what is shared
  (`kv: moved … to shared blocks`).

  **Outdated copies.** A conversation taken up again takes its kept sequence with it, so one server holds one
  copy. A copy is left behind when the conversation goes on at a [peer](#conversations-on-every-peer), or its history
  is rewritten (an agent that compacts it). Such a copy leaves once it has been unused for two minutes, and first when
  memory is needed. Two things mark one as outdated: a newer copy that holds all of it, or, when the client names its
  conversation, two newer copies of the same one. The name is the `X-Session-Affinity` header, else `X-Session-Id`, else
  `X-Conversation-Id`; only a hash of it is kept or sent to a peer. The newest two copies of a named conversation stay, for
  branches that run side by side, and a newer copy under a quarter of the length of an older one does not count
  against it, so short helper calls never cost the long conversation. A copy that alone holds a system prompt's mark,
  which other conversations start from, stays. After each reply a server tells its peers how far that conversation has come
  (its tokens and the hash), so they let go of theirs. A copy dropped too soon costs a read, never a wrong reply.

  **A limit on the whole machine's memory.** Where the GPU shares the system's memory (a DGX Spark), no more than
  95% of it is to be in use, by this server or anything else on the machine (`--memory-limit`, in percent). Past
  that, kept conversations leave, least recently used first, whether or not a reply is running. Active work comes
  before them: a prompt's room is made before it is taken. Each model holds on to a minimum of them, though
  (`--kv-gpu-min` GiB; a 32nd of all memory, 3.8 GiB on a DGX Spark, unless set). When a request would need that too, it
  waits for the running replies to finish, in turn, and a running reply keeps its speculation meanwhile. Two things
  the limit does not do: a request with no other running on its model never waits, since nothing would end to let it
  in, and a running reply that grows is not stopped. When half of the 5% is gone as well, the minimum leaves too. On
  a card with memory of its own there is no such limit and no minimum unless either is given, and the reserve above
  is the rule. A model split across servers follows the limit for what it keeps, but its requests do not wait.

  Time to first token for Qwen4-35B-A3B (NVFP4 GPTQ) on an RTX 5090, streaming, before and after that change:

  | Request | Before | After |
  |---|---|---|
  | Short question, new conversation | 95 ms | 63 ms |
  | Next turn of a short conversation | 98 ms | 40 ms |
  | Next turn after an 8K-token history | 1,163 ms | 54 ms |
  | 8K-token prompt, new conversation | 1,144 ms | 1,076 ms | `--kv-gpu-budget N` sets a hard cap instead (N GiB; 0, the default, is dynamic). Each
  holds its KV cache at its capacity: about 2.3 GiB at 32k positions on the 4B (KV is f32, 64 KiB a token, plus
  the drafter's 8 KiB), 150 MiB for a 1.7k-token prompt on the 0.8B. `--kv-idle 0` keeps them until the memory
  is needed.
- **Numerics:** a rewound sequence gives exactly the logits it gave at the mark, steps after it included
  (tested on plain and Gated DeltaNet models). A prompt prefilled in two pieces rather than one agrees with
  the one-piece prefill to f32 rounding in exact mode. In the default BF16 mode the split moves rounding,
  as any change of chunk boundaries does, so greedy replies can part on a near-tie (three of eight in the
  replay above, with similar wording).
- `--no-prefix-reuse` prefills every prompt whole. `AMQL_SERVER_TIMING=1` logs each admission's prompt, reused
  tokens and prefill time, and how far the prompt agrees with each kept sequence.
- `AMQL_SERVER_RAW=1` logs every reply as the model wrote it, special tokens included, to stderr.

**Paging prompt state to disk** (off by default). With `--kv-disk`, a kept sequence that leaves GPU memory
(idle, over the budget, or at shutdown) is written to disk first, and a later prompt that starts the same way
loads it back instead of prefilling. It works for any model the GPU engine batches: what is written is exactly
what `GpuEngine.Rewind` needs (`GpuEngine.SaveMark`): the prompt's tokens up to its mark, every attention layer's
KV rows before the mark, the recurrent state and conv history saved there, and the MTP drafter's cache and
pending state. Rows after the mark are left out. `GpuEngine.RestoreMark` builds a new sequence from it that
carries on bit for bit as the one saved, drafter included (`KvPagingTests`).

- **Each model has its own folder:** `kv-cache` in its container by default (the NVFP4/MXFP4 copy has its own),
  `--kv-dir DIR` for `DIR/<model id>`, or `"kv_dir"` per model in `--config` (which turns the disk tier on for
  that model). Every file records the model's fingerprint, a hash of its engine geometry, prefill precision and
  container files, and one that does not match is deleted when found, so a rebuilt container never loads stale
  state. Files left from an earlier run are loaded at start when they are still in date.
- **Limits:** `--kv-disk-budget GB` per model (default 1), oldest deleted first; a state larger than the budget is
  not written (a 1.7k-token prompt on the 0.8B is 65 MiB, on the 4B 64 KiB a token, so 1 GiB holds ~15k tokens).
  `--kv-expire S` deletes a state that long after its last use (default 1800; 0 never). Prompts saved before
  fewer than 512 tokens are not written: they prefill faster than they load.
- **Off the batch:** the write runs in the background, and the read runs on the request's thread before it joins
  the batch, so other replies keep stepping. A state is taken (its file deleted) when it is loaded; it is written
  again with its newer mark when that sequence leaves GPU memory. A state still being written can be taken from
  memory.
- **Measured** on the 0.8B, a 1,707-token conversation idle for 5 s: paged out to a 65 MiB file, loaded back
  with 43 tokens left to prefill (99 ms for the whole 40-token reply against 39 ms from GPU memory), and the
  reply the same as the one picked up from GPU memory. Larger models and longer prompts gain the most: the 4B
  prefills an 18k-token prompt in 1.5-2.9 s, against ~1.2 GB to read back.
- **Privacy:** the files hold the conversation in a recoverable form. Keep the folder on a disk only the server's
  account can read; deleting a file on an SSD does not erase its blocks.
- **A distributed model** ([clusters](#clusters)) pages too: `kv_disk` in `GET /v1/models/{id}` is true when it
  has a disk tier. Each node writes its own part of the state (its heads' KV, its linear-attention heads' state and
  conv history) to its own disk, and the model's folder holds the coordinator's record of where (the nodes, the
  plan's fingerprint, each node's bytes). A node's parts go in a folder per membership under its own KV folder
  (`<--kv-dir>/_cluster-pages`, or `amql-tp-pages` under the temp folder without `--kv-dir`; `tp-worker
  --page-dir`), removed when the membership ends; a restarted node removes its stale folders at the next join for
  the same coordinator and model, and any left over a day at start. The disk budget counts every node's bytes,
  and so does the GPU budget (a kept sequence's memory on every node). A restore first asks every node whether it
  holds its part whole under the same plan, and is refused (the prompt is prefilled) naming the node that does not,
  before any node changes; a node failing during the restore itself fails the cluster as a failed step does. The
  records name the cluster's formation, so those of an earlier formation are deleted at load (their pages went with
  its memberships), and kept sequences are not paged at shutdown (the pages would go with the release).
  See [Tensor parallelism](tensor-parallel.md#kv-paging-across-nodes).

The log (stderr) names each page-out, restore, expiry and release.

**Restart points.** Besides the marks at its newest message, a kept conversation holds its state at up to four
places of the prompt: 4,096, 20,480, 49,152 and 98,304 tokens. A client that rewrites part of the history sends a
prompt that agrees with the kept one for a long way but not up to a mark; it is now read on from the last point
before the change, from a copy, so the kept conversation stays for its own next turn. A point is a copy of the
recurrent state (60 MiB on Qwen4) and costs no reading time. When memory is short, points go before any
conversation does. In 30 hours of agent traffic these four would have saved 11% of all prompt tokens read
(replayed from the log, 2026-12-25); a point every 4,096 tokens, 14%. A prompt read on two servers stops once, at the
second point, to save it, and only when what follows is long enough to be shared as well (about 37,000 tokens for a
new prompt); a shorter one keeps no points, as stopping would leave its rest to one server. `AMQL_RESTART_POINTS` is another list, comma separated; `0` keeps none. Not on
distributed or looped models, models with sliding-window layers, or past images that move the rotary positions.
The log says `read on from a restart point`.

**Keeping conversations across a restart** (off by default). `--kv-restart` writes to disk only when the model closes:
the conversations in GPU memory go to `kv-cache` in its container when the server stops, when the model is unloaded,
or when a self-update hands over, and a prompt that goes on from one loads it instead of being read again. Nothing is
written while the server runs, and a conversation released for being idle or for its memory is dropped, as without the
option.

- **With a peer up**, an update leaves them there instead ([conversations on every peer](#conversations-on-every-peer))
  and only what no peer takes is written.
- **An update** saves them once the server has drained and before the successor starts, which finds them as it loads
  (the update's log says how many and how long it took). It adds that time to the outage.
- **Limits:** `--kv-disk-budget` per model (default 16 GiB with this option alone), the most recent kept;
  `--kv-expire` (default 1800 seconds after the last use) counts the time the server was down. A conversation is
  stored up to before its newest message, so that message is read again, as with `--kv-disk`.
- **Not kept:** a distributed model's conversations, those that ran a LoRA beside the weights, those of a model whose
  weights were changed while it served, and anything after a crash or a kill. State is restored only under the same
  container files, engine geometry and LoRAs merged at load.
- With `--kv-disk` or `--kv-dir` on, the option adds nothing: that tier saves on closing and on an update too. The
  privacy note above applies to both.

<a id="conversations-on-every-peer"></a>
**Conversations on every peer** (on by default for a server with [peers](#peers); `--no-kv-peers` turns it off). A
conversation can go on at any server of the cluster: a prompt whose state a peer keeps in memory gets it over the
network instead of being read again, so requests can be spread round robin, or overflow from a busy preferred server.

- **How:** when a prompt has more than 1,024 tokens this server would have to read, it asks its peers how much of it
  they keep, and fetches the longest that saves at least that many. The sender copies the state off its device
  between two steps, or two slices of a prompt it is reading, and keeps its own. The fetch runs on the request's own
  thread; other replies go on meanwhile.
- **Only what is new:** when this server has an earlier copy of the conversation, the peer sends the rows after it and
  the state at the end, and the copy is extended where it lies: no second copy, and a fraction of the bytes. It is sent
  whole when the two store their first rows differently (NVFP4 caches with other exact rows), by a build from before
  this, and for models with a sliding window.
- **Only when it is quicker:** nothing is configured. A fetch may take half the time the tokens would take to read, at
  the speed this server last read at, and is given up after that. The transfer's speed is remembered for ten minutes, and a
  state that would take too long at that speed is not fetched.
- **A peer that fails** or does not answer in time (a tenth of the reading time, 0.3 to 1 s) is left alone for 30
  seconds, doubling each time in a row up to 10 minutes. The prompt is then read as usual. So is an older build without
  the feature, or one that refuses the API key.
- **Updates:** a server that updates itself, once drained, leaves its conversations with a peer that has room beside
  its own (at most 15 s, the most recent first), which keeps them as its own. A peer that has the start of one gets the rest alone. The peer can go on from them at once,
  and the successor fetches them back when they are next used. What a peer has is not written to disk; with
  `--kv-restart` or `--kv-disk` what no peer took is. While it drains, peers can still fetch from it. A plain stop hands nothing over.
- **The same model only:** a state is used only under the same container, adapters, KV format and engine geometry. A
  distributed model's conversations, and those running a LoRA beside the weights, stay where they are.
- **The network:** the state goes over plain HTTP to the address in the peer list, under the API key. It is the
  conversation in recoverable form, so give peers each other's addresses on a private link, which is also the fast one.
- `GET /amql/status` has the counts, and each peer's speed, last error and remaining rest, in `kv_peers`.

<a id="replies-on-a-free-server"></a>
**Replies on a free server** (on by default for a server with [peers](#peers); the model setting `share_replies` turns it
off). A server that is already writing a reply when another request comes asks its peers whether one has less to do. That
one writes the reply, and the answer passes through the first server to the client. So it does not matter which server a
load balancer sends work to, or that it stays with one after the other has been restarted.

- **When:** the peer must have fewer replies than this server has beside the new one. An idle peer is asked first. A place
  is kept there while the request is on its way, so several requests at once do not all go to the same peer. A
  request that was handed over is never handed on, and a reply that has begun stays where it is.
- **The conversation goes first.** The peer fetches its state as in [conversations on every peer](#conversations-on-every-peer)
  before it says yes, only the new rows where it has an earlier copy. When it cannot have about as much of the prompt as is kept here,
  within 1 to 4 seconds by the size, the reply is written here: a long conversation is never read again for this. A peer
  that has not answered by then is not asked for replies for 30 seconds, longer each time it happens again (10 minutes at
  most); it is still asked for conversations and to read long prompts together.
- **When the peer fails** before the reply's first text or call has reached the client, reading the prompt included, the
  request is served here and the client sees nothing of it: a stream the peer had opened goes on under the same id. A
  streamed reply that breaks off after that ends with an error event, as one does when its own server is lost. A client that leaves ends the reply at the peer.
- **What stays:** a request with `previous_response_id`, which only the server that kept the response can read; one that
  runs a dynamic adapter's version or a [memory](memory-packs.md); one that does not name the model by the id it has here. The peer must run the same weights and
  adapters, under the same id. A response a peer wrote is kept here too, so the next request can go on from it.
- **Seeing it:** `reply_peers` in `GET /amql/status` has `load` (replies here now), `handed`, `taken` (for peers), `came_back` (written here
  after all), `broken_off`, and `resting` (peers not asked for replies for now, having been too slow). Requests a peer is answering are listed in `handed`, not in `active`, with `handed_to`; their tokens
  count at the peer. The log says `1 other reply here, so http://… writes this one`.

<a id="long-prompts-on-two-servers"></a>
**Long prompts on two servers** (the model setting `split_prompts`; off unless set). A prompt with 16,384 tokens or more
left to read can be read by two servers at once. A peer that serves the same model, has the setting on and has nothing to do reads
its chunks through the lower half of the layers and sends each chunk's rows (32 KiB a token for Qwen4-35B-A3B); this
server reads them through the upper half while the peer is at the next chunk. At the end the peer sends its
layers' cache rows and state, and the sequence is the one this server would have made alone, bit for bit where the chunks are the same.

- **The peer is never relied on.** It helps for as long as it can. When it gets work of its own it stops after the
  chunk it is at and hands over what it has. When it fails, or keeps this server waiting longer than its
  help is worth (2 seconds, and as long as this server has itself spent reading), it is let go: this server reads the
  peer's layers for the chunks it has had, keeps everything it did itself, and goes on with another free peer or alone.
  The time lost is the waiting. A peer that failed is left alone for a while, as with conversations.
- **Which prompts:** not those with images, a LoRA of their own or a kept hidden state, nor on models that are split
  across servers, run in loops or have sliding windows. Block drafters are unaffected: the split lies below the layers they read.
- **What it gives** (Qwen4-35B-A3B, two DGX Sparks on their direct link, time to the first token; 124K tokens: one run each):

  | Prompt | One server, 16-bit | One, [4-bit](nvfp4-moe-perf.md#as-a-model-setting-2026-12-24) | Two, 16-bit | Two, 4-bit |
  |---|---|---|---|---|
  | 23K tokens | 10.8 s | | | 7.0 s |
  | 31.5K | 14.4 s | 12.9 s | 9.7 s | 8.9 s |
  | 124K | 58.5 s | 53.5 s | | 31.5 s |

  With a request sent to the helper two seconds in, that request had its first token after 0.65 s, and the 23K prompt took 8.6 s.
- **The log:** `split: read 122880 of 124100 tokens with http://…`, with the speed and the time spent waiting.

Measured: two DGX Sparks over their 100 Gbit/s link moved 900 MiB of random bytes with this code in 0.4-0.5 s (1.8-2.3
GB/s, one stream). Between them, Qwen4-35B-A3B took up a conversation of 35,265 tokens (708 MiB) 2.0 s after the
request, where reading it had taken 16.9 s. Two servers of Qwen3.5-4B on one RTX 5090: 52,394 tokens (992 MiB) took 7.7 s to read and 1.8 s to
fetch and restore; the copy off the sending device, for which its replies wait, took 0.2 s. A conversation of 32,592 to
44,598 tokens that took turns between those two servers moved 791 MiB the first time and 74-76 MiB each turn after it.

**Frequent prefixes on disk** (on by default). The cache above forgets everything at a restart or a model
reload, and a new conversation reuses a kept sequence only when it agrees with that sequence up to its mark, so
the system prompt and tools that open every conversation are read again. The server now keeps a few such
blocks on disk as engine state:

- **What is kept:** a prompt's system block, everything before its first user turn (the first place the
  template's turn opener is followed by the user role, `PrefixBoundary.At`), when it is at least 1,024 tokens
  (`--prefix-min-tokens`). Shorter ones prefill faster than they are managed.
- **Only after sightings:** each block's hash is counted when a request arrives, in a table of at most 256
  blocks whose counts halve for each idle day and are forgotten after a week unseen (kept in `index.json` beside
  the files, so the counts survive a restart). Nothing is written before the third sighting (`--prefix-sightings`).
  Then the next prompt that reads through the block, or rewinds to a mark right at it, saves the state there
  (`GpuEngine.SaveMark`: the KV rows in the cache's own format, the Gated DeltaNet state and conv history, the
  n-gram histories, the drafter's side), and a background thread writes it at low I/O priority to a temporary
  file that is then moved into place. A block counted only on later turns of one conversation (rewound past it,
  so its state is not at hand) is saved by the next conversation that opens with it.
- **Restore:** a request whose block is stored, and that nothing kept in GPU memory or paged out covers, has the
  file read and checked on its own thread, then `GpuEngine.RestoreMark` builds its sequence at the block's end
  (with the new prompt's own exact rows, for an NVFP4 cache) and only the rest is prefilled.
- **A small set:** at most 8 blocks and 4 GiB per model (`--prefix-disk-count`, `--prefix-disk-budget`); past
  either, the least recently used goes first, each restore counting as an hour of recency (up to 24). A block
  unused for a week is deleted at the next start.
- **Identity:** the files are named by a hash of the block's tokens and record a key made of the model's
  fingerprint (its container's files and the engine geometry: KV format, prefill precision, rotary tables, as
  for `--kv-disk`), the adapters, the exact-prefix settings and the format version. A file under another key, one
  whose header does not match its SHA-256, a payload whose checksum does not match, or a truncated file is deleted
  and ignored; none of these stops the server or fails a request.
- **Where:** `<--prefix-dir>/<model id>`; by default `_prefixes` under `--kv-dir`, else `prefixes` beside the
  `--state` file, else `amql/prefixes` in the user's local application data. Never inside a container. The files
  hold the prompts in a recoverable form, as `--kv-disk`'s do: keep the folder where only the server's account
  can read it. `GET /amql/prefixes` lists each model's stored blocks (tokens, bytes, hits, last use) and
  `DELETE /amql/prefixes` deletes them and the counts; both follow the management rule (the API key, or this
  machine when none is set). `--prefix-disk off` or `AMQL_PREFIX_DISK=0` turns the feature off.
- **Not covered:** a block that holds an image is not kept; a distributed model keeps none (its state is on its
  nodes); with `--no-prefix-reuse` nothing is counted. A host built in-process (tests, embedding) has no folder
  unless `PrefixDisk.Defaults.Root` is set.

Measured on Qwen4-35B-A3B (NVFP4 GPTQ, `--gpu-memory 22 --ngram-format nvfp4`, FP16 KV) on an RTX 5090, a
system block from `corpus.txt` and a short user question, streaming, time to first token; "after reload" is
`POST /v1/models/q4/unload` then `load`, three rounds (the files were in the OS page cache):

| System block | Cold, first request after start | Cold after a reload | In GPU memory | Restored from disk after a reload |
|---|---|---|---|---|
| 1,793 tokens | 869 ms | 315-347 ms | 81-123 ms | 146-183 ms |
| 7,148 tokens | 1,519 ms | 1,023-1,474 ms | 71-129 ms | 236-292 ms |

- A stored block is 113 MiB at 1,793 tokens and 260 MiB at 7,148: about 28 KiB a token on top of ~64 MiB of
  fixed recurrent state. Saving it on the batch thread took 47 and 66 ms (the request that saved it: 169 and
  206 ms to its first token against 123 and 129 from memory), writing it 77 and 171 ms in the background.
  Uploading it to the device took 36 and 56-61 ms; the rest of the restored figure is reading the file and
  checking it on the request's thread.
- `PrefixRestoreTests` hold a restored block, continued, to a fresh prefill of the whole prompt (softmax
  attention, a Gated DeltaNet hybrid, the gated-residual model with its n-gram histories; FP16 and NVFP4 caches,
  the latter with the later prompt's own exact rows), and the whole server flow across a reload;
  `PrefixStoreTests` the counts, the threshold, the caps and damaged files.

**Device memory.** Keep the GPU's memory clear of other models. With three other models loaded beside the 4B
(and LM Studio and a game on the same card, 28.5 of 32.6 GB in use), the same 18k-token prefill took 32.6 s
instead of 2.9 s: its scratch buffers no longer fit, and the driver paged device memory to the host.

## Decisions

The body and response are TypeSafe's, answered by the same engine as `amql-cli decide` — see
[decision-models-von.md](decision-models-von.md) for Von and [decision-models-tev1.md](decision-models-tev1.md)
for generative and readout models, which read each question's prompt once, sharing the state between them. Invalid requests are 422: an OpenAI-shaped `error` on `/v1`,
`{ "code": 422, "message": …, "data": null }` on `/api/v1/decisions`.

## Embeddings

`input` may be a string, an array of strings, an array of token ids, or an array of token-id arrays. Text is
tokenised as HF's `tokenizer(text)` does (post-processor template included) and truncated to the context.
The container's recorded pooling (`mean`, `last` or `cls`) runs over the post-final-norm hidden states, then
L2-normalises if recorded. `encoding_format: "base64"` returns little-endian float32 bytes. `dimensions` must
equal the hidden size — the container records no Matryoshka truncation, so none is invented. Usage counts
prompt tokens.

## Chat completions and responses

Final usage includes `amql` alongside the standard counts. Chat streaming requires
`stream_options.include_usage=true`. Responses streams carry usage on the terminal
response. Both APIs retain `cached_tokens` in their input or prompt token details
and include `dynamic_saved_tokens` there for adapted requests.

- `prefilled_tokens` is the reported prompt length less cached tokens.
- `queue_ms` measures batch queue entry to admission. `prefill_ms` spans the first
  prompt read through the last read, including intervening work. Neither measures
  GPU kernel time. `ttft_ms` runs from generation start to the first emitted delta.
  `decode_tps` measures tokens per second after that delta. Unmeasured fields are null.
- `cache_generation` identifies the batch scheduler's cache lifetime. It changes
  on reload or a weight swap. Individual sequences can still be evicted.
- `adapter_version` identifies the active dynamic adapter used for this reply.
  `control` indicates selection for the control group. Neither contains the session key.

The same usage extension and the per-request status record include these work measurements.

- `prompt_prepare_ms` measures building the turn, including template rendering and tokenisation.
  `adapter_load_ms` counts dynamic adapter loading charged to this request and may overlap preparation.
- `copy_index_ms`, `copy_index_reused_tokens` and `copy_index_added_tokens` measure initialising
  the copy-draft index. A warm sequence retains its index in host memory. On reuse it drops the
  old suffix and indexes only tokens after the validated mark. Disk restores and key-length
  changes rebuild. Eviction releases the retained index. A zero count can mean no draft was needed.
- `drafted_tokens` counts proposed tokens across all verified branches, and `accepted_drafts`
  counts accepted draft tokens. `verify_ms` includes the whole shared verification call for
  each participating request. Avoid summing it across a batch.
- `training_overlap_ms` counts time spent in local adapter training turns between admission
  and release. This measures overlapping scheduler activity, not causal latency or queue time.

Non-streaming responses also send `X-AMQL-Cached-Tokens`, `X-AMQL-Prefilled-Tokens`
and, where available, `X-AMQL-Queue-Ms`, `X-AMQL-Prefill-Ms`,
`X-AMQL-Cache-Generation` and `X-AMQL-Adapter-Version` (URL-escaped).

Messages are rendered by the container's own chat template ([below](#chat-templates)) and tokenised without extra
special tokens, as `apply_chat_template` does.

- **Content**: strings or arrays of text parts (`text`, `input_text`, `output_text`); `developer` is a system
  message; the Responses API's `instructions` is a system message placed first.
- **Sampling**: `temperature` (0 = greedy; default 1), `top_p`, `top_k` (an extension; 0 = off), `seed`, `stop`
  (up to 4 strings, never streamed past), `max_tokens` / `max_completion_tokens` / `max_output_tokens` (default
  `--max-tokens`, bounded by the context; 0 [reads the prompt and says nothing](#reading-a-prompt-ahead)). `--temperature`, `--top-p` and `--top-k` set the defaults for requests
  that leave them out. Generation stops at the tokens named by `generation_config.json`'s `eos_token_id`, the
  tokenizer's `eos_token`, and the tokens the template ends a turn with, after words and after calls. Other sampling fields (penalties, `min_p`) are
  ignored.
- **Text** is decoded from the accumulated bytes at every step, so a character split across tokens is sent once,
  whole.
- **Logprobs** (chat, not streamed): `logprobs: true` and `top_logprobs` (1-20, default 5) give each token's
  logprob and its top alternatives. `return_tokens_as_token_ids: true` (as vLLM has it) writes every `token` as
  `token_id:N`, so two replies can be compared token by token where their text cannot (a byte-level piece
  decodes to U+FFFD on its own).
- **Thinking** is on when `chat_template_kwargs.enable_thinking` is true; else when `reasoning_effort` (chat) or
  `reasoning.effort` (Responses) is anything but `none`/`minimal`; else when the server runs with `--think`. The
  thinking block comes back apart from the answer: `reasoning_content` on the chat message (and in stream
  deltas), a `reasoning` output item with `reasoning_text` in Responses. Sent back on a later turn
  (`reasoning_content` on an assistant message, or a `reasoning` input item), it is rendered as the template
  renders it. The other `chat_template_kwargs`, and `reasoning_effort`, are passed to the template.
- **Finish**: `stop`, `length` or `tool_calls` for chat; Responses reports `completed`, or `incomplete` with
  `incomplete_details.reason: "max_output_tokens"`.
- **Streaming**: chat sends `chat.completion.chunk` deltas (role first, `finish_reason` last, a `usage` chunk
  with `stream_options.include_usage`) and `data: [DONE]`. Responses sends `response.created`,
  `response.in_progress`, then for each output item `response.output_item.added`, `response.content_part.added`,
  its deltas (`response.reasoning_text.delta`, `response.output_text.delta`, or
  `response.function_call_arguments.delta`), their `.done`, `response.content_part.done`,
  `response.output_item.done`, and finally `response.completed` or `response.incomplete`, each with a
  `sequence_number`. Nothing is sent before it is certain: text that could begin `</think>` or a call
  waits for the next token.
- **Refused** (400, OpenAI error shape), rather than silently ignored: legacy `functions`, `n > 1`, audio and
  other content parts, images where the model reads none, tool types other than functions, and the Responses API's
  `conversation`.
- **`vote`** (an extension): see [Fork and vote](#fork-and-vote).
- **`loop`** (an extension): how many passes this reply makes of the layers the model's loop adapter covers: a number, `true`
  for the adapter's own count, `{"adapter": name, "passes": n}`, or `false` (the default: the model alone). See
  [loop-adapters.md](loop-adapters.md).

### Chat templates

A model is served by the template it ships (`chat_template.jinja`, or `chat_template` in
`tokenizer_config.json`), run by AMQL's own Jinja interpreter. It keeps to transformers' rules (trimmed blocks,
`tojson`, `raise_exception`, `strftime_now`). On 23 models' templates, 966 conversations came out exactly as
transformers renders them. What a template raises is the request's 400.

No family is named in the code. When a model loads, the server renders probe conversations and compares what comes
out to learn:

| | from |
|---|---|
| What opens and closes thinking, and the empty block that stands for none | an assistant message with reasoning; the prompt with thinking on and off |
| What ends a turn, opens the next and opens a tool's result | conversations with one more message each |
| Whether tools, calls, results and images are written at all; what is not is refused | the same conversations with and without them |
| How calls are written | calls with no arguments, one, two and a number, and two calls in one turn |

Calls come in four forms:

| Form | Example | Models |
|---|---|---|
| JSON object | `<tool_call>{"name": "f", "arguments": {"k": "v"}}</tool_call>`, `[TOOL_CALLS]f[ARGS]{"k": "v"}` | Qwen 3, Granite, Mellum, Mistral |
| Parameters one by one | `<function=f><parameter=k>v</parameter></function>`, `<param name="k">v</param>`, `<arg_key>k</arg_key><arg_value>v</arg_value>` | Qwen 3.5 and later, Nemotron, MiniCPM, GLM |
| Python call | `<\|tool_call_start\|>[f(k='v')]<\|tool_call_end\|>` | LFM 2.5 |
| Object with marked strings | `<\|tool_call>call:f{k:<\|"\|>v<\|"\|>}<tool_call\|>` | Gemma 4 |

A call may also be a message of its own whose header names the tool before the call's mark, the name
written again inside (`<|message_model|>f<|content_invoke_tool_json|>{"name":"f","args":{…}}`, Inkling 2).
The form is learned from what follows the header's name; the name is kept out of the reply until the mark
says it was a call, and a token that ends every message is not taken for the end of a reply of calls.

Each form is checked by writing calls with the template, reading them back and holding them to their tools: on the
models' own templates, and for Mistral's and GLM's on templates cut down to the same form. Live, on 32 tool tests
each (one call, several, loops, forced, streamed, with thinking and without): Qwen 3.5 4B 32, Gemma 4 26B 31,
MiniCPM5 2B 31.

The log says at load whether a model serves tools, and why not when it does not. Refused: a template that writes no
calls or no results (Gemma 3, Phi-3), and calls that start with no mark of their own (gpt-oss's, which start
in the middle of a header). LFM 2.5 1.2B's template writes strings between quotes with nothing escaped, so a call
whose text holds a quote before a comma or a bracket cannot be read for certain.

A conversation is rendered as transformers would render it, with three exceptions. A result that names no call
answers the calls in order. What was said along with a call is written before it where the template would put it
after the call's results. And a reply that goes on from an image in a tool result, with thinking off, starts with
the empty thinking block.

### Calls held to the tools

A small model writes calls the harness cannot run: a parameter the tool does not have (`edit_file` with
`content`), an array parameter whose JSON does not parse, a tool that does not exist. So once a reply opens
a call (outside thinking), the rest of it is held to the request's tools by the same constrained
decoding as structured output, until it closes. In the form Qwen 3.5 writes, and likewise in the others:

- `<function=NAME>` names a declared tool; each `<parameter=K>` is one of its parameters, not given yet;
  `</function>` comes only once every required parameter is there.
- A string parameter (or an untyped one) is free text up to `</parameter>`; a string enum is one of its values,
  bare; any other type (array, object, integer, number, boolean) is JSON its schema allows, then `</parameter>`.
- Calls the model writes are therefore always ones the harness can parse: on a random model forced to call a
  tool (`tool_choice: required`), every reply is a call with the declared name and typed, parseable arguments.

`--free-tool-calls` turns it off.

**Tools called through a wrapper.** An agent with many tools may declare one generic function in place of most of them,
`call_tool {"name": ..., "arguments": {...}}`, and tell the model of the tools in the prompt's own words. Declared so, the
grammar knows only that `arguments` is an object. The request can give the schemas beside the prompt:

```json
{"amql": {"call_tool": {"function": "call_tool", "tools": [
  {"name": "send_mail", "parameters": {"type": "object", "properties": {"to": {"type": "string"}}, "required": ["to"]}},
  {"name": "read_file"}]}}}
```

They are for the grammar alone: **they never reach the prompt**, so a request renders the same tokens, and reuses the same
cached state, with them or without. In a call to that function, `name` comes first and is one of the tools; `arguments` is
then held to that tool's schema, and may be left out only where the tool requires none. It works for every form calls are
written in, on `/v1/chat/completions` and `/v1/responses`, and the call is answered as an ordinary `call_tool` call.

- `function` is `call_tool` unless given. It must be one of the request's functions and take `name` and `arguments`.
- A tool without `parameters` has the schema of the request's own function of that name, if there is one (for a model that
  calls through the wrapper what it could call directly); else its arguments are any object.
- What is enforced is the subset above. Where a schema is unclear, that value is free: a missing or unknown `type`, a `$ref`
  that does not resolve, `anyOf` / `oneOf` over different objects. Undeclared properties are refused unless the schema lets
  them in (`additionalProperties` that is not false, `patternProperties`, `allOf` and the like, or no `properties` at all).
  `pattern`, `format`, `minimum`, `minItems` and other limits on values are not enforced.
- The header `X-Amql-Call-Tool` says what was held: `call_tool: 103 tools`, with `; any arguments: a, b` for tools whose
  arguments are free, or `ignored: ` and why. Only the wrong shape is a 400. Over 1,024 tools or 8M characters of schemas,
  nothing is held and the header says so.
- Gemma's template writes the keys of past calls sorted, `arguments` before `name`. Its model is held to the name first too.
- 150 tools with 360 KB of schemas cost a request about 2 ms to parse and 0.4 ms to prepare; the first request with a schema
  compiles it (6 ms for all 150), and it is kept.

**What a schema says in words.** Some rules a schema states only in its descriptions, and a small model breaks
every one: Hydra's `edit_file` edits mark `find`, `find_lines`, `replace` and `replace_lines` "(replace_text
only)", and three pairs "set one or the other, never both", and in one session Qwen 3.5 0.8B sent `op: replace` with
`find`/`replace`, then `replace` beside `replace_lines`, and was refused each time. So in an object with a
required string enum (the edit's `op`), a property whose description says it is only for some of the enum's
values ("(replace_text only)", "insert_* only", "only for replace/delete") is offered only after the enum has one
of them, and of two properties a description says to set "X or Y, never both", only one may be written.
Descriptions without such words change nothing.

**Mentioned tools** (off by default; `--mention-rule`, for a very small model). Told "write a new version from scratch with create_file (overwrite true), no need to read the
old one", the 0.8B read the file and patched it with `edit_file`, whose anchors it cannot write. So the first call
after the user's message, when the message names tools (as whole words, not in a clause that says not to: "no
need to", "don't use"), names the first of them, provided the model gives it 1e-4 of its probability. Later calls
are the model's own: there it is working from results, and a redirect turned a reply that meant to read the file
it had to fix into another build. Replayed, the step that had begun with `read_file` began with `create_file` and
a whole program.

This rule and mentioned parameters, below, were on for every model until December 2026. They act on the word alone,
and a larger model does not need them: Qwen4-35B-A3B without thinking, told that "the edit_file call was refused" and
asked to show the file, edited it in 8 replies of 8; asked where a timeout is configured, it passed a `timeout` to the
search. In all, 27 of 32 first calls were wrong or carried a parameter nobody asked for, and none of 32 with the word
written so that it does not match; with the rules off, none of 32 either way. With thinking on they matched the
reasoning's words too: the needless `timeout` came in 15 of 16 replies, and in 4 of 16 with them off. The log says when
a rule acts.

**Tried and dropped: copying the task.** Given the code to write ("sum new FileInfo(f).Length over
Directory.EnumerateFiles(folder, …)"), the 0.8B wrote `new FileInfo(folder)` and an invented `.FileList`. A prior
that, where the reply ended with a stretch of the user's message, gave the stretch's next tokens a share of the
probability (kNN-LM style, λ 0.5) did not pay. At a 16-character match it never acted, because the reply leaves
the user's words before copying that much. At 10 characters with an absolute floor (0.1%) it pulled the user's
prose into the code (`foreach (…) print the name and bytes / 1048576.0 formatted with …`). With a floor relative to
the model's first choice it was safe but sampled programs built 2/8 times with it and 3/8 without. The mistake is
in the model's plan, not in drifting from text it is copying, so the code was removed.

**Mentioned parameters** (off by default; `--mention-rule`). A small model plans in words and then writes the call by habit: asked to replace a file
that exists, Qwen 3.5 0.8B said "I'll overwrite it", the tool answered "Pass overwrite: true", the user said so
too, and still, measured, it chose `content` over `overwrite` at 0.995 to 0.005, and after `content` closed the
call at 0.999, so the call failed the same way every time. So where a call can open a parameter, an optional
parameter not given yet that the current task names, as a whole word, in the user's latest message, a tool
result since, or the reply's own thinking, is opened next, provided the model gives the way there at least
1e-4 of its probability. Its value is still the model's, under the grammar. In the agent session it took
`create_file … overwrite: true` from failing five times in a row to succeeding first time. A tool result counts
only where it tells the call what to pass ("Pass overwrite: true", "set 'force' to true"): results name many
fields (`"handle": "bg-95c9"`) and warn about some ("'handle' means poll or stop"), and those are not hints.

**Announced calls** (off by default; `--announce-rule`, for a very small model). A reply with tools on offer that ends, outside thinking and outside a code block, on a colon
after saying it is about to act ("Now let me build it:", "I'll run the tests:") has promised a call; ending the
turn there leaves the harness nothing to run, and a small model then claims the build succeeded. So there the
call opens, when the model gives the way to `<tool_call>` at least 1e-4 of its probability. A colon after
anything else ("Here's what was done:") introduces what follows, so the reply may not end on it but no call is
forced: forcing one there sent the agent round again, re-running a program it had just run. It was on
for every model until December 2026.

**Copied line decoration.** A harness may show a file with each line marked (`L42:a3f9c1│code`); a small model that
reads a file and writes it back copies the marks with the code, and every line fails to build (Hydra's agent did
exactly this, then copied the copy). So the server learns the decoration from the request's own tool results (a
line start up to a separator, with a varying number or hash, on 80%+ of a result's lines; no harness is named
in the code) and, in a call's string value where 80%+ of the lines carry it, removes it, along with the result's
header lines copied above it. The shorter forms the model also writes (`L42:code`, the hash dropped) and a copy
of a copy (marked twice) are removed too. Values that merely contain a mark or two are left alone. The log says
when it acts.

The model is shown the results as they came, marks included. An edit tool may take the marks back as anchors
(`L42:a3f9c1`), and a model that was not shown them can only guess: with the marks hidden, the first anchored edits of
seven replayed Qwen4-35B-A3B coding conversations named 7 real anchors and 62 invented ones, and 78 and 14 with them
shown. `--hide-line-marks` shows the results without them, for a very small model that misreads them: a 0.8B model read
`L4:e3b0c4│` on a blank line as a missing line and patched 18 lines of a sound file one by one; shown the same file
plain, it wrote the program. A JSON result is then written back compactly with its text unescaped, and the marks return
once a call in the conversation has passed a value shaped like one (a learned decoration without its separator, a
guessed hash included, or a short line that opens with one, such as `L1:namespace Calendar;`). Hiding was the default
until December 2026; `--keep-line-marks` is still accepted.

**Repeated calls** (off by default; `--refuse-repeated-calls`, for a very small model). At temperature 0 a small model copies its own previous call from the conversation: it ran the
program, got the output, and ran it again, and again. A call (tool and arguments, key order ignored) that has
already been made at least twice, with no call in between that the conversation had not seen, whose latest result is
one it returned before (ids, hashes, dates and durations ignored; other numbers count, so "3 failed" and "1 failed"
are two results; not only the time before, since a harness may answer a re-read with "unchanged since
your last read", so the file and that note take turns, and the model read one file eight times), is not made
again. The reply is generated again from what it said before the call, after a lead-in that says why. A harness
may write a call back with its numbers as strings (`{"test_suite_id":"1"}` for `1`), so a string holding a number
or a boolean compares as that literal. A call not made before may have changed what the others return, and the server
does not know which tools change things, so any such call lets the others be made again: tests that failed the same
way twice are run once more after another edit.

- **The request has other tools:** they stay open and only the repeated call's tool is withheld ("That read_file
  call has already returned the same result twice, so I will not make it again: its result is above. Next step:").
  An agent moves on only through its next call. With every call closed, Kaja-Ink, which had re-read a file it meant
  to edit, described the edit in prose. The harness then asked it to continue, and it copied that stalled reply,
  lead-in and all, until the episode ended. On the coding benchmark this ended 6 of the 9 unresolved tasks.
- **It has none:** calls are closed (the call's markup cannot be written as text either), and the lead-in is
  "…so instead of making it again, here is where things stand:". After a run the agent then reports the output;
  after an edit, where the build stands. An earlier lead-in, "here is what it showed", led it to paste an old
  version of the file as if the edit had returned it.

It was on for every model until December 2026.

**Stalls** (off by default). An agent can read, list and search for a whole run and never make the edit: on the
coding benchmark Kaja-Ink did this on calendar-recurrence. Each call is a little different, so the repeated-call
guard never sees a repeat. Nothing here knows what a tool does, so a call is judged by what it brought. It brought
something new when its result differs from the last result of the same call (a build that now fails differently, a
file read again after an edit), or when its result holds at least two words seen nowhere before in the user's
turn. Words in any call's arguments count as seen, so a search that echoes its pattern, or an edit that echoes its
code, adds nothing. Numbers and hashes are ignored, and a JSON result is read by its keys and strings, unescaped.
With `--stall-rule K`:

- **K calls in a row bring nothing new.** A reply whose first call is to a tool those calls used is generated
  again with those tools (and any with a stale call) withheld, after "My last K calls have brought nothing new,
  so I will not make another read_file call: I will act on what I have found. Next step:". The tools that went
  unused are what is left. Where every tool on offer went round in the streak, nothing is withheld.
- **2K calls in a row.** A reply that makes any call is generated again with calls closed, after "…so instead of
  making another, here is where things stand:". The turn goes back to the client, and the client's next user
  message starts a new turn, with a new count.

The count runs over the user's current turn (see "The user's turn" below). A harness that answers a reply
without calls with a user message ("Continue with the tools") starts a new turn there, so the count starts again.

**Checking before finishing** (off by default). An agent can edit several files and end its turn without building,
leaving code that does not compile (expression-parser and ledger-transfers on the coding benchmark). Which tools
change things and which check them is the client's to say, not the server's to guess. `--check-before-finish
AFTER:CHECK[:FINISH[:MAX]]` (repeatable), or a request's `check_before_finish`, gives the relation. The request's
field is a string in the same form, an object `{"after", "check", "finish", "max"}`, or an array of either, and
it replaces the server's (`[]` for none). Each part is a pattern over tool names, with `|` between alternatives
and `*` for any run of characters:

```bash
amql-server … --check-before-finish "edit_file|create_file:run_build|run_tests:report_completion"
```

After a call matching AFTER, with no call matching CHECK since, in the user's current turn, a reply that would end
the turn is generated again. Ending means a reply with no call, or one whose first call matches FINISH (an agent's
"report completion" tool). What it said stands. It goes on after "Before I finish, I will check my changes:" with a
call written for it: to the one CHECK tool on offer, or, when several match, to whichever of them the model chooses.
Only those tools are open, and the arguments are the model's own, under the tools' grammar.

- **Bounded.** Each forced call is a CHECK call, so the relation holds again until the next AFTER call: the rule
  cannot fire twice for one change. It does not require the check to pass, only that it ran. It steers a turn at
  most MAX times (default 3), counted by its lead-in in the turn's assistant messages, and then lets the turn
  end.
- **What it leaves alone:** a reply cut off by the token limit, stopped by the loop guard or by a request's `stop`
  string, ended inside its thinking, or left with fewer than 128 tokens of its limit; a request whose `tool_choice`
  names the call; a FINISH call that is not the reply's first call (calls before it have been sent already);
  and the tools the request does not offer. A check made through some other tool (a build run in a terminal) does
  not count.

Both rules regenerate the reply the way the repeated-call guard does. The refused call is never sent, and the
client sees one reply: what the model said, the lead-in, and the next call. Neither acts in a model whose calls
open only at the start of a reply (a bare JSON object), since no lead-in could come first. The log says when
each acts (`stall: …`, `check before finish: …`).

**A call where the name comes first.** Inkling opens a call by ending its message (`<|end_message|>`) and then
naming the tool. A reply that announces an action ("Let me write the new `Csv.cs`:") may not end on the colon,
but that token's text is empty, and a token with no text was never allowed. So the one token that opens the call
was ruled out: Kaja-Ink wrote "OK" in its place, then ended its turn or made some other call. Where the name comes
first, the message's end is allowed there now.

**Seen values.** Asked to read the file that a listing showed as `src/RecurrenceRule.cs`, Kaja-Ink wrote
`src/Recur-Ink.cs`. The copy prior (`--copy-prior`) favours text already in the conversation inside a call's
value. It changed nothing measurable, because it only nudges. So a client can name string arguments that must be
a value already seen:

```json
{"seen_values": {"read_file": ["path"], "edit_file": ["path"]}}
```

`--seen-values read_file:path,edit_file:path` sets the same for every request that does not give the field. It is
off by default. A request's `{}` or `null` turns it off. Such an argument may then only be a path made of names
that the conversation's user messages and tool results hold, as the model is shown them:

- **A word** is a run of text with no blank space in it, as the copy prior reads one. Quotes, brackets, braces,
  `< > , ; | =`, and a colon with no slash after it cut a word further, so `src/a.cs:12` gives `src/a.cs`.
  Markdown's `*` and a sentence's closing `. : ! ?` are trimmed. A result that is JSON is read as its strings,
  unescaped.
- **A name** is a part of a word between `/` and `\`.
- **The value** is names joined by single slashes or backslashes, which may also lead or end it, up to 400
  characters. A whole path that was seen is admitted. So is a file a tree listing shows only under its directory
  (`src/`, then `RecurrenceRule.cs` indented below it). A name never seen cannot be written.

The names are kept in a trie (sorted, walked by binary search) inside the same grammar that holds the call. In
JSON, an escape stands for the character it writes (`\/`, `\\`, `s`), and the closing quote comes only where
a name is whole. Written bare between parameter marks, the value closes at the parameter's close in the same way.
The other forms are held the same way.

- **What is held.** Only the arguments named, and only plain strings (not an enum, an array or an object). A tool
  that creates a file stays free.
- **No dead ends.** With no names seen yet, or no tool named in the request, nothing is held.
- **The bound.** At most 4,096 distinct names are kept, the latest first, counted from the end of the
  conversation back. Past that, a name that only an early message held can no longer be written.
- **Needs the call grammar.** `--free-tool-calls` turns this off too.

`swe-bench run --seen-values` sends the field for the benchmark's own `read_file` and `edit_file`.

**The user's turn.** The rules that read "the user's message" take the turn as beginning at the user's own
message: user messages straight after it (a harness's retrieved notes and hints) belong to it, and a user message
after a tool result (a harness's "[System] same action 3 times") is a note inside the turn, not a new one. When
Hydra moved its notes into a message of their own after the user's, the task the user gave had vanished from
"the newest user message", and the first call went back to reading the file. The mentioned-tool rule reads the
user's own message only, since the notes name tools too ("tool:edit_file (graph proximity 0.45)").

### Continuing a reply

`continue_final_message: true` (vLLM's name) on chat completions treats the last message, an assistant message
with text, as the start of the reply: the prompt is the conversation's generation prompt followed by that text,
and the model carries on from it. The reply holds only the continuation. With `logprobs`, it shows what a model
would write at any point of a reply, which is how the call habits above were measured.

### Reading a prompt ahead

A token limit of **0** (`max_tokens`, `max_completion_tokens` or `max_output_tokens`) reads the prompt, keeps its state
and says nothing. The conversation's next request goes on from there, so a client that knows what it is about to ask,
because somebody is typing it, can have most of it read by the time it is sent.

- **The answer** is an ordinary one that reached its limit: no text, `finish_reason: "length"` on chat completions, and
  `status: "incomplete"` with `max_output_tokens` as the reason on Responses. With `stream` it is the opening and closing
  events only. Responses keeps nothing that `previous_response_id` could name. `usage.amql` adds `prepared` (read to its
  end), `prepared_tokens` (how far the state now goes) and `prefilled_tokens` (read by this request);
  `X-AMQL-Prepared-Tokens` is on the headers too, and tells a client that the server knows this kind of request.
- **`"amql": {"open": true}`** says the newest message is still being written. Reading then stops a few tokens before its
  end, because its last word may be read as other tokens once more of it is there.
- **An edit costs only what follows it.** A mark stays at the start of the newest messages, so a message that is changed
  or replaced is read again from there and not from the system block.
- **It gives way.** Nobody waits for it, so a request for a reply ends one that waits at once and one that is being read
  at the end of its slice; what was read is kept, and `prepared` is false. A state it took from disk goes back.
- **Memory.** The next step of a conversation that is kept, here or on disk (at least half of its prompt), may take what
  its message is about to need. Anything else must fit beside everything that is kept, or is not read.
- It is a 400 with a vote, a context contrast or a structured output, and on a model that is not served in batches
  (`--cpu`, `--no-batch`), which keeps no prompts.

Any client with a key can ask for it, so a shared server is as loaded by it as by the prompts themselves.

### The thinking budget

A small reasoning model often has its answer long before it stops thinking, and a reply that runs out of tokens
while still thinking has no answer at all. `--thinking-budget N` (or `"thinking_budget"` in a model's config, or in
the request, top level or in `chat_template_kwargs`) closes the block after N thinking tokens, at the end of the
line, and lets the answer follow. It closes earlier when the reply's own `max_tokens` would leave too little room: a
quarter of the limit, at most 512 tokens, is kept. 0, the default, is no limit. On 80 held-out hard problems
Qwen 3.5 4B got 60 thinking without a limit and 80 with a budget of 1,536 (79 at 2,048 and 3,072; see
[Reasoning](entail-reasoning.md#the-4b)). It applies to free text only; structured output never thinks.

### Fork and vote

Single greedy runs of a small model swing by a task or two on a benchmark, and sampling several whole replies
and taking the majority answer (self-consistency) helps but costs the replies over again. Most of a reasoning
reply is its reasoning, so `--vote K` (off by default; `"vote": K` in a request, or `{"answers": K,
"temperature": T}`, or `0` to turn the server's off) reasons once and votes on the answers:

- **Where the reasoning closes** (the template's close token has been run, and whatever a thinking budget
  wrote after it), the reply pauses. Its sequence is forked K−1 times (`GpuEngine.Fork`: a device copy of the
  KV rows up to there, the recurrent state and conv history, nothing recomputed), and the forks join the batch
  as answers of their own. The reply goes on as answer 0, exactly as it would have without a vote (greedy, or
  sampled as the request asked); the others are sampled at `--vote-temperature` (0.6), with top-p 0.95 and
  top-k 20 unless the request narrows its own, each from a seed of its own. Entail adapters come along: each
  fork's copy reads the prompt and the reasoning as the reply's did.
- **The cost** is about one answer's steps, not K replies: the answers step together, and a batch step reads
  each weight once for up to 8 rows. Each fork holds a copy of the prefix's KV cache while it runs (32 KiB a
  token on Qwen 3.5 4B at FP16), and a reply that reaches its fork waits there until the batch has rows for
  all K answers; meanwhile no new request is admitted. When the device cannot hold the copies, kept
  sequences are let go first, then the vote runs with fewer answers, or none.
- **Choosing.** Answers are free text, so each is keyed by what it commits to: the last `\boxed{}`, else the
  last line that gives an answer (`Answer: 12`, `**Final answer:** B`, `The answer is 12.`), else its last line
  with a letter or digit. A number there decides (the last, read as `entail bench` reads one: thousands
  separators dropped, `12.0` is 12), so "42", "The total is 42 apples." and `\boxed{42}` agree; otherwise the
  line itself, in lower case, emphasis and trailing punctuation removed ("B", "**B**." and "b" agree). An answer
  cut at the token limit abstains. The largest group of two or more wins, a tie going to the group that holds
  answer 0, and the group's answer 0 or its first is returned. When no two agree, answer 0 is returned: a vote
  never does worse than the reply alone where nothing agrees. Long free text rarely agrees word for word, so
  there the vote mostly returns answer 0; it pays on answers that end in a short result.
- **Streaming.** The reasoning streams as it comes. The answer cannot go before the vote is in, so after the
  reasoning a client sees nothing for the answers' time, then the chosen answer whole, in one or a few
  `content` deltas (`response.output_text.delta` on Responses), then the finish and usage as usual.
- **Usage** counts every sampled token: the reasoning, answer 0 and every other answer. It carries the vote
  as an extension, in `usage.vote` (chat, and the usage chunk with `stream_options.include_usage`) and in the
  Responses `usage`: `answers`, `agreed` (low agreement is itself a signal: the model was unsure), `abstained`,
  `chosen` (0 is the reply's own), `key` (what they agreed on, as compared), `answer_tokens` (the other answers'
  tokens) and `note`. The log says the same: `vote: reasoning closed after 812 tokens; 5 answers from it`, then
  `vote: 4 of 5 answers agree on "#42"; answer 0 returned, 96 tokens for the other answers`.
- **Not run** (one answer, and `usage.vote` says why in `note`, with `answers: 1`): a reply that does not
  reason or chooses not to; tools on offer (an answer may be a call, and calls are not voted on, so an agent's
  turns are answered once); structured output; a forced call (`tool_choice`); `logprobs`; a template whose
  thinking close is not one token; no tokens left for an answer; and a model the server does not batch
  (`--no-batch`, the CPU, models run by visits, which carry their state in slots that are not forked).
- `amql-cli entail bench` runs in-process, without the server; `scripts/vote/vote_bench.py` sends the cases it
  writes (`--write-cases`) to the server with and without `"vote"` and scores them as it does.

### Effort escalation

A model that answers at a low reasoning effort sometimes answers wrongly where, reasoning at length, it does
not: Qwen4-35B-A3B answers 26 of the expert suite's weak cases at `off` and 34 of 40 at `high`. A chat
completion or a response may ask for a reply that looks unreliable to be generated again at a higher effort,
and get the second reply with a note of why:

```json
{"reasoning_effort": "low", "amql": {"escalate": {"to": "high", "on": ["unfinished", "looped", "unconfident"], "entropy": 1.5}}}
```

or simply `"amql": {"escalate": "high"}` for all three signals at their defaults. The effort is handed to the
chat template as `reasoning_effort`, in place of the request's own, and the second reply thinks as that effort
says, also where the request turned thinking off (`enable_thinking: false`). So any model whose template reads
an effort or a thinking switch can escalate. An effort the template refuses is a 400 before anything is
generated. The signals are model-agnostic:

- **unfinished**: the reply ended on the token limit (or any reason other than a stop or a closed call);
- **looped**: the loop guard stopped it (see below);
- **unconfident**: the mean entropy of its tokens was above `entropy` (1.5 nats by default). Top-1 logprobs
  are read for this whether or not the client asked for them (it sees them only if it did), which costs about a
  tenth of the reply's speed; leave the signal out of `on` to save it. It is not read beside a `vote`, which
  does not run with logprobs.

A reply with tool calls is never escalated (a call is an act, not an answer), nor structured output, which does
not reason. The first reply also stands when the higher effort renders the same prompt, or cannot be run. The reply that comes back is the second one's, with both replies' usage,
and the completion carries an extension:

```json
"amql": {"escalated": {"from": "low", "to": "high", "because": "unfinished (length)"}}
```

**With streaming, the first reply goes out as it comes, and the correction follows it**: a stream cannot
take back what it has sent, and a reply that turns back and reasons again reads the way a person would. In
`/v1/chat/completions` the first reply's deltas stream as usual; when a signal fires at its end, a marker
chunk goes out — a chunk whose only content is the `amql.escalated` object above, with an empty delta —
then a line of content (`"say"`, by default "\n\n... I need to think harder about this.\n\n"; `false` for
nothing), then the higher effort's reasoning and answer as further deltas of the same choice, and the finish
and usage chunks carry the note and both replies' tokens. A client that knows the extension hides what came
before the marker and shows what follows; one that does not sees the first reply and then its correction. In
`/v1/responses` the same happens in that API's terms: the `say` line ends the first reply, whose items close as
they would have, a `response.escalated` event carries the note, the correction streams as new items (their
`output_index` going on from the first reply's), and the `response.completed` (or `response.incomplete`)
response object holds the correction's items alone, with the note under `amql`.

What escalation does **not** catch is a model that is wrong with confidence: measured on the expert suite's
routes cases, the wrong reply's mean token log-probability is −0.36 (perplexity 1.4), no different from a
right one's, so `unconfident` stays silent and the wrong reply stands. Two things in this server do catch
that class: `"vote": K` (above), which sees the plan swing between samples, and the grounding guard
(`docs/grounding-guard.md`), whose detections of restated records absent from the conversation are the
signal an escalation would want — carrying them into the reply is the remaining piece.

### The loop guard

A small model can fall into repeating itself: the same line of a file, again and again, until the token limit,
which at a long agent context (47k tokens, ~140 tok/s) is minutes of nothing visible, since text inside an
open call is only sent once the call closes. The server watches each reply's own tail: once one stretch (up to
256 tokens) has repeated back to back at least 4 times and 192 tokens in all, a reply outside thinking ends
there (`length` / `incomplete`; an open call comes back as text and is never run), and thinking is closed
instead so the answer can follow. Only the reply is read, never the prompt, so copying a path or command from
the conversation is never taken for a loop (what broke `no-copy`); lines that vary, even by one token, are not a
loop either. A counting loop is the exception: lines that differ only in a number or a hash (the model writing
`L2196:c74105│ //`, `L2197:c74105│ //`, … for 32,000 tokens) are a loop once that has held for 16 rounds and
512 tokens, far longer than a numbered list. A reply returned whole (not streamed) that the guard stopped comes back as its
first round, finished (`stop` / `completed`), since it said what it had to say once and a client that sees
`length` asks for more. The log says when it acts. Hydra's request that looped on one `this.Controls.Add(...)`
line for 32,000 tokens now ends after 424, in 4.7 s. `--no-loop-guard` turns it off; structured output is exempt
(its grammar bounds it).

### A call begun inside the reasoning

A model thinking at length can write its call, whole, without ever closing its reasoning: a 35,000-character
`create_file` that is reasoning text, not a call, in a reply that then says nothing. With tools offered and the
reasoning open, the token that would complete a call's opening markup is not taken: the reasoning is closed
there instead, and the model, now outside it, writes the call. The markup and the reasoning marks are the
model's own, read from its template. It applies only where the call was lost anyway.

### Contrastive context decoding

A small model often answers from memory against what it was shown: given a file called `RecurrenceRule.cs` it
writes another name, given a document it states a figure from training. Contrastive context decoding (off by
default) runs the reply twice in step, once on the prompt and once on the prompt without its context, and
sharpens the difference:

    logits = (1 + a) * with - a * without      over the tokens plausible with the context

A token the context makes likelier than the model would say anyway is boosted; one it would have said without
the context is damped. Only tokens whose probability with the context is at least a fraction (default 0.1) of
the top token's can be chosen, so the subtraction never promotes a token that is unlikely in its own right.
No training, and nothing about a model: what the context is, the request says.

- **What the context is:** `"context_contrast"` in the request: `true` (the server's settings), a strength
  (`0.5`), `false` or `0` (off, over a server default), or an object: `{"alpha": 0.5, "messages": ["tool", 3, -1],
  "mode": "blank", "plausibility": 0.1, "thinking": false}`. `messages` names roles (`tool`, `user`, `system`,
  `assistant`) and indices into the request's messages (negative from the end), so a client marks the documents
  it retrieved by where it put them. `blank` (the default) keeps each such message and empties it, so a call
  still has its result and the template renders the same turns; `drop` leaves it out (if the template refuses
  that, it is blanked instead). The second prompt is the same conversation rendered by the same template with the
  same tools, thinking switch and started reply. `--contrast A` turns it on for every chat request,
  `--contrast-messages tool,0` sets what the context is (default: every tool result), `--contrast-mode` and
  `--contrast-plausibility` the rest. A strength of 0.5 is a start; 1 is strong.
- **Where it acts:** the two logits are combined first, and everything after reads the combined row as it would
  the model's: the n-gram and copy priors, Entail adapters, the sampler, and the grammar of a tool call or a
  structured reply, which still decides what may be written. Where the grammar allows no token the contrast
  left plausible, that token is chosen from the model's own logits (the log counts these). Forced text (a
  required call's opening, a closing think tag) is written as it is.
- **Not a call's opening or structure:** whether to make a call, and how it is written (the tool's name, the
  parameter names, the markup), are decisions about acting, not about what the context says, so those steps
  are taken on the model's own logits and only free text and the values inside a call's arguments are
  contrasted. Whether a call opens is not known before the token is chosen, so where the model's own first
  choice would begin a call's opening, or the opening is under way, that step is not contrasted; inside a call,
  a step is contrasted only while the call is in a value and the model's own first choice keeps it there (the
  token that closes a value is the model's). In a call written as one object, only string values count as
  values here; numbers and booleans are the model's own.
- **Only the answer**, by default: the reasoning is the model's own working, and contrasting it costs a row for
  every thinking token. The second sequence does not step while the reply thinks; when the answer begins, the
  thinking is read into it in one prefill. `--contrast-thinking` (`"thinking": true`) contrasts the thinking too.
- **Cost:** the second sequence is another row of the [batch](#concurrency) (a contrasted reply counts as two of
  the 8), stepping in the same pass: on the 0.8B two rows cost about 1.3x one. Its prompt is prefilled with
  prefix reuse like any other (an agent's next call finds the last call's state without its context, kept as
  any finished sequence is, in the same GPU budget), so after the first call of a conversation it costs what
  the conversation added. Each step also combines the two rows over the vocabulary on the CPU. A contrasted
  answer **does not speculate**: drafts are verified on one sequence, so it gives up the 1.4-1.65x of
  speculative decoding; the reply's thinking, which is not contrasted, still speculates while it runs alone,
  and the speculative step ends where the answer begins. The log says so. Expect a lone contrasted answer at
  roughly half to three quarters of its plain speed on a model with a drafter.
- **Runs plain, and says why** in the log, when nothing is left to take out (no message matches, or the prompt
  comes out the same), the prompt has images, requests are not batched (`--no-batch`, the CPU, or an engine
  that runs one sequence at a time, as looped depth does), or the second sequence cannot be set up (no memory
  for it).
- **Where it can hurt:** it pushes the reply towards what the context changes and away from what the model knows
  regardless. A right answer the context does not mention (a language keyword, a library's usual API, the
  wording of a reply) is damped as "memory"; at a high strength the reply can lean on the context's words where
  its own were better, or repeat the context where it should answer. Keep the context to what the reply is to
  follow (tool results, retrieved documents), not the user's question or the system prompt.
- **The log:** `contrast: a=0.5 against the prompt with 3 messages blanked, 18234 -> 12001 tokens (11800
  reused); the answer only; speculation while it thinks, none in the answer (two sequences)` when a reply starts, and
  `contrast: 212 of 260 tokens contrasted, the top token changed at 9` when it ends. Both counts are of the
  reply's tokens (the step that ends it is not one), and the line adds how many steps were left to the model's
  own logits because they open or shape a call.

`amql-cli distil copy --contrast A` measures the effect without the server: it scores replies that must repeat
names from the prompt under the contrast, against the prompt with those names taken out (see
[Checking that an edit still copies](distillation.md#checking-that-an-edit-still-copies)).

### Structured output

`response_format` (chat: `{"type":"json_schema","json_schema":{"name","schema","strict"}}` or
`{"type":"json_object"}`) and `text.format` (Responses: `{"type":"json_schema","name","schema","strict"}` or
`{"type":"json_object"}`) hold the reply to JSON by constrained decoding: at every token only those that keep the
reply a value the schema allows can be drawn (the request's own temperature, top-p and top-k over just those),
and the reply can end only where the value is complete. So the reply always parses and follows the schema,
whatever the model would have written; a token limit can still cut a long one short (`length` / `incomplete`).

- **The schema subset enforced:** `type` and type lists (`["string","null"]`), `properties` in their declared order
  (an optional one may be left out, a required one may not), `required`, no undeclared properties, `items`,
  `enum`, `const`, `maxLength`, `anyOf`/`oneOf` (merged), and `$ref` into the schema's own `$defs`/`definitions`.
  Other keywords (`pattern`, `minimum`, `minItems` …) are not enforced; a remote `$ref` is a 400. `json_object`
  takes any object.
- **Bounded:** whitespace between tokens is limited (24 characters in a row) and a string without `maxLength` to
  8,000 characters, so a reply cannot spin forever on either.
- **The model is told:** the schema is appended to the system message ("Respond with a single JSON value … that
  follows this JSON Schema"), so a small model knows what it is writing; the constraint only decides what it may
  write. A structured reply has no thinking block and no tool calls.
- **Cost:** the 256 likeliest tokens are checked against the grammar each step, the whole vocabulary only when
  none fits; works in batches too. Hydra's 7,000-token transcript assessment comes back in 0.8 s.

### Tools (function calling)

Where the [template](#chat-templates) writes tools, calls and results, requests may carry `tools`: chat's `{"type":"function","function":{name, description, parameters}}`, rendered exactly as the
client sent them, or the Responses API's flat `{"type":"function", name, description, parameters}`.

- **Calls** in the reply become `tool_calls` (chat, `finish_reason: "tool_calls"`) or `function_call` output
  items (Responses), each with a `call_…` id and its arguments as a JSON object string. A parameter is read as
  the type its schema gives it — integer, number, boolean, object or array — and a value that does not read as
  that type stays a string for the client to report. Text the model writes after its last call is dropped, as
  the template asks; a call that never closed (the token limit cut it off) is returned as content, never as a
  call. In a stream, each call is sent whole once it closes.
- **History**: assistant messages with `tool_calls` and `tool` messages (chat), or `function_call` and
  `function_call_output` items (Responses), are rendered as the template renders them.
- **`tool_choice`**: `auto` (default); `none` leaves the tools out of the prompt; `required` writes
  a call's opening for the model, and a named function writes the whole opening of its call, so the
  model can only continue a call — after its thinking block when it thinks. A function the request does not
  offer is a 400.
- **`parallel_tool_calls: false`** keeps the first call, and stops generating once it closes.
- **`previous_response_id`**: responses are kept in memory (the newest 512, unless `"store": false`), so a
  request can continue one without resending it; the earlier response's `instructions` are not carried over, as
  in OpenAI's API. An unknown id is a 404 `previous_response_not_found`.

### Images

A chat model whose container carries a vision tower this build runs (Gemma 4's) reads images: `images` is true
in `/v1/models`. Chat's `{"type":"image_url","image_url":{"url":"data:image/png;base64,…","detail":"auto"}}` and the
Responses API's `{"type":"input_image","image_url":"data:…"}` go in user messages and tool results. PNG and JPEG are
read, and only `data:` URLs: the server fetches nothing on a client's behalf. A request may be 256 MB.
See [gemma-4.md](gemma-4.md#images).

### Entail adapters

`--adapter [id=]<dir>[,<dir>…]` runs [Entail](entail.md) adapters beside a chat model (`id=` picks one model; a
bare list goes to every chat model). Each rules on the next token as the reply is generated — the model's
weights are never changed — so a program such as `stop-circling` (close the thinking block once the model
repeats itself, see [entail-reasoning.md](entail-reasoning.md)) works through the API as it does in
`amql-cli entail bench`. While an adapter is speaking, `logprobs` still describe the model's own distribution. Not every program suits an agent: `no-copy`, which rules out the
token that would continue a run already written three times, broke Hydra's tool calls. The working directory
`D:\Temp\ModelTest` appeared three times in the conversation, so it ruled out `Test` and the model listed
`D:\Temp\Model`; replayed without it, the same request gives the right path. Serve agents with `stop-circling`
alone, which acts only inside the thinking block.

A container may carry its own adapters (`amql-cli attach <container> --adapter <dir>,…`, in `adapters/`). A
model given no adapters, by `--model` or by a `--config` entry with no `"adapters"`, runs those, in the order the
container lists them; `"adapters": []` runs none, and a name in `"adapters"` that is no folder is one of the
container's own (`"adapters": ["stop-circling"]`). Adapters read an image's tokens as tokens they do not know, so
images and adapters run together.

```bash
dotnet bin/win-x64/Release/amql-server.dll --model qwen=<qwen3.5-0.8b container> --think \
    --adapter qwen=<adapters>/stop-circling
```

### Adapters at run time

A model's Entail adapters and its LoRA adapters can be added, replaced and taken away while it serves, without
unloading it, so what it knows can be adjusted as it is learned. The routes are managed as the model routes are
(the API key when one is set, else callers on this machine only); the model is loaded first if it is not.

| Route | Body | Answer |
|---|---|---|
| `GET /v1/models/{id}/adapters` | — | `entail` and `lora` (name, path, a LoRA's weight, `sha256`, `revision`), the model's `fingerprint`; `inactive`, those it has and does not run ([below](#switching-an-adapter-off-and-on)); `entail_fixed` / `lora_fixed` say why a kind cannot change while it serves (null when it can) |
| `PUT /v1/models/{id}/adapters/{name}` | a zip of the adapter's folder (`Content-Type: application/zip`, `?kind=` and `?weight=` in the query), or JSON `{"path"}` (a folder on the server's host) or `{"store"}` (a folder of the model store), with `"kind"` and `"weight"`; `?when=idle&within_s=N` to change between replies | the list, with `changed` (kind, name, `added` or `replaced`, and for a LoRA how the weights were put in place); 201 added, 200 replaced; 409 `model_busy` when `when=idle` could not catch an idle window in time |
| `DELETE /v1/models/{id}/adapters/{name}` | `?kind=` when both kinds have that name; `?when=idle&within_s=N` to change between replies | the list, with `changed`; 404 when there is none; 409 `model_busy` as for PUT |
| `PUT /v1/models/{id}/adapters/{name}/enabled` | `{"enabled": false}` or `true`; `?kind=`, `?when=`, `?peers=` as above | the list, with `changed` (`switched_off`, `added`); [switches it off or on](#switching-an-adapter-off-and-on) |

`kind` is `entail` or `lora`; left out, a folder with `adapter_config.json` and `adapter_model.safetensors` is a
LoRA and any other an Entail adapter. A name means one adapter: putting a LoRA under the name of an Entail adapter
takes that one away, and the other way round. A zip is kept [in the model's container](#where-added-adapters-are-kept),
a folder per upload, so the adapter it replaces is never overwritten under a reply still running it; uploads the
model no longer runs are deleted. A folder named by `path` or `store` must be called
as the adapter is, since its folder's name is all a later load has to go by.

#### Switching an adapter off and on

`PUT /v1/models/{id}/adapters/{name}/enabled` with `{"enabled": false}` stops the model running an adapter as `DELETE` does,
and keeps it: its files stay where they are, with a LoRA's weight, and `true` runs it again as it was (an Entail adapter
goes last in the order). It is remembered with the model's other adapters, so a restart runs what ran before. Asking for
what is already so changes nothing.

`inactive` in the list is every adapter the model has and does not run: `name`, `kind`, `path`, `weight` (a LoRA's) and
`origin`:

| `origin` | What | `DELETE` |
|---|---|---|
| `added` | sent to the server and switched off, or left in the container's folder for the model with nothing running it | deletes it |
| `built_in` | one the container carries which the model was not given | 409 `adapter_built_in` |
| `path` | a folder elsewhere on the host, switched off | forgets it, leaves the folder |

Adding an adapter replaces one of its name that is off. On the [peers](#adapters-on-every-peer), off takes the adapter
away and on sends it again. A dynamic adapter's versions are switched with [their own routes](#dynamic-adapters).

```bash
curl -X PUT localhost:8000/v1/models/qwen/adapters/facts/enabled -d '{"enabled": false}'
```

#### Expert hints

A request to a mixture-of-experts model may say what its reply will need, `"amql": {"experts": {"mathematics": 1}}`, and the
router leans to the experts that serve it. It needs an expert map in the model's container, and is ignored without one. See
[expert hints](expert-hints.md).

#### Expert limits

`"amql": {"expert_count": 4}` runs at most 4 experts a token in each layer of a mixture-of-experts model, in place of the
count it was trained with; -1 runs every one. `"expert_coverage": 0.9` keeps the strongest of them that hold nine tenths of
their weight. Also model settings, and the flags `--expert-count` and `--expert-coverage`. See [expert limits](expert-limits.md).

#### Adapters chosen per request

A chat request (`/v1/chat/completions`, `/v1/responses`, the realtime routes) may name the adapters it runs in its
`amql` object. A request that names none runs what every request runs: the model's switched-on adapters, the
[Entail router's](entail-self-train.md#serving-the-router) choice and its prompt's [dynamic adapter](#dynamic-adapters).

```json
{"model": "qwen", "messages": [...], "amql": {"lora": "facts", "entail": ["calculator", "calendar"], "keep_defaults": true}}
```

| Field | What |
|---|---|
| `lora` | One LoRA the reply runs on the device beside the weights, for this request alone. |
| `entail` | The Entail adapters the reply runs, in the model's order and then in the order named. `[]` runs none. The router is not asked. |
| `keep_defaults` | With `entail`: `true` runs what the request would run anyway (all the switched-on ones, or the router's choice) and adds the named ones after them. `false` (the default) runs only those named. |

A name may be one the model runs, or one it has and does not run (`inactive` in the [list](#switching-an-adapter-off-and-on)).
An inactive one is loaded the first time a request names it and kept for the next requests that name it, at most 8
LoRAs and 16 Entail adapters. It never runs for a request that does not name it. When one is kept no longer, because
the cap is passed or a new upload of its name replaces it, it is freed once no reply runs it.

A LoRA switched on is merged into the weights and runs for every request. Naming it is accepted and changes nothing.
A sequence runs one LoRA beside the weights, so a request that names an inactive LoRA does not run its prompt's
dynamic adapter, and its prompt is read in full. Such a LoRA must sit on the FFN down-projections, as the trainer's do
(`LoraSites`). It needs the batch scheduler on the GPU, and a model run by visit (a loop adapter) or split over nodes
is refused. A request that names adapters is served on the node it reached, never handed to a [free peer](#replies-on-a-free-server).

A named LoRA does not run with a loop adapter's further passes (`"loop"` over 1 is 400), and a reply that runs one is not
[contrasted](#contrastive-context-decoding). `"entail"` needs the batch scheduler too: a model served one request at a time runs every Entail
adapter it was loaded with. To run the defaults, leave `entail` out: `[]` runs none.

An unknown name is 400 `adapter_not_found`, with the names the model has; one that cannot run this way is 400
`adapter_unavailable`, with why. The reply's `X-Amql-Adapters` header says what was named, as it ran, e.g.
`lora=facts; entail=calculator,calendar +defaults`.

#### Where added adapters are kept

In the container, all under `adapters/`:

| Path | What |
|---|---|
| `adapters/{name}/` | the built-in adapters: `index.json` lists them and every model of the container runs them |
| `adapters/models/{id}/{name}@{time}/` | the adapters added to model `{id}` over these routes |
| `adapters/models/{id}/active.json` | which of them, and of the built-in ones, that model runs, in order, with each LoRA's weight, and which are switched off |
| `adapters/models/{id}/dynamic-adapters/` | its [dynamic adapters](#dynamic-adapters) |

So a model started from the container under the same id runs what it ran before, on this machine or another, with
no state file. Settings that name `adapters` or `loras` (a flag, `--config`, `--state`, a `PUT`) win over
`active.json`, and it is passed over when the container now holds another model. An adapter run from a folder outside
the container (`path`) is not recorded there. The versions of a container (`name@2`) share the one folder, in
`name`, so an update keeps the adapters. An operation that writes a container of other weights (quantise, prune,
fold, bake) does not copy them. A container that cannot be written to refuses an upload with 409
`container_not_writable`. Adapters earlier versions kept in the model store's `.adapters/{id}/` go on running from
there until they are replaced.

Each entry carries `sha256`, the identity of the adapter's files as loaded, and `revision`, the parsed content of
the folder's `revision.json` (null when it is absent or not valid JSON; a bad file never fails the list). The hash
is SHA-256 (lowercase hex) over the folder's files sorted ordinal by relative path (`/` separators), each
contributing its UTF-8 path, a single `0` byte, its length as 8-byte little endian, then its bytes; the root
`revision.json` is left out (it is metadata a client keeps beside the adapter, not what the model runs). It is
computed once when the adapter is loaded, not on every list call. Files AMQL does not know (`revision.json`,
notes) are kept through a zip upload, PEFT conversion, a restart and a container update.

```bash
curl -X PUT localhost:8000/v1/models/qwen/adapters/facts?weight=0.5 \
     -H 'Content-Type: application/zip' --data-binary @facts.zip
curl -X PUT localhost:8000/v1/models/qwen/adapters/stop-circling -d '{"path": "D:/adapters/stop-circling"}'
curl -X DELETE localhost:8000/v1/models/qwen/adapters/facts
```

**Entail adapters** are read and put in the model's live set; every reply admitted after that runs the new set,
and replies already running keep the set they began with (a vote's answers keep their reply's). An adapter taken
out is freed when the last reply running it ends. This needs the batch scheduler: a model served a request at a
time (`--no-batch`, no CUDA device) has its adapters fixed at load and answers 409 `adapters_fixed`.

**LoRA adapters** are `amql-lora-v1` folders, as `amql-cli lora-train` (also `--over` LoRAs already served, see
[entail-strategies.md](entail-strategies.md#training-without-autograd)) and `save-lora` write them: for each target,
its `object_id`, `tensor_name`, `shape`, `rank`, `scale` and the `lora_A` (rank × cols) / `lora_B` (rows × rank)
pair. The model's weights are rebuilt as the stored ones plus the sum of every LoRA's `weight · scale · B · A` (a
weight patch over the container, which is never rewritten) and put in place between two steps, as a container
update's weights are ([Updating a container in place](#updating-a-container-in-place-even-while-it-is-served)):
staged beside the old weights when the device has room, else built over them. Requests in flight go on with the
new weights from their next token; kept prompt states are dropped. Taking a LoRA out rebuilds without it, so the
stored weights come back exactly, not by subtraction. A weight stored as BF16 keeps BF16 on the device with the update added and rounded, as a PEFT merge in
BF16 does, so the device's weight layout never changes; a LoRA on a weight the device would then have to hold
differently is refused with 409 `adapters_fixed` (load the model with it instead). Each updated tensor's delta is held in f32 on the host while
the LoRA is in (rows × cols × 4 bytes). A container update keeps the LoRAs over the new weights. LoRAs need the
batch scheduler. A model spread across a cluster's nodes takes them too, at load and while it serves: every node's
shard changes with them ([Clusters](#clusters), "Adapters").

**Only the buffers a LoRA change touches.** A LoRA added, replaced, reweighted or taken away over the same
container does not rebuild the model: only the device buffers holding a tensor whose patched values change (an
entry added or taken away, or a delta that differs bit for bit) are rebuilt, and the rest are not touched. While the
engine is built, every weight matrix goes through one of three builders (a matrix, a row-stacked set such as q/k/v
or a gated FFN's gate and up, an expert stack), and each call is recorded: the tensors the loader was asked for inside
it, the buffers it allocated, and the call itself. A change builds the calls that read a changed tensor again, with
the new patch and the same code, into device memory of their own (the old weights go on serving meanwhile), checks
that every rebuilt buffer has the size and form of the one it replaces, and then copies them over device to device
in one device turn. So each buffer holds exactly what a full rebuild with the new patch would hold, and taking a
LoRA out gives back the stored bits. The answer's `weights` says `"mode": "patched"`, with `buffers` and `bytes`
written, the `tensors` that changed, and `held_ms` (the device turn: the copies alone); a LoRA on a shared expert's
2,048 × 512 BF16 down-projection writes one 2 MiB buffer. The new fingerprint is published inside that turn, kept
prompt states and the prefix store are dropped, and the vision tower is refreshed, exactly as after a full swap.
When a changed tensor was also read outside those builders (as a norm, vector, n-gram or vocabulary table), or a
rebuilt buffer would change size or form, or the device has no room even for the changed buffers, the change takes
the full path (staged, else overwritten) and says why in `not_patched`. A container update always takes the full
path. Should a copy fail inside the device turn, the engine holds a mix of old and new buffers and the model must be
loaded again, as after a failed overwrite; everything that can fail (reading, building, allocating) happens before
the turn, with the old weights still serving.

On a distributed model each node does this for its own shard (a shard's buffers hold its slices; the same scopes are
recorded, the rebuild reads the new patch through the node's slices), and a node that cannot place the change with
certainty stages its whole shard beside its serving weights instead; `mode` is `patched` when every node patched, else
`staged`, with `buffers` and `bytes` summed over the nodes and `not_patched` naming each node that staged and why. The
copies on every node happen in the coordinator's device turn, between two passes: the coordinator's first, then each
worker's before any later operation, and the turn ends when every node has answered.

**LoRAs on a 4-bit container.** A weight stored as NVFP4 or MXFP4 is held on the device as stored, and with a delta
added it could only be held another way (the layout changes), so a LoRA on one cannot go in while the model serves;
re-rounding the merged weight to 4 bits is not done, as it would lose the update (a stored value is already on the
4-bit grid, and a delta smaller than half a step there rounds straight back to it). A container quantised by
`quantise` keeps what it does not round as stored: in a routed-expert model the shared experts stay BF16, and
`lora-train --layers` trains a LoRA on a layer's shared-expert down-projection, which goes in and out while the model
serves as on any BF16 weight. Not with `--gpu-format nvfp4|mxfp4`, which rounds BF16 projections at load: the
patched shared expert would be rounded too.

**Hugging Face PEFT LoRAs** (`adapter_config.json` with `"peft_type": "LORA"` and `adapter_model.safetensors`)
are converted to `amql-lora-v1` for the model's weights before they are added: a zip upload in its own folder, a
folder named by `path` or `store` into a new folder [in the container](#where-added-adapters-are-kept) (the source is
left as it was). Each module's weight name
(`model.layers.3.self_attn.q_proj.weight`) is matched to the stored tensor whose name is its longest dotted suffix
(`3.self_attn.q_proj.weight`) at B's rows × A's columns; a module that matches none, or several objects equally,
is refused with 400 `invalid_adapter` rather than guessed. The scale is PEFT's: `lora_alpha / r`, or
`lora_alpha / √r` with `use_rslora`, with `rank_pattern` and `alpha_pattern`. DoRA, embedding and convolution
LoRAs, `fan_in_fan_out`, and `modules_to_save` or bias tensors are refused; so is a module whose stored weight is
fused or transposed. `amql-cli peft-lora <peft-dir> <container> --out <dir>` does the same conversion offline.

A change is recorded in the model's settings and its state file: its `adapters` become the exact list it runs
(`"adapters_exact": true`, so `--adapter`'s are not added again) and its LoRAs `"loras"` (paths, or
`{"path", "weight"}`), so loading it again, or a restart, runs the same adapters. A `--config` entry or
`PUT /v1/models/{id}` can give `"loras"` itself; they are added to the weights as the model loads.

**A change between replies (`when=idle`).** By default a PUT or DELETE applies at once, between two steps, and
requests in flight go on with the new weights from their next token. With `?when=idle` the change waits until no
reply is in flight for the model: new requests are held meanwhile (the same hold a container update uses, so they
wait rather than race in), the change runs once the model is idle, then they are released — so a reply never
straddles the change. `within_s` bounds the wait (30 seconds by default, at most 300); if the model is not idle in
time the route answers 409 `model_busy` and nothing is changed (the adapters and the fingerprint stay as they
were). `when` with any value other than `idle` is 400. It applies to both adapter kinds. Absent `when`, the route
behaves exactly as before.

### Adapters on every peer

`--peers URL,…` (also `AMQL_PEERS`, `"peers": [...]` at the top of `--config`, or set at run time with
`PUT /amql/peers`, see [Peers](#peers)) names the other servers of a cluster. A successful `PUT` or `DELETE /v1/models/{id}/adapters/{name}` on a server with peers is repeated on
every model of every peer whose `container` equals this model's — the container identity the fingerprint
rests on, reported by `GET /v1/models/{id}` and each entry of `GET /v1/models` (an unloaded model's is read
from its path; null when that cannot be read). Two models serve the same container exactly when these are
equal and not `none/none`. The PUT sends the adapter's folder as a zip (the upload form the route takes), with the same name, kind, weight and `when`/`within_s`; the DELETE is the
same call on the peer. Every call goes with `?peers=none`, so a peer does not propagate again, under this
server's API key (the cluster shares one, as `/amql/update` assumes). Peers are contacted in parallel, each
with a timeout of 120 s plus `within_s`, and one line per peer is logged.

The answer gains `peers: [{address, model, state, fingerprint?, detail?}]`, one entry per peer model:
`changed` (the peer's fingerprint after the change equals this model's new one — the same container and the
same adapters give the same fingerprint), `unchanged` (the peer already ran this exact adapter, or runs none
of that name; a DELETE's 404 `adapter_not_found` there is the wanted state), `failed` (the call was refused,
or the fingerprints differ — `detail` says which), `unreachable` (no answer in time), `no_model` (the peer
serves no model of this container). The local change is not undone when a peer fails: the caller sees it in
`peers` and the HTTP status stays what it was. `?peers=none` on the request changes only this server (the
answer then has no `peers` field); a server with no peers behaves exactly as before.

`POST /v1/models/{id}/adapters/sync` (managed as the adapter routes) makes every peer model of the same
container carry exactly this model's adapters: Entail in this order, LoRAs at these weights — it adds what is
missing, removes what is extra, and replaces one whose `sha256` differs. It answers `{model, fingerprint,
peers}` with the same list (`[]` with no peers). This is how a peer that was down, or restarted without its
adapters, catches up. It runs only on request, never at load, so a restarted head does not wipe its peers.
Adapters given at load (`adapters`, `loras`) are not propagated: only changes through the routes and sync.
The peer list is also the default `nodes` of `POST /amql/update` ([Updating a running cluster](cluster-update.md)).

### Peers

The peers are one list that every feature above reads (adapter repeat and sync, dynamic adapters,
[conversations on every peer](#conversations-on-every-peer),
[micromodels on every peer](micromodels.md#on-every-peer), the default
`nodes` of `POST /amql/update`). It comes from the start settings — `--peers`, else `AMQL_PEERS`, else `"peers"` at
the top of `--config` — or from a list set at run time and saved in the state file, which wins whenever there is one
(an empty one included: no peers). A change is seen by the next repeat without a restart; a repeat already under way
keeps the list it started with. The routes are management routes (the API key; with none set, a caller on this
machine). A peer's key is never part of the list: peers are called under this server's own API key, as above.

| Route | |
|---|---|
| `GET /amql/peers` | the list as the server holds it, each peer probed (`?probe=false` skips that) |
| `PUT /amql/peers` | `{"peers": ["http://10.0.0.3:8010", …]}` replaces the list and saves it in the state file; answers as GET |
| `DELETE /amql/peers` | forgets the saved list: the start settings' list applies again; answers as GET |

```jsonc
// GET /amql/peers
{
  "peers": [
    { "url": "http://10.0.0.3:8010", "source": "state", "reachable": true, "build": "1.0.0+0c53da4",
      "models": ["qwen4"], "error": null },
    { "url": "http://10.0.0.4:8010", "source": "state", "reachable": false, "build": null, "models": null,
      "error": "no answer within 4 s" }
  ],
  "source": "state",                                       // state, flag, env, config, or none
  "start": { "peers": ["http://10.0.0.9:8010"], "source": "flag" },   // what DELETE returns to
  "can_change": true, "reason": null, "max": 64,
  "self": { "build": "1.0.0+0c53da4", "urls": ["http://0.0.0.0:8010"] }
}
```

Each peer is probed with `GET {url}/health` (no key sent: that route needs none), all at once, 4 s each:
`reachable`, its `build` and `models`, or the `error`. With `?probe=false` those fields are left out.

`PUT` takes absolute `http`/`https` base URLs (a trailing `/` is dropped) with no user or password, query or
fragment, no duplicates (compared without case), at most 64, none of them this server (the host and port the
request was made to, or one it listens on; a wildcard listener counts as `localhost`, `127.0.0.1` and `[::1]`).
Anything else is 400 (`invalid_peer`, `duplicate_peer`, `peer_is_self`, `too_many_peers`) naming the entry, and
nothing changes. A server started without `--state` answers 409 `peers_not_persisted`: a list set there would be
lost at the next restart without anyone noticing, so its peers change only through its start settings (GET says so
in `can_change` and `reason`). A state file that cannot be written is 500 `state_not_written`, and the list stays
as it was. Each change is logged (`peers: set to …`).

AMQL Studio shows the list on the Server page and on a remote server's page (the Peers card; the terminal view's
Server page has a Peers tab): what the server answers, each peer's reachability and build; Add and Remove edit
the list, Save sends it with `PUT` and reads it back, Use start settings sends `DELETE`. Nothing is kept on the
computer running Studio. This list is not the Clusters card's list of other servers: those are cluster node
endpoints (`host:7100`, `--cluster-listen`) a model can be run across, kept in Studio's own settings.

### Dynamic adapters

A model can learn the long prompt prefixes its clients send again and again (a system prompt with the same tools)
and serve them shorter: a small LoRA for that prefix, baked offline from replies the server recorded, runs beside
the weights for those requests alone, and the prompt carries the baked tools' names and one-line descriptions
instead of their full schemas. The design is [dynamic-prefix-learning-adapters.md](dynamic-prefix-learning-adapters.md).
It is off by default, and the adapters people maintain (`adapters`, `loras`, the routes above, a container's
`adapters/`) are not touched by it: they stay where they are and behave as before.

| Setting | Default | Meaning |
|---|---|---|
| `--dynamic-adapters off\|record\|on\|auto` | `off` | `record` keeps candidates; `on` also serves active versions; `auto` also bakes a prefix by itself (below). Per model: `"dynamic_adapters"` in its settings (as `thinking_budget`), which wins over the flag |
| `--dynamic-adapters-dir DIR` | in the container | each model's store is `DIR/{id}` |
| `--dynamic-candidates memory\|disk` | `memory` | where candidates and the prompts they came with are kept: in memory only, for limited times, or on disk ([What is kept, and where](#what-is-kept-and-where)). Per model: `"dynamic_candidates"` |
| `--dynamic-collect-after N` | 20 | the requests a prefix (system prompt and tools) is seen in before anything of it is kept beyond its hash and a count. Per model: `"dynamic_collect_after"` |
| `--dynamic-candidate-minutes M` | 30 | in memory, how long a candidate is kept after it was recorded |
| `--dynamic-prefix-minutes M` | 10 | in memory, how long a prefix's text and candidates are kept after its last request |
| `--dynamic-candidates-mb N` | 256 | the most a model's candidates may take, in memory or on disk |
| `--dynamic-control F` | 0.05 | the control fraction for an active prefix, by session when available |
| `--dynamic-bake-after N` | 200 | in `auto` mode, the candidates a prefix records (and in memory holds) between two bakes the server starts by itself |
| `--dynamic-bake-share F` | 0.2 | the most of the device's time a bake on the server takes while requests are running or waiting (above 0, at most 1); idle, it runs back to back |
| `--training-share F` | none | training in the server's process runs beside replies, taking at most this share of the GPU's time (above 0, at most 1). Without it training waits while any request is open and goes on as the last one ends; see [gpu-governor.md](gpu-governor.md) |
| `--training-slowdown F` | 1.25 | with `--training-share`: how much slower tokens may come beside training before its share is cut |
| `--training-pause S` | 30 | with `--training-share`: the longest long prompts or speech keep training from a small step; 0 is no limit |
| `--training-ungoverned` | off | training over a loaded model takes the GPU as it would alone, without the governor: for comparison |
| `--token-target MS`, `--first-token-target MS` | 0 | also cut training when a token, or a short prompt's first token, takes longer than this; 0 is off |

**Where it is kept.** A model's store is `DIR/{id}` with `--dynamic-adapters-dir`, else `adapters/models/{id}/dynamic-adapters` in
its container, beside the [adapters added to it](#where-added-adapters-are-kept) (the adapter routes never list or
sweep it). A store an earlier version kept elsewhere is copied there the first time. Two servers that serve one
container under one id would share it: give one of them `--dynamic-adapters-dir`. The baked versions go with the
container when it is sent, backed up or published; the candidates, counts and logs do not. In it, `counts/` holds
each prefix's count of requests, `adapters/{prefix}/v0001…` the baked versions, `registry.json` the state of each
version: `active` (served), `previous` (the active one before it), `ready` (verified, kept, not served until
activated) or `rejected`; and with `--dynamic-candidates disk` only, `candidates/` holds the recorded replies by
prefix and scenario. By default no request or reply text is written: see [What is kept, and where](#what-is-kept-and-where).

**What is recorded.** With the mode `record` or `on`, each chat request with tools that could be served adapted
counts a sighting of its prefix. Once the prefix has been seen in `--dynamic-collect-after` requests (20) it is
collecting, and from then on every such request is recorded once its reply has finished: its messages after the system prompt, the
reply's text and tokens, its calls, and `thinking`, `variables`, `adapted`, `version`, `control`,
`full_prompt_tokens` and `stop_token` (the token it ended on, which the reply's tokens leave out). The system prompt
and the tools are kept once per prefix. Requests that could not be served adapted are not recorded: no tools, a
forced call (`tool_choice` other than `auto`), `response_format`, a prefill, contrastive decoding, fork and vote,
or images. Nor is a reply that was cut short (`length`), cancelled, redone by the loop guard, ended by a stop
string, or that made a call its tool's schema does not allow. Each recorded or skipped request is counted (by
reason) in the status.

**Limits and clean-up.** The candidates trim themselves as they grow, in memory as on disk: a scenario keeps at most
512 candidates (its oldest go), a prefix 256 scenarios and a model 32 prefixes (the least recently seen go), and past
`--dynamic-candidates-mb` the oldest go wherever they are. In memory the time limits below apply as well; the counts
of at most 4,096 prefixes are kept (the least recently seen that are not collecting are forgotten). When a version is activated, the active one
before it is kept as the previous one and older versions are deleted. A prefix keeps at most two `ready` versions
besides (the oldest goes, folder and all, when a third is saved); they survive a restart. Nothing else is deleted by
the server.

**Serving.** With the mode `on`, a request whose system prompt and tools hash to a prefix with an active version
is served with that version's LoRA, and its prompt renders the baked tools shrunk to their name and the first
sentence of their description (at most 160 characters); every other tool is rendered whole. Everything else about
the request keeps the full tools: the call grammar, the check of a call against its schema, the agent rules and the
reading of the reply. The answer says so: `usage.prompt_tokens_details.dynamic_saved_tokens` (the prompt tokens the
full schemas would have added) and a top-level `dynamic_adapter: {prefix, version}`, in a non-streamed answer and in
a stream's usage chunk. For both Chat Completions and Responses, `--dynamic-control` selects a
control group served without the adapter. With `X-Session-Affinity`, the same session and prefix
stay in the same cohort across replicas and adapter promotions. The fraction applies to sessions,
so the fraction of requests can differ. Missing or blank headers retain per-request sampling.

The LoRA runs on the reply's own sequence beside the weights (the weights are not changed): replies in the same
batch run their own adapters or none. A sequence that ran a LoRA is kept for the same prefix and version only:
it is never reused by a request without it, never paged to disk, and never shared through the prefix store, and
an adapted request never takes a stored state. Contrastive decoding is not combined with it. Serving needs the
batch scheduler on a CUDA engine whose sites can take a per-sequence LoRA (`serving_refusal` says why not); a
version is loaded on the device when the registry names it (read every 30 seconds, or at once by the refresh route),
at most 64 on the device at once; one that fails to load is reported in `error` and not tried again until the
registry changes. A version no longer served (deactivated, rolled back, replaced by another, purged) is freed from
the device once no request runs it: a request counts as running the version from its plan until its answer ends, a
request planned after the change is served without it, and the kept sequences that ran it are released with it
(between two of the batch's iterations). `stats.loaded_loras` counts the dynamic LoRAs on the device now (the
active ones loaded, and those waiting for requests in flight, which `unloading_loras` counts);
`loaded_since_load` counts every load since the model was loaded. After a container update or a LoRA change to the
weights, serving pauses until the next refresh.

| Route | Answer |
|---|---|
| `GET /v1/models/{id}/dynamic-adapters` | `mode`, `serving` and `serving_refusal`, `root`, `candidates` (`memory` or `disk`), `candidate_bytes`, `control`, `limits` (with `collect_after`, and in memory `candidate_minutes` and `prefix_minutes`), `stats` (`recorded`, `skipped` by reason, `not_collecting` among them, `adapted`, `control`, `saved_tokens`, `loaded_loras`, `unloading_loras`, `loaded_since_load`), `bake`, `purged` (each prefix purged and given no version since: `hash`, `at`), and `prefixes` with each one's `seen` and `last_seen` (its requests), `collecting`, `text_held`, `candidates_held` (in memory), `active` version (`version`, `baked_tools`, `baked_tool_hashes`, `loaded`, `saved_tokens`, `error`, `info`), `versions` (each one kept: `version`, `state`, `sha256` of its LoRA, `tools`, `tool_hashes`, `at`, `reason`, `gate`, `forced`), `since_bake_attempt` and `scenarios` (`hash`, `seen`, `stored`, `last_seen`, and on disk `label`); in memory no text is shown: no `tools`, `system_chars` or labels, and baked tools by hash only. A model not loaded or with the mode off answers `{model, loaded, mode, serving: false, serving_refusal}` |
| `POST /v1/models/{id}/dynamic-adapters/refresh` | reads the registry now and loads or stops serving versions to match; answers as GET |
| `DELETE /v1/models/{id}/dynamic-adapters/{prefix}` | the prefix has no active version from now on (`?candidates=true` also deletes its candidates and counts); its versions stay on disk as `previous`, and its LoRA leaves the device once no request runs it; answers as GET with `changed`; 404 when there was neither; 409 `dynamic_adapters_off` when the mode is off |
| `DELETE /v1/models/{id}/dynamic-adapters/{prefix}?purge=true` | removes everything of the prefix (below, "Purging a prefix"): a bake that trains it is cancelled and waited for, then every version (`active`, `ready`, `previous`, `rejected`) leaves the registry and its folder leaves `adapters/` (with a kept rejected run's files), its candidates, record, held text and counts file go (`candidates` is implied), and its LoRAs leave the device, at once or when the requests in flight on them end; repeated on every peer; answers as GET with `changed` (`existed`, `versions_removed`, `was_active`, `candidates_deleted`, `bake_cancelled`, `unloading`: the requests still running it, `purged_at`) and `peers`; 404 `dynamic_adapter_not_found` only when neither this server nor any peer held anything of it (the purge is marked all the same); 409 `dynamic_bake_stopping` when a cancelled bake of it has not stopped within 60 seconds |
| `POST /v1/models/{id}/dynamic-adapters/bake` | starts a bake on the server (below); 202 with the job, or 200 with it once it has ended when the body has `"wait": true`; 400 without a scope, 404 for a prefix not seen (in memory) or with no candidates (on disk), 409 `dynamic_bake_running` while one runs, 409 `dynamic_bake_refused` when no LoRA can run beside the weights |
| `GET /v1/models/{id}/dynamic-adapters/bake` | the running or last bake since the model was loaded (`?since=N`: its log lines from the Nth on, else the last 40); 404 when there was none |
| `DELETE /v1/models/{id}/dynamic-adapters/bake` | cancels the running bake and answers the job once it has stopped (within a minute); 404 when none runs |
| `POST /v1/models/{id}/dynamic-adapters/{prefix}/activate` | serves a kept version from the next request: the body's `version` (`vNNNN`), by default the newest `ready` one; a `previous` one may be named too; answers as GET with `changed`; 404 `dynamic_version_not_found`, 409 `dynamic_version_rejected` for one whose gate failed and that was not baked with `force` |
| `PUT /v1/models/{id}/dynamic-adapters/{prefix}/versions/{version}?state=ready\|active` | a finished version sent by a peer (below): a zip of its folder, with `prefix.json` only from a peer that keeps text on disk; answers as GET with `changed` |
| `POST /v1/models/{id}/dynamic-adapters/sync` | makes every peer model of the same container carry this model's finished versions (below); answers `{model, peers}` |

Those that change anything are managed as the adapter routes are. A version is baked from the candidates either
on the server, by the routes above, or, from a store recorded with `--dynamic-candidates disk`, offline with
`amql-cli dynamic-adapters bake`, which loads the weights itself (so the server must not be holding them) and writes
the version into the registry, activated unless `--no-activate` (then `ready`); after an offline bake a refresh (or
the next 30-second read) serves it without a restart. On a store that kept its candidates in memory the offline bake
stops at once and says so: there is nothing on disk to bake from.

#### What is kept, and where

By default (`--dynamic-candidates memory`) **nothing a client sent or the model replied is written to disk**:

- **Below the threshold.** A prefix seen in fewer than `--dynamic-collect-after` requests (20) is a hash, a count
  and the time it was last seen, in memory and in `counts/{prefix}.json`. Nothing else of it or of its requests is
  kept anywhere, not even in memory, so a prompt sent once or a few times is never held.
- **Collecting.** From that request on, the prefix's text (system prompt and tools) and its candidates (each request's
  messages and the reply, its calls and their arguments) are held in memory only. A candidate is dropped
  `--dynamic-candidate-minutes` (30) after it was recorded. The prefix's text, with whatever candidates are left, is
  dropped once the prefix has not been seen for `--dynamic-prefix-minutes` (10); each request on it keeps it longer.
  Then the prefix is back to its hash and counts, and its next request starts collecting again. Content seen once,
  personal details included, therefore disappears by itself. The byte budget and the caps above hold as well. Expiry
  runs every five seconds and before each write. Unloading the model, or deleting the prefix's candidates
  (`DELETE …/{prefix}?candidates=true`), lets go of everything at once.
- **On disk**, only hashes, counts, times and adapter weights:
  - `counts/{prefix}.json`: `{"format":"amql-dynamic-counts-v1","prefix","seen","last_seen","scenarios":[{"hash","seen","last_seen","tool"}]}`.
    A scenario's `tool` is the hash of its one tool's name (a SHA-256 under the prefix), not the name. It is resolved
    against the tools of the prefix's next request, so a promotion counts traffic from before a restart. The counts
    are written every five seconds and when the model unloads.
  - `registry.json` and each version's `dynamic.json`: the baked tools as `tool_hashes` and `baked_tool_hashes`, and
    the bake's numbers (losses, pass rates, the gate's verdict).
  - The version's `adapter_config.json` and `adapter_model.safetensors`.

  No training log is written, and the bake's log, its job and the status name tools by hash and print no scenario
  labels. A request's own log lines are as they always are, and a call that is not recorded is logged without its
  tool's name.
- **Serving needs no text on disk.** A request's system prompt and tools are hashed. The active version of that hash
  is found, and its baked tools are matched by the hashes of the request's own tool names and shrunk. After a restart,
  the first request is served adapted, and `dynamic_saved_tokens` is measured from it as before.
- **Baking reads what is held.** A bake on the server, asked for or automatic, trains on the candidates in memory.
  When the prefix's text is not held (not collecting yet, or expired), or fewer than three candidates of the head are
  held (after a restart, say), it ends `nothing_to_bake` and says why. Auto mode also waits until
  `--dynamic-bake-after` candidates are held. A bake in flight keeps its own copy of the examples until it ends.
- **Peers** get a version's folder without any prefix record: the prefix by its hash and the baked tools by theirs.
  The receiver checks the container and that the LoRA fits its weights, and takes the hash as given.

An adapter's weights are trained on those requests. They hold no text, but they are shaped by it: a bake on traffic
that carried personal details can, like any fine-tune, have learnt something of them. What the weights learn is the
head of the traffic: calls seen at least `min_seen` times, from at least `--dynamic-collect-after` requests.

`--dynamic-candidates disk` (or `"dynamic_candidates": "disk"`) writes what was there before and has no time limits:
`candidates/{prefix}/prefix.json` with the system prompt and tools, and the recorded requests and replies (messages,
reply text and tokens, calls with their arguments) in `candidates/{prefix}/{scenario}/*.jsonl`. The registry keeps
tool names, a bake writes `train.log.jsonl`, and a version sent to a peer carries `prefix.json`. The collect
threshold applies as in memory. Use it where that text may be kept, for instance to bake offline. Switching to
`memory` does not delete what `disk` wrote; `DELETE …/{prefix}?candidates=true` or deleting `candidates/` does.

#### Baking on the server

`POST /v1/models/{id}/dynamic-adapters/bake` runs the bake of `amql-cli dynamic-adapters bake` inside the server,
on the engine and weights the model already serves from: no second copy of the weights, no restart. It promotes
the prefix's head, estimates the saving, selects and holds out candidates, trains the LoRA, verifies it on the
held-out cases with the same gate, and when the gate passes (or `force`) keeps the version as `ready`: verified,
saved, and not served. `POST …/dynamic-adapters/{prefix}/activate` serves it from the prefix's next request; a body
with `"activate": true` does that at the end of the bake instead (state `activated`). A rejected, failed or cancelled
bake leaves the active version as it was. `amql-cli dynamic-adapters bake --server <url> --model <id> … [--activate]` starts one and follows it,
printing the lines the offline bake prints; `amql-cli dynamic-adapters activate --server <url> --model <id> --prefix
<hash> [--version vNNNN]` activates a ready version; `amql-cli dynamic-adapters status --server <url> --model <id>` shows the
server's state.

The body holds the bake's options, by the CLI's names: `min_seen` (20), `holdout` (0.2), `max_per_scenario` (24),
`max_tokens` (4096), `layers` (a list; by default the last four that take a LoRA), `rank` (8), `alpha` (16), `lr`
(2e-3), `steps` (60), `batch` (0: every example each step), `eval_every` (20: the steps between evaluations on the
held-out cases), `min_pass` and `min_tail` (0.9), `force`, `dry_run`, `activate` (false); and `wait`.

**Scope: one prefix, the caller's.** A bake is for one prefix, which the caller names: `prefix` (its hash, as the
status lists it), or the `system` prompt (or the `messages`, whose first may be it) and the `tools` its requests
send, hashed as a request's are. Only that prefix's candidates are read, and the version that results runs only for
requests with that prefix: nobody else's requests change. A body with neither is a 400 that lists the prefixes with
tools to promote; `"prefix": "all"` (for operators) bakes each of those in turn.

**Inference during a bake.** The job runs on a thread of its own at below-normal priority. Every piece of its device
work (one example's pass, one piece of an evaluation, loading and freeing its LoRA) is a guest turn of the model's
batch scheduler: it runs between two iterations of the batch loop, never between two device calls of one, under
the device gate. When a guest is waiting, the batch lets it in before its next iteration; when requests are running
or waiting, a guest waits after its turn until the batch has run at least one more iteration and for as long as
`--dynamic-bake-share` leaves it: a turn of t seconds is followed by t × (1 − share) / share of the batch's, so at the
default 0.2 the bake takes at most a fifth of the device's time. A training piece (one example's pass) is far longer
than a decode iteration, so the share matters: on a 35B MoE model (one request at a time, 2.2-2.3 requests/s idle)
requests ran at 0.95/s during a bake at a share of 1 (one for one), which took 2 minutes, and at 1.84/s at 0.2, which
took 3.7; two at a time, 3.5/s idle and 3.2/s during a bake at 0.2. Idle, the bake runs back to back. The trained LoRA is loaded beside the weights
under a private name on the trainer's own sequence, and freed when it ends; the version that results is loaded for
requests only once it is activated. So a bake changes no other request's result, only how long it takes: requests on
other prefixes, and on this one until its version is activated (they keep the version that was active, or none), are
computed exactly as without a bake, to the bit (the tests compare their logprobs with and without one running). A
model unload or a change to its weights cancels the bake.

The job (`GET …/bake`) has `id`, `trigger` (`request` or `auto`), `state` (`queued`, `running`, then `activated`, `ready`,
`rejected`, `nothing_to_bake`, `dry_run`, `failed` or `cancelled`), `phase` (`select`, `train`, `verify`,
`activate`), `prefix`, `step` of `steps`, `turns`, `options`, `losses` (each step's) and `evals`, the last prefix's
`version`, `baked_tools`, `saved_tokens_per_request`, `saved_tokens_seen`, `verify` (`head` and `tail`, each
`before` and `after`: `n`, `valid`, `same_scenario`, `exact`) and `gate`, `results` (one per prefix), `seconds`
(`select`, `train`: the training steps, `evaluate`: the rest of the trainer's time, `verify`, `activate`: writing
the registry and loading the version, `total`, `device`: inside its turns, `waiting_for_turns`), and `log` with
`log_from` and `log_next`, and `peers` (what each peer answered to the finished version, below).

**Auto mode.** With `--dynamic-adapters auto` (or `"dynamic_adapters": "auto"`) a model serves as with `on`, and the
server starts bakes by itself in two ways.

*From samples of the prompt.* A prefix whose sightings reach `--dynamic-bake-after` is baked the next time a request
brings it. Sightings are counted on disk, as a hash and a count, across days and restarts. The other conditions:
no bake is running; its active version does not already carry the whole prompt; no version of it was made or
received in the last 24 hours; and its schedule allows. The schedule is kept with the counts on disk, so it outlives
a restart. After a version it waits 24 hours; after a rejection 24 hours, doubled for each rejection in a row; after
an end with nothing to train on, a failure or a cancel, one hour, doubled likewise; at most 32 times either. That
request's exact system prompt and tools, its thinking and its template variables are kept in memory by the bake while
it runs. Nothing else of it, and nothing of any other client's request, is used.

The version this bakes carries the **whole prompt**: the system prompt and every tool. A request on the prefix is
then rendered with its leading system message left out and no tools, so its prompt is the conversation alone; the
call grammar and the reply's reading still use the full tools. The bake works in three steps:
- The user turns: 128 opening turns drawn from the model's example source, and requests the model writes for each of
  the prefix's tools (24 each, the most called first) and 32 that need no tool. A prefix with more than 48 tools is
  not baked. A named source that cannot be read or gives no turn bakes nothing (tried again an hour later). The
  example source is `"dynamic_examples"` per model or `--dynamic-examples`: a Hugging Face dataset
  (`hf://datasets/owner/name`) or a local file or folder (Parquet, JSONL, JSON, CSV), streamed, never downloaded
  whole; `none` uses none. The default is `hf://datasets/allenai/tulu-3-sft-mixture`. Each record's first user
  message is used (`messages`, `conversations` or `conversation`; else `prompt`, `instruction`, `question`, `input`
  or `text`). 20,000 records are read once per source and process, and 4,000 kept in memory. The writer is shown the
  system prompt, cut to 8,000 characters, and the tools, and is offered no tools and no thinking.
- The server answers each turn with the exact system prompt and tools, and the thinking and variables of the request
  that started the bake, through its own chat route. These requests are not counted, never adapted and never handed
  to a peer, and their replies are kept as a client's would be (ended by themselves, every call valid against its
  schema, at most 2,048 tokens). They are marked with a field only this process knows (`amql_dynamic_sample`); a
  client's request that has the field without that secret is an ordinary request.
- The bake trains on those replies with neither the system prompt nor the tools in the prompt, in memory only, and
  activates a version that passes. Each tool must be called at least twice in the samples. A fifth of each tool's
  single calls, and of the rest, are held out. The head is every single call of one of the prefix's tools (valid, same
  tool and argument shape, 90%); the tail is every other reply (the same scenario, 90%). The samples are answered
  greedily, and at least half the held-out plain replies must give their first 32 tokens as the full prompt did, and
  no fewer than without the adapter.

The samples go on for up to three more turns. The model writes the results of the calls in a reply, or the user's
next message after a plain one, and answers again with the full prompt. A whole version serves requests up to the
deepest conversation that trained on enough examples and passed the gate on its own held-out cases (`info.max_turns`,
counted in assistant turns). A deeper request, or one shaped as no sample was, is served in full and counted as
`whole_too_deep` in the status. A whole bake trains the top 4 layers at rank 16 for up to 200 steps. In
auto mode the bake from held candidates below is off: it trains on clients' turns.

For development only, `--dynamic-keep-samples DIR` saves each bake's samples to `DIR`. A bake can then replay one
(`"samples_file": "<name>"` on `POST …/dynamic-adapters/bake`, or `amql-cli dynamic-adapters bake --server … --samples-file
<name>`), so trainers can be compared on the same data. A replay names a file in that folder only, and is refused (409)
when the server was started without the flag, or when the file's prefix hash does not match its system prompt and
tools. A saved set holds the system prompt and tools exactly as clients sent them, and the model's replies, so the flag
is never set on a server whose prompts and replies must stay off disk.

On a real model the gate has not yet passed a whole version. On Qwen3.5-4B with a 1,949-token prompt and 8 tools,
calls reached 67% valid and plain replies did not follow the full prompt's. See
[the design notes](dynamic-prefix-learning-adapters.md#bakes-from-samples-2026-12-29).

The sample settings are in the status under `bake.auto.sample`. A request on a prefix that is not collecting yet
starts nothing, and neither does the hash of a prefix whose text was never seen since the restart.

*From held candidates* (off in auto mode since bakes from samples, as it trains on clients' turns; held candidates are still what a manual or API bake trains on). The server also starts a bake of a prefix when, after a candidate is recorded, (a) no bake is running, (b) at least
`--dynamic-bake-after` candidates of that prefix have been recorded since its last bake attempt (or since the model
was loaded) and, in memory, as many are held, and (c) its traffic promotes tools (at `min_seen`) other than those its active version bakes. Its
options are the defaults; it never forces, and a version that passes is activated at once (the only bake that serves
without being asked to). A rejected bake is therefore tried again only after as many more
candidates; any bake of a prefix, asked for or automatic, starts its count again. The count per prefix is in the
status (`since_bake_attempt`), with the job and the threshold under `bake`.

#### On every peer

A server with peers (`--peers`, as in [Adapters on every peer](#adapters-on-every-peer)) sends each finished version
to every model of every peer that serves the same container (the same `container` identity), whether or not the
model is spread across them: each peer stores its own copy under the same prefix and version and serves it from its
own engine. What travels:

- a version that becomes `ready` or `active` (a bake's end, an activation): its folder (`adapter_config.json`,
  `adapter_model.safetensors`, `dynamic.json`) as a zip, to `PUT …/dynamic-adapters/{prefix}/versions/{version}?state=ready|active`,
  which checks the container and that the LoRA fits the weights, stores it, and with `active` activates it and
  refreshes. The same bytes (by `sha256`) in the same state change nothing. From a server that keeps candidates on
  disk the zip carries the prefix's `prefix.json` (its system prompt and tools), which the receiver checks against the
  hash. From one that keeps them in memory it carries none: `dynamic.json` names the baked tools by hash, and the
  receiver takes the prefix's hash as given. A receiver that keeps candidates in memory stores no `prefix.json` and
  registers hashes, whatever it was sent.
- a prefix left with no active version (`DELETE …/dynamic-adapters/{prefix}`): the peers leave it unserved too.
- a purged prefix (`DELETE …/dynamic-adapters/{prefix}?purge=true`): the peers purge it too, candidates and all.

A rejected version is not sent (the peers keep what they serve, as here). Candidates never travel: each server
records its own traffic, so a bake on one server reads that server's candidates; nor does anything of a bake in
progress. Every call carries `?peers=none` under this server's API key, peers are called in parallel, and each
answers in the job's or route's `peers` list (`{address, model, state, detail}`; `state` is `changed`, `unchanged`,
`no_model`, `unreachable` or `failed`) and a log line. A peer that fails does not undo the local change.
A peer whose mode is `record` (or that cannot serve a LoRA beside its weights) stores an active version but does not
serve it, and says so in `detail`. A peer whose mode is `off` answers 409 `dynamic_adapters_off` (state `failed`).

`POST /v1/models/{id}/dynamic-adapters/sync` repairs a peer that missed changes (it was down, or a change went with
`?peers=none`): every peer model of the same container gets each `ready` and `active` version it lacks or holds with
other bytes or in another state, a prefix purged here is purged there unless the peer has a version of it made after
the purge, and a prefix active there but not here is deactivated. It is never run at load.

#### Purging a prefix

`DELETE …/dynamic-adapters/{prefix}?purge=true` (`amql-cli dynamic-adapters delete --server … --model … --prefix …
--purge`) leaves nothing of the prefix: no version, no folder, no candidate, text or count, no LoRA on the device
once the requests in flight on it have ended, and nothing for it in `prefixes`. Its next request is served
unadapted with its full prompt, and counted from one again. A bake that trains the prefix is cancelled first, since it
reads the candidates being deleted and would register a version after the purge (a bake of several prefixes stops for
all of them). Purging both memory and disk stores the same way. Purging again is harmless.

The registry keeps one mark of the purge: when, and the highest version number the prefix had (so a later version
never takes a purged one's name); `purged` lists it while the prefix has no version, and the mark stays after. A version of that prefix sent by
a peer is refused with 409 `dynamic_prefix_purged` when it was made ready or active (its `dynamic.json` `ready_at` or
`activated_at`) at or before the purge, so a peer that was down during the purge, and so still holds the prefix,
does not bring it back with a sync of its own (`sync` counts such versions as refused, not failed); a sync from this
server purges it on that peer. A version baked or activated after the purge, here or on a peer, is taken; an older
one is refused for as long as the mark stays, even once newer versions are kept. The times compared are each node's own clock. The registry keeps the latest 1,024
marks.

### Settings a model carries

A container can say how its model is to be served, in `model_settings.json`: which drafter to load and when to draft,
sampling and thinking defaults, context length and memory formats, unloading when idle, and the rules for tool calls and
loops. It goes wherever the container goes: copies and conversions of it, and a new version uploaded without the file.

- `GET /v1/models/{id}/settings`: `settings` (what is set) and `groups`: every setting there is, with `title`, `help`,
  `kind` (`choice`, `toggle`, `integer`, `number`), `choices`, `min`, `max`, `unit`, its `value` (null: not set) and what
  happens `unset`. `idle` says why one does nothing for this model; `in_use` and `from` that something else decides here.
- `PUT /v1/models/{id}/settings`: `{"settings": {"draft_together": "copy", "temperature": null}}`. Null clears one, what
  is not named stays, and a value that does not fit is a 400 with nothing changed. The running model takes the change up
  at once, but for those marked `needs_reload`, which the answer lists until the model loads again (`"reload": true` does
  that, after the replies being written). Repeated on the [peers](#adapters-on-every-peer) that serve the container, unless
  `?peers=none`.
- The same two under `/amql/containers/{name}/settings` for a container of the model store.
- `amql-cli settings <container> [key=value …] [--unset key,…]` shows and changes them in a folder.

What comes first: the request; then this server's own entry for the model (`--config`, `PUT /v1/models/{id}`); then these;
then the makers' `generation_config.json`; then the server's flags. For what is fixed at load (`max_context`, `rope_extend`,
`kv_format`, `ngram_format`) the command line comes before these too. They are managed as the adapter routes are.

**Drafting.** One drafter is loaded at a time (`drafter`: `auto`, `block`, `mtp`, `none`). `draft_alone` and
`draft_together` say what helps a reply running alone and replies running together: `auto`, `all` (drafter and copying),
`drafter`, `copy`, `off`. On `auto`, both copying and the available drafter are eligible for single and concurrent replies.
For concurrent block drafting the scheduler times verification and backs off when drafts do not pay.
Use `draft_together: "copy"` to keep concurrent replies on the previous block-drafter policy.
`AMQL_BATCH_SPEC=0` turns drafting together off where the model is on `auto`.

**Reading prompts.** `prompt_precision` says how a prompt's chunks of 1,024 rows or more go through the weights of an NVFP4
model: `standard` (16-bit inputs), `experts` or `all` (inputs rounded to 4 bits too, in the experts or everywhere).
Faster, and it changes the arithmetic; [measured](nvfp4-moe-perf.md#as-a-model-setting-2026-12-24). Replies are written the same way whatever it says.
`four_bit_reads` runs a decision model's [short passes at 4 bits](decision-models-tev1.md#short-passes-at-4-bits). `split_prompts` reads [long prompts on two servers](#long-prompts-on-two-servers). `reply_share` (percent, 50 unless set)
is the share of the time [running replies keep](#concurrency) while a long prompt is read; 0 gives them 250 ms after each slice.

**Replies.** `share_replies` (on unless set) has a [free peer write a reply](#replies-on-a-free-server) when this server is busy.

A setting is one entry in `ModelSettings.Catalogue` (`src/Amql.Vindex3/ModelSettings.cs`): with it there, the routes, the
command line and both of Studio's screens show, check and save it; what reads it asks `Settings.Choice("key")`.

### Exploring a model

A client on another machine can look into a model without its files: the server reads its own container and
answers JSON (the shape Studio's Explorer draws, whether the container is local or on a server). Managed as the
adapter routes: the API key when one is set, else callers on this machine only.

- `GET /amql/models/{id}/explore`: the container's `index` (model, family, sizes, authority, payload bytes),
  `components` (each layer's operator, span, position and head geometry), `objects` (kind, component,
  representations, sources, tensor count and bytes), `edges`, and `adapters` — the Entail adapters the container
  carries (`adapters/` and `index.json`'s list), each with its kind, files and bytes, `revision.json`, program,
  form, output kinds and whether it was built for this container's tokenizer (`tokenizer_matches`). Beside them
  `model`, `state`, and `running`: the `GET /v1/models/{id}/adapters` answer with each adapter described from
  its folder the same way (a LoRA's `adapter_config.json` as `config`), those that are off (`inactive`) included, and
  `router`, the folder of the one that picks its Entail adapters; and `dynamic`, its [dynamic adapters](#dynamic-adapters)
  as their list answers them. The model need not be loaded.
- `GET /amql/models/{id}/explore/tensors?object=`: the object's tensors as its segment lists them
  (`name`, `dtype`, `shape`, `bytes`).
- `GET /amql/models/{id}/explore/tensor?object=&name=&rows=&cols=`: a window of the tensor's values widened to
  f32 — its first `rows` rows and `cols` columns (256 each by default, at most 4096 and 1024; a vector gives its
  first `rows × cols` values) — with `shape`, `window`, `dtype`, and `stats` (`count`, `min`, `max`, `mean`,
  `std`, `non_finite`) over every value. Non-finite values are `null`.
- `GET /amql/models/{id}/explore/experts`: what each expert of a mixture-of-experts model is for, from its
  [expert map](expert-hints.md#the-map). `?concept=` (a concept, alias or group) gives `values`, how much more or less than
  usual text about it uses each expert as log-odds, layer by layer, and `top`, the ten it uses most, each with how far `ahead` the concept is of the next one the expert serves (values past 2.5, the
  most a hint applies, count alike, and `ahead` orders them). `?layer=&expert=` gives one
  expert's value for every concept, highest first. With neither, `values` holds each expert's highest value, `concept` which
  concept that is, as its place in the list (`null` in a layer without experts), and `ahead` the same distance. The `explore` answer carries the map's
  `experts`: its size, note, groups, and concepts with their aliases and `top`; it is absent without a map.
- The same four under `/amql/containers/{name}/explore` for a container of the model store (its newest
  version), with `container` in place of `model`, `state`, `running` and `dynamic`, and `given`: the adapters servers gave
  models of this container, dynamic ones included (`model`, `on`).

An object or tensor that is not there is 404 (`object_not_found`, `tensor_not_found`), as is a concept or expert the map does not have, or a model without a map
(`expert_not_found`); a folder that cannot be
read as a container is 422 `container_unreadable`. Adapters are changed with the adapter routes above.

### Tracing a prompt

`POST /amql/models/{id}/trace`, or `/amql/containers/{name}/trace` for a container of the model store, runs a prompt with
every operator watched, and answers what `amql-cli generate --trace-stream` writes, as it is made. The Explorer's **Run
and display inference** draws it. Managed as the explore routes are.

| Field | |
|---|---|
| `prompt` | the text to run |
| `steps` | tokens to write: 1 to 4096, 8 by default; -1 runs to an end token |
| `temperature` | 0 (greedy) by default |
| `chat` | put the prompt in the model's chat template |
| `logit_lens`, `attention` | record these too |
| `max_ram_gb` | what the run may hold, 10 by default |
| `stream` | `false` answers one object, `{"object": "trace", "records": […]}` |

The answer is a JSON object a line (`application/x-ndjson`): the trace's `header`, `node`, `step` and `end`, `output` for
what else the run printed, and last `exit` with its `code` and `error`.

The run is a child `amql-cli --cpu` of low priority, not the served model: requests go on as they were and no GPU memory is
taken, but a large model is slow. It reads the stored container, so **the model's adapters are not applied**. The prompt
and the trace are not written to the server's disk or its log. One runs at a time (409 `trace_busy`); a host without
`max_ram_gb` and 2 GiB more free refuses (507 `insufficient_memory`); a caller that goes away ends its run.

### State fingerprint

Every loaded model has a state fingerprint, `amql-<24 hex>`: the first 24 hex digits of SHA-256 over the
container's identity (the hashes of its `index.json` and system graph — what cluster nodes compare to decide two
nodes hold the same container, `TpIdentity`) followed by each Entail adapter in order and each LoRA sorted by
name, each as its kind, name, payload hash (the entry's `sha256` above) and, for a LoRA, its weight. The parts are
newline-separated UTF-8; a LoRA's weight is written round-trippable (`R`, invariant culture). It changes exactly
when what the model computes with changes: adding then removing an adapter returns it to its first value, and two
models over the same container and adapters report the same value. A model with no adapters has one too (the
container identity alone). A model whose container index is gone, or that was never read from a container folder,
has identity `none/none` (the placeholder `TpIdentity` gives a missing file), so its fingerprint rests on its
adapters alone; computing it never fails a load, a weight swap or an adapter change.

It is reported as `system_fingerprint` on `/v1/chat/completions` and `/v1/responses` — in the non-streamed body and
in every stream chunk (for Responses, on the response object and on every SSE event) — and as `fingerprint` in
`GET /v1/models/{id}` and the adapters list. The container identity alone is reported as `container` in
`GET /v1/models/{id}` and each entry of `GET /v1/models` (an unloaded model's is read from its path, null when
that cannot be read); [adapters on every peer](#adapters-on-every-peer) match models by it. It is cached and recomputed only when the adapters or the weights
change (a container update included); a reply that began under one state and ended under another reports the new
value from the chunk where it changed (each chunk reads the current value, a volatile field read, no hashing or
locking on the token path). `/v1/completions` is not served by this server. An unloaded model reports no
fingerprint (it has no engines); its adapters list still gives each entry's `sha256` and `revision` on demand.

## Verification

`tests/Amql.Tests/ServerTests.cs`, against goldens from transformers and the Von SDK:

- chat rendering equals HF `apply_chat_template` with Qwen3.5's real template (6 conversations, thinking on and
  off, a history turn with a think block, non-ASCII text);
- greedy generation equals transformers' `generate` token for token on a GatedDeltaNet + attention model;
- embeddings equal transformers' mean-pooled, normalised hidden states (1e-5);
- decisions return the SDK's answers, on `/v1` and in the jevai envelope;
- streamed and non-streamed chat produce the same text; the Responses event sequence; base64 embeddings;
  the refusals; the API key.

`tests/Amql.Tests/ServerToolTests.cs`, for tools and reasoning:

- prompts with tools, calls, parallel calls, tool results, reasoning and history turns equal HF
  `apply_chat_template` with Qwen3.5's template (6 conversations, from `fixtures/make_tool_chat_golden.py`);
- a reply splits into reasoning, content and typed calls, and fed one character at a time gives the same result
  without ever sending part of a marker; a cut-off call is content; without tools a `<tool_call>` is text;
- calls held to the tools (`ToolCallConstraintTests`, `ServerToolTests`): an agent harness's `create_file` and
  `edit_file` calls accepted however split, and refused for an unknown tool or parameter, a parameter given twice,
  a required one missing, a trailing comma or wrong type in a JSON value, a value outside a string enum, or
  anything but the close after a value; a random model's forced calls always name the tool with typed arguments;
  the way to an optional parameter from every point a parameter can open; `continue_final_message`'s prompt;
- structured output (`JsonConstraintTests`, `ServerToolTests`): Hydra's assessment schema accepted however a reply
  is split and refused for a skipped required property, an early close, an undeclared property, a value outside
  an enum, a wrong type, a bad escape, text after the value or a code fence; numbers end only when whole; a random
  model's replies, sampled at temperature 1 with thinking asked for, parse and follow the schema on chat and
  Responses, on the managed path and the GPU engine;
- batching: 14 concurrent requests per model (more than a batch, greedy and sampled, thinking on and off,
  with and without an Entail adapter) equal the same requests one at a time, on the managed path and on the GPU
  engine (`fixtures/qwen-lm-engine`, a tiny Qwen3.5 the engine runs); a client that goes away leaves the batch
  while the others finish; `GpuBatchTests` hold batched engine logits to each sequence alone on four families;
- several models: the listing and its defaults, `/v1/models/{id}`, per-model defaults and request overrides,
  answers from two models at once equal to their answers alone (this caught the shared device buffers), and
  the config file;
- fork and vote (`AnswerVoteTests`): answers keyed by what they commit to (boxed, an answer line, the last line;
  numbers and words), the majority over the reply's own answer, ties, the fallback when nothing agrees, cut
  answers abstaining, the `vote` field and its refusals. `GpuEngine.Fork` and the scheduler's side have no test
  without a device;
- over HTTP: tool turns reach the prompt token for token, a named `tool_choice` starts the call, thinking
  returns `reasoning_content`, Responses take function items and continue a stored response, and a streamed
  reasoning item opens and closes.

`tests/Amql.Tests/AgentRulesTests.cs`, for the stall and check-before-finish rules: what counts as new (a first read,
a changed result; not a re-read, nor a search that echoes its pattern over lines already seen), when a streak withholds
its tools and when it closes calls, the relation's two forms and its patterns, when a check is owed, and the bound on
how often a turn is steered. The regeneration itself is the repeated-call guard's and is not run against a model
there.

`tests/Amql.Tests/ServerModelRegistryTests.cs`, for models at run time and clusters (on the CPU, the tiny
fixtures, an in-memory cluster backend that records its calls): a model added by `PUT` loads on its first
request and unloads freeing its engines; `"load": true`, replaced settings; four concurrent requests wait for one
load, with `loading` visible meanwhile; a failed load reported and tried again; an unload waits for a request in
flight, which keeps working on its engines, and a request arriving meanwhile loads the model again; `if_idle`
refused while busy; start models are the same registry; the API key on management routes; every cluster route
501 without an engine; a distributed model formed at load with the given nodes, capacities, context and key,
built over the cluster's session, released at unload, local again without its distribution; a cluster that ends
leaving its model failed with the reason and the next request forming it again; a cluster that cannot form;
keys set, listed by name and absent from every report; memberships listed and left; room for a join taken from
the least recently used idle local model, never a busy or distributed one; the config file's distribution.

Not yet checked on a GPU: that unloading a model on a CUDA build returns its device memory. The check: start a
server with `--model` on a container the GPU engine runs, note the device's used memory (`nvidia-smi
--query-gpu=memory.used --format=csv`), `POST /v1/models/{id}/unload`, and read it again; then load and unload a
few times and see that it does not grow.

## Image generation

AMQL imports a local Diffusers pipeline through `amql-cli encode`. It keeps the
text conditioner, denoiser and autoencoder in separate VINDEX3 objects. The
graph records the source configs, scheduler and pipeline manifest, including
explicit `sample_sigmas`. No external worker is used.

### Running a joint flow model

The native text-to-image executor supports the architecture used by
[Qwen-Image-2.1-Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo).
It uses the tokenizer, pre-final-norm text conditioning, causal prefix and
bidirectional image attention, spatial rotary coordinates, shared timestep
modulation, flow Euler sampling and residual VAE decoder. It returns RGB PNGs.
Image editing, transparent output and other pipeline architectures are outside
this executor. Importing the graph alone does not imply execution support.

From a local snapshot with `model_index.json`, run the following commands
using the Release build. The first two commands need new output directories.
The source, unquantized container and NVFP4 copy together take about 75 GB
for this checkpoint, plus conversion scratch space. Use the packed container
for verification, inference and serving.

```powershell
amql-cli encode ./checkpoint --out ./image-source
amql-cli --gpu quantise ./image-source --format nvfp4 --rounding search --out ./image-nvfp4
amql-cli verify ./image-nvfp4
amql-cli --gpu image --container ./image-nvfp4 --prompt "A red teapot on a blue table" --size 512x512 --seed 7 --out local.png
amql-server --image-model art=./image-nvfp4
```

NVFP4 scale search uses the GPU without text calibration. Nearest rounding
also works. Eligible matrix weights use the requested packing. Convolutions
and normalization parameters retain their source storage. The CUDA path
uploads NVFP4 elements and block scales directly and runs the VAE convolutions
through dense GEMM. A loaded image model can reuse uploaded projections,
normalization vectors and bias metadata across requests. The cache is
per component and model. It retains weights only with more than 4 GiB
and 25% of device memory free, and drops idle sets under pressure.
Dispose the model when done. A fresh CLI process starts with an empty cache.
CPU execution is a reference fallback and can be very slow. Start at 512×512
to check the installation. Large images need significantly more time and
host RAM. CUDA tiles long attention sequences, including those above 11,000
tokens. Attention work still grows quadratically with the sequence length.
Set `AMQL_IMAGE_PROFILE=1` to log conditioning, flow steps and decoding.
`AMQL_IMAGE_REFERENCE=1` disables the specialized device paths for debugging.

The server accepts one image model alongside other containers. The default ID
for `--image-model` is `image`. A local `--model` or Studio server config entry
also recognizes the graph. Select the already quantized container in Studio.
The image path uses the stored weights directly and does not apply the text
model server's automatic GPTQ conversion. `GET /v1/models` reports
`output_type=image`, `quantization` and the `images.generations` capability.
In Playground select the model and open Images to generate, preview and
save a PNG. Clients can also run the following command.

```powershell
amql-cli image --model art --prompt "A red teapot on a blue table" --size 512x512 --seed 7 --out served.png
```

`POST /v1/images/generations` accepts the following JSON.

```json
{"model":"art","prompt":"A red teapot on a blue table","size":"512x512","seed":7,"n":1,"response_format":"b64_json"}
```

Only prompt is required (up to 16384 characters, with a 2048-token limit
including the joint model's prompt template). Size defaults to 1024x1024.
Use multiples of 32 up to 4096 per side for the Turbo checkpoint. The
response contains a Unix timestamp in `created` and one base64 PNG in
`data[0].b64_json`. Speech keeps urgent device access ahead of chat. One
image job at a time starts after foreground inference drains, including
open realtime sessions. Image jobs support cancellation and release the
shared device gate between GPU operations for new foreground requests.
Foreground inference suspends image residency and evicts idle weights.
An active phase yields at a projection, transformer block or convolution
boundary, releases its weights and waits for all foreground leases to end.
The image resumes from its current activations.

### Native image checkpoint contract

Import reads `model_index.json`, the tokenizer, the scheduler config and
the configs and safetensors shards for `text_encoder`, `transformer` and
`vae`. The manifest supplies descending `sample_sigmas` starting at 1.
AMQL appends a final zero if needed. The native sampler uses deterministic
FlowMatch Euler steps with shift 1 and no dynamic shifting.

The VINDEX3 image plan stores tensor roles, geometry and the conventions
used to interpret the checkpoint. A denoiser class selects an
`image_generation` entry in `family-conventions.json`. The entry supplies
the executor kind, prompt and prefix handling, time embedding, modulation
and rotary conventions. Use `AMQL_CONVENTIONS` to supply additional entries.
Unknown families can be archived without a plan. Generation requires a
supported plan. Older containers without one are judged on load.

The `joint_modulated` contract covers a causal text encoder with grouped
query attention, RMS normalization and gated SiLU feed-forward layers.
A joint transformer reads text followed by unpatched latent tokens.
Text attention is causal and image queries see the entire sequence.
The transformer uses three rotary axes and eight modulation chunks.
The decoder uses two middle residual blocks surrounding attention,
followed by residual stages and spatial upsampling. It emits RGB or RGBA
and AMQL returns RGB. A different operator graph needs an executor that
implements its semantics.

Set `AMQL_IMAGE_ROLES` to a JSON file shaped like
[image-roles.json](../src/Amql.Hf/image-roles.json) to add tensor spellings.
Each role takes an ordered list of stems. Overrides take precedence.
`{p}` denotes the conditioner prefix. Use `{i}` once per layer or stage
and `{j}` once per residual block. For example, a conditioner layer prefix
`{p}levels.{i}.` and a `conditioner_layer.q` spelling `attention.query`
select `levels.0.attention.query.weight` under the detected prefix.
The standard text role judge handles unspecified conditioner suffixes.

For supported families, import checks contiguous indices, declared counts,
matrix and convolution dimensions, and decoder geometry. Loading checks
the saved plan against the container again before generation. Quantization
preserves logical shapes. Use `--embedding` to include the token table.
Image pipelines use scale search with GPU support or nearest rounding
without it when the default text calibration mode is requested.
