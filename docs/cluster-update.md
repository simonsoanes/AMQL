# Updating a running cluster

`amql-server` can replace itself with a newer build without dropping the requests it is
answering, and roll that update across a cluster one node at a time. This page is the
standard procedure: what the API does, how a node replaces itself safely, and how to
trigger it for the DGX cluster.

## The API

Every server exposes two routes (authenticated with the API key, like all management
routes; with no key set, only a caller on the machine itself):

| Route | What it does |
| --- | --- |
| `POST /amql/update` | Start an update in the background. Answers `202` with the run's status. |
| `GET /amql/update` | The current or last run: phase, build, per-node progress, log. |

`GET /health` also reports `build` (the informational version, which carries the git
commit) and `draining`, so a coordinator can tell when a node has come back on a new
build.

### Versions and update checks

| Route | What it does |
| --- | --- |
| `GET /amql/version` | This build: `version`, `commit` (and `commit_short`), `build`, `built` (when the binaries were written), `started`, `runtime`, `os`, `architecture`, and `update`: the `repo` and `ref` it updates from, `can_check`, `can_update` (with `reason` when not), the update `phase`, and the `last_check`. Needs the API key, as every `/amql` route. |
| `POST /amql/update/check` | Fetches `ref` from `origin` into the checkout and compares it with the running commit. Management (with no key set, only from the machine itself). Body optional: `repo`, `ref`. |

The check moves only `FETCH_HEAD` and the remote-tracking ref: the checkout's branches and
working tree stay as they are, so it is safe on a developer's checkout. It answers:

```json
{
  "repo": "/home/amql/AMQL", "ref": "main",
  "current": "0c53da4…", "latest": "9f2e1b7…", "latest_short": "9f2e1b7",
  "behind": 3, "ahead": 0, "available": true,
  "commits": [{ "commit": "9f2e1b7…", "date": "2026-12-13T09:12:00+00:00", "subject": "…" }],
  "checked": "2026-12-13T09:20:11Z"
}
```

`behind` counts the branch's commits the build lacks (the newest 20 are in `commits`);
`ahead` the build's commits the branch lacks (an unpushed local build). When git fails
(no network, no such branch) or the checkout does not hold the running commit, the answer
is still `200` with `error` saying so (and `available` from comparing the two commits where
it can); a checkout that does not exist is `400`, and a server that knows none is
`409 no_repo`. A fetch that needs credentials fails instead of prompting.

**Which checkout.** `AMQL_REPO_DIR`, else the `repo` recorded in `build-info.json` beside
the running binaries (prep writes it into every stage, so a node that replaced itself still
knows), else the git checkout the binaries sit in (a developer's `bin/…` build). The branch
is the stage's `ref`, else `main`. `POST /amql/update` uses the same checkout and branch
when its body gives none.

**Updating itself.** `can_update` is true only on Linux arm64, which `mode: full` publishes
for; elsewhere `reason` says to rebuild and restart by hand.

AMQL Studio shows the version on the Server page (this computer's server) and in **The
machine** on a remote server's page, with **Check for updates**. When the branch is ahead
it lists the newer commits and, if the server can update itself, offers **Update now…**:
after a confirmation it sends `POST /amql/update` with the server's defaults (its peers
first, itself last) and follows `GET /amql/update` until a server started after the
request answers.

### `POST /amql/update` body

```json
{
  "mode": "full",
  "ref": "main",
  "repo": "<path to the AMQL checkout>",
  "stage": "<shared>/amql-new",
  "nodes": ["http://<node>:8010"],
  "drain_minutes": 10,
  "dotnet": "<path to dotnet>"
}
```

- **`mode`** — `full` (prep + coordinate the nodes + replace self), `prep` (fetch and
  compile into `stage`, change nothing running), `replace` (drain and swap from an
  already-built `stage`; no build). A node told to update by a coordinator runs `replace`.
- **`ref`** — the git ref to update to (default `main`).
- **`repo`** — the AMQL checkout to build from (or `AMQL_REPO_DIR`). Needed for `full`/`prep`.
- **`stage`** — the directory the new binaries are built into and read from. **Every node
  must be able to read it** — on the DGX cluster it is a folder on the shared NAS mount.
- **`nodes`** — the other servers' base URLs, updated **first, in order, one at a time**;
  the server you call replaces itself **last**. In a `full` update, omit it (or give an empty list) to use the
  server's **peers** (`--peers URL,…`, also `AMQL_PEERS`, `"peers": [...]` at the top of
  `--config`, or the list set at run time with `PUT /amql/peers` and kept in the server's
  `--state` file, which wins over the others — see [Peers](server.md#peers)); with no peers
  configured, only this server is updated. The list is read when the update starts, so a
  change made with `PUT /amql/peers` needs no restart. The same list carries adapter changes
  to every peer ([Adapters on every peer](server.md#adapters-on-every-peer)). On a service
  install (whose arguments are in a root-only file) this is the way to set the peers without
  `sudo`: from AMQL Studio's Peers card or `curl -X PUT …/amql/peers`.
- **`drain_minutes`** — how long to wait for requests in flight before replacing (default 10).
- **`dotnet`** — the SDK to publish with (or `AMQL_DOTNET`; default `dotnet` on `PATH`).

## What a node does: prep → drain → replace

1. **Prep** (`full`/`prep`, on the coordinating node, which has the SDK and `nvcc`):
   `git fetch` + `checkout <ref>` + `pull --ff-only`, compile the native library
   (`native/amql_cuda/build-cuda.sh`) and the micromodel library for this node's GPU
   (`native/amql_micro/build-micro.sh` with `AMQL_MICRO_NATIVE=1`, seconds; if it fails the update
   goes on and micromodels run on the CPU, which the log says), publish `Amql.Cli` and `Amql.Server`
   self-contained into `stage`, copy `libamql_cuda.so` and `libamql_micro.so` beside them, and write `stage/build-info.json`
   (the commit). The build log is `stage/build.log`. A node without the SDK never builds;
   it reads the staged binaries the coordinator built.

   **CUDA build cache.** `build-cuda.sh` reuses a compiled `libamql_cuda.so` whose native
   sources and headers match (a hash key), filed under the `nvcc` version and arch, skipping the ~15-minute compile when
   an update does not touch the native tree — prep then takes ~30 s instead of ~15 min.
   `AMQL_CACHE_SOURCE` (read) and `AMQL_CACHE_DEST` (write) name the cache, defaulting to
   `<shared>/AMQL-cache` on the shared mount so both nodes and future builds reuse it;
   the launcher and `scripts/cluster-update.sh` export them and create the folder. A changed
   native tree compiles once and repopulates the cache. The compile itself is per file
   (`build-objects.sh`, [native-build.md](native-build.md)): only the changed `.cu` files
   recompile, against objects kept in `native/amql_cuda/obj/` or shared one per file under
   `<cache>/<target>/obj/`, so a change outside `amql_engine.cu` no longer pays for the engine (untested on the nodes yet).
   The compile runs two files at a time; when preparing on a node that is serving, set
   `AMQL_NATIVE_JOBS=1` so the build takes one core and leaves the rest to inference.

2. **Drain**: the node sets `draining` — new inference requests (`/v1/chat/completions`,
   `/v1/responses`, `/v1/decisions`, `/v1/systemone`, `/v1/embeddings`, `/v1/classify`) get
   `503 server_draining` with `Retry-After`, while management, `/health` and `/amql/update`
   stay open. It waits until no inference request is in flight (its own count plus the
   models' in-flight generations). A router in front of the nodes fails traffic over to a
   node that is not draining.

3. **Replace**: the node writes a state file holding its loaded models (its own `--state`
   file when it has one, else a temporary one), then spawns a
   **successor** process — `<stage>/amql-server` with the *same arguments* (plus
   `--state <file>` for a temporary one), `AMQL_BIND_RETRY=60` and `AMQL_PREDECESSOR_PID=<its own pid>`. The
   successor **waits for the predecessor to exit fully** (releasing the cluster node port
   *and* the HTTP port) before binding anything, so it never races the old process for a
   port; the predecessor then stops and exits. The successor loads the new binaries,
   restores the models from the state file, and serves. The handoff is a brief gap the
   router covers; no in-flight request is aborted (they finished in the drain).

The successor inherits the predecessor's working directory and stdout (the same
`~/amql-server.log`), and runs the binaries from `stage` (the .NET apphost resolves its DLLs
beside its own executable, not the working directory). Under systemd
([amql-server as a service](server.md#as-a-systemd-service-linux)) the node sends
`MAINPID=<successor>` as it spawns it, so the service follows the successor and stays up when
the predecessor exits, and passes the notify socket on so the successor can hand over in turn at
the next update. A service starts the server through a link it owns (`/var/lib/amql-server/current`,
`AMQL_CURRENT_LINK`): the node copies the stage into `/var/lib/amql-server/builds/` (local disk,
before it drains) and runs the successor from that copy, and the successor points the link at its
build once it serves. A restart of the service or a reboot then runs the new build; a successor that
never serves leaves the link on the old one. The node keeps the build the link pointed at before
(to go back to by hand) and removes older copies. Installing a release again points the link back
at `/opt/amql-server/bin`. With no `stage` in the request, a service stages under
`AMQL_UPDATE_STAGE_ROOT` (set it to the shared mount on a cluster): the folder beside its own
build is root-owned or local.

## Cluster coordination

The server you call with a `nodes` list is the **update coordinator**. It:

1. preps the build into the shared `stage`;
2. for each node in `nodes`, in order: records the node's current build, `POST`s it
   `/amql/update` with `mode: replace` and the shared `stage`, then polls its `/health`
   until it reports a **different build** with its models loaded again;
3. only when every listed node is back does it drain and replace **itself**.

So a head node updates its peers first and itself last — there is always a node serving
while another replaces itself.

### Models spread across nodes

A distributed (tensor-parallel) model spans several nodes. Updating one node ends the
cluster (the coordinator sees the node go) and it reforms when the node returns; the model
blips while that node replaces itself. The coordinator updates **one node at a time**, so a
spread model loses at most one holder at once. If a model is spread over two nodes that
*both* need the update, it blips once per node — that is the minimum impact a binary swap of
both holders allows; there is no way to replace both holders of a shard without a gap.
Plan such updates for a quiet moment, or accept the brief `503 model_waiting_for_cluster`
while the cluster reforms.

## Standard procedure for a two-node cluster

A typical layout: both nodes run from a shared mount (`<shared>/amql`), each has a local
model store, and the cluster endpoints are on the fast fabric. Only the coordinator needs
the .NET SDK and `nvcc`; the other node runs what it builds.

Trigger the whole rolling update from the coordinator, which updates the other node first:

```bash
KEY=<the cluster's API key>
curl -s -X POST http://<coordinator>:8010/amql/update \
  -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d '{
        "mode": "full",
        "ref": "main",
        "repo": "<path to the AMQL checkout>",
        "stage": "<shared>/amql-new",
        "nodes": ["http://<node>:8010"],
        "drain_minutes": 10,
        "dotnet": "<path to dotnet>"
      }'
```

Watch it:

```bash
curl -s http://<coordinator>:8010/amql/update -H "Authorization: Bearer $KEY" | python3 -m json.tool
```

`scripts/cluster-update.sh` wraps this. It reads the coordinator, nodes, stage, key file and
build cache from a local settings file that is not committed: copy
`scripts/cluster-update.env.example` to `scripts/cluster-update.local.env` (gitignored) or
`~/.config/amql/cluster-update.env` on the coordinator and fill it in. After the run
reports `done`, both nodes are on the new build with their models restored. The canonical
`<shared>/amql` still holds the previous build until you promote the stage over it
(`rsync -a <shared>/amql-new/ <shared>/amql/`) — do that once both nodes are verified,
so a later plain restart uses the new build. The nodes keep running from `amql-new` until
then (the binaries are identical).

## Validated

The self-replace mechanism (drain → successor → port handoff → model restore from the
state file) was validated live on a running server, and the coordinated rolling update
(peers first, coordinator last) on the two-node DGX cluster. A full `mode=full` run —
git pull → native compile → publish → coordinate the peer → replace self — was exercised
end to end, including a same-commit rebuild (the coordinator recognizes the peer's
restart by its process start time, not only a build change). The drain waits for genuine
long requests: a 154-second generation held the coordinator's drain until it finished,
then the replace proceeded; a request still in flight at `drain_minutes` fails safe. The
first deploy of this feature was manual, as the running build predates the API; every
update since uses `POST /amql/update`.

Two bugs found and fixed during live validation: the successor must wait for the
predecessor to exit fully before binding (the cluster node port binds before HTTP and
would otherwise race — `AMQL_PREDECESSOR_PID`); and prep's final chmod must run in-process
(a `bash -c '…'` argument string is mangled by `ProcessStartInfo` quote parsing).

## Safety notes and failure modes

- **The stage must not be the directory a server is running from.** A running .NET
  apphost holds its executable open (`ETXTBSY`), so publishing into the running directory
  fails. After an update the nodes run *from the stage*; the next update therefore uses a
  **fresh stage directory** (e.g. `amql-new2`, `amql-new3`), or you promote the stage over
  the canonical `<shared>/amql` and restart the nodes from there first. The canonical
  promotion (`rsync -a <stage>/ <shared>/amql/`) is safe while the nodes run from the
  stage, and makes a later plain restart use the new build.
- **One update at a time per node**: a second `POST /amql/update` while one runs answers
  `409 update_in_progress`.
- **Prep failure** (build error, dirty checkout that will not fast-forward): the run reports
  `failed` with the build log tail; nothing running is touched.
- **A node does not come back**: the coordinator marks that node `failed` and stops before
  replacing itself, so the coordinator stays on the old build and keeps serving. Inspect
  `~/amql-server.log` on the failed node.
- **Drain timeout**: if requests are still in flight after `drain_minutes`, the node does
  **not** replace itself (it reports `failed` and clears `draining`); raise the timeout for
  long generations.
- **Successor fails to start**: the predecessor has already drained and stopped. Under systemd
  the service restarts on the build its link still names (`Restart=on-failure`; `systemctl
  restart amql-server` if it gave up). A hand-started node is down until restarted by hand
  (`bash <shared>/amql/start-amql-node.sh <fabric-ip>` with `MODEL_STORE=<model store>`). The stage is validated (an `amql-server` must exist) before draining
  to make this unlikely; keep a known-good build to fall back to.
- The state file restores the models that were **loaded**; a model that was listed but
  unloaded stays unloaded (as the state file records `wanted`).
