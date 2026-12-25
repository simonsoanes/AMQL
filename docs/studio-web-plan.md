# AMQL Studio on the web: the missing features

Status: built (2026-12-25), all seven phases, on branch `claude/studio-web-features-f2a2fb`; what is in it now is in
[studio-web-ui.md](studio-web-ui.md). Kept for where the plan and the code turned out to differ (the code was followed):

- **Dynamic adapters are not a model setting.** They are turned on by `--dynamic-adapters` or the config entry; the Settings
  view shows what the server's groups hold, and the Dynamic adapters tab says where it is turned on.
- **Adapters on the CPU path are fixed at load**, so adding, baking and folding adapters could be tried only as far as the
  server's own refusal on the CPU test server (phase 2).
- **"What to do at the end" of a training run** is not an option of the start route for a container: a run ends with its
  checkpoints, and a bake (or a pipeline) puts them into the model. The Train page carries the choice to the run's page,
  which offers Bake with it preset when the run has finished. A run over a loaded model does take `apply` and `reload`.
- **A run's devices are not kept by the server**: Resume takes `tp`, `dp` and the dataset token again, as the desktop
  sends them. The page keeps the devices a run was started with on that browser and sends them, and the kept token.
- **Phase 6's gaps, built afterwards**: data-parallel nodes (`dp`, with the copies' sync, outer optimiser and wire), a
  persona held (`persona: true` and the spec under `persona/`), profile and measure results shown as the desktop's
  Measured view reads them, a pipeline step's own nodes, dataset token, classifier and persona, and running the rest of a
  stopped pipeline again (the steps never started, handed over as a new pipeline; there is no route to continue one).
- **Left out, as the desktop does not offer them over a server either**: the promotion settings of a run over a loaded
  model (`promotion`, `min_eval_gain`, `max_validation_loss_increase`: routes take them, Studio sends none, so the server's
  defaults apply), and a view of an optimisation's report (`GET /amql/optimise/{name}/report` exists; the desktop runs
  optimise as a local command with no report view). A flag run's rows are saved as a file.
- **A persona held needs its vectors extracted** (`persona extract`, a GPU): on the CPU test server the run started with the
  spec and amql-cli stopped with "the persona has no vectors yet".
- **Persona profile and measure need a GPU** (the server answers "distil runs on the GPU engine"); the page starts them and
  shows that.
- **Studio's cross-origin answers expose `X-Log-Length` and `Content-Range`, and allow `Range`** (`StudioRoutes.cs`): a page
  calling another server could not otherwise follow a log or read part of a file. No route was added.
- **Explorer** shows at most 256 × 64 values of a tensor; the route gives up to 4096 × 1024.

The web Studio ([design and what exists](studio-web-ui.md), [how to use it](server.md#studio-in-a-browser)) has six pages:
Dashboard, Monitor, Models, Store, Playground, Cluster (`24d38997`). This is the work that brings it level with the
desktop Studio for everything a server can do for a browser. Nearly all of it is front end: the routes exist, are
documented, and are what the desktop Studio calls for a remote server.

## Out of scope

Each needs routes the server does not have (they are CLI commands or work on local files today). List them as missing in
`docs/studio-web-ui.md`; do not add routes for them here.

- Tokenizer and Classify pages, and Tools (importing from Hugging Face, conversion, export).
- Starting or configuring `amql-server` itself, and its cluster listen address.
- Explorer's live inference display and saved traces.

## Rules that hold throughout

- Plain ES modules in `src/Amql.Server/Studio/`, no build step, no dependency, no CDN. Reuse `lib.js` (`h`, `table`, `poll`,
  `dialog`, `confirm`, `message`, `Server`, `events`), `charts.js` and `upload.js` before writing another of the same.
- The Content-Security-Policy stays as it is: no inline script or style, no `innerHTML`. Everything from a server, a model
  or a file is shown as text.
- A file download needs the key in a header, so it is fetched, not linked to. A large one (weights, checkpoints) must not be
  gathered in memory: write it with `showSaveFilePicker` where the browser has it, and elsewhere say to use the desktop app or
  the API. Never put the key in a URL.
- A page asks only while it is shown (`signal`), and never redraws over a field someone is typing in.
- Anything that deletes, replaces, stops or restarts asks first, naming the thing and the server. Without the right to manage
  (`server.canManage`), show what can be read and disable the rest, with the reason.
- The page acts on the server chosen in the **Server** list, not always on its own.
- Show the server's own `error.message`. Take fields and bounds from the routes and their docs, not from memory.
- No model family by name anywhere: what a model can do comes from its capabilities and its settings.
- Usable at 375 pixels wide, in dark and light, by keyboard. The navigation will need grouping once it has more than six entries.
- A new server route needs a line in `McpCatalog.All` (`McpServerTests` checks it), and should be needed only where noted below.

## Phase 1: models and their settings

Docs: `server.md` "Settings a model carries", "Models at run time". Desktop: the model settings screen.

A **Settings** view for a model (`GET`/`PUT /v1/models/{id}/settings`) and for a container in the store
(`/amql/containers/{name}/settings`), drawn from `groups`, so a setting added to the catalogue appears with no change here:

- one control a `kind` (`choice`, `toggle`, `integer`, `number`) with its `help`, `unit`, bounds, and what happens `unset`;
- unset is a state of its own, distinct from off or 0, and can be gone back to (null);
- `idle` and `in_use`/`from` shown beside the setting;
- save sends only what changed; `needs_reload` is listed with **Reload now** (`"reload": true`);
- results on peers shown, with a choice to change this server only (`?peers=none`).

Done when: a setting changed, cleared, refused by the server (400, nothing lost from the form) and one needing a reload all work.

## Phase 2: adapters

Docs: `server.md` "Entail adapters", "Adapters at run time", "Adapters on every peer", "Dynamic adapters", "Folding
adapters into the container", "Keeping an old version".

- A model's adapters: list, add or replace, remove, sync, and each peer's result (`/v1/models/{id}/adapters…`). An adapter folder
  is sent from the browser if the documented routes take one; if they take only a folder already on the server, offer that.
- Dynamic adapters: state, list, refresh, bake with progress and cancel, activate, sync, delete. The privacy rule holds: show the
  counts and hashes the server gives and never ask for prompt text.
- Folding into the container (`/amql/containers/{name}/fold`), and keeping or releasing old versions.

Done when: each works against a tiny model with a tiny adapter, or is recorded as not tried, with the reason.

## Phase 3: updating a container while it is served

Docs: `server.md` "Updating a container in place, even while it is served". Extends `upload.js` and the Store page.

- A third choice beside new and **Replace**: **Update the served container** (`"update": true`).
- For each file marked `base`: seed it (`files/base`), compare the 16 MiB block hashes with this computer's, send only the
  blocks that differ (`patch=1`). Hash in the worker (`sha256.js`), a block at a time, never a whole file in memory.
- Resumable as uploads are now, and says how much did not have to be sent.
- After the commit: which models were swapped in place or reloaded, and `outage_ms`. On 422 `update_failed`, say the old version is
  serving and the upload is kept.
- Adapters to drop with the update (`drop_adapters`), offered when the update holds folded ones.

Done when: an update that changes one block of a large file sends one block, and the model served answers from the new weights.

## Phase 4: micromodels

Docs: `micromodels.md` "Server API". Desktop: `amql-studio.md` "Micromodels". The JSON routes are enough; the binary
WebSocket is not needed.

- The **Micro** mark in the model and store lists; **New micromodel** with the desktop's fields.
- A page for one: live counters and rates, loss, latency (p50, p99), last error, polled each second; versions with Promote and
  Roll back; Snapshot, Snapshot and promote, Checkpoint, Train n ticks, Sync, Delete; **Try it** with one row of features.
- Live weights are each server's own while versions are repeated on peers: say so where someone promotes or rolls back.

Done when: created, taught with a few rows, snapshotted, promoted, rolled back, tried and deleted from the browser.

## Phase 5: server updates

Docs: `cluster-update.md`. In a **Server** page, with the machine report (`GET /amql/system`) the desktop shows.

- Version, commit and when built; **Check for updates**, listing the newer commits; the reason when it cannot update itself.
- **Update now…**: the confirmation names every server that will restart, in order (peers first, this one last). Then follow
  `GET /amql/update`: phase, each node's progress, log.
- The server serving this page restarts at the end. Expect the connection to drop, keep asking, and call it done only when `/health`
  or `/amql/version` answers from a server started after the request. Then offer to reload the page, since its files are new too.

Done when: tested against a stand-in for `/amql/update` and `/amql/version` through a restart, a failure and a server that does
not come back. **Do not start a real update on any server.**

## Phase 6: training

Docs: `remote-training.md`, `corpus-validation.md`, `hf-datasets.md`, `persona-vectors.md`, `optimise.md`, `server.md` "Training
runs" and "Adapter build runs", `amql-studio.md` "Train", "Validate", "Pipeline". Desktop pages: `TrainPage`, `ValidatePage`,
`PersonaPage`, and the pipeline. In this order, each useful alone:

1. **Runs**: every run (training, adapter builds, validation, persona) with its state; a run's progress, loss chart, log and files;
   pause, resume, stop, delete. Follow a log from where it was read to, not from its start.
2. **Validate**: a corpus from this computer or a Hugging Face dataset, rules, start, results.
3. **Train**: the model, data and evaluation files (this computer or a dataset), the settings the desktop page has for a remote run,
   devices and cluster partners, and what to do at the end (update the model, a new model, or nothing). Bake, and the trained
   weights of a loaded model: see, roll back, discard.
4. **Pipelines**: list, follow, pause, stop, delete, then build and start one. Keys for other servers go in the request and are never
   stored by the page.
5. **Adapter builds, optimise, persona**: what the desktop offers over a server, no more.

Front end over the existing routes only. A fault found in the training system itself is written down and reported, not
fixed as part of this. A dataset token, if a route takes one, is kept as the API key is and never shown again.

Done when: a short run on a tiny throwaway model on the CPU is started, followed, paused, resumed, finished and baked from the browser,
and a validation run gives its scores.

## Phase 7: Explorer

Docs: `server.md` "Exploring a model". For a served model and for a container in the store: the index, components, objects and
edges, adapters, an object's tensors, and a window of a tensor's values with its statistics.

## Testing

- `StudioRoutesTests` already checks every file a page refers to exists. Add server tests only for server code that changes.
- Drive each page in a browser against `amql-server --cpu` with a tiny model: normal use, a refused request, no key from this
  machine, a wrong key, a server that goes away, wide and at 375 pixels. No Content-Security-Policy errors in the console.
- Then the server test groups: `McpServer`, `StudioRoutes`, `Tests.Server`, `KvPeers`, `SelfUpdate`, `Validation`, `MicroModelServer`,
  `AdapterPeer`, `AdapterRun`, `ModelSettings`, `ExploreRoutes`, `DynamicAdapterServer`, `StudioRemote`, and the training and
  pipeline route tests. `ServerModelRegistryTests` ends with a cleanup `IOException` on main already.
- Throwaway models and local servers only. Nothing is run on the DGX nodes or a production model.

## Documentation

With each phase: `docs/studio-web-ui.md` (what is built, what is still missing), `docs/server.md` "Studio in a browser",
`CHANGELOG.md`. When all are done, delete this plan or mark it built. The docs use CRLF.
