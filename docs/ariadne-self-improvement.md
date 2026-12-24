# Changes for Ariadne's model self-improvement (definition, 2026-12-12)

Status: **built on local main; CPU-tested throughout; S1 against a fake server only; S2, S7 and
S10 also checked on the GPU with the production model (see S10).** Written from the Ariadne side after reading this repository's docs and source at
commit `5248734`; the shapes below are now what the code does, checked against it. Where a shape differs from
the original proposal it is noted in the status table, because Ariadne builds its client from this file.

## Why

Ariadne records mistakes a served model makes, builds a small adapter for them overnight, tests it, adds it to
the running model, watches it, and removes it again if the model got worse. An adapter that runs well for long
enough is made part of the container. The whole design is in the Ariadne repository:
`D:\Dev\Ariadne\docs\design-model-self-improvement.md` (§11 is the list this file expands).

Two adapter kinds are used, both already hot-swappable here:

- **Entail adapters**, preferred for every closed-scope problem. The served model writes the program; AMQL
  compiles and tests it.
- **LoRA adapters** for the rest, trained on synthetic prompt/completion examples.

Ariadne names an adapter `r-<12 hex>` (the first 12 hex digits of a revision id it computes) and puts a
`revision.json` of its own in the adapter's folder. A model's state is its container plus an ordered list of
these. Ariadne reaches AMQL only through `amql-manager`, by way of Ariadne.Router, with the manager key.

## What exists already and is relied on

Do not change the meaning of these without saying so:

- `GET/PUT/DELETE /v1/models/{id}/adapters[/{name}]`, both kinds, while serving; a LoRA taken out restores the
  stored weights exactly; changes are kept in the state file.
- Container update in place with version folders and the staged weight swap.
- The model store's resumable upload and commit.
- `/amql/training` runs and the manager's job API.
- One container served under several model ids, each with its own copy.

## Packages, in the order Ariadne needs them

Each is separately useful and separately testable. S1 to S4 unblock Ariadne's Entail path, which comes first.

### S1. The manager forwards the management routes for an instance

`amql-manager` forwards inference paths only, and model servers listen on loopback. Ariadne needs, under the
**manager key** (never an instance key):

| Manager route | Forwards to the instance's server |
|---|---|
| `GET/PUT/DELETE /v1/manage/models/{id}/adapters[/{name}]` | `/v1/models/{served}/adapters[/{name}]` |
| `/v1/manage/models/{id}/served/{served}`, `POST …/served/{served}/load`, `…/unload` | `/v1/models/{served}`, `…/load`, `…/unload`: a second (shadow) model id on that instance's server (S6) |
| `/v1/manage/models/{id}/containers/…` | `/amql/containers/…` |
| `/v1/manage/models/{id}/adapter-runs/…` | `/amql/adapter-runs/…` (S4) |

As built, every route names the instance (`{id}`, the manager's model id), because a manager runs several; the
shadow-model routes sit under `served/{served}` to keep clear of the manager's own `start`, `stop`, `restart`
and `log`. GET, HEAD, PUT, POST, PATCH and DELETE are forwarded with the query string (so `?when=idle` works).
Bodies and answers pass through unchanged, streamed both ways. The manager's key is not passed on: the server
listens on loopback and takes these routes from this machine. An unknown id is 404 `not_found`; an instance
that is not running is started on demand, or answers 503 `model_not_running` (`model_failed` when it does not
start).

The ModelHost v2 instance (`PUT /api/v2/desired`) takes optional `adapters` (`[{name, store}]`) and `loras`
(`[{name, store, weight?}]`): a new or restarted instance comes up with that list. `store` is the adapter's
folder, resolved against the manager's config; `name` is not used, since the server names an adapter given by
its folder as the folder is, so name the folder `r-<12 hex>`.

Accept: with a manager key, an adapter can be added to and removed from a running instance through the manager
alone; with an instance key the same calls answer 401. Tested against a fake server only: the forwarding and
the generated server config have not yet run against a real `amql-server`.

### S2. A state fingerprint on every reply

`system_fingerprint` (OpenAI's field) on `/v1/chat/completions` and `/v1/responses`, in the non-streamed body
and in every stream chunk (for Responses, on the response object and on every SSE event). This server has no
`/v1/completions` route. Also `fingerprint` in `GET /v1/models/{id}` (a loaded model; an unloaded one reports
none) and in the adapters list when loaded.

`amql-<24 hex>` = the first 24 hex digits of SHA-256 over: the container identity (what cluster nodes already
compare, `TpIdentity`), then each Entail adapter in order and each LoRA sorted by name (ordinal), each as its
kind, name, payload hash (S3) and, for a LoRA, its weight. The parts are newline-separated UTF-8; a LoRA's
weight is written round-trippable (`R`, invariant culture).

It changes exactly when what the model computes with changes. Each chunk reads the current value (a cached
field, recomputed only on a change); a LoRA swap publishes the new value inside the weight swap's device turn,
so a reply that began under one state and ended under another reports the new value from the chunk where it
changed.

Accept: adding then removing an adapter returns the fingerprint to its first value; two servers with the same
container and adapters report the same value.

### S3. Adapter identity in the list

`GET /v1/models/{id}/adapters` adds to each entry `sha256`: SHA-256 (lowercase hex) over the adapter's files as
loaded, sorted ordinal by relative path (`/` separators), each contributing its UTF-8 path, a single `0` byte,
its length as 8-byte little endian, then its bytes — **leaving out the root `revision.json`**. Computed once
when the adapter is loaded, not per list call. `revision` (that file's parsed content, or null when absent,
invalid or unreadable — a bad file never fails the list) is returned with the entry. Files AMQL does not know
in an adapter's folder (`revision.json`, notes) are kept through upload, PEFT conversion, restart and container
update.

Accept: the hash of an uploaded zip's adapter equals the hash listed after the upload.

### S4. Adapter build runs

`/amql/training` runs full `train` only, and the job API takes host paths. Adapter runs live beside it, under
`--train-runs` in `DIR/.adapter-runs/<name>/`, same naming, auth, log/output paging and supervisor: one run of
either kind at a time (409 `training_busy` both ways). With `--no-train` every route answers 501
`no_training`. The run executes in a child `amql-cli --cpu adapter-run <run-dir>`, never in the server process
and with no device memory: the server writes `spec.json` (the model's container, its Entail adapters in order,
its LoRAs and weights, the inputs already rendered with its chat template) and the child reads the container
on the CPU's managed path.

| Route | Does |
|---|---|
| `PUT /amql/adapter-runs/{name}/input/{file}` | streams an input file; answers `{bytes, sha256}`; 409 `training_busy` while the run goes |
| `POST /amql/adapter-runs/{name}` | starts the run (bodies below); 201 with its state; 409 `run_exists` once it has run (delete it first). `data`, `eval`, `anchors`, `cases` and `silence` may name a Hugging Face dataset (`hf://datasets/…`, read with `hfToken` when sent) in place of an input file ([hf-datasets.md](hf-datasets.md), "On a server") |
| `GET /amql/adapter-runs` | lists all runs |
| `GET /amql/adapter-runs/{name}` | `{name, kind, state, step, total_steps, message, started, finished, over, over_fingerprint}` |
| `GET /amql/adapter-runs/{name}/log?from=N`, `/output?from=N` | as training runs: the JSONL log from a byte, the child's console lines from a line |
| `POST /amql/adapter-runs/{name}/stop` | kills it; 409 `not_running` when it is not going |
| `GET /amql/adapter-runs/{name}/files[/{path}]` | results: `adapter.zip`, `report.json`, `run.log.jsonl` (a LoRA run's training log is `trained/train.log.jsonl`) |
| `DELETE /amql/adapter-runs/{name}` | 409 `training_busy` while it goes |

`state` is `new` (inputs only), `running`, `finished`, `failed`, `stopped` or `interrupted` (the server
restarted meanwhile). A model not loaded (or not generating text) is 409 `model_not_loaded`; a container that
cannot be read is 409 `container_unreadable`. Memory is checked up front: an Entail run widens the weights to
f32 (a quantised container too) and is refused when that exceeds this host's memory budget; a LoRA run holds
them in f32 when that fits and otherwise as stored, refused only when neither fits. The refusal is 507
`insufficient_memory`.

**Entail** body:

```json
{ "kind": "entail", "over": "<model id>", "program": "program.entail.txt", "constants": {"BUDGET": "4096"},
  "cases": "cases.jsonl", "silence": "silence.txt", "chat": true, "think": false, "max_tokens": 64 }
```

`cases` and `silence` are optional; `chat` defaults to true, `think` to the model's default; `max_tokens` is 1
to 4096 (default 64), and a case may carry its own.

1. Compile against the tokenizer of the model `over` names (`entail adapter`). A compile error ends the run
   `failed` with `report.json` `{"compiled": false, "error": {"message", "line"}}` (the line the compiler
   names; it gives no column), since the model reads it and tries again.
2. Run `cases.jsonl` (`{"id", "prompt" | "messages", "expect", "must_fire"?, "max_tokens"?}`) **beside
   everything `over` serves now** (its Entail adapters in order, then this one last; its LoRAs in the weights
   at their weights), greedy. A case is `right` when the reply, trimmed, begins with `expect`, trimmed.
3. Run `silence` (a `.txt` is one prose text; a `.jsonl` gives one text a line, `{"text"}` as it is or a
   `{"prompt"|"messages"}` chat prompt) through this program alone, counting positions where it spoke or
   narrowed.

`report.json`: `{compiled, error?, cases: [{id, right, fired, must_fire, conflict, output, provenance}], right,
of, fired_when_silent_expected, silence: {positions, spoke, narrowed}, conflicts, ms_per_token}`. `provenance`
is the reply as spans `{text, source: model|narrowed|said, by}`, `by` naming the adapters whose verdict was not
silent there (this one as `this`).

**LoRA** body:

```json
{ "kind": "lora", "over": "<model id>", "data": "train.jsonl", "eval": "heldout.jsonl",
  "anchors": "anchors.jsonl",
  "arguments": ["--rank", "8", "--layers", "20,21,22,23", "--steps", "60", "--keep-best"] }
```

`arguments` passes an allow-list of `lora-train`'s options (`--layers --rank --alpha --lr --steps --eval-every
--clip --weight-decay --target-loss --seed --anchor-tokens --anchor-weight --batch --keep-best --no-decode`);
anything else, or an option without its value, is 400 `invalid_argument`. The run trains over the model's
current LoRAs (S5, `--over`, frozen at weight 1); a model serving a LoRA at another weight is refused, 409
`over_unsupported`. `report.json` is `lora-train`'s: `{layers, rank, steps, initialLoss, finalLoss, over?,
train: […], eval: […], anchors?: {of, measured, drifted, cases}}`, each case giving loss and exact match before
and after, the anchors' drift whether the model still writes its own reply to each.

`over_fingerprint` is the S2 fingerprint of `over` when the run started. Ariadne refuses a result whose
`over_fingerprint` is no longer what is live.

Data lines may give `{"messages": […], "completion"}` in place of `{"prompt", "completion"}`; the server renders
them with the model's chat template and `think` (an Entail `prompt` is rendered as a user turn when `chat`), so
Ariadne does not re-implement templates.

Accept: an Entail run with a deliberate compile error reports it; a correct one returns a zip that
`PUT …/adapters/{name}` accepts unchanged; a run named over a model serving two Entail adapters shows their
effect in the cases.

### S5. `lora-train` over existing LoRAs

`amql-cli lora-train … --over <lora-dir>[,<lora-dir>…]`: the forward pass includes those LoRAs, frozen, each
at weight 1 (the only weight `--over` takes); the trained LoRA is a further delta. S4's `"over": "<model id>"`
passes the model's current LoRAs, and is refused (409 `over_unsupported`) when any is served at another weight.
The LoRAs trained over are recorded as `trained_over` in the saved `adapter_config.json` (and `over` in
`report.json`): each one's name, path, weight 1 and file hashes, taken before training. `--over` refuses a name
listed twice, a folder that is also `--out`, and a name that would collide with the trained one.
`--weights f32|stored` chooses how the frozen weights are held: resident f32 (exact) or lean, as stored; left
out, f32 when it fits the memory budget, else lean (S10). A LoRA trained this way and added beside the ones it
was trained over gives the logits training saw (within the usual tolerance).

Accept: train B over A; serve the container with A and B; held-out loss equals the run's reported final loss.

### S6. A shadow model for testing

Already possible (`PUT /v1/models/{id}` with `path`, `adapters`, `adapters_exact`, `loras`, `"load": true`).
Answered in `docs/ariadne-self-improvement-answers.md`, no code change:

- a second id is a full, independent load — its own container, device weight buffers, KV cache, scratch and
  graphs; device memory ≈ the first id's whole footprint again. Sharing read-only weight memory between equal
  LoRA sets is not built (what it would take is outlined there); Entail differences would cost nothing to
  share, since Entail adapters run on the host, not in the weights.
- `POST /v1/models/{id}/unload` frees the engines (weights, KV cache, graphs), the adapters, the stores and the
  container; the docs record a measured 4B load/unload returning the card to its baseline each time. The model
  stays listed; unload is not `DELETE`.

Sharing is not possible today: that is the answer, not a blocker.

### S7. A LoRA change between replies

`PUT`/`DELETE …/adapters/{name}?when=idle&within_s=N`: wait until no reply is in flight for this model (new ones
wait, as during a reload), change, release. Both adapter kinds. `within_s` defaults to 30 seconds and is capped
at 300 (a larger value is clamped, not refused); a non-positive or non-numeric value is 400, and `when` with any
value other than `idle` is 400. 409 `model_busy` when it could not catch an idle window in time — nothing is
changed then (the adapters and the fingerprint stay as they were). Default (absent `when`) stays as today: the
change applies at once, between two steps.

### S8. Folding adapters into the container

Two parts.

**Bake.** `amql-cli fold <container> --lora <dir>,… --adapter <dir>,… --out <dir>` writes a new container:
LoRAs (each at weight 1) added into the stored weights as the live merge holds them (a BF16-stored matrix
rounded back to BF16 after the update), Entail adapters attached under `adapters/` in the order given, after
any already carried; every other file and tensor byte for byte, and an entry appended to `index.json`
`"folded"` (names, weights, hashes, targets, each tensor changed and its stored format). As a route:
`POST /amql/containers/{name}/fold {"model": "<id>", "adapters": ["r-…"], "as"?: "<name>"}` folds the named
adapters of those the loaded model runs now (LoRAs at the weight they are served at). With `as` another name
the result is a new container in the store (409 `container_exists` when the name is taken); without it (or
`{name}` itself) it is staged as an update of `{name}` — a complete upload, ready for `POST …/commit` with
`"update": true`, the answer's `files` and `"drop_adapters"` (409 `upload_exists` when an upload is in
progress). The answer (201) is `{object: "container.fold", name, model, from, staged, path, loras, entail,
tensors, adapters_carried, notes, files: [{path, bytes, sha256}]}`. Refused: an adapter the model does not run
(400 `adapter_not_found`),
a model not served from `{name}` or not loaded (409), and whatever the fold refuses (400 `fold_refused`): a
target stored in a quantised format (only matrices stored plainly as F32 or BF16 take a fold), a matrix of an
object with more than one representation, an Entail name the container already carries, a name given twice.

**Swap without double application.** A container update keeps the model's LoRAs over the new weights, so a
baked container plus the still-loaded adapter applies the change twice. The update's commit takes
`"drop_adapters": ["r-…"]`: the named adapters leave the models served from the container in the same step as
their weights change. Each name must be one a served model runs, and the commit must be an update of a served
container (400 otherwise, before anything moves). The guarantee is **per model**: its weights and adapter lists
change together or not at all; across models it is not all-or-nothing (reloads go first, together and
rollback-able; in-place swaps last). The answer's `model_states: [{model, state, detail?}]` says, per model,
`changed` / `reverted` / `failed`.

The answer also gives `effective_weights: [{model, unchanged, device, managed, first_difference}]` per model
(the old files with its LoRAs at their weights against the new files with those left after the drop, compared
bit for bit as each path holds them) and `effective_weights_unchanged`: true only when every model was compared
and is unchanged, false when any differs, null when none serves the container or one could not be compared
(`not_compared` says why, e.g. a model served from a `--gpu-format`-converted copy).

Accept: fold one LoRA and one Entail adapter into a served container; the adapters list no longer has them;
replies to a fixed set of greedy prompts are the same before and after (or differ only where rounding flips a
near tie, reported in the fold's `notes`).

### S9. Keeping an old container version

`POST /amql/containers/{name}/versions/{n}/retain {"until": "<ISO 8601 time>"}` keeps version `n` (the plain
folder is version 1, `{name}@n` version n) from the sweep until that time; it answers
`{version, path, retained_until, models}` (400 for a time that has passed, 404 `version_not_found`).
`DELETE …/retain` ends it at once and sweeps (the answer adds `deleted`). Retention is kept in the store's
`.retained.json`, read at each sweep, so it survives a restart. `GET /amql/containers` lists each container's
`versions: [{version, path, retained_until, models}]`.

A model goes back by a commit with `{"update": true, "revert_to": n}` and no upload: every model served from the
container onto version `n`, by the same steps as an update (a swap in place where only weights differ and LoRAs
at most leave, else a reload; a failed reload puts every model back with its old adapter lists, 422
`update_failed`). With `"drop_adapters"` as for an update, or `"adapters": [names]` — each model's whole list
after the revert, in order (not both): each name is, in turn, a LoRA the model runs now (at its weight), an
Entail adapter version `n` carries, one the model runs now, one another version carries (newest first), or a
LoRA folded into a version (its `"folded"` record's path and weight, while that folder is there); else 400
`adapter_not_found`, before anything moves. The answer (200) is `{name, path, version, bytes, files, swapped,
reloaded, outage_ms, dropped_adapters, effective_weights, effective_weights_unchanged, model_states}` — the same
fields as an update's commit, plus the `version` gone back to.

### S10. A hot LoRA on a 4-bit container

Chosen: the targeted tensors are held as stored, plainly BF16 (or F32), and the LoRA is merged into them.
`quantise`, which builds the GPTQ 4-bit copy (`{dir}-nvfp4-gptq`), rounds the routed experts and dense
projections but leaves the shared experts as stored: on a routed-expert model the shared expert's
down-projection stays BF16. `lora-train` targets exactly that (`LoraTrainer.SiteOf`: a dense FFN reaching the
residual without a post-FFN norm, or a routed FFN's shared expert whose gated output joins the experts' sum to
the residual; anything else between the down-projection and the residual is refused). No served low-rank side
path was added; the side path remains the training path's own.

One place decides what a live merge may touch (`WeightLoader.CanMergeLive`): a 2-D matrix stored plainly (no
block scales) as BF16 or F32. A BF16-stored matrix is rounded back to BF16 after the delta is added, so the
device layout never changes. A LoRA naming a 4-bit (or any quantised) tensor is refused up front, before any
weights are built: `PUT …/adapters/{name}` answers 409 `lora_target_format`; a fold of one answers 400
`fold_refused`. Not with `--gpu-format nvfp4|mxfp4`, which rounds BF16 projections at load.

A LoRA change over the same container rewrites only the device buffers it changes: the builders that read a
changed tensor are run again beside the serving weights, checked to the same size and form, and copied over
device to device in one device turn. The change answer's `changed.weights` says `"mode": "patched"` with
`buffers`, `bytes`, `tensors`, `built_ms`, `held_ms` and `not_patched` (null when patched; else why the full
path ran — a changed tensor read outside a matrix builder, a buffer that would change form, no device room).
A container update always takes the full path. Taking a LoRA out rebuilds without it, so the stored bits come
back exactly.

Training a large quantised container uses the lean working set: weights read as stored (BF16 bits, 4-bit packs,
experts and large tables from the container's memory map as used), chosen automatically when the f32 copy would
not fit the memory budget, or asked for with `--weights stored` (`--weights f32` forces the exact resident
path; either is refused when it does not fit). S4's run refuses up front with 507 `insufficient_memory` when
neither fits.

**Checked on the GPU, 2026-12-12** (RTX 5090, `Qwen4-35B-A3B-nvfp4-gptq` served with `--gpu-memory 22`, main
at `ac798ae`):

- `lora-train --layers 39 --rank 8 --steps 12 --weights stored` on the CPU chose the lean working set
  (10 GiB of weights) and took loss 5.32 to 0.08 on four examples in about four minutes.
- `PUT …/adapters/{name}` of that LoRA while serving: `mode: "patched"`, 1 tensor, 1 buffer, 2,097,152 bytes,
  device held 0.3 ms, built in 16 ms. `DELETE` the same, 0.2 ms.
- Greedy replies to three prompts changed with the LoRA in, and after the removal were the first replies again,
  token for token and log-probability for log-probability. The fingerprint changed on the add and returned on
  the removal.
- The same model loaded afresh with the LoRA gave exactly the hot-added replies and log-probabilities, and
  removing a LoRA that was there from the load gave exactly the plain replies.
- Added while a reply streamed: the stream went on, its `system_fingerprint` changed at the chunk of the
  change, and the longest gap between chunks was 70 ms (6 ms typical).
- `?when=idle&within_s=60` waited for the reply in flight (1.0 s) and then changed; `within_s=1` under a longer
  reply answered 409 `model_busy` after 1 s and changed nothing.
- On the test containers: every device weight buffer after a targeted change equals a fresh load's, by SHA-256,
  and exactly one differs from the base (`LoraPatchSwapTests`).

Not measured: tokens per second with and without the LoRA (the merge changes values, not buffers or kernels,
so none is expected), a staged or overwritten swap on this model, and a fold or a container update with
`drop_adapters` on a model this size.

### S11. Adapters on every peer

A server-level peer list — `--peers URL,…`, `AMQL_PEERS`, `"peers": [...]` at the top of `--config`, kept in
`ServerSettings`, empty (off) by default — names the other servers of a cluster. `GET /v1/models/{id}` and
each entry of `GET /v1/models` gain `container`: the container identity the fingerprint rests on
(`TpIdentity.Of`), read from the path for an unloaded model, null when it cannot be read. Two models serve
the same container exactly when these are equal and not `none/none`.

After a successful `PUT` or `DELETE /v1/models/{id}/adapters/{name}` (both kinds, `?when=idle` included),
unless the request carries `?peers=none`, the change is repeated on every peer model of that container: the
PUT sends the adapter's folder as a zip (the route's upload form; `revision.json` and unknown files kept, the
name unchanged, a LoRA's weight too) with the caller's `when`/`within_s`; the DELETE is the same call on the
peer. Every call goes with `?peers=none` (no loops) under this server's API key (the cluster shares one).
Peers are contacted in parallel, each with a timeout of 120 s plus `within_s`; one line per peer is logged.
The answer gains `peers: [{address, model, state, fingerprint?, detail?}]`: `changed` requires the peer's
reported fingerprint after the change to equal this model's new one (else `failed`, `detail` saying the
fingerprints differ); `unchanged` when the peer already ran this exact adapter or runs none of that name (a
DELETE's 404 `adapter_not_found` there counts as the wanted state); `unreachable`; `no_model`. A peer failure
never undoes the local change; the HTTP status stays what it was.

`POST /v1/models/{id}/adapters/sync` (management auth as the adapter routes) makes every peer model of the
same container carry exactly this model's adapters — Entail in this order, LoRAs at these weights; adds what
is missing, removes what is extra, replaces one whose `sha256` differs — and answers the same `peers` list.
Only on request, never at load: a restarted head must not wipe its peers. Adapters given at load (`adapters`,
`loras`) are not propagated: only changes through the routes and sync. The peer list is also the default
`nodes` of `POST /amql/update` when the body gives none. The peer client lives in
`src/Amql.Server/AdapterPeers.cs`, its HTTP sending behind a handler seam (`ServerSettings.PeerHandler`) so
tests can stand two in-process servers side by side.
### S12. A LoRA on a model spread across nodes

A distributed model takes LoRAs as a local one does, at load and while it serves; each node's shard computes
with the LoRA merged in.

**At load** (`"loras"`): the coordinator reads the LoRAs, checks them against the container and composes them
into one weight patch before the cluster forms (`ModelHost.DistributedLoraPatch`). A target held quantised is
refused there, as for a hot LoRA (S10), before any node is asked: the model waits, refused, with the reason in
its `cluster.last_error`. The cluster is formed under the patch: the coordinator's shard is built under it and
the patch goes to every node at the join, as the LoRAs' low-rank factors (`amql-lora-set-v1`); each node
composes the same patch from them, bit for bit, and slices it with its shard. A BF16 slice stays BF16 with the
update added and rounded, as on one engine. The fingerprint includes the LoRAs as for a local model.

**While it serves** (`PUT`/`DELETE …/adapters/{name}` of a LoRA): in place, no reload; `lora_fixed` is null.
Two steps: every node builds the buffers it changes beside its serving weights (only the touched buffers, else
its whole shard staged; a node that cannot declines and every node keeps the old weights, 409
`adapters_fixed`), then all of them copy their buffers in between the same two passes, in the coordinator's
device turn, so no pass runs some nodes on the old weights and some on the new. `weights.mode` is `patched` or
`staged` (summed over the nodes; `not_patched` names a node that staged and why). The fingerprint is published
in that device turn. While the workers build, the model's passes wait. A container update of a distributed model
is still not sent to the nodes: it reloads (`WeightSwapRefusal` says so).

**Entail adapters** on a distributed model run on the coordinator over tokens and logits; nothing goes to the
nodes. `entail_fixed` is null for a batched distributed model, and `PUT`/`DELETE` work as for a local one.

**Checked** (RTX 5090, two in-process nodes over loopback TCP on the one GPU, tiny fixtures, 2026-12-12):

- Formed with a LoRA over q, o, up and down of every layer: the logits equal the single engine's under the same
  LoRA (within 2e-3 of the largest logit, the distributed tests' tolerance).
- Put in while serving: both nodes `patched`; the logits are the single engine's under the LoRA. Taken out: the
  base logits bit for bit. A prepared change let go changes nothing.
- Passes run on one thread while another puts the LoRA in and takes it out six times: every pass's logits are
  the base's or the LoRA's, never a mix.
- Over HTTP, two servers spreading one model: a LoRA at load, and a LoRA put in and taken out while it serves,
  give a local server's greedy replies with that LoRA, and its fingerprint; after the removal, the plain replies
  and the first fingerprint. An Entail adapter (one that rules out a token said three times running) put in and
  taken out: the replies change and equal a local server's with that adapter, the fingerprint changes, and both
  return after the removal.
- On the CPU: the factors on the wire compose the same patch bit for bit; a distributed model given a LoRA on an
  F16-held target is refused before the backend is asked.

Not checked: two real machines (RDMA or TCP between hosts: the change's setting-up messages run on the join's
channel while the model serves, only tried over loopback); a staged change on a distributed model; Entail
adapters with a drafter on a distributed model (the fixture has none: speculation and the adapters' rewind run
on the coordinator in the same code as a local model's, so this rests on that); paged-out states across a LoRA
change on a distributed model; a production-size model.

## Questions Ariadne needs answered first

Answered under each, with how it was checked; full detail in `docs/ariadne-self-improvement-answers.md`.

1. **The model in production must take a hot LoRA** (decided by Simon, 2026-12-12: a requirement, not a
   question). `Qwen4-35B-A3B-nvfp4-gptq` already takes other hot deployments; if `lora_fixed` is not null for
   it, or its FFN down-projections (what `lora-train` targets) are stored in a format a LoRA cannot be merged
   into, that is work to do here, as package **S10**: a hot LoRA on an NVFP4 container, added and removed while
   it serves, removal restoring the previous outputs exactly, and trainable (S5) against that container. How is
   AMQL's choice (the targeted tensors held as BF16, or a served low-rank side path as
   `GenericRuntime.FfnAdapter` is in training, or another way); say which, and what it costs in memory and
   tokens per second. Report first what happens today.

   Answer: built as S10, the targeted tensors held as stored. `lora_fixed` is null for a non-distributed,
   batched CUDA chat model; a live merge keeps the device layout only for a matrix stored plainly as BF16 or
   F32 (`WeightLoader.CanMergeLive`), and a LoRA on a quantised tensor is refused up front with 409
   `lora_target_format`. `quantise` leaves the shared experts as stored, so on a routed-expert model the shared
   expert's down-projection (BF16, 2,048 × 512 ≈ 2 MiB a layer against ≈ 0.56 MiB at 4 bits) is what
   `lora-train` targets and the hot merge holds; a change rewrites only the buffers it touches, and removal
   rebuilds the stored bits exactly. Training over a large quantised container runs as stored
   (`--weights stored`) when f32 would not fit. Checked by reading `LoraTrainer.Sites.cs`,
   `WeightLoader.Merged.cs`, `QuantiseContainer.cs`, `AdapterRoutes.cs`, `GpuEngine.Patch.cs` and
   `docs/server.md`; no container index is on disk in this worktree, so the production container's stored
   formats and the tokens-per-second cost are part of the GPU verification in progress. Full detail in
   `docs/ariadne-self-improvement-answers.md`, Q1.
2. **A model spread across nodes** takes no LoRA today. Is that model one? Entail adapters run on the
   coordinator, so they are unaffected: confirm.

   Answer: a distributed model now takes LoRAs, at load and while it serves (S12): the coordinator composes
   them and every node's shard is built or changed under them, in place, all nodes switching between the same
   two passes; `lora_fixed` is null. A quantised target is refused before the cluster forms. Whether the
   production model is distributed is a live check, not observable from this worktree: `GET /v1/models/{id}`
   (its `cluster` field) or the manager's instance configuration. Entail adapters run on the coordinator
   beside the model, over its tokens and logits; added and taken out while a distributed model serves, they
   change its replies as on a local server and the fingerprint changes and returns (tested on two servers on
   one GPU; with a drafter, untested). See S12 and the answers file, Q2.
3. **Entail with the drafter.** `entail-adapter.md` lists roll-back under speculative decoding as not built;
   the changelog says adapters now rewind drafts. Which is current?

   Answer: the changelog is current; the doc was stale and has been corrected. Adapters read the token and its
   drafts while the GPU verifies and take back the drafts not kept (`IEntailAdapter.Rewind`, a 16-position
   ring; an adapter that cannot rewind that far is stepped row by row after the verify). Measured with a
   drafter and five adapters, one reply: 254–411 tok/s against 274–433 with none, the same replies
   (`CHANGELOG.md`). See the answers file, Q3.
4. **Memory**: host f32 delta per LoRA'd tensor for the layers in question, and the chain length at which it
   matters.

   Answer: one f32 delta per distinct updated tensor (rows × cols × 4 bytes), summed over all LoRAs — it does
   not grow with the chain length N. What grows with N is the stored A/B factors (rank × (rows + cols) × 4 per
   target per adapter) and the re-summing on each swap. A 2,048 × 512 down-projection's delta is 4 MiB; rank-8
   factors 80 KiB each, so N = 100 over 4 layers ≈ 31 MiB. Large tensor shapes matter more than chain length.
   See the answers file, Q4.

## Status

| | State | Notes (shape changes, commit) |
|---|---|---|
| S1 | built (tested against a fake server, not a real one) | Routes carry `{id}`; shadow model under `served/{served}`; manager key not passed on; desired-state `name` unused. 06b39f5, dcf9e07, 34a4132 |
| S2 | built (CPU-tested; fingerprint checked on the GPU, production model) | No `/v1/completions` route; fingerprint on chat completions and responses (every chunk/event), `GET /v1/models/{id}` (loaded) and the adapters list; exact hash framing given. 60874e0 |
| S3 | built (CPU-tested) | Exact framing: UTF-8 path, `0` byte, 8-byte LE length, bytes; `revision` null when absent, invalid or unreadable. 60874e0 |
| S4 | built (CPU-tested); a LoRA run with `"hot": true` trains on the serving engine (GPU-tested, docs/server.md "Hot") | Child `amql-cli --cpu adapter-run`; `GET /amql/adapter-runs` list; states `new/running/finished/failed/stopped/interrupted`; `max_tokens`; 507 `insufficient_memory`, 409 `over_unsupported`/`training_busy`/`run_exists`; compile error `{message, line}`; real report fields. 8ec4384, fbf5923 |
| S5 | built (CPU-tested) | Weight 1 only; `trained_over` in `adapter_config.json`; `--weights f32\|stored`. 10e6c65, 681794d, 5d440ea |
| S6 | answered, no code | Second id is a full independent load; sharing not built; see the answers file. |
| S7 | built (CPU-tested; checked on the GPU, production model) | A change of an adapter given by its folder must be named as the folder is (400 `invalid_adapter` otherwise). `within_s` default 30 s, capped at 300 s (clamped); other `when` values 400; timeout changes nothing. 0aa2160 |
| S8 | built (CPU-tested) | `as` is a new container name, else a staged update; per-model atomicity with `model_states` (the commit answer keeps `models` out, as before, so older clients read it unchanged); per-model `effective_weights`; `effective_weights_unchanged` true/false/null; quantised targets refused 400 `fold_refused`. 7ff6989, 8b79a7d, c311b21 |
| S9 | built (CPU-tested) | `.retained.json`; `retained_until` in the listing; `revert_to` with `drop_adapters` or a whole `adapters` list. 363dd53 |
| S10 | built (checked on the GPU, production model) | Shared-expert down-projection stays BF16 through `quantise`; 409 `lora_target_format` on a quantised target; patched-buffer swap (`weights.mode`); `--weights stored`. 3acd81f, 26a534f, 036040b, 1db751e, ac798ae |
| S11 | built (CPU-tested against a fake peer; two-server tests not yet run) | `--peers`/`AMQL_PEERS`/`"peers"` in `--config`; `container` on the model listings; PUT/DELETE repeated with `?peers=none`, per-peer states in `peers`; `POST …/adapters/sync` on request only; peers as the default update `nodes`. |
| S12 | built (GPU-tested on loopback, tiny fixtures; not on two machines) | LoRAs on a distributed model at load (composed on the coordinator, sent as factors) and while serving (prepare on every node, apply between two passes); `lora_fixed` null; container update still reloads; Entail adapters tested on a distributed model. 1cda54e, 65201e5, a20c008 |
| Q2–Q4 | answered | |

## Coordination

- This file is the contract. A shape that changes is changed here first, with a line in the status table.
- Ariadne's side builds against a fake of these routes until a package is marked built, then runs a live test
  gated on `ARIADNE_AMQL_LIVE` (the existing variable: `http://host:port/v1|model`).
- Nothing here may change the behaviour of a server that is not asked for it: every addition is a new route, a
  new optional field or a new option.
