# Changes for Ariadne's model self-improvement (definition, 2026-12-12)

Status: **requested, not built.** Written from the Ariadne side after reading this repository's docs and source
at commit `5248734`. Shapes below are proposals: where the code suggests a better one, change it here and say so
in the status table, because Ariadne builds its client from this file.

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
| `PUT /v1/manage/models/{id}`, `POST …/load`, `POST …/unload` | the model routes, for the shadow id (S6) |
| `/v1/manage/containers/…` | `/amql/containers/…` |
| `/v1/manage/adapter-runs/…` | S4 |

Bodies and answers pass through unchanged (zip uploads streamed, not buffered). The ModelHost v2 instance
(`PUT /api/v2/desired`) gains optional `adapters` and `loras` (`[{name, store, weight?}]`): a new or restarted
instance comes up with exactly that list.

Accept: with a manager key, an adapter can be added to and removed from a running instance through the manager
alone; with an instance key the same calls answer 401.

### S2. A state fingerprint on every reply

`system_fingerprint` (OpenAI's field) on `/v1/chat/completions`, `/v1/completions` and `/v1/responses`, in every
stream chunk and in the non-streamed body, and as `fingerprint` in `GET /v1/models/{id}` and in the adapters
list.

`amql-<24 hex>` = SHA-256 over: the container identity (what cluster nodes already compare), then each Entail
adapter in order and each LoRA sorted by name, as `kind`, `name`, payload hash (S3) and, for a LoRA, `weight`.

It changes exactly when what the model computes with changes. A reply that began under one state and ended
under another (a LoRA swapped mid-reply) reports the new value from the chunk where it changed.

Accept: adding then removing an adapter returns the fingerprint to its first value; two servers with the same
container and adapters report the same value.

### S3. Adapter identity in the list

`GET /v1/models/{id}/adapters` adds to each entry `sha256`: the hash of the adapter's files as loaded, sorted by
relative path, each as path, length and bytes, **leaving out `revision.json`**. Files AMQL does not know in an
adapter's folder (`revision.json`) are kept through upload, PEFT conversion, restart and container update, and
`revision` (that file's parsed content, or null) is returned with the entry.

Accept: the hash of an uploaded zip's adapter equals the hash listed after the upload.

### S4. Adapter build runs

`/amql/training` runs full `train` only, and the job API takes host paths. Add runs beside it, under
`--train-runs`, same naming, auth and one-at-a-time rule (one adapter run and one training run may not overlap
either):

| Route | Does |
|---|---|
| `PUT /amql/adapter-runs/{name}/input/{file}` | streams an input file; answers `{bytes, sha256}` |
| `POST /amql/adapter-runs/{name}` | starts the run (bodies below) |
| `GET /amql/adapter-runs/{name}` | `{name, kind, state, step?, total_steps?, message?, started, finished?, over_fingerprint}` |
| `GET /amql/adapter-runs/{name}/log?from=N`, `/output?from=N` | as training runs |
| `POST /amql/adapter-runs/{name}/stop` | kills it |
| `GET /amql/adapter-runs/{name}/files[/{path}]` | results: `adapter.zip`, `report.json`, the log |
| `DELETE /amql/adapter-runs/{name}` | |

**Entail** body:

```json
{ "kind": "entail", "over": "<model id>", "program": "program.entail.txt", "constants": {"BUDGET": "4096"},
  "cases": "cases.jsonl", "silence": "silence.txt", "chat": true, "think": false }
```

1. Compile against the tokenizer of the model `over` names (`entail adapter`). A compile error ends the run
   `failed` with the compiler's message and position in `report.json`, since the model reads it and tries again.
2. Run `cases.jsonl` (`{"id", "prompt" | "messages", "expect", "must_fire": true|false}`) **beside everything
   `over` serves now** (its Entail adapters in order, then this one last; its LoRAs in the weights), greedy.
3. Run `silence` (prose, and optionally chat prompts) and count positions where this program spoke or narrowed.

`report.json`: `{compiled, error?, cases: [{id, right, fired, conflict, output, provenance}], right, of,
fired_when_silent_expected, silence: {positions, spoke, narrowed}, conflicts, ms_per_token}`.

**LoRA** body:

```json
{ "kind": "lora", "over": "<model id>", "data": "train.jsonl", "eval": "heldout.jsonl",
  "anchors": "anchors.jsonl",
  "arguments": ["--rank", "8", "--layers", "20,21,22,23", "--steps", "60", "--keep-best"] }
```

`arguments` passes an allow-list of `lora-train`'s options (`--layers --rank --alpha --lr --steps --eval-every
--clip --weight-decay --target-loss --seed --anchor-tokens --anchor-weight --batch --keep-best --no-decode`);
anything else is 400 `invalid_argument`. Depends on S5. `report.json` is `lora-train`'s summary (loss and exact
match before and after, per case, for train and eval) plus the anchors' drift.

`over_fingerprint` is the S2 fingerprint of `over` when the run started. Ariadne refuses a result whose
`over_fingerprint` is no longer what is live.

Data lines may give `{"messages": […], "completion"}` in place of `{"prompt", "completion"}`; the server renders
them with the model's chat template (and `chat`/`think` as the model's defaults), so Ariadne does not
re-implement templates.

Accept: an Entail run with a deliberate compile error reports it; a correct one returns a zip that
`PUT …/adapters/{name}` accepts unchanged; a run named over a model serving two Entail adapters shows their
effect in the cases.

### S5. `lora-train` over existing LoRAs

`amql-cli lora-train … --over <lora-dir>[,<lora-dir>…]`: the forward pass includes those LoRAs (at weight 1),
frozen; the trained LoRA is a further delta. S4's `"over": "<model id>"` passes the model's current LoRAs.
A LoRA trained this way and added beside the ones it was trained over must give the logits training saw
(within the usual tolerance).

Accept: train B over A; serve the container with A and B; held-out loss equals the run's reported final loss.

### S6. A shadow model for testing

Already possible (`PUT /v1/models/{id}` with `path`, `adapters`, `adapters_exact`, `loras`, `"load": true`).
What is asked for:

- a documented statement of device memory needed for a second id of the same container, and whether the two
  can share read-only weight memory when their LoRA sets are equal (Entail differences cost nothing);
- `POST /v1/models/{id}/unload` freeing it fully (as measured for the 4B).

If sharing is not possible that is an answer, not a blocker.

### S7. A LoRA change between replies

`PUT`/`DELETE …/adapters/{name}?when=idle&within_s=N`: wait until no reply is in flight for this model (new ones
wait, as during a reload), swap, release. 409 `model_busy` when it could not within `N` seconds. Default
(absent) stays as today.

### S8. Folding adapters into the container

Two parts.

**Bake.** One command that writes a new version of a container with a list of adapters made part of it:
LoRAs added into the stored weights (in the stored format, rounding as the live merge does), Entail adapters
attached (`adapters/`, in the order given, after any already carried). As a job:
`amql-cli fold <container> --lora <dir>,… --adapter <dir>,… --out <dir>`, and as
`POST /amql/containers/{name}/fold {"model": "<id>", "adapters": ["r-…"], "as": "<new name or version>"}` using
that model's loaded adapters.

**Swap without double application.** A container update keeps the model's LoRAs over the new weights, so a
baked container plus the still-loaded adapter applies the change twice. The update's commit takes
`"drop_adapters": ["r-…"]`: the named adapters leave the model's lists in the same step as the swap or reload.
Either both happen or neither.

Report in the commit's answer whether the effective weights were bit-identical before and after
(`"effective_weights_unchanged": true|false`), since Ariadne skips nothing on true but wants to record it.

Accept: fold one LoRA and one Entail adapter into a served container; the adapters list no longer has them;
replies to a fixed set of greedy prompts are the same before and after (or differ only where rounding flips a
near tie, reported).

### S9. Keeping an old container version

`POST /amql/containers/{name}/versions/{n}/retain {"until": "<time>"}` and `DELETE …/retain`: a retained version
is not swept. `GET /amql/containers` lists versions with `retained_until`. A model can be pointed back at a
retained version by a container update naming it (`"revert_to": n`), with `drop_adapters`/an explicit adapter
list.

## Questions Ariadne needs answered first

Write the answers under each, with how it was checked.

1. **Does the model in production take a hot LoRA?** `Qwen4-35B-A3B-nvfp4-gptq`: is `lora_fixed` null for it?
   Which of its tensors can take one (BF16-stored only)? `lora-train` targets FFN down-projections; are those
   stored in a format a LoRA can be merged into? If not, what is the cheapest way: those tensors stored as BF16,
   or a served low-rank side path (as `GenericRuntime.FfnAdapter` in training) instead of a merge?
2. **A model spread across nodes** takes no LoRA today. Is that model one? Entail adapters run on the
   coordinator, so they are unaffected: confirm.
3. **Entail with the drafter.** `entail-adapter.md` lists roll-back under speculative decoding as not built;
   the changelog says adapters now rewind drafts. Which is current?
4. **Memory**: host f32 delta per LoRA'd tensor for the layers in question, and the chain length at which it
   matters.

## Status

| | State | Notes (shape changes, commit) |
|---|---|---|
| S1 | requested | |
| S2 | requested | |
| S3 | requested | |
| S4 | requested | |
| S5 | requested | |
| S6 | requested | |
| S7 | requested | |
| S8 | requested | |
| S9 | requested | |
| Q1–Q4 | open | |

## Coordination

- This file is the contract. A shape that changes is changed here first, with a line in the status table.
- Ariadne's side builds against a fake of these routes until a package is marked built, then runs a live test
  gated on `ARIADNE_AMQL_LIVE` (the existing variable: `http://host:port/v1|model`).
- Nothing here may change the behaviour of a server that is not asked for it: every addition is a new route, a
  new optional field or a new option.
