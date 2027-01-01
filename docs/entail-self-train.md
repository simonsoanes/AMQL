# Entail self-train

`amql-cli entail self-train` teaches a model which of its own Entail programs a
request needs, when to ask for a fact that is missing, and when to leave a
request alone. It is a training approach like distillation, except that the
teacher is the program itself. Every example is produced and checked by
functional code. No model writes or judges data. The model only appears as
the student.

```powershell
& bin/win-x64/Release/amql-cli.exe --gpu --max-context 512 entail self-train containers/Qwen4-35B-A3B-nvfp4-gptq --program scripts/entail/reasoning/goal-stack.entail.txt,scripts/entail/reasoning/answer-lock.entail.txt,scripts/entail/memory/ledger.entail.txt --out obj/entail-self-train/pilot-01 --device --weights stored
```

**Running models are reused.** Before loading anything, self-train asks a
running amql-server for its models. That is `--server`, else `AMQL_SERVER`,
else `http://127.0.0.1:8000`, with `--api-key` or `AMQL_API_KEY`. If a
loaded model has the same container identity as the given container, the
candidate is trained there as a hot adapter run on the engine it serves
from, and nothing is loaded a second time. The run scores dev and test at
its first and last step only (`--eval-every` equals `--steps`), so the
test chooses nothing. Use `--model` to pick among several copies, and
`--local` to always load the model here.

**From the server API alone.** Upload the programs and their interfaces as
run inputs, then start a `self-train` adapter run:

```powershell
curl.exe -X PUT -H "Authorization: Bearer $key" --data-binary "@scripts/entail/memory/ledger.entail.txt" http://127.0.0.1:8000/amql/adapter-runs/st1/input/ledger.entail.txt
curl.exe -X PUT -H "Authorization: Bearer $key" --data-binary "@scripts/entail/memory/ledger.interface.json" http://127.0.0.1:8000/amql/adapter-runs/st1/input/ledger.interface.json
curl.exe -X POST -H "Authorization: Bearer $key" -H "Content-Type: application/json" -d '{"kind":"self-train","over":"chat","programs":["ledger.entail.txt"]}' http://127.0.0.1:8000/amql/adapter-runs/st1
```

The server generates the data in-process (functional, a few seconds),
using the served model's own container. A program that cannot be taught is
refused with 400 and the inspection output. The candidate then trains hot
beside requests. The body also takes `interfaces` (input names, otherwise
`<name>.interface.json` beside each program), `seed`, `train_count`,
`dev_count`, `test_count` and lora-train `arguments`. When the run
finishes, `GET …/files/report.md` holds the sealed test before and after,
and `adapter.zip` holds the candidate. It is not loaded: `PUT
/v1/models/{id}/adapters/{name}` is a separate decision. The generated
data are under `…/files/self-train/`.

Add `--data-only` to stop after generation. Run the same command again to
resume. If the programs, interfaces, tokenizer, template or settings have
changed, the run refuses the old `--out`.

## Stages

1. **Inspect.** Each program is compiled with the target's tokenizer and
   classified. A *callable* program writes an answer. A *controller* masks,
   prefers, repeats or bans tokens, and is refused with a reason, because it
   shapes the reply and answers nothing. A *silent* program is also refused.
   The interpreter explores the input space breadth first, keeping one state
   per distinct last row, and records which inputs produce answers. The
   interface file is then checked against the program. Every token its
   encodings produce must be one the program reads, and each event followed
   by the query must produce an answer. The results go to `contracts.json`.
   A callable program without an interface gets a skeleton in
   `interfaces/`, filled in with what exploration found.
2. **Generate.** Histories are built from the interface's typed events, then
   encoded and executed. The program's own output is recorded as the answer.
   Positives that land in an invalid state are rejected (for example `X`
   from an empty stack). Clarifications remove the required facts, and the
   reduced history must then fail to produce a valid answer. If it still
   produces one, "required" was wrong and the case is rejected. Normal-handling
   cases quote the same material for translating, proofreading or copying, or
   discuss its nouns. Each clarification also leaves its complete twin, the
   same story with the missing fact, as a positive in the same split. The
   student therefore sees minimal pairs that differ only in that fact.
   Clarify has weight 1.5 against 1 for each program. Requests are unique across all splits. Whole domain
   families are held out for dev and test. Labels are single tokens, checked
   after the real rendered prompt so they cannot merge with its end. Prompts
   use the model's own chat template, with descriptions in varied order.
3. **Train.** `lora-train` runs on `train.jsonl` and is monitored on
   `dev.jsonl`. Defaults follow the pilot: rank 8, alpha 16, lr 0.001,
   80 steps, batch 4, Rowan (Adam in the pilot; Rowan the default since
   2027-01-01, `--optimizer adam` for the pilot's). The candidate goes to `candidate/` and is never
   installed, baked or registered.
4. **Sealed test.** The test set is scored with zero-step runs, once on the
   unchanged model and once with the candidate over it. `report.md` holds
   confusion matrices, false activations on ordinary requests, incomplete
   requests that would have executed, and each answer that changed.

## Interface files

An interface sits beside its program (`ledger.entail.txt` →
`ledger.interface.json`), or is passed with `--interface`. It is declarative.
Encodings are literal text with `{value}` placeholders, and nothing in the
file is evaluated.

| Field | Meaning |
|---|---|
| `program`, `label`, `description` | Program name as compiled, its class name, and the one line the student sees |
| `frame`, `query.encode` | Tokens that open a frame and ask for the answer |
| `values` | Named integer ranges, e.g. `"n": [1, 5]` |
| `events[]` | `role`, `encode`, `phrases`; `required` (needed for an answer), `position: "first"`, `once` |
| `query.phrases` | How people ask for the answer |
| `domains[]` | Scenario families (the split unit) and the words their phrases use, e.g. `item`, `who` |
| `invalid` | Outputs that mean "no valid answer", which never become a positive |
| `length`, `noise` | Events per history; optional distractor sentences |
| `needs` | Optional: what a request must state, shown after the description ("needs the starting amount") so a request without it can be told apart |
| `const` | Optional: constants the program is checked with, as `--const` takes them. The Qwen4 adapters ask the model before they answer; `"SAY=1"` makes them say the answer outright, as `entail run` and their tests do |

Interfaces exist for `ledger`, `goal-stack` and `answer-lock`, and for the six
Qwen4 adapters: `calculator`, `calendar`, `programmer`, `boolean`, `brackets`
and `reverse` (all in `scripts/entail/`). To be found by `--self-train` or a
self-train call with no programs, an interface is copied into the adapter's
folder as `program.interface.json`.

Programs that read free text, like the Qwen4 ones, needed the checks loosened
(2026-12-26):

- A program that emits or votes is callable even when it also prefers or masks.
  Its preferences count as said. A program that only prefers or masks is still
  a controller and is refused.
- Words a program passes over are allowed. An event or query whose tokens the
  program reads none of is still a problem.
- The check repeats an event up to the shortest history the interface allows,
  and tries several value fillings (middle, highest, lowest, alternating).
- Duplicate detection keeps symbols, so bracket strings are told apart.
- Numbers are spelled as words only where they stand alone (never `0xthree`).

## Not done yet

- Only the `association` profile is built: program, clarify or normal. The
  `extract` profile (typed events with evidence references) and an offline
  `try` path come next. The records already carry the typed events, their
  encodings and the evidence spans.
- The brief asks for the frozen model to propose contracts and paraphrase
  requests. Here, by choice, that work is functional and comes from
  interface files. Model paraphrasing could be added as an optional pass,
  with each paraphrase re-checked against the typed facts.

## First pilot (2026-12-26, local 5090)

`obj/entail-self-train/pilot-01` used Qwen4-35B-A3B-nvfp4-gptq with the
three programs above and the default settings: 44 train, 12 dev, 36 sealed
test, 80 steps, layer 39. The whole run, including three model loads, took
about 2 minutes. Dev went from 9/12 to 10/12.

| Sealed test | Unchanged | Candidate |
|---|---:|---:|
| All | 18/36 | 21/36 |
| Goal stack | 3/7 | 7/7 |
| Answer lock | 3/7 | 5/7 |
| Ledger | 4/6 | 2/6 |
| Clarify | 0/6 | 1/6 |
| Normal | 8/10 | 6/10 |
| Ordinary requests sent to a program | 2/10 | 1/10 |
| Incomplete requests sent to a program | 3/6 | 5/6 |

7 answers were fixed and 4 broken. The overall gain comes from the goal
stack and the answer lock. Ledger got worse, and more incomplete requests
would now execute: 5/6, up from 3/6. Treat this as a mixed result, not a
gain. Clarification is the weak point, as in the hand-written pilot.
Removing the opening count still leaves a request that reads like a
complete ledger task. Next steps are more clarification examples and
minimal pairs that differ only in the missing fact. The unchanged model
often answered with something other than one letter ("**G**", or a letter
followed by an explanation). Those replies count as wrong, as in the
trainer's exact check.

## Second pilot: minimal pairs, needs, clarify weight 1.5

These are the same three programs and settings as before. The sealed test
now holds 9 clarify and 9 normal cases (from 6 and 10), so the
denominators differ from the first pilot.

| Sealed test | Qwen4 unchanged | Qwen4 candidate | 0.8B unchanged | 0.8B candidate |
|---|---:|---:|---:|---:|
| All | 20/36 | 27/36 | 13/36 | 16/36 |
| Goal stack | 3/6 | 4/6 | 1/6 | 6/6 |
| Answer lock | 3/6 | 5/6 | 6/6 | 0/6 |
| Ledger | 6/6 | 4/6 | 4/6 | 1/6 |
| Clarify | 0/9 | 7/9 | 0/9 | 0/9 |
| Normal | 8/9 | 7/9 | 2/9 | 9/9 |
| Ordinary requests sent to a program | 0/9 | 0/9 | 5/9 | 0/9 |
| Incomplete requests sent to a program | 5/9 | 2/9 | 9/9 | 9/9 |

Qwen4 was loaded locally, since no server served it. Clarification is
now the largest gain, and fewer incomplete requests would execute
(2/9, against 4/6 in the first pilot). The ledger lost 2 of 6. The 0.8B
was trained hot on the running local server in under a minute. It
collapsed: every program request and every clarification became "goal
stack". With the first pilot's data the same settings gave it 26/36. These
settings do not suit the 0.8B with this data. Its learning rate and
layers need their own tuning.

## Sweep (2026-12-26, one hour, 70 trials)

Each trial trained hot on a Qwen4-35B-A3B served locally (`--server`),
about 35 s per trial. Every trial was judged on the same fixed reference
requests (`--eval-records`): 90 dev and 36 test, generated once with seed
999. Each trial rendered them in its own prompt format, and their families
are held out of training. Choices were made on dev only. The test was read
once, for the finalists. The driver is
[self_train_sweep.mjs](../scripts/entail/self_train_sweep.mjs).
Seed-to-seed noise is about ±3 of 85.

| Pathway | Effect on Qwen4 dev |
|---|---|
| No `needs` hint | Much worse: 46 against 62 to 68 (clarify 3/18) |
| One layer (39) instead of the server's bake layers | Worse: 58 |
| Fixed description order instead of shuffled | **Best single change: 76 to 79** |
| Normal weight 2.5 | Fixes ordinary requests (21 to 22 of 22, 0 to 1 sent to a program) |
| More data with proportionally more steps (200/240, 300/360) | Up again, to 79 to 82 of 84 |
| More data without more steps | Worse |
| Clarify weight 1 or 2.5, twins off, noise 0 or 0.5, quoted share 0.9, lr, rank | Within noise |

The new defaults are fixed order, 300 training requests, 360 steps and
normal weight 2.5. Clarify weight stays 1.5, with twins and `needs`.

| Sealed test (35 to 36) | All | Clarify | Incomplete sent to a program | Ordinary sent to a program |
|---|---:|---:|---:|---:|
| Unchanged Qwen4 | 18 to 23 | | | |
| Old defaults, 3 seeds | 23, 29, 28 | 4/9, 7/9, 7/9 | 3, 2, 1 | 2, 1, 1 |
| **New defaults, 3 seeds** | **33, 34, 33** | 6/8, 8/8, 8/8 | 2, 0, 0 | 0, 0, 0 |

The 0.8B no longer collapses with the new recipe: sealed test 30/35
against a base of 9. With lr 1e-4 one seed reached 34/35, but another
fell to 27/35 with clarify 0/8. Clarify weight 2.5 gave clarify 8/8 but
broke ledger and answer lock on one seed. The 0.8B is not settled. Its
clarify result flips between seeds, and it needs its own sweep (lr 1e-4,
more seeds, perhaps more steps).

## The routine (one call, or none)

A routine is one adapter run, `"kind": "self-train"`, that needs nothing
but a server. A hosted agent starts it with a single POST, or the server
starts it by itself (`--self-train auto|load`). It works like this:

1. **What to teach.** The programs and interfaces sent as run inputs. If
   none are sent, the model's own Entail adapters that have a
   `program.interface.json` beside `program.entail.txt` are used.
2. **Data from the programs alone.** One data set per seed (default
   `[1234, 2, 3]`). All of them are scored on the first seed's 90 dev and
   36 test requests.
3. **Recipes in rounds.** Each seed is trained hot on the served model.
   The first round uses the swept recipe. If no candidate reaches **70% in
   every class on dev**, the next round runs: `--lr 0.0003`, then
   `--lr 0.0001 --steps 720`. Send `rounds` to replace them.
4. **Choice on dev.** The winner is the best dev score among candidates
   that clear the dev floor. Ties go to the one that sends the fewest
   incomplete, then ordinary, requests to a program.
5. **The gate, read once.** The winner is judged on the sealed test
   against the unchanged model. It must beat the unchanged model by at
   least 5%, lose no class by more than one, send no more incomplete or
   ordinary requests to a program, and reach **50% in every class**. Send
   `gate` to change these.
6. **Result.** `routine.json` holds every candidate's dev score per class,
   the test before and after, the decision and its reasons. `adapter.zip`
   is the winner. With `"load": true` (or an adapter name), a winner that
   passes is loaded when the model is idle.

The automatic loop (`--self-train auto`) looks every
`--self-train-every` seconds (600 by default). It starts a routine over an
idle model when what that model would teach (programs, interfaces,
container) differs from its last routine. A marker under
`.self-train-auto/` stops a refused or failed routine from repeating.
`auto` keeps the candidate without loading it; `load` loads one that
passes.

**Do not use `load` on production yet.** Serving does not read the
learned label: nothing at inference asks the model which program to use
and then switches it on. The LoRA applies to every reply until that
exists.

### Results (2026-12-26, all over the server API)

| Model | Rounds | Sealed test | Time |
|---|---|---:|---:|
| Qwen4-35B-A3B, seeds 1234/2/3 | 1 | 22 → 34/36 | 2 min 44 s |
| Qwen3.5-0.8B, 5 seeds | 2 (lr 3e-4) | 9 → 35/36 | about 9 min |
| Qwen3.5-0.8B, automatic, nothing sent | 2 (lr 3e-4) | 9 → 35/36, loaded | 4 min 56 s |

With the first recipe the 0.8B left one class behind on every seed
(ledger on four, clarify on one). It answers "missing a fact" for complete
ledger requests. Before the floors existed, a 29/36 candidate with ledger
at 0/5 passed the gate. Before the dev margin, a candidate at ledger 7/13
on dev was chosen and fell to 2/5 on the test (refused). With both floors
the second recipe gives three of five seeds at 85-86/90 dev. The same
seeds give the same scores: the API run and the automatic run match to the
request.

## Serving: the router

With `"load": true`, a routine whose candidate passes makes it the
model's **router**. The router is not merged into the weights; it is
loaded beside them, as dynamic adapters are. It is kept in the container
under `adapters/models/<id>/router/` and served again after a restart.

Before each chat reply, the server asks the trained question, through the
router only: one greedy token, rendered exactly as in training, with no
Entail adapter running. The answer decides which programs run for that
reply:

- **A program:** only that Entail adapter runs. The router matches it by
  the interface's label or program name, or the folder it was found in.
- **Clarify:** no Entail adapter runs.
- **Normal:** every adapter runs, as without routing. On DGX-01 (2026-12-26) a
  plain `48291 * 9173` and a days-between question were routed normal, since
  the interfaces never phrase them so; when normal ran none, the calendar
  adapter's 2921 days was lost. A miss now costs nothing.
- **Not a label:** every adapter runs, as before routing.

The question is a separate read of the request, and the reply reuses none of it. So a request whose routing
prompt is over 2,048 tokens is not asked: it goes unrouted and every adapter runs, as for normal (before
2026-12-27 an 80,000-token message was read twice, 25 s each on a DGX node). The answer for a request is
remembered, so the steps of an agent's turn, which all carry the same user message, ask once.

The reply itself runs on the weights alone. The `X-Amql-Entail-Route`
response header names the choice. `"entail_route": false` in a request
skips routing. `GET /v1/models/{id}/router` shows the router, and
`DELETE` turns routing off.

**Live check, 2026-12-26 (0.8B):** with nothing uploaded, one POST
(`{"kind":"self-train","over":"small","load":true}`) passed at
9 → 35/36, and the router was serving within 5 minutes. Ten hand-written
requests, none of them generated, routed 8/10. The misses: a nested
interruption sent to clarify, and an apples request with no starting
count sent to ledger. The routing step costs about 40 to 180 ms a reply.
It skips prefix reuse, because the request runs a LoRA.

These three programs gave **the same replies with routing as without**
on those requests. Routing chooses correctly, but these programs do not
change plain chat replies on such requests, so the gain will show only
with programs that steer the reply.
