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
   80 steps, batch 4, Adam. The candidate goes to `candidate/` and is never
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

Interfaces exist for `ledger`, `goal-stack` and `answer-lock`. The tests also
cover a program with a different grammar (no frame, no digits). It needed no
code change.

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
