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
   discuss its nouns. Requests are unique across all splits. Whole domain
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
- Training runs only as a separate process that loads its own copy of the
  model. It cannot yet borrow the engine of a running `amql-server`, the
  way in-server `lora-train` does.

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
