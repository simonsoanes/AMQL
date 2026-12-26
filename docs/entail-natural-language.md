# Recognizing Entail tasks in everyday language

## What to teach

The [first experiments](ariadne-entail-handover.md) showed that a generated
command could look plausible and still lose an operand. The exact parser
recognized only a narrow grammar. For free text, separate three questions.

1. What is the user trying to find out? Classify the request into a candidate
   operation, a clarification or an ordinary reply.
2. Which events actually happened, to which objects, and in what order?
   Represent each event with its action and a reference to the relevant words
   in the request. Keep negation, corrections, actors and time order explicit.
3. Can a supported helper faithfully represent all required events? If yes,
   compile and run privately. Otherwise ask for a missing fact or use the
   normal model. Never inject generated commands into ordinary conversation.

### Example

“I was fixing the roof when the sink leaked. Halfway through fixing the
sink I answered the door. The visitor has gone. What was I doing just before?”

A candidate stack trace is start roof, suspend for sink, suspend for door,
finish door. The host assigns temporary IDs to those activities, checks the
nesting and maps the returned ID back to “fixing the sink”. If the question
asks which job is most urgent, the stack does not answer it. If the visitor
has gone but the user explicitly says they went back to the roof, a last-in
first-out assumption may be wrong. Do not silently discard that exception.

## Research translated into engineering choices

- Train when to ask for clarification and when to leave the request alone.
  These decisions are distinct from picking a tool. [When2Call](https://arxiv.org/abs/2504.18851)
- Keep the precise grammar for supported inputs and evaluate a learned
  semantic parser for other phrasing. [Shaw et al.](https://arxiv.org/abs/2010.12725)
- Generate data from known event histories, execute each candidate and
  independently verify that the paraphrase preserves its meaning.
  [APIGen](https://arxiv.org/abs/2406.18518)
- Limit output syntax during decoding, and verify meaning separately.
  A well-formed debit can still have the wrong amount. [PICARD](https://aclanthology.org/2021.emnlp-main.779/)
- Hold out whole situations and operation combinations. Changing only the
  digits can hide poor generalization. [COGS](https://arxiv.org/abs/2010.05465)

## Local association pilot

The [generator](../scripts/entail/intent_pilot.mjs) uses hand-written English
examples. Users do not supply operation codes or fixed question endings.
The internal classifier prompt lists five choices. S means nested context,
V means an authoritative value, L means a changing quantity, Q means clarify
and N means normal handling. They are candidate labels, never authorization
to act. This test measures one label per prompt, not multi-turn performance,
autonomous tool execution or accuracy of the eventual natural-language answer.

The local RTX 5090 used Qwen4-35B-A3B-nvfp4-gptq, stored weights, a rank-8
LoRA on the last layer, alpha 16 and Adam. The before and after examples use
the same internal prompt. There is no best-checkpoint selection. The 36
evaluation examples were monitored during training, so a subsequent design
needs a separate untouched test set. The labels reflect a single author's
interpretation and some everyday scenarios admit multiple readings.

```powershell
$d = "obj/intent-$(Get-Date -Format yyyyMMdd-HHmmss)"
node scripts/entail/intent_pilot.mjs $d
& bin/win-x64/Release/amql-cli.exe --gpu --max-context 512 lora-train containers/Qwen4-35B-A3B-nvfp4-gptq --data "$d/train.jsonl" --eval "$d/test.jsonl" --out "$d/run" --device --weights stored --rank 8 --alpha 16 --lr 0.001 --steps 80 --batch 4 --grad-checks 0 --eval-every 40 --target-loss 0
```

### Results

The original local reports are in `obj/q4-cognition/intent-v1/run`.
The 44 training items supplied exactly 44 supervised label tokens. The
evaluation score went from 24/36 to 29/36 at step 40 and 30/36 at step 80.
Evaluation loss went from 1.1298 to 0.6422. Training finished at 42/44.

| Intended decision | Original | Step 80 |
|---|---:|---:|
| Nested context | 3/6 | 5/6 |
| Authoritative value | 3/6 | 6/6 |
| Changing quantity | 6/6 | 6/6 |
| Clarify | 1/6 | 1/6 |
| Ordinary handling | 11/12 | 12/12 |

Six incorrect labels became correct and no correct label became incorrect.
However, Q5 moved from normal handling to a tool candidate despite missing
information. Across all six incomplete requests, candidate selections rose
from four to five. For example the model identified the passenger-count
task but lacked the initial count. Of 22 final tool candidates only 17
matched a complete request. The learned classifier is not a sufficient
execution gate. Keep this LoRA offline.

## Next experiment

Use minimal pairs that change the desired operation while preserving the
nouns and numbers. “Three got off the bus” could lead to a count, a request
for the initial passenger count, a translation, or a question about grammar.
Include unsupported arithmetic, repeated numbers, hypothetical events,
quoted commands, interruptions resolved out of order and conflicting sources.
Keep the normal model as the default for unsupported cases.

For extraction, number the clauses and candidate quantities in trusted host
code. Train the model to select the event type and reference those indices.
Reject nonexistent references, missing events, unsupported operations, mixed
units and inconsistent state. This catches invented quantities but cannot
prove the model selected the right reference. Score event order, operand
identity, final answer, fallback coverage and false execution separately.
Require a direct Qwen4 comparison on the same questions and a repeat of the
copy regression tests. No production path should use the pilot automatically.
