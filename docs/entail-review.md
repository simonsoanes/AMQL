# Ariadne review and evidence helpers

Experimental local programs. They are not installed on a server. A valid
frame in quoted text can force a token in a global adapter stack. Use an
isolated interpreter or temporary adapter session on trusted inputs only.
Every frame starts with @ and a two-character tag, consumes triples
(opcode, key a–d, digit), and ends with a 9 query. The next token is the
result. X means unavailable or invalid. New frames reset all state.

## Self-improvement

Unless noted, opcode 1 writes the given field and 9a0 asks for the result.
Comparisons require a common scale. The one-digit values and local IDs are
deliberate limits. Reject out-of-range inputs rather than rounding, wrapping
or mapping unrelated objects to the same ID.

| Tag | Program | Inputs and answer |
|---|---|---|
| 3E | error-classify | a expected, b observed, c outcome (0 reply, 1 timeout, 2 malformed, 3 absent). Returns 0 pass, 1 mismatch, 2 timeout, 3 malformed, 4 absent. b needed only for a reply. d metadata ignored. |
| 3R | regression | a baseline, b proposed score. Returns 0 worse, 1 equal or 2 better. Higher is better. |
| 3C | coverage | 1 require key, 2 exercise key, digit ignored. 9a0 asks if all required categories ran, 9a1 counts gaps, 9k2 checks required key k. Duplicates count once. |
| 3I | invariants | a lower, b upper, c measurement. 1 inside inclusive interval, 0 outside, X inverted bounds. |
| 3A | adapter-conflict | a,b trigger IDs and c,d override IDs. 9a0 detects equal triggers with different outputs. 9a1 checks trigger equality alone. Does not analyze partial overlap between arbitrary programs. |
| 3T | experiment | a hypothesis ID, b trial ID, c minimum, d observed. 9a0 tests the minimum. 9k1 reads field k. One trial per frame. |
| 3L | entail-lint | 1 declare, 2 read, 3 begin, 4 end. Key identifies symbol. Digit ignored. 0 clean, 1 duplicate, 2 undefined, 3 extra end, 4 unclosed. Checks a supplied trace in a single symbol namespace. Use the actual compiler for full syntax. |
| 3P | promotion | a score floor, b actual score, c regression cap, d actual regressions. 1 meets both inclusive conditions. Advisory only, never performs deployment. |

Example for a score of 8 against a floor of 7 with two losses against a cap
of one. The final emitted digit is 0, indicating failure.

```powershell
& bin/win-x64/Release/amql-cli.exe entail run scripts/entail/self-improvement/promotion.entail.txt --expr '@3P1a71b81c11d29a0'
```

## Factual reliability

Use one JSON object per process. The optional first argument is the path to
amql-cli. The wrapper rejects invalid digit fields and maps X to null.
These checks only compare supplied facts. They do not retrieve evidence,
evaluate source quality or verify semantic support.

```powershell
'{"kind":"citation","sources":[1,3],"id":2}' | node scripts/entail/check_fact.mjs
'{"kind":"quotation","span":"I agree.","quote":"I agree!"}' | node scripts/entail/check_fact.mjs
'{"kind":"grounding","claim":1,"source":3,"sources":[3]}' | node scripts/entail/check_fact.mjs
'{"kind":"numeric-grounding","reference":5,"claim":5,"referenceUnit":1,"claimUnit":2}' | node scripts/entail/check_fact.mjs
'{"kind":"unknown","facts":{"a":0},"key":"b"}' | node scripts/entail/check_fact.mjs
'{"kind":"evidence-conflict","values":[4,4,5]}' | node scripts/entail/check_fact.mjs
'{"kind":"freshness","timestamp":3,"asOf":5,"maxAge":2}' | node scripts/entail/check_fact.mjs
```

The expected results in order are 0, 0, 1, 0, null, 1 and 1.

| Tag | Program | Protocol and scope |
|---|---|---|
| 4C | citation | 1 register a source digit. Query digit checks membership. Empty registry unknown. |
| 4Q | quotation | 1 reference span, 2 proposed quote. Compare ordered digit sequences exactly, at most 192 digits each. The wrapper encodes each UTF-8 byte as three digits. Supply a specific nonempty span up to 64 bytes. No case folding or normalization. |
| 4G | grounding | 1 write claim, 2 link key to source digit, 3 register source digit. Query key returns 1 for a registered link. Rewriting a claim clears its link. |
| 4N | numeric-grounding | 1 writes a evidence value, b claim, c and d unit IDs. 1 requires exact equality of both pairs. |
| 4U | unknown | 1 set, 2 invalidate. Query key returns the stored digit including zero or X when absent. |
| 4E | evidence-conflict | One fact, up to four sources keyed a–d. 1 records each source's latest digit. Returns 1 on disagreement, 0 on agreement, X with fewer than two sources. |
| 4F | freshness | a source time, b as-of time, c maximum age. Returns 1 when age is within the limit. Future timestamps give X. Use a common origin and tick size. |

## Reproduce from the AMQL root

```powershell
node scripts/entail/make_review.mjs
node scripts/entail/review_interfaces.mjs
$env:AMQL_COGNITION_TOKENIZER=(Resolve-Path containers/Qwen4-35B-A3B-nvfp4-gptq).Path
dotnet test tests/Amql.Tests -c Release --filter FullyQualifiedName~EntailCognitionTests
pwsh -File scripts/entail/train_review.ps1 -DataOnly -Out obj/review-new
pwsh -File scripts/entail/train_review.ps1 -Out obj/review-new
```

Use -Cli with a build that contains entail self-train. For example, build
an isolated CLI with `dotnet build src/Amql.Cli -c Release -o obj/review-cli`
and pass `-Cli obj/review-cli/amql-cli.exe`. The training script always uses
--local. Review programs are selected by directory. Factual programs are not
training targets. The shared frame generator is cognition_frame.mjs.
Edit make_review.mjs and review_interfaces.mjs to change generated files.

The local self-trainer uses interface phrases, randomized values and
interpreter-checked labels. It does not ask the model to author examples.
The LoRA learns to choose one of eight helpers, clarify, or leave the request
alone. It does not learn argument extraction. review_dispatch.mjs validates
the predicted label against the entire request using only the declared phrase
forms, reconstructs facts from that text and runs isolated Entail queries.
It uses the reference commands to check round trips and score outputs, never
as the source of operands for dispatch. No matching form means no call. This
is a controlled offline evaluation, not a general natural-language parser.
Record the model's raw classification errors even if the dispatcher blocks
them. Template overlap across scenario families limits generalization.

## Local Qwen4 results

Run directory obj/ariadne-review-02. The CLI was built in obj/review-tests
to avoid modifying the running binaries. Qwen4-35B-A3B-nvfp4-gptq on the
RTX 5090, rank 8, alpha 16, last shared expert (layer 39), Adam at 0.001,
160 steps, batch 4, seed 1234. The training set had 144 examples, dev 24
and sealed test 60. Dev rose from 13 to 21 correct. An initial dataset with
unresolved placeholders was discarded. The first corrected run finished
optimization but exited without saving the LoRA. The repeat saved the
candidate and completed both sealed evaluations.

| Expected route | Baseline | Candidate |
|---|---:|---:|
| Adapter conflict | 1/5 | 4/5 |
| Coverage | 4/5 | 4/5 |
| Entail lint | 1/5 | 5/5 |
| Error classification | 4/5 | 4/5 |
| Experiment | 2/5 | 3/5 |
| Invariants | 5/5 | 5/5 |
| Promotion | 5/5 | 4/5 |
| Regression | 3/5 | 5/5 |
| Clarify | 0/8 | 4/8 |
| Normal | 7/12 | 11/12 |
| Total | 32/60 | 49/60 |

The paired comparison fixed 20 decisions and broke 3. The candidate still
selected a program for one ordinary request and two incomplete requests.
The dispatcher declined all 20 controls for both conditions. Execution
increased from 25 to 34 of 40 eligible requests, with every executed result
matching its reference. The same templates supported deterministic parsing
of all 40, so the experiment does not show a gain over parsing by itself.
The 228-record round trip checks compatibility with generated frames, not
general free-text extraction. Keep this candidate offline.

The focused interpreter and Qwen4 sparse tests passed all 33 theories.
The wider run also included 23 self-training tests. One existing test,
AControllerIsRefusedWithAReason, expected the preference-only commit program
to be a controller while this build classified it as callable. None of the
new programs are preference-only. That behavior was left unchanged.

## Review against the original proposal

The [self-training brief](entail-self-train-agent.md) asks for the target
model to infer a contract from source, generate requests and learn to
extract arguments. This run used handwritten interfaces, deterministic
generation and one-token association training. Dispatch replays predictions
offline. It does not invoke the LoRA on a new user request.

I rechecked the saved 60 test records. Matching the request against every
interface without using model predictions uniquely recovered the correct
frame for 40/40 complete requests and declined all 20 controls. The trained
selector therefore loses six eligible requests versus that parser alone.
All 40 final question sentences appeared in training. Prepending
“Please check this. ” caused the parser to decline all 40 even with the
correct label supplied. This measures parser brittleness, not how the
model would classify the changed prompts.

Eight of 29 clarification records across splits deserve relabeling review,
including three of eight test cases. A missing expected digit does not stop
us identifying an empty or malformed reply. A missing trial ID does not
stop us checking a stated measurement against a stated minimum. Separate
facts needed for the answer from metadata needed for record keeping before
retraining. Hold out wording as well as scenario names, and score a fresh
independently authored challenge set against the parser-only baseline.

The seven evidence helpers are opt-in record checks. No benchmark measured
a reduction in hallucinations in open-ended answers. The subsequent review
build passed all 64 focused cognition and self-training tests, including
the previously failing controller test.
