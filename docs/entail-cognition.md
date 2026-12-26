# Experimental reasoning and working memory

See the [local Qwen4 benchmark](entail-cognition-benchmark.md) for activation,
accuracy, copying regressions and reproduction instructions.

These are structured, one-query helpers. They do not extract facts from prose,
decide what constitutes proof, or persist between frames. The caller supplies
the operations and maps local IDs to real facts. A valid frame anywhere in
text can force a token, including a quoted example. Use a dedicated trusted
input or a separate adapter session. Do not enable globally on untrusted chat.

## Try a frame

```powershell
amql-cli entail run scripts/entail/reasoning/constraints.entail.txt --expr "@1R1a01b02a09b0"
```

The appended answer is 0. The header `@1R` selects constraints, `1a0` and
`1b0` declare two requirements, `2a0` satisfies a, and `9b0` checks b.

Each header resets that helper. Append contiguous triples of opcode, key
(a through d), and digit (0 through 9). Use a or 0 for unused fields.
Opcode 9 ends the frame with one digit or X (unknown/invalid). Malformed
triples interrupt parsing. Start a fresh frame for another query. There is no
automatic end-of-generation token. Read one token at the query boundary.
Use the exact standalone spelling shown here. Surrounding text can change
token boundaries.

## Reasoning

| Header | Script | Operations and result |
|---|---|---|
| @1C | contradiction | 1 assert digit. Any disagreement for that key sticks. 1 conflict, 0 consistent. |
| @1R | constraints | 1 require or reopen, 2 satisfy if declared. 0 pending, 1 done. |
| @1A | assumptions | 1 assumed, 2 established. Returns last status. |
| @1V | verify | 1 set a and b. 9aN checks a+b=N, 9bN checks a−b=N. 1 true, 0 false. Only single-digit claims. |
| @1G | goal-stack | 1 push digit, 2 pop. Top of four-deep stack. Overflow invalidates frame, empty pop does nothing. |
| @1B | backtrack | 1 write, 2 snapshot all four, 3 restore all. One snapshot, initially empty. |
| @1P | progress | 1 visit a state ID. 1 if latest visit repeated any prior visit for this key, 0 otherwise. Caller normalizes paraphrases. |
| @1D | branch | 1 assign candidate to branch, 2 eliminate matching digit. Returns surviving digit or X. |
| @1L | answer-lock | 1 draft, 2 verified replacement. Drafts cannot overwrite a verified value. Caller verifies. |

## Working memory

| Header | Script | Operations and result |
|---|---|---|
| @2R | registers | 1 write, 2 clear. Returns digit. |
| @2F | fact-store | 1 record first value per key. |
| @2S | supersede | 1 initial value if absent, 2 explicit correction. Returns latest accepted value. |
| @2E | entity-state | 1 property, 2 relation ID. Query digit 0 property or 1 relation. |
| @2P | provenance | 1 write fact and clear source, 2 attach source ID to existing fact. Query 0 fact or 1 source. |
| @2T | timeline | 1 timestamp per event. Returns number of strictly earlier events. |
| @2L | ledger | 1 open/reset, 2 credit, 3 debit. Balances outside 0–9 become unknown until reset. |
| @2M | set-memory | 1 add, 2 remove. Query digit for membership, 1 present or 0 absent. |
| @2K | task-memory | 1 pending, 2 complete, 3 blocked, 4 cancelled. Returns latest status. |

## Regenerate and test

```powershell
node scripts/entail/make_cognition.mjs
$env:AMQL_COGNITION_TOKENIZER = (Resolve-Path containers/Qwen4-35B-A3B-nvfp4-gptq).Path
dotnet test tests/Amql.Tests -c Release --filter FullyQualifiedName~EntailCognitionTests
```

Without the environment variable only the streaming interpreter runs. With it,
the tests also build temporary sparse adapters and check every tokenizer step
for unexpected outputs. The long supersede cases include 4,096 intervening
writes. No model weights are loaded. These checks measure protocol correctness,
not changes in natural-language benchmark performance.
