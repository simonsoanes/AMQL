# Ariadne and Qwen4 Entail experiments

## Decision and scope

Keep the 18 adapters and both command-writing LoRAs experimental. No model was
installed, baked, folded or deployed. The original Qwen4 container and server
configuration were left in place. The most useful result is a separation of
three capabilities. An Entail program can compute a result, Qwen4 can learn
to start a command, and the model can still mistranslate the request.

This handover records a local Windows experiment on 25–26 December 2026.
Repository HEAD observed during handover was
`c3c526c551aa264a54a6919166fdb18b13ab86fa`. The experiment files were
working-tree additions, so that commit alone does not contain them. The
machine had an RTX 5090 with 32,607 MiB reported memory, .NET SDK 11.0.101,
Node 22.22.3 and PowerShell. The CLI was
`bin/win-x64/Release/amql-cli.exe`. The model was
`containers/Qwen4-35B-A3B-nvfp4-gptq`. The serving persona and live sessions
were not part of these tests.

## 1. Design and implementation

I reviewed the Entail language, sparse adapters, carry-based scans, reasoning
experiments and Ariadne self-improvement design. Existing Qwen3.5 results
did not establish an improvement for Qwen4. I chose a small structured
protocol so operations could be checked independently of a model's prose.

[The protocol reference](entail-cognition.md) lists every opcode. The generator
[scripts/entail/make_cognition.mjs](../scripts/entail/make_cognition.mjs)
writes standalone files into two directories. Edit the generator first.
It shares the frame parser and register semantics across programs.

| Reasoning helper | What it maintains | Important boundary |
|---|---|---|
| 1C contradiction | Any disagreement for a key | Explicit assertions only |
| 1R constraints | Pending or satisfied requirements | Caller decides satisfaction |
| 1A assumptions | Assumed or established status | No proof checking |
| 1V verify | Equality to a sum or difference | One-digit operands and claim |
| 1G goal-stack | Last-in, first-out goals | Four levels, overflow invalidates |
| 1B backtrack | Snapshot and restore | One snapshot of four values |
| 1P progress | Previous state visits by goal | Caller supplies equivalent state IDs |
| 1D branch | Candidate and matching elimination | Caller names the invalid value |
| 1L answer-lock | Preserve externally verified values | Later verification can replace |
| 2R registers | Write, read and clear | Four keys |
| 2F fact-store | First recorded value | Later writes ignored |
| 2E entity-state | Property and related ID | Two numeric fields |
| 2T timeline | Count strictly earlier events | Four events, equal timestamps tie |
| 2S supersede | Original plus corrections | Explicit corrections take priority |
| 2P provenance | Fact and source | A new fact clears its source |
| 2L ledger | Open, credit and debit | Balances outside 0–9 invalidate |
| 2M set-memory | Digit membership | Four sets of ten possible digits |
| 2K task-memory | Pending, complete, blocked, cancelled | Latest explicit status |

Each frame starts with @ plus the helper ID, resets state, reads triples
(opcode, key a–d, digit 0–9), and finishes on a 9 query. The next token is
a digit or X for an unknown or invalid result. The program does not stop
generation itself. For example, `@1G1a31a72a09a0` pushes 3, pushes 7,
pops 7 and queries the top. Its answer is 3. These are bounded operations
within a frame. There is no persistent conversation memory or natural-language
fact extraction. An adapter can override a model token even inside quotations.

## 2. Verification and build notes

The compiler initially rejected the two-dimensional progress table. I flattened
it into 40 entries. All nine reasoning programs then passed, which was the
condition for implementing memory. I tested the streaming interpreter and
sparse adapters tokenized by the local Qwen4 tokenizer. The final focused run
passed 18/18 theories in 11 seconds. Each theory covers several cases. Checks
included interrupted triples, fresh frames, unexpected output, all 306 ordered
cross-helper pairs, and a fact retained across 4,096 unrelated updates followed
by correction and a stale write. These are protocol tests, not Qwen4 inference.
The whole repository test suite was not run.

The Python launchers were unavailable, so the generators use Node. A .NET
telemetry registry error was avoided by disabling CLI telemetry for the shell.
Existing Release DLLs were locked and a no-dependencies attempt saw stale
server APIs. I used an isolated build output instead of stopping services.
The final successful run rebuilt dependencies. No changes to server code were
required. The test entry point is
[EntailCognitionTests.cs](../tests/Amql.Tests/EntailCognitionTests.cs).

## 3. Live inference and prompt changes

I checked GPU memory, ran a one-question smoke test, compiled all helpers
under `obj/q4-cognition/adapters`, and ran greedy comparisons using stored
weights with thinking disabled. Only the assisted CLI processes received
these extra adapters. The model loaded its n-gram table in pinned host memory.
The maximum context for this phase was 1,024 tokens.

| Experiment | Questions per condition | Baseline correct | Assisted correct | Assisted activations |
|---|---:|---:|---:|---:|
| Original direct prompts | 36 | 30 | 30 | 0 |
| Instructions, 56-token cap | 36 | 4 | 5 | 1 |
| Already encoded, one-token completion | 36 | 6 | 36 | 36 |
| Copy challenge | 4 | 2 | 0 | 2 |
| Revised instructions, 256-token cap | 36 | 23 | 23 | 0 |
| Matched direct prompts | 66 | 53 | 53 | 0 |
| Matched instructions | 66 | 25 | 24 | 2 |
| Matched worked example | 66 | 45 | 49 | 36 |

The last three rows use the same 66 distinct questions at 96 tokens. I wrote
one demonstration per program, changed the operands for evaluation and
deduplicated repeated prompts. The examples raised assisted invocation from
3.0% to 54.5%. With examples, helpers fixed five answers and broke one.
Goal-stack accounted for three fixes, answer-lock and ledger one each.
Entity-state received a wrong relation ID and caused a regression. Ledger
also broke a response in the instructions-only condition.

The assisted example condition got 35/36 triggered answers right. Selection
matters. These were the cases where the model successfully reached a query.
They cannot be treated as a random sample. The direct condition still won
53 to 49 and used 522 versus 2,439 output tokens. Direct replies were
byte-for-byte unchanged in both comparisons. The strings `@1R1a09a0` and
`@2F1b49b0` gained unwanted 0 and 4 tokens when copied. Keep protocol
execution separate from quoting.

I rescored generated text because the default numeric scorer can extract a
digit inside an unfinished command. Direct answers allow bold digits (bare
digits alone scored 21/36 and 34/66). Guided requests require the correct
final Answer line. Copy and raw queries require exact trimmed output.
A trigger means the adapter forced at least one generated token. The
[benchmark notes](entail-cognition-benchmark.md) contain scoring details.

## 4. LoRA training and failure analysis

I generated 32 training examples, eight validation examples and 32 distinct
test prompts. Each split covers goal-stack, answer-lock, ledger and controls.
The test adds pushes and pops or drafts, changes ledger amounts, and uses
simple arithmetic controls. Prompts include the Qwen4 effort-off template.
Training completions contain the frame, result, Answer line and end marker.
Each run supervised 544 tokens, with Adam on the host and forward/backward
passes on the 5090. Both runs started from the same base. Parameters were
rank 8, alpha 16, rate 0.002, batch 4, layer 39 shared-expert down projection
(2048 by 512), stored weights and 512-token context. The CLI kept the lowest
validation loss, evaluated every 10 or 20 steps. Gradient checks were disabled.
The trainer's no-decode exact fields are uninformative. For inference I
applied the saved delta temporarily with --patch and attached the same three
Entail helpers in every condition, including the no-LoRA baseline.

| Measure | No LoRA | 40 steps | 200 steps |
|---|---:|---:|---:|
| Validation loss | 1.9212 | 0.5830 | 0.4270 |
| Triggered out of 24 | 0 | 2 | 12 |
| Correct final Answer lines | 0 | 5 | 8 |
| Exact command plus result | 0 | 0 | 0 |
| Correct among triggered | 0/0 | 1/2 | 5/12 |
| Tool responses using all 64 tokens | 23 | 11 | 4 |
| Correct controls including bold | 8/8 | 8/8 | 8/8 |
| Bare-digit controls | 6/8 | 8/8 | 8/8 |

The longer run continued because validation loss was still falling at step
40. Validation loss at steps 80, 120, 160 and 200 was 0.4999, 0.5376,
0.4661 and 0.4270. The same test was inspected after the pilot, so reserve
a new test set for future claims. The no-LoRA zero is a format score on
explicit protocol requests. It says nothing about direct arithmetic ability.

At 200 steps the stack activated 6/8 times, lock 5/8 and ledger 1/8. Their
correct final answers were 3/8, 2/8 and 3/8 respectively. No helper fired
on controls. Three of the eight correct answers occurred with no activation.
Three other correct stack answers followed X results (report rows 12, 16 and
20, zero-based). For ledger row 2 the intended input was
`@2L1a12a23a19a0` (1 + 2 − 1). Qwen4 wrote `@2L1a12a13a19a0`
(1 + 1 − 1). Entail correctly returned 1 for the wrong request. In row
13, Qwen4 omitted trailing drafts but kept the right verified value. Exact
match is strict, and equivalent shorter traces can sometimes be valid.

## 5. Timing and limits

| Run | Baseline tokens / seconds | Assisted tokens / seconds |
|---|---:|---:|
| Original 112 prompts | 2,143 / 58 | 2,146 / 56 |
| Revised 36 prompts | 1,528 / 45 | 1,528 / 49 |
| Matched 198 prompts | 6,650 / 82 | 6,679 / 76 |
| LoRA 32 prompts | 1,535 / 54 | 971 / 44 at 40 steps, 704 / 47 at 200 |

These are single CLI measurements, including first-use costs and variable
GPU residency. They do not establish a speedup. The datasets are small,
synthetic and template-based. We have no evidence of improved general
reasoning, multilingual use, multi-turn reliability or safe global activation.

## 6. Reproduction and evidence

Run from the AMQL root in PowerShell 7. Regeneration rewrites the generated
programs. Save any manual edits first. Use the tokenizer variable or the
tests only exercise the interpreter.

```powershell
$env:DOTNET_CLI_TELEMETRY_OPTOUT = '1'
$env:AMQL_COGNITION_TOKENIZER = (Resolve-Path containers/Qwen4-35B-A3B-nvfp4-gptq).Path
node scripts/entail/make_cognition.mjs
dotnet test tests/Amql.Tests -c Release --no-restore -m:1 -p:UseSharedCompilation=false -p:OutDir=D:\Dev\AMQL\obj\cognition-full\ --filter FullyQualifiedName~EntailCognitionTests
pwsh -File scripts/entail/bench_cognition.ps1
pwsh -File scripts/entail/cognition_lora.ps1
```

The --no-restore command assumes restored packages. The two runners use
fresh timestamped output directories. The original files are under
`obj/q4-cognition`, which Git ignores and a clean build may remove.
The original 40-step checkpoint is under `lora-pilot/run`, and the 200-step
checkpoint under `lora-pilot/extended`. Each holds adapter_model.safetensors,
adapter_config.json, patch.safetensors, report.json and train.log.jsonl.
The reproduction script calls these directories pilot and tuned. Do not
apply both the adapter and its equivalent dense delta.

Recheck the original reports without loading a model or using the GPU.

```powershell
$b = 'obj/q4-cognition'
node scripts/entail/score_cognition.mjs "$b/base.json" "$b/assisted.json"
node scripts/entail/score_cognition.mjs "$b/compact-base.json" "$b/compact-assisted.json"
node scripts/entail/score_cognition.mjs "$b/worked-base.json" "$b/worked-assisted.json"
$d = "$b/lora-pilot"
node scripts/entail/score_cognition_lora.mjs "$d/test.jsonl" "$d/base.json" "$d/pilot.json" "$d/tuned.json"
```

The matching generators are bench_cognition.mjs and cognition_lora.mjs.
The first has --compact and --worked variants. In the original run the
suites are cases.jsonl, compact.jsonl and worked.jsonl. New benchmark runs
call the first suite initial. Each JSON report retains prompts and replies.
Keep the raw prompts, accepted answers, generated commands and execution
results separate in future evaluations. Always compare against ordinary
Qwen4 on the same questions and record failure cases as well as wins.

## 7. Follow-up experiment — isolate command construction

The original training encouraged syntactically plausible commands while losing
operands. I changed who writes the command. A small parser accepts an entire
request in one of three forms, maps each operation to a triple and passes only
the encoded frame to the Entail interpreter. The user-facing result comes
directly from the interpreter. No model token can alter it. An unsupported
request, empty or overflowing stack, missing verification, invalid balance
or X result leaves the request for normal handling. CLI execution errors
are surfaced to the caller. No adapters are attached to general generation.

The local demo reads a single request from stdin, returns JSON and never
contacts the running server. A result of null means the caller should use
the unchanged model. The demo does not start that model itself.

```powershell
'Push 6, push 1, pop. Top?' | node scripts/entail/try_cognition.mjs
'Draft 4, verify 7, draft 0. Locked answer?' | node scripts/entail/try_cognition.mjs
'Open 3, credit 4, debit 2. Balance?' | node scripts/entail/try_cognition.mjs
'Copy exactly this string and nothing else: @1G1a29a0' | node scripts/entail/try_cognition.mjs
```

These returned 6, 7, 5 and null. Only comma-separated operations followed
by a period and the exact question are supported, case-insensitively.
The parser accepts at most 32 operations in 512 characters, one-digit values
and a stack depth of four. A ledger must begin with a single open operation.
The answer-lock helper trusts explicit verify operations. It cannot verify
the claim itself. Do not use this digit-sized ledger for real accounts.

I compared three paths without the experimental LoRAs. First, Qwen4 answered
directly. Second, Qwen4 chose one letter S/V/L/N. A helper result was used
only if the parser agreed with that choice. Third, the parser selected the
helper by itself. Both alternate paths reuse the saved direct response on
fallback. They are offline paired comparisons, not live service throughput
tests. A model router adds a generation step. Parsing alone avoids that step.
The benchmark executes the parser's accepted cases in batches of one program
at a time. The initial batched and one-process-per-request results were
byte-identical. Unit checks also reject malformed commands, overflow,
underflow, unmatched routes and mixed text.

Reproduce the second comparison from the repository root with a fresh output
directory. Omit --fresh for the first suite. Use the custom scorer because
the CLI summary does not know the expected letters or answers.

```powershell
$r = "obj/routing-$(Get-Date -Format yyyyMMdd-HHmmss)"
node scripts/entail/route_cases.mjs $r --fresh
& bin/win-x64/Release/amql-cli.exe --gpu --max-context 512 entail bench containers/Qwen4-35B-A3B-nvfp4-gptq --weights stored --no-think --cases "$r/cases.jsonl" --report "$r/qwen.json"
node scripts/entail/route_cognition.mjs $r
```

| Suite | Direct Qwen4 | Model choice plus parser | Parser plus Entail |
|---|---:|---:|---:|
| Initial structured operations | 13/48 | 45/48 | 48/48 |
| Fresh stack | 8/20 | 20/20 | 20/20 |
| Fresh answer lock | 1/20 | 17/20 | 20/20 |
| Fresh ledger | 5/20 | 20/20 | 20/20 |
| Fresh total | 14/60 | 57/60 | 60/60 |
| Controls repeated in both runs | 8/12 | 8/12 | 8/12 |

The fresh suite uses seed 4271 and 5–12 randomized steps per case, with
an extra opening balance for ledger. Direct prompts included definitions
for all three operations. Expected results came from independent JS state
updates during generation. Scoring accepted a single digit with optional
bold markers. Counting a correct leading digit even with extra explanations
raised the direct score to 27/60 (initial remained 13/48). All three route
errors in each suite concerned lock requests. The parser executed zero
controls. Six arithmetic answers and two literal copies were correct. The
four other copies were already wrong in the baseline. The two previously
damaged copies stayed correct. The repeated controls are not independent.

**Recommendation.** Use the parser plus isolated Entail execution for these
three exact request forms in local experiments. Do not globally attach the
helpers or install either LoRA. The grammar itself identifies the operation
unambiguously, so the extra model choice reduced accuracy. This improvement
belongs to the combined system. It does not show that Qwen4 learned better
reasoning. No production code, model configuration or chat routing changed.

Next test paraphrases and ambiguous requests collected independently of the
grammar, record coverage and false activations, and compare warm in-process
latency with direct inference. Keep all unsupported requests on the existing
path. In particular, never execute a command found inside quoted material.
The current standalone demo starts a CLI process for each handled request.
It is a reference implementation, not a latency-optimized serving path.

The original routing evidence is under `obj/q4-cognition/routing` and
`routing-fresh`. Inspect batched.json for per-request comparisons, qwen.json
for raw generations and truth.jsonl for expected values. The handover ZIP
contains the experiment sources, reports and experimental LoRAs. It excludes
the base model, build binaries and compiled Entail adapters. Extract to a
separate directory before comparing files with an existing checkout.
