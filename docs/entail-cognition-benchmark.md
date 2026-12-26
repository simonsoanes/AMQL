# Qwen4 cognition benchmark

**Experimental. Keep out of the global adapter stack.** All 18 programs were
loaded only inside local CLI benchmark processes. The first experiments used
in-context examples. The separate LoRA pilot below kept the base weights and
server configuration unchanged.

Tested on Qwen4-35B-A3B-nvfp4-gptq and an RTX 5090 with stored weights,
greedy decoding, thinking disabled and a 1,024-token context. Each comparison
uses identical prompts in separate processes with zero or 18 extra adapters.
Run `pwsh -File scripts/entail/bench_cognition.ps1` from the repository root.
The runner writes cases, per-reply JSON reports, logs and adapters under obj.

## Initial checks

| Task | Baseline | All helpers | Replies with forced tokens |
|---|---:|---:|---:|
| Direct questions, allowing bold digits | 30/36 | 30/36 | 0 |
| Protocol instructions, 56-token limit | 4/36 | 5/36 | 1 |
| Raw pre-encoded queries, one token | 6/36 | 36/36 | 36 |
| Exact copy of a protocol string | 2/4 | 0/4 | 2 |
| Revised two-line instructions, 256-token limit | 23/36 | 23/36 | 0 |

The direct responses were identical (21/36 strictly bare digits). Short guided
responses frequently ran out of tokens during explanations. The 256-token run
also changed the wording, so it cannot isolate the effect of the token limit.
In the copy test, the adapters appended an unwanted 0 and 4 respectively to
the two previously correct replies. This is a deliberate collision test,
not an estimate of collision frequency in everyday use.

We rescore the text because the CLI's default last-number scoring can count
a value inside an incomplete command as a correct answer. Direct requests
accept a single digit with optional bold markup. Guided requests require a
final Answer line with the correct digit. Exact copy and raw queries require
an exact match after trimming. A trigger means at least one token was forced
during generation. A correct final answer does not guarantee accurate encoding.

## Matched example experiment

Each of 66 distinct synthetic questions was asked three ways with a 96-token
budget. One manually authored example per helper used a different request
from the scored question. These are variations on the same templates, not
independent samples of production traffic. The instructions and example
conditions differ only by inclusion of the demonstration.

| Prompt | Baseline | All helpers | Triggered | Fixed | Broken |
|---|---:|---:|---:|---:|---:|
| Direct | 53/66 | 53/66 | 0 | 0 | 0 |
| Protocol instructions | 25/66 | 24/66 | 2 | 0 | 1 |
| Instructions and one example | 45/66 | 49/66 | 36 | 5 | 1 |

The 66 direct replies were identical (34/66 strictly bare digits).
Examples triggered 13 distinct helpers. Goal stack fixed three answers,
answer lock and ledger one each. Entity state broke one when Qwen4 encoded
relation 2 as 0. Ledger also broke one without examples. Of 36 triggered
example requests, 35 had correct final answers, sometimes despite skipped
steps or invalid queries. The model can ignore the tool result.

Direct requests used 522 output tokens versus 2,439 for assisted examples.
The entire matched run took 82 s baseline (6,650 tokens) and 76 s assisted
(6,679 tokens), including first-use costs. Single runs with variable GPU
residency do not establish a speedup or isolate adapter overhead.

The strongest candidate for a follow-up is goal-stack on unseen, deeper
push/pop sequences with invocation restricted to explicit tool calls.
There is insufficient evidence for general deployment.

## Local LoRA pilot

Run `pwsh -File scripts/entail/cognition_lora.ps1` from the repository root.
This uses only goal-stack, answer-lock and ledger. All conditions have the
same three Entail adapters. The baseline has no LoRA. Each training run starts
from the stored Qwen4 weights and writes a separate adapter. Generation uses
its temporary dense delta via `entail bench --patch`, with no bake or deployment.

On the RTX 5090 the device engine ran forward and backward passes and the
host ran Adam. Rank 8, alpha 16, layer 39 shared expert down projection,
learning rate 0.002, batch 4, 32 training examples (544 supervised tokens),
8 validation examples. Validation loss went from 1.9212 to 0.5830 after
40 steps and 0.4270 after 200. Training used `--no-decode`, so the trainer's
exact-match fields are unused. Scores below come from separate greedy
generation with a 64-token limit and thinking off.

The test set uses eight cases per helper and eight simple arithmetic controls.
Stack and lock requests add operations and ledger requests change the amounts.
These are synthetic variations with explicit tool instructions. They measure
command construction, not autonomous selection from unrestricted conversation.
The same test set was used to inspect the pilot before extending training.
An exact reply requires the full expected command, its result and the final
Answer line. A trigger only means the adapter forced a token. Controls allow
bold digits when scoring the answer.

| Condition | Triggered | Correct Answer line | Exact commands with result | Correct controls |
|---|---:|---:|---:|---:|
| Baseline | 0/24 | 0/24 | 0/24 | 8/8 |
| 40 steps | 2/24 | 5/24 | 0/24 | 8/8 |
| 200 steps | 12/24 | 8/24 | 0/24 | 8/8 |

At 200 steps stack fired 6 times, lock 5 and ledger once. None fired on
controls. The model often copied the wrong operands or skipped operations.
For example it credited 1 instead of 2 after opening a balance of 1, then
debited 1 and returned 1 instead of 2. The baseline's zero counts refer
to the requested protocol and do not measure direct problem solving.
Both LoRAs are experimental and unsuitable for deployment.
