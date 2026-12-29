# Can Qwen3.5-4B write Entail adapters?

One local greedy run per condition with the same Qwen3.5-4B container,
BF16, thinking off, and the development AMQL CLI. These are development
probes of three small specifications. They do not measure other models,
open-ended program synthesis, routing or natural-language reasoning gains.

| Task | Whole source | After one compiler review | Model expression in supplied program | Exact valid replies | Silent invalid cases |
|---|---|---|---|---:|---:|
| Previous digit modulo ten | Undeclared ask | Same error | x + z | 0/10 | 6/6 |
| Two digits equal | String assigned to state | Unsupported != condition | x - y == 0 | 100/100 | 8/8 |
| Three links present | Unquoted token | Same error | x + y + w == 3 | 8/8 | 9/9 |

The full-file prompt included the documented next-digit example. The model
copied its increment logic for the decrement task and dropped a declaration.
All six full-file attempts stopped at the compiler. No execution score is
assigned to them. The compiler review saw the first diagnostic, draft, task
and syntax reminders. It never saw test replies.

For the separate expression condition AMQL provided declarations, validity
checks, offsets, separator handling, the zero flag z, output mapping and
the negative branch. The prompt suggested a difference for equality.
The model supplied only the expressions in the table. All three sparse
adapters built with the target tokenizer. The harness scored the source using
the tokenizer-aware interpreter. The invalid cases exercise the supplied
guards. They give little evidence about the model's own programming ability.
The three-link test checks an encoded conjunction, not arbitrary graphs.

A second expression attempt showed the model the failures on 0? and 1?.
It returned x + z == 9, a comparison where a value was required. The
compiler rejected it. The other two expressions were frozen. The original
rule was already incorrect, so neither decrement candidate qualifies.

**Recommendation.** Start with typed expression slots and independent tests.
Distinguish arithmetic from predicates before generation. Reject regressions,
and check unrelated text before any live use. The toy formats can match a
suffix of ordinary text. The exported adapters were never activated or
tested beside a generating partner. A working sparse export alone does not
establish safe triggering or improved reasoning.

## Reproduce

Use fresh directories, Node 22, a ChatML model and a GPU CLI build. Each
generation saves the exact arguments and response under the run directory.
Review generated source for resource usage before compiling. The scorer
uses the actual compiler and tokenizer and saves per-input replies for
programs reaching execution. Each evaluation directory is created once.

~~~powershell
$cli = 'obj/selftrain-cli/amql-cli.exe'
$model = 'containers/qwen3.5-4b'
node scripts/entail/write_adapters.mjs $cli $model obj/drafts
node scripts/entail/score_adapters.mjs $cli $model obj/drafts
node scripts/entail/write_adapters.mjs $cli $model obj/revisions obj/drafts
node scripts/entail/score_adapters.mjs $cli $model obj/revisions
node scripts/entail/adapter_rules.mjs $cli $model obj/expressions
node scripts/entail/score_adapters.mjs $cli $model obj/expressions
node scripts/entail/adapter_rules.mjs $cli $model obj/repair obj/expressions
node scripts/entail/score_adapters.mjs $cli $model obj/repair
~~~

See the [recursive improvement design](entail-recursive-improvement.md)
for the proposed handoff and validation gates.
