# Typed Entail authoring

Give the model a small problem with named inputs, types, a precise objective
and observable boundaries. AMQL owns the frame, parser, source generation
and independent tests. Start with familiar notation. A model that can write
a correct expression should not have to learn token offsets and Entail
declarations to contribute that expression.

## Build a candidate

A caller owns the contract. Only the expression comes from the model.
The [example](../scripts/entail/quorum.typed.json) uses Qwen's actual rule.

~~~json
{
  "inputs": ["bit", "bit", "bit", "bit"],
  "output": "bool",
  "expression": "(a and b and not d) or (a and c and not d) or (b and c and not d)"
}
~~~

~~~powershell
$cli = 'obj/selftrain-cli/amql-cli.exe'
$model = 'containers/qwen3.5-4b'
node scripts/entail/build_typed.mjs $cli $model scripts/entail/quorum.typed.json obj/quorum-example
~~~

This standalone Node prototype writes a normalized contract, program and
inactive sparse adapter in a fresh directory. A build establishes syntax
and binding only. Treat all exports as unqualified until checked.

- One to four positional inputs a through d are bit or digit. A bit becomes
  a Boolean. A digit is an integer from 0 through 9. The output is bool
  (Y or N) or digit. No implicit type conversions.
- A restricted Python-style expression supports and, or, not, +, -, min,
  max, ==, <=, >=, < and >, parentheses, Boolean and single digit constants.
  Comparisons take integer operands. No chained comparisons. No code runs
  through Python or eval. The alternative prefix array form accepts and,
  or, not, le, eq, add, sub, binary min and max, plus integer selection
  such as ["if","a",3,0] for a Boolean a.
- [The compiler](../scripts/entail/typed_entail.mjs) checks the operation,
  arity, type and slot at every node. Limits are depth 12 and 96 nodes.
  It enumerates all input tuples to reject out-of-range digit results.
  Intermediate expressions may be signed. Only generated identifiers and
  validated numbers enter Entail source.
- Each operation becomes a state and one or more Entail rules. For example,
  min selects between complementary branches. The compiler generates
  lookback offsets and guards for a suffix such as @1:0:1:0? and emits
  only after a valid frame. This frame is shared across tasks, so run
  candidates in isolation. Before joint use, assign distinct program names
  and routing markers and test noninterference on ordinary conversations.

## Experiment

Local Qwen3.5-4B, GPU BF16, greedy, 220 output tokens, one fresh ChatML
generation per task and condition. Five manually specified tasks. No
test answers in the prompts. The guided prompts add interface context,
examples and checking advice together. This measures the bundle. Task
choice, sampling and small sample size limit generalization.

| Condition | Parsed | Typed and built | All tests passed |
|---|---:|---:|---:|
| Prefix JSON, signatures only | 0/5 | 0/5 | 0/5 |
| Prefix JSON, with context | 4/5 | 0/5 | 0/5 |
| Familiar expressions, short | 3/5 | 3/5 | 2/5 |
| Familiar expressions, guided | 3/5 | 3/5 | 2/5 |
| Short, expanded parser replay | 5/5 | 5/5 | 4/5 |
| Guided, expanded parser replay | 5/5 | 5/5 | 2/5 |

The initial expression grammar used binary min/max and only <= and ==.
After inspecting the responses, we added multi-argument min/max and strict
and reversed comparisons. The last two rows reuse unchanged responses.
They measure compatibility on these examples, not a fresh held-out gain.
The notation comparison also changes the prompt and available operations.

| Exact replies after expansion | Short | Guided |
|---|---:|---:|
| Reachability via either of two two-edge paths | 6/16 | 9/16 |
| Two of three votes with veto | 16/16 | 16/16 |
| Receive, remove, then clamp stock | 1,000/1,000 | 1,000/1,000 |
| Median including ties | 1,000/1,000 | 145/1,000 |
| Closed interval overlap with invalid bounds | 10,000/10,000 | 7,965/10,000 |

The guided overlap expression rejects even identical valid intervals.
Its 7,965 correct negatives illustrate why total accuracy alone is a poor
acceptance test. The short median uses the minimum of three pairwise
maxima. The guided version returns the minimum input.

A separate follow-up clarified the roles of edges and vertices for
reachability. The model returned the equivalent of any edge present,
correct on 8/16. The frame @1:0:0:0? enables A to B alone. D is unreachable.
For a subsequent repair, ask for one predicate per complete path and
check each predicate before composition. That intervention remains untested.

The evaluator compared an independent task oracle, expression evaluation
and tokenizer-aware Entail interpreter on every valid tuple. It also checked
47 malformed or unrelated prompts per expanded condition. No translation
differences or false triggers were observed. Five hand-written control
programs passed the same suite. Sparse adapter builds were checked, but
live partner inference, natural language routing and training were outside
this experiment.

## Reproduce

Use fresh directories for each generation and scoring run. Raw prompts and
responses stay in the run directory. The scorer writes source, case files,
adapter exports, replies and summary.json under each condition. A logic
failure still has an export for inspection. Never auto-activate it.

~~~powershell
node --test scripts/entail/typed_entail.test.mjs scripts/entail/flaw_audit.test.mjs
node scripts/entail/typed_tasks.mjs $cli $model obj/prefix-run
node scripts/entail/score_typed.mjs $cli $model obj/prefix-run
node scripts/entail/score_typed.mjs $cli $model obj/prefix-run controls
foreach ($arm in 'plain','guided','grounded') {
    node scripts/entail/typed_tasks.mjs $cli $model "obj/$arm-run" $arm
    node scripts/entail/score_typed.mjs $cli $model "obj/$arm-run" $arm
    node scripts/entail/score_typed.mjs $cli $model "obj/$arm-run" $arm expanded
}
~~~

The grounded run is the single follow-up. The [recursive improvement
design](entail-recursive-improvement.md) describes the other gates.
