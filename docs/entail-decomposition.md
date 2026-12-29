# Decomposing reasoning problems into typed Entail operations

This prototype separates learning a local rule, choosing intermediate
propositions and connecting them. It runs outside AMQL's serving process.
A human supplies a bounded set of subproblem contracts and independent
reference functions. The model writes the actual rules, then chooses a
nested call tree for each goal. The model never supplies its own verifier.

## Interface

The [library](../scripts/entail/decomposition.mjs) accepts a contract tuple
of input types, output type, description and trusted reference function.
The existing typed compiler handles up to four inputs. Each b denotes a
Boolean bit and each d an integer digit. Boolean results are bool and
digit results are digit. The model sees the signature and description.
Only a restricted expression parser reads its proposed implementation.

~~~js
import {library} from './scripts/entail/decomposition.mjs';

const lib = library();
const gap = ['dd','digit','Unsigned distance',(a,b)=>Math.abs(a-b)];
const outer = ['dddd','digit','Absolute difference between pair distances',
  (a,b,c,d)=>Math.abs(Math.abs(a-b)-Math.abs(c-d))];
const result = lib.admit('gap', gap, 'max(a,b)-min(a,b)');
if (result.errors === 0) {
  const plan = lib.compose(outer, 'gap(gap(a,b),gap(c,d))');
  console.log(plan.steps, plan.errors);
}
~~~

The experiment generated this gap implementation and plan. The runner
performs these checks in order.

1. Parse and type-check a local expression. Compare every possible input
   with the independent reference. Cache the verified truth table. Refuse
   unknown operations, duplicate names and failed proposals.
2. Before prompting for any plan, run the admitted parts through AMQL's
   tokenizer-aware Entail interpreter, including malformed frames, and
   build sparse adapters. A compiler or interpreter mismatch stops the run.
3. Ask the same model in a fresh context for one call tree using the
   catalogue. Parse fixed-arity calls with typed arguments. Local variables
   refer to the argument positions of the current operation. Verify each
   expanded subtree against its own table on all reachable tuples.
4. Compare the result with a separate whole-problem oracle over the entire
   finite domain. A wrong input pairing can pass every local check. The
   whole-problem check catches it. Allow one new plan using a diagnostic
   or the first counterexample. Freeze verified operations across attempts.
5. Run accepted expressions through the real interpreter, check silence
   on malformed inputs, and export a sparse adapter. The runner reports
   exact answers, type failures and rejected plans separately.

## Comparators

- Direct generation uses the same restricted expressions as local rules.
  The extra absolute-value parser option is a retrospective rescore. It
  lowers abs(x) to max(x,0-x). It leaves the original responses untouched.
- The complete catalogue includes all verified operations. A second pass
  filters by types constructible from the inputs and useful to the output.
  Filtering cannot distinguish two functions with the same signature.
- The hand-written control uses the same verified implementations. It checks
  whether the operation set can express the goal independently of planning.
- Automatic search assumes a specific structure. It tries permutations of
  four distinct slots divided into two pairs, applies a verified binary rule
  to each pair, optionally applies one unary rule on each branch and combines
  them with one binary rule. It tests at most 2,000 type-compatible candidates
  against the goal oracle. This is synthesis on a known finite specification.
  It cannot certify factual knowledge or discover arbitrary graph structure.

## Reproduce locally

Use a GPU CLI build and fresh run directories. Run the commands sequentially.
The first run requests direct expressions, intermediate rules and plans.
The second and third reuse the first run's saved model responses for the
intermediate operations. The second requests new filtered plans. The search
uses no model calls when the first run's part responses are present.

~~~powershell
$cli = 'obj/selftrain-cli/amql-cli.exe'
$model = 'containers/qwen3.5-4b'
node scripts/entail/decomposition_run.mjs $cli $model obj/decomp-base
node scripts/entail/decomposition_run.mjs $cli $model obj/decomp-filtered obj/decomp-base
node scripts/entail/decomposition_run.mjs $cli $model obj/decomp-search obj/decomp-base search
node --test scripts/entail/decomposition.test.mjs scripts/entail/typed_entail.test.mjs scripts/entail/flaw_audit.test.mjs
~~~

Each run stores prompts, responses, the report, interpreter cases and
inactive exports. Reusing an output directory reuses exact command matches.
Use a fresh directory and distinct model path after fine-tuning. The runner
does not fingerprint weights. All adapters share the same toy frame and
program name. Test them separately. No serving, live routing or weight
updates are included. See the [Astra handoff](entail-decomposition-astra.md)
for evaluation isolation.

## Local evaluation

Qwen3.5-4B, greedy, BF16, ChatML, thinking off, 128 generated tokens per
request. Five development problems, one response per condition. The
operation set and two-pair search shape were chosen for this suite. Results
measure this implementation on finite domains and cannot establish broad
reasoning improvement.

All six model-written operations passed at the first attempt. The checks
covered all 222 input tuples in total. Each operation was then built as a
sparse adapter. Direct expressions and plans were scored on exactly the
same problem inputs. Only passing rules were exported.

| Goal | Direct under original grammar | Model plan with all operations | AMQL plans tried | Verified inputs |
|---|---|---|---:|---:|
| Two routes | 6/16 | Type error | 2 | 16 |
| Exactly one working device | 16/16 | Type error | 57 | 16 |
| Capped Manhattan distance | Unsupported abs | Syntax error | 18 | 10,000 |
| Difference of gaps | Unsupported abs | 10,000/10,000 | 1 | 10,000 |
| Either sensor pair differs by at least three | 6,492/10,000 | 7,956/10,000 | 26 | 10,000 |

One feedback attempt for each of the four failed plans recovered none.
The distance repair corrected the coordinate pairing but still used
arithmetic and a literal in a calls-only grammar. For the sensor task,
the first attempt checked raw readings and ignored two inputs. The
correction computed distances but passed digits where flags were required.

Both the human control and bounded search passed all 30,032 valid tuples
and stayed silent on 37 malformed or unrelated frames per condition.
The search has access to the reference function. It can fill in missing
wiring only where that function exists. Give the model credit for the
verified implementations and its own exact plans only.

Direct generation passed one of five in the original grammar. With abs
enabled the unchanged answers passed three of five. Neither the model's
full catalogue plans (one of five) nor filtered plans (zero of five)
improved on that result. The filtered Boolean plans became well typed
but chose the wrong operations. For example, the route plan accepted
exactly one switch per branch instead of requiring both switches.

See [recorded results](entail-decomposition-results.json) for the actual
expressions, diagnostics, counterexamples and interpreter counts.
