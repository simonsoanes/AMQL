# Entail training handoff for Astra

The decomposition experiment measures two different skills. Keep them as
separate example types so a failure is attributable.

## Author a local expression

Give the model a typed signature, parameter meanings and one precise
contract. Request one expression in the restricted syntax of
[typed authoring](entail-typed-authoring.md). The original generation
grammar includes min/max, addition, subtraction, comparisons and Boolean
operators. Keep integer digits and Boolean flags distinct. Verify against
an independently specified oracle before exporting a target.

## Plan with a catalogue

Give a list of operation signatures and short local semantics followed by a
goal and the types of the outer inputs. The response is one nested function
call. Each argument is an outer variable a through d, or another call.
Operations can be reused. Each call has a fresh positional scope. No free
arithmetic, operators, numbers, assignments or prose occur in a plan.

For example, on a separate training problem with three digit inputs, suppose
the library offers smaller(digit,digit) returning the lower input and
matches(digit,digit) testing equality. The goal asks if the lower reading
of the first two equals the third. A suitable target is

~~~text
matches(smaller(a,b),c)
~~~

This example illustrates the interface only. Generate the corresponding
independent contract and verify the whole domain before training on it.

Vary the problem families, parameter order and names across training.
Include type-compatible distractors, repeated subexpressions, differently
ordered arguments and examples where changing one input changes the
decision. For correction data show the rejected plan plus a concrete type
diagnostic or counterexample. Use a corrected target only after independent
verification. Keep explanations in separate records from exact-call targets.

## Evaluation separation

Exclude decomposition_cases.mjs, the decomposition evaluation documents,
tests, reference plans, prompts, run directories, generated answers and
their paraphrases from the training corpus. Split by problem family before
generation. Reserve fresh families privately for final evaluation. The
current development tasks are already visible and cannot serve as blind
evidence of generalization. Keep candidate and base evaluation separate.
Report direct expression accuracy, primitive accuracy, well-typed plans,
exact plans, repairs and search-assisted outcomes independently. The
search path has access to the goal oracle and is never a model-only score.
