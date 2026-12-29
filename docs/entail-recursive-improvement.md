# Recursive improvement through verified reasoning errors

The unit of improvement is a reproducible failure on a specified operation.
A model's critique opens an investigation. The checker decides what the
observations establish. A model may produce a useful repair while its
explanation of the cause remains unproven.

## Proposed AMQL control loop

Keep the active model frozen throughout a run. Assign each attempt a parent
ID. Store model and tokenizer fingerprints, prompt and checker versions,
seed, exact input, original answer, and the reference to the prior attempt.
Keep rejected attempts for comparison. The controller owns state transitions.

1. **Predict.** Record a suspected operation, observable error signature,
   triggering condition, matched control and expected success criterion.
   Allow discovery from an observed failure even when self-prediction missed
   it. Record these two origins separately.
2. **Probe.** Request examples from the model and generate an independent
   suite from the contract. Deduplicate by logical structure before splitting
   into development and sealed families. Include easy successes, boundary
   cases, invalid inputs and ordinary requests. Randomize order. Collect
   answers in fresh contexts without exposing the hypothesis or labels.
3. **Review.** Use the [assessment prompt](../scripts/entail/critical-assessment.txt)
   one answer at a time. Require a checkable witness. Score the conclusion
   separately from the justification. A bad proof of a true claim is a
   justification defect. The original answer stays intact.
4. **Verify.** Recompute from premises with a versioned checker. Compare
   proposal, reviewer and checker separately. An invalid witness leaves
   the review unresolved. A verified original error can still be logged.
   If no checker can settle the claim, record missing premises or needed
   research and stop. Never use another prompt's agreement as truth.
5. **Reproduce.** Retry with changed symbols, order and surface wording.
   A proposed default for a recurring defect is two independently generated
   failing structures with the same signature and successful matched
   controls. Shared control failures broaden the investigation. A single
   counterexample refutes a universal claim but cannot establish prevalence.
6. **Specify.** For a deterministic bounded operation, define the exact
   input language, preconditions, output, abstention behavior and oracle.
   A human or trusted library supplies the parser and output interface.
   Ask the model for the smallest missing decision rule. If no reliable
   contract exists, defer the case. For verified errors outside Entail's
   scope, export the operation and examples for later training research.
7. **Repair.** Parse the candidate in a restricted grammar and run the
   compiler under resource limits. Supply one diagnostic or minimized
   development counterexample at a time. Keep previously passing rules
   fixed. Stop on identical source, repeated failure, no improvement, or
   two revisions. These are proposed initial budgets. Reject any candidate
   that regresses a previously passing case.
8. **Qualify.** Require exact outputs and silence on malformed and unrelated
   inputs. Check tokenizer binding and replay the exported adapter beside
   the model. Use exhaustive checks where possible. For larger domains
   reserve sealed families for one final evaluation without feeding them
   into repairs. The author cannot modify the checker or acceptance tests.
9. **Learn and repeat.** Only a qualified adapter with a declared interface
   enters entail self-train. Score routing, clarification, argument
   extraction, adapter execution and final answers separately. Compare
   frozen base, adapter alone and candidate with adapter on equivalent
   unseen requests. Require better end answers and no increased incorrect
   activation before promotion review. Association training alone measures
   routing. Keep rollback artifacts and start the next cycle from a named
   candidate only after approval.

## Example review record

~~~json
{
  "id": "review-003",
  "parent": "inference-003",
  "input": "B>A B>C C>D",
  "given": "A",
  "goal": "D",
  "proposal": "no",
  "reviewAnswer": "yes",
  "witness": ["A", "B", "C", "D"],
  "checkerAnswer": "no",
  "firstInvalidStep": "A>B",
  "classification": "reviewer_false_correction",
  "action": "preserve_original"
}
~~~

Track prediction precision and recall, wrong answers corrected, correct
answers damaged, abstentions, witness validity and coverage. Report absolute
counts. A critic that abstains on everything changes nothing. A useful
critic yields more verified fixes than regressions on fresh problems.

## Prototype boundary

[Flaw audit](entail-flaw-audit.md) covers discovery and review.
[Adapter authoring](entail-authoring-evaluation.md) covers a separate
writing experiment. The controller, promotion gates and automated training
handoff above are design proposals. No candidate was activated.

[Typed authoring prototype and evaluation](entail-typed-authoring.md) covers the bounded expression compiler and context experiment.
