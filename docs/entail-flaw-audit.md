# Can the model identify its own reasoning errors?

Start with a falsifiable prediction. Ask the same frozen model to solve the
problem in a fresh context, then show its answers separately to a neutral
reviewer and a skeptical reviewer using that model. Neither sees the prediction,
the other review, or the reference answer. Score all three against an independent
procedure. Preserve the original answers including mistakes.

## Run locally

From the repository root with Node 22 and a GPU build of the AMQL CLI, use
a fresh output directory per run. The current parser expects Qwen ChatML
with thinking off and the CLI text transcript.

~~~powershell
node scripts/entail/flaw_audit.mjs obj/selftrain-cli/amql-cli.exe containers/qwen3.5-4b obj/reasoning-run inference
node --test scripts/entail/flaw_audit.test.mjs
~~~

Each numbered JSON file records a prompt, settings and response. A malformed
response gets one retry. Failure to obtain valid output is a protocol problem.
Inspect the numbered files if the run stops before report.json.

- **inference** supplies every premise. The model names a likely mistake and
  predicts risk for each of twelve cases before answering. Reachability from A
  through directed implications determines whether D follows. Cycles and reversed
  edges need no external knowledge.
- **logic** asks the model to choose a suspected weakness in counting,
  reversal or modular arithmetic and propose matched tests. Syntax and
  uniqueness are checked. Read the pairs to check whether the requested
  distinction actually holds. For arithmetic, a separate panel replaces one
  subtraction with addition, holding digits fixed. It measures sign sensitivity
  regardless of what the model proposed. A raw sum is a separately observable
  error. A preliminary contrast requires at least three pairs and two more
  failures on the risk side. This heuristic cannot establish a cause.
- **knowledge** only records an unverified question and evidence needs.
  No agreement between prompts supplies missing premises.

## Interpret the results

For prediction, compare hits / predicted against errors / total. Check missed
errors as well. For review, compare errors caught / errors against correct
answers rejected / correct answers. A zero denominator means unknown.
Rejecting everything can look perfect if the original answers were all wrong.

The panels are small and batched. Repeated answers may reflect formatting or
position bias. Before treating a pattern as a reasoning defect, retest on fresh
cases one at a time with shuffled symbols and rule order. Preserve the same
logical structure, vary the surface form, and include cases where a single
edge reversal changes the correct answer. An explanation of the cause remains
a hypothesis even if the failure replicates. This experiment changes no weights.

## First local observation

Qwen3.5-4B, BF16, greedy, one batch. The model predicted alternating risk
and answered no to all twelve implications. Six answers were wrong. Only
one of six flagged cases was wrong, compared with five of six unflagged.
Neutral review accepted all twelve. Skeptical review rejected all twelve.
Both reached 6/12 review accuracy. The prompt changed willingness to reject
without improving discrimination. The repeated output prevents attributing
the failure to any particular logical operation.

The arithmetic run produced no valid model-generated pairs in two attempts.
On five independent pairs, both sides failed every time. None of the ten
errors was the predicted unreduced sum. Both reviews rejected every answer.
This leaves the specific diagnosis unsupported.
## Reviewing an existing answer

Use [critical-assessment.txt](../scripts/entail/critical-assessment.txt)
as a general template in a fresh context for each answer. Substitute the
problem with its premises and the candidate answer. It separates the truth
of the conclusion from the adequacy of its justification. For example,
given "A implies B" and B, the claim that A must hold has a counterexample
in A false and B true. Whether A actually holds remains undetermined.
That distinction matters when scoring a critique.

For the twelve implication cases, [reasoning-review.txt](../scripts/entail/reasoning-review.txt)
specializes the prompt to an observable path. In these cases at most one
edge leaves each reachable nonterminal node. A single path suffices.
Run on an existing inference report without changing the proposals.

~~~powershell
node scripts/entail/review_inference.mjs obj/selftrain-cli/amql-cli.exe containers/qwen3.5-4b obj/inference2/report.json obj/new-review
node scripts/entail/review_inference.mjs --replay containers/qwen3.5-4b obj/inference2/report.json obj/new-review
~~~

The model's yes/no answer measures its independent solution accuracy.
AMQL separately checks every edge and the stopping condition, then compares
the verified result with the proposed answer. A broken path, incomplete
response, or inconsistent answer leaves the decision undetermined. This
check deliberately ignores the free-text verdict, which can be ambiguous.
Count unresolved cases in the denominator when reporting coverage.
A successful check here depends on the external rule interpreter and
does not demonstrate general self-correction.
