# Agent brief — Industrialise verified Entail authoring in AMQL

## Assignment

Build a reusable AMQL feature that turns a bounded reasoning contract into
a verified, inactive Entail adapter. Let a frozen local model implement
small typed operations and propose how to compose them. Check each operation
independently, then check the complete composition against the original
problem. When the model cannot connect correct operations, support a
budgeted search over the verified catalogue. Report who supplied the plan.

Deliver production C# code, CLI help, a documented library API, versioned
file formats, tests, a reproducible local evaluation and an operator guide.
The Node scripts are executable research references. A normal production
run should work without Node, Python, a remote teacher or a particular model.
Treat names and defaults below as proposed interfaces. Follow current AMQL
conventions where they differ and document the final choices.

**Start with the offline verification path.** Demonstrate the complete path
from a declarative contract and recorded model replies through an exported,
reopened and tested adapter before adding live generation or search.

## Success and scope

A new bounded task should require a contract and a trustworthy independent
checker. It should require no new CLI verb, task switch, prompt template,
handwritten Entail program or edit to the search algorithm. Where a new
checker is necessary, add it through a versioned, trusted registry.

Scope this assignment to diagnosis intake, typed authoring, verification,
composition, search, export and a validated training handoff. Keep live
model weights, server configuration, active adapters and personas unchanged.
Do not train, install, promote, bake or activate candidates as part of
authoring. Astra's separate project owns training material and fine-tuning.
Knowledge retrieval, factual grading and arbitrary general reasoning are
outside the first release.

## Read first

| Area | Evidence and implementation |
|---|---|
| Why this exists | [Recursive improvement design](entail-recursive-improvement.md), [flaw audit](entail-flaw-audit.md) |
| Language and runtime | [Language](entail-language.md), [adapter semantics](entail-adapter.md), [compiler and interpreter](../src/Amql.Entail/EntailProgram.cs), [sparse adapter](../src/Amql.Entail/EntailSparseAdapter.cs) |
| Typed rule authoring | [Experiment](entail-typed-authoring.md), [bounded parser and compiler](../scripts/entail/typed_entail.mjs) |
| Decomposition | [Design](entail-decomposition.md), [recorded results](entail-decomposition-results.json), [library and search](../scripts/entail/decomposition.mjs), [tasks and checkers](../scripts/entail/decomposition_cases.mjs) |
| Reproduction | [Generation](../scripts/entail/decomposition_generate.mjs), [runner](../scripts/entail/decomposition_run.mjs), [tests](../scripts/entail/decomposition.test.mjs) |
| Integration | [CLI dispatcher](../src/Amql.Cli/Program.Entail.cs), [self-train](entail-self-train.md), [interface parser](../src/Amql.Cli/EntailSelfTrain.cs), [Astra handoff](entail-decomposition-astra.md) |

Inspect the current working tree before editing. Preserve unrelated work.
Check that the build being exercised contains the new commands. Record its
identity and build command. Do not rely on a particular local obj directory.

## What the prototype established

One greedy Qwen3.5-4B run implemented all six supplied local operations
correctly on 222 input tuples. The model composed one of five goals exactly.
One repair per failed goal added no passes. Filtering the catalogue by type
gave zero exact plans. Direct generation passed one goal under the original
grammar and three after enabling absolute value on the same responses.

Handwritten plans and a separate bounded search both solved all five using
the model's operations. Each passed 30,032 valid and 37 negative input
cases in the interpreter. Search tried 1 to 57 candidates per goal. The
experiment supplied the operation contracts, checkers and a search shape
suited to the tasks. It did not show autonomous invention of those contracts,
unrestricted synthesis, improved model intelligence or live routing accuracy.
Preserve these distinctions in the product and reports.

## Architecture and trust boundaries

Keep parsing, typing, compilation, verification and search independent of
model loading and serving. Prefer the existing Amql.Entail library or a
small authoring library referencing it. Keep CLI orchestration thin. Avoid
a dependency from the core library back to Amql.Cli.

| Component | Responsibility |
|---|---|
| Contract reader | Validate schema version, domains, dependencies, bounds, checker identity and explicit input order before loading a model. |
| Proposal provider | Generate or replay exactly one rule or plan per request. Use AMQL's existing tokenizer, chat template, inference and cancellation facilities. |
| Typed compiler | Parse a restricted grammar into a canonical typed tree. Interpret it directly and lower it to generated Entail source. |
| Reference checker | Compute expected results independently. A checker cannot read candidate implementations or modify a run. |
| Verified catalogue | Hold immutable, versioned operations with their evidence and input contracts. Resolve references by identity and digest. |
| Planner | Accept model call trees, lower them into a typed acyclic graph and support a separate search provider. |
| Qualifier | Compare reference, typed evaluator, Entail interpreter and reopened sparse adapter. Test negative behavior and isolation. |
| Run store | Persist inputs, lineage, budgets, diagnostics and artifacts. Support replay, interruption and compatible resume. |

Use trusted built-in checkers or complete declarative tables for v1. Resolve
registered checker IDs through application code. Never execute model-provided
scripts, assemblies, paths or arbitrary expressions. Reject arbitrary code
and unknown operators. The model may suggest a decomposition and describe
a missing checker. It cannot certify itself, edit expected outputs, choose
qualification cases or set a verified flag.

## Proposed CLI and artifact contract

These commands describe the intended interface. They are not available in
the prototype. Add the chosen verbs to the dispatcher, usage text and tests.

~~~powershell
amql-cli entail author validate --spec task.json
amql-cli entail author run --spec task.json --responses replies.jsonl --tokenizer <tokenizer-dir> --out runs/offline
amql-cli entail author run --spec task.json --container <container> --out runs/live --search on-failure --seed 1234
amql-cli entail author resume --run runs/live
amql-cli entail author verify --run runs/live --tokenizer <tokenizer-dir>
amql-cli entail author export --run runs/live --out candidates/task-v1
~~~

For offline qualification supply the partner tokenizer explicitly or resolve
it from a named local profile. No model weights are needed to replay recorded
proposals. Validation, dry runs and replay must not contact a serving engine.
Support machine-readable output, actionable diagnostics and nonzero exit
status for invalid input, inconclusive verification, budget exhaustion,
cancellation and failed qualification. Distinguish these states in JSON.
An unsuccessful search means no solution was found within the stated bounds.

### Worked contract

Use the following as a documentation fixture. Implement an equivalent
schema with a checked-in example and validator tests. The goal admits a
request when at least one credential is valid and no suspension is active.
Tables are in lexicographic input order, last slot varying fastest. A bit
maps to false or true. Results in Boolean tables use 0 and 1. Explicit
slot order is authoritative. Do not infer it from JSON object key order.

~~~json
{
  "version": 1,
  "id": "entry_permission",
  "inputs": [
    {"name":"badge","type":"bit"},
    {"name":"pass","type":"bit"},
    {"name":"suspended","type":"bit"}
  ],
  "output": "bool",
  "goal": "At least one credential must be valid and suspension blocks entry.",
  "checker": {"kind":"table","values":[0,0,1,0,1,0,1,0]},
  "operations": [
    {"id":"anyvalid","inputs":["bit","bit"],"output":"bool",
     "description":"At least one local input is true.",
     "checker":{"kind":"table","values":[0,1,1,1]}},
    {"id":"unblocked","inputs":["bit","bit"],"output":"bool",
     "description":"First local input is true and second is false.",
     "checker":{"kind":"table","values":[0,0,1,0]}}
  ]
}
~~~

Example recorded responses follow. A model implementing a local operation
sees local positional names a, b and so on. A planner sees the mapping
from outer slot names to positions and the verified public signatures.
Neither sees the reference tables. Extend the prototype's alphabetic name
parser to allow safe identifiers such as any_valid. Reject collisions with
reserved words and slot names.

~~~jsonl
{"kind":"rule","target":"anyvalid","expression":"a or b"}
{"kind":"rule","target":"unblocked","expression":"a and not b"}
{"kind":"plan","target":"entry_permission","expression":"unblocked(anyvalid(a,b),c)"}
~~~

The fixture must pass 4 + 4 local tuples and 8 goal tuples. A useful
negative control is unblocked(anyvalid(a,c),b). Both operations remain
valid, yet the first failing input is 0,0,1. The plan allows a suspended user with no credentials. The evaluator
must report the goal failure and retain both verified operations.

## Implementation milestones

### 1. Deterministic core and typed contracts

- Begin with bit and digit inputs, Boolean and digit results, signed integer
  intermediates and explicit signatures. Support one to four inputs for
  parity and make the bound configurable within a documented resource cap.
  Reject implicit conversions, cyclic dependencies, missing inputs, unknown
  fields, duplicate names and incomplete or out-of-domain reference tables.
- Accept a small familiar expression syntax. Include Boolean logic, integer
  comparisons, addition, subtraction, min, max, absolute value and typed
  selection. Define precedence, tie handling and permitted arity. Support
  the existing prefix array representation through the same canonical tree
  if practical. Emit diagnostics with a node path, expected type and actual
  type. Avoid parsing general Python or JavaScript.
- Check arithmetic overflow and output bounds. For the initial finite
  domains enumerate every valid tuple. Compute domain sizes with checked
  arithmetic before allocating. Reject unsupported sizes explicitly.
- Lower the canonical tree to Entail with generated symbols, scoped bindings,
  deterministic naming and shared expressions. Reuse EntailCompiler.Compile
  and EntailInterpreter.Answer. Test translator correctness independently of
  task correctness. Bound depth, node count and expanded size before lowering.

### 2. Independently verified operations

- Accept structured defect evidence from a run or a standalone task. Store
  the predicted weakness, observed counterexample, reproduction conditions,
  controls and checker reference separately. A self-reported weakness is
  a hypothesis. A reviewer disagreement cannot establish truth.
- Allow caller-specified or model-proposed subgoals. Resolve each proposal
  to a known versioned checker or an independently supplied table. Where
  that is impossible, record unresolved premises and required research.
  Do not silently supply a guessed truth table or approve a circular check.
- Verify all local inputs, including values the current parent never uses.
  Independently check the typed implementation, emitted program and token
  bindings before advertising a reusable operation. Retain failures without
  publishing them. A failure in a required dependency blocks its dependents.
- Cache semantic verification by canonical tree, signature, checker and
  domain versions. Separately key compiled and runtime evidence by compiler,
  tokenizer, frame, adapter format and runtime identity. An implementation
  change invalidates dependent plans. A new tokenizer requires fresh binding
  and runtime checks. Never trust a saved status without checking provenance.

### 3. Composition, diagnostics and repair

- Support arbitrary bounded typed trees and reusable named intermediate
  results. Intern common subexpressions into a directed acyclic graph.
  Resolve local argument positions once, reject cycles and dangling names,
  then verify each bound node against its local reference on reachable tuples.
- Keep an independent whole-goal check. Local validity does not establish
  correct variable pairing, argument order or operator choice. Capture the
  first divergent node when known. If all nodes agree locally but the goal
  fails, classify the fault as composition and include one counterexample.
- Record the first proposal before feedback. Give the model the smallest
  useful diagnostic, affected subexpression and a development example.
  Preserve passing nodes. Recheck changed nodes, all affected parents and
  prior passing cases. Stop on a repeated canonical proposal, no progress,
  exhausted budget or cancellation. Keep best and last attempts separate.
- Make catalogue filtering configurable. Include each operation's signature,
  role, local parameter order and consequences. Preserve unfiltered runs
  as an evaluation control. Fluent output and matching types are never
  sufficient to publish a candidate.

### 4. Bounded synthesis fallback

Implement model-only, search-only and model-then-search modes. Start by
reproducing the two-pair search in the prototype. Then add a general
type-directed enumerator that handles the three-input fixture above,
asymmetric trees, unary chains, repeated inputs and reusable subgraphs.
Do not hardcode a four-input permutation or task-specific function names.

Enumerate deterministically by increasing cost. Prune incompatible types,
canonicalize symmetric operands only where commutativity is established
and deduplicate equivalent results over complete bounded domains. Search
may eliminate candidates using counterexamples. Never merge candidates
solely because they agree on a small sample. Track attempts, prunes,
resource use and the winning plan. Re-run the complete independent
qualification suite before export even if search saw every input.

Proposed starting limits are two repairs per failed proposal, 96 expanded
nodes, depth 12 and 2,000 search candidates. Also impose explicit limits
on input bytes, total model calls, generated tokens, domain size, wall time,
memory, compiler output size and concurrency. Expose effective limits in the
manifest. Provide shared cancellation and stop outstanding work promptly.

### 5. Real adapter qualification and export

- Allocate a unique program identity and frame for each interface. Resolve
  partner token IDs using the actual tokenizer. Check merged tokens,
  whitespace, neighboring text and all required outputs. Reject ambiguous
  or unbound encodings. The shared `@...?` prototype frame is unsuitable
  for simultaneous deployment.
- Compare the independent reference with the typed evaluator, interpreter
  and an exported adapter reopened via EntailSparseAdapter.Write and Open.
  Replay real token sequences through IEntailAdapter. Assert exact timing,
  expected output and silence everywhere else. Count forbidden, forced or
  preferred tokens as effects even when the sampled answer is unchanged.
- Test truncation, extra fields, bad separators, out-of-range inputs,
  repeated frames, state reset, quoted examples, ordinary conversation and
  multiple adapters together. A valid frame embedded in untrusted text can
  still trigger an adapter. Use trusted routing or explicitly scoped
  sessions. A unique marker alone cannot prevent that failure.
- Keep failed artifacts quarantined. Publish only after a fresh verification
  against the export manifest. Write into a temporary directory and commit
  atomically to a new destination. No edits to active adapter registries.
- If a valid natural-language interface exists, validate the actual
  SelfTrainInterface with the existing parser and generation path. Emit
  program.entail.txt and program.interface.json together. Otherwise mark
  the artifact structured-only and list missing interface fields. Never
  fabricate phrases or classify a successful build as training readiness.

## Run state and reproducibility

Persist an immutable manifest with run and parent IDs, contract digest,
catalogue versions, model/container and tokenizer fingerprints, template,
prompt and checker versions, runtime/build, decoding settings, seeds and
effective budgets. Store append-only attempt records and content digests
for emitted artifacts. Keep credentials out of logs and support retention
controls for prompts and local source material.

Use distinct states for proposed, rejected, verified operation, composed,
qualified, exported, unresolved, cancelled and exhausted. Resume only
compatible completed work. A partial write, edited source or mismatched
checker must trigger revalidation or an explicit refusal. Support replay
of saved answers without loading the model. Distinguish model error,
unsupported syntax, invalid contract, compiler divergence, infrastructure
failure and verifier failure. A timeout is never a failed reasoning test.

## Acceptance suite and handover

| Test | Required evidence |
|---|---|
| Worked fixture | Load via documented CLI, replay both rules and plan, qualify eight cases, export and reopen. Reject the incorrect wiring with the expected witness. |
| Generality | Add at least one new goal from a data file alone. Demonstrate a mixed-type nested goal and one topology the old pair search cannot express. |
| Negative and mutation tests | Reject wrong types, invalid ranges, swapped slots, tampered manifests, unknown operations, missing checkers, cycles and budget violations. No candidate published. |
| Regression | Replay the [recorded operations and plans](entail-decomposition-results.json). Match the five known control programs on every valid tuple. Record intentional diagnostic or grammar changes separately. |
| Runtime | Differential tests across typed evaluation, interpreter and reopened adapter. Zero unexplained mismatches or side effects in the declared isolated operating mode. |
| Lifecycle | Interrupt and resume, change the tokenizer and checker, run two jobs concurrently, verify cache invalidation, atomic export and absence of cross-run state. |
| Evaluation | Compare direct generation, full and filtered plans, repairs, reference plans and search with the same frozen base and cases. Report exact tasks, errors, abstentions, costs, latency and peak memory per stage. |
| Training boundary | Show a validated interface handoff and a structured-only case. No deployment, training or weight changes. |

Place automated C# tests alongside [AMQL tests](../tests/Amql.Tests).
Retain deterministic, CPU-only replay tests for CI. Keep GPU and live-model
experiments separately runnable. Report exact build and test commands,
hardware, failures and skipped checks. A weak model result is a legitimate
finding. Do not tune the evaluation data or redefine success to improve it.

Before handing over, include a one-command example, schema reference,
run directory map, troubleshooting guide and measured baseline. Explain
which decisions the model made, which were supplied by a human, which
were selected by search and which remain unverified. Keep development
cases and all derived material out of Astra's training corpus. Use fresh
held-out problem families for any claim about generalization after training.


