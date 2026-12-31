# Oracles: generated cases whose answers the interpreter or compiler gives

Status (2026-12-31): **built and measured.** `amql-cli oracle` generates cases in eight families
across Python and C#, each with an answer produced by the real interpreter or compiler and a
solution written by the generator that knows the path. The training use is the next step
(`docs/reasoning-self-improvement.md` explains why generator-written solutions are the thing to
train on where the model's own traces were not).

## Why

The model writes Python often and gets it wrong in a particular way: it loses track of its own
variables — a name bound only inside a branch and used outside it, a loop variable, a
comprehension's scope, a closure over a variable that changes. That failure has a ground truth
that needs no judge: run the program, and the interpreter says what it prints or which exception
it raises. The same holds for C#: the compiler says whether a program compiles and which
diagnostic it fails on, and a program that compiles can be run. So a generator can make unlimited
cases with verified answers — and, because it knows how each case is built, write the *method*
out as a solution, which is what a training row needs to teach.

## What there is

`src/Amql.Oracle` (a library the CLI drives):

| Family | What it asks | The oracle |
|---|---|---|
| `py.vars` | what a small program prints, or which exception it raises — 14 templates about binding: a name bound in a branch, rebinding, loop variables, comprehension scope, function locals, aliasing, closures, `del`, the walrus, late binding | the interpreter |
| `py.ops` | what an expression prints — precedence, floor division and modulo of negatives, float repr, banker's rounding, `**` associativity, slicing, `join`, f-strings, bool/int, chained comparison, list and dict operations, `find` | the interpreter |
| `py.errors` | which exception a line raises | the interpreter |
| `py.seqs` | small multi-step programs (word counts, dedupe, matrix sum, in-place swap) | the interpreter |
| `cs.compile` | does it compile; if not, the first diagnostic (`CS0103`, `CS0165`, `CS0266`, `CS0029`, `CS0815`, `CS1002`) | Roslyn, against the runtime's own reference assemblies |
| `cs.vars` | what a compiled program does — integer division, unchecked overflow, closures over changed variables, struct copies, modifying a list while enumerating it, nullable `.Value`, string vs object equality, truncating casts, deferred LINQ | Roslyn, then the program runs in-process |
| `cs.reflect` | facts of the loaded runtime — a type's name or kind, a property's type, an interface's full name, a method count, an enum's underlying type | reflection |
| `cs.bcl` | what a BCL call gives — `Join`, `Math.Round`, float sums, `int.Parse`, `AddDays`, alignment, `PadLeft`, LINQ sums, `TimeSpan` formats, `OrderBy` | the call, made in-process |

Each case is a JSON line: `id`, `category`, `prompt`, `answer`, `score: "text"`, `solution`. The
bench scores text answers exactly (`--score text`): the reply's `Answer:` line, with runs of
whitespace folded, must equal the answer. A training row is the prompt and the solution followed
by the answer line.

## The discipline

Every template states its **own** expectation of the answer. At generation, that expectation is
held against what the interpreter or compiler actually produced; a disagreement refuses the batch
with the program and the reasoning that was wrong about it. In the first session this caught six
template bugs: a compiles-case that should answer with its output, a template missing its
`WriteLine`, a nested function's indentation, `var x = null` being CS0815 and not CS0221, a
definite-assignment case whose constant condition let the compiler prove the assignment after all,
and a program that prints and then raises needing both in its answer. The oracle is the authority;
the generator's reasoning is what is being checked.

```
amql-cli oracle families
amql-cli oracle generate --per 40 --seed 7 --out obj/intel/oracle/batch-7.jsonl --rows obj/intel/oracle/rows-7.jsonl
amql-cli oracle verify --cases obj/intel/oracle/batch-7.jsonl     # every Python answer, by a fresh run
amql-cli --gpu entail bench <container> --weights stored --cases obj/intel/oracle/batch-7.jsonl --score text --no-think --batch 8 --report r.json
```

Python runs in one isolated interpreter process per batch (`python -I`, a fresh namespace per
case, output captured); set `--python` if the interpreter is elsewhere. C# compiles with Roslyn
(`Microsoft.CodeAnalysis.CSharp`, from the NuGet cache) against the runtime's reference
assemblies, and runs in the oracle's own process with `Console.Out` captured.

## The writing oracle

Reading is not writing. The model read every binding trap correctly, yet the failure it is known
for is losing its own variables in code it writes over a long context. `py.write` measures that:
a specification, a reference program the template wrote, and a hidden test set whose expected
values a second, differently written implementation produced — generation runs the reference
against the tests and refuses the case unless every test passes, so the tests are right by two
constructions, not one.

Twelve templates, each about holding state across steps: the longest run of equal values with a
value that breaks runs (`longest_run`), the smallest missing positive integer, a conditional
discount with rounding, run-length encoding, cumulative sums, the sum of the k largest, rotation
with wrap-around, elementwise flags, the index of the farthest pair, word lengths in first-seen
order, counting returns to zero, and summing until a stop value (returning a tuple).

The model's reply is a program. The bench collects it unscored (`score: execute`, outcome
`unscored`); `oracle score` then extracts the fenced Python from each reply, runs it in its own
interpreter process with a time limit, calls the function with each test's arguments, and reports
what happened — every test passed, which tests failed, or the exception: `NameError` in the
model's own code is the finding the family exists for.

```
amql-cli oracle generate --families py.write --per 60 --seed 7 --out write.jsonl --rows rows.jsonl
amql-cli --gpu --gpu-memory 24 entail bench <container> --weights stored --cases write.jsonl --no-think --batch 4 --report write-off.json
amql-cli oracle score --cases write.jsonl --report write-off.json
```

On a shared card, `--gpu-memory` bounds what the process holds; for this 35B the floor on the
device is about 24 GiB (a 22 GiB cap spills expert stacks to host memory and still leaves no
room for a batch's KV).

A training row for a writing case is the reference program in the block the prompt asks for.

**Measured (Qwen4-35B-A3B, thinking off, greedy, 60 cases, seed 7): 60 of 60 programs passed
every test** — every one of the twelve functions written correctly, first time. The oracle runs
and scores as designed; the templates are too small to reach the failure. Losing a variable
happens in longer programs with more names live at once, and across a series of edits to the
same file — so the next writing templates are longer programs (several interacting
accumulators, nested structures, branches that rebind) and **edit sequences**: a file, a run of
change requests in separate turns, and tests on the final file, which is the agent's situation.

## Baking: training on the corpus over a served model

`oracle bake` is the pipeline's first form, and it is built to a single shared GPU: nothing it
does loads a second copy of the model.

```
amql-cli oracle bake --server http://127.0.0.1:8000 --model <id> --out obj/intel/oracle/bake-1 \
    --families py.write,cs.write,py.vars,cs.compile --per 60 --seed 1 --wait-idle
```

1. **The corpus, from one seed; the gate, from another.** Rows (the reference program for a
   writing case, the steps and the answer for a reading one) are generated under `--seed`; the
   held-out gate cases under `--gate-seed`, so nothing the LoRA trains on is scored.
2. **Training on the served engine.** The rows are sent as a hot adapter-run (`kind: lora`,
   `--layers 39 --rank 8` by default — the site the earlier experiments found keeps a gain
   without collateral — 120 steps) and the server trains between its requests.
3. **The gate through the server.** The trained LoRA is uploaded as an adapter and each held-out
   case is asked twice, plain and with `"amql": {"lora": "<name>"}` per request; replies are
   scored as the oracle scores them (an answer line for reading, the program run for writing).
4. **A verdict, kept or not.** The patch is kept only if the held-out score does not fall overall
   and no family falls by more than a tenth of its cases; otherwise it stays under the run's
   folder with `verdict.json`, and the adapter is removed from the server (kept and named per
   request with `--serve`).

With `--wait-idle` the bake waits for a moment with no request in flight. What is not built:
a loop that takes the next seed when idle and the corpus has grown, several bakes compared on
the gate with the best kept, and a schedule that follows the GPU ledger — all on `TODO.md`.

## Measurement

Qwen4-35B-A3B, thinking off, greedy, 320 cases (40 a family, seed 7); report
`obj/intel/oracle/base-off-7.json`. Answers compared as text, a repeated `Answer:` prefix and a
`System.` namespace prefix ignored:

| Family | Correct | What the misses are |
|---|---:|---|
| `py.vars` | 40/40 | — |
| `py.ops` | 40/40 | — |
| `py.errors` | 40/40 | — |
| `py.seqs` | 39/40 | one running total off by three |
| `cs.compile` | 28/40 | knows it does not compile, guesses the code: CS0810 for CS0815, CS0029 for CS0266 |
| `cs.vars` | 34/40 | reports the first of two printed lines as the whole output; the modify-while-enumerating exception |
| `cs.reflect` | 27/40 | `string`'s method count (85 for 139); `IEnumerable` for `IEnumerable`1` |
| `cs.bcl` | 28/40 | `0.3` for the double's repr; a minutes-to-TimeSpan conversion off by half an hour; `2:42:00` for `02:42:00` |
| **overall** | **276/320** | |

**The model reads short Python correctly.** Every binding trap — a name bound only in a branch, a
comprehension's scope, a closure, a walrus — was answered right when the program was in front of
it. The failure the model is known for, losing track of its own variables, happens in code *it
writes* over a long context, which this oracle does not measure: it asks the model to read. The
oracle that would is a **writing** one: a specification with tests, the model's program run
against them, and the tests' verdict as the answer. That is the next family.

The C# misses are mostly learnable facts and formatting — diagnostic codes, the runtime's member
counts, `TimeSpan`'s leading zero, a double's shortest repr — which is what training on verified
cases is for.

## Limits

- The templates are finite and named; a model trained on them can learn the templates. The
  answer to that is held-out families and new templates, not fewer checks.
- A solution's wording is the generator's. Varying the phrasing is future work; the steps are
  right by construction.
- The runtime facts (`cs.reflect`) are facts of the machine's runtime; they are true of .NET 11
  here and could differ on another version.
