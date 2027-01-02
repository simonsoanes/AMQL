# A C# expert for Qwen4: adding and training a named routed expert

Status (2027-01-02): **design, for review.** Nothing built. It uses the expert capability as it stands
(`docs/expert-training.md`, `docs/expert-hints.md`) and the measurements in `docs/oracles.md`.

## Goal

A named expert, `csharp`, added to every routed layer of Qwen4-35B-A3B and trained for C#: the
language's semantics, the base class library, what the compiler's diagnostics mean and how to fix
them, and the idioms of modern .NET — so that the model's C# improves on *harder* problems (longer
programs, edits across files, diagnostics, BCL behaviour), while everything it does on other
topics stays as it is. It lives in an `amql-expert-v1` adapter (`expert-add --adapter`): one
directory to test, copy between machines and hand to a server; it is merged into a container only
once it has earned that.

## Why an expert, from this week's evidence

Two ways of changing the model were measured and neither improved it: a LoRA on the shared
expert (always on for every token) raised one skill and lowered another, in both reasoning modes,
and uniform attention changes traded one family for another. Both share a flaw: they change
something that runs for *every* request, so a change for C# is a change for everything.

A routed expert is different in kind. It runs only when the router picks it, and its router row is
trained with it, so the model learns *when* to send tokens to it. The expert map shows this is how
the model is organised already: its experts have purposes (980 of them do over half their work for
one concept, most in the last 16 layers), and a `c#` concept exists with experts of its own in each
layer. The new expert starts as a copy of those and is trained towards C# alone; nothing else in
the model moves.

What the oracles say the model lacks in C# (thinking off, seed 7): compiler diagnostics (28/40 — it
knows a program fails to compile and guesses the code), what a compiled program prints and throws
(34/40 — it reports one of two printed lines, misses the modify-while-enumerating exception),
runtime facts (27/40) and BCL formatting (28/40: a double's shortest repr, `TimeSpan`'s leading
zero, a minutes conversion off by half an hour). These are learnable facts and habits, which is
what a dedicated expert is for; the writing oracle shows its small programs are right (60/60 in
Python) so the gain must be sought on harder problems, which the data below is built to provide.

## What the capability gives, and its limits

- `expert-add <container> --name csharp --from c# --adapter <dir>` copies, in each routed layer, the
  `c#` concept's strongest expert byte for byte in its stored form, with its router row, per-expert
  scale and selection bias; the adapter is `adapter_config.json` + `adapter_model.safetensors`, and
  merges only into a model of the shape it was made from.
- `train --train-experts csharp:<routed layers> --train-expert-routes` trains the new expert of each
  layer (gate, up, down) and its router row, with Rowan; every other weight and router row stays
  bit-identical. The option does not combine with `--train-only`, `--freeze` or `--train-rows`.
- On a server, the adapter is added to the container (a staged update and a reload — a new expert
  changes the model's shapes, so it is never swapped in beside a served model as a LoRA is), and
  training runs over the served model with the same options; experts stored in 4-bit are widened
  for training and the result is applied by a reload.
- Limits, as documented: experts stored one tensor each (Qwen4 qualifies), routing tensors stored
  F32/BF16/F16, one expert count for every layer — and **nothing on this path has run on a GPU
  yet**; its checks are CPU tests on a tiny routed model. The 35B is the first.

## Data: four sources, in order of certainty

The expert is only as good as its rows, and every row needs an oracle that does not share the
generator's assumptions (the rule the oracles already keep).

**A. Oracle rows — exact, unlimited, template-shaped.** The C# oracles' solutions as rows: for a
reading case the prompt is the program and the completion the steps and the answer (which
diagnostic and why; what it prints and the exception's name; the runtime fact; the BCL result); for
a writing case the reference program. Tens of thousands from seeds, every answer verified by the
compiler or the runtime. Strong on facts, weak on breadth: the model may learn the templates. This
is the first stage's data and the held-out gate's data comes from seeds it never saw.

**B. Diagnostic-and-fix pairs from real code — the compiler is the oracle.** Take real C# files from
the repositories on this machine, apply one programmatic mutation at a time (remove a declaration,
rename a use, change a literal's type, read a local before assignment, assign a `char` to a
`string`, drop a semicolon, call a method with the wrong arity, use a variable outside its block),
compile with Roslyn, and keep the pairs where the compiler answers with a diagnostic. The row:
the mutated program with "why does this fail to compile?", answered by the diagnostic's id, what
it means in this program, and the fix that makes it compile (the compiler confirms the fix: the
original file). A second implementation of the same mutation, or a second compiler pass on the
repaired file, is the independent check. This is the model's weakest measured area and the rows
are real code, not templates. Target: 20–50K pairs.

**C. Problem-and-solution pairs from git history — the repositories' tests are the oracle.** A
commit that fixes a defect or adds a feature gives a problem (the file before, plus the commit's
subject as the request) and a solution (the changed methods). Kept only when the solution is the
file as the tests saw it pass; the repository's build and tests on this machine confirm that the
completion compiles. Sources: AMQL itself (idiomatic modern C#: records, pattern matching, LINQ,
`Span`, async, generics, Roslyn), the Nullify repositories, Ariadne, DesktopWidgets. These are the
*harder* problems: the change is in a real file, among real code, and the answer is several
methods long.

**D. Plain modern C# for breadth.** The same repositories as text, in chunks, so the expert sees
the language's ordinary shape — the names, the patterns, the comments — and not only question and
answer forms. A smaller share of the mix, and the stage most likely to drift the model, so it goes
last and behind the gate.

**Not used:** anything without an oracle — model-written C# explanations of C#, however plausible.

## Training

```
amql-cli expert-add containers/Qwen4-35B-A3B-nvfp4-gptq --name csharp --from c# --adapter obj/csharp-expert/
amql-cli --gpu train containers/Qwen4-35B-A3B-nvfp4-gptq --data <mix>.jsonl --out <run> \
    --train-experts csharp:<every routed layer> --train-expert-routes --steps N --device [--weights stored]
```

What moves: 40 experts × three matrices (2048×512 each) ≈ 126 M parameters, plus 40 router rows
(2048 each) — small, so the run is bound by data and forward passes, not by the step. Everything
else is frozen by construction. The router rows are trained from the start: without them the copy
scores exactly as its source and the router never distinguishes it. Stages train on A, then A+B,
then A+B+C, then +D, each from the same adapter, each gated; a stage that fails its gate is dropped
rather than compensated.

## Gates — independent of the training data

Held-out by seed and by source, never by shuffle:

1. **C# oracles, seeds never trained on**: `cs.compile`, `cs.vars`, `cs.reflect`, `cs.bcl` scored as
   text; `cs.write` by running the programs; and the harder writing templates and edit sequences
   once they exist (`TODO.md`).
2. **Real held-out commits**: problem-and-solution pairs held out of source C, scored by compiling
   and running the repository's tests on the model's solution.
3. **No regression elsewhere**: the Python oracles (`py.*`), the expert suite at both reasoning
   efforts, and `distil check`.
4. **The expert map, measured again**: the `c#` concept should rank the new expert first in most
   layers, and the other programming concepts should not lose theirs; `moe-router` on C# tokens
   shows the share the new expert takes, which says whether the router rows learned anything.

Pass = held-out C# up in the stage's families, nothing in gate 3 down beyond noise, the map shows
the expert in use. A passed adapter is the deliverable; merging it into a container is a separate
decision for production.

## Risks

- **The router may never use it.** Its row starts as the source's; if it does not move, the expert is
  dead weight. Mitigation: router rows from the start, the routing share measured, and a C#-heavy
  first batch so the gradient on the row is clear.
- **Templates learned instead of C#.** Held-out seeds catch the easy case; only gate 2 (real commits)
  catches the hard one.
- **The 4-bit expert is widened for training** and the result is applied by reload, so a trained
  expert's transportable form is the training patch next to the adapter, not the adapter alone —
  the first smoke run establishes exactly what file carries the trained expert between machines.
- **First GPU use of this path.** Phase 0 retires that risk before any data work is sunk into it.
- **Memory.** The 35B is a whole-machine job (`--gpu-memory 22`, host RAM for spilled stacks and the
  n-gram table): it runs when the card is free and the host is quiet, booked on the coordination
  board (`hydra2-5090`), never squeezed in beside Simon's use.

## Phases

| Phase | What | Done when |
|---|---|---|
| 0 | Smoke on the 35B: `expert-add --from c# --adapter`, 20 steps of `--train-experts csharp-plus:<layers> --train-expert-routes` on a few hundred oracle rows, served with the adapter, `distil check` | the adapter is written, the run trains, the served model answers with it, nothing else moved; the trained expert's transportable file is known |
| 1 | Data pipeline on the CPU: oracle rows (A); the mutation-and-diagnostic generator with Roslyn and its independent check (B); commit-pair extraction with the tests as oracle (C) | ≥ 10K rows of A and B, each family verified; ≥ 2K pairs of C from two repositories |
| 2 | Train on A, gate | held-out `cs.*` up in the trained families, gates 3 and 4 clean |
| 3 | Train on A+B, gate | `cs.compile` up on held-out seeds and on real mutated files |
| 4 | Train on A+B+C (+D if 2–3 pass), gate | real held-out commits solved more often; harder writing templates |
| 5 | Merge for production, on review | a merged container, released through the normal path |

### Phase 0, first attempt (2 January 2027)

What it established, and what it did not:

- The adapter is written: `csharp-plus` (the map already has `csharp` as an alias of `c#`, so the
  expert may not take that name), a copy in each of 40 routed layers from the `c#` concept's
  strongest expert there, 71 MB. A merged training container was made from it (expert 256 of every
  layer, the map naming it), and 600 oracle rows generated (seed 11).
- `--train-experts csharp-plus:1` means the concept's *one* strongest expert — layer 38's — not
  the new expert of every layer; the full list `0:256,1:256,…,39:256` selects all forty, and
  `--train-expert-routes` their router rows. The trainer reports the selection as intended.
- **It did not train.** With the desktop holding 7 GB of the card, the cap had to stay under
  19.8 GiB (the board's 27 GB line), and at 19, 19.5 and 19.8 GiB the trainer's memory plan put
  the weights at exactly the cap, so the training state was refused one megabyte over ("training
  would hold 19,968 MiB, past --gpu-memory's 19,968 MiB"; a shorter `--seq-len` changed nothing).
  The plan sizes the weights to the cap and adds the training state afterwards; the state needs
  the cap to exceed the weights' maximum, about 22 GiB, as the drafter runs found for their
  trainer. So the first GPU use of this path needs the whole card — a free desktop — and the
  planner's habit is worth a fix of its own (plan the weights to the cap less the training state).
- Stage B's generator exists and is tested (`cs.diagnose`, commit 122d673a): 241 self-contained
  methods from this repository, 60 diagnostic pairs in its first batch (CS0103, CS0165, CS1002),
  each confirmed by the compiler.

## Open questions

1. Sources: `--from c#` (the concept's strongest expert per layer) or explicit `--from-experts`
   chosen from the map? The default is the concept; the map's values for `c#` say whether they are
   distinct experts or spread over the layer's generalists.
2. Every routed layer, or the last 16 where purpose concentrates? Training all 40 is cheap in
   parameters; the question is whether the early layers' `c#` experts are about syntax the model
   already has.
3. One expert (`csharp`) or two (`csharp` for the language and diagnostics, `dotnet` for the runtime
   and BCL)? Start with one; split if gate 4 shows one family improving and another not.
