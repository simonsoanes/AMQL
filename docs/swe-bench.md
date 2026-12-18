# Agentic coding benchmark: `amql-cli swe-bench`

`swe-bench` measures how well a model fixes issues in a codebase, in the style of DeepSWE and SWE-bench.
The model gets a small C# repository and an issue. It works on the repository through a coding toolset
modelled on Ariadne's, and is graded by tests it never saw.

```powershell
amql-server --model my-model=containers/<model> --urls http://127.0.0.1:8317
amql-cli swe-bench run --endpoint http://127.0.0.1:8317/v1 --model my-model --effort low --out runs/my-model
amql-cli swe-bench check
amql-cli swe-bench tools
```

- **`run`** talks to any OpenAI-compatible `/v1/chat/completions` endpoint (amql-server, llama-server, vLLM).
  - It writes `report.json` and, under `--out`, each task's messages and the files the model changed.
  - `--attempts N` runs each task N times and also reports pass@N.
  - `--task a,b` picks tasks.
  - `--effort` / `--no-think`, `--max-tokens` and `--temperature` set the sampling.
  - `--max-turns N` replaces each task's own `max_turns`, and `--from <dir>` starts each task from the files an
    earlier run kept (that run's `--out`: `<dir>/<task>/changed` laid over the repository; files it deleted come
    back). The model gets a new conversation, told that earlier work is in the workspace and how its tests
    stand. Say both beside a score: it is no longer one attempt within the task's limit.
  - `--check-before-finish` sends amql-server's [check-before-finish](server.md#calls-held-to-the-tools) relation
    for this toolset, `edit_file|create_file:run_build|run_tests:report_completion`: after an edit, a reply that
    would end the turn or report completion first runs a build or the tests. Other servers ignore it. The
    server's stall rule is a server option (`--stall-rule K`).
  - `--seen-values` asks amql-server to hold the `path` of `read_file` and `edit_file` to names already in the
    conversation ([server.md](server.md#calls-held-to-the-tools), "Seen values"). `create_file` stays free.
    Other servers ignore the field.
- **`improve`** runs the tasks again and again, improving between rounds, until every task passes
  ([below](#improving-until-every-task-passes)).
- **`check`** proves each task can be used:
  - its repository builds and passes its own tests;
  - its `fail_to_pass` tests fail there;
  - with the reference solution laid over it, every named test passes.
- **`tools`** prints the tool definitions the model gets.

## Nothing reaches the machine

Every part of a run is in memory, so a model's commands cannot harm the machine it runs on.

- **Files:** the workspace is a `VirtualFileSystem` (`src/Amql.Bench`), loaded from the task's folder once.
  Paths cannot leave its root (`/repo`). Only the trajectory is written back to disk, under `--out`.
- **Builds and tests:** Roslyn compiles the workspace in memory, and its tests run in this process, on a
  thread of their own, in a collectible load context.
  - **API allow-list.** Before anything runs, the code is checked against an allow-list: the core types,
    collections, LINQ, text, regular expressions, globalisation and numerics. Files, processes, the network,
    threads, reflection, native code and the environment do not compile (error `BENCH001`). Neither does goto,
    unsafe code, stackalloc or a finaliser.
  - **Step budget.** Every loop body and every method, accessor and lambda gets a call into a step budget, so
    an endless loop, unbounded recursion or runaway allocation fails its test instead of hanging or crashing
    the run.
  - **Line numbers.** The budget calls are inserted without new lines, so errors and stack traces point at
    the model's own lines.
- **Terminal:** `run_terminal` is a small POSIX-style shell written in C#. Over the same files it has:
  - `pwd`, `cd`, `ls`, `cat`, `head`, `tail`, `wc`, `grep`, `find`, `echo`, `mkdir`, `rm`, `mv`, `cp`,
    `touch`, `diff` and `sed -n`;
  - `git status/diff/log` against the starting tree, and `dotnet build/test` on the in-memory compiler;
  - pipes, redirection, `&&` and `;`.

  Any other program is "command not found".

## The tools

The model gets the tools of Ariadne's coding agent, with the same names, parameters, result shapes and error
messages:

| Tool | What it does |
|---|---|
| `read_file` | lines as `L<n>:<hash>│text`, with a header; files over 600 lines are windowed, with an outline |
| `edit_file` | anchored edits (replace, delete, insert_after/before, replace_text): verified, atomic, refused when brackets would stop balancing, fresh anchors returned |
| `create_file` | new files, `overwrite` for rewrites, with warnings when a rewrite drops lines or looks cut off |
| `create_directory`, `list_directory`, `glob`, `search_files` | the tree |
| `search_file_content` | regex or literal search, with anchored context lines |
| `get_current_directory`, `change_directory` | the working directory |
| `run_build` | errors and warnings with file and line, and what is new or fixed since the last build |
| `list_test_suites`, `run_tests`, `get_test_results` | test runs with a summary; per-test messages, stack traces and output |
| `run_terminal` | the virtual shell |
| `update_task_list` | the plan, shown back in the system prompt each turn |
| `report_completion` | ends the episode; checked against the session's real tool results |

`report_completion` gates its claim as Ariadne's does. 'Succeeded' is refused:

- when the code changed after the last build or test;
- when the last test run failed;
- when a check is marked Passed without the `correlation_id` of a passing call;
- when tasks are still open.

After three refusals the claim is accepted, downgraded to Partial. The report records the status, but the
grade comes only from the hidden tests.

## A task

```
<id>/
  task.json   id, difficulty, problem (the issue), fail_to_pass, pass_to_pass, max_turns
  repo/       the starting repository: src/, tests/ and a .csproj
  hidden/     test files laid over the workspace only when grading
  solution/   files that make the reference fix, for check
```

- **Tests** are xUnit-style (`[Fact]`, `[Theory]` with `[InlineData]`, `Assert`), supplied by the sandbox.
  Test ids are full names, `Namespace.Class.Method`; a theory passes when all its cases pass.
- **Grading** lays `hidden/` over the model's final workspace and runs the named tests. A task is resolved
  when every `fail_to_pass` test passes and every `pass_to_pass` test still does; a workspace that no longer
  builds resolves nothing.

The first eleven tasks in `benchmarks/swe` are seven easy single-file fixes and four harder multi-file ones (five expert tasks, meant to defeat current models, are listed in [its README](../benchmarks/swe/README.md)):

- `inventory-reservations`: split allocations, idempotent release, rollback on a failed order;
- `expression-parser`: unary operators, a right-associative power operator, error positions threaded from the
  tokenizer through the parser;
- `calendar-recurrence`: month-end clamping, exclusions, weekly rules on several days;
- `ledger-transfers`: atomic transfers, exact allocation in cents, a new split operation.

## Improving until every task passes

```powershell
amql-cli swe-bench improve --endpoint http://127.0.0.1:8000/v1 --model my-model --rounds 10 --out runs/improve
amql-cli swe-bench improve --endpoint http://127.0.0.1:8000/v1 --model my-model --improve playbook,entail,lora
amql-cli swe-bench improve --endpoint http://127.0.0.1:8000/v1 --model my-model `
    --improver-endpoint https://api.openai.com/v1 --improver-model <model> --improver-key $env:OPENAI_API_KEY
```

Each round runs every task (`--failing-only`: only those not yet passed) and grades it on its hidden tests.
While any task fails, an **improver** model is shown the failures and changes what the next round runs with.
The loop ends when every task passes in one round (exit 0) or after `--rounds` (default 10; exit 1).

- **A teacher.** `--teacher-endpoint` and `--teacher-model` (key: `--teacher-key`, else `AMQL_TEACHER_KEY`) name
  another, usually larger, model. After a round it attempts, once, each task the model under test has not
  resolved, with the same tools and no playbook. An attempt of its that passes the hidden tests is training data
  for the LoRA (`--improve` must include `lora`), exactly as the model's own passed attempts are; one that fails
  is not used. Its attempts are kept under `teacher/` and in `improve.json`.
- **The improver.** By default the model under test, on the same endpoint and key: the model improves itself.
  `--improver-endpoint`, `--improver-model` and `--improver-key` (else `AMQL_IMPROVER_KEY`, else
  `OPENAI_API_KEY`) name any OpenAI-compatible model instead. It gets the current playbook, the score, and per
  failed task the issue, how many hidden tests passed (never which, or what they test), any build error, the
  completion it reported, its last 40 steps (each call with the start of its result), its last words, and how
  the attempt ended as the agent could have seen for itself: whether the workspace builds, which of its own
  tests fail and why, and the work plan with each item's outcome when the attempt was staged. It is told that
  every lesson must answer something shown there. It answers one JSON object.
- **What an improvement changes** (`--improve`, comma-separated):
  - **`playbook`** (always): general lessons, put in the system prompt under *Lessons from earlier attempts*.
    The improver is told never to name a task, a file or a fix, so the lessons carry to tasks it has not seen;
    nothing enforces that, so read `playbook-best.md` before trusting a score.
  - **`entail`**: the improver may also write an Entail program, for a failure that is a token-level habit a
    rule can fix exactly (a loop, a malformed call). It gets [the language reference](entail-language.md)
    (`--entail-reference`). The program is compiled by the server as an [adapter run](server.md#adapter-build-runs)
    over the model; one that compiles is loaded beside it (`PUT …/adapters/{name}?kind=entail&when=idle`), and
    a compile error is shown to the improver in the next round. The run has no cases, so it needs only the model's
    tokenizer and works for a model of any size.
  - **`lora`**: after each round, a LoRA is trained by the server (an adapter run) on the model's own replies in
    the attempts that passed: one example per reply that made calls, the conversation before it as the prompt
    and the reply as the model's template writes it (calls in its own syntax) as the completion. It replaces
    the previous round's LoRA. `--lora-arguments` passes lora-train's options (default
    `--rank 8 --steps 40 --keep-best`). Training runs on the server's CPU: minutes per step on a large model.
  - Entail and LoRA need amql-server (adapter runs and live adapters), and `--api-key` when it has one.
    Adapters added stay loaded when the run ends; the last lines say which.
- **Keeping the best.** A round that resolves fewer tasks than the best so far is undone: the playbook goes
  back to the best one, the adapters added since are removed, and the improver is told its last change made
  things worse.
- **Going on from the last round** (`--continue`). Each task's attempt starts from the workspace its last
  attempt left, and is told the state of its tests, instead of from the repository. Work that no longer builds
  does not replace work that did. A task resolved this way was resolved with every round's turns, not one
  round's: say so beside the score.
- **Staged attempts** (`--staged`), [below](#staged-attempts), apply to every round.
- **Output** (`--out`, default `runs/swe-improve-<time>`): `round-<n>/<task>/` as `run`'s trajectories,
  `playbook-r<n>.md` for each revision, `playbook-best.md`, and `improve.json` with each round's score,
  playbook, adapters, results and the improver's analysis.

Passing every task this way shows the loop can fit these tasks, not that the model got better at coding: the
improver sees the tasks it is graded on, and a LoRA trains on their solutions. Hold some tasks out (`--task`)
and run them with `run --playbook runs/improve/playbook-best.md` (and the adapters left loaded) to measure a gain.

## Staged attempts

```powershell
amql-cli swe-bench run --endpoint http://127.0.0.1:8000/v1 --model my-model --staged --task exact-algebra
amql-cli swe-bench improve --endpoint http://127.0.0.1:8000/v1 --model my-model --staged --candidates 3 --continue
```

A plain attempt is one conversation: on a large task it fills with files read and re-read, and the model codes
before it has taken in the specification. `--staged` (on `run` and `improve`) splits the attempt so that each
question put to the model is small, and the sandbox, not the model, decides what is kept:

1. **Survey.** The model explores with tools that change nothing (read, search, build, run tests; a call to any
   other is refused) and answers with a work plan: 3 to `--max-items` (12) items in order, each with its goal,
   where its rules are in the specification, its files and how to test it. No plan in the answer: it is asked
   once more; still none: the whole issue is one item.
2. **Items.** Each item is a conversation of its own, of at most `--item-turns` (30) turns. It starts from the
   workspace the earlier items left and is told the issue, the plan with each item's outcome, its own item,
   the state of the workspace's tests, and the notes earlier items handed on (their completion summaries). It
   is asked to write tests for its item from the specification, then implement it.
3. **Judgement.** After each item the harness builds the workspace and runs every test in it. Work that does
   not build, or after which a test that passed before fails or is gone, is thrown away: the item is tried once
   more, told why, from the workspace as it was. Thrown away again, the item is marked failed and the next one
   starts without it.
4. **Candidates** (`--candidates`, default 1). Each item is worked that many times from the same workspace (the
   first at the run's temperature, the rest at 0.8); of those not thrown away, the one with the most passing
   tests is kept.

The judge is the tests the model can see: the repository's and the ones it writes. The hidden tests are run
once, at the end, to grade; nothing of them reaches the model or the judgement. An attempt's turn limit is the
survey plus `--item-turns` an item and candidate, not the task's `max_turns`, so a staged score is not
comparable turn for turn with a plain one. The completion reported is `Staged <kept>/<items>`; `--out` keeps
`plan.json` and one `stage-<n>-<item>.json` conversation a stage.

## Kaja-Ink

Kaja-Ink (Inkling 2 Mini with its five adapters) was served by amql-server with `--think --thinking-budget 3072`
and run greedily, one attempt per task. Each row adds one generic change, in the server or in entail, not in the
model:

| run | change | resolved |
|---|---|---|
| 1 | baseline | 2/11 |
| 2 | a refused repeated call keeps the other tools open | (stopped after 7 tasks: 1) |
| 3 | + line marks shown once a call names a line by one; stop-circling counts repeats inside the reasoning only | 5/11 |
| 4 | + `"1"` and `1` compare as the same call; a short value that opens with a mark names one | 5/11 |
| 5 | + every tool with a stale call is withheld; stop-circling's backstop is left to the server (`--const BUDGET=4096`) | 6/11 |
| 6 | + `--copy-prior` (experimental) | (stopped after 5 tasks: 1, where run 5 had 3) |
| 7 | run 5 + a name-first call may open after an announcing colon | 4/11 |
| 8 | run 7 with the identity bake's suppression round redone (copies names again) | 5/11 |

What each fixed:

- **Dead ends (run 2).** The repeated-call guard used to regenerate the reply with every call closed. In an
  agent loop that leaves nothing to do: the model described its fix in prose, the harness asked it to go on, and
  it copied that reply until the episode ended. That ended 6 of the 9 failures in the baseline.
- **Invented anchors (runs 3 and 4).** The server hid the line marks (`L5:924aa8│`), so every anchor the model
  wrote was a guess (`L1:a1b2c3d4e5f6`).
- **Reasoning cut off (runs 3 and 5).** Stop-circling counted the files the model had read as its own repeats, and
  its 1,536-token backstop, chosen on a 0.8B, closed 33 reasoning blocks in the middle of a draft of the code.
  The hard reasoning suite stayed at 77/80 with both changes (76/80 before the first).
- **Loops (runs 4 and 5).** The harness writes a call's numbers back as strings, so the guard never matched the
  model's own repeats (29 identical test runs). A refused re-run also turned into another kind of re-run.

With every fix in, four runs gave 5, 5, 6 and 4 of 11: about 5 on average, against 2 at the baseline. Single greedy runs are noisy. A change upstream sends a task down a different path, so a task that passed in one
run can fail in the next (lru-cache-recency in run 5, after its own edit broke the build). Compare runs on the
total, not task by task.

`--copy-prior` blends the conversation's own text into a tool call's value while that value is one word, so
that a path or an anchor in view is copied rather than garbled. It did not help, and it is off by default. The
garbled path that prompted it is written inside a terminal command (`cat src/Recur-Ink.cs`), where the value
has spaces and the prior stays silent. Once the model has written the wrong name, the conversation holds it too.

Two failures come from the model, not the server:

- **calendar-recurrence:** Kaja-Ink kept asking for `src/Recur-Ink.cs` (the file is `RecurrenceRule.cs`). The
  identity bake's suppression round pulled names it had in view towards its own (`distil copy`: 23 of 40 lists
  copied without a slip). Redone with copy prompts held, it copies 40/40 and the name is right (run 8). The task
  still fails: the model reasons about the fix but never makes the edit.
- **expression-parser and ledger-transfers:** its multi-file C# does not build.
