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

The eleven tasks in `benchmarks/swe` are seven easy single-file fixes and four harder multi-file ones:

- `inventory-reservations`: split allocations, idempotent release, rollback on a failed order;
- `expression-parser`: unary operators, a right-associative power operator, error positions threaded from the
  tokenizer through the parser;
- `calendar-recurrence`: month-end clamping, exclusions, weekly rules on several days;
- `ledger-transfers`: atomic transfers, exact allocation in cents, a new split operation.
