# swe-bench tasks

Agentic coding tasks for `amql-cli swe-bench`. Each is a small C# repository with an issue. The model fixes it
in an in-memory workspace through Ariadne-style tools, and is graded by tests it never saw. Nothing runs on the
real machine: see [docs/swe-bench.md](../../docs/swe-bench.md).

```powershell
amql-cli swe-bench run --endpoint http://127.0.0.1:8317/v1 --model my-model --effort low --out runs/my-model
amql-cli swe-bench check
```

```
<id>/
  task.json   id, difficulty, problem, fail_to_pass, pass_to_pass, max_turns
  repo/       what the model starts from (src/, tests/, a .csproj)
  hidden/     tests laid over the workspace only for grading
  solution/   the reference fix, for check
```

| Task | Difficulty | The issue |
|---|---|---|
| `slugify-unicode` | easy | accents dropped, repeated and trailing dashes |
| `interval-merge` | easy | unsorted input, touching half-open intervals, empty intervals |
| `lru-cache-recency` | easy | reads do not refresh recency; updating a key evicts another |
| `csv-quoted-fields` | easy | quoted delimiters, doubled quotes, line breaks in fields, unclosed quotes |
| `semver-prerelease` | easy | SemVer 2.0.0 pre-release ordering; build metadata ignored |
| `config-deep-merge` | easy | nested sections merged, null deletes, no shared sections |
| `business-days` | easy | Sundays counted, inclusive end, empty ranges, a new holidays parameter |
| `inventory-reservations` | medium | allocations split across warehouses, idempotent release, order rollback (4 files) |
| `ledger-transfers` | medium | atomic transfers, exact allocation in cents, a new Split (3 files) |
| `expression-parser` | hard | unary operators, right-associative `^`, error positions through tokenizer and parser (4 files) |
| `calendar-recurrence` | hard | month-end clamping, Interval check, Except dates, weekly Days (2 files) |
| `gpu-kernel-tuning` | expert | three kernels on a CUDA-like device simulator rewritten to cost budgets 5x to 110x lower, every output bit-identical |
| `exact-algebra` | expert | exact polynomial GCD at scale, square-free parts, resultants, rational roots, canonical real-root isolation, algebraic number comparison |
| `conlang-translator` | expert | a two-way translator for Ormesh, a language invented for the task, from its reference grammar alone |
| `matching-engine` | expert | a 12-file exchange matching engine made to follow its rule book exactly: about 20 reported defects and gaps, full event logs compared, a scale run |
| `crdt-text-merge` | expert | a rich-text CRDT: any delivery order, duplicates, causal buffering, marks, undo and redo, merge, at scale |

The expert tasks are meant to defeat current models: each has 23 to 25 hidden tests and a specification in its
`repo/docs`. What the hidden tests rely on (a simulator, operation types, the visible tests) is also in
`hidden/`, so a model's edits to it are discarded when grading.

To add a task, write the four parts, then run `amql-cli swe-bench check --task <id>` until it reports ok.
