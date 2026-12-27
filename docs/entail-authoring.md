# Entail authoring

`entail author` turns a contract into a qualified Entail program. A model proposes one small rule per
operation and a plan that composes them; AMQL checks every proposal on every input, searches when the
plans fail, and qualifies the result. The design and its reasons are in
[entail-authoring-agent.md](entail-authoring-agent.md). The code is in `src/Amql.Entail/Authoring/`.

What the model decides: the rule for each operation and the plan. What it never decides: the contract,
the reference tables or checkers, the operation signatures, the limits, and whether anything passed.

## A contract

```json
{
  "version": 1,
  "id": "entry_permission",
  "inputs": [{"name": "badge", "type": "bit"}, {"name": "pass", "type": "bit"}, {"name": "suspended", "type": "bit"}],
  "output": "bool",
  "goal": "At least one credential must be valid and suspension blocks entry.",
  "checker": {"kind": "table", "values": [0,0,1,0,1,0,1,0]},
  "operations": [
    {"id": "anyvalid",  "inputs": ["bit","bit"], "output": "bool", "description": "At least one local input is true.",
     "checker": {"kind": "table", "values": [0,1,1,1]}},
    {"id": "unblocked", "inputs": ["bit","bit"], "output": "bool", "description": "First local input is true and second is false.",
     "checker": {"kind": "table", "values": [0,0,1,0]}}
  ]
}
```

- Input types are `bit` (0/1) and `digit` (0-9); the output is `bool` or `digit`. Up to 4 inputs.
- A table lists one value per input tuple, the last input changing fastest. A built-in checker is
  `{"kind":"builtin","id":"parity","version":1}`; the built-ins are parity, majority, all, any,
  count_capped, sum_capped, abs_diff and manhattan_capped.
- `frame` (optional, default `{"open":"@","separator":":","close":"?"}`) is the text the program reads:
  `@1:0:1?` asks about badge 1, pass 0, suspended 1.
- `limits` (optional) override the defaults below, up to fixed ceilings. Unknown fields are refused.

| limit | default | ceiling |
|---|---|---|
| max_nodes / max_depth | 96 / 12 | |
| repairs (per operation and per plan) | 2 | |
| search_candidates / search_cost | 100,000 / 7 | 1,000,000 / 12 |
| model_calls | 64 | 1,024 |
| wall_seconds | 3,600 | 86,400 |

Examples: `examples/entail-author/` holds the fixture above with right and wrong replies, the five goals
of the decomposition prototype (`decomposition/`, with their recorded replies) and `gated_gap.json`, a
goal with mixed input types.

## Rules and plans

A rule uses the operation's inputs by position, `a`, `b`, …: `a and not b`. A plan uses the goal's inputs
by position or by name, and calls verified operations: `unblocked(anyvalid(badge, pass), suspended)`.
Allowed: `and or not true false`, whole numbers 0-99, `+ -`, `<= < >= > == !=` (no chains), `min max abs
if(c, x, y)`, parentheses. Anything else is a syntax error at a path (`$.or[0]`), and mixing a number and
a Boolean is a type error.

A rule is verified when it matches its checker on every tuple and its generated program answers the
same in the interpreter. A plan passes when every call's arguments stay in that operation's domain and
the result matches the goal on every tuple; otherwise the first failing tuple goes back to the model as
feedback. A plan made of verified operations that is still wrong is reported as a composition failure.
Search (`on-failure` by default) tries compositions of the verified operations by increasing size,
merging candidates that agree on every tuple.

Qualification runs the reference, the typed evaluator and the interpreter on every tuple and on 15 or
so malformed frames (which must get no answer), and, given a tokenizer, writes the sparse adapter,
reopens it from disk and steps it through the partner's real token ids.

## From the command line

```powershell
amql-cli entail author validate examples/entail-author/entry_permission.json
amql-cli entail author run examples/entail-author/entry_permission.json --run runs/ep --server http://127.0.0.1:8010 --model qwen4 --tokenizer <container>
amql-cli entail author run examples/entail-author/entry_permission.json --run runs/ep --responses examples/entail-author/entry_permission.replies.jsonl
amql-cli entail author resume runs/ep --server http://127.0.0.1:8010 --model qwen4
amql-cli entail author verify runs/ep --tokenizer <container>
amql-cli entail author export runs/ep --out adapters/entry --tokenizer <container>
```

`--search off|on-failure|only`, `--catalogue all|typed` (show the planner only operations whose types
can reach the goal), `--seed`, `--no-text` (record digests, not prompts and replies), `--api-key` or
`AMQL_API_KEY`. Exit codes: 0 qualified or exported, 2 invalid, 3 unresolved, 4 a budget ran out,
5 cancelled, 6 failed.

## On a server

A server with `--train-runs` serves `/amql/author-runs`, also as MCP tools (`start_author_run` …). Runs go
in this process on the CPU, under `<train-runs>/.author-runs/<name>/`; several may go at once. A model is
asked through the server's own chat route, one short question at a time, like any client.

| route | what |
|---|---|
| `GET /amql/author-runs` | the runs and their status |
| `POST /amql/author-runs/{name}` | start: `{"contract": {...}, "over": "<model>"}` or `"responses"` instead of `over`; also `search`, `catalogue`, `seed`, `max_tokens`, `qualify_adapter`, `keep_text`. On an existing run with no contract: resume |
| `GET /amql/author-runs/{name}` | state, manifest, latest lines |
| `GET /amql/author-runs/{name}/attempts?from=` | every proposal and what the checks said |
| `GET /amql/author-runs/{name}/program` | the qualified program |
| `POST /amql/author-runs/{name}/stop` | stop; a later POST resumes |
| `POST /amql/author-runs/{name}/export` | re-verify, then write `export/` in the run's folder |
| `DELETE /amql/author-runs/{name}` | delete the run |

With `over`, the run qualifies the adapter on that model's tokenizer. A run cut off by a restart shows
`interrupted` and resumes from its record on the next POST.

## The run folder

`manifest.json` (contract digest, limits, mode, proposer, tokenizer and build, fixed at the start),
`contract.json`, `attempts.jsonl` (append-only), `catalogue/<op>.json` (verified rules with digests),
`state.json`, and `candidate/program.entail.txt` with `qualification.json` once qualified. Resuming replays
the recorded proposals first, so no question is asked twice; a run started with different contract,
limits or mode is refused. Export trusts none of the saved results: it re-verifies every rule, the plan
and the qualification, and refuses a changed file (`Tampered`).

## Export and the improvement loop

Export writes `author.json`, `contract.json`, the program and, with a tokenizer, `adapter.json` into a new
folder, atomically, and refuses one that exists. It loads nothing and registers nothing: attaching the
adapter to a model is a separate, deliberate step (`PUT /v1/models/{id}` with it in `adapters`).

Where it fits: authoring makes a verified program from a contract; self-train
([entail-self-train.md](entail-self-train.md)) then teaches a model when to call it. Self-train needs a
natural-language `program.interface.json`, and authoring does not write one: `author.json` says
`"training_handoff": {"status": "structured-only"}` and lists what is missing. A person writes and checks
that interface; nothing is invented.

## What is not covered

- Natural language: the program reads only its frame. Whether a model ever calls it is self-train's job.
- Contracts beyond small finite domains (4 inputs, 100,000 tuples), recursion, state across turns.
- Computing a value for a model that asks: that is [checked expressions](server.md#checked-expressions)
  (`/amql/expressions`), a wider expression language (64-bit integers, `* // %`, named inputs) that is evaluated
  and tested by the server and never becomes a program.
- Search can be slow at the top of its budget: the threshold goal needs about 70,000 candidates (13 s).
