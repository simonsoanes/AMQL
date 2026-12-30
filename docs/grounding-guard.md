# A grounding guard: facts the model restates from the conversation must exist in it

Status (2026-12-30): **first slice built and measured.** The adapter (`EntailGroundingAdapter`,
`scripts/entail/grounding/*`) steers real tokens and flags real reversals, but steering recovers
almost none of the routes failures and the hard mask costs two answers; its value is detection
(§5). The legitimate-use set and the reply-metadata channel are not built.

## 1. The failure it addresses

Measured on Qwen4-35B-A3B without reasoning (`docs/reasoning-self-improvement.md`): every wrong
`routes` reply quotes the road list and then uses a road against its direction — each gives a
cost below the true cheapest, possible only that way, and three of four name a road that exists
only in reverse. The model has the fact in view and writes it wrongly. At `high` effort it binds
direction perfectly. The same shape appears in `chain` (a relation restated with the wrong
sense), `swaps` (a position restated wrongly) and `logic` (a statement restated with a literal
flipped): the knowledge is in the context; the *copy* is what fails.

A weight change did not fix this (LoRAs and attention reweightings trade one family for another).
A token-level check can: while the model is writing a span that is a *record of the same format
as the prompt's records*, forbid or bias against any continuation that no prompt record has.

## 2. What "grounded" means — and what it must not mean

A generated span is one of three things, and the guard may act on only the first:

| Kind | Example | Must it occur in the conversation? |
|---|---|---|
| **Citation** — a restatement of a record the conversation contains | `B to A costs 5`, `Mira is in seat 7`, `"file_path": "src/a.cs"` | Yes, by construction; a citation that matches no record is an error. |
| **Computation** — a value derived from cited records | `so the total is 17`, `Mira is therefore in seat 5` | No; the whole point is that it is new. |
| **Creation** — text the model is asked to produce | a new road list, new code, a paraphrase, a translation | No; it is new by request. |

The guard therefore **never** applies to "all numbers" or "all names". It applies inside a
**lane** that opens only when the model begins a span in a **record format** the conversation
uses, and it only constrains the span's *record fields*, not the sentence around them. A record
format is a regular shape with the values filled in: `[A-Z] to [A-Z] costs [0-9]+` for roads,
`NAME is in seat N`, `"key": "value"` for a JSON argument whose values are enumerations from a
tool result.

### Where a correct reply contains prompt-shaped records that are not in the prompt

These are the cases a naive guard would break, and what the design does about each:

| Legitimate case | Why a naive guard fails | Mitigation |
|---|---|---|
| A computed value in the same format ("the total is 17" after roads "cost 5/12") | The lane must not open on "costs 17" unless the record *shape* (town-to-town) is present; a total is a different shape | Lanes are keyed on the full record shape, not a keyword |
| A correction ("the road runs A to B, not B to A") | "B to A" appears mid-sentence, legitimately | The lane opens only at a record *start*: a line start, a list marker, or after a restatement lead-in ("the roads are", "given"), never mid-sentence |
| A hypothetical in the answer ("if there were a road B to A costing 3") | Invented record, same shape | Cannot be told from a citation by shape alone: `prefer` mode (a bias, not a ban) is the default outside quoted text and tool arguments, and a request can turn the guard off |
| Reasoning about counterfactuals in the thinking block | Thinking legitimately explores records that do not exist | **The guard is off inside the thinking block by default**, and acts only in the committed answer |
| A fact from an earlier turn or a tool result | The record is not in the *last* user turn | The phrase table is built from the **whole rendered conversation** (every turn, every tool result), not the last turn |
| Paraphrase, grammar, translation | "from B to A" is not the record format | Unmatched by the lane; unconstrained |
| New code and identifiers | Not in any record format | Unconstrained |
| A reply that must *invent* records in the prompt's format ("write a road list of your own") | Indistinguishable from restating | `prefer` mode or per-request opt-out; and the `flag` mode never blocks anything |

The honest limit: **the guard cannot tell a restatement from an invention in the same
format.** It can make restatement exact when the model is restating, and it can tell the
consumer when a restatement-shaped span had no source — and it must be able to get out of the
way.

## 3. Mechanism

An **Entail adapter** (a program compiled into masks and biases that run beside the model, one
step per token; `docs/entail.md`). It changes no weights, attaches per model or per request, and
composes with the other adapters. The language already has: lanes set by folds over the text
(`carry`, `scan`), masks over the vocabulary (`only`/`forbid "…"`, `only matching "PATTERN"`,
all `when LANE`), biases (`prefer`/`decide "TOKEN" … times prior`), induction matching (`repeat
DEST over N`), phrase emission and the thinking marks.

**Built (first slice, `src/Amql.Entail/EntailGroundingAdapter.cs`):** a dedicated adapter
loaded from a `grounding.json` folder (`--adapter scripts/entail/grounding/records`), which
composes with the other adapters as any `IEntailAdapter` does. It takes:

* **tables**: `pattern` (a record's shape in the conversation) and `key` (the part that
  identifies it; the whole record when absent). Every pattern match in the rendered conversation
  becomes a trie entry of the *key as the partner writes it* — encoded with and without a
  leading space — never the prompt's own tokens, in which a record's first letter is often
  merged into the punctuation before it (`: A`, `; C`).
* **lanes**: `table`, `mode` (`prefer` or `only`), `margin`, and `open`, a pattern that must
  match the end of the text written so far; its start is the record's first character. While a
  lane's span is a prefix of some key, the next token is steered toward the trie node's children:
  `prefer` adds a *near-tie* preference (`EntailVerdict.PreferNear`, new: the best preferred
  token takes the choice only when it lies within `margin` logits of the partner's own), `only`
  permits the children and the closing tokens alone. A span that leaves every key is left alone
  and recorded (`Ungrounded`).
* **thinking**: the guard is silent until a thinking block's close has been written — in the
  prompt (thinking off) or by the partner (thinking on). The closing marks are read from a
  small set (the dialect's ` ``` `, Qwen's ` `, the `<|end_thinking|>` forms) or named in the
  config; a prompt with no assistant turn has no block to wait for.

Two lessons from the first measurement changed the design above:

1. **The partner restates a record in its own format, not the prompt's.** The prompt says
   `A to D costs 4`; the model writes `*   A to D: 4`, or `**A** to **D**`. A trie keyed on the
   prompt's wording therefore never matches, and a trie keyed on the whole record flags real
   records as soon as the formatting differs. The key (`A to D`) is what a restatement must
   reproduce; the cost and the punctuation are the partner's.
2. **A record's shape is not only a record's.** The model writes the *journey* ("from town A to
   I") in the same shape as a road. A lane that opens anywhere the shape ends is the aggressive
   variant (`records`); one that opens only at a record start — a line start or a list marker,
   the rule in §2 — is the conservative one (`records-start`). Both are measured.

1. **A phrase table taken from the conversation at runtime.**
   ```
   take roads matching "[A-Z] to [A-Z] costs [0-9]+" from the conversation
   ```
   At prefill (and again after each tool result), the host scans the rendered conversation for
   every match of the pattern and stores the matched texts as a set. The source may be `the
   conversation`, `the user turn`, `the last tool result`, or an earlier assistant turn. The set
   is the exact strings (after the template's tokenisation: the adapter stores token sequences).

2. **A continuation mask over a table.**
   ```
   only continuing roads when road
   prefer continuing roads when road times 2
   ```
   While the lane is open, the open span (from the lane's start to the current token) is walked
   against a trie of the table: the allowed tokens are those that keep the span a prefix of some
   member. `only` removes every other token from the host's choice; `prefer` adds a bias (the
   `decide`-style contrast) toward allowed tokens and forbids nothing. Two rules make it safe:
   * the lane's own closing tokens (a newline, the turn end, a closing quote) are never removed,
     so the model can always abandon a span — a span that has left every table member is simply
     no longer constrained until the lane closes;
   * the mask constrains the record's *fields*; text the lane does not cover is untouched.

   With a trie over the table's token sequences, a step costs one lookup per open lane: no
   measurable decode cost, as with the `json` grammar guard.

### Lanes

A lane opens at a record start and closes at the record's end. Record starts are recognised by
the existing fold machinery; for roads:

```
road = fold (line_start or after "roads are" or after "given") then "[A-Z]" to " to "
```

The exact lane expressions are written per record format in the adapter program, not in the
engine.

### Three modes

| Mode | Effect on generation | Use |
|---|---|---|
| **flag** | None. Each ungrounded citation (a span the lane saw completed against no table member) is recorded in the reply's metadata: `grounding: [{span, lane, at}]` | Default. The consumer (Ariadne) can verify, retry or warn; nothing is blocked |
| **prefer** | A bias toward table continuations while the lane is open; nothing forbidden | Free text where invention is legitimate: restatements in prose |
| **only** | Hard mask while the lane is open, with the lane's closing tokens always allowed | Closed contexts: quoted text, tool-call argument values that are enumerations from a tool result |

The guard is **off inside the thinking block** in every mode unless a program says otherwise.

## 4. Programs

Sketches in the proposed syntax; each is a small adapter under `scripts/entail/grounding/`.

**Records restated from the conversation (roads, seats, ages):**
```
take roads matching "[A-Z] to [A-Z] costs [0-9]+" from the conversation
road = fold line_start then "[A-Z]" to " to "
prefer continuing roads when road times 2
```

**Quoted text (hard):**
```
take quotes matching "\"[^\"]+\"" from the conversation
quote = fold after "\"" until "\""
only continuing quotes when quote
```
A quoted span must be text that was quoted (or written) in the conversation; the closing quote
is always allowed, so an uncitable quote ends rather than deadlocks.

**Tool arguments that are enumerations from tool results (hard, the agent case):**
```
take paths matching "\"path\": \"[^\"]+\"" from the last tool result
path_arg = fold after "\"file_path\":" then "\"" until "\""
only continuing paths when path_arg
```
Here the lane and the table are both derived from the tool result's own format, so a model
that writes a path the tools never returned cannot emit it.

## 5. Measurement — the first slice, measured

Qwen4-35B-A3B, the expert suite's weak families, thinking off, seed 101, 40 cases, baseline
26/40 (routes 6, logic 5, swaps 10, counting 5); the adapter beside the model on the single-lane
bench path (208 tokens/s against 531 batched without an adapter). Reports under
`obj/intel/attn/grounding-*-off-101.json`.

| Adapter | routes | logic | swaps | counting | tokens steered | won / lost |
|---|---:|---:|---:|---:|---:|---:|
| `records` — prefer (margin 2), lane wherever a record shape ends | **7**/10 | 5 | 10 | 5 | 4 | 1 / 0 |
| `records-start` — prefer, lane only at a record start | 6/10 | 5 | 10 | 5 | 0 | 0 / 0 |
| `records-only` — hard mask on roads | **4**/10 | 5 | 10 | 5 | 20 | 0 / 2 |

What the runs say:

* **The guard acts, and acts on the right spans.** Replaying the baseline's own replies through
  the adapter, it flags exactly the roads the model invented (`F to D`, `E to B`: reversals of
  real roads at the same cost) and steers at the destination choice.
* **Steering recovers almost nothing.** Four tokens in forty replies changed under `prefer`: the
  wrong destination is not a near tie. The model decides a route first and then writes it with
  confidence, so the logits for the wrong town are far ahead of the right one; a near-tie
  preference cannot reach a decision made a sentence earlier.
* **The hard mask harms in prose.** Forced onto an existing road mid-plan, the model keeps the
  costs it had already written for the road it meant, and two answers it had right become wrong.
  This is the legitimate-use risk of §2 in its sharpest form: a forced record breaks the
  reasoning around it. `only` belongs where a record stands alone — a quoted span, a tool
  argument — not in a plan.
* **The record-start lane never fires on this model's prose.** Its restatements are mid-sentence
  ("we then take F to D"), so the conservative rule protects the journey phrasing at the cost of
  the only positions where steering was possible.

**Conclusion of the first slice:** the guard's value is as a *detector*, not a steering wheel.
The `Ungrounded` list names the records a reply restates that the conversation does not contain
— the exact failure the model has — and costs nothing to generation. That is the `flag` mode of
§3, and it wants the server to carry the list in the reply's metadata so the agent (Ariadne)
can verify or retry; the steering modes stay available for closed contexts. The Entail syntax
of the original design (`take … from the conversation`, `only/prefer continuing`) is not built:
the dedicated adapter does the work, and the syntax would be a sugar over it.

## 6. Risks and limits

* **Restatement versus invention cannot be separated by shape.** The design's answer is mode
  (`flag` default, `prefer` for prose, `only` for closed contexts), the lane's record-start
  rule, and a per-request opt-out. A deployment that turns `only` on for free text will block
  legitimate inventions; the program must not offer that as a default.
* **Record formats are written by hand per adapter.** A format the adapter does not know is
  unguarded; a format it knows too loosely opens the lane too often. The legitimate-use set is
  the check that it is neither.
* **Tokenisation.** Tables are stored as token sequences; a record the model tokenises
  differently from the prompt (a space merged into a token) would fail the trie walk. The
  adapter builds the trie from the model's own tokenisation of the matched text, and the lane
  tracks spans in tokens, so this is handled by construction — and tested in the legitimate-use
  set with numbers and punctuation.
* **Multi-turn drift.** The conversation table grows with every turn; it is bounded by the
  context and rebuilt only when the prompt changes.
* **Interplay with speculation.** Adapters keep replies on the lone-reply path (batched
  speculation falls back), as every adapter does today.

## 7. Phasing

| Phase | What | Effort |
|---|---|---|
| 1 | The adapter: tables with keys, lanes, near-tie preference in `EntailVerdict`, thinking detection from the dialect's marks; unit tests against the Qwen4 tokenizer | **built** |
| 2 | `grounding/records` with the roads format; `routes` at `off` as the proof; three variants measured (§5) | **built and measured** |
| 3 | The legitimate-use set (§5 of the original plan: computed totals, corrections, hypotheticals, paraphrase, new code, multi-turn, "write your own list", thinking unchanged) | not built; the hard mask's −2 is the first evidence for it |
| 4 | `grounding/quotes` and `grounding/tool-enums` (closed contexts, where `only` belongs) | not built |
| 5 | `flag` mode's list in the server's reply metadata, for Ariadne to act on | not built — **the recommended next step** |

## 8. Decisions (taken 2026-12-30)

1. **Default mode: `prefer`.** A bias toward grounded continuations; never blocks.
2. **Thinking: never guarded** (no program may open a lane inside the thinking block by default).
3. **Sources: the whole rendered conversation, assistant turns included.** An agent's own earlier
   statements are part of its working state; a later restatement of them is allowed, and it is
   the contradiction of its own earlier statement that shows up as ungrounded — which is the
   wanted behaviour.
4. **`only` (the hard mask): closed contexts only — quoted text and tool-call argument values
   that must come from tool results — never offered for prose.** In prose, a record in the
   prompt's format may legitimately be an invention (a hypothetical, a "write your own list");
   in a quote or a tool argument it cannot.
