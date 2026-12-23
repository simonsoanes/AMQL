# Decision tracing for harness improvement

**Status:** method proven by hand on one problem (2026-12-23); the command in §6 is a proposal, not built

An agent harness is mostly text: tool descriptions, tool results, errors, hints. When an agent
does something wasteful, the usual fix is to reword something, run a benchmark for ten minutes and
compare totals. That is slow and noisy, and it doesn't say why.

This method takes one bad decision from a real transcript, measures the model's odds at the token
where the decision is made, and changes one input at a time until the odds flip. A variant costs
one prompt and one token, so a dozen take seconds.

It finds what the harness should change. It does not replace a benchmark, which is still the test
of whether the change helps overall.

## 1. The steps

1. **Pick one decision.** Find the first avoidable bad action in a transcript, and state the action
   that was wanted. "Reads too much" is not a decision; "called `read_file` at message 19 when it
   already had those lines and wanted `edit_file`" is.
2. **Check what the model is really shown.** Compare the prompt as rendered with the messages the
   client sent. §4 shows why this comes before everything else.
3. **Reproduce it.** Send the messages up to that point, with the exact tool list, and sample 8 to
   16 replies. If the bad action isn't frequent, choose another decision.
4. **Find the deciding token** and read its odds with `continue_final_message`, `max_tokens: 1` and
   `top_logprobs`. Record the margin, `ln P(bad) − ln P(wanted)`.
5. **Remove inputs one at a time** (each message, each field of the last result) and rank them by
   how far the margin moves. This finds which input matters.
6. **Replace the input that matters** with candidate versions. This finds what to change it to.
7. **Confirm by free sampling**, with no forced prefix, on the original case and on other
   transcripts showing the same problem.
8. **Run the benchmark** on the winner.

## 2. Traps

- **Token boundaries.** Force a prefix only up to where the model's own tokens end. In Qwen4's
  vocabulary `=read` is one token but `=` and `edit` are two. A prefix ending in `<function=` has
  already ruled out `read_file`, and showed `edit` at 0.9998 where 16 of 16 free replies read the
  file. The prefix must end at `<function`; the choice is then `=read` against `=`.
- **A prefix is one path.** Measure with and without the words the model wrote before the call. The
  odds differ, and only a change that holds on both is safe.
- **Removing text also shortens the prompt.** Small shifts (under about 1 nat here) are noise.
  Trust large effects and those that a replacement confirms.
- **Server rules act on the prompt and the reply.** Call grammars, repeated-call rules, adapters and
  n-gram packs can all change an action. Rule them out before blaming the model.
- **Same model, same flags.** Use the served container and compare the server's options.

## 3. Worked example: re-reading a file after editing it

Qwen4-35B-A3B, expression-parser benchmark task. The agent had read all 53 lines of `Tokenizer.cs`,
then edited near the top, which moved everything below by 9 lines. The result returned the edited
block plus 3 lines. It wrote "Now the tokenizer body:" and read the file again.

Odds at the deciding token, for replacements of that one tool result:

| Edit result returns | P(read) | P(edit) |
|---|---|---|
| Edited block + 3 lines (as it happened) | 0.98 | 0.02 |
| 5 lines either side | 0.86 | 0.14 |
| 10 lines either side | 0.95 | 0.05 |
| 20 lines either side | 0.96 | 0.04 |
| 30 lines either side | 0.47 | 0.53 |
| The rest of the file | 0.00 | 1.00 |
| The rest, anchors without the text | 0.55 | 0.45 |
| A note: "lines below moved by +9, no re-read needed" | 0.78 | 0.22 |
| As it happened, anchors without line numbers | 0.96 | 0.04 |
| *A different edit that moves no lines* | 0.02 | 0.98 |

What did **not** matter: the read tool's description, the system prompt's mention of `read_file`,
and the earlier refusal that said "Re-read the file before retrying". Changing each left P(read) at
0.96 to 0.97.

**Cause:** the lines it wants to edit next have moved, and it has not seen them since. Telling it
that is not enough, and neither is a fixed margin that stops short of those lines. It needs their
current text.

Free sampling, returning the lines the model went on to re-read:

| Case | Re-reads before | Re-reads after |
|---|---|---|
| expression-parser, `Tokenizer.cs` | 8/8 | 0/8 |
| expression-parser, `Parser.cs` | 8/8 | 0/8 |
| expression-parser, `Tokenizer.cs` (older tool text) | 8/8 | 0/8 |
| matching-engine, `FeeSchedule.cs` | 4/4 | 0/4 |
| matching-engine, `Auction.cs` | 4/4 | 0/4 |
| ledger-transfers, `LedgerTests.cs` | 8/8 | 8/8 |

The last case is a different problem: the edit was three messages earlier. It has not been traced.

**Harness change to try:** when an edit changes the line count, return the file from the edit to its
end, up to the read tool's own window. It costs about what the avoided re-read would have
returned, and saves a turn. Not yet benchmarked.

## 4. Second finding: anchors the model never saw

Step 2 found a separate fault. `edit_file` takes anchors such as `L42:a3f9c1`, which `read_file` puts
on each line. At the time, amql-server removed them from tool results by default (`LineDecoration`, called
from `ServerApp`) until a call in the conversation had used one, so **the first edit had to guess**.

The default was set in `3d28dd2` (2026-11-24), for a 0.8B model that took the marks for file content.
`1a8c39e` (2026-11-30) added the exception once a mark has been used. `--keep-line-marks` turns the
removal off.

The same request, with and without anchors on eight lines:

| Server | Prompt tokens with anchors | Without |
|---|---|---|
| Live | 227 | 227 |
| Local, `--keep-line-marks` | 298 | 227 |

First edits replayed from seven transcripts, four samples each:

| | Real anchors | Invented |
|---|---|---|
| Marks removed (the default then) | 7 | 62 |
| `--keep-line-marks` | 78 | 14 |

One benchmark run each of four small tasks: the first edit succeeded in 3 of 4 tasks against 0 of 4,
and refused edits were 7 of 42 against 9 of 33. Known-line re-reads did not fall (10 of 34 reads
against 5 of 25), and 3 of 4 tasks were solved against 4 of 4. One run is too few to read anything
into the last two.

**Changed since:** marks are kept by default, and `--hide-line-marks` removes them.

## 5. What each AMQL tool is good for

| Tool | Answers | Verdict here |
|---|---|---|
| `continue_final_message` + `top_logprobs` | How close was the decision? | The main tool |
| Removing one input | Which input matters? | Useful for ranking, noisy when small |
| Replacing one input | What should it become? | Gave the answer |
| `usage.prompt_tokens` | Did the model get this text? | Quick, and doesn't rely on the model |
| Gradient (one `lora-train` step) | Which weights would change this? | Runs, but didn't point at the harness |
| `tool-trace`, `CausalTracer` | Which parts and layers carry it? | Not run: they step the managed runtime, expected to be too slow for a 13,000-token prompt |

**The gradient.** One device pass over the same prompt, with the wanted call as the target, took about
5 seconds. Its loss (3.48, so P(edit) = 0.031) agreed with the server, so the two paths see the same
decision. By layer, 86% of the squared gradient was in the last layer (39) and 99.6% in layers 24 to
39. With the fixed input the spread was the same shape and about 2,000 times smaller in norm.

So the gradient says *how much* the weights would have to move, not *which text* caused it. The LoRA
gradient is also exact only at the last layer; lower layers count the direct residual path only, which
favours late layers. A gradient on the **input embeddings** would rank prompt tokens directly. `lora-train`
does not expose one.

## 6. Proposed command

```bash
amql-cli decision-trace --endpoint <url> --model <id> --case case.json --out report.md
```

`case.json` holds the messages, the tools, the unwanted and wanted calls, and named variants (a message
or JSON field, and its replacement). The command would:

1. Compare the prompt the server built with the messages sent, and warn about any text that was
   changed or left out. This needs the server to return its rendered prompt when asked.
2. Find the deciding token from the tokenizer, so a prefix can't split a token.
3. Sample the original, then measure the margin, the one-at-a-time removals and the variants.
4. Confirm the best variant by free sampling, and write the tables above.

Kept cases become a regression set: after any change to tool text, results or the model, re-measure
every margin in about a minute.

**Later, if step 5 proves too coarse:** the gradient of the margin on the input embeddings, summed per
message and per field, on the device engine.

## 7. Limits

- The evidence is one model at low reasoning effort, mostly on one kind of decision.
- The replacements in §3 returned lines chosen from what the model read next. A harness can't know
  that, which is why the proposed change returns everything that moved.
- A better single decision can still make a whole run worse. Benchmark before shipping.
