# An Entail program as the model's teacher

An Entail program run beside a model ([adapters](entail-adapter.md)) decides some tokens for it: it
closes a reasoning block once the text circles, writes a note to itself every so many tokens, rules out
a token that would continue a loop. `stop-circling` took Qwen 3.5 0.8B from 1 to 46 of 80 that way
([reasoning](entail-reasoning.md)). The program has to be there on every server that runs the model.

This page is about the other use of the same program: as an **oracle** that labels the model's own
reasoning. Every token a program decides is an example made of the model's own text, with nothing
written by hand and no judge:

- at this row, after everything written so far, the next token should have been the program's;
- the model, left alone, would have written another one, which is recorded;
- and at every row where the program was silent, the model's own choice was right.

`entail oracle` collects those traces. `distil oracle` then moves the decisions into the weights, so the
model makes them by itself, with no program beside it.

```powershell
amql-cli entail oracle <dir> --adapter adapters/stop-circling --seed 3 --per 20 --out traces.jsonl
amql-cli distil oracle <dir> --traces traces.jsonl --out taught.safetensors
amql-cli entail bench <dir> --seed 11 --patch taught.safetensors --report taught.json --compare with-adapter.json
```

## The traces

`entail oracle` answers prompts greedily with the program beside the model, exactly as `entail bench`
does, and writes one line a reply: the token ids, where the reply starts, and each decision.

```json
{"from": 61, "ids": [248045, 846, …], "acts": [{"row": 1012, "token": 248069, "own": 2972, "source": "said"}], "prompt": "…"}
```

`row` is the position that predicts the token: the model has read `ids[0..row]` and the next token is
`token`, where it would have written `own`. `source` is `said` (the program's own token) or `narrowed`
(the model's best token once the program had ruled its first choice out). A token the program asked for
that the model was about to write anyway is counted and left out: there is nothing to teach.

The prompts are the generated reasoning suites (`--suite`, `--seed`, `--per`), a `--cases` file, or
`--prompts`, one a line. **Use a seed the bench will not be run on**, so that what is measured afterwards
is on problems the fit never saw. `--patch` runs the model under an earlier edit, for a second round of
teaching on top of a first.

## The fit

There is no backward pass in AMQL, and none is needed.

1. **The step.** At a decision row the residual before the final norm is `h`, and the logits are
   `head(norm(h))`. The direction in which `h` raises the program's token over its strongest rival
   fastest is the gradient of that lead with respect to `h`. For a final RMS or layer norm and a linear
   head it has a closed form from the norm's gain and two rows of the head: with `v = g ⊙ (u_token −
   u_rival)`, `c` the (centred) residual and `σ` its RMS, it is `v/σ − c (c·v)/(d σ³)`. The row's target
   is `h` moved along it far enough for the lead to reach `--margin` to first order, and no further in
   one round than `--max-step` of the residual's own length.
2. **The rows held.** A program's decision is mostly a decision about *when*. So the rows that matter
   most are the ones that look like a decision row and were not one: the same token had just been
   written (a line break, for `stop-circling`) and the program stayed silent. Up to `--alike` of those a
   reply are held where they are, nearest the decisions first, and `--spread` more spread over the reply.
   Replies in which the program never acted are held too.
3. **The solve.** For each edited layer, the joint solve of [`distil fact`](distillation.md#editing-facts-in-closed-form)
   finds the smallest change to the mixer output projection that gives each decision row its share of its
   step and holds the rest: ΔW = R Kᵀ (K Kᵀ + held rows + μ·C + ρI)⁻¹, with `C` the Gram of ordinary
   text (the traces themselves unless `--general` names prompts). The keys `K` are the projection's inputs
   at those rows. Whether the edit can tell a decision row from its look-alikes depends on whether those
   inputs differ, which the report shows.
4. **Rounds.** Each round reads the traces again under the patch and solves for what is still short, so
   the first-order step only has to point the right way. The round kept is the one with the most
   decisions taken less held rows lost.

It prints, before and after, on the traces fitted and on the quarter held out (`--heldout`): how many
decisions the model now makes alone and by what margin, how many held rows keep their first choice, how
many now choose one of the program's tokens where the program was silent, and their KL from the
unedited model.

## What the fit's own numbers do and do not show

They are read along the program's traces, a token at a time. They show whether the model, given the
same text, would make the program's decision at the program's moment and not at the moments like it.
They do not show what the model does writing alone: a decision taken a few tokens early or late changes
everything after it. That is what `entail bench --patch` measures, with no `--adapter`, against the same
seed run three ways: the model alone, the model with the program, the taught model alone.

## Measured: `stop-circling` taught to Qwen 3.5 0.8B

2026-12-01, greedy, on the GPU. Traces from 80 problems of the first suite on seed 3 with answer
lines (204 s): the program decided 77 tokens against the model, every one of them `</think>`, in 77 of
80 replies. Fitted on 58 of those decisions with 1,885 rows held, 19 decisions held out, layers 18 to 23
of 24. Then 80 problems of seed 11, which neither the traces nor the program's tuning used:

| Qwen 3.5 0.8B, thinking on, seed 11 | Correct | Looped or unfinished | Thinking tokens a reply |
|---|---|---|---|
| alone | 0 of 80 | 80 | 2,048 |
| with `stop-circling` beside it | 52 of 80 | 2 | 1,098 |
| **taught, alone** | **41 of 80** | 13 | 1,309 |

The taught model closes its own reasoning. It wins 6 problems the program lost and loses 17 the program
won; by family it holds operator (10) and word (9), and gives up most on order (9 to 5), count (6 to 2)
and sequence (7 to 4).

What it cost elsewhere, the same patch against none: with thinking off 17 against 19 of 80, and
`distil copy` 35 of 40 both ways (mean log p −0.024 against −0.027).

Along the traces themselves:

| | Decisions the model makes alone | Mean lead of `</think>` | Other rows keeping their first choice | Now choosing `</think>` where the program was silent |
|---|---|---|---|---|
| fitted on, before | 0 of 58 | −14.9 | 1,885 of 1,885 | 0 |
| fitted on, after | 36 of 58 | +0.5 | 1,874 of 1,885 | 0 |
| held out, before | 0 of 19 | −15.0 | 608 of 608 | 0 |
| held out, after | 5 of 19 | −6.9 | 595 of 608 | 9 |

Things this run shows:

- **The model starts a long way off.** `</think>` trails its first choice by 15 logits at the moments
  the program acts, which is why no threshold on its probability could do the program's job. Each round
  closes 2 to 5 of them, so it takes six rounds, not three.
- **The first settings did nothing useful.** With three rounds, ordinary text and held rows weighted at 1
  and steps capped at half the residual, the lead reached −7 and no decision was taken; that patch scored
  1 of 80. The defaults are now the settings of the run above (`--rounds 8 --margin 3 --held-weight 0.5
  --general-weight 0.2 --max-step 1`). The fit took 32 minutes, most of it reading 1,943 rows a round.
- **The edit is large.** |ΔW|/|W| is 9% to 29% over the six projections. A small side cost was measured,
  not none, and only on two checks.
- **Along the traces it generalises poorly, and writing alone it works.** On held-out traces it takes 5
  of 19 decisions at the program's exact row and chooses `</think>` at 9 rows where the program had not
  yet acted. Writing alone that is a model that closes a little early or late, and 41 of 80 says that is
  mostly good enough. The trace figures are a poor predictor of the bench in both directions.
- **Round 8 was worse than round 6**, which was kept: more decisions taken (37 against 36) and 25 rows
  lost against 11.

One model, one program, one seed each way. Not yet tried: the 4B (where a budget already does the
program's job), a program that writes a phrase (`checkpoint`), a second round of teaching on traces
written by the taught model (`entail oracle --patch`), and `--protect`.

## Which programs can be taught this way

- **A program whose evidence the model can see.** The edit acts through the keys at the decision row.
  `stop-circling` fires on a run of text written three times before, which an attention head can see;
  a fixed count of tokens (a budget of exactly 1,536) is not something a residual carries exactly, so a
  taught budget will be approximate.
- **A program that says a token, or rules one out.** Both are a lead of one token over another at a row.
  A phrase (`emit phrase`) is a decision at each of its tokens; after the first, the rest usually follow
  from the model's own copy of the phrase in the traces.
- **Not exact computation.** `mathematics` asserts the digits of a sum. Moving that into six projections
  would be teaching arithmetic by rank-limited edits; the program is the right tool there.

The patch is an ordinary weight patch: tried with `--patch`, baked with `bake-patch`, checked with
[`distil check`](distillation.md#one-gate-for-every-edit) and protected with `--protect` like any other.
