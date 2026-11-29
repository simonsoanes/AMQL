# Teaching a model from itself: `amql-cli distil`

`distil` moves something a model is told into its weights, using the model as its own teacher and
no gradient training. The **teacher** is the model with some extra messages ahead of each question
(a system message, an earlier exchange, a document); the **student** is the same model without them.
For each layer chosen, `distil` solves in closed form for the smallest change to the attention output
projection that makes the student's attention output match the teacher's, over the teacher's own
answers. The result is an ordinary weight patch: tried with `--patch`, written into a container with
`bake-patch`, removed again with `bake-patch --restore`.

Everything that runs the model is on the GPU. On a 2.3B looped-depth model, a capture of 49 cases takes
about 12 seconds and a fit about a second a layer. `locate`, which probes one position at a time, runs
on the CPU row path.

## The steps

```powershell
amql-cli distil answers <dir> --questions questions.txt --teacher teacher.json --out cases.jsonl
amql-cli distil answers <dir> --questions keep.txt --keep --out cases.jsonl --append
amql-cli distil capture <dir> --cases cases.jsonl --teacher teacher.json --layers 0-5 --cache stage1
amql-cli distil fit <dir> --cache stage1 --ridge 0.1 --out stage1.safetensors
amql-cli distil ask <dir> --questions heldout.txt --patch stage1.safetensors
amql-cli bake-patch <dir> stage1.safetensors
```

- **`teacher.json`** is a JSON array of `{role, content}` messages put ahead of every question.
- **`answers`** writes greedy completions, one JSON line per question: the teacher's, or with `--keep`
  the student's own. Keep cases are answers the fit must leave alone; their rows have a zero target,
  weighted by `fit --keep-weight`.
  - `--effort` and `--think` set the template's thinking variables.
  - `--reject regex` drops a completion that matches.
  - `--drop-sentences regex` removes matching sentences from the text (never from special tokens) and
    checks that the edited text re-encodes to the same ids.
- **`capture`** runs the teacher and the student over prompt plus completion and keeps, at every
  visit of each chosen layer, the input to the output projection (the gated attention context) and
  the projection's output.
  - `--only student|teacher` captures one side.
  - `--patch` (student only) captures the student under an edit made so far.
- **`fit`** solves, per layer, the minimum-norm ridge update ΔW with K·ΔWᵀ ≈ T − S, where K holds the
  student's projection inputs and T − S the gap to the teacher.
  - λ = `--ridge` × trace(KᵀK)/n.
  - With more rows than inputs it solves the input-space system (KᵀK + λI) on the GPU by Cholesky;
    otherwise it solves the sample-space one.
  - `--decisive f` keeps only the fraction of teacher rows with the largest gap.
  - `--base-patch` adds the new deltas to an earlier patch.
  - For each layer it prints the rows used, the gap's RMS, the fraction of it explained, and |ΔW|/|W|.
- **`ask`** answers questions greedily, with `--patch` to try a patch unbaked, or `--teacher` to see
  the teacher.
- **`locate`** finds where the teacher's information enters. It forces a reply up to a chosen word
  and, at that position, zeroes each visit's attention and FFN output in turn, then gives it the
  teacher's value. It writes the change in logit(yes) − logit(no) for each visit.

## The self-training loop

`distil loop` runs the whole process towards a target prompt and decides when to stop:

```powershell
amql-cli distil loop <dir> --teacher teacher.json --work loop --out best.safetensors --stages 0-5,6-17,18-23 --rounds 4 --expect "<what a right answer contains>" --penalise "<what a wrong one says>"
```

1. **Questions.** `--questions` and `--keep-questions` give them in files. Without those, the model writes
   its own: `--self-probes N` questions whose answers the prompt changes, and `--self-keep N` everyday ones
   it must not change. A share (`--holdout`, default a quarter) is held out, or `--heldout` /
   `--keep-heldout` name the held-out files.
2. **Cases.** The teacher answers the target questions and the bare model answers the everyday ones. This
   is `answers`, with `--drop-sentences` and `--reject` applied.
3. **Rounds.** Each round fits the stages in order. The teacher is captured once per stage; the student is
   captured under the edit so far, and the fit adds to it.
4. **Scoring.** After each round the edit answers the held-out questions, unbaked.
   - **Target score.** A target answer counts when it matches `--expect` and does not match `--penalise`.
     Without `--expect`, it is the share of the teacher's first 32 tokens the answer starts with.
   - **Keep score.** The same share, against the bare model's answers to the held-out everyday questions.
5. **Stopping.** The best round with a keep score of at least `--keep-floor` is saved as `--out`. The loop
   stops when the target score reaches `--target`, when a round does not beat the best, when a layer's
   change passes `--max-change` (as |ΔW|/|W|), or when the keep score falls below its floor.
   `loop.json` in the work folder records every round's scores, change and answers.

## Tracing an unwanted word back, and suppressing it

A word the model should stop saying is a row of the output projection: a direction in the hidden state
that raises its logit. At a row of a teacher case the model should predict the teacher's next token t, so
the part of a layer's attention output along `d = g ⊙ (U[word] − U[t])` is how hard that layer pushes the
word over the right answer. Here g is the final norm's weight and U the output rows. `d` is zero wherever
the teacher says the word itself, so legitimate uses are left alone.

```powershell
amql-cli distil capture <dir> --cases cases.jsonl --teacher teacher.json --layers 0-23 --cache all --only student
amql-cli distil trace <dir> --cache all --cases cases.jsonl --word "Wrong,Other" --at "Right" --top 16
```

`trace` ranks the visits by their share of the push. `--at` keeps only the rows where the teacher's next
token starts one of the given words: the slots where the wrong word would be said.

`fit --suppress <words> [--suppress-at <words>] [--suppress-weight 1] --cases cases.jsonl` adds to each
teacher row's target a step that takes that push away: −β·max(0, out·d̂)·d̂. The closed-form update then both
matches the teacher and stops favouring the word, while keep rows hold everything else in place. `loop`
passes the same options through to every fit.

The push is not an exact attribution: a depth mix or the final norm sits between a layer and the logits.
That is why `loop` scores every round on held-out answers.

## Layers that run more than once

In a looped-depth model, one layer's weights serve several visits. `capture` keeps every visit, and
`fit` stacks the rows of all of a layer's visits into one system, so the layer gets one shared update
that serves all its passes.

## Fitting in stages

A fit of early layers changes what later layers receive. So fit front to back:

1. Fit the first block.
2. Capture the teacher once (`--only teacher`).
3. For each later block, capture the student under the patch so far (`--only student --patch`) and
   fit on top of it (`--base-patch`).

A second round over the same blocks closes much of what the first left.

## What has been learned

- **Where the change lives depends on how the teacher is told.** Information given in a system message
  showed up mostly in the last layers' attention; the same information given as an earlier exchange
  entered through the middle (looped) layers. There, fits of the late layers changed nothing even at
  95% of their weights. Run `locate` first, then fit the layers it points to, in stages.
- **Matching states copies how the teacher knew, not only what it knew.** A student fitted to a
  teacher that was told something tends to reason as if it had been told: "as the system prompt
  says", "consistent with the prior turn". Dropping those sentences from the completions does not
  stop it, because the states behind them still match. A teacher that knows without being told, or
  targets only at the tokens that carry the fact, avoid copying that.
- **Watch the size.** `fit` reports |ΔW|/|W|. Above roughly half of a layer's weights the model's
  ordinary answers start to suffer; keep cases and a held-out set of ordinary questions show it.
