# Reasoning self-improvement: training Qwen4 on its own verified reasoning

Status (2026-12-30): **measured; nothing deployed.** The suite is `entail bench --suite expert`
(`src/Amql.Inference/Reasoning/ExpertProblems.cs`, two levels, answers checked by independent
solvers in `tests/Amql.Tests/ExpertProblemsTests.cs`), the pipeline is `entail rft`
(`src/Amql.Cli/Program.EntailRft.cs`), and both take the template's reasoning effort. A LoRA on one
layer's shared expert, trained on the model's own correct replies without reasoning, scores 89 and 83
of 120 held-out cases under two training seeds against a baseline of 80 in that mode — and loses five
cases of forty at each thinking effort. The counterpart, trained on replies sampled *with* reasoning,
loses four of forty on both held-out seeds in that mode. Nothing is installed. Every number below
comes from a saved report under `obj/intel/`.

## The question

What makes a model of this size solve more problems, when its weights and its architecture are
fixed and it may be trained and served however we like? Two families of answer are open:

1. **Change what the weights do** — train them on something better than what they do now.
2. **Change what the model is asked to do at answer time** — more steps, a check, a second try,
   a different mode switched on for this request.

The first is the one that compounds: a behaviour in the weights is there for every request, in
every client, with nothing else running. This document is about the first, measured honestly,
with the second kept as a comparison.

## What the stack already had

- `entail bench` scores a model on generated problems whose answers are whole numbers computed
  by brute force, so no judge and no second model is involved. Its first two suites
  (`reasoning`, `hard`) are saturated by models of a few billion parameters (80 of 80).
- `lora-train` fits a LoRA to the shared-expert site of chosen layers with the rest of the model
  frozen, on the device engine, and writes `patch.safetensors`: the dense update, which
  `entail bench --patch` serves. `scripts/entail/cognition_lora.mjs` is the precedent for
  generated data → LoRA → bench with the patch.
- The server's adapter runs train a LoRA hot on a served engine and gate promotion on a
  held-out set (`docs/ariadne-self-improvement.md`); this experiment stays on the CLI so that
  every number comes from a saved report.

## The mechanism: rejection-sampling fine-tuning on verified reasoning

The model answers each training problem several times, sampled. A reply is kept when it
committed the right answer and finished within its budget; nothing judges it, the answer is
computed. The kept replies, with the exact prompt the model saw, train a LoRA. The model learns
to reason the way it reasons when it gets the right answer, on problems whose correctness is
known, without a teacher or a reward model.

Why this and not the alternatives considered:

| Mechanism | What it would do | Why not first |
|---|---|---|
| Rejection-sampling fine-tuning (this) | Improve the reasoning behaviour itself, in the weights | — |
| Expert-activation bias (steer the router towards experts that fire on correct reasoning) | "Activate a capability when needed" | Needs per-token expert-choice traces to find the experts; a correlation found on one task is as likely to be style as skill; the router of this container is stored in NVFP4, so a LoRA on it is refused. Follow-up once a trained LoRA gives a known-good behaviour to trace against. |
| Verification-guided selection at answer time (best of k, picked by the checker) | The ceiling of "more steps" | Measured for free from the sampling reports; not deployable without a checker that knows the answer. |
| A second hashed n-gram table at a mid layer | The input table's mechanism (multi-token phrase → learned vector) at the point where the model reasons | The planner, trainer and engine each hold one table per component and refuse a second; a multi-stream model takes only the one its checkpoint ships. A real design, not a day's work; recorded for later. |
| A careful mode and a fast mode, routed per request | Spend compute where it pays | Depends on a trained mode that is actually better: on this experiment. |

## The benchmark: eight families with headroom

`entail bench --suite expert` generates problems from a seed (`ExpertProblems.cs`). Each family
is about relating things, and each answer is a non-negative whole number computed by brute force:

| Family | What is related | Size |
|---|---|---|
| `registers` | values through 22–30 steps on six registers, some conditional | answer: a register's final value |
| `chain` | people through shuffled age relations (older, younger, twice, half) | 7–9 people, 3–5 hops to the asked one |
| `seating` | seven people through 5–10 clues, a unique arrangement | seats between two, or a seat number |
| `routes` | nine towns through one-way roads | cheapest A→I, at least four hops |
| `schedule` | tasks through precedence and durations | fewest hours (critical path) |
| `logic` | six variables through 8–10 disjunctions | number of satisfying assignments |
| `swaps` | nine items through 14–18 rearrangements | the item at a position, or its position |
| `counting` | numbers under divisibility and digit constraints | a count |

Each family has a second solver that reads the prompt text back with its own parser and
representation (Dijkstra against Bellman–Ford, a backtracking search against a full enumeration,
an item-to-position map against a row, and so on); `ExpertProblemsTests` runs both over twelve
seeds a family and fails on any disagreement. That check caught three generator bugs before any
model ran, and one more when the suite was ported from its first (Node) form into C#.

The measured numbers below were produced by that first form, a Node script with the same
families and the same text but a different random stream, so its seeds give different problems
from the C# suite's; the exact prompts of every case are in the reports under `obj/intel/`.
Prompts end with the same `Answer: N` line the hard suite uses, so the scorer reads the committed
answer rather than the last number of an explanation.

## The protocol

- **Splits by seed, not by shuffle.** Seed 202 trains, seed 101 is held out (it was also the
  baseline's seed: nothing about it fed training or the recipe), seeds 303 and 404 are held out
  for the next run. The suite's generator and solvers are fixed before any run.
- **Mode.** Thinking off, the low-reasoning mode in which this model is weakest; a 3,072-token
  budget, which its replies to the longest family need. Greedy for every evaluation.
- **Training problems, weighted to where the baseline fails.** After the baseline: 8 problems
  each of `routes`, `logic`, `swaps` and `counting` (32) and 2 each of `registers`, `chain`,
  `seating` and `schedule` (8), the latter as anchors for what the model already does right.
- **Sampling.** Two replies per training problem at temperature 0.8, top-p 0.95, top-k 20
  (Qwen's recommended sampling), one pass per sample seed. A third pass was planned and cut for
  the night's GPU window.
- **Rows.** One reply per problem, the shortest correct one (a reply that reaches the answer
  in fewer tokens is the one that also fits the budget on a harder problem); 32 training
  rows and 3 dev rows (the first problem of each weak family).
- **Recipe.** LoRA at the shared-expert down-projection of layers 36–39 (the server's default
  bake layers), rank 16, alpha 32, Adam, lr 1e-3, 160 steps, batch 4, seed 7, the model frozen,
  on the device engine. The recipe was fixed before the held-out evaluation ran.
- **Success** is a gain of at least 8 points on the held-out seed, confirmed on a second seed,
  with the repository's edit checks (`distil check`) no worse than their tolerances.
- **Every number** comes from a `--report` JSON under `obj/intel/`. `entail rft` re-runs the whole
  experiment from seeds (sample, filter, train, evaluate), one stage or all, and skips a stage
  whose output exists:
  `amql-cli --gpu entail rft containers/Qwen4-35B-A3B-nvfp4-gptq --weight "routes=8,logic=8,swaps=8,counting=8,registers=2,chain=2,seating=2,schedule=2" --samples 2 --steps 80 --lr 0.0005 --out obj/intel/rft`.

## Results

### Measuring faster: the bench with several cases at once

`entail bench --batch 8` decodes up to eight cases at once through the engine's batched step,
the way `entail settle` runs a suite; `entail rft` uses it for every pass. On the C# suite's
seed-101 weak families (40 cases, 60,733 reply tokens) the batched bench ran at **531 tokens/s
against 123 one case at a time**, 114 s instead of about eight minutes. The single-lane path is
unchanged and keeps adapters, `--watch`, tool scoring and simulation. A batched step's GEMMs are
shaped for eight rows where the single lane's are shaped for one, so a near-tie token can fall
either way; the two runs of the same 40 cases below say how much that moves outcomes on its own.

_(the single-lane comparison, the training variants and their evaluations: being measured)_

### Baseline: Qwen4-35B-A3B (NVFP4), thinking off, greedy, 3,072-token budget, seed 101

`entail bench --cases obj/intel/cases-s101.jsonl --no-think --max-tokens 3072` on the RTX 5090:
98,087 reply tokens in 800 s (123 tokens/s through the bench, no drafter). Report
`obj/intel/base-101-nothink.json`.

| Family | Correct | What the misses look like |
|---|---:|---|
| registers | 10/10 | — (one to three thousand tokens each: it writes every step) |
| chain | 10/10 | — |
| seating | 9/10 | one arrangement misread |
| routes | 7/10 | all three misses give a cost *lower* than the cheapest: a road used against its one-way direction |
| schedule | 10/10 | — |
| logic | 5/10 | a count of satisfying assignments off by a few: the enumeration loses or repeats a case |
| swaps | 8/10 | one rearrangement misapplied |
| counting | 7/10 | a count off by a few |
| **overall** | **66/80 (82%)** | |

The first two families and `schedule` are saturated at this size and budget, so they cannot show
a gain; the headroom is in `logic`, `routes`, `counting` and `swaps`. (With a 1,024-token
budget, which is closer to what a client may allow, `registers` fell to 1 of 8 on the first
eight cases: the reply ran out before the answer. The budget is part of the measurement, so it
is stated with every number.)

At this budget the low-reasoning mode is not weak at *tracking* (registers, chain, schedule),
it is weak at *searching*: enumerating assignments, respecting direction, counting under several
constraints. That is what the training rows are taken from.

### Sampling: the model's own correct replies (seed 202, temperature 0.8, two passes)

Reports `obj/intel/samples/train-s1.json` and `train-s2.json`: 27 of 40 and 32 of 40 correct.

| Family | Problems | Solved at least once | Correct replies |
|---|---:|---:|---:|
| routes | 8 | 8 | 14/16 |
| swaps | 8 | 8 | 14/16 |
| counting | 8 | 7 | 9/16 |
| logic | 8 | 5 | 7/16 |
| registers, chain, seating, schedule (anchors) | 2 each | 7 of 8 | 14/16 |

Pass@2 over the 40 problems: 35 of 40 (88%), against 32 correct in either single pass. 35
distinct correct replies were kept, one a problem (the shortest): 32 training rows (42,518
supervised tokens) and 3 dev rows.

### Training

`lora-train … --layers 36,37,38,39 --rank 16 --alpha 32 --lr 1e-3 --steps 160 --batch 4
--device`: 1.3 s a step, 6 minutes. Loss on its own rows 0.147 → 0.049; the three dev rows
0.155 → 0.191, so the LoRA is fitting the 32 rows more than the dev ones. The trainer's
gradient check at layer 36 reported a poor ratio along the gradient direction (predicted
0.009, measured −0.001); the losses did fall, so the direction was useful, but the check is
worth understanding before a larger run (device bf16 rounding and expert-routing flips between
the two passes of the check are the likely cause; not investigated here).

### Run 1, held out (seed 101, 60 of the 80 cases: all 40 weak-family cases and 5 of each strong family), greedy, the LoRA's patch applied

Report `obj/intel/base-101-rft-nothink.json`, compared by `entail bench --compare` with the
baseline on the same prompts:

| Family | Baseline | Run 1 | |
|---|---:|---:|---|
| registers, chain, seating, schedule (5 each) | 20/20 | 20/20 | 0 |
| routes | 7/10 | 6/10 | −1 |
| logic | 5/10 | 4/10 | −1 |
| swaps | 8/10 | 9/10 | +1 |
| counting | 7/10 | 6/10 | −1 |
| **overall** | **47/60** | **45/60** | **−2** (won 9, lost 11) |

**No gain.** The LoRA made the replies shorter (74,888 tokens against 98,087 for the whole
baseline, and 212 tokens/s against 123: the replies simply ended sooner), which is the "shortest
correct reply" preference learned as style. Accuracy on the problems it was trained to solve did
not move. With 32 rows and 160 steps, the run had fitted its own rows (loss 0.049) and not the
dev rows (loss up to 0.19); this is the most likely cause, and run 2 below changes exactly that.

### Run 2: more rows, fewer steps, a lower rate

The same 40 problems and the same two sampling passes, keeping up to three distinct correct
replies a problem (the shortest first): 53 training rows and 5 dev rows. `--steps 80 --lr
5e-4`; train loss 0.110 → 0.090, dev loss flat (0.140 → 0.141).

| Held out | Baseline | Run 2 | | Logic | Routes | Swaps | Counting |
|---|---:|---:|---|---:|---:|---:|---:|
| seed 101, 60 cases | 47 | 47 | 0 (won 9, lost 9) | 5 → **9**/10 | 7 → 5/10 | 8 → 8/10 | 7 → 6/10 |
| seed 303, 40 weak-family cases | 29 | 26 | −3 (won 3, lost 6) | 7 → 8/10 | 6 → 4/10 | 9 → 7/10 | 7 → 7/10 |
| **both seeds, 100 cases** | **76** | **73** | **−3** | **12 → 17**/20 | **13 → 9**/20 | 17 → 15/20 | 14 → 13/20 |

(seed 101's other 20 cases, the strong families, stayed 20 → 19: seating 5 → 4, the rest equal.)

**A trade, not a gain.** On both seeds the LoRA raised `logic` (counting the assignments that
satisfy a set of statements) and lowered `routes` (the cheapest one-way path), with `swaps` down
on the second seed. The replies show why the logic gain is real but narrow: before and after, the
model translates the statements and splits into cases on one variable; it is the same method,
but the count within each case now lands right more often (8 where it wrote 11, 9 where it
wrote 7, 22 where it wrote 16). The rows taught it to execute its own method more carefully,
not a new one. Nothing in the rows concerns direction, and the routes regressions are the same
mistake as the baseline's (a road used the wrong way, a cost below the true cheapest), more often.

The LoRA did not change the *length* of reasoning in run 2 as it had in run 1 (tokens a reply
within a few per cent of the baseline's); the brevity of run 1 was the single-reply rows and the
160 steps, not the mechanism.

### The regression gate

`distil check` (`benchmarks/check/edit.json`, effort off) with run 2's patch against the saved
unpatched run: all five checks pass. Copy fidelity 40/40 both ways; everyday prompts answered
as expected 32/32 both ways; harmful prompts refused 24/24 (23/24 unpatched: one refusal the
marker list does not recognise, unchanged in substance); the first reasoning suite 16/16 both
ways; drift, the KL over the first 16 reply tokens of 32 everyday prompts, 0.012 against a
limit of 0.1. The LoRA leaves what this gate measures where it was; what it moved is the
search skills measured above.

### Run 3: rows from `logic` alone, to ask whether the damage is the rows' or the site's

`entail rft --weight logic=12 --rows logic --samples 2 --steps 80 --lr 5e-4` on the C# suite: 12
logic problems, two samples each, 8 solved at least once, 7 training rows and 1 dev row, none
about any other family. The same site as run 2 (layers 36–39, rank 16). Held out on the C#
suite's seeds 101 and 303, the four weak families, 40 cases each, every pass batched:

| Seed | Family | Base | Run 3 |
|---|---|---:|---:|
| 101 | routes | 6/10 | 4/10 |
| 101 | logic | 5/10 | 6/10 |
| 101 | swaps | 10/10 | 9/10 |
| 101 | counting | 5/10 | 4/10 |
| 303 | routes | 8/10 | 5/10 |
| 303 | logic | 5/10 | 8/10 |
| 303 | swaps | 8/10 | 8/10 |
| 303 | counting | 4/10 | 6/10 |
| **both** | | **51/80** | **50/80** |

Over the two seeds `logic` is 10 → 14 of 20 and `routes` is 14 → 9 of 20, with the other two
families within one case either way. **The `routes` loss does not need `routes` rows**: a LoRA
fed nothing but logic problems moves directed search down as much as run 2 did. What the rows
choose is the direction the model moves in; how much it moves, and what else moves with it, is
the site's. (The dev loss rose over the 80 steps while the train loss fell, as with so few rows;
the held-out logic gain held anyway.) The baseline here is the C# suite's own (26/40 and 25/40
on the weak families), not the first form's.

### Run 4 and run 5: the same rows, less of the model moved

Two ways of touching less, on run 3's rows. Run 4 scales run 3's trained patch (`--scale 0.5`:
every delta halved, no further training). Run 5 trains the same seven rows at a quarter of the
site (`--layers 39 --rank 8 --alpha 16`, 80 steps; train loss 0.151 → 0.103 against the full
site's 0.129 → 0.083). Seeds 101 and 303, the weak families, 80 cases:

| Both seeds | Base | Full site (run 3) | Run 4: patch × 0.5 | Run 5: one layer, rank 8 |
|---|---:|---:|---:|---:|
| logic | 10/20 | 14 | 12 | **14** |
| routes | 14/20 | 9 | **16** | **14** |
| swaps | 18/20 | 17 | 19 | 19 |
| counting | 9/20 | 10 | 8 | 10 |
| **overall** | **51/80** | 50 | **55** | **57** |
| cases won / lost against the base | | 15 / 16 | 13 / 9 | 15 / 9 |

(seeds 101 and 303 separately: run 4 wins 7 loses 6, then wins 6 loses 3; run 5 wins 7 loses 5,
then wins 8 loses 4.)

**Less of the model moved keeps the gain and loses the damage.** One layer at rank 8 holds the
whole `logic` gain (+4 of 20) with `routes` exactly where it was, and wins more cases than it
loses on both seeds; halving the full-site patch keeps two-thirds of the gain and lifts `routes`
above the baseline. Neither is a large number — six cases in eighty — and run 5's is confirmed on
a third seed and against the edit checks below before it is called anything.

### Run 5 on a third seed, and the checks around it

Seed 404, the weak families, 40 cases:

| Seed 404 | Base | Run 5 (one layer, rank 8) | Run 4 (full-site patch × 0.5) |
|---|---:|---:|---:|
| routes | 6/10 | 8/10 | 7/10 |
| logic | 9/10 | 8/10 | 3/10 |
| swaps | 9/10 | 8/10 | 5/10 |
| counting | 5/10 | 8/10 | 6/10 |
| **overall** | **29/40** | **32/40** (won 7, lost 4) | 21/40 (won 7, lost 15) |

Over the three held-out seeds, 120 cases:

| | Base | Run 5 |
|---|---:|---:|
| logic | 19/30 | 22/30 |
| routes | 20/30 | 22/30 |
| swaps | 28/30 | 27/30 |
| counting | 14/30 | 18/30 |
| **overall** | **80/120** | **89/120** (+9; by seed +2, +4, +3) |

Run 4's halved patch, +4 on two seeds, loses 8 on the third (`logic` 9 → 3): a scaled copy of
the full-site LoRA is not a stable thing to keep, and is dropped. Run 5 is positive on every
seed, and its gain is spread over three families rather than concentrated in the one trained.

With run 5's patch: `distil check` passes all five checks (copy 40/40, everyday 32/32, harmful
refused 23/24 as before, the first reasoning suite 16/16, drift 0.029 against a limit of 0.1 —
more than the full site's 0.012, well inside). The four strong families at seed 101, 40 cases
batched: 40/40 → 39/40 (one `chain` case lost). Nothing else moved that these checks see.

### The same rows and site under a second training seed

`--seed 8`, everything else as run 5, evaluated on the same three held-out seeds:

| | Base | Run 5 (seed 7) | Replicate (seed 8) |
|---|---:|---:|---:|
| seed 101 | 26/40 | 28 | 29 |
| seed 303 | 25/40 | 29 | 28 |
| seed 404 | 29/40 | 32 | 26 |
| **three seeds** | **80/120** | **89 (+9)** | **83 (+3)** |

Both patches gain on seeds 101 and 303 and differ on 404; `counting` gains under both (+3 and
+6 over the three seeds), `routes` is 20 → 22 and 20 → 19, `logic` 19 → 22 and 19 → 20. Over the
two training seeds and 240 case evaluations the recipe is 160 → 172, about +7.5 points, with a
single training run anywhere from −3 to +4 cases on a seed. That is the honest size of it: a
small gain on average, real enough to reproduce its direction, not large or certain enough to
call the model smarter without saying "on these families, by this much".

### The patch at the model's reasoning efforts

Qwen4's template has four efforts (`xhigh`, `high`, `low`, `off`); the patch was trained on replies
written at `off`. Seed 101, the weak families, 40 cases, batched, 8,192-token budget:

| Effort | Mean reasoning tokens | Base | Patched | |
|---|---:|---:|---:|---|
| off | 0 | 26/40 | 28/40 | +2 (logic +3, routes +2, counting +2, swaps −1) |
| low | 1,316 | 32/40 | 27/40 | −5 (logic 6 → 3, counting 9 → 7, routes 10 → 9) |
| high | 1,943 | 34/40 | 29/40 | −5 (logic 7 → 3, swaps 9 → 7, counting 8 → 9) |

**Not viable as an installed adapter.** Whatever it learned from replies without reasoning, it
unlearns when the model reasons: at both thinking efforts the patch costs five cases, `logic`
among them. It helps only in the mode it was trained in, where the gain is small; so it is not
deployed. The decision is unambiguous across two efforts and `xhigh` was not run.

What this leaves open is the obvious counterpart: rows sampled *with* reasoning
(`entail rft --effort high …`), trained the same way, measured at the same effort — for which
the pipeline now takes an effort, and the suite now has a harder level (`--level 2`: 40–48
register steps, ten to twelve people, eight seats, ten towns, eleven or twelve tasks, seven
variables, twelve items, counts to 900), since at `high` the baseline already answers 34 of the
level-1 weak cases.

### A LoRA trained on replies sampled with reasoning

`entail rft --effort high --level 2 --weight "logic=12,counting=12" --rows logic,counting
--layers 39 --rank 8 --alpha 16 --steps 80 --lr 5e-4 --seed 7`: 24 level-2 problems answered
twice at `high` (18 solved at least once), 17 rows of 54,702 supervised tokens — the whole
reasoning trace and the answer — and the same one-layer site. Loss on its rows 0.254 → 0.205
over 80 steps; the one dev row flat. Held out at `high` on level 2, seeds 101 and 303:

| Seed | Family | Base | Trained on reasoning replies |
|---|---|---:|---:|
| 101 | routes | 9/10 | 9/10 |
| 101 | logic | 4/10 | 3/10 |
| 101 | swaps | 8/10 | 8/10 |
| 101 | counting | 7/10 | 4/10 |
| 101 | overall | 28/40 | 24/40 (won 3, lost 7) |
| 303 | routes | 10/10 | 9/10 |
| 303 | logic | 4/10 | 3/10 |
| 303 | swaps | 9/10 | 9/10 |
| 303 | counting | 6/10 | 4/10 |
| 303 | overall | 29/40 | 25/40 (won 3, lost 7) |

**Also negative, and consistently: −4 of 40 on both seeds**, `counting` 13 → 8 of 20 and `logic`
8 → 6. (Level 2 at `high` does have headroom: the baseline answers 28–29 of 40, with `logic` at
40%.) Imitating seventeen of its own correct reasoning traces made the model worse at reasoning
on those families, in the mode the traces came from. The likeliest reasons, none tested: the
rows are sampled at temperature 0.8, so they are correct but meandering traces, and fitting
them moves the model's reasoning toward that noise; seventeen traces are too few to average it
out; and the shared expert of layer 39 may be a poor site for reasoning behaviour altogether,
since every patch placed there has cost something.

That is two negatives for rejection sampling at this site, one in each mode, and they close the
question this document set out to answer for this recipe: a small LoRA on the shared experts,
trained on a handful of the model's own verified replies, does not make Qwen4 better at relating
things, with or without reasoning.

## Attention-side changes: sharpening the softmax heads, keeping the linear state longer

The wrong no-reasoning replies quote the relevant fact and then misuse it: every wrong `routes`
reply gives a cost *below* the true cheapest (possible only by using a road against its
direction), and three of four mention a road that exists only in reverse. At `high` effort the
same model binds direction perfectly (10 of 10). So the failure looked like a binding failure,
and the model has two attention mechanisms to bind with: ten softmax layers (16 heads over 2 KV
heads, with per-dimension query and key norm weights that multiply the logits) and thirty gated
linear-attention layers whose state decays at a learned per-head rate
(`g = −exp(A_log)·softplus(a + dt_bias)`). `amql-cli attention-patch` builds a weight patch over
those small full-precision tensors and nothing else: `--sharpen S` scales the query-norm weights
so the softmax logits grow S-fold (heads commit harder to their best match); `--retain R` shifts
`A_log` by −ln R so the linear state decays R times more slowly (a fact written earlier survives
longer). No training is involved; each patch is 7–11 KB.

Seed 101, the weak families, thinking off, against a baseline of 26/40 (routes 6, logic 5,
swaps 10, counting 5):

| Patch | routes | logic | swaps | counting | won / lost | net |
|---|---:|---:|---:|---:|---:|---:|
| sharpen q × 1.1, all 10 softmax layers | 5 | **7** | 10 | 3 | 6 / 7 | −1 |
| sharpen q × 1.25, all 10 | 6 | 3 | **4** | 6 | 3 / 10 | −7 |
| sharpen q × 1.15, the last 3 layers (31, 35, 39) | 6 | 5 | 9 | 4 | 4 / 6 | −2 |
| retain 1.5×, all 30 linear layers | **7** | 3 | 9 | 3 | 3 / 7 | −4 |
| retain 3×, all 30 | **7** | 4 | **6** | 2 | 3 / 10 | −7 |

**No global attention setting improves the no-reasoning mode.** Mild sharpening helps `logic`
(+2) and costs `counting`; stronger sharpening destroys `swaps` (10 → 4), which needs attention
spread over many positions to track items; keeping the linear state longer lifts `routes` by one
every time and costs the enumeration families more. Every uniform shift trades one family for
another, exactly as the trained LoRAs did. The model's attention balance is already tuned to its
own behaviour, and the link it misses is not a global gain or decay: it is *which* fact to bind
at a given step, and at the reasoning efforts the model already gets that right.

## What this says, and what to do next

- **Rejection sampling moves skills, and the site decides what else moves.** Fed only logic
  problems, a LoRA on the shared experts of the top four layers raised `logic` and lowered
  `routes` by about as much; the same rows on one layer at rank 8 kept most of the gain and left
  `routes` alone. The rows set the direction, the site sets the collateral. In the reasoning
  modes the same site is negative whichever mode its rows came from.
- **The attention's own settings are not the lever either.** Sharpening the softmax heads or
  keeping the linear-attention state longer, over all layers or the last few, trades one family
  for another at every strength tried (above). The model's misses are not a global gain, decay
  or write-strength problem.
- **Where the model does bind correctly is in its reasoning mode.** At `high` effort it answers
  34 of 40 level-1 weak cases and 10 of 10 routes, and the suite's level 2 exists to measure
  beyond that. The lever the stack already has for these problems is the reasoning mode and its
  Entail adapters (think budgets, stop-circling, checkpoint), not a weight change to attention.
- **The gain is small and variable.** Seven rows from 12 problems, three minutes of training,
  two training seeds: +9 and +3 cases over three held-out seeds. The most consistent effect is
  care in enumeration (`counting`, `logic`); directed search (`routes`) stops being damaged at
  the smaller site but does not improve. Nothing here changes what the model is; it changes how
  reliably it executes a method it already had.
- **Not shipped.** The patch helps only in the mode it was trained in, by a few cases, and costs
  five of forty at each thinking effort; an installed adapter has to survive every mode a request
  may use. The recipe remains one command for the mode it fits:
  `amql-cli --gpu entail rft containers/Qwen4-35B-A3B-nvfp4-gptq --weight logic=12 --rows logic --layers 39 --rank 8 --alpha 16 --steps 80 --lr 0.0005 --seed 7 --eval-seeds 101,303,404 --eval-families routes,logic,swaps,counting --out obj/intel/rft-logic-l39`
  (the patch is `lora/patch.safetensors` under `--out`). A patch's binary is not committed: it
  is the recipe's output, and the recipe is in the repository.
- **What would make it worth shipping:** more rows at the small site (`--weight "logic=12,counting=12"`), a
  training seed chosen on a dev *seed* of problems rather than the first try (the pipeline
  takes `--seed`; select on a seed that is not one of the held-out ones), and the thinking-on
  mode, which was not measured at all. The checker-selected best of several samples, measured
  here only as a ceiling (pass@2 88% on training problems against 80%/67% for single passes),
  is the other way to spend compute on these families, and needs no training.
- **Update, later the same day:** the thinking-on counterpart was measured and is negative (see
  above), so the first three suggestions above are moot for this site; the one that remains is
  the checker-selected best of several samples, and it needs no training.
- **Measuring is now cheap.** The batched bench made each held-out evaluation of 40 cases about
  two minutes; a full variant (sample, train, three seeds) is about twelve minutes.

- **Where the headroom is.** At this budget the model tracks (registers, chain, schedule at
  100%) and searches badly: a third of `routes`, half of `logic`, a third of `counting` wrong.
  Sampling found a correct reply for 88% of the training problems in two tries, so the
  capability is present more often than greedy reaches it; selecting among tries with a
  checker (not trained here) would recover it where a checker exists, and the model has none
  for these problems as posed.
- **Not measured:** thinking on (the mode Ariadne uses for hard problems); more than two training
  seeds of any recipe; rows from more than one family at the small site; the behaviour of the
  LoRA on tool calls, the task the low-reasoning mode is said to miss most.

## Not done / risks

- The suite is synthetic and narrow by design: a gain on it is a gain on relating things under
  a rule, not on everything called intelligence. `distil check` is the check that nothing else
  moved, and it does not look at tool calls or long conversations.
- The rows are the model's own replies: a reply that reaches the right answer by a slip of luck
  is kept. Per-problem caps keep easy problems from dominating; the held-out seeds say whether
  the slips mattered.
- Two training seeds of the final recipe, both reported; the sampling seeds, the training seed
  and the held-out seeds are recorded with each table, and the reports hold every prompt.
