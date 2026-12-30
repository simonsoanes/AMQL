# Reasoning self-improvement: training Qwen4 on its own verified reasoning

Status (2026-12-30): **measured, no improvement to ship.** The suite is `entail bench --suite expert`
(`src/Amql.Inference/Reasoning/ExpertProblems.cs`, its answers checked by independent solvers in
`tests/Amql.Tests/ExpertProblemsTests.cs`), and the pipeline is `entail rft`
(`src/Amql.Cli/Program.EntailRft.cs`). The baseline, two rejection-sampling training runs and two
held-out seeds were measured on the local Qwen4-35B-A3B. The LoRA raises one family (`logic`) and
lowers another (`routes`) by about as much, so it is recorded, not kept. Every number below comes
from a saved report under `obj/intel/`.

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

## What this says, and what to do next

- **Rejection sampling on the model's own correct replies can move a specific skill of this
  model in the low-reasoning mode** (+5 of 20 on two held-out seeds for `logic`), with a LoRA on
  the shared experts of the top four layers, from 53 rows in three minutes. That is the part
  worth keeping.
- **The same LoRA costs other skills** (−4 of 20 on `routes`), so trained this way it is not an
  improvement, and it is not committed as one. The next experiment is already shaped by the
  numbers: the rows are the model's own, so what they teach is care in execution; and `routes`
  had the most rows of any family and still fell, so quantity is not the lever. `entail rft`
  has a flag for each thing worth varying, in this order:
  1. `--rows logic` — train on the one family that gained, nothing else: if `routes` still
     falls, the damage comes from the site (the shared experts of layers 36–39), not the rows;
     if it holds, the rows were the problem and the families can be trained one at a time.
  2. `--layers 39 --rank 8` — a smaller site, the same rows: how much of the logic gain survives
     when a quarter of the model's LoRA capacity is touched.
  3. `--scale 0.5` — the trained patch with its deltas halved, scored on the same held-out seeds:
     whether most of the gain and little of the damage lie at half strength.
  4. `--lr 0.0002 --steps 40` — a gentler fit, if the above say the damage tracks the step size.
  Each variant is one command and about half an hour of GPU on one RTX 5090.
- **Where the headroom is.** At this budget the model tracks (registers, chain, schedule at
  100%) and searches badly: a third of `routes`, half of `logic`, a third of `counting` wrong.
  Sampling found a correct reply for 88% of the training problems in two tries, so the
  capability is present more often than greedy reaches it; selecting among tries with a
  checker (not trained here) would recover it where a checker exists, and the model has none
  for these problems as posed.
- **Not measured:** thinking on (the mode Ariadne uses for hard problems); a LoRA at one layer;
  more than two seeds of training; the third sampling pass; seeds 303 and 404 in full; the
  behaviour of the LoRA on tool calls, the task the low-reasoning mode is said to miss most.

## Not done / risks

- The suite is synthetic and narrow by design: a gain on it is a gain on relating things under
  a rule, not on everything called intelligence. `distil check` is the check that nothing else
  moved, and it does not look at tool calls or long conversations.
- The rows are the model's own replies: a reply that reaches the right answer by a slip of luck
  is kept. Per-problem caps keep easy problems from dominating; the held-out seeds say whether
  the slips mattered.
- One seed per training run; the sampling seeds and the training seed are recorded.
