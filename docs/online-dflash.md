# Online DFlash2 drafter training

Build the server and its matching native CUDA library. Load a local model normally,
with its existing drafter enabled if it has one. Give a new run a unique name.

```http
POST /amql/drafter-runs/candidate-01
Content-Type: application/json

{
  "model": "q4",
  "online": true,
  "start": "plain",
  "tokens": 10000,
  "layers": 1,
  "selector_rank": 8,
  "window": 128,
  "max_positions": 256,
  "max_tokens": 48,
  "anchors": 1,
  "train_memory_gb": 1
}
```

Replace q4 with your loaded model ID. The minimal request contains just model and
online. The example chooses a small candidate and a tight budget. The default
budget is 8 GiB. Use `start: "current"` to train a separate candidate from the
attached block drafter after changing the base model, or `"mtp"` for conversion
from a compatible one-token drafter. The default `"plain"` builds a fresh
parallel predictor with eight positions per block and a rank-eight path selector.
The tap layers come from the served block drafter or, in its absence, from the
middle through the later layers of the model. The model must support the chosen
initialisation and expose its embedding and output projection on a single GPU.

## What a step does

During a guest turn on the loaded engine, generate a short user question from
a rotating combination of subject, task and audience, format it with the container tokenizer, and generate a greedy
answer using the normal draft and verify machinery. Reuse one device buffer for
both passes. Rejected draft positions are overwritten. Only complete blocks of
answer tokens contribute targets. A short answer is skipped. Eight consecutive
misses stop the run with an error. Token budgets end at answer boundaries.

Every complete block is trained, including overlapping blocks. For an eight-position
block and a 64-token answer, this gives 57 starting positions and 399 prediction
targets. The online `anchors` setting limits the number processed together.
With `anchors: 8`, seven groups of eight and one final group of one share the same
context and contribute gradients to a single update. Smaller groups save activation
memory but require more passes through the output head.

Use the candidate's forward pass, cross-entropy backward pass and one Rowan
update before the next question. All trainable tensors use Rowan, including
vectors and the initially zero selector. Zero rows start under the RMS floor,
which can slow early learning. This differs from the offline optimizer policy.
The teacher and production drafter stay unchanged. The trainer reads embeddings
and tiles of the output projection from the engine, with a 32 MiB tile target.
The server can serve other requests between turns. A question, answer and update
share one turn, so keep max_tokens modest for interactive use.

No training dataset, replay queue or reply files are used. The host still handles
token IDs, formatting, control flow, selector candidates, loss and norm summaries,
and checkpoint I/O. The tap activations stay on device. The candidate container
uses the existing linked-copy mechanism. Keep it on the same volume as the served
model to allow hard links. The training memory cap applies to the training backend.
Allow additional space for the inference engine, KV cache, library workspaces
and any host-resident experts. Increasing layers or selector rank increases the
fixed cost. Reduce anchors and max_positions to lower activation memory.

## Inspect and manage

The generator cycles through 4,433 combinations and resumes from the saved
attempt count. Generated questions can still repeat. Every 64 examples the log
reports distinct requests, answers and 12-token answer openings within that
group using temporary hashes. Counts are approximate and exclude earlier groups.

Each update logs its learning rate. For a short experiment, set `schedule_tokens`
to the expected number of answer tokens. By default the schedule spans the full
token budget. The selector warmup and ramp are fractions of that same horizon.
For example, with 50,000 schedule tokens, 0.1 and 0.2 give 5,000 tokens of
warmup and 10,000 tokens of ramp. The learning-rate warmup uses update steps.

Use GET on the run URL for step, tokens_seen, anchors_trained and memory.
GET the URL with /log appended for per-step losses. POST /pause, /resume or
/stop under the run URL. Pause saves at a step boundary. Stop discards progress
since the last save. Checkpoints contain weights and optimizer state under
state/drafter-state.bin. No production replacement happens during training.

The existing explicit /measure and /promote operations remain separate. Measurement
writes the candidate weights into the candidate container and benchmarks a second
model instance. It needs extra device space and uses a small static set of prompts
for online candidates. Review representative held-out performance and acceptance
before considering promotion. The short synthetic runs below establish feasibility
only. They do not establish a useful acceptance rate.

## Local Qwen4 smoke test

On an RTX 5090 with Qwen4-35B-A3B-nvfp4-gptq served under a 20 GiB engine
budget, the example shape had 74,268,928 parameters. A 97-token budget finished
at 144 tokens in three updates with 956,019,968 peak live trainer tensor bytes.
A warm repeat added about 916 MiB to sampled device usage. On first use the
observed device increase was about 3.8 GiB, including allocations outside the
trainer that persisted afterwards. These are measurements for this configuration,
not a bound on the whole process.
