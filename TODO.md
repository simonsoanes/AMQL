# Project to-do

The project-wide list of open work. Add an item when work is set aside; when one is
done, delete it (the record is in `CHANGELOG.md` and git). Each item says what
"done" means and where the work stands. Newest state first within a section.

## Model support

Rule for all of these: only the import may be specific to a model; the inference
stack stays generic, and every implementation must run on the GPU. The capabilities
each model needs, with owners and state, were logged on 2026-12-27 in
`obj/model-support/stack-changes.md` (not in git: copy what matters here or into
docs before clearing `obj/`).

- [ ] **Loop adapters: what is left.** docs/loop-adapters.md. Built and measured on the local Qwen4 (2026-12-29),
  uncommitted then. To do: a quality measurement on tasks (swe-bench, the hard suite), since only log-loss has been
  measured; Entail adapters and the drafters' acceptance on looped replies; contrast between passes (`loop_cd_omega`),
  LoRA beside the bridge and the other published layouts, all refused by the importer; sharing the rows of the layers
  before the loop between pass counts; paging looped conversations to disk (a saved mark already says its passes);
  more than one loop adapter on an engine; DGX (needs the new kernel in its native build).
- [ ] **DeepSeek 4.1 Flash: a real run, and what chat needs.** Model:
  `deepseek-ai/DeepSeek-V4.1-Flash-1214` (MIT, not gated, 510 GB); docs/deepseek-4.1-flash.md.
  Done and tested on a tiny model only (2026-12-27): the import, the CPU path against the
  vendor's own code, and the device engine (`GpuEngine.WindowMemory.cs`,
  `amql_window_memory.cu`): prompts, steps, batches, marks, experts in host memory or
  the container, n-gram rows read by the host. The real checkpoint has never been
  encoded or run. To do: a first real run on a rented machine (the doc has the steps, an
  estimate of the memory and what to look at); the tokenizer and chat format against the
  vendor's `encoding.py`; thinking; tool calls; the 3 draft layers; the vision tower.
  For speed, once it is measured: a device cache of often-picked experts, expert
  products on the tensor cores, and step graphs.
- [ ] **E4M3 encoder at the smallest normal.** `BitPattern.EncodeF8E4M3` gives 7/512 for
  values from 7.5/512 up to 8/512, where the nearest is 8/512 (it clamps the
  subnormal to 7). Found 2026-12-27; not changed, because containers and block scales are
  encoded with it. Decide whether to fix it and what that would alter.
- [ ] **Mistral 5 Nano: the rest of the model.** Model:
  `mistralai/NemoChonk-Nano-95B-A7B-Preview` (not gated, 63.3 GB, Mistral-native
  `params.json`, 95B total / about 7B active); docs/mistral-5-nano.md. Done and
  tested on a tiny model only (2026-12-27): the import, the CPU path, and the device
  engine (`GpuEngine.StreamResidual.cs`, `amql_streams.cu`; 11 GPU tests: prompts,
  steps, batches, marks, reset). The real checkpoint has never been run. To do:
  tokenizer (tekken), chat template, thinking and tool calls, vision tower, MTP; a
  first real run (experts past the device now go to host memory, then stay in the
  container, 2026-12-27, tiny model only, so the 5090 should load it; speed and the
  estimate in the doc unmeasured); a device cache of often-picked experts, since every
  token copies its experts again; the unified-memory placement on a DGX; device tests
  for softmax layers without an indexer and for BF16 / f32 latent experts. The reference is a NumPy reading of the vendor
  source, not vendor code.
- [ ] **Nvidia Dory 2: serving features.** The model runs (2026-12-27): tiny model
  and the real 4B checkpoint, CPU and GPU, 23 tests; on the 5090 under a 14 GiB cap
  1,377 tok/s prefill and 78 tok/s decode at 2 loops (993 and 49 at 4), 9.1-9.6 GiB
  held, greedy text identical to the CPU. Container `D:\Models\AMQL\dory2-4b-bf16`;
  see `docs/dory-2.md`. Still to do: `generate --steps` does not stop at the
  `<|im_end|>` EOS; thinking and tool calls through the server and template
  probing (untested); loop count per request; marks, rewinds and batches for this
  plan (state is registered, untested); the NVFP4 checkpoint; `last_loop` cache
  mode (refused at import); loop-draft speculation; GELU in the squared-ReLU FFN's
  device form; HIP build lists. The reference is a torch transcription of the vLLM
  branch the card names; NVIDIA's own code was not run (needs Linux and triton).
- [ ] **Muse Glimmer 1.5: the real model and its other features.** State
  2026-12-27: `meta-models/Muse-Glimmer-1.5-30B` (Apache 2.0, not gated, 59.6 GB at
  BF16, 52 layers of 6656, 1M context). Import, CPU and GPU paths pass on a tiny
  model (8 tests; the GPU test covers prompts to 800 tokens, single steps and three
  sequences together); no native code was needed. See `docs/muse-glimmer-1.5.md`.
  To do: download, encode, quantise to NVFP4 and first-run the real model (never
  done: memory, speed and the 1M context are untested); images and video (no vision
  operator reads this tower; images are refused); tool calls (the call form is not
  learned by probing); its `-assistant` drafter (a drafter beside an embedding norm
  is refused); the `-NVFP4`/`-INT4` published variants (refused by the import). The
  GPU test compares on weights pre-rounded to FP16 values; on unrounded weights the
  difference reached 2.4e-3 and the cause (FP16 weight store or FP16 cache rows)
  was not isolated.
- [ ] **Batched decode for looped models: check the server before relying on it.**
  Stage 1 landed 2026-12-27 (`GpuEngine.VisitBatch.cs`, `VisitBatchGpuTests`): up
  to 8 sequences per step on the visit path, each sequence's own step queued in
  turn, bit-identical to lone steps; marks and rewinds work there now. The engine no
  longer refuses batches for looped models, so the server will build a batch
  scheduler for them, and that was NOT run. Done: a looped model (the tiny fixture,
  then a real container) served through the scheduler with two replies at once,
  with adapters, giving the same text as one at a time. First check 2026-12-27
  (Kaja-Ink, local server, dc3c3703): chat, thinking, streaming, tool calls and
  the adapters work through the scheduler; two and four replies at once give the
  same text as alone, with no speed gain at stage 1 (two took as long as one
  after the other; stage 2, next item, shares the rows' weight reads). Memory (fixed 2026-12-27, uncommitted): a new sequence on
  this path now holds 512 positions and doubles as it reads (it reserved 4,096),
  kept conversations are released before a new one is refused, and running out
  says so ("GPU memory: no room for N more under --gpu-memory ..."). The same
  Kaja-Ink checks peak at 21.4 GiB (was 25.3). The model itself holds about 19.2
  GiB, so `--gpu-memory 20` serves one or two short conversations and refuses
  four at once or a 4K prompt; 22 serves them all. Bit-exactness follows the rows
  a slot holds (attention splits by capacity), so a sequence that grew further
  matches one that read less only within rounding. Untested on this path:
  different loop-pass counts (`--loop-exit`), speculation and drafts, forks (still
  throw), saved marks and restart points, Entail adapters, response-only steering,
  NVFP4 KV rows in a batch. Training on a looped engine, reviewed 2026-12-27
  (`LoopedTrainingGpuTests`): LoRA training (CLI, hot runs, bakes, solve) is still
  refused up front by `RowLoraRefusal` ("no per-row FFN seam"; an Inkling 2 import
  is refused even earlier, for its softcapped head), before the trainer's
  `BatchRefusal` reads (shared prefixes), which stay unreachable there;
  `LowerLayersRefusal` now names visits instead of reading `BatchRefusal`. The
  on-policy sampler (`TokenPolicy`, train `--teacher`) used to throw on a looped
  engine for any group of samples and now steps them together (one at a time if
  the engine refuses batches); its weight updates (`OverwriteWeights`) on that
  engine score as a fresh build, to the bit (tiny fixtures only). Not checked: an in-situ (`over`) run's
  result put into a served looped model now takes the in-place swap
  (`StageWeights`/`ApplyWeights`) where it used to reload the model.
- [ ] **Batched decode for looped models: the launches still made once a sequence.**
  Stage 2 landed 2026-12-27 (uncommitted; `GpuEngine.VisitRows.cs`, B-row step GEMV
  in `amql_depth.cu`): the rows of a batch share the projections, gates, mixes and
  the head, bit-identical to lone steps (tiny fixture and Kaja-Ink, 2 to 8 rows).
  Kaja-Ink on the 5090, engine only: 182 tok/s alone; in all 252 for 2 rows, 298
  for 4, 327 for 8 (queued form: 177-182 whatever the rows). Server, 120 tokens:
  two together 1.43-1.50 s -> 1.09-1.17 s, four 2.85-2.97 s -> 1.77-2.03 s; alone
  unchanged (0.72 s). What is left, by a timing probe (rows 1.. skipped): the
  per-sequence launches (prep, attention, experts, FFN conv) cost about 1.3-1.5 ms
  a row a token, and the shared launches about 1.1 ms for each further row; with
  both gone 8 rows would step in about 5 ms. To do: one launch for all rows for
  the prep, the attention (per-row slot pointers and split counts in a table)
  and the experts (their weight reads are per row unless rows pick the same
  expert); look at why the B-row GEMV costs 1.1 ms a further row (per-row input
  loads, the head's 201K rows). Not built: `--loop-exit` in a shared batch (those
  batches run in turn), sharing under residual steering, and plans with
  single-branch layers, a state loop or several streams (queued form). Seen on
  the server and NOT caused by this (same with the previous native library and
  sharing off): the first 4.4K-token prompt after a start returns an empty reply
  in 3.5 s; the second identical request answers right in 1.35 s.
- Kimi K3: the untested work was removed on 2026-12-27 at Simon's request; the model is 1.56 TB and will not fit this hardware.
- [ ] **Loop adapters: the GPU runs and 35B.** docs/loop-adapter-training.md ("Device paths"). Built
  (2026-12-29, uncommitted): device loss/teacher/row-scale kernels, anchors from the inference engine with the
  trainer loading only the range and above, `--stream` for the frozen layers, an OOM refusal and a probe of the
  heaviest step, `--check` on the engine; tiny-fixture tests of all of these pass on the 5090. Left, waiting for a
  free card: `train-loop` itself on the GPU (0.8B), `loop-check` and
  `generate --loop` with a trained adapter, and a few measured steps on a throwaway 35B copy (probe peak, seconds a
  step, resident vs `--stream`). Done means those numbers in the doc.
- [ ] **Loop adapters in the web Studio.** Needs `/amql/loop-runs` (start/follow/pause/resume `train-loop` on
  the server's container, under the GPU governor) and a `loop` kind in `PipelineRoutes` with an `/mcp` catalogue
  line; until then the step stays disabled there (doc, "Web Studio").
- [ ] **Loop adapters: is the gain depth or fitting?** The 0.8B run gained 0.19 nats at 3 passes from 30 steps
  on 120 rows; 1.6M trained values would fit the data's style either way. Done means a same-size LoRA (or the bridge
  at 1 pass with its own weights) on the same rows beside it, and a task that needs more steps of reasoning.
- [ ] **Loop adapter training speed.** The loss, teacher rows and row scales now run on the device (2026-12-29,
  uncommitted; kernels checked against their host twins on the GPU). Left: time a real step against the host path
  (the 0.8B GPU run), and a fused bridge kernel only if the bridges show up in that profile.
- [ ] **Neutrino 2: check the import against the real files.** Import written, 15
  CPU tests pass, never run on the GPU, never given real weights (needs both
  published files, 9.6 GB). Decided 2026-12-27 not worth more effort for now.

## Serving

- [ ] **Drafter promotion in one device turn (in-place swap).** Today a drafter promotion
  (`POST /amql/drafter-runs/{name}/promote`) makes a new store version and reloads the model.
  The reload is an outage, and kept conversations are not carried over. Wanted: the swap in one
  device turn, as in docs/block-drafter-generation.md section 6 (design in section 7.2).
  Not started (2026-12-28), because it is GPU-only code and needs the GPU to test. Done means:
  - the candidate is copied into the engine's existing block-drafter buffers in one turn;
  - every sequence's drafter ring is dropped;
  - four CUDA tests pass: drafts verified as ever after a swap, replies identical to plain
    decode, a swap during a running reply, and rollback restoring the earlier tensors exactly;
  - promotion and rollback take this path instead of `reloadOnly`.

- [ ] **Decision models: faster passes on a DGX Spark.** A profile ([docs](docs/decision-models-tev1.md#on-a-dgx-spark))
  leaves 112 ms for 731 tokens: 70 in BF16 products and 28 in the Gated DeltaNet kernels, which are bound by memory
  like the feed-forward layers were. To do: cut those kernels' f32 traffic (Qwen4 runs them too, so measure both), and
  try 8-bit products with an accuracy run. Passes of up to 300 rows can run at 4 bits already (`four_bit_reads`). Chat replies beside a non-stop decision stream run at 16 tokens/s, from 58.
- [ ] **Readout models: held to the original's answers.** d3-mini runs and scores well
  ([docs](docs/decision-models-tev1.md#measured)), but its own runtime has not been run on the same
  prompts and compared.
- [ ] **Reply share on the cluster: a clean comparison.** `reply_share` is live on
  DGX-01/02 (589f44b9). Measured only under live traffic. Done: `reply_share` 0
  against 50 with both nodes idle, a reply running beside an unseen long prompt, in
  both cases (the peer takes the prompt, or it is read beside the reply).
- [ ] **Log where each prompt is read** (node, split or not, handed over or not),
  so cluster timings can be read without guessing.
- [ ] **More than one LoRA beside the weights for one request.** `"amql": {"lora": "<name>"}` picks one LoRA a
  request runs on the device beside the weights. Each sequence runs one such LoRA (`GpuEngine.SetLora`), so a named
  LoRA takes the place of the prompt's dynamic adapter for that request. Wanted: a list
  (`"amql": {"loras": [...]}`, or the dynamic adapter plus a named one), each with its own scale. Kept sequences must
  be keyed by the whole set of LoRAs, and the down-projection kernel must add each one's addend.
  Done: replies with two LoRAs match the weights with both merged, and requests that run one LoRA are no slower.
- [ ] **The Entail router's question cannot be cancelled** (`EntailRouter.Route` is
  called with no cancellation token). Bounded to 2,048 tokens since 589f44b9, so it
  is short; pass the request's token through `Turn`.

## Measurement and agents

- [ ] **A C# expert for Qwen4** (`docs/csharp-expert.md`, design 2027-01-02). Add a named routed
  expert `csharp` to every layer from the `c#` concept's strongest experts (`expert-add --adapter`),
  train it and its router rows on verified C# data in stages (oracle rows; mutation-and-diagnostic
  pairs from real code with Roslyn as the oracle; problem-and-solution pairs from git history with
  the repositories' tests as the oracle; plain modern C# last), each stage gated on held-out C#
  oracles, held-out commits, no regression on the Python oracles / expert suite / `distil check`,
  and the expert map re-measured. Phase 0 is a 20-step smoke run on the 35B — the first GPU use of
  the expert-training path — on a free card booked on the coordination board.
- [ ] **Writing oracle: harder Python templates and edit sequences.** docs/oracles.md. The
  first twelve `py.write` templates (small single functions) were all written correctly by the
  local Qwen4 (60 of 60, 2026-12-31), so they do not reach the failure the family is for: losing
  a variable in longer code. Done means: templates with several interacting accumulators and
  branches that rebind, over 30-60 lines; and edit sequences — a file, a run of change requests in
  separate turns, tests on the final file, scored by running it — plus a measured miss rate on the
  model. Then the same for `cs.write`. The generator's two-construction check stays the rule.
- [ ] **Oracle bake: a watched, idle-time loop.** `amql-cli oracle bake` trains on oracle rows
  over a served model and gates on held-out cases through the same server (docs/oracles.md). To
  do: a `--watch` loop that takes the next seed when the server is idle and the corpus has grown,
  several bakes compared on the gate with the best kept (as self-train does), the `ungrounded`
  escalation signal as a second gate, and a server-side schedule that follows the GPU ledger
  (D:\GPU_Lock_Demand_And_Allocation.txt) rather than a shell.
- [ ] **Escalation: the `ungrounded` signal and a server default.** docs/server.md#effort-escalation.
  The grounding guard's detections of restated records absent from the conversation are the
  signal that catches the confidently wrong class (`docs/grounding-guard.md`); they live on the
  per-request adapter sibling in the batch scheduler and do not reach the result. Done means
  `on: ["ungrounded"]` fires, plus `--escalate low:high` as a server-side default and the
  Responses API streaming path measured end to end.
- [ ] **Find where identical greedy swe-bench runs diverge.** Two runs of the same
  five hard tasks passed 32 and 21 hidden tests. Until this is found no agent
  change can be judged on them without many repeats.
- [ ] **Context use on long agent runs.** The five unsolved swe-bench tasks reach
  about 138K tokens in 80 turns; trim old tool output.
- [ ] **Thinking budget and reply limit as a model's defaults for agent use.**
  Without them four swe-bench tasks never produce an answer.
- [ ] **Measure checked expressions with a model** (`entail expr`,
  `/amql/expressions/*`, the `/mcp` tools): implemented, never used by a model.
- [ ] **Reverse adapter on the cluster.** Fixed and installed locally only
  (a9482c77); detached on DGX-01/02. Production cause not proven.

---

# Closed: issues noticed while building the WPF front-end (Amql.Gui)

Raised 2026-09-22 during construction of `src/Amql.Gui` (AMQL Studio).
**All eight items are now fixed** (kept here as the record of what changed and
where; see `CHANGELOG.md`).

## 1. No machine-readable progress on stdout — FIXED

Long-running commands (`encode`, `export`, `moe-ify`, `prune`, `fine-tune`,
`generate-mtp --fit`, `import`) printed human-readable lines only, so the GUI
had to scrape `NN%` / `N/M` patterns out of the output, which could misfire on
unrelated numbers.

**Fix:** `src/Amql.Cli/CliProgress.cs` implements the proposed protocol, on
under the new global `--progress` flag (or `AMQL_PROGRESS=1`/`true`). One JSON
object per line, newline-terminated and flushed immediately:

```
##amql-progress {"command":"route","phase":"probe","done":3,"total":8,"percent":37.5}
##amql-result   {"command":"path","found":false,"nodes":48,"budgetNodes":48}
```

`Phase` / `Advance` / `Complete` drive the progress records (wired into
`encode`, `route` and `path` so far), `Result` carries the machine-readable
outcome. Documented in `amql-cli help`. The GUI passes `--progress` and binds to
it directly, keeping `ParseProgress` only as a fallback for an older CLI.

## 2. Stack traces on stderr — FIXED

`Program.Main` caught a generic `Exception` and printed `e.ToString()` (full
stack trace) with exit 2.

**Fix:** a failure is now one `error: <message>` line, plus the hint
`re-run with --verbose for the full stack trace`; the new global `--verbose`
flag restores the full trace. Typed `CliException` / `MergeException` failures
were already single-line and are unchanged apart from the exit-code constant.

## 3. `change-tensor` reported one error per run — FIXED

The edit op/value, the three positionals and the mandatory `--out` were
validated first-thing-throws, so a user fixed one argument per invocation.

**Fix:** all validation problems are collected into a list and thrown as one
`CliException` listing every one of them (`  - missing …` lines).

## 4. `verify` hardcoded the Qwen3.5 operand probes — FIXED

`Program.Verify` resolved `3.self_attn.q_proj.weight`,
`0.linear_attn.in_proj_qkv.weight`, `0.linear_attn.A_log` and
`target.final_norm/weight` by name. On containers without linear-attention
layers — or with fewer than four, e.g. the `synth-model` demo — those
resolutions threw and `verify` exited non-zero even though integrity passed.

**Fix:** each probe is wrapped; a tensor that cannot be resolved prints
`[skipped — <reason>]` and the run continues. The closing line reports how many
probes matched, or states that no shape-specific probe matched this container
(integrity above is unaffected).

## 5. `route` progress wrote without newlines — FIXED

`RelationRouter.Route(…, Console.Write, …)` streamed partial progress text, so
under redirected stdout (how the GUI runs it) updates that never ended a
newline stayed invisible until process exit.

**Fix:** route and path now pass `CliProgress.FragmentWriter`. Attached to a
console it still writes inline (the `···` display is unchanged); when output is
redirected each fragment is newline-terminated and flushed, so every update is
visible as it happens. `Main` ends any pending fragment line before returning.

## 6. Exit codes conflated "failed" and "negative result" — FIXED

`path` returned 1 when no path was found within the budget — a legitimate
answer, not an error — and `verify` returned 1 on an integrity failure, both
indistinguishable from usage errors for a front-end.

**Fix:** the codes are now named constants with a documented table in the help
text and in `Program.cs`:

| Code | Meaning |
|------|---------|
| `0` `ExitOk` | success — the command produced its answer, whatever it was |
| `1` `ExitNegativeResult` | a legitimate negative result (`path` found no chain within budget; `verify`'s integrity check failed). A `##amql-result` line carries the reason when `--progress` is on |
| `2` `ExitUsage` | usage or runtime error — bad arguments, unreadable input, an unsupported operator, an exception |

`amql-cli help` with no arguments returns 2 (usage); `amql-cli help <cmd>` returns 0.
The GUI records exit 1 as `Negative` rather than `Failed`, and the progress bar
treats it as a completed run.

## 7. `to-gguf` had no `--force` — FIXED

**Fix:** `--force` deletes an existing output file and proceeds; without it the
error now says `pass --force to overwrite`. Re-run pipelines are idempotent.

## 8. Pre-existing build warnings in `Amql.Gguf` — FIXED

`HfCheckpointToGguf.cs` had eight CS8602/CS8604 warnings (lines 424, 436, 440,
506, 600, 641, 694, 722) from dereferencing the nullable `PlanEntry.Source`.

**Fix:** `PlanEntry` gained a `RequiredSource` property that throws a typed
`GgufException` naming the transform and tensor when the plan is malformed, and
every call site uses it. The solution now builds warning-clean.

---

### GUI-side follow-ups (optional, no core change needed)

- Protocol emission is wired into `encode`, `route` and `path`; the other
  long-running commands (`export`, `moe-ify`, `prune`, `fine-tune`,
  `generate-mtp --fit`, `import`) still rely on the GUI's heuristic fallback.
  Adding `CliProgress.Advance` calls inside their loops would make them exact.
- `CliRunner.ParseProgress` stays as the fallback for a CLI that predates
  `--progress`; it can be removed once every distributed build supports it.
