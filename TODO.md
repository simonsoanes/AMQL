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

- [ ] **DeepSeek 4.1 Flash: support, including the GPU.** Closed on 2026-12-27 to
  save usage, far from done: there is no import, nothing runs end to end on the CPU
  or the GPU, and no test was run. Model: `deepseek-ai/DeepSeek-V4.1-Flash-1214`
  (MIT, not gated, about 510 GB, FP8 weights with MXFP4 experts, 40 layers of 5120,
  4 residual streams with Sinkhorn mixing, window-128 attention plus selected
  compressed memory, 384 experts top 6, two hashed n-gram tables of about 98 GB
  each). In the tree, generic and unverified: `WindowMemorySurface.cs`,
  `StreamMixKernel.cs`, `IndexScoreKernel.cs`, `ActivationQuant.cs`,
  `Plan.WindowMemory.cs`, `WindowMemoryForward.cs`, options on the existing n-gram
  embedding, and a tiny fixture whose reference is a NumPy transcription never
  checked against the vendor code. To do, in order: the import; planner binding;
  the CPU path with the tiny-model test; then the device path for all five
  capabilities (stream mixing, window-and-memory attention, block quantisation of
  activations and cached states, square-root-softplus expert scores with a one-sided
  clamped SwiGLU, the n-gram options), with a new native file. Done: the tiny model
  runs through the GPU engine (prefill, one-token and batched decode) and matches
  the CPU path in a test. Before committing what exists: check that the n-gram
  edits are inert for Qwen4 (its n-gram tests), and leave out the files nothing
  references. A real run needs a plan for the two 98 GB tables.
- [ ] **Mistral 5 Nano: the GPU path and the rest of the model.** Final state
  2026-12-27. Model: `mistralai/NemoChonk-Nano-95B-A7B-Preview` (not gated, 63.3 GB,
  Mistral-native `params.json`, 95B total / about 7B active). Done and tested: the
  import (`MistralParamsImport.cs`), the CPU path on a tiny model (10 tests: logits
  within 2e-3 of the reference, one-token decode matches prefill), and two device
  kernels shared with Dory 2 (`amql_streams.cu`: delta-rule steps and gated group
  norm, 11 GPU tests against the CPU kernel). The model does NOT run on the GPU
  engine: it refuses the plan. To do: compile the drafted device kernels (stream
  read/write, clamped squared-ReLU, token select, latent experts; draft kept at
  `docs/pending/amql_streams.pending.cu.txt`, never compiled), wire them in
  `GpuEngine.Layer`, add a GPU parity test; then tokenizer (tekken), chat template,
  thinking and tool calls, vision tower, MTP, docs page. The reference is a NumPy
  reading of the vendor source, not vendor code. A real first run on the CPU needs
  about 45 GB for expert rows.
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
  with adapters, giving the same text as one at a time. Untested on this path:
  different loop-pass counts (`--loop-exit`), speculation and drafts, forks (still
  throw), saved marks and restart points, Entail adapters, response-only steering,
  NVFP4 KV rows in a batch. In-server LoRA training reads `BatchRefusal`
  (`LoraTrainer`) and would now try shared prefixes on such an engine: review that
  under the training-code rule before any training run on a looped model.
- [ ] **Batched decode for looped models, stage 2 (speed).** Stage 1 is exact but
  not faster per row. Stage 2 shares the weight reads across the rows of a batch:
  a many-row form of the one-row step GEMV in `amql_depth.cu` with the same per-row
  summation order (norm and conv epilogues included), a batched step record, and
  per-row exit handling. One native build and a real-model timing run. The design
  and the contract for batchable ops are in the ledger file above.
- [ ] **Kimi K3 (low priority).** Stopped 2026-12-27: generic stack code written
  but never tested, no import on disk, no GPU work. The checkpoint stores
  `self_attn.A_log` as [128] where the released code indexes it per head (96):
  settle that first. The real model (1.56 TB) cannot fit the hardware here.
- [ ] **Neutrino 2: check the import against the real files.** Import written, 15
  CPU tests pass, never run on the GPU, never given real weights (needs both
  published files, 9.6 GB). Decided 2026-12-27 not worth more effort for now.
- [ ] **Latent-width experts: one wrapper.** Mistral's ungated walker and Kimi's
  packed-experts wrapper each have their own latent down / norm / up code and
  different role names; make it one surface and one wrapper.

## Serving

- [ ] **Reply share on the cluster: a clean comparison.** `reply_share` is live on
  DGX-01/02 (589f44b9). Measured only under live traffic. Done: `reply_share` 0
  against 50 with both nodes idle, a reply running beside an unseen long prompt, in
  both cases (the peer takes the prompt, or it is read beside the reply).
- [ ] **Log where each prompt is read** (node, split or not, handed over or not),
  so cluster timings can be read without guessing.
- [ ] **The Entail router's question cannot be cancelled** (`EntailRouter.Route` is
  called with no cancellation token). Bounded to 2,048 tokens since 589f44b9, so it
  is short; pass the request's token through `Turn`.

## Measurement and agents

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
