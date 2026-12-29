# Loop adapters

A loop adapter makes a range of a model's layers run several times over the same rows, with the model's own
weights. Between the passes a small set of trained tensors (the bridge) carries what the pass before found. The number
of passes is chosen by each request: 1 is the model as it stands, and a request that says nothing gets that.

It is not a LoRA: no weight of the model changes, so nothing is merged, swapped or reloaded.

## Using one

```
amql-cli attach <container> --loop <checkpoint.safetensors> [--name loop]
```

writes `<container>/adapters/loops/<name>/` (`loop_adapter.json`, `loop_adapter.safetensors`). Delete the folder to remove
it. The importer reads the `looped-qwen4-exp-v1` layout; it is the only code that knows that layout.

A server that loads the container puts the bridge on the device beside the model and says so in the model's notes. Then,
in the body of `/v1/chat/completions` (or `/v1/responses`):

| `"loop"` | |
| --- | --- |
| absent, `false`, `0`, `1` | the model alone |
| `true` | the adapter's own count |
| `3` | three passes |
| `{"adapter": "loop", "passes": 3}` | the same, naming the adapter |

On the command line: `generate`, `bench` with `--loop N` (`--loop-adapter name` when a container has several), and
`loop-check <container> --passes 1,2,3 --rows rows.jsonl`, which measures one.

(`--loop-iterations` and `--loop-exit` are for models that loop by themselves; they have nothing to do with this.)

## The mathematics

The residual is `S` streams of `D` values; norms and gates work stream by stream. With `rms(x) = sqrt(mean(x²) + eps)`:

- `match(x, r) = x · rms(r) / rms(x)`, `norm_w(x) = x / rms(x) · w`
- pass 0: the layers `[start, end)` as they are. The residual that entered them is the anchor `a`.
- each pass `p = 1 … T-1` begins from the residual `s` the pass before left:
  `x = a + g_c · (match(norm(s), a) − a) + g_i · match(U·V·[norm(s), norm(a)], a)`
- before some of its layers: `x ← x + k_s · x + k_g · match(U·V·norm(s), x)`
- the layers after `end` read what the last pass left.

Every gate is `tanh(base + by_pass[i] + by_left[j])`: `i` counts the passes run, `j` those to come. Both are clamped to the
slots that were trained (`min(slots − 1, trained − 2)`), so more passes than were trained reuse the last ones. That is why
any count can be asked for; 16 is the most a sequence may have, to bound a request's memory and time. Past the trained
count nothing says the model gets better.

## How it runs

- **Device engine** (`GpuEngine.LoopAdapter.cs`). A sequence is made with its passes (`NewSequence(passes)`) and keeps
  them. What a sequence holds by layer is as long as its passes need: a sequence of the model alone holds what it always
  did, and each further pass adds the looped layers' caches and recurrent states. The bridge is held once.
- Sequences of different counts share prompts, steps and verifies: they are put in order, most passes first, so the rows
  still looping are always the first ones and the rest wait at the loop's end.
- One kernel is new (`amqe_rows_join_matched` in `native/amql_cuda/amql_passes.cu`); norms and low-rank products are the
  engine's own.
- **Managed runtime** (`GenericRuntime.LoopAdapter.cs`): `LoopAdapter.Unroll(plan, T)` writes the passes out as layers. It is
  the reference the engine is tested against, and what `--cpu` runs.

## In the server

- A kept conversation is only read on from by a request of the same count. The layers before the loop are the same for
  every count, but their rows are **not** shared between counts: each sequence has its own.
- Requests with and without the loop are batched together, and drafting stays on for both. A step that has a looping
  row in it takes as long as its longest member, so replies beside a looped one are slower while it runs.
- A looped conversation is kept in device memory only. It is never paged to disk, stored as a system block, sent to a peer, read
  with a peer or handed to one, and its rows are not packed.
- A request with a loop runs no dynamic adapter: those are trained for the model alone.
- Entail adapters run beside it as beside any reply; how well they do on a looped model has not been measured.

## Refused, by name

At import: `s_hat_mode` other than `rms_match`, `mixer_source` other than `core_exit`, `delta_rms_match` false, a non-zero
`loop_cd_omega` (contrast between passes), any LoRA rank other than 0, unknown tensors, a file whose SHA-256 is not the one its JSON gives.

For a model: another residual shape, a loop outside its layers, an n-gram embedding or a sliding window inside the loop, a
model that already runs by a schedule of visits, a diffusion model or one that reads its rows whole.

On the engine: a model spread over nodes, a native library from before the kernel, a second loop adapter, more than 16
passes, a sequence's own LoRA, residual steering, and passes over part of the layers or that read their values
(calibration, prefill capture).

In a request: a count over 16 or below 0, an unknown adapter name, a model without one or not served in batches.

## Measured (2026-12-29)

`sliderforthewin/Looped-Qwen4-35B-A3B` (layers 12 to 27 of 40, joined before 15, 19, 23 and 27, trained to 3 passes) on the local
Qwen4-35B-A3B container (NVFP4 weights, caches and n-gram table), one RTX 5090. The desktop held 7 GB of the card, so the
runs had `--gpu-memory 24` and 16 of the 80 expert stacks in host memory: with the whole card the speeds are higher.

**One pass is the model.** With the bridge loaded, and again after looped sequences, the prompt's and 256 steps' logits have
the same bits as before it was loaded. `bench` gives the same checksum and speed as the build from before this work.

**Log-loss**, nats a token over the replies (the model's own template, thinking on):

| text | tokens | 1 pass | 2 | 3 |
| --- | --- | --- | --- | --- |
| the last rows of the publisher's own SFT file | 26,232 | 0.2475 | 0.2310 (-6.7%) | 0.2310 (-6.7%) |
| this repository's documentation, as an answer | 11,520 | 1.9200 | 1.9129 (-0.4%) | 1.9120 (-0.4%) |

The model card says 0.3049, 0.2882 and 0.2884 on its own validation set, which is not published. **The SFT rows may have been
trained on**, so the first line shows that the arithmetic is right, not that the model is better: on text that cannot have been,
the gain is small. At 5 passes (past the trained count) a 4,234-token part of the SFT rows gave 0.2490, against 0.2660 at 1 and 0.2466 at 3.
No task has been scored yet.

**Speed and memory** (`loop-check`, one sequence, no drafts; then `bench --draft 7`, a coding prompt, 400 tokens):

| | 1 pass | 2 | 3 |
| --- | --- | --- | --- |
| prompt of 8,192, tok/s | 10,575 | 7,812 | 6,191 |
| steps, tok/s | 153 | 123 | 102 |
| steps with drafts (auto), tok/s | 297 | 240 | 196 |
| the sequence's own memory at 8.4K tokens | 270 MB | 379 MB | 487 MB |

The bridge takes 46 MB. The first looped sequence adds about 0.3 GB of scratch, once. Every drafted reply was the plain one,
token for token, at 1, 2 and 3 passes.

**One server process** answered requests without the field, at 3, without, at 2, at 5, `false`, `true` and without, in that order:
replies of one count were the same text each time, stock ones at 233 to 246 tok/s throughout. Four replies at once made 233 to 247 tok/s
together without the loop, 196 to 198 with one or two at 3 passes, 174 with all four. Beside others a reply can part from what it
says alone, looped or not: the engine's batch arithmetic rounds differently. Its size is the same for both (0.17 to 0.24 of a logit on average).
