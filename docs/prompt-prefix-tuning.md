# Prompt tuning and prefix tuning

Two kinds of fine-tuning that leave every weight of the model as it is. They train a few learned vectors
("virtual tokens") that the model reads before every prompt. The result is a new kind of adapter: it holds
those vectors, not changed weights, and the server runs it beside the model, chosen per request.

| | Prompt tuning (`amql-prompt-v1`) | Prefix tuning (`amql-prefix-v1`) |
|---|---|---|
| What it learns | P rows the first layer reads before the prompt | P key rows and P value rows in the cache of every softmax-attention layer |
| Values | P × hidden size | P × (K/V width) × 2 × softmax layers |
| Works through | every layer (the rows are run like tokens) | attention only (each layer's queries see the rows) |

## The adapter

An adapter is a folder that holds two files:

- `adapter_config.json`: `format` (`amql-prompt-v1` or `amql-prefix-v1`), `base_model` (the container's model name),
  `hidden_size`, `num_layers`, `virtual_tokens` (P), for a prefix `layers: [{layer, kv_dim}]`, and `trained` (what the
  run recorded: steps, loss, optimiser, learning rate, and where the vectors started).
- `virtual_tokens.safetensors` (F32): `prompt` [P, hidden], or `layers.<l>.key` and `layers.<l>.value` [P, kv_dim] for
  each softmax layer.

The tensors file does not use LoRA's `adapter_model.safetensors` name, so the adapter is never mistaken for a LoRA.

On load, every value is checked: it must be finite, and every size must match the config. Before the adapter runs,
it is checked against the model: the same model name (when both record one), hidden size and layer count, and for a
prefix, the same softmax layers with the same K/V widths. A mismatch is refused with the reason.
`amql-cli virtual-tokens show <dir>` prints an adapter's config.

### Where the vectors sit

- **Prompt rows** are the layer-0 input, in the same space as an embedded token after the model's embedding scale and
  norm. The real tokens follow them at positions P onwards. Every layer, including linear-attention and convolution
  layers, reads the rows as it reads any token.
- **Prefix rows** are in cache space: the keys after their norm and rotary embedding, as the cache stores them. They
  are used as they are, with no rotation applied. The real tokens stand at positions P onwards, and only the
  softmax-attention layers see the prefix. Linear-attention and convolution layers start as they would for a fresh
  prompt.

### Models it refuses

These need structure the adapter has no place for, and are refused with the reason:

- a plan with no token embedding or head
- a plan that runs by visit (looped layers), or has a final mixer
- more than one residual stream, or stream/hyper-connection layers
- diffusion
- any n-gram embedding (it reads token ids, which virtual tokens do not have)

A prefix is also refused by models whose values are derived from their keys (`VFromK`), models with an attention
indexer, models whose positions the plan cannot resolve, and models with no softmax-attention layer.

## Training

```
amql-cli train <container> --tune prompt|prefix --data <train.jsonl|.txt> --out <run> (--steps N | --epochs N)
    [--virtual-tokens 20] [--virtual-init "<text>" | --virtual-from <adapter>] [--adapter-out <dir>]
    [--eval <file>] [--lr 1e-2] [--min-lr lr/10] [--optimizer rowan|adamw] [batch, schedule, save and device options]
```

- **Frozen model.** No weight of the model is a parameter. The run refuses every option that changes weights or how
  they are held: `--train-only`, `--freeze`, `--train-rows`, `--train-experts`, `--lora-out`, `--in-place`, `--bake`,
  `--new`, `--teacher`, `--persona`, `--classify`, `--dpo`, `--reward`, `--tp`, `--dp`, `--stream`, `--nvfp4`,
  `--precision`, `--optimizer-state`, `--patch`, `--validate` and `--data-mix`. A test checks that the model's
  weights are bit-identical after a run.
- **Data** is read as `train` reads it: `{"prompt","completion"}` learns the completion only, while `{"text"}` and
  plain text learn everything.
- **Starting vectors.** By default, the rows of P tokens drawn at random (by `--seed`) from the training data. A
  prompt starts from their embedded rows, and a prefix from the keys and values the model computes for them.
  `--virtual-init "<text>"` uses that text's tokens, repeated to fill P. `--virtual-from` continues from an adapter.
- **Defaults** differ from full training because only a few values move: learning rate 1e-2, minimum learning rate a
  tenth of that, weight decay 0.
- **Checkpoints** are saved in the run folder as `step-NNNNNNN`. Each holds the adapter files, the optimiser moments
  and `state.json` (`amql-virtual-train-v1`). `--resume` continues exactly: a test runs straight through and runs
  again with a pause and resume, and the loss sequences and vectors are bit-identical. A server resumes a run without
  repeating `--tune`, and the run folder's `run.json` says the kind. Ctrl+C, the time limit and a `PAUSE` file in the
  run folder all pause at the end of a step.
- **The result** is the adapter, in `--adapter-out` (default `<run>/adapter`). No patch is written, and the container
  is not changed.

### The optimiser

Rowan is the default and is used unchanged. It steps matrix parameters (two dimensions, each at least 2) row by row,
and steps anything else with the AdamW update inside it. Every virtual-token tensor is a [P, width] matrix, so with
P ≥ 2 Rowan steps each virtual token's row row-wise. With `--virtual-tokens 1` each tensor has a single row, and by
Rowan's own rule it takes the AdamW update. That is Rowan's behaviour, not a swap. `--optimizer adamw` is also
accepted. Other optimisers are refused.

On the tiny test fixtures, Rowan lowered the held-out loss with both kinds: prompt 8.44 → 7.11 (AdamW: 7.04), prefix
7.75 → 7.64. This has not been measured on a real model.

### Gradients

The virtual vectors' gradients come from the autograd tape. `Ops.ScatterRows` joins the virtual rows with the real
ones, and its backward gathers each part's gradient. For a prefix, attention runs with `Queries = S` over
`Seq = P + S` keys (the `AttentionShape.Queries` path). `tests/Amql.Tests/VirtualTokenTests.cs` checks:

- the gradients against central differences, on the CPU backend with tiny fixtures (qwen3, gemma3_text, a
  Gated-DeltaNet hybrid, mixtral): the largest entry, each row's largest entry, and two random entries per tensor
- the training forward against the runtime that serves the adapter: logits agree to about 1e-5, including a
  decode step after the prompt
- that prefix vectors made from real tokens' keys and values give the same logits as those tokens written in the
  prompt (on all-softmax models)

## Serving

A served model holds:

- the adapters baked into its container (see **Bake**), and
- adapters given to it over the API, which are kept in its container's adapter folder under `virtual-tokens/` so
  they load again after a restart:

```
GET    /v1/models/{id}/virtual-tokens          what it holds, its default, and whether it runs them
PUT    /v1/models/{id}/virtual-tokens/{name}   {"path": "<adapter folder on the server>"}
DELETE /v1/models/{id}/virtual-tokens/{name}   take one given over the API off again
```

The PUT and DELETE routes are management routes: they need the API key, or a caller on the same machine when the
server has no key. They are also MCP tools (`list_virtual_tokens`, `put_virtual_tokens`, `delete_virtual_tokens`).

A chat request picks an adapter with `"amql": {"virtual_tokens": "<name>"}`. `"none"` runs the model alone, without
even the container's default. A request that picks nothing runs the container's default, if it has one. An unknown
name is a 400 that lists the names the model has.

### What is covered

- **Covered and tested:** a model served one request at a time (the non-batch path). Before each prompt, the session
  primes the adapter on the managed (CPU) runtime: prompt rows run through the layers, or prefix rows go into each
  layer's cache. The prompt then reads from position P on. A primed sequence stays on the managed runtime for its
  prompt and its decode steps.
  - `VirtualTokenServerTests` runs a baked default, a named adapter, `"none"`, an adapter added over the API and
    removed again, and the refusals on a CPU server.
  - `VirtualTokenCliTests` runs `virtual-tokens run`.
- **Refused:** a model served in batches (the batch scheduler on the device engine, the usual GPU serving). The engine
  cannot yet take rows that are not token ids, so a request that names an adapter gets a 400 that says why. The
  container's default is not applied there, and that is logged when the model loads. Putting virtual rows into the
  device engine is not built. The GPU image-span mechanism was looked at as a route, but the engine's embedding
  kernel reads token ids with no bounds check, so placeholder ids are not safe without engine changes.
- **Not tested:** any GPU path. No GPU was used for this work. The CUDA training backend runs the same ops (the
  `Queries` attention path is already used on CUDA by the block-drafter trainer), but a virtual-token run on CUDA
  has not been run or checked against the CPU. Use `--device cpu` until it has been.
- Everything else that generates through the model's text generator on the one-at-a-time path (for example replies
  made for a training run) runs the container's default as well. Only chat requests read `amql.virtual_tokens`.

### Server training runs

`--tune`, `--virtual-tokens` and `--virtual-init` are in the training allow-list. `--virtual-from` names a folder and
is not allowed. A run lists its adapter among its result files.

- `POST …/bake` on a prompt or prefix run is refused with the way to use the adapter instead. There is no patch to bake.
- A run over a loaded model (`"over"`, in situ) refuses `--tune`. These runs train an adapter beside a container,
  not the weights a server serves.

### Studio

The Train page has a **Kind of fine-tuning** choice on the web, in WPF and in the TUI: the weights, prompt tuning or
prefix tuning, with **Virtual tokens** and **Start from text**. The choice of weights, rows and result does not apply
to a prompt or prefix run, and a run over a loaded model is refused.

## Bake (explicit only)

A prompt or prefix cannot be folded exactly into the weights. Prompt rows pass through every layer, and prefix keys
and values add attention entries that no weight change reproduces for every prompt. So "bake" does not change the
weights:

```
amql-cli virtual-tokens bake <adapter-dir> <container> [--name <n>] [--no-default]
amql-cli virtual-tokens default <container> <name>|none
amql-cli virtual-tokens unbake <container> <name>
```

- `bake` checks the adapter against the container's plan. It then copies the adapter into
  `<container>/virtual-tokens/<name>/` and, unless `--no-default` is given, writes `virtual-tokens/default.json`
  naming it (`amql-virtual-default-v1`, with the adapter's SHA-256).
- The **default** is put before every prompt of a session on that container that chooses no other: a server's model
  on the one-at-a-time path, and `amql-cli virtual-tokens run <container>` without an adapter. A request can still
  pick another adapter, or `"none"`.
- `default <container> none` stops the default but keeps the adapter baked. `unbake` removes the adapter, and also
  the default if it was the default.
- Nothing is baked unless one of these commands is run. A training run never bakes, and the container's weights are
  never touched. A test checks that every file of the container except `virtual-tokens/` is byte-identical after
  bake and unbake.
