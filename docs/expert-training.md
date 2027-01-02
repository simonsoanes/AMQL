# Training chosen experts

A routed model's expert map (`experts/map.json`, [expert-hints.md](expert-hints.md)) says which experts each concept uses
most. `--train-experts` trains those experts alone, with Rowan by default: each chosen expert's gate, up and down
projections learn, and the router and every other weight stay exactly as they are.

## Naming the experts

`--train-experts` takes a comma-separated list, and may be given more than once:

- `layer:expert`: one expert, by its layer and its index in that layer's router (`12:3`).
- `concept`: the one expert the concept (or an alias or group of the map) uses most.
- `concept:N`: its N strongest experts, in the order the Explorer's "strongest experts" list shows. When the concept has
  fewer experts it uses more than usual, those are trained and the log says so.

```
amql-cli train <container> --data topic.jsonl --out run --train-experts python:4
amql-cli train <container> --data topic.jsonl --out run --train-experts 12:3,20:117
```

The log names each expert chosen, with its value and how far ahead it is of the next concept. The choice is fixed for the
run: a resume keeps it, and giving `--train-experts` again on a resume is refused. The option does not combine with
`--train-only`, `--freeze` or `--train-rows`, because it is the run's whole selection.

## Their router rows

`--train-expert-routes` lets each chosen expert's row of its layer's router learn too, so the router can learn to send
the topic's tokens to it more (or less). Every other row of the router stays bit-identical: their gradients are zeroed
before the step and Rowan steps only the listed rows, as `--train-rows` does for the embedding. It is fixed for the run,
and, like `--train-rows`, it runs on one node, with f32 moments, and not with `--stream`, `--classify`, `--precision bf16`
or local SGD.

## On a served model

In-server training (`POST /amql/training/runs/{name}` with `"over"`) passes the option like any other:
`"args": ["--train-experts", "python:4"]`. The run reads the expert map of the served container. When it finishes, its
patch holds the chosen experts only. Experts stored in NVFP4 are widened for training, so the finished weights are applied
by a reload rather than a swap, as for any matrix not stored in BF16 or f32.

## Adding an expert

A model has one expert count for all its routed layers, so a new expert is added to every routed layer: with `n` experts
a layer now, it becomes expert `n` of each. Each layer's copy starts as a source expert of that layer, byte for byte in
its stored form (4-bit blocks and scales included), with the source's row of the router and, where the layer has them,
its per-expert scale and selection bias. So the new expert routes as its source does until it is trained.

```
amql-cli expert-add <container> --name python-plus --from python --adapter python-plus/     # an adapter
amql-cli expert-add <container> --name python-plus --from python --out <new-container>      # merged at once
amql-cli expert-merge <container> --adapter python-plus/ [--adapter …] --out <new-container>
```

- `--from <concept>` copies the concept's strongest expert in each layer; `--from-experts 12:3,…` names sources in its
  place, and without a concept must name one for every routed layer.
- The adapter (`amql-expert-v1`) is `adapter_config.json` and `adapter_model.safetensors`: each layer's tensors as their
  stored bytes, named by a template with `#` for the expert's index, and the routing rows. It merges only into a model of
  the shape it was made from (layers, expert count, hidden size, every tensor's form and shape).
- A merge writes a new container version: the segments holding the experts and routers are rewritten (every other tensor
  keeps its bytes), the graph's expert count goes up, `index.json` records each expert under `experts_added` (name,
  index, concept, sources, a hash), and the expert map, when there is one, gains a column per expert (its source's values
  for every concept) and a concept named as the expert, valued at its own expert in each routed layer only.

Then train it: `--train-experts python-plus:<routed layers> --train-expert-routes` trains the new expert of every layer
and its router rows, with Rowan, everything else fixed. The router row is what lets the router tell the copy from its
source: until it moves, the two score the same.

On a server with a model store, `POST /amql/containers/{name}/experts {"name", "from" | "from_experts", "as"?}` (or an
`amql-expert-v1` adapter as a zip) writes it. Without `as` it is staged as an update of the container, committed as a fold
is, and the models served from it are loaded again. A new expert changes the model's shapes, so it never goes in beside a
served model as a LoRA does. `GET /amql/containers/{name}/experts` lists those added.

## Limits

- Experts stored apart (one tensor each, as Qwen4, Qwen3-MoE, Mixtral and OLMoE store them) only. A layer that packs its
  experts into one stack is refused for now, because one parameter holds all of them.
- A concept needs an expert map measured on this model (`expert-map`); `layer:expert` does not.
- Adding an expert needs routing tensors stored as F32, BF16 or F16, and one expert count for every routed layer.
- Nothing here has run on a GPU yet: the checks are CPU tests on a tiny routed model. A 4-bit expert trained in the server
  is served as a patch held wider; writing it back into a 4-bit container is refused by a fold, as for any 4-bit matrix.
