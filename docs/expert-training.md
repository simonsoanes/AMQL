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

## Limits

- Experts stored apart (one tensor each, as Qwen4, Qwen3-MoE, Mixtral and OLMoE store them) only. A layer that packs its
  experts into one stack is refused for now, because one parameter holds all of them.
- A concept needs an expert map measured on this model (`expert-map`); `layer:expert` does not.
