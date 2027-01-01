# Expert limits

A mixture-of-experts model runs a fixed number of experts for every token in every layer: Qwen4-35B-A3B has 256 a layer and
runs 8. An expert limit changes that number, for one request, for a model, or for a whole command.

```json
{"model": "qwen4", "messages": [...], "amql": {"expert_count": 4}}
```

`/v1/chat/completions` and `/v1/responses` take it alike.

| Field | Values | What |
|---|---|---|
| `expert_count` | 1 or more | The most experts a token picks in each routed layer. Past the experts there are, it is all of them. |
| | -1 | Every expert. |
| | 0 | The model's own count: what a request says to leave a server's or model's limit off. |
| `expert_coverage` | 0 to 1 | A token keeps the strongest of its picks, as many as hold this share of their weight together. 0 or 1 keeps them all. |

The two work together: the count is how many are considered, the coverage how many of those a token needs. With
`{"expert_count": -1, "expert_coverage": 0.5}` each token runs as many experts as hold half of the router's whole weight.

Each value is the request's, else the model's [setting](server.md#settings-a-model-carries) of the same name, else the server's
`--expert-count N` or `--expert-coverage S`. `amql-cli` takes the same two flags before or after any command that runs a model.
The reply's `X-Amql-Expert-Limit` header says what ran, e.g. `count=4; coverage=0.9`; without a limit there is no header.

## What it does

- The weights of the experts kept are scaled to add up to what the model expects, where it normalises them over its picks.
  The shared expert, attention and everything else run as they always do.
- The prompt is read with the limit too. A conversation's kept state is reused only by a request with the same limit, so a
  conversation that changes its limit is read again from the start.
- Each reply in a batch has its own limit. Rows with different ones are computed apart, so a reply does not depend on what
  runs beside it.
- A count above the model's own takes no more device memory: a prompt's rows go through the layer in smaller pieces.
- Drafts are checked with the reply's own limit, so drafting changes the speed and not the text.

## Limits

- It needs the batch scheduler on the GPU. A request for a model with no routed experts, one split over nodes, or one run by
  visit (a looped model) is a 400 `expert_limit_unavailable`; a setting or flag is passed over there.
- A limited reply is written on the server it reached. Its state is not paged to disk, stored for a system prompt, or shared
  with peers, and its prompt is not read on two servers.
- On the CPU, `amql-cli` takes `--expert-count` and not `--expert-coverage`.

## What it did to Qwen4-35B-A3B

Measured on 2027-01-01 on an RTX 5090, NVFP4 container, as spot checks. The model was trained with 8 experts of 256.

| Experts | Prompt speed | Generation speed | Loss a token against 8 | Exact answers |
|---|---|---|---|---|
| 2 | +27% | +7% | not run on these texts; perplexity 61.6 against 15.3 on another | 0 of 24 |
| 4 | +18% | +4% | +0.245 ± 0.020 | 14 of 24 |
| 6 | +7% | +2% | +0.044 ± 0.012 | 23 of 24 |
| 8 (its own) | | | 0 | 23 of 24 |
| 10 | not run | not run | -0.009 ± 0.008 | not run |
| 12 | -16% | -7% | -0.001 ± 0.010 | 22 of 24 |
| 16 | not run | not run | +0.035 ± 0.013 | not run |
| all 256 | 9.6 times slower | 5 times slower | +1.18 ± 0.14 (240 tokens) | not run |
| 8, coverage 0.9 (7.2 run) | -1% | -8% | +0.009 ± 0.008 | 21 of 24 |
| 8, coverage 0.7 (5.3 run) | +7% | -5% | +0.092 ± 0.015 | not run |

- The loss is over three texts of 800 tokens (two documents and a source file), paired token by token, with the standard error.
  The answers are greedy, without thinking, 400 tokens at most: with 24 questions, one or two either way mean nothing.
- The speeds are for one reply, without drafting, on a prompt of 8,192 tokens. They are worked out for 40 layers from runs of
  the first 10 and the first 20, because the whole model did not fit the card beside the desktop. They were not measured on a DGX.
- A coverage is slower in generation than the plain count: its kernels look for picks to skip. It saves work in prompts only.

To compare limits on a text: `amql-cli quantise compare <dir> <dir>@experts=6 <dir>@cover=0.9 --text <file>`.
