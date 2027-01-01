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

### With reasoning

Forty short questions with one right number, in ten subjects, on the 5090: right answers, and the mean length of a reply in
tokens. "Hint" is the question's own subject as an [expert hint](expert-hints.md) of weight 1. At most 3,072 tokens, greedy.

| Experts | Effort off | Effort low | Effort high |
|---|---|---|---|
| 8 | 39, 280 | 39, 192 | 40, 313 |
| 8 and hint | 38, 306 | 40, 250 | 39, 353 |
| 12 | 39, 224 | 40, 185 | 40, 295 |
| 12 and hint | 39, 253 | 39, 226 | 38, 336 |
| 6 | 40, 232 | 40, 252 | 40, 326 |
| 6 and hint | 38, 367 | 39, 270 | not run |

The right answers do not tell the counts apart. The hint made replies longer in all eight pairs. Made to answer at once, the
loss of the right answer was 3.27 nats with 8 experts, 2.90 with 12 (0.37 ± 0.24 less), 4.81 with 6, and 5.09, 3.58 and 7.32
with the hint.

Eight harder reasoning problems at effort high, one at a time on a DGX Spark in service, with its drafter and without its
Entail adapters. Every one of the 40 replies was right. Against 8 experts on the same problem (geometric means):

| Experts | Generation speed | Tokens written | Time to the answer |
|---|---|---|---|
| 12 | -15% | -8% | +8% |
| 12 and hint | -14% | +15% | +34% |
| 6 | +6% | +12% | +6% |
| 4 | +6% | +52% | +44% |

So with reasoning on, 4 experts still get there, by thinking for longer than the speed gives back. Eight problems show that
much and no finer difference: 6, 8 and 12 are not told apart by it.
