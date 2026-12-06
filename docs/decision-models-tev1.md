# Decision Models — Tev1

Tev1 is a family of generative decision models: a Qwen 3.5 decoder trained to read a
decision task and answer with the letter of one listed option. AMQL serves it on the same
TypeSafe decision contract as [Von](decision-models-von.md), so a router can send its
decisions to either without changing the request.

The engine is `Tev1DecisionEngine` (`src/Amql.Cli/Tev1Decisions.cs`). It reproduces
Ollama's `/v1/systemone` behaviour for tev1, so AMQL can stand in for an Ollama host.

## Getting a container

Tev1 ships as a llama.cpp GGUF. `from-gguf` turns it into a checkpoint that `encode`
reads:

```bash
amql-cli from-gguf tev1.gguf --out tev1-hf
amql-cli encode tev1-hf --out tev1-container
```

`from-gguf` reads Qwen 3.5 GGUFs (`qwen35`, `qwen35moe`, `qwen3`, `qwen3moe`): it fills in
vocabulary, head-dimension and SSM metadata the file leaves out, undoes llama.cpp's
V-head, conv and norm transforms, and carries the chat template and special tokens. When
the GGUF's capability metadata marks a decision model, it writes `decision.json` with
`{ "renderer": "tev1" }`, which is what makes the container a Tev1 decision model.

A decision container serves decisions only. It is never offered as a chat model.

## Serving

```bash
amql-server --model tev1-container
```

| Endpoint | Body |
|---|---|
| `POST /v1/decisions` | TypeSafe's decision request |
| `POST /v1/systemone` | the same, on OpenJEV's path |
| `POST /api/v1/decisions` | the same, in jevai.org's `{ code, message, data }` envelope |

`amql-cli decide` answers the same requests from the command line. Tev1 containers also
load on cluster nodes, alongside chat and embedding models.

## How a question is answered

Each question in a request is answered in one greedy generation:

1. **System message:** the family's decision instruction, verbatim from the model card
   (its line breaks are tokens).
2. **User message:** the whole state and question set as JSON, `{"context": …, "schema":
   [all fields]}`, written the way Python's `json.dumps(ensure_ascii=False)` writes it,
   with chat delimiters escaped, then `Requested field: "name"`.
3. The messages go through the container's own chat template with thinking off.
4. Generation steps past any think block to the first answer token. The probabilities
   are the softmax of that token's logits at the option letters' token ids.
5. **Confidence** is `1 − H(p)/ln n`; **score** is `Σ j·p[j]`; **noul** is the true
   option's probability. Nothing is rounded.

Limits follow Ollama's: 1 to 64 questions a request, 2 to 24 options a question, and up
to 10 score levels.

## Fidelity

The prompt AMQL builds is token for token the one Ollama builds, and the selected option
matches. The probability margins can differ slightly, because AMQL's Gated DeltaNet
forward is not bit-faithful to llama.cpp's. The gap is the same on the CPU path, so it is a
recurrence-fidelity difference, not a GPU one. Check a router's confidence thresholds
against AMQL's numbers before moving its traffic off Ollama.

`Tev1DecisionTests` hold the rendering, the answer arithmetic and the limits.
