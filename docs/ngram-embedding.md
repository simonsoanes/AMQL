# N-gram embedding: a second input embedding for any model

Status (2026-12-22): built and tested on tiny `create-model` containers (CPU runtime, training model and
device engine agree; gradients match central differences; the tokenizer change re-hashes it), and measured on
Qwen3.5-0.8B with C#: held-out loss 0.859 -> 0.701 nats a token with the model frozen, of which 0.032 needs
the large table (below). Not tried: a model larger than 0.8B, more than one layer, a table larger than
memory.

## What it is

Qwen4 ships with a hashed n-gram table on its second layer: 20.5B parameters that give each token its
immediate context before the layers read it. Switched off, Qwen4 falls apart (held-out loss roughly doubles on
every kind of text, 25 of 40 facts become 7; the measurements are in the session notes of 2026-12-22). It is a
second input embedding, keyed by the last two and three tokens rather than one.

`amql-cli ngram embed` builds the same operator for a model that has none, from a corpus, and attaches it as
an object of the container's own. It is the operator Qwen4's checkpoint describes, nothing new to the engine:
2…N-gram ids hashed to rows of a table, one row per hash head; the rows projected to a value and a key; the
key against the normalised residual gates the value (`sigmoid(signed √(k·q / √hidden))`); a dilated causal
conv over the gated value (dilation N) adds local context; the result joins the residual before the layer
reads it. Under Qwen4's gated residual there is a key and a gate per stream; on a plain residual there is one.

It is not an n-gram pack. A pack (docs/ngram-packs.md) is counts blended into the logits after the model; this
is vectors the model reads at its input, learned by training.

```
 tokens ──► embedding ──► layer 0 ──► (+) ──► layer 1 ... ──► head ──► logits ──► sampler
                                       ▲                                           ▲
     last 1-2 tokens ──► hash ──► rows ─► key/value, gate, conv          n-gram pack (counts)
                                          (this page)
```

## Building one

```powershell
amql-cli ngram embed build containers/qwen3.5-0.8b --data corpus/code --ext .txt
amql-cli train containers/qwen3.5-0.8b --data train.jsonl --eval eval.jsonl --out runs/ngemb `
    --train-only '\.ple\.' --lr 1e-3 --steps 1200 --batch 8 --seq-len 512
amql-cli ngram embed remove containers/qwen3.5-0.8b
```

`build` options, with their defaults: `--layer 1` (the layer it joins before), `--n 3` (2- and 3-grams),
`--heads-per-ngram 4`, `--dim 512` (all heads' rows side by side), `--kernel 4`, `--rows-per-head` (default:
the corpus's distinct n-grams of the largest order, at least 4,096 and at most `--max-rows-per-head 1M`),
`--eos` (the document separator; default the tokenizer config's `eos_token`), `--dtype f32|bf16`,
`--sample-bytes`, `--seed`, `--value-init` (default 0), `--replace`.

What `build` does:

1. Tokenizes the corpus with the container's own tokenizer and counts the distinct 2- and 3-grams, which size
   the table (each head's rows are the next prime after the size, as Qwen4's are).
2. Starts each row from the corpus: the mean of what follows the n-grams that hash to it (the next token's
   embedding through a fixed random projection, a head's slice of it), scaled to unit RMS. Rows no n-gram
   reaches are zero.
3. Starts the key projection random, the norms at a gain of one (under the model's norm offset), the conv at
   zero, and the **value projection at zero**: the embedding adds exact zeros, so the model's outputs are
   unchanged, bit for bit, until it is trained.
4. Writes the tensors as an object of kind `ngram_embedding` (`target.ngram_embedding`, its own segment,
   tensors named `{layer}.ple.*` as in a checkpoint) and the surface into the component's execution, with the
   SHA-256 of the `tokenizer.json` it hashed with.

The planner binds it on any plain-residual model (one stream) as it binds Qwen4's own (one key and gate per
stream). A container whose `tokenizer.json` no longer matches the hash is refused ("built for another
tokenizer"), because its rows are hashed from token ids. `remove` takes out the object, its segment and the
surface, leaving the graph and index as they were. A model whose checkpoint shipped with a table keeps it;
`build` refuses to add a second one, and a multi-stream model is refused (it takes the one its checkpoint
ships with).

Training is the ordinary `amql-cli train` with the n-gram tensors selected (`--train-only '\.ple\.'`, a
regular expression): the model is frozen and only the table, projections, norms and conv learn. The table is
read by rows, so its moments stay f32 under a compact `--optimizer-state`. The trainer's gradient for this
operator is the one Qwen4's tests check; on a plain residual it is checked again by central differences (21
probes across the seven tensors). As for Qwen4, the runtime refuses a `--patch` on a hashed table: bake the
run (`train export <run> --best --bake <dir>` or the default in-place bake).

Where it runs: the CPU runtime, the device engine (prompt chunks, single and batched steps, drafts with
rollback: the same per-sequence token and conv histories as Qwen4's), tensor-parallel inference and training
(the coordinator computes it), streamed and recomputed training. Not under a depth loop or block residual (the
visit path refuses it, as before).

## With the tokenizer generator

A table is keyed by token ids, so it belongs to one tokenizer. The tokenizer generator handles it both ways:

- `tokenizer generate <container> --data … --apply --ngram-embed` (or `tokenizer apply … --ngram-embed
  --data …`) builds a table over the new tokenizer, from the same data, once the tokenizer is in.
- `tokenizer apply` / `adapt` / `generate --apply` on a container that has a table re-hash it over `--data`
  rather than refusing: each n-gram of the new tokenizer takes the old table's row at the old token that ends
  at or before the same byte. What the rows learned follows the text through the change
  (docs/tokenizer-generator.md, "An n-gram embedding added to the model").

## Measured: Qwen3.5-0.8B on C#

C# from `containers/ngram/code` (2,875 files from public C# repositories), split by file: 2,745 to build and
train on (16.1 MB, 4.5M tokens), 128 held out (0.8 MB). Each table was built on layer 1 (2- and 3-grams, 8
heads, 512 wide), then trained with the model frozen: 1,200 steps of 8 × 512 tokens (one pass over the data),
AdamW at 1e-3, `--train-only '\.ple\.'`, on the 5090 (0.8 s a step, 4.9 GB in use). Held-out loss, in nats
per token (bits per byte):

| Table | Trained values | Held out, step 0 | 200 | 600 | 1,200 |
|---|---|---|---|---|---|
| full: 262,144+ rows a head (2.1M rows, 516 MiB) | 135M | 0.859 (0.346) | 0.761 | 0.722 | **0.701 (0.282)** |
| tiny: 4,096+ rows a head (33K rows) | 3.2M | 0.859 (0.346) | 0.782 | 0.749 | 0.733 (0.295) |

Step 0 is the model alone: a zero value projection leaves it exactly as it was. The full table lowers the
held-out loss by 18% (0.158 nats); the tiny one by 15% (0.126). Most of the gain needs few rows: the projections,
gate and conv working as a small adapter at layer 1 on C#. The table's own rows add 0.032 nats (4% of the loss)
over that, and the full run was still improving at the end.

Read with care: the held-out files come from the same repositories as the training files (split by file, not by
repository), which favours a large table's memory of repository-specific phrases; no control of the same size
in another form (a LoRA of 135M) was run; one seed; no generation or task score, only loss.

## Not done

- Qwen4's own table is not re-hashed by a tokenizer change (20.5B rows, from a trainer's corpus we do not
  have), and is still refused there.
- A table must fit in memory to be built, re-hashed or trained (2^31 values: 2M rows of 1,024 values, 32M of
  64). Qwen4-sized tables would need the build to stream rows to the segment.
- Rows that the corpus shares with other n-grams through the hash are shared for good: training one phrase
  moves the others in its rows. More heads per n-gram makes a phrase's set of rows rarer.
