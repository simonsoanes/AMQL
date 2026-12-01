# Bootstrapping an architecture AMQL has not seen

`amql-cli bootstrap` adds support for a model whose architecture this build has no entry for, on the
day it is released, from two things that exist that day: the checkpoint, and the Python that defines
it (Hugging Face transformers, or the checkpoint's own remote code).

AMQL already imports a model from what its checkpoint states: the config, the tensor names and the
tensor shapes ([property-driven model support](property-driven-models.md)). Three things a checkpoint
does not state are left over, and each used to need a line of code or of a table before a new family
would run:

- **Conventions.** Whether a norm multiplies by `w` or `1 + w`, whether embeddings are scaled by
  √hidden, which dimensions a rotary pair is made of. Only the code says.
- **Config keys and defaults.** A config written by transformers 5 holds only what differs from the
  configuration class's defaults, and a new family may spell a standard fact its own way.
- **Tensor names.** Which tensor is the query projection, which norm sits where.

Bootstrap reads those from the source and writes them down as an **architecture definition**, a small
JSON file that import applies. The definition only chooses among things the runtime already computes
(the generic operations, the judged roles, the conventions). An architecture that needs an operator
the runtime does not have is reported as such and not encoded.

```powershell
amql-server --model <a model that reads code well> --port 8080
amql-cli bootstrap <checkpoint-dir> --source <transformers>/src/transformers --encode containers/new-model
```

## What happens

1. **The source is found and read as text.** For the checkpoint's `model_type`, the files are
   `models/<type>/configuration_*.py` and `modeling_*.py` under `--source` (or the directory whose
   configuration class states that type), or the files the checkpoint's `auto_map` names in its own
   directory. Imports are followed only to other architectures' modelling files inside the same root.
   **No Python is run**, by this tool or by anything it calls: a small lexer in C#
   (`src/Amql.Hf/Bootstrap/PythonSource.cs`) finds classes, functions, parameters and literal values.
2. **It is cut down to the text model.** Starting from the causal language model class, only the classes
   and functions it reaches are kept, nearest first, up to `--max-source-chars`. A Gemma or Llama comes to
   about 360 lines of code, Qwen 3.5 to about 770.
3. **What needs no model is decided without one.** The configuration class's literal defaults fill
   the standard keys the config leaves out. If the checkpoint's tensors already read under names the
   importer knows, nothing is asked about them, and any layer tensor left with no role is reported.
   The modelling code is also compared, line for line, with that of every family this build already
   imports (see [a family under a new name](#a-family-under-a-new-name)).
4. **A model answers a closed questionnaire.** Up to four requests to an OpenAI-compatible endpoint,
   each with the source and one set of questions: the conventions, features with no operator here
   (learned absolute positions, a relative position bias, cross attention, no causal mask, layers
   applied more than once), which config key holds each standard fact, and which tensor plays each role.
5. **Each answer is checked, then the definition is written** beside the config as
   `amql-architecture.json`. `encode` picks it up from there (or takes `--architecture <file>`), and the
   container keeps a copy as `architecture.json`.
6. **With `--encode`, the result is tried.** The encoded model reads a short passage of plain English;
   a model put together rightly predicts it at a small fraction of chance (under 45% of ln(vocabulary)
   nats a token, and the next token first at least one time in five). One assembled wrongly does not.

## A family under a new name

Some of import goes by a family's name: the conventions table, and the judging of families with
structure of their own (a gated residual, packed experts in one known order). A release that is such a
family under a new `model_type` would reach none of it. So bootstrap replaces each architecture's own
name in its modelling code (`Qwen4Exp…` and `Qwen4…` both become `Arch…`) and counts the lines in common
with each family this build has an entry for.

- **The same code, line for line.** The definition says `"computed_as": "<family>"`, and nothing is
  asked of any model. Import then reads the checkpoint as that family wherever it goes by name, with
  that family's conventions. The config kept for export still says what the checkpoint is.
- **80% or more in common.** The lines each side has alone are put to the reader with one question: do
  they change what the forward pass computes? `different` must point at one of the differing lines.
  `same` is not taken on its own: the conventions are still read from the new source, and the kinship
  stands only if they come out as that family's. Llama's code is 92% Helium's, and what differs is which
  dimensions a rotary pair is made of.
- **Less.** The architecture is judged on its own.

## The source is untrusted

A model's Python comes from whoever published the model, and here it is put in front of a language
model. The design assumes it may be written to mislead that model.

| Risk | What stops it |
|---|---|
| The code runs | Nothing executes it. It is lexed as text by C# code that understands strings, comments, brackets and indentation, and nothing else. |
| Reading outside the model's files | Paths are resolved inside `--source` only; an import that leaves it is not followed. A file over 2 MB, or a thirteenth file, is not read. |
| Prose addressed to the reader | Comments and docstrings are removed before the model sees anything. A string literal with a space in it, or longer than 48 characters, is shown as `"…"`. What is left is code and short names. |
| The reader model is talked into acting | It is offered no tools, and a reply that is a tool call is refused. Its reply is held to a JSON schema (`response_format`), and checked again here whatever the server did. |
| The reader model is talked into saying something harmful | It cannot say anything that is used as text. Every answer is one of a listed set of values, a config key or tensor name **that the checkpoint really has** (the schema's choices are built from them), or the number of a source line, which is looked up here: the evidence stored is the line as the file has it, never the model's words. |
| A wrong answer | A convention that departs from the default is taken only with a line that shows it (for `1 + w`, a line with `1 +` and `weight`). A tensor given a role its shape cannot play is refused, with the reason, and the question is asked again (`--retries`). What survives is tested by running the model. |
| A hostile definition file | A definition is validated in full on every read: unknown members are errors, names are letters, digits, `_`, `.` and `-`, config keys and roles come from fixed lists, values are typed. It holds no path and no code. |

The worst a hostile source can then do is get a wrong convention past the evidence check, which gives a
model that fails the plain-English test.

## The definition

```json
{
  "schema": "amql.architecture/1",
  "model_type": "zorb",
  "config": {
    "keys": { "hidden_size": "d_model", "num_hidden_layers": "n_layer" },
    "defaults": { "rms_norm_eps": 1e-6 }
  },
  "tensors": {
    "stack": "transformer.h", "embedding": "transformer.wte", "final_norm": "transformer.ln_f",
    "roles": { "q": "mixer.query", "ffn_gate": "ff.act_branch", "attn_in_norm": "ln_a" }
  },
  "conventions": { "norm_weight_offset": 1, "embed_scale": "sqrt_hidden" },
  "evidence": {
    "conventions.norm_weight_offset": { "file": "models/zorb/modeling_zorb.py", "line": 17, "text": "return y * (1.0 + self.weight)" }
  },
  "source": { "entry": "ZorbForCausalLM", "files": [{ "path": "models/zorb/modeling_zorb.py", "sha256": "…" }], "read_by": "…" }
}
```

- `config.keys` maps a standard key to the key this config uses. `config.defaults` stands where the
  config states neither. A key the config already has is never changed, and the config kept for export
  is the checkpoint's own.
- `tensors` names the stack, the embedding, the final norm and the head (absent: tied), and gives roles
  to layer tensors. Import reads the checkpoint under the names it already knows; tensors the definition
  does not place keep their own.
- `conventions` is the vocabulary of `family-conventions.json`. Each fact applied is recorded in the
  surface's provenance as coming from `architecture.json`.
- `computed_as`, when present, names a family this build has an entry for; that family's conventions
  apply, under any the definition states itself.
- `unserved`, when present, lists what the source computes that this build has no operator for. A
  definition with any is refused by `encode`.
- `evidence` and `source` are for a person: where each fact was read, the files and their hashes, and
  which model read them.

A definition is a file to review and, if need be, correct by hand.

## Measuring the reader

How well bootstrap works depends on the model that reads the code. `--known` measures that without
importing anything: every family in this build's conventions table (and, with `--plain`, families that
follow the plain defaults) is read again from source, and the answers are compared with the table.

```powershell
amql-cli bootstrap --known --source <transformers>/src/transformers --plain benchmarks/bootstrap/plain-families.txt
```

Measured 2026-12-01 against transformers 5.24.1, the reader served by `amql-server` with default
settings: 21 families from the table and 10 plain ones, eight conventions each.

| Reader | Families with every convention right | Facts right | Time |
|---|---|---|---|
| Qwen 3.5 4B | 23 of 30 (one not read) | 233 of 240 | 75 s |
| Gemma 4 26B A4B (NVFP4) | 26 of 31 | 243 of 248 | 120 s |

- **Both readers miss the same three.** Gemma 4's score scale of 1 (answered as the default), EXAONE 4's
  full-attention layers that use no position encoding, and LFM3's zero-tail partial rotary. These are
  the subtle ones, stated in a line or two far from where attention is computed.
- **The 4B's other misses** are a rotary pairing on Helium and a value norm it reads into Phi-3. On one
  family (Cohere) it insisted three times that tied output weights were shared layers, each time citing
  a line that does not show it, so its answer was refused and the family not read.
- **No plain family was given a convention it does not have** by Gemma. It did answer `other` for the
  score scale of Gemma 2 and 3 (a config value under a square root), and took Gemma 3's `use_bidirectional_attention` option for
  attention without a causal mask. Both report a family as not served that this build does serve: the
  definition errs towards refusing.
- **A near-kin family was not mistaken for kin.** Asked about Llama against Helium (92% of the code in
  common), the 4B answered that the differences were harmless. The conventions it then read from Llama
  were not Helium's, so Llama was judged on its own. Gemma, asked about Phi-3 against GLM, answered
  `different` and cited the line.

So a reader of this size gets a new family right most of the time and wrong often enough that the
definition has to be tested and read. A stronger model behind the same endpoint is the first remedy.

### A real checkpoint, end to end

Qwen 3.5 0.8B from its released checkpoint, read by the 4B: three questions (13,000 prompt tokens each,
answered in about a second), one convention found (`norm_weight_offset = 1`, with its line), 335 tensors
encoded, and the encoded model reads the passage at 2.44 nats a token against 12.42 for chance, with the
next token first 40% of the time.

The same checkpoint encoded under definitions made wrong by hand:

| Definition | Nats a token | Next token first | Check |
|---|---|---|---|
| as read from the source | 2.44 | 40% | reads English |
| the norm convention replaced by an embedding scale | 60.31 | 0% | does not |
| a rotary pairing added that the model does not use | 2.50 | 40% | reads English |

The third row is the check's limit: on this model a wrong rotary pairing moves the score by 0.06 nats,
far inside the threshold. The right definition still scores better, so comparing a definition against
its neighbours, one convention changed at a time, would catch what the threshold does not. That is not
built.

Phi-3 mini's released checkpoint was read too (its fused `qkv_proj` tensors need no naming, GLM was
rejected as kin with a cited line, no convention found, which is right). Its plain-English check could
not run: this build does not serve that tokenizer's normaliser.

## Limits

- **Operators.** Bootstrap fills in names and conventions. It does not invent arithmetic: a new mixer,
  a new position scheme or a new router still needs runtime code once, and bootstrap's part is to say
  so by name instead of encoding a model that would compute something else.
- **The text decoder only.** Vision towers and drafters are imported by the existing paths, under the
  names those expect.
- **Export.** A model imported under renamed tensors exports to Hugging Face with the names it was read
  under, not the checkpoint's own.
- **The plain-English check is coarse.** It catches a model that is wrong, not one that is slightly
  wrong. Where transformers itself can be run, comparing logits is the stronger test, and the zoo's
  round trip (`BootstrapTests`) is that test for the mechanism.
- **Conventions outside the table.** A convention none of the listed values describes is answered
  `other` and reported as not served. The list is the conventions this build has met so far.
