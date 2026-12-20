# Tokenizer generator

Status: design, being built (2026-12-20). This file is the contract between the three pieces of the build
(generator, embedding re-map, Studio). When a piece is built, its section is rewritten as documentation of
what exists, with what was measured.

## What it is for

`create-model` makes an empty container with random weights and no tokenizer. Before it can be trained it
needs one. `amql-cli tokenizer` builds a tokenizer from the training data, at any size from the smallest
possible (bytes and special tokens) up to tokens that span several words, and can find the size by itself.

Unlike the usual practice, the tokenizer is not fixed once training starts. A tokenizer made here can be
grown, shrunk or edited after the model has been trained; the embedding (and output head) is re-calculated
to match, and the part of the model that the change touched is re-trained.

Nothing here is specific to a model family. The model is read from the container's system graph.

## The tokenizer that is produced

A standard Hugging Face `tokenizer.json` of the byte-level BPE kind that `HfTokenizer` already reads and
every other tool reads too: NFC normaliser, `Sequence(Split(regex, Isolated), ByteLevel)` pre-tokenizer, BPE
model with ordered merges, ByteLevel decoder, `added_tokens`. No new runtime format. Everything the generator
can do is expressed as (a) which merges exist, in which order, and (b) the split regex. A file made by the
generator must round-trip through `HfTokenizer` (encode then decode gives the text back, for any bytes).

Beside it: `tokenizer_spec.json` (the settings below, and the provenance: corpus hash, counts, the curve),
`tokenizer_config.json` (special token names; a ChatML `chat_template` unless `--no-chat-template`),
`generation_config.json` (`eos_token_id`, `pad_token_id`).

### Id layout (stable under growth)

| Ids | What |
|---|---|
| `0 … S-1` | special tokens, then reserved slots `<\|reserved_N\|>` (default 16 slots) |
| `S … S+255` | the 256 bytes |
| `S+256 …` | merges, in the order they were made |

Special tokens are in the BPE vocabulary and in `added_tokens` (as many published files do). With this
layout growing appends ids, shrinking truncates them, and adding a special token uses a reserved slot: no
existing id ever moves. That is what makes in-life adjustment cheap.

Default special tokens (modern norm): `<|endoftext|>` (eos and pad), `<|im_start|>`, `<|im_end|>`,
`<think>`, `</think>`, `<tool_call>`, `</tool_call>`; `--special` adds, `--no-default-specials` removes.
User tokens (`--token "text"`, not special, always kept whole) take reserved slots too.

### Levels

The ladder from most flexible to most efficient. A level is a rule on which merges are allowed:

| Level | Name | A merge is allowed when the new token … |
|---|---|---|
| 0 | `bytes` | never (256 bytes + specials: the minimum tokenizer) |
| 1 | `characters` | lies inside one Unicode scalar's UTF-8 bytes (bytes join into characters seen in the data) |
| 2 | `subwords` | lies inside one piece of the split, and is at most `max_token_bytes` long |
| 3 | `words` | as 2, with the length limit lifted to `max_word_bytes` |
| 4 | `phrases` | spans at most `max_words` pieces of the *soft* split, never crossing a hard splitter |

Levels 0 to 3 write the configured split regex. Level 4 writes a split regex that breaks only at hard
splitters, so standard BPE encoding reaches the cross-word merges; the trainer counts pairs the same way the
encoder will apply them, so training and encoding agree (tested: the trainer's token count for the corpus
equals `HfTokenizer`'s). `HfTokenizer` must encode a long piece in O(n log n) (it has a queue-based run
encoder for the space-marked family; the byte-level path uses it for pieces above a small length).

### Settings (`tokenizer_spec.json`, every one a CLI option)

| Setting | Default | Meaning |
|---|---|---|
| `level` | `words` | highest level allowed (`--level bytes\|characters\|subwords\|words\|phrases`) |
| `vocab` | `auto` | target size, or `auto` for the sweet spot |
| `min_vocab`, `max_vocab` | 256+S, 262144 | bounds for `auto` and for live adjustment |
| `split` | `modern` | soft split: `modern` (contractions, letter runs, digit groups, punctuation, whitespace runs with a leading space joined to the word), `whitespace`, `none`, or `regex:<pattern>` |
| `digit_group` | 3 | longest run of digits in one piece (`modern` split) |
| `splitters` | none | extra characters that always stand alone as a piece (`--splitter ";" --splitter "::"`) |
| `hard_splitters` | `\n` | characters no token may cross, at any level |
| `max_token_bytes` | 16 | level 2 limit |
| `max_word_bytes` | 32 | level 3 limit |
| `max_words` | 3 | level 4 limit (pieces of the soft split) |
| `min_count` | 2 | a merge needs this many occurrences |
| `support` | 0 | `auto` only: a token must occur this many times to count as learnable (0 = derived, see below) |
| `stages` | none | a schedule: a list of `{level, until_vocab, max_token_bytes…}` run in order, for variable splits (`--stage characters --stage subwords:8000:8 --stage words:32000 --stage phrases:auto`) |
| `normalizer` | `nfc` | or `none` (binary data) |
| `reserved` | 16 | reserved slots |

## The sweet spot

Every merge is an exact, incremental measurement on the corpus: a merge of a pair that occurs `c` times
removes `c` tokens. So after each merge the generator knows, without tokenizing again:

- `V`: vocabulary size; `N(V)`: tokens in the corpus; `B`: bytes in the corpus; `B/N`: bytes per token.
- Model size: `P(V) = P_body + V·h·e`, where `h` is the hidden size, `e` is 1 for a tied head and 2 for an
  untied one, and `P_body` is every other weight (from the container's graph; from `--hidden`, `--body-params`,
  `--untied` when there is no container).
- Work to read or write one byte of text: `C(V) = (N(V)/B) · (A_body + V·h)`. `A_body` is the weights a token
  passes through in the body (`P_body`, or the active share for routed experts); `V·h` is the output head,
  paid for every token whether tied or not. Fewer tokens per byte lowers the first factor; a larger head
  raises the second. `C` has a minimum, and it depends only on the corpus and the model: that is the sweet
  spot of compute.
- Learnability: with `T` the number of tokens the model will be trained on (`--train-tokens`, default the
  corpus itself times `--epochs`, default 1), a token occurring fewer than `support` times in training cannot
  be learned. Derived default: `support = 100`. `V_learn` is the largest `V` at which the merge just made
  still has `count · T/N ≥ support`.
- Size limit: `embedding_share = V·h·e / P(V)`; `--max-embedding-share` (default 0.30) gives `V_share`.

`auto` stops at `V* = min(argmin C, V_learn, V_share, max_vocab)` and says which of them bound it. It runs
past the minimum of `C` by `--patience` merges (default 2% of V, at least 256) to be sure it is the minimum,
then truncates the merges back to `V*`. Truncation is exact because merges are ordered.

Also reported, not optimised: context reach (`context_length · B/N` bytes), unigram entropy in bits per byte,
the share of the corpus covered by whole-word tokens, the longest token, and the f32 AdamW training memory
(`16 · trained parameters` bytes, as in [training.md](training.md)).

## The run folder: log and control

Generation is a run in a folder, as training is, so Studio follows it from files and a run started in a
terminal can be followed and steered from Studio.

```
<run>/tokenizer_spec.json      settings as started (and as last adjusted)
<run>/tokenizer.log.jsonl      one JSON object a line, appended
<run>/control.json             written by the user or Studio, read by the run
<run>/state/merges.bin         merges so far (enough to resume: the corpus is re-read and the merges replayed)
<run>/tokenizer.json …         the result, written at the end and at every `snapshot`
```

### `tokenizer.log.jsonl` events

Every event has `"event"` and `"time"` (ISO 8601 UTC).

| Event | Fields |
|---|---|
| `start` | `spec`, `corpus` `{files, bytes, pieces, distinct_pieces, hash}`, `model` `{container, hidden, tied, body_params, active_body_params, context_length}` or null, `resumed_from` |
| `stage` | `index`, `level`, `until_vocab`, limits |
| `point` | `vocab`, `merges`, `tokens`, `bytes_per_token`, `cost` (C), `cost_relative` (C / C at bytes), `params`, `embedding_params`, `embedding_share`, `model_bytes`, `train_bytes`, `last_count`, `support_ok`, `entropy_bits_per_byte`, `word_coverage`, `longest_token_bytes`, `newest` (up to 8 of the latest tokens as text), `merges_per_second`, `eta_seconds` (null in `auto`), `best` `{vocab, cost, bound_by}` |
| `control` | `applied` (the fields taken), `refused` (field → reason), `truncated_to` when the change rolled merges back |
| `paused` / `resumed` | `vocab` |
| `sweet_spot` | `vocab`, `bound_by` (`cost`\|`support`\|`share`\|`max_vocab`), `cost`, `bytes_per_token`, `params` |
| `snapshot` | `vocab`, `path` |
| `done` | `vocab`, `tokens`, `bytes_per_token`, `params`, `embedding_share`, `seconds`, `files` written, `stopped_because` (`target`\|`sweet_spot`\|`exhausted`\|`stopped`) |
| `error` | `message` |

A `point` is written every `--report-every` merges (default 250) and at least every 2 seconds, and always
after a control change. With `--progress` the CLI protocol's phase/advance lines are emitted too.

### `control.json`

Read between merges when its timestamp changes (at most 4 times a second), applied, and answered with a
`control` event. A field left out changes nothing. `"seq"` (a number the writer increases) is echoed in the
event so the writer knows which request was answered.

| Field | Effect |
|---|---|
| `pause` | `true` holds after the current merge; `false` continues |
| `stop` | `"here"`: finish now at the current size. `"best"`: finish at the best size so far |
| `vocab` | new target (a number or `"auto"`). A number below the current size truncates the merges to it |
| `rollback` | truncate to this size and continue from there under the current settings |
| `level`, `max_token_bytes`, `max_word_bytes`, `max_words`, `min_count`, `max_vocab` | apply to merges from here on (lowering a limit does not remove tokens already made; `rollback` does) |
| `support`, `max_embedding_share`, `train_tokens`, `patience` | re-evaluate the sweet spot over the whole curve so far |
| `ban` | list of token texts: removed if present (with every merge built on them), and never made |
| `pin` | list of texts: made into tokens now by forcing the merges that build them, whatever the counts |
| `snapshot` | `true`: write `tokenizer.json` for the current size now and carry on |

Changing the split, the splitters, the normaliser or the special tokens needs the corpus to be read again:
refused by `control.json` with that reason; start again or use `tokenizer adapt`.

## Commands

```
amql-cli tokenizer generate [<container>] --data <file> [--data …] --out <run-or-dir> [settings] [--resume]
amql-cli tokenizer estimate [<container>] --data <file> [settings]        the curve only, no files (JSON with --json)
amql-cli tokenizer status <run>                                           last point, state
amql-cli tokenizer inspect <dir-or-container> [--data <file>] [--top n]   sizes, levels, longest tokens, counts on data
amql-cli tokenizer apply <container> --tokenizer <dir> [--out <container> | --in-place] [--fresh] [--init mean|…]
amql-cli tokenizer adapt <container> --data <file> --out-run <run> [settings | --grow n | --shrink n | --vocab auto] [--out <container> | --in-place]
amql-cli tokenizer diff <old-dir> <new-dir> [--data <file>]               what would change, no writes
amql-cli create-model … --tokenizer <dir>                                 vocabulary size and tokenizer files from <dir>
```

`--data` takes what `train` takes (plain text, JSONL of `{"text"}` or `{"prompt","completion"}`; both fields
count). `generate` with a container reads the model for the estimates and, at the end, runs `apply --fresh
--in-place` on it when `--apply` is given (the pre-training flow in one command). `--sample-bytes n` reads
at most `n` bytes spread across the files for a quick estimate.

The pre-training flow:

```powershell
amql-cli create-model --out containers/new --hidden 512 --layers 8
amql-cli tokenizer generate containers/new --data corpus.txt --out runs/new-tok --apply
amql-cli train containers/new --data corpus.txt --out runs/new-pre --epochs 1
```

## Changing the tokenizer of a trained model

`tokenizer apply` puts a tokenizer into a container and re-calculates everything indexed by token id.
`tokenizer adapt` is `generate` starting from the container's own tokenizer (its merges are the first
merges; `--grow`, `--shrink`, a new `--vocab`, `--level`, `ban`/`pin`, new data) followed by `apply`.

### The re-map

Tokens are matched by their bytes, not their ids (specials by their text).

| Token in the new tokenizer | Its embedding row (and head row, when the head is untied) |
|---|---|
| same bytes as an old token | copied |
| new | `--init mean` (default): the mean of the rows of the old tokenizer's encoding of its bytes. `first` / `last`: that constituent's row. `random`: as `create-model` initialises |
| old token with no counterpart | dropped (reported; with `--keep-removed` appended as unreachable ids instead) |

With `--fresh` (an untrained model, or a tokenizer of another kind) nothing is matched: the embedding and
head are re-initialised at the new size, as `create-model` would.

What is rewritten: the embedding tensor, the untied head tensor (and its bias, if any), the head's
`VocabSize` in `system_graph.json`, the representation entries and hashes in `index.json`, `vocab_size` in a
kept `config.json`, `generation_config.json` ids (by token text), the tokenizer files. Other segments are not
rewritten (`--out` links or copies them). `--in-place` keeps the replaced tensors and files in
`<container>/tokenizer-undo/<time>/` and `tokenizer apply --restore` puts them back.

Refused, by name, before anything is written: an embedding or head stored in a format that cannot be written
row by row at f32 or BF16 precision (NVFP4 and the like: widen first); a hashed n-gram embedding, a drafter
or an MTP head that indexes the same vocabulary (unless `--drop-dependents` detaches what can be detached);
a component other than the primary text one sharing the embedding; a container a server has open. Left
stale and named in the report: `kv-cache/`, GPU-format copies built beside the container, adapters (Entail,
LoRA, dynamic) that were made for the old ids.

The report (`tokenizer-change.json` in the container, and printed): old and new sizes; ids kept, new,
dropped, moved; with `--data`, tokens per byte before and after and the share of the data's tokens that are
new tokens (`affected`); the list of new ids; and the recommended re-training below.

### Re-training what changed

| `affected` | Recommended | Command |
|---|---|---|
| any | stage 1, new rows only: the new tokens' embedding (and head) rows learn, every other weight is fixed | `train <c> --data … --train-rows new` |
| above 5% | stage 2: the whole embedding and head | `train <c> --data … --train-only embedding --train-only output_head` |
| above 25%, or a change of level or split | stage 3: every weight, low learning rate | `train <c> --data …` |

`train --train-rows new` reads `tokenizer-change.json`, trains only the embedding (and untied head) and
masks the update to the listed rows: the gradient of the other rows is zeroed before the optimiser step and
weight decay is not applied to them, so they are bit-identical after the run (tested). `--train-rows
<file>` takes any list of ids. It is refused across nodes (`--tp`) until that is built.

`tokenizer adapt … --retrain <stage>` runs the recommended stages after `apply` (`auto`, `1`, `2`, `3`,
`none`; default `none`: it prints the commands).

`train` records the tokenizer's hash in `run.json`; a resume after the tokenizer changed is refused (the
data would tokenize differently and the checkpoint's rows no longer match).

Loss before and after is compared in **bits per byte** (`loss · tokens / bytes / ln 2`), the only measure
comparable across tokenizers. `train` prints it beside the loss when it knows the byte count, and writes
`bits_per_byte` into `eval` log lines.

## AMQL Studio: the Tokenizer page

A page of its own in the rail (after Train), with the same page in the text UI. Two modes, chosen at the top:

- **New tokenizer** (pre-training): model (optional; a `create-model` container, with **New empty model…**
  opening that form), data files (the Train page's list control), run name.
- **Adjust a trained model's tokenizer** (in-life): model, data, and what to change (grow by, shrink by, to
  a size, find the sweet spot, change level; tokens to add or remove).

**Settings** up front: level (a five-step selector from Bytes to Phrases with a line saying what each
allows), size (Find the sweet spot / a number), split (Modern, Whitespace, None, Custom regex), extra
splitters, special and user tokens. Under **Advanced**: every other setting above, stages (a small table),
and the command line the page will run.

**Estimate** runs `tokenizer estimate --sample-bytes` and draws the curve before anything is started.

**While it runs** (read from `tokenizer.log.jsonl`, like the Train page reads `train.log.jsonl`):

- Tiles: vocabulary size, bytes per token, tokens in the data, estimated model size (parameters and bytes,
  with the embedding's share), relative compute per byte, training memory, context reach.
- A chart over vocabulary size: bytes per token, compute per byte (with its minimum marked), embedding share;
  vertical markers for the three bounds (`cost`, `support`, `share`) and the current best. Hover reads a point.
- The newest tokens as they are made, and the longest.
- **Live adjustments** (each writes `control.json` and shows the run's `control` answer, including a
  refusal's reason): a target-size slider with Auto, the level, the three length limits, support and
  embedding-share limits, Pause / Continue, **Stop here**, **Stop at the best so far**, **Roll back to…**
  (click a point on the chart), **Ban token** / **Pin token**, **Snapshot**.

**When it finishes**: for a new tokenizer, **Put it in the model** (`apply --fresh`) and **Start
pre-training…** (opens the Train page with the model and data filled in). For an adjustment: the change
report (kept / new / dropped, tokens per byte before and after, affected share), the recommended
re-training with a button per stage that starts it on the Train page, and **Undo** (`apply --restore`).

**Runs** lists tokenizer runs in the runs folder with their state, as the Train page does. `tokenizer …`
commands are also forms on the Tools page.

## Testing

No test needs a GPU or a real model; containers are tiny `create-model` ones on the CPU backend.

- Generator: each level's rule; the layout; determinism (same data and settings, same file); the trainer's
  token count equals `HfTokenizer`'s on the corpus at every level, phrases included; round trip of arbitrary
  bytes; truncation equals a run stopped at that size; resume equals an unbroken run; every `control.json`
  field; the sweet spot against a brute-force evaluation of `C` on a small corpus; splitters and stages.
- Re-map: kept rows identical, new rows equal the stated initialisation, graph/index/config consistent and
  the container opens and runs; logits for text that uses no new token are unchanged after a grow; `--restore`;
  each refusal; `create-model --tokenizer`.
- Training: `--train-rows` leaves other rows and weights bit-identical; the masked gradient against central
  differences; the tokenizer-hash refusal on resume; bits per byte.
- End to end (CPU, seconds): create, generate, apply, train, adapt (grow), stage 1, loss in bits per byte
  not worse than before the grow after stage 1.
- Studio: the command lines the page builds, the log reader, the control writer and its answers, the
  recommendations, against a real `amql-cli tokenizer` run on a small file. The window itself is not exercised.
