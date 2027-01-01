# Tokenizer generator

Status (2026-12-20): the generator is built: `amql-cli tokenizer generate | estimate | status | inspect`
and the library in `src/Amql.Hf/TokenizerBuild/`, with numbers measured on this repository's `docs/` folder.
The embedding re-map (`tokenizer apply | adapt | diff`, `generate --apply`, `create-model --tokenizer`, the
library `Amql.Merge.TokenizerRemap`) and the `train` changes (`--train-rows`, the tokenizer's hash, bits per
byte) are built and tested on tiny `create-model` containers on the CPU; "Changing the tokenizer of a trained
model" says what is not verified. The Studio page is still design.

## What it is for

`create-model` makes an empty container with random weights and no tokenizer. Before it can be trained it
needs one. `amql-cli tokenizer` builds a tokenizer from the training data, at any size from the smallest
possible (bytes and system tokens) up to tokens that span several words, and can find the size by itself.
`train --new` does all of it in one command — the model from a spec, the tokenizer generated from the same
data, then the training (docs/training.md, "From scratch"); running `tokenizer generate` on its own is for
when you want to choose the settings first.

Unlike the usual practice, the tokenizer is not meant to be fixed once training starts: a tokenizer made
here can be grown, shrunk or edited later, with the embedding re-calculated to match (the re-map, not built
yet).

Nothing here is specific to a model family. The model is read from the container's system graph.

## The tokenizer that is produced

A standard Hugging Face `tokenizer.json` of the byte-level BPE kind: a normaliser (NFC, or an empty
`Sequence` for none), a `Sequence` pre-tokenizer of `Split` stages followed by `ByteLevel`, a BPE model with
ordered merges, a ByteLevel decoder, `added_tokens`. No new runtime format. Everything the generator does is
expressed as which merges exist, in which order, and the split patterns.

Beside it: `tokenizer_spec.json` (the settings, and the provenance: corpus counts and hash, tokens, bytes,
the curve of `[vocab, tokens]` points, `segments_from` for a staged phrases run), `tokenizer_config.json`
(token names derived from the system tokens, below; `added_tokens_decoder`; a `chat_template` made from the
system tokens unless `--no-chat-template`) and `generation_config.json` (`eos_token_id`, `pad_token_id`). The
four files are written to temporary names and moved into place.

`HfTokenizer` reads the files and was extended for them, without changing how existing files encode
(`TokenizerTests` and `SpaceMarkedTokenizerTests` pass, including the Qwen3.5 golden parity):

- A `Sequence` of several `Split`s is applied in order, each to the pieces the one before made, keeping the
  text between matches (HF's `Isolated` behaviour).
- An empty `Sequence` normaliser means no normalisation. An absent normaliser is still NFC, as before.
- A piece longer than 48 bytes is merged with the queue-based encoder (O(n log n)); shorter ones with the
  existing loop.
- `PreTokenize(text, list)` exposes the pipeline before BPE, so the generator counts exactly the pieces the
  encoder makes; `FromTokenizerJson(bytes)` loads from memory.

Encode then decode gives the text back (tested on random text of one- to four-byte characters, control
characters and combining marks; under NFC the text comes back in NFC).

### Id layout (stable under growth)

| Ids | What |
|---|---|
| `0 … S-1` | system tokens, then user tokens, then reserved slots `<\|reserved_N\|>` |
| `S … S+255` | the 256 bytes |
| `S+256 …` | merges, in the order they were made |

The added-token block is `system tokens + max(reserved, user tokens)` long: user tokens take reserved slots,
and the rest stay as `<|reserved_N|>`. With the defaults (14 system tokens, 16 reserved) `S` is 30 and the
base vocabulary is 286. System tokens, user tokens and reserved slots are in the BPE vocabulary and in
`added_tokens`. Growing appends ids, truncating removes the tail, and no id moves. User tokens
(`--token "text"`) are not special and are always kept whole. A one-byte token, an empty one, or a text given
twice (among system and user tokens) is refused.

### System tokens

A system token is one token, written exactly as given, at every level, including a tokenizer that is
otherwise bytes or characters. It is carved out of the text before any split, never merged with anything,
and nothing merges across it. An occurrence in the corpus counts as one token (not as its bytes) in every
count and estimate. System tokens take the first ids, in the order given.

In the spec, `system_tokens` is a list of `{"purpose": "<name>" | null, "text": "<literal>", "special": true}`.
The purpose says what the token is for in the chat template and the generation config; null is a custom
token with no role. A purpose or a text given twice is refused by name, and `end_of_text` must be present.
The purposes, groups and default texts are in `Amql.Hf.TokenizerBuild.SystemTokens` (`Purposes`, `Groups`,
`DefaultGroups`, `Defaults()`), which Studio lists rather than repeating them.

| Group | On by default | Purpose | Default text |
|---|---|---|---|
| `core` | always | `end_of_text` | `<\|endoftext\|>` (also pad, unless `pad` is given) |
| | no | `pad` | `<\|pad\|>` (only when given: `--system-token pad=<\|pad\|>`) |
| `chat` | yes | `turn_start`, `turn_end` | `<\|im_start\|>`, `<\|im_end\|>` |
| | | `role_system`, `role_developer`, `role_user`, `role_assistant`, `role_tool` | `<\|system\|>`, `<\|developer\|>`, `<\|user\|>`, `<\|assistant\|>`, `<\|tool\|>` |
| `thinking` | yes | `think_start`, `think_end` | `<think>`, `</think>` |
| `tools` | yes | `tool_call_start`, `tool_call_end`, `tool_response_start`, `tool_response_end` | `<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>` |
| `vision` | no | `image_start`, `image`, `image_end` | `<\|image_start\|>`, `<\|image\|>`, `<\|image_end\|>` |
| `audio` | no | `audio_start`, `audio`, `audio_end` | `<\|audio_start\|>`, `<\|audio\|>`, `<\|audio_end\|>` |

How the defaults line up with what AMQL does today (checked in `src/Amql.Cli/ChatTemplate.cs`,
`ChatDialect.cs`, `CallShape.cs` and `src/Amql.Server/ReplyParser.cs`):

- Thinking: the server's reply parser reads reasoning between the literal `<think>` and `</think>`, so those
  are the defaults. Another text renders, but the server would not split the reasoning off.
- Tool calls and results: the server learns how a template writes calls and results by rendering probes
  (`ChatDialect`, `CallShape`), so the texts are free; the defaults are the common ones. The generated
  template passes that probe (tested: tools, calls and results are found, reasoning is marked by `<think>`).
- Roles: `ChatTemplate.Apply` accepts `system`, `user`, `assistant` and `tool`; the server maps `developer`
  to `system` before the template. The template does write a `developer` turn when given one (in training
  data rendered by the template), so the role has a token by default.
- Images and audio: the runtime places embeddings by token id (`image_token_id`, `boi_token_id`,
  `eoi_token_id`, `audio_token_id` in the model config), not by text, so the texts are free. They are off by
  default because an empty model has no tower; a reserved slot takes them later without moving an id.
  Without them the template renders no image or audio part, so a probe finds no image support.

Options (`generate`, `estimate`): `--system-token <purpose>=<text>` sets a purpose's text (a known purpose
not in the list goes in at its place in the table's order); `--system-token <text>` (no known purpose before
`=`) adds a custom one at the end. `--no-system-token <purpose>` removes one. `--system-token-group <name>` and
`--no-system-token-group <name>` turn a group on or off (`core` cannot be off). `--no-default-system-tokens`
leaves only `core`. `--system-tokens <file.json>` replaces the defaults with a list in the spec's form (a
list, or an object with `system_tokens`); the group options do not combine with it. Texts take the escapes
`\n`, `\t`, `\r`, `\\`, `\uXXXX`. `tokenizer inspect` lists the system tokens with purpose, text and id.

What is derived from the purposes, not from fixed texts:

- `generation_config.json`: `eos_token_id` is `end_of_text` and `turn_end` (when present);
  `pad_token_id` is `pad`, or `end_of_text`.
- `tokenizer_config.json`: `eos_token` is `turn_end` when there is a chat template, else `end_of_text`;
  `pad_token` as above; `bos_token` null; `additional_special_tokens` is every other special system token.
- `chat_template` (written when `turn_start` and `turn_end` exist, unless `--no-chat-template`): a turn is
  `turn_start`, the role's token (or the role's name as text when that role has no token), a newline, the
  content, `turn_end` and a newline. Tools are listed in the first system turn with an instruction to
  write calls as `{"name": …, "arguments": …}` JSON between the tool-call tokens. An assistant turn writes
  its reasoning between the thinking tokens, then the content, then its calls. A `tool` message is a turn of
  the tool role with the result between the tool-response tokens. Image and audio parts are written as
  start, placeholder, end. The generation prompt opens the assistant turn and then, with thinking tokens,
  opens reasoning (`<think>\n`), or with `enable_thinking` false writes an empty block
  (`<think>\n\n</think>\n\n`), as the Qwen-style templates the server already reads do.

The template renders with the repository's Jinja engine (tested with a system, developer, user, assistant
with reasoning, tool call and tool response conversation; each system token is one id at `bytes` and at
`words`).

### Levels

A level is a rule on which merges are allowed. All five are built.

| Level | Name | A merge is allowed when the new token … |
|---|---|---|
| 0 | `bytes` | never (256 bytes + system tokens: the minimum tokenizer) |
| 1 | `characters` | lies inside one Unicode scalar's UTF-8 bytes |
| 2 | `subwords` | lies inside one piece of the split, and is at most `max_token_bytes` long |
| 3 | `words` | as 2, with the limit `max_word_bytes` |
| 4 | `phrases` | spans at most `max_words` pieces of the soft split, each at most `max_word_bytes`, never crossing a hard splitter or an added token |

Levels 0 to 3 train over the distinct pieces of the split. Level 4 trains over the distinct runs of text
between hard splitters ("segments") and writes a pre-tokenizer that splits only at hard splitters, so the
standard encoder reaches the cross-word merges. A merge is applied left to right in every unit, which is
what rank-ordered BPE encoding does, so the trainer's token count for the corpus equals `HfTokenizer`'s at
every level and at every truncated size (tested).

Phrases cost memory. Units are held as one `int` per token, plus where-lists from each pair to the units it
occurs in, plus the pair-count table. Segments are whole lines, so there are far more distinct units and far
more bytes in them than with pieces. On an 11.5 MB corpus of C# source (this repository's `src/`): `words`
peaked at 135 MB of working set, `phrases` at 426 MB. For a large corpus use `--sample-bytes`, or a stage
schedule that reaches phrases late (the segments are only built when the phrases stage starts; the merges
made so far are replayed onto them).

### Splitting

The pre-tokenizer written is up to three `Split` stages, in this order:

1. Hard splitters: `(?:H1|H2…)+`, so a run of hard splitters (`\n\n\n`) is one piece. Default `\n`.
2. Extra splitters (`--splitter`): every occurrence is a piece of its own.
3. The soft split: `modern` (contractions, a letter run with one leading non-letter, digit groups of at most
   `digit_group`, punctuation runs, whitespace runs with the last space joined to the next word),
   `whitespace` (` ?\S+|\s+(?!\S)|\s+`), `none`, or `regex:<pattern>`.

At the phrases level only stage 1 is written. With no stage at all the pattern is `[\s\S]+`.

### Settings (`tokenizer_spec.json`, every one a CLI option)

| Setting | Default | Meaning |
|---|---|---|
| `level` | `words` | highest level allowed (`--level bytes\|characters\|subwords\|words\|phrases`) |
| `vocab` | `auto` | target size, or `auto` for the sweet spot |
| `min_vocab`, `max_vocab` | base vocabulary, 262144 | bounds for `auto` and for live adjustment |
| `split` | `modern` | soft split: `modern`, `whitespace`, `none`, `regex:<pattern>` |
| `digit_group` | 3 | longest run of digits in one piece (`modern` split) |
| `splitters` | none | text that always stands alone as a piece (`--splitter ";" --splitter "::"`) |
| `hard_splitters` | `\n` | text no token may cross, at any level (`--no-hard-splitters` for none) |
| `max_token_bytes` | 16 | level 2 limit |
| `max_word_bytes` | 32 | level 3 limit, and each piece's limit at level 4 |
| `max_words` | 3 | level 4 limit (pieces of the soft split) |
| `min_count` | 2 | a merge needs this many occurrences |
| `stages` | none | a schedule run in order: `--stage level[:until[:limit]]`, e.g. `--stage characters --stage subwords:8000:8 --stage words:32000 --stage phrases:auto`. `until` is a size or `auto`; `limit` is the level's length limit (`max_words` for phrases). The last stage runs to `vocab`. |
| `normalizer` | `nfc` | or `none` (binary data) |
| `reserved` | 16 | reserved slots |
| `system_tokens` | `core`, `chat`, `thinking`, `tools` groups | see System tokens |
| `tokens`, `chat_template` | none, true | user tokens; whether to write the chat template |
| `ban` | none | token texts never made |
| `support`, `max_embedding_share`, `train_tokens`, `epochs`, `patience` | 0 (= 100), 0.30, corpus, 1, max(256, 2% of V) | the sweet spot, below |
| `report_every` | 250 | merges between `point` events |
| `data`, `sample_bytes` | | the corpus, recorded for `--resume` |

Training is deterministic: pairs are taken by count, ties by the lower left id, then the lower right id.
The same data and settings give a byte-identical `tokenizer.json` (tested). A merge whose bytes equal an
existing token's is skipped.

### The corpus

`--data` takes plain text, JSONL (`.jsonl` or `.json`: `{"text"}`, or `{"prompt","completion"}` with
both fields counted) and Parquet (rows read as JSONL lines), several files in order. A file may be a
Hugging Face dataset (`hf://datasets/owner/name…`). It is streamed from the Hub, never saved, and its files
are recorded pinned to their commit ([hf-datasets.md](hf-datasets.md)). Plain text is read in chunks of about 1 MiB, each cut just
after a run of hard splitters (so no hard splitter run is split); a chunk with no hard splitter is cut at
8 MiB, which can split a piece there. `--sample-bytes n` reads at most `n` bytes as 64 KiB windows spread
evenly through each file, each starting after a line break. For a Parquet file it reads every kth row
group, k being the file's size over its share. For a gzipped file it reads the start, up to the share. The corpus hash is the first 16 hex digits of a
SHA-256 over the documents read; `--resume` refuses a changed corpus unless `--force`.

Added tokens (system tokens, user tokens, reserved slots) found in the text are carved out first, never merged
into, and counted as one token each.

## The sweet spot

Every merge is an exact, incremental measurement on the corpus: a merge applied `c` times removes `c`
tokens. After each merge the generator knows, without tokenizing again:

- `V`: vocabulary size; `N(V)`: tokens in the corpus; `B`: bytes in the corpus; `B/N`: bytes per token.
- Model size: `P(V) = P_body + V·h·e`, `h` the hidden size, `e` 1 for a tied head and 2 for an untied one.
  From a container, `P_body` is the parameter count of every object of the primary text component except
  the embedding and output head, from the segment headers (no weights are read). Without a container:
  `--hidden` with `--body-params`, or `--layers` (then `P_body = 12·layers·hidden²`), and `--untied`.
- Work per byte of text: `C(V) = (N(V)/B) · (A_body + V·h)`. `A_body` is the weights one token passes
  through: `P_body`, or for routed experts the body with only the active experts' share counted.
- Learnability: `T` = `--train-tokens`, or the corpus's tokens × `--epochs`. The merge just made is
  learnable when `count · T/N ≥ support` (`--support`, default 100). `V_learn` is the size before the first
  merge that fails.
- Size limit: `embedding_share = V·h·e / P(V)`; `--max-embedding-share` (default 0.30) gives `V_share`.

`auto` stops at `V* = min(argmin C, V_learn, V_share, max_vocab)` and reports which bound it (`cost`,
`support`, `share`, `max_vocab`; a tie goes to the later of these). It runs past the minimum of `C` by
`--patience` merges, or stops at the bound when the minimum is not before it, then truncates the merges back
to `V*`. Truncation is exact because merges are ordered (tested: a truncated tokenizer is byte-identical to
a run stopped at that size). If the data runs out of merges first, it stops there (`exhausted`) and still
reports the best size seen.

Also reported in every `point`, not optimised: context reach (`context_length · B/N` bytes), unigram
entropy in bits per byte, the share of the corpus's bytes in pieces that are a single token
(`word_coverage`; null at the phrases level), the longest token, model bytes (`P · bytes per parameter`) and
f32 AdamW training memory (`16 · P`).

### Measured: `docs/`

67 Markdown files, 1,613,355 bytes, 411,669 pieces of the modern split, 20,401 distinct, 74 system-token
occurrences. Default system tokens, so the base vocabulary is 286. The model is a `create-model` container:
hidden 512, 8 layers, 8 heads, 2 KV heads, head dim 64, intermediate 1536, tied; `P_body` read from its graph
is 24,125,952. Times are for the merging on this machine (the whole command adds about 0.4 s of start-up and
reading).

Words level, `--support 1` so that only the cost bounds it, run to the end of the data:

| Vocab | Bytes/token | Tokens | C / C(bytes) | Params | Embedding share |
|---:|---:|---:|---:|---:|---:|
| 286 | 1.000 | 1,612,662 | 1.000 | 24,272,384 | 0.6% |
| 2,286 | 2.870 | 562,144 | 0.363 | 25,296,384 | 4.6% |
| 4,286 | 3.256 | 495,541 | 0.333 | 26,320,384 | 8.3% |
| 6,286 | 3.458 | 466,488 | 0.326 | 27,344,384 | 11.8% |
| **7,098** | **3.516** | 458,827 | **0.325** | 27,760,128 | 13.1% |
| 8,286 | 3.584 | 450,105 | 0.326 | 28,368,384 | 15.0% |
| 12,286 | 3.727 | 432,893 | 0.336 | 30,416,384 | 20.7% |
| 17,195 | 3.823 | 421,994 | 0.355 | 32,929,792 | 26.7% |

At 17,195 no pair occurs twice (`exhausted`, 0.2 s). Subwords (16 bytes) gives almost the same curve
(exhausted at 17,076). Characters ends at 374, after 88 merges inside multi-byte characters.

Phrases level, `--support 1`, to 32,000:

| Vocab | Bytes/token | Tokens | C / C(bytes) | Params | Embedding share |
|---:|---:|---:|---:|---:|---:|
| 4,286 | 3.617 | 446,071 | 0.300 | 26,320,384 | 8.3% |
| 8,286 | 4.217 | 382,541 | 0.277 | 28,368,384 | 15.0% |
| **11,410** | **4.516** | 357,241 | **0.274** | 29,967,872 | 19.5% |
| 12,286 | 4.584 | 351,987 | 0.274 | 30,416,384 | 20.7% |
| 16,286 | 4.850 | 332,669 | 0.276 | 32,464,384 | 25.7% |
| 24,286 | 5.253 | 307,131 | 0.287 | 36,560,384 | 34.0% |
| 32,000 | 5.531 | 291,704 | 0.302 | 40,509,952 | 40.4% |

2.7 to 3.3 s. The cost is flat between about 11,000 and 13,000 (0.274 to three places); the sweet spot is
where the patience rule stopped. Phrases lower the cost minimum by 16% against words (0.274 against 0.325)
at about 1.6 times the vocabulary.

The sweet spot as the settings change (all on `docs/`):

| Settings | V* | Bound by | Bytes/token |
|---|---:|---|---:|
| words, defaults (support 100, 1 epoch) | 1,633 | support | 2.639 |
| words, `--epochs 10` | 6,639 | support | |
| words, `--support 1` | 7,098 | cost | 3.516 |
| phrases, defaults | 1,796 | support | |
| phrases, `--support 1` | 11,410 | cost | 4.516 |
| words, `--support 1`, `--hidden 2048 --layers 24` | 17,195 | cost (data exhausted first) | 3.823 |

At 1.6 MB the corpus, not the model, sets the size: with the default support of 100 a token has to occur
100 times in one epoch. A larger model moves the cost minimum out (`V·h` is a smaller part of `A_body`), so
on this data the 24-layer, 2048-wide model would take every merge there is.

A staged run, `generate` with `--support 1 --stage words:4000 --stage phrases`: words to 4,000, then
phrases to the sweet spot at 13,319 (cost), 4.782 bytes per token, 30,945,280 parameters, 4.7 s. The run
folder: a 60-line log and a 417,076-byte `state/merges.bin`.

A larger corpus, this repository's `src/` concatenated (11,472,799 bytes, 58,962 distinct pieces), to
32,000: words 4.255 bytes per token in 0.9 s of merging; phrases 6.053 bytes per token in 15.5 s.

## The run folder: log and control

Generation is a run in a folder, as training is, so Studio follows it from files and a run started in a
terminal can be followed and steered from Studio.

```
<run>/tokenizer_spec.json      settings as started, and as last adjusted
<run>/tokenizer.log.jsonl      one JSON object a line, appended
<run>/control.json             written by the user or Studio, read by the run
<run>/state/merges.bin         merges so far
<run>/tokenizer.json …         the result, written at the end and at every snapshot
```

`state/merges.bin`: a header (magic `AMTK`, version 1, the merge count at which the phrases stage began
or -1, the stage index, the merge count) then 32 bytes a merge (left id, right id, count, times applied,
corpus tokens after). It is appended as the run goes and rewritten when merges are rolled back. `--resume`
reads the corpus again, replays the merges and continues; tested to give the same file as an unbroken run,
at the words and phrases levels. `generate` refuses a folder that already holds a run unless `--resume`.

### `tokenizer.log.jsonl` events

Every event has `"event"` and `"time"` (ISO 8601 UTC).

| Event | Fields |
|---|---|
| `start` | `spec`, `corpus` `{files, documents, bytes, pieces, distinct_pieces, added_tokens, hash}`, `model` `{container, hidden, tied, body_params, active_body_params, context_length, bytes_per_param}` or null, `resumed_from` (vocab, or null) |
| `stage` | `index`, `level`, `until_vocab` (a number, `"auto"`, or null), `max_token_bytes`, `max_word_bytes`, `max_words`, `min_count` |
| `point` | `vocab`, `merges`, `tokens`, `bytes_per_token`, `cost` (C), `cost_relative` (C / C at bytes), `params`, `embedding_params`, `embedding_share`, `model_bytes`, `train_bytes`, `last_count`, `support_ok`, `entropy_bits_per_byte`, `word_coverage`, `longest_token_bytes`, `newest` (up to 8 of the latest tokens as text, newest first), `merges_per_second`, `eta_seconds` (null without a numeric target), `best` `{vocab, cost, bound_by}`, and also `stage`, `level`, `context_bytes` |
| `control` | `seq`, `applied` (array of the field names taken), `refused` (object: field → reason), `truncated_to` when the change rolled merges back |
| `paused` / `resumed` | `vocab` |
| `sweet_spot` | `vocab`, `bound_by` (`cost`\|`support`\|`share`\|`max_vocab`), `cost`, `bytes_per_token`, `params` |
| `snapshot` | `vocab`, `path` |
| `done` | `vocab`, `tokens`, `bytes_per_token`, `params`, `embedding_share`, `seconds`, `files` written, `stopped_because` (`target`\|`sweet_spot`\|`exhausted`\|`stopped`) |
| `error` | `message` (a failure after `start`) |

`last_count`, `support_ok` and `cost` fields are null where they do not apply (no merge yet, no model).
A `point` is written every `report_every` merges and at least every 2 seconds, after each stage change, after
a control change and at the end. The CLI shows progress with the usual phase and advance lines.

### `control.json`

Checked between merges at most 4 times a second. It is read again when its timestamp changes, or when it
was written in the last 2 seconds and its text differs (timestamps on some file systems are coarse). A
`control.json` already in the folder when the run starts is from before it and is not applied. Each read is
answered with a `control` event; `"seq"` is echoed. A field left out changes nothing.

| Field | Effect |
|---|---|
| `pause` | `true` holds after the current merge; `false` continues |
| `stop` | `"here"`: finish now at the current size. `"best"`: truncate to the best size so far and finish |
| `vocab` | new target (a number or `"auto"`). A number below the current size truncates to it and moves to the last stage |
| `rollback` | truncate to this size and continue from there under the current settings |
| `level`, `max_token_bytes`, `max_word_bytes`, `max_words`, `min_count` | apply to merges from here on, in the current stage (lowering a limit does not remove tokens already made; `rollback` does) |
| `max_vocab` | new bound; below the current size it truncates |
| `support`, `max_embedding_share`, `train_tokens`, `patience` | re-evaluate the sweet spot over the whole curve so far |
| `ban` | list of token texts: removed if present (with every merge built on them, then the rest replayed), and never made. `truncated_to` reports a removal |
| `pin` | list of texts: made into tokens now by forcing the merges that build them, whatever the counts |
| `snapshot` | `true`: write the tokenizer files for the current size now and carry on |

Refused with the reason "changing it needs the corpus read again: start again, or use tokenizer adapt":
`split`, `splitters`, `hard_splitters`, `normalizer`, `system_tokens`, `tokens`, `digit_group`, `reserved`.
Any other field is refused as unknown. A `pin` is refused when its text would cross
pieces of the split below the phrases level, would cross a hard splitter or an added token, is banned, or
cannot be reached by left-to-right merging; several reasons for one field are joined with `; `.

Every field is tested.

## Commands

Built:

```
amql-cli tokenizer generate [<container>] --data <file> [--data …] --out <run> [settings] [--resume [--force]] [--json] [--apply]
amql-cli tokenizer estimate [<container>] --data <file> [settings] [--sample-bytes n] [--points 40] [--json]
amql-cli tokenizer status <run> [--json]
amql-cli tokenizer inspect <dir> [--data <file>] [--top 20] [--json]
```

The model for the estimates is a container, or `--hidden n` with `--body-params n` or `--layers n`
(`--untied`, `--context n`). `auto` needs one of them; a numeric `--vocab` does not.

- `estimate` runs the same loop with no folder and prints the curve (`--points` rows) and the sweet spot.
- `status` reads the log: state (`done`, `paused`, or `running or interrupted`; the log cannot tell those
  two apart), the last point, the sweet spot.
- `inspect` reads a tokenizer folder: sizes, the split patterns, token lengths, the longest tokens; with
  `--data`, tokens and bytes per token on that file, the number of tokens never used, the most used.
  Example on the staged run above with `--data docs/training.md`: 29,603 bytes, 5,612 tokens, 5.275 bytes
  per token, 10,669 tokens unused.

Putting a tokenizer into a model (next section):

```
amql-cli tokenizer apply <container> --tokenizer <dir> (--out <new-container> | --in-place)
         [--fresh] [--init mean|first|last|random] [--keep-removed] [--drop-dependents]
         [--data <file>]… [--sample-bytes n] [--seed 42] [--dry-run] [--json]
amql-cli tokenizer apply <container> --restore [<undo-name>] [--force]
amql-cli tokenizer adapt <container> --data <file> [--data …] --out-run <run> (--out <new-container> | --in-place)
         [--grow n | --shrink n | --vocab n|auto] [--level …] [--stage …]… [--ban <text>]… [--pin <text>]…
         [system token options, as generate] [--retrain auto|1|2|3|none] [--init …] [--keep-removed] [--json]
amql-cli tokenizer diff <old-dir> <new-dir> [--data <file>]… [--top 20] [--json]
amql-cli tokenizer apply|generate --apply … --ngram-embed [--ngram-layer 1] [--ngram-n 3] [--ngram-dim 512]
         [--ngram-rows-per-head n]
amql-cli create-model --out <container> --tokenizer <dir> [the model's sizes]
```

- `generate <container> … --apply` checks the container before generating (the refusals below), then
  applies the result **in place** (`--fresh` when the container has no `tokenizer.json`, as a new
  `create-model` container has not). Nothing is applied when the run is stopped or fails.
- `create-model --tokenizer <dir>` takes the vocabulary size from the folder (its highest id plus one; a
  `--vocab` that disagrees is refused) and copies its tokenizer files, `chat_template.jinja` and
  `generation_config.json` into the container. Its closing line names `train` (it used to name
  `fine-tune`, which fits a patch from pairs, not a model).
- `--ngram-embed` builds a hashed n-gram embedding over the new tokenizer once it is in, from the run's
  `--data` (docs/ngram-embedding.md). A container that has one already keeps it: the change re-hashed it.
- `diff` prints kept, new, removed and moved counts and the first `--top` of each; with `--data`, tokens per
  byte under each tokenizer.

The pre-training flow:

```powershell
amql-cli create-model --out containers/new --hidden 512 --layers 8
amql-cli tokenizer generate containers/new --data corpus.txt --out runs/new-tok --apply
amql-cli train containers/new --data corpus.txt --out runs/new-pre --epochs 1
```

`train` on a `create-model` container needed two fixes, made with this piece: `create-model` now writes the
output-head object of a tied head (as encoding a real checkpoint does; without it `train` said "no output
head") and stores q/k/v as [out, in]; and `train`'s default in-place bake writes F32 weights (it wrote only
BF16 and NVFP4). `train check` on such a container: forward max |Δlogit| 7.9e-7 against inference, top-1
24/24, gradient probes 14/14.

### Library

`Amql.Hf.TokenizerBuild`, for the next pieces:

| Type | What |
|---|---|
| `TokenizerSpec`, `TokenizerStage`, `TokenizerLevel` | the settings; `Load`, `Save`, `ToJson`, `FromJson`, `Validate`, `EffectiveStages` |
| `SystemToken`, `SystemTokenPurpose`, `SystemTokens` | system tokens: the record, the known purposes and groups, `Defaults()`, `ForGroups`, `Set`, `Remove`, `SetGroup`, `Validate`, `Load` |
| `TokenizerGenerator` | `Run(spec, data, sampleBytes, options)`, `Run(builder, options)`, `ApplyControl(json)`, `ReadState(path)` |
| `TokenizerRunOptions`, `TokenizerRunResult` | run folder, resume, model, event callback, cancellation; the result |
| `TokenizerBuilder` | `Open(spec, data, …)`, `FromTokenizer(dir, data, …)` (continue from a generated tokenizer's merges), `Write(dir, vocab)` |
| `BpeTrainer` | `Step`, `Truncate`, `Pin`, `Ban`, `Replay`, `Restore`, `Encode`, per-token text and bytes |
| `TokenizerEstimator`, `TokenizerModelFacts`, `SweetSpot` | the cost model; `TokenizerModelFacts.FromContainer(dir)` and `FromNumbers` |
| `TokenizerLayout`, `TokenizerFiles` | the id layout; writing and reading the four files; `ChatTemplate(systemTokens)` |
| `TokenizerCorpus`, `CorpusCounts`, `BpeUnits` | reading and counting |
| `TokenizerDiff` | two `tokenizer.json` files matched by token bytes (added tokens by text): kept (old id, new id), added, removed, moved |

`Amql.Merge`: `TokenizerRemap.Plan(container, tokenizerDir, options)` (every check, nothing written) returns a
`TokenizerRemapPlan` (`Source` row per new id, `NewIds`, `Constituents`, `Report()`, `Recommendations()`,
`Write()`); `TokenizerRemap.CheckContainer` (the container's refusals alone, used before a generate);
`TokenizerRemap.Restore`. `Amql.Train`: `RowUpdateMask` (`--train-rows`).

### Not verified

- Corpora beyond about 12 MB; time and memory grow with the distinct units, and phrases most.
- A multi-character hard splitter split across the 8 MiB forced cut of a file with no hard splitter.
- The routed-expert active share, and the bytes per parameter of packed formats, on a real container:
  `FromContainer` was run only on a dense `create-model` container.
- Continuing from a tokenizer not made by the generator: `FromTokenizer` reads generated files only (it
  needs their `tokenizer_spec.json` and layout).

## Changing the tokenizer of a trained model

`tokenizer apply` puts a tokenizer into a container and re-calculates everything indexed by token id.
`tokenizer adapt` is `generate` starting from the container's own tokenizer, followed by `apply`.

### The re-map

Tokens are matched by their bytes, not their ids; added tokens (system tokens, user tokens, reserved slots)
by their text.

| Token in the new tokenizer | Its embedding row (and head row, when the head is untied) |
|---|---|
| same bytes as an old token | copied byte for byte (tested) |
| new | `--init mean` (default): the mean, in f32, of the rows of the old tokenizer's encoding of its bytes (tested). `first` / `last`: that piece's row (tested). `random`: Xavier uniform over the new table, as `create-model` initialises. A one-value-per-token tensor (a bias) starts at 0 |
| old token with no counterpart | dropped; with `--keep-removed`, kept as unreachable ids after the new tokenizer's last id (tested) |

A system token added to a trained model takes a reserved slot (`adapt` lowers `reserved` by one for each)
and is initialised like any other new token, from the old tokenizer's pieces of its text. The reserved
tokens after it move up, and their rows move with them (matched by text); the last reserved slots are
dropped. In the measured run below, adding the three `vision` tokens to a 600-token model gave kept 597,
new 203 (200 from `--grow 200`, 3 image tokens), dropped 3, moved 13.

With `--fresh` nothing is matched: the embedding and head are initialised at the new size as `create-model`
would. `generate --apply` uses it when the container has no tokenizer.

What is written:

- the embedding segment, and the untied head's, each rewritten whole in its own format (F32, BF16 rounded
  to nearest even, F16); other segments are not touched;
- `system_graph.json`: the head's `vocab_size`; `unpadded_vocab_size` is removed, because padding rows past
  the old vocabulary are dropped (`padding_dropped` in the report);
- `index.json`: the two representations' payload and segment hashes and byte counts;
- `config.json`, `source_config.json` (when present): `vocab_size` at the top and in `text_config`;
  `generation_config.json` and those configs: every `*token_id` field mapped by the token's text, else
  taken from the new tokenizer's own `generation_config.json`, else left and named in the notes;
- the tokenizer files from the new folder (`tokenizer.json`, `tokenizer_config.json`, `tokenizer_spec.json`,
  `special_tokens_map.json`);
- `tokenizer-change.json`, the report.

`--out <new-container>` copies the container (except `kv-cache/`, `tokenizer-undo/` and an old report) and
rewrites the copy; it does not link segments. `--in-place` moves every file it replaces to
`<container>/tokenizer-undo/<yyyyMMdd-HHmmss>/` with an `undo.json` (saved, created, and the hash of each
written file). `tokenizer apply <container> --restore [<name>]` (the newest by default) deletes what the apply
created, puts the saved files back and removes the undo folder; it is refused when a written file has
changed since (another apply or a training run on top), unless `--force`. Tested: in place then restore gives
the container back file for file.

Refused, all reasons together and before anything is written (a dry run first; tested for each, the
folder unchanged after): no `--out`/`--in-place` or both; a container with no `tokenizer.json` to match
against, without `--fresh`; a non-empty `--out`; a hashed n-gram embedding the checkpoint shipped with (one
added with `ngram embed` is re-hashed instead, and needs `--data`; see below); a drafter
indexing the same vocabulary, unless `--drop-dependents` (which removes it from the graph and index and
names it); any other component indexing a vocabulary; an embedding or head tensor not stored as F32, BF16 or
F16 ("widen it first"); in place, a file that cannot be opened for writing ("a server serving it"); a new
tokenizer whose ids have gaps; an old tokenizer with more ids than the embedding has rows. `--dry-run`
prints the report and writes nothing. Model structure is read from the system graph only (the primary text
component, its `embedding` and `output_head` objects, the head's `head_reuses_embedding`).

Left stale and named in `stale`: `kv-cache/`, `adapters/`, GPU-format copies beside the container
(`<container>-nvfp4-gptq`, `-mxfp4-gptq`), and `chat_template.jinja` when the new tokenizer folder has none.

`tokenizer-change.json` (an example from `adapt --grow 200 --system-token-group vision` on a 600-token
model, paths shortened, `new_ids` cut):

```json
{
  "time": "2026-12-20T23:22:37.874Z",
  "container": "…/c2", "from_container": "…/c", "tokenizer": "…/adapt1",
  "fresh": false, "init": "mean", "tied": true,
  "old_size": 600, "new_size": 800, "rows": 800,
  "kept": 597, "new": 203, "dropped": 3, "moved": 13,
  "new_ids": [14, 15, 16, 600, 601, …, 799],
  "kept_removed": [],
  "new_system_tokens": [{"id": 14, "text": "<|image_start|>"}, {"id": 15, "text": "<|image|>"}, {"id": 16, "text": "<|image_end|>"}],
  "data": {"files": ["…/corpus.txt"], "bytes": 30000, "tokens_before": 13792, "tokens_after": 12016,
           "tokens_per_byte_before": 0.459733, "tokens_per_byte_after": 0.400533, "affected": 0.126498},
  "affected": 0.126498,
  "level_changed": false, "split_changed": false,
  "recommended": [
    {"stage": 1, "why": "203 new tokens: their rows learn, every other weight is fixed",
     "command": "amql-cli train …/c2 --data …/corpus.txt --out …/c2-retrain-1 --epochs 1 --train-rows new --lr 1e-3 --warmup 0",
     "args": ["train", "…/c2", "--data", "…/corpus.txt", "--out", "…/c2-retrain-1", "--epochs", "1", "--train-rows", "new", "--lr", "1e-3", "--warmup", "0"]},
    {"stage": 2, "why": "12.6% of the data's tokens are new: the whole embedding and head",
     "command": "amql-cli train …/c2 --data …/corpus.txt --out …/c2-retrain-2 --epochs 1 --train-only ^target\\.embedding/ --lr 1e-4",
     "args": ["train", "…/c2", "--data", "…/corpus.txt", "--out", "…/c2-retrain-2", "--epochs", "1", "--train-only", "^target\\.embedding/", "--lr", "1e-4"]}
  ],
  "stale": [], "dropped_dependents": [], "padding_dropped": null,
  "written": ["segments/target.embedding.bin", "index.json", "system_graph.json", "tokenizer.json", "…"],
  "undo": null
}
```

`data` and `affected` are present with `--data` (`adapt` always has it). `affected` is the share of the
data's tokens, under the new tokenizer, that are new ids. `level_changed` comes from the two folders'
`tokenizer_spec.json` (null when either has none); `split_changed` compares the pre-tokenizer and normaliser.
`--json` prints the report instead of the summary.

`adapt` needs a tokenizer the generator made (it continues from `tokenizer_spec.json` and the merges with
`TokenizerBuilder.FromTokenizer`). It checks the container first, then runs the generator in `--out-run` (the
same log and `control.json` as `generate`): `--grow n` targets the current size plus n, `--shrink n` truncates
to the current size minus n, `--vocab` sets a size or `auto`; the level is kept unless `--level` is given;
`--ban` and `--pin` act on the replayed trainer; system token options add tokens into reserved slots.

### An n-gram embedding added to the model

A hashed n-gram embedding added with `amql-cli ngram embed build` (docs/ngram-embedding.md) is keyed by hashes
of token ids, so a new tokenizer would read it at random. The change re-hashes it over `--data` instead of
refusing: each n-gram of the new tokenizer, at each place it occurs, takes the old table's row (per hash head)
at the old token that ends at or before the same byte, and a row is the mean of what it took. What the rows
learned follows the text across the change; a row the data never reaches is zero. The projections, norms and
conv are kept, and the surface takes the new vocabulary size, the separator's new id and the new
`tokenizer.json`'s hash. The report (`ngram_embedding`) gives the share of rows reached and the positions
read. Refused without `--data`, with `--fresh` (nothing to match through), and when the separator token has no
counterpart in the new tokenizer. Tested: under the same tokenizer every reached row is re-hashed to itself (to
1e-5); after a grow from 600 to 800 tokens the container plans and runs with the new hash. Not measured: how
much of a trained table's gain survives a real change of tokenizer.

### Re-training what changed

`tokenizer-change.json` lists the stages to run, each with its command line and its `args`:

| When | Stage | Command (after `train <c> --data … --out <c>-retrain-<n> --epochs 1`) |
|---|---|---|
| any new id | 1: the new tokens' rows learn, every other weight is fixed | `--train-rows new --lr 1e-3 --warmup 0` |
| `affected` above 5% | 2: the whole embedding and head | `--train-only ^<embedding object>/ [--train-only ^<head object>/] --lr 1e-4` |
| `affected` above 25%, or a change of level or split | 3: every weight | `--lr 1e-5` |
| `--fresh` | 3 only: pre-training | `--lr 3e-4` |

The learning rates are starting points, not tuned beyond the end-to-end test. Stage 2's patterns are the
embedding and head object ids from the graph, anchored (`^target\.embedding/`), not the words `embedding`
and `output_head`.

`tokenizer adapt … --retrain auto|1|2|3|none` runs the stages after `apply` (`auto`: the recommended ones in
order; a number: that stage, recommended or not; default `none`: it prints them).

**`train --train-rows new|<file>`** (`src/Amql.Train/Training/RowUpdateMask.cs`): trains only the embedding
and an untied head (the selection is set to them; `--train-only`, `--freeze`, `--teacher` and `--tp` are
refused, and so is a change on resume). `new` reads `new_ids` from the container's `tokenizer-change.json`;
a file holds ids as a JSON array or separated by spaces, commas or lines. Before the clip norm and the step,
the gradient of every unlisted row is multiplied by 0. Rowan updates only contiguous ranges of listed rows,
so frozen rows keep their weights, momentum and trust state even with weight decay. With AdamW, unlisted
rows' moments stay 0. Weight decay is applied to the listed rows only (by a
multiply of 1 − lr·wd there and of exactly 1 elsewhere) and AdamW is given none for those tensors. A tied
head is the embedding tensor, so one mask covers both uses. Tested (`TrainRowsTests`): the masked gradient
against central differences on listed rows, and zero elsewhere (tied and untied); after 6 steps every
unlisted row and every other weight is bit-identical, and each listed row moved (tied and untied, weight
decay 0 and 0.1); a listed row's first step equals the unmasked step. Removing the decay handling makes the
weight-decay cases fail, so the test sees it.

**The tokenizer's hash**: `train` writes `tokenizerHash` (16 hex digits of the SHA-256 of the
`tokenizer.json` it uses) into `run.json`; a resume whose tokenizer hashes differently is refused ("the
tokenizer changed since the run started"). Runs from before the hash resume unchecked. Tested.

**Bits per byte**: `loss · targets / bytes of the targets' text / ln 2`, the measure comparable across
tokenizers. The `eval` log line (the step-0 evaluation) gets `bits_per_byte`, exact for the evaluation set;
`step` lines get `bits_per_byte` from the training data's average bytes per target (an estimate for that
batch) and, with an evaluation, `eval_bits_per_byte`. The console shows `bpb` and `eval bpb`. Not on
on-policy (`--teacher`) runs. Tested: the bytes per target implied by the eval line is within 10% of the eval
text's bytes per token.

### Measured: end to end

`TokenizerRetrainCliTests.End_To_End_Grow_Then_Stage_One_Is_Not_Worse_In_Bits_Per_Byte`, through
`amql-cli` on the CPU, about 30 s: a 2-layer, 64-wide model (`create-model`, no tokenizer); `tokenizer
generate --vocab 600 --apply` on a 1,000-line synthetic corpus; two epochs of `train` (134 steps,
`--lr 3e-3`); `tokenizer adapt --grow 200 --out c2` (tokens per byte 0.298 → 0.246, `affected` 17.3%);
stage 1 exactly as recommended (56 steps). Bits per byte on 120 held-out lines:

| Point | Bits per byte |
|---|---|
| before the grow (end of pre-training) | 2.0133 |
| after apply (step 0 of stage 1) | 2.0134 |
| after stage 1 | 1.9045 |

The new rows' mean initialisation leaves the model where it was; stage 1 alone then improves it by 5%.
Stages 2 and 3 were not measured.

### Not verified

- Real checkpoints: everything above ran on `create-model` containers (dense, F32, one component). A BF16 or
  F16 embedding is written by the same code but untested; the NVFP4/MXFP4 refusal is tested only with a
  segment rewritten to F8_E4M3.
- `--drop-dependents` with a real drafter or MTP head, and `--keep-removed` with an untied head.
- Training on a re-mapped real model, stages 2 and 3, and the recommended learning rates beyond the test.
- `--train-rows` on CUDA: the mask uses the backend's `Mul`, `Fill` and `Axpby`, but the test runs on the CPU.
- `tokenizer adapt --shrink`, `--level` changes and `--retrain` through the CLI (the library paths they use
  are tested; the commands were run by hand only for `--grow` with new system tokens).
- `--out` linking segments instead of copying them (not built).

## AMQL Studio: the Tokenizer page

A page of its own in the rail (after Train), with the same page in the text UI. Two modes, chosen at the top:

- **New tokenizer** (pre-training): model (optional; a `create-model` container, with **New empty model…**
  opening that form), data files (the Train page's list control), run name.
- **Adjust a trained model's tokenizer** (in-life): model, data, and what to change (grow by, shrink by, to
  a size, find the sweet spot, change level; tokens to add or remove).

**Settings** up front: level (a five-step selector from Bytes to Phrases with a line saying what each
allows), size (Find the sweet spot / a number), split (Modern, Whitespace, None, Custom regex), extra
splitters, system tokens (groups and purposes, listed from `SystemTokens`) and user tokens. Under **Advanced**: every other setting above, stages (a small table),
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

**Before it changes a model**: **Check first** runs `apply … --dry-run --json` and shows the refusals, or
what would be left stale, with nothing written. For an adjustment it runs on the model's own tokenizer before
the run starts. The page asks before **Put it in the model** or an in-place adjustment, naming the files
rewritten and saying that Undo restores them. Adjust mode says in words when the model has no
`tokenizer_spec.json`, and passes `--level` only when it differs from the model's. Advanced holds `--init`,
`--keep-removed` and `--drop-dependents`.

**When it finishes**:

- For a new tokenizer: **Put it in the model** (`apply --in-place --fresh --json`), its report, **Start
  pre-training…** (the Train page filled from the report's stage 3 `args`) and **Undo**.
- For an adjustment: the change report (kept / new / dropped / moved, new system tokens, tokens per byte
  before and after, the share of new tokens, `stale`, `dropped_dependents`) and a row per `recommended`
  entry with its `why`, its command and a button that fills the Train page from its `args`. The threshold
  rule is only for a report without them.
- **Undo** (`apply --restore <undo>`). When training has written to the model since, the page says why the
  restore was refused and asks before `--force`.

**Runs** lists tokenizer runs in the runs folder with their state, as the Train page does. `tokenizer …`
commands are also forms on the Tools page.

## Testing

No test needs a GPU or a real model; containers are tiny `create-model` ones on the CPU backend.

- Generator (built; `tests/Amql.Tests/TokenizerGeneratorTests.cs`, 24 tests, about 20 s): the trainer's
  token count equals `HfTokenizer`'s on the corpus at every level, phrases included, and at truncated sizes;
  each level's rule holds for every token; stages run in order; the id layout and the four files; round
  trip of random text (NFC and none); same data and settings, same file; truncation equals a run stopped at
  that size; resume equals an unbroken run (words, phrases); continuing from a tokenizer equals an unbroken
  run; splitters stand alone and hard splitters are never crossed; every `control.json` field, its
  refusals and `stop here` / `stop best` / `auto`; the log's contract fields; the sweet spot against a
  brute-force evaluation of `C`, and bound by support and by share; `TokenizerDiff` after growth and after
  a ban.
- System tokens (built; `tests/Amql.Tests/SystemTokenTests.cs`, 12 tests): each is one id at `bytes`,
  `characters`, `words` and `phrases` wherever it appears, against letters and inside words that would
  otherwise merge; the corpus counts an occurrence as one token; ids first and in order, the same at `bytes`
  and `words`; overriding a text, a custom token, groups on and off, removing a purpose, `pad`; the file form;
  duplicates and a missing `end_of_text` refused; the chat template rendered by the repository's Jinja with
  system, developer, user, assistant with reasoning, tool call and tool response, each system token one id at
  `bytes` and `words`, and the server's template probe finding tools, calls, results and `<think>`; role names
  as text without role tokens.
- Re-map (built; `tests/Amql.Tests/TokenizerRemapTests.cs`, 18 tests, about 3 s): kept rows byte for byte
  and new rows equal to the mean / first / last of their pieces (tied and untied); the logits of kept tokens
  within 1e-5 after a grow (tied and untied); the head's size, the index hashes, `vocab_size` in
  `config.json` and `text_config`, `generation_config.json`'s `eos_token_id` by text with the system tokens
  re-laid, the report, the container planning and taking a training step; shrink and `--keep-removed`; in
  place then restore file for file, and restore refused after a written file changed; `--fresh`; eight
  refusals, each leaving every file as it was.
- Training (built; `tests/Amql.Tests/TrainRowsTests.cs`, 8 tests, under 1 s): the masked gradient against
  central differences; unlisted rows and every other weight bit-identical after a run (tied and untied,
  weight decay 0 and 0.1); a listed row's first step equal to the unmasked one. In
  `TokenizerRetrainCliTests.cs` through `amql-cli`: the tokenizer hash in `run.json` and the resume refusal;
  bits per byte in the `eval` and `step` lines; `--train-rows` refused without a report and with
  `--train-only`; `create-model --tokenizer` and its `--vocab` refusal.
- End to end (built; `TokenizerRetrainCliTests`, about 30 s): create, generate --apply, train, adapt
  (grow 200), stage 1; bits per byte after stage 1 not worse than before the grow (numbers above).
- Studio (not built): the command lines the page builds, the log reader, the control writer and its
  answers, the recommendations, against a real `amql-cli tokenizer` run on a small file. The window itself
  is not exercised.
