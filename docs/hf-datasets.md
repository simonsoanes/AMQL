# Data from Hugging Face datasets, streamed

The data preparation tools can read a dataset on the Hugging Face Hub in place of a file on disk:
`classify` (detect, preview, run, and `train --classify`), `train` (`--data` and `--eval`), and the tokenizer
(`tokenizer generate`, `estimate`, `inspect`, `adapt`, `apply`'s retraining, `train --new`'s generated tokenizer).
Each file is read from the Hub with HTTP range requests as the tool goes. Nothing is downloaded first and
nothing of the input is saved locally, so the only disk used is what the tool writes, for example a
classify run's outputs. Code: `src/Amql.Hf/Datasets` (names, resolving, `HttpRangeStream`, `DataFiles`) and
`src/Amql.Hf/Parquet` (a Parquet reader with no package dependency).

## Naming a dataset

Wherever a data file is taken, write one of these:

```
hf://datasets/owner/name                              the default config, its train split (else every split)
hf://datasets/owner/name?config=en&split=test         a config and a split; split=train,test reads both, in order
hf://datasets/owner/name@v1.0                         a branch, tag or commit
hf://datasets/owner/name/data/*.parquet               files by glob, or one file, or a folder's data files
https://huggingface.co/datasets/owner/name            the page's address; …/tree/<rev>/<path>, …/blob/…,
                                                      …/resolve/… and …/viewer/<config>/<split> work too
```

A local path never reads as a dataset, including a relative `owner/name`. Only the `hf://datasets/` scheme
and huggingface.co addresses do.

```
amql-cli classify detect hf://datasets/stanfordnlp/imdb
amql-cli classify run --rules refusals.classify.json --data hf://datasets/owner/chats?split=train --out runs/chats
amql-cli train model --data hf://datasets/owner/pairs --eval "hf://datasets/owner/pairs?split=test" --out runs/a --steps 500
amql-cli tokenizer generate --data hf://datasets/owner/corpus --sample-bytes 200000000 --out runs/tok
```

A gated or private dataset needs a token. Accept its terms on the Hub, then set `HF_TOKEN` (or
`HUGGING_FACE_HUB_TOKEN`), or run `huggingface-cli login`. The token is read from the environment or the
CLI's token file. It is sent only to the Hub, never to the CDN address the Hub redirects to, and never
logged or written.

## Which files

The revision API (`/api/datasets/{repo}/revision/{rev}`) gives the commit, every file with its size, and
the card's `configs`. A name resolves in this order:

1. **A path or glob** chooses those files. A folder means the data files in it.
2. **The card's configs** (`data_files` as a string, a list, `{split: patterns}` or `[{split, path}]`). With
   no config named, the default is used: the one marked `default`, else `default`, else the first.
3. **Splits inferred from file names**, as the `datasets` library does:
   - `train` (also `training`)
   - `validation` (also `valid`, `dev`, `val`)
   - `test` (also `testing`, `eval`, `evaluation`)

   With none of these words, every data file is `train`.
4. **The Hub's Parquet export** (`refs/convert/parquet`, via datasets-server's `/parquet`), for a dataset
   with a loading script or only archives or Arrow files. A note says so, and says when the export is
   partial (the first 5 GB of each split).

Data files are Parquet, JSONL (`.jsonl`, `.ndjson`), JSON, CSV, TSV and text, each optionally gzipped
(except Parquet). The card and `dataset_infos.json` are not data. With no split named, `train` is read
when there is one, else every split.

Each file is **pinned to the commit** the name resolved to:
`hf://datasets/owner/name@<40-hex commit>/path/file.parquet`. That pinned name is what a classify run's
manifest, a training run's `run.json` and a tokenizer's `tokenizer_spec.json` record. A resume, or a run
started again from its record, reads the same bytes even after the dataset moves on.

## Streaming

`HttpRangeStream` is a seekable, read-only stream over one file:

- Reading straight through holds one open response and reads it in 1 MiB buffers.
- A seek opens a new range.
- `ReadAt` is one bounded range request, which Parquet uses for a footer and a row group.

The Hub's redirect to its CDN is followed once per file. The signed address is reused until it is refused
(403, 404 or 410), and then the Hub is asked again. A dropped connection or a 5xx answer is retried up to
five times, carrying on from the byte reached. A server that ignores ranges is refused, because the file
could not be read where it is.

`DataFiles` makes local paths and pinned dataset files alike for the tools:

- **Expanding and naming:** `Expand` (a dataset becomes its files, in order, with a note of their count and
  size), `Exists`, `Name`, `Length`.
- **Reading:** `OpenRead`, `OpenText` (gzip by its first bytes), `ReadLines`, `ReadAllText`, and `Records`
  (JSONL lines, or each Parquet row as a JSON object).
- **Hashing:** `Hash`. A local file hashes by its content, as `train` always did, so older runs' data hashes
  still match. A dataset file hashes by its pinned name and size, so nothing is downloaded to hash it.

## Parquet

`ParquetReader` reads Parquet written by pyarrow, Spark, DuckDB and the Hub's converter. It needs no
NuGet package.

- **Format:** the footer's Thrift metadata in the compact protocol, data pages v1 and v2, dictionary
  pages.
- **Encodings:** PLAIN, RLE/bit-packed, RLE_DICTIONARY/PLAIN_DICTIONARY, DELTA_BINARY_PACKED,
  DELTA_LENGTH_BYTE_ARRAY, DELTA_BYTE_ARRAY and BYTE_STREAM_SPLIT.
- **Codecs:** uncompressed, Snappy and LZ4 (raw, and Hadoop's framing), written here; gzip, Brotli and
  Zstandard from the framework.
- **Rows:** each row is assembled from its columns' repetition and definition levels into one JSON object.
  Nested lists, structs and maps (as `[{"key", "value"}]`) keep their shape. Missing values are `null`.
- **Values:**
  - Dates and times are ISO 8601, with `Z` for UTC-adjusted timestamps.
  - Decimals are numbers.
  - Binary is a string when it is valid UTF-8, else base64.
  - INT96 timestamps are read as Spark writes them.
- **Reading by row group:** a row group is read with one range request (up to 512 MB). `Records(start)`
  skips whole row groups to reach a row, which is how a classify run resumes. `Records(0, n)` reads every
  nth row group, which is how the tokenizer's `--sample-bytes` samples a Parquet file.

Checked against pyarrow 27 on a table of every kind above: none, Snappy, gzip, Zstandard, Brotli and LZ4,
data page v2, no dictionary, and delta and byte-stream-split encodings. Every row matched
(`HfDatasetTests`, fixtures made by `tests/Amql.Tests/fixtures/make_parquet_fixtures.py`).

## The tools

- **classify** (`docs/classify.md`): `format` gains `parquet`, detected by the `.parquet` extension or the
  `PAR1` magic. Detection reads the footer and the first row group, and its columns are the top-level
  fields. A nested value is its JSON text. A run expands each dataset into its pinned files before it
  starts, and `run` prints what it will read. Resume:
  - Parquet: by row ordinal, skipping whole row groups.
  - JSONL and CSV: by byte offset, with a range request from there.
  - A gzipped file: read again from the start.
- **train** (`docs/training.md`): `--data` and `--eval` take datasets. JSONL and Parquet rows are examples
  (`{"text"}` or `{"prompt", "completion"}`, or `{"prompt"}` with a teacher); anything else is plain text.
  `--dpo` and `--reward` read their JSONL or Parquet rows the same way. A held-out dataset with several
  files is read whole; `--eval` may also be given more than once. Training reads its data into memory as before; only the copy on disk is saved.
- **tokenizer** (`docs/tokenizer-generator.md`): datasets in `--data` are expanded and recorded pinned.
  Parquet rows count like JSONL lines. `--sample-bytes` reads windows spread through a plain or JSONL
  file by range, every nth row group of a Parquet file, and the start of a gzipped one.

## On a server

Training, adapter and persona flag runs on a remote amql-server stream a dataset from the Hub
themselves, so the data takes no disk on the server and nothing goes through the client. Nobody has to
log in to the server's machine or container: the client can send its own token with the run.

### Training (`/amql/training`, docs/remote-training.md)

- The client names the dataset: `PUT /amql/training/runs/{name}/dataset/{data|eval}?index=N` with
  `{ "dataset": "hf://datasets/owner/name…", "hfToken"? }` (or the huggingface.co address).
- The server looks it up then, with the client's `hfToken` when one is sent, else its own (`HF_TOKEN`,
  `HUGGING_FACE_HUB_TOKEN` or the `huggingface-cli` token where the server runs). A dataset it cannot
  read is refused at once with 400 `dataset_unreadable`.
- It writes `<run>/input/<data|eval>[-N].hf`: the dataset's files pinned to the commit it found, one a
  line. That is all it stores. Naming a dataset replaces a file uploaded at that place, and the other
  way round.
- At the start the server passes each pinned file as its own `--data` (or `--eval`), in place; the
  trainer streams them as a local run does, and `run.json` keeps them, so a resume reads the same
  commit. A `.hf` line that is not a pinned dataset file is refused, so the reference can never name a
  path on the server.
- Answer: `{ dataset, commit, files, bytes, config, splits }`.
- The start and the resume take `hfToken` too: the trainer reads the Hub with it.

### Validation (`/amql/validation-runs`, docs/corpus-validation.md)

`PUT /amql/validation-runs/{name}/dataset?index=N` and `PUT /amql/training/runs/{name}/dataset/validate?index=N`
take `{ dataset, hfToken? }` as above, kept as `input/data[-N].hf` and `input/validate[-N].hf`; the start passes
each pinned file as its own `--data` (or `--validate`), and `amql-cli validate` streams them. A local
`amql-cli validate --data hf://datasets/…` streams them the same way.

### Persona flag (`/amql/persona-runs`)

`PUT /amql/persona-runs/{name}/dataset` with `{ dataset, hfToken? }` names flag's data in place of
uploading `input/data.jsonl`: looked up the same way, kept as `input/data.hf`. The start passes the first
pinned file in the data's place and the rest as `--data`; `persona flag` scores them all into one
`flagged.jsonl`, streaming each. (`amql-cli persona flag` takes a dataset, and `--data` for more inputs,
on any computer.) The start's `hfToken` reaches the run.

### Adapter runs (`/amql/adapter-runs`)

In the start's body, `data`, `eval`, `anchors`, `cases` and `silence` may each name a dataset
(`hf://datasets/…`) in place of an uploaded input file; `hfToken` reads a gated or private one. Its JSONL
lines or Parquet rows are streamed from the Hub straight into the run's rendering (each prompt written
with the served model's template), which is what the run trains on: the dataset itself is neither
uploaded nor kept, only the rendered examples the run needs, as for an uploaded file.

### The token

`hfToken` in a body is one word of at most 4096 characters. The server holds it in memory for that
request: a lookup reads with it there (scoped to the request, never the server's own environment, and a
gated resolution is never answered from the cache to another token), and a run's child gets it as
`HF_TOKEN` and `HUGGING_FACE_HUB_TOKEN` in its environment only, never its command line. It is written
to no file of the run (`run.json`, `request.json`, the adapter spec, `.hf` references) and in no answer
or log. A server reached over plain http carries it in clear: use https or a trusted network.

### Studio

Studio names every `hf://` entry of a remote training run's data and held-out lists, and the dataset of
**Flag a dataset…** on the Persona page, instead of uploading it; it shows "streamed by the server, not
stored" with the commit and size, and uploads the local files beside them as before. A remote server's
settings (Connect to remote server, or its Edit; the web UI's Remote servers too) have **Send my Hugging
Face token with runs that stream a dataset**, off by default. When it is on, a run that streams a dataset
carries this computer's token (`HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` or the `huggingface-cli login`), on
its dataset routes, its start and its resume; a run without a dataset never does.

## Studio

The Classify, Tokenizer and Train pages' data lists have **Dataset…** beside **Add…**. The held-out data
on the Train page has one too. It asks for the dataset (owner/name or its page's address) and optionally
a revision, config, split and file pattern. **Look up** shows the configs and splits with their files and
sizes, then which files the choice reads. The list keeps the `hf://datasets/…` name and shows it as
`hf: owner/name…`. Validation accepts it without asking the Hub at every keystroke. A run is named after
the dataset.

The terminal UI does the same from the lists' **Add a Hugging Face dataset…** entry:

1. the name,
2. a config and a split chosen from what the Hub lists,
3. what will be read, to confirm.

The Train page describes a selected dataset from its first file. For Parquet that is the footer: its
columns and rows. For JSONL it is the first line. Nothing else is downloaded.

## Measured

`classify detect hf://datasets/stanfordnlp/imdb` (21 MB of Parquet, 25 row groups) answers in 1.2 s and
reads 836 KB. `tokenizer estimate` on the same dataset with `--sample-bytes 2000000` reads 3 of the 25 row
groups and finishes in 2.3 s.

## Not built

- Arrow IPC files and WebDataset tar shards. A dataset of those is read from the Parquet export when the
  Hub has one.
- Parquet's page index and statistics are not used to skip within a row group. An encrypted Parquet file is
  refused.
