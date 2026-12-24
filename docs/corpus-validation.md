# Corpus validation

Scores a model on a corpus of text, row by row, and sums the scores by class and by file, so you can see
how well the model fits each kind of text. It runs on its own (`amql-cli validate`, Studio's
**Validate** page) or inside a training run, every few steps (`amql-cli train --validate`, the Train page's
**Validation** card), to show how the current weights do on each class as the run goes.

It is not `--eval`. `--eval` gives one number, the held-out loss, which picks the `best/` weights.
Validation gives a table: every class and every file, each row's own loss, rows over a limit, and the
change since the run's first validation (or since a baseline report). It never picks weights.

## Input

`--data` may be repeated (`--validate` for a training run). Each file is read by its kind:

- **JSON lines (`.jsonl`, `.ndjson`, and `.json` read a line at a time, as training reads them), Parquet**:
  one row per record. A row is learned whole from `"text"`, or as
  `"prompt"` and `"completion"`, where only the completion is scored. This is the same as `--data` in
  training, so a held-out file of a training run can be validated as it is.
- **CSV, TSV** (gzipped or not): one row per line, read as `classify` reads it (docs/classify.md). The
  text is the `text` column. With `prompt` and `completion` columns, only the completion is scored.
- **Anything else**: plain text. The whole file is one row, named after the file. (Under `--classify`, every
  input is read as `classify run` reads it instead, by its detected format.)

`--text-field <name>` names the text column or field instead of `text`.

### Classes (optional)

A row's class is the first of these that applies:

1. With `--classify rules.classify.json`, a classifier or decision model sorts the rows before they are
   scored, as `classify run` does (docs/classify.md). The class is the output the rules send the row to.
   The row's text is that output's record (`text`, or `prompt` and `completion`), and falls back to the
   row's own text when the record has neither. Rows the rules drop or that fail are counted as
   `unclassified` and are not scored. `--class-by label` uses the classifier's label as the class
   instead of the output; a row that a rule decided before the classifier saw it has no label, and so no class. `--classify-server`, `--classify-model` and `--classify-api-key` work as they
   do for `train --classify`. Rules of kind `none` need no server.
2. The value of `--class-field <name>` in the row. Without the option, `class` is used, then `label`.
3. None: the row counts only in its file and in the whole set.

The class can also be a column that `classify run` wrote into its output blocks, so a corpus classified
once can be validated many times without asking the classifier again.

### The frozen set

The rows, their classes and their token counts are written once to `<out>/set.jsonl`, with a summary in
`<out>/set.json`. Every validation in a run reads that file, so:

- each validation scores exactly the same rows;
- a classifier is asked only once;
- a resumed training run carries on with the same set, even if the input files have changed.

A long text is cut into windows of `--seq-len`, as in training. Its loss is summed over all its windows.
If a completion alone is longer than one sequence, the row is counted as `unusable`, not scored. The
first 20 such rows are noted.

## Scores

For each row: the tokens scored, the summed negative log-probability (nats), the mean loss per token, and
bits per byte (from the bytes of the scored tokens, as in training). For each group (all rows, each
class, each file):

| field | meaning |
|---|---|
| `rows`, `tokens`, `bytes` | what was scored |
| `loss` | mean nats per token over the group's tokens (each token counts the same) |
| `bitsPerByte` | `loss · tokens / bytes / ln 2` |
| `perplexity` | `exp(loss)` |
| `rowLossMedian`, `rowLossP90` | the median and 90th percentile of the rows' own mean losses |
| `failing` | rows whose mean loss is above `--fail-above <nats>` (only when the option is given) |
| `change` | `loss` minus the same group's loss in the baseline: the run's first validation, or `--baseline <report.json>` |

The forward pass is the training model's (`TrainableModel`, no gradients). It is the same pass that
`--eval` uses, so a model validated on its own and the same weights validated inside training give the
same numbers, apart from GPU rounding.

## On its own

```powershell
amql-cli validate containers/qwen3.5-0.8b --data corpus/a.jsonl --data corpus/b.csv --out validations/first `
    [--class-field topic] [--classify rules/topics.classify.json] [--run runs/docs [--best | --checkpoint step-0000200]] `
    [--patch runs/docs/patch.safetensors] [--baseline validations/base/report.json] [--fail-above 3.0] `
    [--seq-len 512] [--batch 4] [--eos] [--device cuda] [--gpu-memory 12] [--limit 10000]
```

- `--run` validates a training run's weights instead of the container's: by default its latest
  checkpoint, or the best weights with `--best`, or the checkpoint `--checkpoint` names (a folder, or a checkpoint's name in the run). A run that
  started from `--patch` keeps that patch under the weights it did not train, as it had them. A run over a served
  model's LoRAs (in-server training) is validated without them.
  `--patch` starts from a weight patch, as `train --patch` does.
- `--limit` scores only the first N rows of the set.
- `--out` is the validation's folder. By default it is `validations/<container name>-<time>`.

It writes:

- `set.jsonl` and `set.json`: the frozen set.
- `validate.log.jsonl`: a `start` line, then `progress` lines (`rows`, `of`, `tokens`, `seconds`)
  every 2 s, then `validate` (the report), then `finished`, or `stopped` with a reason.
- `report.json`: the `validate` line on its own. `--baseline` reads this file.
- `rows.jsonl`: one line per row (`id`, `file`, `ordinal`, `class`, `tokens`, `loss`, `bitsPerByte`,
  `failing`), in set order.

A `STOP` file in the folder ends it after the current batch, with `stopped`. It prints a table of the
classes and files and exits 0. It exits 1 when nothing could be scored.

## Inside training

```powershell
amql-cli train containers/qwen3.5-0.8b --data train.jsonl --eval held-out.jsonl --out runs/topics --steps 400 `
    --validate corpus/a.jsonl --validate corpus/b.csv [--validate-every 100] [--validate-class-field topic] `
    [--validate-classify rules/topics.classify.json] [--validate-fail-above 3.0] [--validate-limit 5000]
```

The set is frozen into `<run>/validation/` when the run starts. It is scored before the first step
(step 0, the model as it was), every `--validate-every` steps (by default the same as `--eval-every`), and
at the last step. Each validation:

- writes `<run>/validation/step-NNNNNNN.json` (the report) and `step-NNNNNNN.rows.jsonl`;
- logs a `validate` line to `train.log.jsonl`.

`change` is measured against step 0. A resumed run reads the set from `validation/` and does not score
step 0 again (unless the run paused before its first step). The original command with `--resume` is
accepted; other `--validate` files, or another `--validate-limit`, are refused. `--validate-every` and
`--validate-fail-above` may change on a resume, and are kept. A start that fails while it builds the set
leaves nothing behind; a new start of a run with no checkpoint yet builds the set again.

Validation runs on the head of a data-parallel or tensor-parallel run, and inside the server's in-server
training (it waits for requests the same way the steps do). With local SGD across replicas
(`--dp-sync every:K`) it runs at the end of the round that reaches a multiple of `--validate-every`. The
model is sized for the set's longest sequence too. It costs one forward pass over the set, and a pause
waits for a validation in progress to finish. `--validate-*` options other than the files are kept in `run.json`.

### The `validate` line

```json
{"kind":"validate","step":100,"complete":true,"seconds":4.2,"rows":1200,"unusable":0,"unclassified":3,
 "all":{"rows":1200,"tokens":183004,"bytes":731200,"loss":2.113,"bitsPerByte":0.763,"perplexity":8.27,
        "rowLossMedian":2.05,"rowLossP90":2.9,"failing":41,"change":-0.212},
 "classes":[{"name":"billing","rows":400,...},{"name":"refunds",...}],
 "files":[{"name":"a.jsonl",...}],
 "failAbove":3.0,"baseline":"step 0"}
```

The groups have the fields in the table above, and `name`. `classes` is sorted by name. Rows with no class
are in no class entry. When two inputs have the same file name, the files are named by their paths as given.
The same object, without `kind`, is the report file.

## In AMQL Studio

- **Train page, Validation card**: the validation files (Add…, Remove), a class field, a rules file for
  classifying them (optional), how often, and a limit for failing rows. They become the `--validate*`
  options. While a run goes, the run panel shows a table per class: rows, loss at step 0, the latest loss,
  the change, bits per byte, and failing rows. A chart shows each class's loss over the steps. The table
  reads the `validate` lines, so a run started in a terminal shows it too.
- **Validate page**: runs `amql-cli validate` on its own. Pick a model (or a training run and which of
  its weights), the files, the classes, an optional baseline, and press **Validate**. It shows progress,
  then the per-class and per-file table, with the worst rows. Earlier validations are listed, and any of
  them can be opened or used as the baseline.
- **Run on**: the Validate page, like the Train page, runs on this computer or on a remote server. On a
  server it sends the files (a dataset is named, never sent), starts the run, follows its log and fetches
  the report and rows into the output folder. The weights are a container of the server's store, or one
  of its training runs. A remote training run's Validation card sends its files and rules the same way.
- The text UI has the same card and page.

## Hugging Face datasets

A validation file may be a Hugging Face dataset, as `--data` in training takes one (docs/hf-datasets.md):
`hf://datasets/owner/name[@rev][/files][?config=…&split=…]` or its huggingface.co address. It stands for
its files, pinned to the commit found when the set is built, and they are read from the Hub as they are
scored: nothing is downloaded. Each file is a file of the report. The frozen set keeps the tokens, so a
resume or a later validation from the same folder reads nothing from the Hub again. The token is the
usual one (`HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` or the `huggingface-cli` login).

## On a remote server

A server runs validations as it runs training (docs/remote-training.md): `amql-cli validate` in a child
process, on a container of its model store or a training run of its own, under the same supervisor. That
means one run of any kind at a time. The server chooses every path. The client sends the files (or names
datasets the server streams) and the options from an allow-list.

### Validation runs: `/amql/validation-runs`

Runs live in `<--train-runs>/.validation-runs/<name>/`: `input/` holds what was sent, `result/` is the
`--out` folder. Names, auth and errors are those of training runs.

| Route | Does |
|---|---|
| `GET /amql/validation-runs` | `{ object: "list", data: [Info] }` |
| `PUT /amql/validation-runs/{name}/data?index=N&ext=E` | the body into `input/data[-N].E`. E is `jsonl` (default), `jsonl.gz`, `json`, `ndjson`, `parquet`, `csv`, `csv.gz`, `tsv`, `tsv.gz` or `txt`; N counts from 0, in report order. Answers `{ bytes, sha256 }` |
| `PUT /amql/validation-runs/{name}/dataset?index=N` | a Hugging Face dataset at place N, in place of a file: body `{ dataset, hfToken? }`. Looked up now (with `hfToken` when sent, else the server's own token); kept as `input/data[-N].hf`, its files pinned to the commit found. Answers `{ dataset, commit, files, bytes, config, splits }`; 400 `dataset_unreadable` |
| `PUT /amql/validation-runs/{name}/rules` | classify rules for the rows (`input/rules.json`); 400 `invalid_rules` when they do not load |
| `DELETE …/{name}/data?index=N`, `DELETE …/{name}/rules` | takes back what was sent at place N, or the rules, before the start |
| `POST /amql/validation-runs/{name}` | starts it (below); 201 with Info |
| `GET /amql/validation-runs/{name}` | Info |
| `GET …/{name}/log?from=N` | bytes of `validate.log.jsonl` from offset N (`text/plain`, `X-Log-Length`) |
| `GET …/{name}/output?from=N` | `{ next, lines[] }` of the process's output |
| `GET …/{name}/files`, `GET …/{name}/files/{**path}` | `result/`'s `report.json`, `rows.jsonl`, `validate.log.jsonl` and `set.json` (Range supported) |
| `POST …/{name}/stop` | once scoring has begun, writes `result/STOP`: it stops after the batch in hand and reports the rows it scored. Before that (the set is still being read, classified or the model loaded) there is nothing to report, so the process is ended; `?force=true` ends it at any time |
| `DELETE …/{name}` | removes a run that is not going |

Start body:

```json
{ "container": "qwen-small", "run": "docs-run", "weights": "best",
  "baseline": "earlier-validation", "arguments": ["--class-field", "topic", "--limit", "500"],
  "classifyServer": "http://10.0.0.5:8080", "classifyKey": "…", "hfToken": "…" }
```

- `container`: a container of the model store. With `run` it may be left out: the folder the training
  run trained on is used (`name@N` when it trained on a version of the container), since the newest
  version may be another base. A `container` given with `run` must be that one.
- `run`: a training run on this server (`/amql/training/runs/{run}`). `weights` chooses `latest`
  (default), `best` or a checkpoint's name (`step-0000200`); the server passes `--run`, then `--best` or
  `--checkpoint`.
- `baseline`: another validation run of this server; its `result/report.json` becomes `--baseline`.
- The files are the places 0, 1, … sent; a gap (0 and 2 but no 1) is 400 `invalid_argument`
  (param `index`) rather than read up to it. A report names each file as stored (`data.jsonl`,
  `data-1.csv`), in the order sent.
- `arguments`: `--text-field --class-field --class-by --classify-model --fail-above --seq-len --batch
  --eos --device --gpu-memory --limit --threads`. Anything else, or anything naming a path, is 400
  `invalid_argument`.
- With rules sent, the server passes `--classify input/rules.json`. The classifier is `classifyServer`
  when given, else the rules' own server. Its host must be one of the server's `--judge-hosts` (400
  `judge_not_allowed`, as for persona judges); the run gets `--classify-hosts` with the same list and
  checks every connection again, on the address it connects to. `classifyKey` reaches the child as
  `AMQL_CLASSIFY_API_KEY` only; the server's own classify key never does. Rules of kind `none` need no
  server.
- `hfToken` reaches the child as `HF_TOKEN` (and `HUGGING_FACE_HUB_TOKEN`) only, for the datasets it
  streams.

Info: `{ name, container, run, weights, baseline, state, exitCode, message, started, rowsDone, rowsOf }`.
State is `new` (inputs, not started), `running`, `stopping`, `finished`, `stopped` (a STOP file or a
stop), `failed` (`message` is the CLI's `error:` line) or `interrupted` (the server stopped while it ran).
`rowsDone`/`rowsOf` come from the log's last progress line. For `failed`, `message` is the CLI's last
`error:` line, else its last output line, else the exit code. Errors are those of training runs
(`training_busy`, `run_exists`, `run_not_found`, `no_training`, `container_not_found`) and
`invalid_argument`, `invalid_rules`, `judge_not_allowed`, `dataset_unreadable`, `no_data`, and 409
`upload_in_progress` when the rules change while the run starts.

### Validation inside a remote training run

`/amql/training` takes validation files as it takes data files:

- `PUT /amql/training/runs/{name}/data/validate?index=N&ext=E` (E as above) and `PUT
  /amql/training/runs/{name}/dataset/validate?index=N` (`{ dataset, hfToken? }`), stored as
  `input/validate[-N].*`.
- `PUT /amql/training/runs/{name}/validate-rules`: classify rules (`input/validate-rules.json`).
  `DELETE …/data/validate?index=N` and `DELETE …/validate-rules` take them back.
- The start passes each file as `--validate` (a dataset as its pinned files), and the rules as
  `--validate-classify`. The body may hold `validate: { classifyServer?, classifyKey? }`, checked and
  passed as above (`--validate-classify-server`, `--classify-hosts`, `AMQL_CLASSIFY_API_KEY`).
- Allowed options gain `--validate-every --validate-fail-above --validate-limit --validate-class-field
  --validate-text-field --validate-class-by --validate-classify-model`.
- A resume passes nothing more: the run's `run.json` and frozen set hold the validation.
- `/files` also lists `validation/step-*.json` and `validation/step-*.rows.jsonl`, so Studio's mirror of
  the run has every report. The `validate` lines are in `train.log.jsonl`, which the mirror already
  follows.
- A run over a loaded model (`over`) validates too. It takes field classes only: rules are 400
  `invalid_argument` there, since the run is in the server's own process and no key can be kept to it.

## Not built

- The patch a validation of a training run exports (`result/weights.patch.safetensors`) stays in the
  run's folder until the run is deleted.
- `/files` of a training run lists its latest checkpoint and `best/`, so a client offers those (and
  any name it is told) as a remote run's checkpoints.

- A patch file (`--patch`) for a remote validation: validate a training run of the server instead.
- Generation-based checks (exact match, a grader). Validation scores the likelihood of the given text
  only.
