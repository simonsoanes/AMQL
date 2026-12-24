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
- The text UI has the same card and page.

## Not built

- Remote servers. The Validate page runs on this computer, and a remote training run takes no
  `--validate` yet.
- Generation-based checks (exact match, a grader). Validation scores the likelihood of the given text
  only.
