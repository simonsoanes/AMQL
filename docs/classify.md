# Classifying plain data with another model

**Status:** design, being built. This file is the contract the parts are built against; the agent that
finishes a part replaces its section's "design" wording with what was built and measured.

Rows of plain data (CSV, TSV, JSONL, JSON) are streamed to a classifier or decision model that an AMQL
server already serves. Each row gets a decision; rules turn the decision into where the row goes (an
output set, or nowhere) and what is written for it. Two uses:

1. **Bulk** (`amql-cli classify run`, Studio's Classify page): prepare training data ahead of a run, for
   example sort a dump into refusal examples and ordinary answers, or good and bad outcomes.
2. **In flight** (`amql-cli train --classify`, Studio's "Classify plain data during training with another
   model"): the trainer reads plain data, the classifier sorts it as the run goes, and the rows the rules
   mark for training are what the model learns from.

Both run over any volume: nothing reads a whole input file into memory, the classifier is fed through a
bounded queue, and outputs are written in large blocks.

## Parts

| Part | Where | Depends on |
|---|---|---|
| A. Core library | `src/Amql.Classify` (new, no project references) | – |
| B. CLI and in-flight training | `src/Amql.Cli/Program.Classify*.cs`, `src/Amql.Train` | A |
| C. Studio: Train page option, saved configuration and history | `src/Amql.Gui/Training`, `Pages/TrainPage.*`, `Tui/TrainPageTui.cs` | A, B's command line |
| D. Studio: Classify page (bulk) and the rules editor | `src/Amql.Gui/Classify/*`, `Pages/ClassifyPage.*`, `Tui/ClassifyPageTui.cs` | A, B's command line |
| E. Deduplication of input rows | `src/Amql.Classify/Dedupe*.cs`, `Deduper.cs`, and the stage in A–D | A |
| F. Possible duplicates by meaning (proposal, not built) | – | E |
| G. Preparing data without and beyond a classifier | `OutputGate.cs`, `ClassifyReport.cs`, measures in `RuleEngine.cs`, and the stage in A–D | A, E |

Nothing here is specific to a model family. The classifier is whatever the server routes the request to.

## The server side (exists)

- `POST /v1/classify` — `{ "model", "input" }`, `input` a string, `{ "text" }`, `{ "premise", "hypothesis" }`
  or an array of those objects. Each result is an object with `scores` (label → number); see
  `Classify` in `src/Amql.Server/ServerApp.cs` and `docs/classifier-models-jev.md` for the exact fields.
- `POST /v1/decisions` — `{ "model", "state", "questions" }`, answers per question of type `choice`,
  `noul` or `score` (`docs/decision-models-von.md`, section 6). One request per row.
- `Authorization: Bearer <key>` when the server has an API key.

## Rules file (`*.classify.json`)

One JSON document holds everything about how a data set is read, judged and written. It is what Studio
saves and reloads, and what the CLI takes with `--rules`. The API key is never in it.

```json
{
  "version": 1,
  "name": "refusals",
  "input": { "format": "auto", "delimiter": null, "header": null, "recordPath": null,
             "columns": ["question", "answer"] },
  "classifier": {
    "kind": "classify",
    "server": "http://10.0.0.2:8000",
    "model": "jev-1",
    "text": "{question}\n{answer}",
    "premise": null, "hypothesis": null,
    "state": null, "questions": null, "answer": null,
    "batch": 32, "concurrency": 4, "timeoutSeconds": 120, "retries": 5
  },
  "before": [
    { "name": "empty answers", "when": { "all": [ { "field": "answer", "op": "empty" } ] }, "then": { "output": null } }
  ],
  "rules": [
    { "name": "refusal", "when": { "all": [ { "field": "label", "op": "equals", "value": "refusal" },
                                            { "field": "confidence", "op": ">=", "value": 0.8 } ] },
      "then": { "output": "refusals", "set": { "kind": "refusal" } } }
  ],
  "otherwise": { "output": "unsorted" },
  "outputs": {
    "refusals": { "format": "jsonl", "record": { "prompt": "{question}", "completion": "{answer}" }, "train": true },
    "unsorted": { "format": "csv", "record": null }
  },
  "block": { "rows": 100000, "megabytes": 256 }
}
```

- **input** — `format` is `auto`, `csv`, `tsv`, `jsonl` or `json`. `auto` detects (below). `delimiter` and
  `header` (true/false) override detection for delimited text. `recordPath` names the array inside a JSON
  document when the rows are not the top-level array (`data.items`). `columns` is what detection found
  when the rules were made; a file whose columns lack one the rules use is refused before any request.
- **classifier** — `kind` is `classify`, `decisions` or `none` (part G: no server, no model, no request; the rules
  sort on the columns alone).
  - `classify`: `text` (one input), or `premise` and `hypothesis` (a pair). Each is a template.
  - `decisions`: `state` is a template (a string state) or a list of column names (an object state of
    those columns); `questions` is the request's `questions` verbatim; `answer` names the question whose
    answer is the row's label.
  - `batch` rows a request (classify only; decisions is one row a request), `concurrency` requests in
    flight, `timeoutSeconds`, `retries` (exponential back-off; 4xx other than 408/429 is not retried).
- **Templates** — `{column}` is the row's value as text; `{{` and `}}` are literal braces; an unknown
  column is an error when the rules load, not at row one million.
- **The decision of a row** — `label` (classify: the highest score; decisions: a `choice` answer's
  choice, a `noul` answer's `true`/`false` at 0.5, a `score` answer's legend entry nearest the score),
  `confidence` (classify: the highest score; decisions: the answer's `confidence`, or for `noul` the
  distance from 0.5 doubled), `score:<label>` (classify) and `answer:<question>` (decisions: every
  question's label is available, not only the one named by `answer`).
- **Conditions** — `when` is `{ "all": [...] }` or `{ "any": [...] }`; an empty or missing `when` is always
  true. A condition is `{ field, op, value }`. `field` is `label`, `confidence`, `score:<label>`,
  `answer:<question>`, a column name, or a measure of a column: `chars:<column>`, `words:<column>`,
  `lines:<column>` (part G). `op` is `equals`, `not-equals`, `in` (value an array), `contains`,
  `matches` (a regular expression), `not-matches` (part G), `empty`, `not-empty`, `>`, `>=`, `<`, `<=`. Text
  comparison ignores case; numeric operators on a value that is not a number are false.
- **before** — rules tried in order before the classifier is asked; they see columns only. The first that
  matches decides the row, and no request is made for it.
- **rules** — tried in order on the decision; the first that matches decides the row. **otherwise**
  decides the rest. `then.output` is an output's name, or null to drop the row. `then.set` adds or
  replaces columns (templates) before the row is written.
- **outputs** — `format` is `jsonl` or `csv`. `record` maps output field to template; null writes every
  input column, then `label` and `confidence`. `train: true` marks an output whose rows an in-flight run
  learns from; its record must give `text`, or `prompt` and `completion`. Optional, each only written when set
  (part G): `sample` (a share, more than 0 and at most 1, of the rows sent to the output that are kept, chosen by a
  hash of the row), `limit` (the most rows the output takes, with its held-out rows) and `heldOut`
  (`{ "share": 0.02, "by": ["question"] }`: that share of its rows go to the twin output `<name>-heldout`, same
  format and record, never trained on; rows with the same values in the `by` columns land on the same side).
- **block** — a block is closed at `rows` rows or `megabytes`, whichever comes first.
- **dedupe** (optional; absent or null: duplicates are not looked for) — rows that repeat an earlier row are found
  before the before-rules and the classifier, and cost no request (part E):

  ```json
  "dedupe": {
    "fields": ["question", "answer"],
    "normalise": { "case": true, "whitespace": true, "punctuation": false, "unicode": true },
    "exact": true,
    "fuzzy": { "enabled": true, "threshold": 0.9, "shingle": "words", "size": 3 },
    "output": "duplicates",
    "memoryMegabytes": 512
  }
  ```

  `fields` is a list of columns, or a template (text), or empty for every column. `normalise` ignores case, runs of
  white space (as one space, none at the ends), punctuation (removed) and Unicode forms (NFKC). `exact` and `fuzzy`
  say what is looked for (at least one); `fuzzy` may be written `true`. `threshold` 0.5–1 is the Jaccard similarity of
  the two texts' shingles; `shingle` is `words` or `chars`, `size` 1–16 of them. `output` null drops a duplicate (it is
  counted); an output's name writes it there with `duplicateOf`, `duplicateKind` and `similarity` (below). The defaults
  are those shown, with `fuzzy.enabled` false and `output` null. Written between `outputs` and `block`, and only when
  present, so rules without it save and hash as before.

**As built** (`ClassifyRules`, `RuleEngine`, `Template` in `src/Amql.Classify`; where the above was silent):

- **Reading and writing.** `Load`/`Parse` take comments and trailing commas; a property of the wrong type is an
  error naming it (`classifier.batch must be a whole number.`); unknown properties are ignored. `Save` writes every
  property in the order of the example above (indented, templates unescaped, through a temp file and a rename), so
  a load and save round-trips byte for byte. `delimiter` is one character, or `\t` / `tab`. A missing `otherwise`
  drops the row.
- **Hash** — SHA-256 (hex) of the compact canonical JSON **without** `name`, `block` and the classifier's `server`,
  `batch`, `concurrency`, `timeoutSeconds` and `retries`: those change how a run goes, not what it writes, so a
  resume may change them (and the CLI's overrides of them do not block a resume). `model` is in the hash. So is
  `dedupe`, except its `memoryMegabytes`: what is a duplicate changes what a run writes, so changing it refuses a
  resume (unless forced); the memory changes only how fast it goes. Part G's fields are all in the hash (`kind:
  none`, each output's `sample`, `limit` and `heldOut`, measures and `not-matches` in conditions): every one changes
  which rows go where. Rules without them write no trace of them, so they save and hash exactly as before (a test
  holds two golden hashes computed from the code before part G).
- **Fields.** `column:<name>` always means the column, for data with a column called `label` or `confidence`. In
  `set` and `record` templates a field is a decision field (`{label}`, `{confidence}`, `{score:x}`,
  `{answer:q}`), a value a rule's `set` gave, or a column; before-rules' templates take columns only. A template field
  name is trimmed (`{ a }` is `a`); `{}` and `{a{b}` are errors; a field with no value renders as empty.
- **Conditions.** `equals`, `not-equals` and `in` compare as numbers when both sides are numbers (`"10"` equals
  `10.0`), else as trimmed text ignoring case; a missing value equals only an empty one. `contains` ignores case;
  `matches` is a .NET regular expression, case-insensitive, with a one-second match timeout (a timeout is false).
  `empty` is a missing, null or blank value. A numeric operator's value may be a number or text that is one.
- **Decisions.** classify: `label` is the highest score's label whatever the problem type (multi-label and
  regression included); decisions: a `score` answer's label is the `legend` text of the level nearest the score;
  `answer` may be left out when there is one question.
- **Records.** `record: null` writes every input column (a `set` value replacing a column of that name, new ones
  after), then `label` and `confidence` (the decision's; a row a before-rule decided keeps the input's own `label`
  and `confidence`, if any). An input column named `label` or `confidence` is replaced by the decision's.
- **Validate(columns)** checks, each as a sentence naming what to change: version; input format and delimiter;
  classifier kind, server (an http/https address), input (text, or premise and hypothesis, not both, not half a pair),
  each template's braces and columns; decisions state (template or a non-empty column list of known columns),
  questions (an object per question with type choice/noul/score, instructions, choice criteria an object, score
  criteria a list), `answer` naming a question (or one question); batch 1–1024, concurrency 1–64, timeout > 0, retries
  0–20; each output's name (a plain folder name, not `failed`), format, non-empty record, a training output's
  `text` or `prompt` and `completion`, its record templates; each rule's conditions (a field; before-rules test
  columns only; `score:` only for classify, `answer:` only for decisions and only of a question; known columns; a
  known operator; a value where one is needed, a list for `in`, a number for `>`…, one value otherwise, a valid
  pattern for `matches`), its output (null or an output's name) and its `set` templates; `otherwise` the same; block
  rows ≥ 1 and megabytes > 0. With no columns given or in `input.columns`, columns are not checked.

## A. Core library: `src/Amql.Classify` (built)

Namespace `Amql.Classify`, `net11.0`, no project reference and no package (`System.Text.Json`, `HttpClient`,
`System.Threading.Channels` only), in `AMQL.slnx`. Studio, the CLI, the trainer and the tests take it. Tests:
`tests/Amql.Tests/Classify{Reader,Rules,Client,Pipeline}Tests.cs` (123 cases, a stub `HttpMessageHandler`, no model,
no GPU): `dotnet test tests/Amql.Tests --filter "FullyQualifiedName~Classify"`.

### Public API (what parts B, C and D call)

```
// Reading
record InputOptions { string Format = "auto"; char? Delimiter; bool? Header; string? RecordPath; static Auto }
class Row { IReadOnlyList<string> Columns; IReadOnlyList<string?> Values; long Ordinal; long Offset; string? Error;
            string? this[string column]; bool Has(string); IEnumerable<KeyValuePair<string,string?>> Pairs();
            Row(IReadOnlyList<string> columns, IReadOnlyList<string?> values, long ordinal = 0, long offset = 0, string? error = null) }
readonly record struct RowPosition(long Ordinal, long Offset)
class RowReader : IEnumerable<Row>, IDisposable
      { static RowReader Open(string path, InputOptions? options = null, RowPosition? at = null);
        string Format; char Delimiter; bool Header; bool Compressed; string? RecordPath; IReadOnlyList<string>? HeaderColumns;
        long FileBytesRead; long FileLength }
static class DataFormat { const int DetectBytes = 1 MiB;
        static DetectedData Detect(string path, int sampleRows = 50, InputOptions? overrides = null) }
class DetectedData { Path; Format; char? Delimiter; bool Header; string? RecordPath; bool Compressed; long FileBytes;
        bool Truncated; IReadOnlyList<DetectedColumn> Columns; IReadOnlyList<Row> Sample; InputOptions Options; JsonObject ToJson() }
record DetectedColumn(string Name, string Kind /* text|number|boolean|empty */, double FillRate)

// Rules
partial class ClassifyRules { const string Extension = ".classify.json"; const string FailedOutput = "failed";
        int Version; string? Name; InputSpec Input; ClassifierSpec Classifier; List<RuleSpec> Before; List<RuleSpec> Rules;
        RuleOutcome Otherwise; OrderedDictionary<string, OutputSpec> Outputs; BlockSpec Block;
        static ClassifyRules Load(string path); static ClassifyRules Parse(string json); static ClassifyRules FromJson(JsonObject);
        JsonObject ToJson(); string ToJsonText(); void Save(string path); ClassifyRules Clone(); string Hash();
        List<string> Validate(IReadOnlyCollection<string>? columns = null); static bool IsOutputName(string) }
class InputSpec { Format; string? Delimiter; bool? Header; string? RecordPath; List<string> Columns; char? DelimiterChar; InputOptions ToOptions() }
class ClassifierSpec { Kind; Server; Model; Text; Premise; Hypothesis; string? State; List<string>? StateColumns; JsonObject? Questions;
        string? Answer; int Batch = 32; int Concurrency = 4; double TimeoutSeconds = 120; int Retries = 5;
        bool IsDecisions; int RowsPerRequest; string? AnswerQuestion }
class RuleSpec { string? Name; ConditionGroup? When; RuleOutcome Then }
class ConditionGroup { bool Any; List<Condition> Conditions }
class Condition { static IReadOnlyList<string> Operators; string Field; string Op; JsonNode? Value }
class RuleOutcome { string? Output; OrderedDictionary<string,string>? Set }
class OutputSpec { string Format = "jsonl"; OrderedDictionary<string,string>? Record; bool Train }
class BlockSpec { long Rows = 100000; double Megabytes = 256; long Bytes }
class ClassifyRulesException : Exception
class Template { static Template Parse(string); static bool TryParse(string?, out Template?, out string? error);
        string Text; IReadOnlyList<string> Fields; string Render(Func<string,string?> value) }
class RuleEngine { RuleEngine(ClassifyRules); RuleMatch? Before(Row); RuleMatch Decide(Row, Decision); bool Trains(string? output);
        static RuleMatch Failure(Row, string error); static bool IsDecisionField(string); static string ColumnName(string) }
enum RuleStage { Before, Rules, Otherwise, Failed, Duplicate }
record RuleMatch(RuleStage Stage, int RuleIndex, string RuleName, string? Output, IReadOnlyList<KeyValuePair<string,string?>> Record)
        { DedupeResult? Duplicate }                                      // RuleEngine.Duplicate(Row, DedupeResult, output)
record RoutedRow(int Input, Row Row, Decision? Decision, RuleMatch Match, bool Train) { Output; Dropped; Failed; string? Field(string) }

// The classifier
class ClassifierClient { ClassifierClient(HttpClient, ClassifierSpec, string? apiKey);
        Task<IReadOnlyList<Decision>> DecideAsync(IReadOnlyList<Row>, CancellationToken = default);
        JsonObject ClassifyInput(Row); JsonObject DecisionsRequest(Row);
        TimeSpan BaseDelay = 0.5 s; TimeSpan MaxDelay = 30 s; Func<TimeSpan,CancellationToken,Task> Delay;
        int ConsecutiveFailedRequests; long Requests, FailedRequests, SuccessfulRequests; string? LastError;
        static string BaseUrl(string server);
        static Task<IReadOnlyList<ServerModel>> ListModelsAsync(HttpClient, string server, string? apiKey, CancellationToken = default);
        static IReadOnlyList<ServerModel> ParseModels(string json) }
record ServerModel(string Id, string? State, IReadOnlyList<string> Capabilities) { bool CanClassify; bool CanDecide }
class Decision { string? Label; double? Confidence; IReadOnlyDictionary<string,double> Scores;
        IReadOnlyDictionary<string,DecisionAnswer> Answers; string? Error; int? Status; bool Transient; bool Failed;
        string? Field(string name); static Decision Fail(...); static Decision FromClassifyResult(JsonNode?);
        static Decision FromDecisionsResponse(JsonNode?, string? answer) }
record DecisionAnswer(string Type, string? Label, double? Confidence, double? Value)

// The run
class ClassifyPipeline { ClassifyPipeline(ClassifyRules, IReadOnlyList<string> inputs, string folder, HttpClient, string? apiKey,
                                          ClassifyRunOptions? options = null);
        event Action<ClassifyLogEvent>? Progress; void RequestPause();
        Task<ClassifyResult> RunAsync(CancellationToken = default);
        IAsyncEnumerable<RoutedRow> RunRoutedAsync(CancellationToken = default);
        ClassifierClient Client; RuleEngine Engine; string Folder; ClassifyResult? Result;
        long InFlightLimit, InFlight, PeakInFlight;
        static List<string> Problems(ClassifyRules, IEnumerable<string> inputs);
        static Task<List<RoutedRow>> PreviewAsync(ClassifyRules, string path, int rows, ClassifierClient, CancellationToken = default) }
class ClassifyRunOptions { bool Resume; bool Force; long? Limit; int FailureLimit = 50; TimeSpan ProgressInterval = 2 s;
        TimeSpan CheckpointInterval = 30 s; int? RoutedBuffer;
        Action<RoutedRow>? Routed; Action<ManifestPosition>? Committing /* added by part B: see there */ }
class ClassifyResult { ClassifyRunState State; string? Reason; string? Error; string Folder; ClassifyCounts Counts;
        IReadOnlyList<BlockInfo> Blocks; double Seconds }
class ClassifyException : Exception

// Writing, the manifest, the log
class BlockWriter : IDisposable { (string runFolder, string output, string format, long maxRows, long maxBytes, int nextIndex = 0,
        IReadOnlyList<string>? columns = null); bool Write(record); void Flush(); BlockInfo? Seal(); void Reopen(BlockInfo);
        static void Commit(string runFolder, BlockInfo); static string BlockName(output, index, format); static string CsvField(string?) }
record BlockInfo(string Output, string File, long Rows, long Bytes)       // File relative to the run folder
class ClassifyManifest { const string FileName = "manifest.json"; static ClassifyManifest? TryLoad(string folder); void Save(string folder); … }
record ManifestInput(string Path, long Size, DateTime Modified); record ManifestPosition(int Input, long Ordinal, long Offset, long Rows)
class ClassifyCounts { long Read, Skipped, Decided, Dropped, Failed, ExactDuplicates, FuzzyDuplicates;
        SortedDictionary<string,long> Outputs, Labels }
record ClassifyLogEvent(string Kind) { Time; Read; Skipped; Decided; Dropped; Failed; Outputs; Labels; RowsPerSecond; BytesRead;
        BytesTotal; InFlight; Seconds; Output; File; Rows; Bytes; Message; Fatal; Reason; RulesHash; RulesName; Inputs; Resumed;
        JsonObject ToJson(); string ToLine() }
static class ClassifyLog { const string FileName = "classify.log.jsonl"; static ClassifyLogEvent? Parse(string line) }
class ClassifyLogReader { ClassifyLogReader(string path); List<ClassifyLogEvent> ReadNew() }
class ClassifyProgress { Started; RulesName; Read; Skipped; Decided; Dropped; Failed; Outputs; Labels; RowsPerSecond; BytesRead;
        BytesTotal; InFlight; Seconds; ClassifyEnd End; EndReason; LastEventTime; List<BlockInfo> Blocks; List<string> Errors;
        double Fraction; TimeSpan? Remaining; void Apply(ClassifyLogEvent); static ClassifyProgress FromLog(string path) }
enum ClassifyEnd { None, Paused, Finished, Stopped }
enum ClassifyRunState { NotStarted, Running, Paused, Finished, Stopped, Interrupted }
class ClassifyRunInfo { Directory; Name; State; RulesName; RulesHash; Counts; Inputs; Blocks; Started; Updated; Seconds; Reason;
        IEnumerable<string> BlockPaths(string output) }
static class ClassifyRuns { const string PauseFile = "PAUSE"; const string RulesFile = "rules.classify.json";
        static bool IsRun(string); static void RequestPause(string folder); static ClassifyRunInfo Describe(string folder, …);
        static List<ClassifyRunInfo> List(string parent, …); static bool IsBeingWritten(string path) }
```

### Reading

Any input may be a Hugging Face dataset (`hf://datasets/owner/name…` or its huggingface.co address). It is
expanded into its files, each pinned to the commit read, and they are streamed from the Hub by range as the
run goes. The input is never saved. See [hf-datasets.md](hf-datasets.md).

- `RowReader` reads bytes itself, so every row knows the byte offset after it and a reader opened `at` a
  `RowPosition` seeks there (a delimited file reads its header first). A `.gz` input (by its first two bytes, not its
  name) cannot seek: it is read from the start and rows before the ordinal are skipped. Text is UTF-8; a BOM is
  skipped.
- CSV/TSV: RFC 4180 over bytes. CRLF, LF or a lone CR ends a record; empty lines are skipped; text after a closing
  quote is kept; a quote that never closes runs to the end. A row with fewer fields than the header has nulls; extra
  fields are named `column<N>`. A header's empty name becomes `column<N>` and a repeated one gains `_2`, `_3`.
- JSONL: a blank line is skipped; a line that is not JSON becomes a row with `Error` set and its text in the column
  `line`, which the pipeline sends to `failed/` (never dropped).
- JSON document: the array is found by walking tokens (`Utf8JsonReader` with its state carried over refills), then
  each record is cut out with `TrySkip` over a buffer that grows to hold the largest record and parsed alone. With no
  `recordPath`, the top-level array, or for an object the first array reached through objects only (`data.items`).
- A record that is not an object (a string, a number) is one column, `value`.
- Parquet (`format: "parquet"`): each row is one record, assembled into a JSON object as for JSON lines
  ([hf-datasets.md](hf-datasets.md#parquet)). A position is the row's ordinal: a reader opened `at` one
  skips whole row groups to reach it.

### Detection (`DataFormat.Detect`)

A Parquet file (the `.parquet` extension or the `PAR1` magic) is read from its footer and first rows: up to 200
rows are sampled, and its columns are the top-level fields. Otherwise detection reads at most 1 MiB
(decompressed). `[` first → JSON; `{` first → JSON lines when the first line is a whole JSON value
and anything follows it (or the name is not `.json`), else a JSON document. Otherwise delimited text: the delimiter of
comma, tab, semicolon and pipe that gives the most of the first 200 records one field count of at least two (ties: the
higher count); `tsv` when it is a tab. Header: the first row's cells are all non-empty, non-numeric, non-boolean,
distinct and at most 64 characters, **and** the later rows are not like that: a column of numbers or booleans under it,
cells on average more than twice as long as the name in at least half the columns, or fewer than half of the later
rows looking like names themselves. Columns: kind `number`, `boolean`, `empty` or `text` over the sample (up to 200
rows), fill rate the share of rows with a non-blank value; for JSON the union of keys in order of first appearance.
`overrides` pins format, delimiter, header and record path.

### The classifier (`ClassifierClient`)

Response shapes, read from the server code (not guessed):

- `POST /v1/classify` (`ServerApp.Classify`, src/Amql.Server/ServerApp.cs:787; each result from
  `ClassificationService.Classify`, src/Amql.Cli/Classification.cs:132): an input that is an array whose first element
  is an object is a batch, and the reply is an **array** of results — except that **one** result comes back as a bare
  object (`results.Count == 1`). The client always sends an array of objects and accepts either. A result is
  `{ "input": {"text"} | {"premise","hypothesis"}, "label" (single-label) | "labels" (multi-label) | "value"
  (regression), "scores": { label: number, … in label order }, "logits": [...], "problem_type", "pooling": { "kind",
  "last_non_pad", "token_index", "tokens", "truncated" }, "template" (pairs only) }`. The row's label is the highest
  score's (the first of equals) and the confidence that score, whatever the problem type.
- `POST /v1/decisions` (`ServerApp.Decisions`, ServerApp.cs:661; the body from `Decisions.Decide`,
  src/Amql.Cli/Decisions.cs:199): `{ "model", "answers": { id: answer }, "usage": { "input_tokens", "output_tokens" } }`;
  choice `{ "type":"choice", "choice", "probabilities": {option: p}, "confidence" }` (Decisions.cs:368), noul
  `{ "type":"noul", "noul": p(true) }` (:417, no confidence), score `{ "type":"score", "score", "confidence",
  "legend": {"0": text, …}, "probabilities": {"0": p, …} }` (:446). A refused request is a 422
  (`DecisionRequestException`). The jevai envelope `{ code, message, data }` (`/api/v1/decisions`) is also read.
- Errors (`ServerApp.WriteError`, ServerApp.cs:2533): `{ "error": { "message", "type", "param", "code" } }`; the
  client reports `"<status> <message>"`. A classify input that tokenises to nothing throws
  `ClassificationRequestException`, which the server has no handler for: it is a **500** for the whole request.
- `GET /v1/models` (ServerApp.cs:298, `ModelJson` :345): `{ "object":"list", "data": [ { "id", "object", "created",
  "owned_by", "capabilities": [...], "state", "in_flight", "error"?, "container", … } ] }`. `capabilities` holds
  `classification` for `/v1/classify` and `decisions` for `/v1/decisions` (`CapabilityNames`, :522); `state` is
  loaded, unloaded, loading, unloading, waiting or failed. `ListModelsAsync` returns id, state, capabilities and
  `CanClassify` / `CanDecide`.

Retries: a request is tried `retries` more times, waiting 0.5 s doubling to at most 30 s (or the server's Retry-After
when longer), after no connection, a timeout, 408, 429 or any 5xx. Any other 4xx is not retried. A **batch** that
gets a 500, another 4xx, or a reply that does not fit (wrong count, a result without scores) is not retried as a
whole: its rows are asked one at a time, so the one bad row fails and its neighbours do not. The client never
throws for a failed request; each row's `Decision` carries the error and whether it looks transient (no connection,
timeout, 408, 429, 502, 503, 504).

### The run (`ClassifyPipeline`)

reader (one thread: inputs in order as one stream, before-rules, items of one request's rows) → unbounded work
channel → `concurrency` workers → completion channel → reorder by item number → rules → block writers, and for
`RunRoutedAsync` a bounded channel to the caller. A semaphore of `concurrency × 4` items, taken by the reader before an
item and given back when the router has written it, bounds rows in flight to `batch × concurrency × 4`
(`InFlightLimit`; decisions: `concurrency × 4`); `RunRoutedAsync`'s channel (default `batch × concurrency` rows) makes a
slow caller hold the router and so the reader. Rows a before-rule decides travel in the same items (no request for
them) so the order holds.

- **Failures.** A row whose request failed for a transient reason is asked again in rounds, the item keeping its
  slot: while no request anywhere succeeds the rounds go on, and once others succeed it gets two more rounds, then
  it fails. Rows that fail for good (or cannot be read) go to `failed/` with every input column and `error`. Every
  request that fails after its retries counts towards the failure limit (50, `FailureLimit`), and any success resets
  it; at the limit the run stops: the item that reached it and everything after it is not routed, the folder is
  committed with `stopped` set, and `RunAsync` returns `Stopped` with `Error` ("The classifier failed 50 requests in
  a row (the last: …)"); `RunRoutedAsync` throws `ClassifyException` with that message after the last row it could
  hand over. Rows of the failing requests are therefore not put in `failed/`: a resume asks for them again.
- **Commits.** When a block fills (at the row that fills it), every `CheckpointInterval` (30 s), at a pause, a stop
  and the end: each open block is flushed and fsynced, full ones are sealed, the manifest is rewritten (temp, fsync,
  rename) with the position after the last routed row, the counts, the sealed blocks and each **open** block's file,
  rows and bytes; then the sealed blocks are renamed from `.tmp` and logged. A crash loses only the rows after the
  last commit, which a resume reads and classifies again: the resume truncates each open `.tmp` to the bytes the
  manifest counted, deletes any `part-*.tmp` it does not know, and renames a block the manifest closed whose rename
  did not happen. Nothing is written twice.
- **Pause** (`RequestPause()`, or a `PAUSE` file, polled every 250 ms): the reader stops; what is in flight is
  decided and written; **every** open block is closed (also the partly filled ones); the manifest says paused; the
  PAUSE file is deleted. `Limit` pauses the same way after that many rows read in the session (reason "the row limit
  (N) was reached"). Cancelling the token stops sooner: rows decided but not yet in order are dropped (not written),
  open blocks are synced and stay open, the manifest says `stopped: "stopped"`.
- **Resume** (`Resume = true`): refused with a `ClassifyException` when the rules hash, the number or paths of the
  inputs, or an input's size or last write time differ, unless `Force`. A finished run returns `Finished` at once. A
  new run (no `Resume`) in a folder with a manifest is refused. Before anything is asked, `Problems(rules, inputs)`
  (detection of each input, then `Validate` with its columns) must be empty, else `ClassifyException` lists them.
- **Progress**: `Progress` is raised for every log line. Counts are totals for the folder, carried over resumes.
  `BytesRead` is the bytes of earlier inputs plus the current file position (of the compressed file for .gz);
  `RowsPerSecond` is over the last progress interval.
- `PreviewAsync` reads the first rows of one input, asks for the ones no before-rule decides, and returns what the
  rules make of them, writing nothing (for `classify preview`).

### Writing and the folder

```
<out>/manifest.json        version, rulesHash, rulesName, started, updated, finished, paused, stopped (reason or null),
                           seconds, inputs [{path, size, modified}], position {input, ordinal (next row), offset, rows},
                           counts {read, skipped, decided, dropped, failed, exactDuplicates, fuzzyDuplicates,
                           outputs{}, labels{}}, dedupe (exact | fuzzy | exact+fuzzy, or absent),
                           blocks [{output, file, rows, bytes}], open [{output, file, rows, bytes}], columns {output: [...]}
<out>/rules.classify.json  the rules as run (rewritten by each session)
<out>/classify.log.jsonl   kind: start | progress | block | error | paused | finished | stopped
<out>/<output>/part-000000.jsonl (.csv), part-000001…   (.tmp while open)
<out>/failed/part-000000.jsonl
<out>/PAUSE
<out>/dedupe/              the duplicates state (part E), when the rules look for them
```

- `skipped` counts rows a before-rule decided (whatever its outcome); `decided` rows the classifier decided; `dropped`
  rows sent to no output (by a before-rule or a rule); `failed` rows in `failed/`; `labels` decided rows by label.
  A duplicate counts in `exactDuplicates` or `fuzzyDuplicates` (not in `skipped`, which is the before-rules'), and when
  dropped also in `dropped`. The log's start and progress lines carry the two counts when the rules look for duplicates.
- JSONL blocks write each record as an object of its fields in order, every value a string or null (a number from
  the input is its text). CSV blocks take their columns from the first record the output ever gets, kept in the
  manifest across sessions, with the header in every block; a later record's field not among them is not written
  (with `record` set every record has the same fields; with `record: null` and JSON inputs whose keys vary, use JSONL).
- The log is held open while the run goes (`ClassifyRuns.IsBeingWritten` is how `Describe` tells Running).
  `Describe(folder)`: Running (log open), else Finished, Paused, Stopped (`stopped` set) or Interrupted (none of
  these: killed). Every state but Finished can be resumed.

## B. CLI and in-flight training (built)

```
amql-cli classify detect <file> [--rows 50] [--json]
amql-cli classify models --server <url> [--api-key <key>] [--json]
amql-cli classify preview --rules <file> --data <file> [--rows 20] [--server <url>] [--model <id>] [--json]
amql-cli classify run --rules <file> --data <file> [--data <file> …] --out <folder>
                      [--resume] [--force] [--limit <rows>] [--server <url>] [--model <id>]
                      [--batch <n>] [--concurrency <n>] [--block-rows <n>] [--block-mb <n>] [--no-dedupe]
amql-cli train <container> --data <plain file> … --classify <rules file> --steps <n> --out <run>
                      [--classify-server <url>] [--classify-model <id>] [--classify-ahead <sequences>]
                      [--classify-batch <n>] [--classify-concurrency <n>] [--classify-api-key <key>]
```

`src/Amql.Cli/Program.Classify.cs` (the four commands), `Program.TrainClassify.cs` (the training options),
`SequenceStore.cs` and `ClassifiedStream.cs` (the in-flight data); `ISequenceStream` and the trainer's hook in
`src/Amql.Train/Training/SequenceStream.cs` and `Trainer.cs`. `classify <container>` (a classifier run in this
process) is unchanged: the four words above are the data commands unless a container directory has that name.
Tests: `tests/Amql.Tests/CliClassifyTests.cs` and `TrainClassifyTests.cs`.

### The commands

- **The key** is `--api-key` (train: `--classify-api-key`) or `AMQL_CLASSIFY_API_KEY`. It is sent as a bearer token
  and nowhere else: not printed (the resume line printed by `run` drops it), not in `run.json`, the rules as run, the
  manifest or the logs (the tests search every file written).
- **Overrides** — `--server`, `--model`, `--batch`, `--concurrency`, `--block-rows`, `--block-mb` replace the rules
  file's values for this command (`preview` takes `--server` and `--model`); `run` saves the rules as run into the
  folder. `--model` is in the rules' hash, so changing it on a resume needs `--force`; the others are not.
- **`--no-dedupe`** runs the rules without their `dedupe` block (and saves them so). It changes the rules' hash: a
  run started with it resumes with it, and one started without it refuses it unless forced.
- **Problems first** — `preview` and `run` check the rules against every data file (`ClassifyRules.Validate` and
  `ClassifyPipeline.Problems`) before any request and print every problem, one a line, as a usage error (exit 2).
- **Exit codes** — 0 finished; 0 paused (the limit, Ctrl+C once, or a `PAUSE` file), with the command to resume;
  1 stopped (the failure limit, or Ctrl+C twice: committed at once, open blocks left open, resumable); 2 a usage
  error.
- `run` prints a progress line at every progress event of the pipeline (2 s): rows read, share of the bytes,
  rows a second, per-output counts, dropped, failed, in flight; a line per block written and per error logged; and
  at the end the state and reason, the counts, rows and blocks per output (marked `(trains)`), labels and time.
  With `dedupe`: a `dedupe:` line at the start (`exact, and fuzzy at 0.9 (3 words) on question, answer; duplicates
  dropped; 512 MB`), `duplicates N exact M fuzzy` on each progress line, and at the end `duplicates: 120 exact, 34
  fuzzy (dropped; no request made for them)`.

**`detect --json`** prints `DetectedData.ToJson()`:

```json
{ "path", "format": "csv|tsv|jsonl|json", "delimiter": "," | null, "header": true, "recordPath": null,
  "compressed": false, "fileBytes": 123, "truncated": false,
  "columns": [ { "name", "kind": "text|number|boolean|empty", "fillRate": 0.97 } ],
  "sample": [ { "<column>": "value" | null, … } ] }
```

Without `--json`: the file and size, the format (delimiter by name, header or not, record path), the columns
with kind and fill, and the first five sampled rows.

**`models --json`** lists only the models that can classify or decide:

```json
{ "server": "http://10.0.0.2:8000",
  "models": [ { "id": "jev-1", "state": "loaded", "kinds": ["classify"], "capabilities": ["classification"] } ] }
```

`kinds` holds the rules' `classifier.kind` values the model serves (`classify` for the `classification`
capability, `decisions` for `decisions`); `state` is the server's (loaded, unloaded, …). An unreachable server or
a refusal (401) is a usage error naming it.

**`preview --json`**:

```json
{ "rules": "refusals", "rulesHash": "<sha-256 hex>", "data": "<full path>",
  "rows": [ {
      "row": 1,                                   // 1-based row number in the file
      "columns": { "question": "…", "answer": "…" },
      "readError": null,                          // a JSON line that could not be read
      "decision": null | { "label", "confidence", "scores": { label: n } | null,
                           "answers": { question: { "type", "label", "confidence", "value" } } | null, "error": null },
      "stage": "before|rules|otherwise|failed|duplicate",   // which part of the rules decided the row
      "duplicate": { "kind": "exact|fuzzy", "input": 0, "row": 12, "similarity": 0.93 } | null,  // row from 1
      "rule": "refusal" | null, "ruleIndex": 0 | null,   // for before and rules
      "output": "refusals" | "failed" | null,      // null: dropped
      "train": true,
      "record": { "prompt": "…", "completion": "…" } | null } ],   // null when dropped
  "counts": { "read", "skipped", "decided", "dropped", "failed", "exactDuplicates", "fuzzyDuplicates",
              "outputs": {}, "labels": {} } }
```

The preview dedupes within the rows it previews, in memory (nothing is written).

A row a before-rule decides has `decision: null` and asks nothing. Without `--json`: a table of row, label,
confidence, rule, output and the record (clipped), with any error under its row.

### In flight

With `--classify`, the `--data` files are plain data. Rules are loaded, `--classify-server` and `--classify-model`
applied, and checked against the data before anything is loaded: an output marked `train` is required, no output may
be called `sequences`, and every problem of `ClassifyPipeline.Problems` is listed. Refused, each in a sentence:
`--epochs` (the number of rows the rules keep is unknown until the classifier has seen them all), no `--steps`,
`--teacher`, `--tp`/`--tp-local` (the classification and its store run in this process), `--data-mix`, a
`--classify-*` option without `--classify`, `--classify` added on a resume, and a new run whose `classified/` folder
already holds data from a start that never reached a checkpoint. Not on a remote server yet: the server's training
routes refuse `--classify` (it is not among `TrainingRoutes.AllowedOptions`: "'--classify' is not an option a client
may pass").

```
<run>/run.json                     … "classify": { "rules": "<full path>", "rulesHash", "server", "model", "batch",
                                                   "concurrency", "ahead" }   (overrides null when not given)
<run>/classified/                  a classification run folder as `classify run` writes it (manifest, rules as run,
                                   classify.log.jsonl, every output in blocks, failed/)
<run>/classified/sequences/        sequences.bin   each sequence: int32 n, n int32 tokens, n bytes learned (0/1)
                                   offsets.bin     int64 start of each sequence: position p at byte 8p
                                   index.json      sequences, dataBytes, rows, kept, dropped, failed, other, unusable,
                                                   last {input, ordinal}, finished, updated
```

- **Tokenising.** A row routed to a `train` output has its record (`text`, or `prompt` and `completion`) made into
  a JSON object and passed to `TrainExample`, the function `ReadTrainSequences` now calls for each JSONL line
  (extracted from it; what `ReadTrainSequences` returns is unchanged): `--eos`, windows of long text, a long prompt
  cut at its start. A row whose completion is empty or longer than `--seq-len` is counted `unusable` and noted
  (`classify-note` lines, the first 20), not fatal; a sequence of fewer than two tokens is left out (it has nothing
  to learn, and `BatchOf` cannot pad an empty one). The test compares the two paths with a real tokenizer.
- **The store** (`SequenceStore`) is two append-only files and an index rather than blocks: a fixed-width offsets file
  finds any position with one read, so the shuffled epochs read single sequences without a search. Reads go through
  an LRU of pages (256 sequences, 8 pages), so memory does not grow with the data. Only committed sequences can be
  read. Opening cuts both files back to what the index committed.
- **The trainer** (`Trainer(model, state, ISequenceStream stream, eval, outDir, log)`). Epoch 0 takes the positions
  in arrival order; when the stream reports its total and the cursor reaches it, every later epoch is
  `EpochOrder(total, seed, epoch, one group)` over the positions. `TrainState.Epoch` and `Cursor` are reused (in epoch
  0 the cursor is the next position), so no field was added and old checkpoints load. Before each step the trainer
  asks the stream for the positions the step reads and waits for them (or the total), 250 ms at a time, checking for a
  pause; the step's time does not include the wait.
- **Back-pressure.** `--classify-ahead` (default 4096) is counted in training sequences: the router waits while the
  store holds that many or more past the last position training asked for, which holds the pipeline's reader (rows in
  flight stay within the pipeline's own bound). A pause or a stop lets it go. Rows the rules drop do not count, so a
  rule that keeps one row in a thousand still lets classification run ahead.
- **The data hash** of a classified run is `classify-` + the first 16 hex of SHA-256 over the rules' hash and each
  input's size and last write time, then `-<seq-len>`; no input is read to hash it.
- **`classify` lines** in `train.log.jsonl`, every 10 s, when the inputs are exhausted, and at the end of the session
  or a stop: `{ "step", "rowsRead", "kept", "dropped", "failed", "unusable", "sequences", "rowsPerSecond",
  "waitedSeconds", "finished", "exactDuplicates", "fuzzyDuplicates", "kind": "classify", "time" }` (the duplicates
  null when the rules do not look for them; duplicates are among `dropped`, since an output for them may not train). `rowsRead`, `kept` (rows that gave sequences),
  `dropped`, `failed`, `unusable` and `sequences` are totals over the run, resumes included (the store's counts);
  `rowsPerSecond` is since the previous line; `waitedSeconds` is the trainer's total wait in this session; `finished`
  is true once every row has been read. Printed as
  `classify  1200  48,000 rows  3,100 kept (3,240 seqs)  44,000 dropped  0 failed  1,900 rows/s  waited 0.0 s`,
  then `  duplicates 120 exact 34 fuzzy` when the rules look for them.
  `classify-note` lines: `{ "message" }`. The pipeline also writes its own `classified/classify.log.jsonl`.
- **The classifier stopping** (the failure limit, an input that cannot be read): the stream asks the trainer to pause
  with the reason (`the classifier stopped: …`); the trainer finishes its step, saves and stops; the command prints
  the reason and the resume command and exits 1. `--resume` (with `--classify-server` if the server moved) continues.
  A run that ends (its steps done, a pause, Ctrl+C) pauses the classification, committed; a run that finishes before
  the inputs are exhausted leaves `classified/` paused there.
- **`--classify-batch`, `--classify-concurrency`** override the rules' `classifier.batch` (1–1024) and
  `classifier.concurrency` (1–64) for the run (train's own `--batch` is the training batch). They are not in the rules'
  hash, so a resume may change them, as it may `--classify-server` and `--classify-ahead`.
- **Resume** reads the rules path, overrides and read-ahead from `run.json`; a changed rules file or input is refused
  by the data hash unless `--force`, which also forces the pipeline.

**The three durable writes and their order.** The library has two hooks for this (`ClassifyRunOptions.Routed` and
`Committing`, added to part A; see below), and the store is driven by `RunAsync` with them rather than through
`RunRoutedAsync`, whose channel would hold rows the manifest counts but the store has not seen.

1. A routed row reaches the store on the pipeline's router, in input order, before any commit that counts it.
2. At each pipeline commit, `Committing` runs before the manifest is written: the store syncs its files and rewrites
   its index; then the manifest is written. So the manifest never counts a row the store has not committed.
3. The trainer reads committed sequences only: when it asks for positions appended but not committed, the store
   commits first. A trainer checkpoint is written after its reads, so its position never passes the store's.

The store is therefore never behind the manifest or the checkpoint. It may be ahead of the manifest (it committed for
training after the manifest's last commit); a resume then skips that many rows as the pipeline routes them again,
checks that the last skipped row is the row the store saw last (input and ordinal), and stores nothing twice: the
pipeline rewrites those rows into its own outputs once, from its manifest. A crash loses at most what came after the
last commit of each: the store's tail (cut on open, re-read by the pipeline), the pipeline's rows after its manifest
(classified again), and training after its checkpoint (trained again on the same positions).

Tested (`TrainClassifyTests`, stub server, the tiny synthetic model on the CPU): a crash before the store commits,
between the store's commit and the manifest, and after training made the store commit past the manifest; each resumed
holds the same sequence at every position as an unbroken run and writes every row exactly once. The store alone:
uncommitted rows and torn tails are cut on open; an index that counts more than the files hold is refused. The trainer:
a stream delivering a list in the order of the list trainer's first-epoch shuffle trains bit-identically to that list
trainer for its first epoch and, from the second, to a list trainer over the arrival order (same losses, gradient
norms and weights); a run paused and resumed, and one that crashed after a checkpoint and resumed from it, end with
the losses, positions and weights of an unbroken run, through the end of classification into the shuffled epoch; the
read-ahead holds classification at exactly `ahead` sequences past what training asked for; a classifier that stops
pauses the run with a checkpoint and the reason, and a resume against a working server finishes it.

**The trainer's change.** A second public constructor taking an `ISequenceStream`, a field for it, and three private
members (`TakeStream`, `WaitForStream`, the `StreamSequences` list view through which `BatchOf` reads positions). In the
existing code: the constructor's empty-list check also admits the stream's view; `Take` starts with
`if (_stream is not null) return TakeStream(…)`; `Run` refuses a stream with `Batches` (on-policy) and, before each
step, `if (_stream is not null && !WaitForStream(pause)) break;`. With the list constructor `_stream` is null and every
added line is a test of it that falls through: the run executes the code it executed before (the existing training
tests pass unchanged).

**Library change (part A).** `ClassifyRunOptions.Routed` (`Action<RoutedRow>`, called on the router for each routed
row after it is written and counted and before any commit that includes it; it may block, which holds the run) and
`ClassifyRunOptions.Committing` (`Action<ManifestPosition>`, called at each commit after the blocks are synced and
before the manifest is written). Tested in `ClassifyPipelineTests.Routed_AndCommitting_SeeEveryRowBeforeTheManifestCountsIt`.

## C. Studio: the Train page (built)

Files: `src/Amql.Gui/Training/TrainingModel.cs` (settings, arguments, problems, the log line, descriptions; UI-free),
`Training/TrainingHistory.cs` (snapshots; UI-free), `Services/SettingsHistory.cs` (the generic history the Classify
page uses too; UI-free), `Training/TrainingClassify.cs` (server and model lists for both front ends),
`Training/TrainingSession.cs` (resolving the server, the key, recording), `Pages/TrainPage.xaml(.cs)`,
`Tui/TrainPageTui.cs`. Tests: `tests/Amql.Tests/StudioTrainingClassifyTests.cs`, `StudioSettingsHistoryTests.cs`.

- **Settings** — `TrainingSettings.Classify` is a `ClassifyTrainingSettings`: `Enabled`, `Server` (a
  `ClassifierServers` id, or an http(s) address), `Model`, `RulesFile`, `ReadAhead` (4096), `Batch` and
  `Concurrency` (null: the rules file's own). `ServerUrl` is not saved: the session layer
  (`TrainingSession.ResolveClassifier`) fills it from the id, so `TrainingModel.cs` needs no server list.
  `Clone()` copies it; settings saved before it existed (or with `"classify": null`) load with it off.
- **Arguments** — with `Enabled`, `TrainingArguments.Start` adds `--classify <rules>`, `--classify-server <url>`
  (the resolved address; left out when there is none), `--classify-model <id>` (when set) and
  `--classify-ahead <n>` (only away from 4096). The batch and
  concurrency overrides, when set, are passed as `--classify-batch` and `--classify-concurrency` (`train`'s own
  `--batch` is the training batch). The API key goes to the child process as
  `AMQL_CLASSIFY_API_KEY` (`CliRunner`'s environment), never on the command line; a resume of a run folder with
  `classified/` passes the key of the server the form has chosen.
- **Problems** (`TrainingArguments.ClassifyProblems`) — no rules file, a missing one, one that does not load;
  then the rules with the chosen server, model (and overrides, when passed) put over the file's own are checked
  by `ClassifyPipeline.Problems` against each data file's detected columns (or `Validate()` when none exists yet),
  every message passed through; no output marked `train`; no server, or an id Studio no longer knows; no model;
  read-ahead < 1, batch outside 1–1024, concurrency outside 1–64; epochs (the reason: how many rows the rules keep
  is not known until the classifier has seen them all); a teacher; a remote target; Devices set.
- **The log** — `TrainLogEvent` reads `rowsRead`, `kept`, `dropped`, `failed`, `rowsPerSecond`, `waitedSeconds`,
  `finished` from `classify` lines; `TrainingProgress` keeps the latest (a field a line leaves out keeps the
  earlier value) and `ClassifySummary` words them.
- **The card** — below on-policy distillation, a checkbox (ticking it also chooses Steps), then Server (from
  `ClassifierServers.Choices`, an address box for "a URL"), Model (an editable list from
  `ClassifierClient.ListModelsAsync`, kept to models that classify or decide, with refresh and a sentence on what
  was found or why the server could not be reached), Rules file (New, Open…, Edit… in `RulesEditorDialog` with
  the columns detected in the data files and saved back, Save as…) with `TrainingData.DescribeRules` under it,
  Read ahead, and the two overrides. With it on: the data label is "Plain data", each file is described by
  `TrainingData.DescribePlain` (detection: format, delimiter, header, columns, rows sampled, size), Epochs is
  disabled with the reason under it, the teacher card says the two cannot be combined, and the command line shows
  the options. The run card shows tiles: rows read, kept for training, dropped, failed, rows a second, trainer
  waited.
- **History** — `TrainingSession.History`, a `TrainingHistory` over `SettingsHistory<TrainingSnapshot>` in
  `%LOCALAPPDATA%\AMQL Studio\training-history.json` (beside `settings.json`), the newest 200. A
  `TrainingSnapshot` is the settings, `AutoName` and, with classification on, the rules file's text. Entries are
  recorded when a run starts here or on a server ("started run <name>", in `TrainingSession.Start`/`StartRemote`,
  so both front ends) and when the page is left or the app closes with the form different from the entry shown
  ("edited"; WPF: the page's `Unloaded` and `Application.Exit`; TUI: `Hidden` and `Dispose`). An automatic run
  name moving on is not an edit. A value equal to the newest entry is not recorded again. Earlier and Later (the
  page header; the TUI's History fields) step without recording, except that a form changed since the entry it
  shows is kept first as a new newest entry, and the step is taken from the entry it was made from (Earlier
  then loads that entry). Loading runs under the page's `_loading` guard; an entry whose rules text differs from
  the file asks: write it back, save under a new name (and use that file), or leave the file.

## D. Studio: the Classify page (built)

Files, all in `src/Amql.Gui`:

- `Classify/ClassifyModel.cs` (UI-free; the tests compile it): `ClassifyPageSettings`, `ClassifySnapshot`,
  `ClassifyRunRequest`, `ClassifyArguments`, `ClassifyPreview` (reads `preview --json`), `ClassifyStarters`,
  `ClassifyTrainOn`, `ClassifierServerList` (the server choices as data) and `ClassifyText` (rules, data and runs in
  words).
- `Classify/ClassifySession.cs` (UI-free; the tests compile it): the run, shared by both front ends.
- `Classify/ClassifySession.App.cs`: the app's launcher (amql-cli through `CliRunner`), `ClassifySession.Instance`,
  `ClassifyTools` (folders, detection, the model list, "Train on this") and `ClassifyHistory`.
- `Classify/ClassifierServers.cs`: `Choices()`, `Resolve(idOrUrl)` and friends over this computer's server and the
  remote servers.
- `Classify/RulesEditor.cs`, `Classify/RulesEditorDialog.cs` (desktop only).
- `Pages/ClassifyPage.xaml(.cs)`, `Tui/ClassifyPageTui.cs`.
- Tests: `tests/Amql.Tests/StudioClassifyTests.cs`.

**Navigation.** The page is "Classify" after Train in the desktop window's list (`MainWindow`) and in the text
UI (`Shell`, Alt+5; the pages after it moved down one, and `--page classify` opens it).
`MainWindow.OpenFresh(key)` and `Shell.OpenFresh(key)` show a page with what the settings now say (a kept desktop page
that implements `IReloadsSettings` reloads; any other is built again), which "Train on this" uses for the Train page.

**Settings.** `AppSettings.Classify` (`classify` in `settings.json`) is a `ClassifyPageSettings`:

- the data files and the rules file
- `RulesJson`, the working copy of the rules, so an edit not yet saved survives a restart
- the server choice (`local`, a remote server's id, or `url` with `ServerUrl`) and the model
- the runs folder (empty: `classify-runs` in the repository, else in the workspace) and the run name, with
  `AutoName` (false once typed)
- the per-run overrides: batch, concurrency, block rows, block megabytes, limit
- preview rows (20) and recent rules files (newest first, ten)

Settings saved before the page existed load with all of these at their defaults. A rules file is never changed
except by Save. The run gets the saved file when the working copy equals it, and otherwise a copy at
`%LOCALAPPDATA%\AMQL Studio\classify\working.classify.json`. Either way the run folder keeps its own copy.

**History.** `ClassifyHistory` is a `SettingsHistory<ClassifySnapshot>` in `classify-history.json` beside
`settings.json`. A snapshot is the whole configuration, with the rules' content, but not the recent files.

- **When an entry is recorded:**
  - "started run <name>" when a run starts
  - "edited" when the page is left (WPF `Unloaded`, TUI `Hidden`), opened rules replace the shown ones, or New
    rules are made, and the configuration differs from the entry shown
- **Stepping:** Earlier and Later (the header; the TUI's History rows) load an entry without recording. A
  configuration changed since it was shown is first kept as the newest entry.

**Arguments** (`ClassifyArguments`, after `amql-cli classify`):

| Action | Arguments |
|---|---|
| Run | `run --rules R --data F … --out O`, then `--resume`, `--force`, `--limit n`, `--server u`, `--model m`, `--batch n`, `--concurrency n`, `--block-rows n`, `--block-mb x`, each only when set |
| Preview | `preview --rules R --data F [--rows n] --json`; `--rows` only away from 20 |
| Detect | `detect F [--rows n] --json`; `--rows` only away from 50 |
| Models | `models --server u --json` |

The API key is given only in the environment (`AMQL_CLASSIFY_API_KEY`). It is never on a command line, in the
output box or in a log. Studio detects data in process (`DataFormat.Detect`) and lists models in process
(`/v1/models`, kept to models that classify or decide). It runs `preview --json` and `run` through amql-cli.
`ClassifyPreview.Parse` reads part B's preview shape:

- per row: `row`, `decision.label`, `decision.confidence`, `decision.error`, `stage`, `rule`, `output`, `record`
- a row sent to the `failed` output is shown as failed, with its error
- it also accepts a bare array and a few other field names

**The session.** `ClassifySession` starts `classify run`, or with `--resume` continues a run.

- **Resuming:** it uses the run folder's own rules copy and the inputs its manifest lists, and the key of the
  server whose address the run's rules name.
- **Following:** it reads `<out>/classify.log.jsonl` every 400 ms into `ClassifyProgress`.
- **Pause:** it writes the `PAUSE` file (`ClassifyRuns.RequestPause`).
- **Stop:** it kills the process, after asking.
- **When the process exits:** the end is found from the log, or from the manifest:
  - finished, or paused (exit 0)
  - stopped (on errors)
  - failed: everything amql-cli wrote to stderr is shown in full
- **Other runs:**
  - a run another process is writing (one left going when the app closed, or started in a terminal) is followed
    on opening the page
  - any run in the list can be shown
- **Closing the window** during a run this app started asks it to pause.

**The desktop page.** The header has Start, Pause, Resume and Stop, plus Earlier and Later with the history line.
Below it:

- **Run card:**
  - tiles for read, decided, failed, speed and time left
  - outputs and labels with counts, blocks written, the latest errors, and the message
  - after a finished or paused run, a "Train on <output>" button for each output marked `train`
  - amql-cli's output with the command line and Copy
- **Data:** files (add, remove, move), each detected, with the selected one's layout and its first 20 rows in a
  grid. The overrides (read as, delimiter, header, record path) are kept in the rules' `input`. The columns all files
  share become `input.columns` and the editor's columns.
- **Classifier:** the server (`ClassifierServers.Choices`, an address box for "another server"); the model
  (editable, listed from the server, refresh). Both are written into the rules' `classifier`.
- **Rules:** New (Sort by label, Keep or drop, or empty), Open, the recent list, Save and Save as. The file name
  has "changed, not saved" when the working copy differs. The `RulesEditor` is inline.
- **Preview:** rows to try. The grid shows row, label, confidence, rule, goes to, and record. Nothing is written.
- **Output:** run name, the folder it makes, and an Advanced expander with the overrides; the command line with
  Copy. Everything that stops a run is listed in words, and Start stays disabled until it is clear.
- **Runs:** the runs folder (change, open). Each run has a state dot and a summary, with Resume, Show/Follow,
  "Train on this" and Open folder.

**The rules editor** (`RulesEditor`, a `StackPanel` built in code; `RulesEditorDialog.Show` hosts it for the Train
page, and `RulesEditorDialog.ChooseStart` offers the starters) has these cards:

- **Classifier:** kind, input template(s) or the decisions' state and questions, the numbers.
- **Rules:** before-rules, rules and otherwise as ordered lists (add, remove, up, down), each with all/any
  conditions (field, operator, value) and an outcome (output or drop, record mapping).
- **Outputs:** name (renaming carries the rules with it), format, train, record.
- **Blocks:** blocks and failures.

An "Insert ▾" menu beside every template offers the columns, and the decision fields where they apply. Problems
(`Validate(columns)`, duplicate output names, values that do not parse) are shown in place, and nothing runs while
there are any.

**Starters** (`ClassifyStarters`):

- **Sort by label:** one rule and one JSONL output for each label, and `other` for the rest.
- **Keep or drop:** at or above a confidence (and optionally one label), the row goes to `keep`, marked `train`
  with `{text: <the classifier's text>}`; the rest are dropped.

Both validate clean against their columns (tested).

**Train on this.** This puts the output's closed blocks that exist on disk, in order, in place of
`AppSettings.Training.Form.DataFiles`, saves, and opens the Train page fresh. It does not switch on the Train page's
classification card: the blocks are ordinary JSONL.

**Text UI** (`ClassifyPageTui`). The tabs are:

- **Settings:**
  - History rows
  - data files with what detection found
  - read-as overrides
  - server, address and model (chosen from the server's list or typed)
  - the rules file, with Reload, Save, New (the same starters) and Recent
  - the problem count
  - run name and overrides, and the command line
- **Rules:** the path, a text summary (`ClassifyText.Summary`) and every problem. Rules are edited in the desktop
  window or by hand.
- **Preview:** a text table.
- **Runs:** Resume, Show/follow, Train on this, Runs folder, Refresh.
- **Output.**

There is no sample grid.

## E. Deduplication of input rows (built)

Rows that repeat earlier rows are found before the classifier is asked, so a duplicate costs no request. The stage
runs on the reader's side of the pipeline, one row at a time in input order, before the before-rules: which row of a
group is kept (the first) does not depend on timing, and a resumed run decides as an unbroken one would. The rules'
`dedupe` block is described with the rules file above.

Code: `src/Amql.Classify/Dedupe{Rules,Text,Hash,Bloom,Store,Signatures}.cs` and `Deduper.cs`; the stage in
`ClassifyPipeline` (reader, preview, commits), `RuleEngine.Duplicate`, the counts in `ClassifyCounts`,
`ClassifyLogEvent`, `ClassifyProgress` and `ClassifyRunInfo`. No package: the hashes are written here.

```
class Deduper : IDisposable { Deduper(DedupeSpec, string? folder);     // folder: <out>/dedupe; null: in memory (preview)
        DedupeResult Check(Row, int input); void Commit(); DedupeStats Stats; const string FolderName = "dedupe" }
enum DedupeKind { New, Exact, Fuzzy }
record struct DedupeResult(DedupeKind Kind, int Input, long Ordinal, double Similarity)   // what it repeats
```

### What is compared

The text of a row is its `fields` (each normalised, joined by U+001F so `ab|c` and `a|bc` differ), its template
rendered then normalised, or every column. Normalising: NFKC (`unicode`), lower case (`case`), punctuation removed
(`punctuation`, `char.IsPunctuation`), white space collapsed and trimmed (`whitespace`). A row that could not be read
is not compared. An empty text is compared exactly but not fuzzily.

### The cascade, as built

Each stage is cheaper than the next and passes on only what it cannot settle.

**Exact.**

1. **Bloom filter** (blocked: one 512-bit block a key, 7 bits, sized from a quarter of the budget, about 10 bits a
   key at its design load) over the 128-bit MurmurHash3 (x64_128, checked against SMHasher's verification value and
   published vectors) of the normalised text. "Not seen" is certain: most rows of mostly unique data stop here with no
   lookup. Past its design load the filter says "maybe" more often, which costs lookups, never a wrong answer.
2. **Fingerprint store**: every earlier row's hash and id (24 bytes), in an open-addressing table in memory (at most
   three quarters full, doubled while it fits its share of the budget), and beyond it in **sorted runs on disk**: the
   table is sorted by a mix of the hash and written as runs in 64 partitions (the hash's top 6 bits), with a fence
   (the first key of every 4 KiB block) kept in memory, so a lookup reads one block of each run of its partition,
   never a partition whole. Four runs of a level are merged into one of the next. A match with an earlier id is an
   exact duplicate. Equal 128-bit hashes are taken as equal texts (two different texts sharing all 128 bits is a
   chance of about n²/2¹²⁹; nothing checks further).

**Fuzzy**, on rows that are not exact duplicates:

1. **MinHash, 128 values**, of the row's shingles (`size` words, or characters; a text shorter than one shingle is
   one shingle), cut into **8 bands** of r values, r the largest with 1 − (1 − t^r)^8 ≥ 0.995 at the threshold t
   (t = 0.9: r = 6; 0.8: r = 3; 1.0: r = 16). Each band's 32-bit key is checked in the same Bloom filter: no earlier
   kept row with that band, no lookup.
2. **Band store** (the same disk-backed store; 8 bytes an entry: band key and signature slot): the rows sharing a
   band are the candidates.
3. **b-bit signatures**: one byte of each of the 128 values a row (136 bytes with the id) in `signatures.bin`,
   appended in 1 MiB writes and read one record at a time (positioned reads; the operating system's cache holds the
   hot part). The agreement of two signatures, corrected for one-byte collisions, estimates the Jaccard similarity; at
   or above the threshold the row is a fuzzy duplicate of the earliest such row.

Rows that are duplicates are not added as fuzzy representatives (a row is compared with the first of each group);
every row that is not an exact duplicate is remembered exactly (a fuzzy duplicate's exact repeat is an exact
duplicate of it).

**Memory per structure** (`memoryMegabytes` is the budget for these; the rest is files under `<out>/dedupe/`):

| Structure | Share of the budget | Per row |
|---|---|---|
| Bloom filter | ¼, allocated at the start | 10 bits a key at its design load (1 key a row exact, 8 more a fuzzy-kept row) |
| Fingerprint table | ¾ exact only; ¼ with fuzzy | 24 bytes an entry, 32–48 at the table's load (measured 36) |
| Band table | ½ with exact; ¾ fuzzy only | 64 bytes (8 entries) a kept row, 85–128 at load (measured 100) |
| Signatures | none (on disk) | 136 bytes on disk a kept row |
| Runs on disk | none | 24 bytes a row (exact), 64 a kept row (bands); fences 8 bytes per 4 KiB |

At 512 MB, about 6 million rows are held in memory exact only, and about 3 million with fuzzy, before the tables
spill. A table that doubles holds the old and the new one for the moment of the copy (1.5 times the table); the old
one is collected at once (the tables hold no references, so the collection is cheap), otherwise the runtime keeps it
on its large object heap long after.

### Where it runs and what it writes

- In `ClassifyPipeline`'s reader: `Check(row)` → a duplicate gets `RuleEngine.Duplicate` (`RuleStage.Duplicate`, rule
  name `duplicate`) and goes to `dedupe.output` or is dropped; anything else goes on to the before-rules. A duplicate is
  never sent to the classifier (the tests count the requests).
- The duplicates output's record is every column, then `duplicateOf` (`input:ordinal`, both from 0, of the kept row),
  `duplicateKind` (`exact` or `fuzzy`) and `similarity` (`1` for exact, the estimate to four places for fuzzy), then
  `label` and `confidence` (empty); or its own `record`, whose templates may use those three fields.
- The output for duplicates may not be marked `train`, and no output may be called `dedupe` while duplicates are
  looked for. `exact` and `fuzzy` both off is refused; so is a column that is not in the data.
- **Preview** dedupes within the previewed rows, in memory.
- **Counts**: `exactDuplicates`, `fuzzyDuplicates` in `ClassifyCounts` (the manifest, the result, `--json`), the log's
  start and progress lines (only when the rules look for duplicates, so `ClassifyProgress.Dedupe` knows), and the
  manifest's `dedupe` (`exact`, `fuzzy` or `exact+fuzzy`) for the runs list.
- **In flight** (`train --classify`) the same pipeline does it; the store counts the duplicates and the `classify` log
  and console lines carry them (part B).
- **Studio**: the rules editor's **Duplicates** card (off / exact / exact and nearly; compared on every column, these
  columns or a text; the four normalisation boxes; similarity, pieces of words or characters and their length; drop or
  an output; the memory), with help in the editor's voice. The Classify page's Decided tile and its TUI twin show the
  counts during a run, the runs list shows them, and the TUI's rules summary names the settings
  (`ClassifyText.Dedupe`). The Train page's Dropped tile, its TUI line and `TrainingProgress.ClassifySummary` show them
  (`TrainLogEvent.ExactDuplicates`, `FuzzyDuplicates`).

### Durability and resume

The state lives in `<out>/dedupe/`: `state.json`, `bloom.bin`, `signatures.bin`, `exact.journal-<n>` and
`bands.journal-<n>` (the entries of the in-memory tables, appended as rows are checked), `exact/` and `bands/` (the
runs and their `.fence` files).

- **Commit** comes before each manifest write, at the pipeline's checkpoint: the journals synced, the signatures
  written and synced, the Bloom filter's changed 64 KiB chunks written and synced, then `state.json` written to a
  temporary file, synced and renamed. The dedupe state is never behind the manifest; it may be ahead (rows read but not
  yet written when the manifest was), and a resume reads those rows again.
- **A row read again is never its own duplicate**: rows are identified as (input, ordinal), and a row matches only
  entries with a smaller id. Entries a crash left for rows that are read again hold exactly what reading them gives,
  so they decide nothing differently.
- **Opening** truncates each journal to its committed length and replays it into the table; deletes run files and
  journals the state does not name (a spill or merge the state never recorded); marks signature slots past the commit,
  and slots a written run may name though their record never reached the file, as never to be read or reused.
- **A spill** writes its runs and a new journal, then the state naming them, then deletes the old files.
- The settings (everything but the memory) are fingerprinted in `state.json`; a forced resume with other settings
  clears the folder and starts the dedupe state again from the resume position (rows before it are not remembered;
  that is what forcing means). A new run in a folder deletes any old `dedupe/`.

Tested (`ClassifyDedupeTests`, `ClassifyDedupePipelineTests`): a snapshot of the folder taken mid-way between commits,
at the pipeline's `Committing` hook (dedupe committed, manifest not), inside the dedupe commit (files synced, state not
replaced) and inside a spill (runs and journal written, state not naming them), each resumed: every output holds the
same records in the same order as an unbroken run, the counts are equal, and the resume asks only about rows after
the manifest's position. The deduper alone is also crashed at a spill and at a commit, reopened and fed again from the
last commit, and compared with an unbroken run row by row; a store is reopened through spills and merges.

### Measured

**Accuracy** (tests, printed by them):

- Exact: 120,000 rows, a fifth of them repeats of an earlier row (some in capitals, some with spacing changed), against a brute-force set, with a 512 MB budget
  and with 1 MB (spilling to disk: 3 spills, 73,728 entries in runs): all 23,985 duplicates found, nothing else, the
  same answers in both; the filter sent 23,985 (in memory) and 23,987 (1 MB) rows on to a lookup.
- Bloom filter (2 Mbit): no false negative; false positives 0.97% at its design load (the formula: 0.96%) and 64.4%
  at four times it (64.2%); the test allows 15% either side of the formula.
- Fuzzy, against brute-force Jaccard over every earlier kept row (3,000 rows of 100–140 words, half of them copies of
  an earlier row with 0–6 words changed, threshold 0.9, word 3-shingles): **recall 85.7%, precision 83.2%** (341 true,
  69 false positives, 57 missed); recall for pairs at 0.95 and above **99.4%** (161 of 162); only 7 of the 69 false
  positives are below 0.85. The errors are pairs near the threshold: the estimate from 128 one-byte values has a
  spread of about 0.027 at 0.9, so pairs within about 0.05 of the threshold go either way. Pairs well clear of it are
  decided correctly; this is not exact Jaccard and is not claimed to be.
- Keep-first: in memory, on disk with a 1 MB budget, and a second run over the same rows give identical decisions.

**Speed and memory** (`dedupe-bench`, a console outside the repo calling `Deduper` alone; 3,000,000 generated rows of
40–80 words, 8% exact repeats of an earlier row (half in capitals), 4% near repeats (one word changed), fields
`text`, fuzzy at 0.8 with word 3-shingles, a commit every 250,000 rows; one thread, the process held to 4 of the
machine's 64 logical cores at below-normal priority; Windows 11, .NET 11). Generating the rows alone runs
at 530,000 rows/s in a 61 MB working set; the deduper's own rate is with that time taken out.

| Mode | Budget | Rows/s (with generation) | Deduper alone | Peak working set | Structures | On disk | Found |
|---|---|---|---|---|---|---|---|
| exact | 512 MB | 284,000 | ~610,000 | 335 MB | 224 MB, all in memory | 192 MB (journal) | 219,003 exact |
| exact | 16 MB | 220,000 | ~380,000 | 93 MB | 16 MB; 2.75 M entries on disk, 7 spills | 68 MB | 219,003 exact |
| exact + fuzzy | 512 MB | 83,000 | ~99,000 | 713 MB | 481 MB, all in memory | 702 MB | 219,003 exact, 103,008 fuzzy |
| exact + fuzzy | 64 MB | 58,000 | ~65,000 | 153 MB | 61 MB; 18.9 M band entries on disk, 13 spills | 591 MB | 219,003 exact, 103,008 fuzzy |

The answers do not depend on the budget (same counts in memory and on disk). Exact repeats were 239,521 as made, of
which 219,003 repeat a row whose own text was made new (the rest copy a row that was itself a repeat, so are new);
near repeats likewise 120,094 made, 103,008 found at 0.8. The Bloom filter turned 2.78 million of the 3 million rows
away with no lookup at 512 MB; at 16 MB its "maybe" rose from 219,003 to 220,881. The fuzzy stage costs about 8 µs a row
on these texts and the exact one under 2 µs; a spilled lookup reads one 4 KiB block of each run of its
partition (2.7 million block reads for 3 million rows at 64 MB). The peak working set is the budget, the generator's
own 61 MB and, at 512 MB with fuzzy, the moment a 268 MB band table doubles from 134 MB.

### Changes from the design

- **MinHash banding instead of a SimHash band index.** A 64-bit SimHash at Jaccard 0.9 disagrees in about 10% of its
  bits, so 8-bit bands match too much (each lookup a 32nd of all rows) and wider bands miss too many. The banded index
  is over MinHash values (8 bands, rows per band from the threshold), and the second sketch is the b-bit MinHash
  signature, as designed.
- **Signatures read with positioned reads**, not memory-mapped: the same use of the operating system's cache, with no
  mapping to grow or remap as the file grows.
- **The threshold** is 0.5–1 (below 0.5 the bands find little); **fuzzy only** is allowed (`exact: false`), though it
  still remembers nothing exactly; exact fingerprints are kept for fuzzy duplicates too.
- **`duplicateOf`** is `input:ordinal`, both from 0 (the preview's JSON gives the row from 1).
- **The memory budget** is outside the rules' hash, so it can change on a resume; a quarter of it is the Bloom
  filter, allocated at the start.
- **The output for duplicates may not train**, and **`dedupe`** is reserved as an output name.

### Not built, not measured

- Nobody has looked at the Duplicates card, the tiles or the TUI lines: they build for both targets, and the
  UI-free parts (`ClassifyText`, `ClassifyPreview`, `TrainingProgress`) are tested.
- The benchmark is one run of each configuration on one machine, with generated text; real data with long
  boilerplate shared between different rows would make more fuzzy candidates than this.
- Very long runs (hundreds of millions of rows) are not measured: the Bloom filter past its design load and the
  number of runs per partition (merging keeps it logarithmic) are what would grow.

## F. Proposal: possible duplicates by meaning

**Status:** proposal, not built. For rows that say the same thing in different words, which no hash of
the text finds.

Embedding every row, sorting, and asking a model about neighbours is slow in the asking, not in the
embedding. The proposal keeps the model for the few pairs nothing cheaper can settle:

1. **Embed** each surviving row in batches (`POST /v1/embeddings`, which the server has). One request a
   batch; this is the only cost every row pays.
2. **Find candidates without comparing everything**: random-hyperplane bits of the embedding are a
   SimHash of meaning, so the banded index of part E finds rows whose embeddings are close, with no new
   index type. (A graph index such as HNSW finds more of them at a higher memory cost; worth it only if
   the banded index misses too many on a measured sample.)
3. **Settle by cosine where cosine is enough**: above an upper threshold a pair is a duplicate, below a
   lower one it is not. Neither asks a model.
4. **Ask only about the band between**: each remaining pair goes to the decision model as one question
   ("do these two rows say the same thing?", a `noul` answer), batched and cached per pair.
5. **Groups, not pairs**: confirmed pairs are merged with union-find, and one row of each group is kept.

What decides whether this is affordable is the share of rows that land in the band of step 4, which
depends on the data and the two thresholds. So the first thing to build is a measuring command: on a
sample, embed, index, and report how many pairs fall above, between and below, before any model is
asked. Unlike parts A to E this needs every row's embedding kept (on disk), and it is not streaming in
the strict sense: a row can only be compared with rows already seen, so the first of a group is kept,
as in part E.

## G. Preparing data without and beyond a classifier (built)

Parts A–E assume a model judges every row. Much of preparing pre-training data needs none: drop the empty and the
too long, dedupe, split off rows to check a run against, take a share, stop at a size. Part G does those with the
same rules file, the same streaming run, the same folders and the same resume, and says afterwards what a run
produced.

### Runs that need no model (`kind: "none"`)

`"classifier": { "kind": "none" }` asks nothing: no server, no model, no key, no request. Duplicates (part E), the
before-rules, the rules and `otherwise` still run, in that order, on the columns (`RuleEngine.DecideWithoutClassifier`:
the rules see columns and measures only, the decision is empty, the stage is `rules` or `otherwise`). Validation
refuses a condition on `label`, `confidence`, `score:` or `answer:` ("… tests label, but no classifier is asked (its
kind is none), so the rules can test columns only."), and a `{label}`-style field in a template the same way; it does not ask for a server, an input template, batch, concurrency, timeout or retries (any written are kept and
ignored). The reader decides each row as it reads it, so the work queue carries decided rows only, 256 to an item.

`amql-cli classify run`, `preview` and `train --classify` take such rules with no `--server`, `--model` or key: the
run header reads "no classifier (kind none): the rules see the columns only, and no request is made". Studio's
Classify page and its terminal twin hide the server and model for them and say what such a run does; the Train
page hides its server and model when the rules file chosen asks no classifier, and its problems stop asking for them.

### Held-out split with no leakage (`heldOut`)

An output's `"heldOut": { "share": 0.02, "by": ["question"] }` sends that share of its rows to a twin output,
`<output>-heldout`, written in the same format, record and blocks. Which side a row lands on is a function of the
row alone: the fraction `(Murmur3_128(key).H1 >> 11) · 2⁻⁵³` (seed `0x48454C44`) below the share. The key is the
`by` columns' text, normalised as part E normalises (the dedupe settings' `normalise`, or its defaults); with `by`
empty, the fields dedupe compares; with no dedupe, every column. So the split is the same on every run, in any
order and across any pause or crash, and rows that are the same after normalising (the near-duplicates part E would
fold) cannot sit on both sides. Validation: the share is more than 0 and less than 1; the twin's name must not be
another output's; `by` names columns of the data, never `label` and the like.

In flight, the twin is written and never trained on: only rows routed to the training output itself become
sequences. To measure a run's loss on them later, join the twin's blocks (they are JSON lines when the output is
`jsonl`) into one file and pass it as `--eval <file>` on a new run; `--eval` was not changed. Studio's "Train on
this" puts the output's blocks in the Train page's data and, when the twin has exactly one block, that block in the
held-out file; with several, it leaves the held-out file as it was and says so in the confirmation ("join the blocks
into one file … or make the run's blocks larger"), since the Train page takes one held-out file.

### Caps and sampling (`sample`, `limit`)

`"sample": 0.1` keeps that share of the rows sent to an output, chosen by a hash of the same key (seed `0x53414D50`,
a different one, so sampling and holding out are independent); the rest are counted as `unsampled` and dropped.
`"limit": 50000` caps the rows the output takes, its held-out rows included; later rows for it are counted as
`overLimit` and dropped. The order, chosen so each number means one thing, is: **sample, then limit, then
held-out**: a limit counts kept rows, and the held-out share is a share of what the output actually holds.

When every output has a limit and each is full, nothing more could be written, so the run stops reading and
finishes early: the manifest's `endedEarly` and the finished log line say "every output reached its limit, so the
rest of the data was not read", and the totals print it. An output without a limit keeps the run reading.

Validation: `sample` more than 0 and at most 1; `limit` at least 1. All three are in the rules' hash (a different
sample, limit or split writes different rows, so it refuses a resume unless forced).

### Length and shape (`chars:`, `words:`, `lines:`, `not-matches`)

A condition's field may be `chars:<column>` (Unicode characters, a surrogate pair is one), `words:<column>` (runs of
non-white space) or `lines:<column>` (a CRLF is one break; a last line without one counts; empty is 0). They are
numbers: `equals`, `not-equals`, `in` and the comparisons apply; `contains`, `matches` and `empty` are refused with
the list of operators that do. They work in before-rules, rules and templates (`{chars:answer}`). `not-matches` is
`matches` negated (a pattern that times out is false for both). No tokens: a tokenizer would tie the rules to one
model.

### Report (`classify report`, `report.json`)

At the end of every session (finished, paused or stopped) the run writes `report.json` beside the manifest, and
`amql-cli classify report <run folder> [--json]` prints it (or builds it from the manifest of a run still going).
It holds, per output and per held-out twin: rows, bytes, blocks, the share of all rows read, `unsampled` and
`overLimit`; the labels; exact and fuzzy duplicates; failed rows; rows dropped by each rule (`droppedBy`, counted in
the manifest's counts by rule name); and per output, for each record field, the length in characters: min, max
(exact) and median and p95 (from a sample). The sample is a bottom-k of 512 rows per output keyed by a hash of
(input, ordinal), so it is bounded, the same whatever order rows are written in, and kept in the manifest
(`lengths`), so a resumed run reports exactly what an unbroken one does. Studio's Classify page shows the report of a
finished or paused run under "What the run produced"; the terminal twin's Runs tab has a Report button.

### What the files gained

- manifest `counts`: `unsampled`, `overLimit` (output → rows) and `droppedBy` (rule name → rows), always written;
  the manifest: `endedEarly` (null or the reason) and `lengths` (the report's sample).
- the log's progress and finished lines: `unsampled`, `overLimit`, `endedEarly`.
- `preview --json`: each row's `fate` (`written`, `heldOut`, `unsampled`, `overLimit`) and the `intended` output.

### Tests

- `ClassifyPrepareTests`: none needs no server and its rules see columns only; a none run sorts and dedupes with a
  handler that throws on any request; old rules' hashes unchanged (two golden hashes from the code before part G) and
  the new fields round-trip and change the hash; each validation sentence; held-out by key, stable across input order
  and never trained on; sample and limit counts; early finish; a crash at request 90 then resume equal to an unbroken
  run in counts, ids, lengths and report; measures and conditions on them; the report and its bounded, order-free
  sample.
- `CliClassifyTests`: `run`, `preview --json` and `report` (text and `--json`) with none and no server.
- `StudioClassifyTests` and `StudioTrainingClassifyTests`: "Train on this" with one and with several held-out blocks;
  the summary lines; the Train page's problems and rules description for none.
- `TrainClassifyCommandTests`: the whole `train --classify` command on the tiny Qwen fixture (encoded into a
  container), on the CPU, with a stub classifier and with none: an unbroken run against one paused after its first
  step (the session limit) and resumed: the same stored sequences, losses, output rows, counts and held-out twin, and
  `classify` lines in the log. With the stub, the pause comes part-way through the data. With none it does not: the
  reader decides rows as it reads them, 256 to an item, and a pause stores every row already taken (below), so the
  fixture's 120 rows are all stored in the first session and that test covers the training's resume, not the
  classification's.

### Not built, not looked at

- Nobody has looked at the new controls in the window or the terminal: the rules editor's output row (keep a share,
  at most, hold out, by), the Classify page's report box and the hidden server and model, the Train page's hidden
  server and model. They build for both targets; the UI-free parts are tested.
- Not measured on a large file: the gate is a hash per row; the report's sample is 512 entries an output.
- `--eval` takes one file, so a held-out twin with several blocks must be joined by hand.
- In flight with no classifier, the read-ahead is coarse: up to 16 items of 256 rows (with the default concurrency)
  are read and decided past what training asked for, and a pause stores them all. Nothing is lost or repeated, it
  is only more than `--classify-ahead` says; a smaller item for none in flight would tighten it.
