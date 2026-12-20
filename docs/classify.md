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
- **classifier** — `kind` is `classify` or `decisions`.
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
  `answer:<question>` or a column name. `op` is `equals`, `not-equals`, `in` (value an array), `contains`,
  `matches` (a regular expression), `empty`, `not-empty`, `>`, `>=`, `<`, `<=`. Text comparison ignores
  case; numeric operators on a value that is not a number are false.
- **before** — rules tried in order before the classifier is asked; they see columns only. The first that
  matches decides the row, and no request is made for it.
- **rules** — tried in order on the decision; the first that matches decides the row. **otherwise**
  decides the rest. `then.output` is an output's name, or null to drop the row. `then.set` adds or
  replaces columns (templates) before the row is written.
- **outputs** — `format` is `jsonl` or `csv`. `record` maps output field to template; null writes every
  input column, then `label` and `confidence`. `train: true` marks an output whose rows an in-flight run
  learns from; its record must give `text`, or `prompt` and `completion`.
- **block** — a block is closed at `rows` rows or `megabytes`, whichever comes first.

**As built** (`ClassifyRules`, `RuleEngine`, `Template` in `src/Amql.Classify`; where the above was silent):

- **Reading and writing.** `Load`/`Parse` take comments and trailing commas; a property of the wrong type is an
  error naming it (`classifier.batch must be a whole number.`); unknown properties are ignored. `Save` writes every
  property in the order of the example above (indented, templates unescaped, through a temp file and a rename), so
  a load and save round-trips byte for byte. `delimiter` is one character, or `\t` / `tab`. A missing `otherwise`
  drops the row.
- **Hash** — SHA-256 (hex) of the compact canonical JSON **without** `name`, `block` and the classifier's `server`,
  `batch`, `concurrency`, `timeoutSeconds` and `retries`: those change how a run goes, not what it writes, so a
  resume may change them (and the CLI's overrides of them do not block a resume). `model` is in the hash.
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
enum RuleStage { Before, Rules, Otherwise, Failed }
record RuleMatch(RuleStage Stage, int RuleIndex, string RuleName, string? Output, IReadOnlyList<KeyValuePair<string,string?>> Record)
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
class ClassifyCounts { long Read, Skipped, Decided, Dropped, Failed; SortedDictionary<string,long> Outputs, Labels }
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

### Detection (`DataFormat.Detect`)

Reads at most 1 MiB (decompressed). `[` first → JSON; `{` first → JSON lines when the first line is a whole JSON value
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
                           counts {read, skipped, decided, dropped, failed, outputs{}, labels{}},
                           blocks [{output, file, rows, bytes}], open [{output, file, rows, bytes}], columns {output: [...]}
<out>/rules.classify.json  the rules as run (rewritten by each session)
<out>/classify.log.jsonl   kind: start | progress | block | error | paused | finished | stopped
<out>/<output>/part-000000.jsonl (.csv), part-000001…   (.tmp while open)
<out>/failed/part-000000.jsonl
<out>/PAUSE
```

- `skipped` counts rows a before-rule decided (whatever its outcome); `decided` rows the classifier decided; `dropped`
  rows sent to no output (by a before-rule or a rule); `failed` rows in `failed/`; `labels` decided rows by label.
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
                      [--batch <n>] [--concurrency <n>] [--block-rows <n>] [--block-mb <n>]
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
- **Problems first** — `preview` and `run` check the rules against every data file (`ClassifyRules.Validate` and
  `ClassifyPipeline.Problems`) before any request and print every problem, one a line, as a usage error (exit 2).
- **Exit codes** — 0 finished; 0 paused (the limit, Ctrl+C once, or a `PAUSE` file), with the command to resume;
  1 stopped (the failure limit, or Ctrl+C twice: committed at once, open blocks left open, resumable); 2 a usage
  error.
- `run` prints a progress line at every progress event of the pipeline (2 s): rows read, share of the bytes,
  rows a second, per-output counts, dropped, failed, in flight; a line per block written and per error logged; and
  at the end the state and reason, the counts, rows and blocks per output (marked `(trains)`), labels and time.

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
      "stage": "before|rules|otherwise|failed",   // which part of the rules decided the row
      "rule": "refusal" | null, "ruleIndex": 0 | null,   // for before and rules
      "output": "refusals" | "failed" | null,      // null: dropped
      "train": true,
      "record": { "prompt": "…", "completion": "…" } | null } ],   // null when dropped
  "counts": { "read", "skipped", "decided", "dropped", "failed", "outputs": {}, "labels": {} } }
```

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
  "waitedSeconds", "finished", "kind": "classify", "time" }`. `rowsRead`, `kept` (rows that gave sequences),
  `dropped`, `failed`, `unusable` and `sequences` are totals over the run, resumes included (the store's counts);
  `rowsPerSecond` is since the previous line; `waitedSeconds` is the trainer's total wait in this session; `finished`
  is true once every row has been read. Printed as
  `classify  1200  48,000 rows  3,100 kept (3,240 seqs)  44,000 dropped  0 failed  1,900 rows/s  waited 0.0 s`.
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

## E. Deduplication of input rows

**Status:** design, being built.

Rows that repeat earlier rows are found before the classifier is asked, so a duplicate costs no request.
The stage runs on the reader's side, one row at a time in input order, so which row of a group is kept
(the first) does not depend on timing, and a resumed run decides as an unbroken one would.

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

- `fields` — the columns compared, or a template; empty is every column. `normalise` is applied first
  (lower case, runs of white space as one, punctuation removed, Unicode NFKC).
- `output` — null drops a duplicate (counted); a name writes it to that output with `duplicateOf` (the
  kept row's input and ordinal), `duplicateKind` (`exact` or `fuzzy`) and `similarity`.

**Exact, as a cascade.** Each stage is cheaper than the next and only passes on what it cannot settle.

1. A Bloom filter in memory over a 128-bit hash of the normalised text. "Not seen" is certain, and is the
   answer for almost every row of mostly unique data: the row passes on with no lookup.
2. A row the filter may have seen is looked up in the fingerprint store: every row's 128-bit hash, in
   memory while it fits the budget and in hash-partitioned files on disk beyond it. A match is an exact
   duplicate (two different texts sharing 128 bits is not a case worth a third stage; the doc says so
   rather than pretending to certainty).

**Fuzzy, on what is left.** Rows that are not exact duplicates:

1. A 64-bit SimHash of the row's shingles, indexed in bands (a near-duplicate shares at least one whole
   band with the earlier row). No shared band: certainly not within the Hamming distance, the row is new.
2. Each candidate the bands give is checked with a second, different sketch: a compact MinHash signature
   kept for every row (b-bit values, on disk, memory-mapped), whose agreement estimates the Jaccard
   similarity of the two shingle sets. At or above `threshold` it is a fuzzy duplicate of the earliest
   such row.

Memory is bounded by `memoryMegabytes` for the managed structures; the rest is files under
`<out>/dedupe/` that the operating system pages. The state is committed with the pipeline's own commits,
so a resume neither forgets a row nor counts one twice. Counts (`exactDuplicates`, `fuzzyDuplicates`)
join the manifest, the log and the progress the pages show. The same stage runs in an in-flight training
run, since that is the same pipeline.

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
