using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading.Channels;
using Amql.Hf.Datasets;

namespace Amql.Classify;

/// <summary>A run cannot start or carry on: the rules do not fit the data, the folder holds another run, a resume was
/// refused, or the run stopped on errors. The message says what to do, in words.</summary>
public sealed class ClassifyException(string message, Exception? inner = null) : Exception(message, inner);

/// <summary>How a run goes, beside its rules.</summary>
public sealed class ClassifyRunOptions
{
    /// <summary>Carry on from the folder's manifest. Without it, a folder that holds a run is refused.</summary>
    public bool Resume { get; init; }

    /// <summary>Resume even though the rules or an input changed since the run started.</summary>
    public bool Force { get; init; }

    /// <summary>Read at most this many rows in this session, then commit and stop as paused (resumable).</summary>
    public long? Limit { get; init; }

    /// <summary>Requests failing one after another that stop the run (the server is gone).</summary>
    public int FailureLimit { get; init; } = 50;

    /// <summary>How often a <c>progress</c> line is written.</summary>
    public TimeSpan ProgressInterval { get; init; } = TimeSpan.FromSeconds(2);

    /// <summary>How often the open blocks are synced and the manifest rewritten, besides at every block close.
    /// It bounds what a crash makes a resume classify again.</summary>
    public TimeSpan CheckpointInterval { get; init; } = TimeSpan.FromSeconds(30);

    /// <summary>For <see cref="ClassifyPipeline.RunRoutedAsync"/>: routed rows held for the consumer before the
    /// pipeline waits for it (default: one request's rows times the concurrency).</summary>
    public int? RoutedBuffer { get; init; }

    /// <summary>Called on the router for every routed row, in input order, once it is written to its output and
    /// counted and before any commit that includes it. It may block: the pipeline waits for it (back-pressure). For a
    /// caller that keeps its own record of the rows in step with the run's commits (see <see cref="Committing"/>).</summary>
    public Action<RoutedRow>? Routed { get; init; }

    /// <summary>Called at each commit once the open blocks are synced and before the manifest is rewritten, with the
    /// position the manifest will record. Whatever the caller keeps of the rows given to <see cref="Routed"/> up to that
    /// position must be durable when it returns, so a crash never leaves the manifest ahead of it.</summary>
    public Action<ManifestPosition>? Committing { get; init; }

    /// <summary>For the tests of crashes: passed to the run's <see cref="Deduper"/> (<c>"spill"</c>, <c>"commit"</c>).</summary>
    internal Action<string>? DedupeFault { get; init; }
}

/// <summary>How a run ended this time.</summary>
public sealed class ClassifyResult
{
    /// <summary><see cref="ClassifyRunState.Finished"/>, <see cref="ClassifyRunState.Paused"/> (a pause or the row
    /// limit) or <see cref="ClassifyRunState.Stopped"/> (cancelled, or on errors: see <see cref="Error"/>).</summary>
    public required ClassifyRunState State { get; init; }

    /// <summary>Why it paused or stopped.</summary>
    public string? Reason { get; init; }

    /// <summary>The error the run stopped on (50 failed requests in a row, an input that cannot be read); null otherwise.</summary>
    public string? Error { get; init; }

    public required string Folder { get; init; }
    public required ClassifyCounts Counts { get; init; }
    public required IReadOnlyList<BlockInfo> Blocks { get; init; }

    /// <summary>Seconds run over all sessions.</summary>
    public double Seconds { get; init; }
}

/// <summary>
/// Classifies plain data with a model an AMQL server serves, and writes the rows where the rules send them.
/// <para>The reader streams rows from the inputs (read in order as one stream) and applies the before-rules; rows that
/// need the classifier go in items of one request's rows through a channel to <see cref="ClassifierSpec.Concurrency"/>
/// workers; the decided items are put back into input order; the rules route each row; the block writers write it.
/// At most <see cref="InFlightLimit"/> rows (one request's rows × concurrency × 4) are between the reader and the
/// writers at once, so memory does not grow with the data. <see cref="RunRoutedAsync"/> also hands each routed row to
/// the caller, with the same back-pressure.</para>
/// <para>Commits: when a block closes, every few seconds (<see cref="ClassifyRunOptions.CheckpointInterval"/>), at a
/// pause and at the end, the open blocks are synced and the manifest records the position and how much of each open
/// block counts. A crash loses only rows after the last commit, which a resume reads and classifies again; nothing is
/// written twice. A request that keeps failing for reasons of the server's (no connection, timeouts, 429, 502, 503,
/// 504) is tried again in rounds while the server may come back; rows that cannot be decided go to <c>failed/</c>
/// with the error. After <see cref="ClassifyRunOptions.FailureLimit"/> requests in a row fail the run stops with an
/// error, committed and resumable.</para>
/// </summary>
public sealed class ClassifyPipeline
{
    private readonly ClassifyRules _rules;
    private readonly List<string> _inputs;
    private readonly string _folder;
    private readonly ClassifyRunOptions _options;
    private readonly RuleEngine _engine;
    private readonly ClassifierClient _client;
    private readonly OutputGate _gate;
    private readonly bool _none;
    private readonly int _rowsPerItem;
    private readonly int _slotCount;

    private Deduper? _deduper;
    private volatile bool _pause;
    private volatile string? _fatal;
    private volatile bool _enough;
    private long _inFlight;
    private long _peakInFlight;

    public ClassifyPipeline(ClassifyRules rules, IReadOnlyList<string> inputs, string folder, HttpClient http, string? apiKey,
        ClassifyRunOptions? options = null)
    {
        if (inputs.Count == 0)
        {
            throw new ClassifyException("Give at least one data file to classify.");
        }
        _rules = rules;
        try
        {
            // A Hugging Face dataset is its files, pinned to the commit read, so a resume reads the same bytes.
            _inputs = DataFiles.Expand(inputs).Select(DataFiles.Full).ToList();
        }
        catch (HfDatasetException e)
        {
            throw new ClassifyException(e.Message, e);
        }
        _folder = Path.GetFullPath(folder);
        _options = options ?? new ClassifyRunOptions();
        try
        {
            _engine = new RuleEngine(rules);
            _client = new ClassifierClient(http, rules.Classifier, apiKey);
            _gate = new OutputGate(rules);
        }
        catch (Exception e) when (e is ClassifyRulesException or FormatException)
        {
            throw new ClassifyException(e.Message, e);
        }
        _none = rules.Classifier.IsNone;
        _rowsPerItem = rules.Classifier.RowsPerRequest;
        _slotCount = Math.Max(1, rules.Classifier.Concurrency) * 4;
    }

    /// <summary>Raised for every line written to the log (start, progress, block, error, paused, finished, stopped).
    /// Called from the pipeline's own task; keep the handler short.</summary>
    public event Action<ClassifyLogEvent>? Progress;

    public ClassifierClient Client => _client;
    public RuleEngine Engine => _engine;
    public string Folder => _folder;

    /// <summary>The most rows that are read and not yet written at once.</summary>
    public long InFlightLimit => (long)_slotCount * _rowsPerItem;

    /// <summary>Rows read and not yet written, now.</summary>
    public long InFlight => Interlocked.Read(ref _inFlight);

    /// <summary>The most rows that were in flight at once during the run.</summary>
    public long PeakInFlight => Interlocked.Read(ref _peakInFlight);

    /// <summary>The result of the last run, once it has ended.</summary>
    public ClassifyResult? Result { get; private set; }

    /// <summary>Asks the run to stop reading, write what is in flight, close its blocks, commit and end as paused.
    /// Writing a file named PAUSE into the run folder does the same.</summary>
    public void RequestPause() => _pause = true;

    /// <summary>Runs to the end of the inputs, a pause, the row limit, cancellation or a stop on errors, and says which.
    /// Throws <see cref="ClassifyException"/> when the run cannot start (see <see cref="Problems"/>).</summary>
    public Task<ClassifyResult> RunAsync(CancellationToken ct = default) => RunCoreAsync(null, ct);

    /// <summary>
    /// Runs as <see cref="RunAsync"/> and hands each routed row to the caller in input order (dropped and failed rows
    /// included: look at <see cref="RoutedRow.Output"/> and <see cref="RoutedRow.Train"/>). The outputs are written
    /// all the same. The pipeline waits while the caller has not taken the rows it holds. Ends after the last row;
    /// throws <see cref="ClassifyException"/> when the run stopped on errors. Stopping the enumeration early stops the
    /// run, committed. <see cref="Result"/> says how it ended.
    /// </summary>
    public async IAsyncEnumerable<RoutedRow> RunRoutedAsync([EnumeratorCancellation] CancellationToken ct = default)
    {
        int capacity = Math.Max(1, _options.RoutedBuffer ?? _rowsPerItem * Math.Max(1, _rules.Classifier.Concurrency));
        var channel = Channel.CreateBounded<RoutedRow>(new BoundedChannelOptions(capacity)
        {
            SingleReader = true,
            SingleWriter = true,
            FullMode = BoundedChannelFullMode.Wait,
        });
        using var stop = CancellationTokenSource.CreateLinkedTokenSource(ct);
        var run = Task.Run(async () =>
        {
            try
            {
                var result = await RunCoreAsync(channel.Writer, stop.Token).ConfigureAwait(false);
                channel.Writer.TryComplete();
                return result;
            }
            catch (Exception e)
            {
                channel.Writer.TryComplete(e);
                throw;
            }
        }, CancellationToken.None);
        bool completed = false;
        try
        {
            await foreach (var row in channel.Reader.ReadAllAsync(ct).ConfigureAwait(false))
            {
                yield return row;
            }
            completed = true;
        }
        finally
        {
            if (!completed)
            {
                stop.Cancel();
                try
                {
                    await run.ConfigureAwait(false);
                }
                catch (Exception)
                {
                    // The caller stopped; the run committed what it had.
                }
            }
        }
        var final = await run.ConfigureAwait(false);
        ct.ThrowIfCancellationRequested();
        if (final.Error is { } error)
        {
            throw new ClassifyException(error);
        }
    }

    /// <summary>
    /// Every reason the rules cannot run on these inputs, as sentences: the rules' own problems
    /// (<see cref="ClassifyRules.Validate"/>) against each input's detected columns, and inputs that do not exist or
    /// cannot be read. Empty when the run can start. A Hugging Face dataset is listed, and its first file detected (its
    /// files share their columns).
    /// </summary>
    public static List<string> Problems(ClassifyRules rules, IEnumerable<string> inputs)
    {
        var problems = new List<string>();
        var seen = new HashSet<string>(StringComparer.Ordinal);
        var datasets = new HashSet<string>(StringComparer.Ordinal);
        foreach (var input in inputs)
        {
            string path = input;
            if (DataFiles.IsRemote(input))
            {
                // One file of each dataset is enough: a resolved dataset gives many files of one commit.
                if (HfDatasetRef.TryParse(input) is { IsPinned: true } pinned && !datasets.Add(pinned.Repo + "@" + pinned.Revision))
                {
                    continue;
                }
                try
                {
                    path = DataFiles.Single(input);
                }
                catch (HfDatasetException e)
                {
                    problems.Add($"The dataset {input} cannot be read: {e.Message}");
                    continue;
                }
            }
            else if (!File.Exists(path))
            {
                problems.Add($"The data file {path} does not exist.");
                continue;
            }
            DetectedData found;
            try
            {
                found = DataFormat.Detect(path, 50, rules.Input.ToOptions());
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException or FormatException or InvalidDataException
                                          or NotSupportedException or HttpRequestException)
            {
                problems.Add($"The data file {path} cannot be read: {e.Message}");
                continue;
            }
            foreach (var p in rules.Validate(found.Columns.Select(c => c.Name).ToList()))
            {
                string text = found.Columns.Count > 0 && p.Contains("which is not a column of the data", StringComparison.Ordinal)
                    ? $"{DataFiles.Name(path)}: {p}"
                    : p;
                if (seen.Add(text))
                {
                    problems.Add(text);
                }
            }
        }
        return problems;
    }

    /// <summary>
    /// Decides the first rows of one input as a run would and returns what the rules make of them, writing nothing:
    /// for a preview. Rows a before-rule decides make no request.
    /// </summary>
    public static async Task<List<RoutedRow>> PreviewAsync(ClassifyRules rules, string path, int rows, ClassifierClient client,
        CancellationToken ct = default)
    {
        var engine = new RuleEngine(rules);
        var gate = new OutputGate(rules);
        bool none = rules.Classifier.IsNone;
        var read = new List<(Row Row, RuleMatch? Match)>();
        using var deduper = rules.Dedupe is { } dedupe ? new Deduper(dedupe, null) : null;
        path = DataFiles.Single(path);
        using (var reader = RowReader.Open(path, rules.Input.ToOptions()))
        {
            foreach (var row in reader)
            {
                var first = deduper is not null && deduper.Check(row, 0) is { IsDuplicate: true } dup
                    ? engine.Duplicate(row, dup, rules.Dedupe!.Output)
                    : engine.Before(row);
                read.Add((row, first ?? (none ? engine.DecideWithoutClassifier(row) : null)));
                if (read.Count >= rows)
                {
                    break;
                }
            }
        }
        var ask = read.Where(r => r.Match is null).Select(r => r.Row).ToList();
        var decisions = ask.Count == 0 ? [] : await client.DecideAsync(ask, ct).ConfigureAwait(false);
        var result = new List<RoutedRow>(read.Count);
        var counts = new ClassifyCounts();   // the outputs' limits count the previewed rows
        int k = 0;
        foreach (var (row, match) in read)
        {
            Decision? d = match is null ? decisions[k++] : null;
            var m = gate.Apply(row, match ?? engine.Decide(row, d!), counts);
            var routed = new RoutedRow(0, row, d, m, engine.Trains(m.Output));
            counts.Add(routed);
            result.Add(routed);
        }
        return result;
    }

    // ── the run ──────────────────────────────────────────────────────────

    /// <summary>One request's rows (some already decided by before-rules), in input order.</summary>
    private sealed class Item(long seq, int input)
    {
        public long Seq { get; } = seq;
        public int Input { get; } = input;
        public List<Row> Rows { get; } = new();
        public List<RuleMatch?> Matches { get; } = new();
        public Decision?[] Decisions { get; set; } = [];
    }

    private sealed class RunState
    {
        public required ClassifyManifest Manifest { get; init; }
        public required StreamWriter Log { get; init; }
        public Dictionary<string, BlockWriter> Writers { get; } = new(StringComparer.Ordinal);
        public Stopwatch Clock { get; } = Stopwatch.StartNew();
        public double SecondsBefore { get; init; }
        public long LastProgressRead { get; set; }
        public TimeSpan LastProgressAt { get; set; }
        public TimeSpan LastCheckpointAt { get; set; }
        public long BytesBefore { get; set; }
        public long ReadingBytes;
        public long BytesTotal { get; init; }
        public double? RowsPerSecond { get; set; }
        public string? StopReason { get; set; }
        public TimeSpan LastErrorLogAt { get; set; } = TimeSpan.FromSeconds(-10);
    }

    private async Task<ClassifyResult> RunCoreAsync(ChannelWriter<RoutedRow>? sink, CancellationToken ct)
    {
        var state = Prepare(out var finishedAlready);
        if (finishedAlready is not null)
        {
            Result = finishedAlready;
            return finishedAlready;
        }
        try
        {
            return Result = await RunSessionAsync(state, sink, ct).ConfigureAwait(false);
        }
        finally
        {
            foreach (var w in state.Writers.Values)
            {
                w.Dispose();
            }
            _deduper?.Dispose();
            _deduper = null;
            state.Log.Dispose();
        }
    }

    /// <summary>Checks the folder and the inputs, picks up a resumed run's state and opens the log.</summary>
    private RunState Prepare(out ClassifyResult? finishedAlready)
    {
        finishedAlready = null;
        Directory.CreateDirectory(_folder);
        var old = ClassifyManifest.TryLoad(_folder);
        if (old is null && File.Exists(ClassifyManifest.PathIn(_folder)))
        {
            throw new ClassifyException($"The manifest in {_folder} cannot be read, so the run there cannot be resumed; choose another folder.");
        }
        if (old is not null && !_options.Resume)
        {
            throw new ClassifyException($"The folder {_folder} already holds a classification run. Resume it, or choose an empty folder.");
        }
        foreach (var path in _inputs)
        {
            if (!DataFiles.Exists(path))
            {
                throw new ClassifyException($"The data file {path} does not exist.");
            }
        }
        string hash = _rules.Hash();
        if (old is not null)
        {
            var refusal = ResumeRefusal(old, hash);
            if (refusal is not null && !_options.Force)
            {
                throw new ClassifyException(refusal + " Resume with the same rules and data, or force the resume.");
            }
            if (old.Finished)
            {
                finishedAlready = new ClassifyResult
                {
                    State = ClassifyRunState.Finished, Folder = _folder, Counts = old.Counts, Blocks = old.Blocks,
                    Seconds = old.Seconds, Reason = "the run had already finished",
                };
                return null!;
            }
        }
        var problems = Problems(_rules, _inputs);
        if (problems.Count > 0)
        {
            throw new ClassifyException("The rules cannot run on this data:" + Environment.NewLine +
                string.Join(Environment.NewLine, problems.Select(p => "  - " + p)));
        }

        var manifest = old ?? new ClassifyManifest { Started = DateTime.UtcNow };
        manifest.RulesHash = hash;
        manifest.RulesName = _rules.Name;
        manifest.Inputs = _inputs.Select(ManifestInput.Of).ToList();
        manifest.Paused = false;
        manifest.Stopped = null;
        manifest.Finished = false;
        manifest.EndedEarly = null;
        manifest.Dedupe = _rules.Dedupe?.Kind;
        _rules.Save(Path.Combine(_folder, ClassifyRuns.RulesFile));
        TryDelete(Path.Combine(_folder, ClassifyRuns.PauseFile));
        RepairBlocks(manifest);
        if (_rules.Dedupe is { } dedupe)
        {
            // Committed before the manifest below, so the manifest never names a run whose dedupe state is not there.
            string dedupeFolder = Path.Combine(_folder, Deduper.FolderName);
            if (old is null && Directory.Exists(dedupeFolder))
            {
                Directory.Delete(dedupeFolder, recursive: true);
            }
            try
            {
                _deduper = new Deduper(dedupe, dedupeFolder) { Fault = _options.DedupeFault };
            }
            catch (Exception e) when (e is InvalidDataException or IOException or UnauthorizedAccessException)
            {
                throw new ClassifyException($"The run's record of the rows it has seen ({dedupeFolder}) cannot be read: {e.Message} " +
                                            "Start the run again in a new folder.", e);
            }
        }

        var log = new StreamWriter(new FileStream(Path.Combine(_folder, ClassifyLog.FileName), FileMode.Append, FileAccess.Write,
            FileShare.Read | FileShare.Delete), new UTF8Encoding(false)) { AutoFlush = true };
        var state = new RunState
        {
            Manifest = manifest,
            Log = log,
            SecondsBefore = manifest.Seconds,
            BytesTotal = manifest.Inputs.Sum(i => i.Size),
            LastProgressRead = manifest.Counts.Read,
        };
        foreach (var open in manifest.Open)
        {
            var w = Writer(state, open.Output);
            w.Reopen(open);
        }
        manifest.Updated = DateTime.UtcNow;
        manifest.Save(_folder);
        return state;
    }

    /// <summary>Why a resume does not fit the folder's run, or null when it does.</summary>
    private string? ResumeRefusal(ClassifyManifest old, string hash)
    {
        if (!string.Equals(old.RulesHash, hash, StringComparison.Ordinal))
        {
            return "The rules have changed since this run started.";
        }
        if (old.Inputs.Count != _inputs.Count)
        {
            return $"The run read {old.Inputs.Count} data file(s); this resume gives {_inputs.Count}.";
        }
        for (int i = 0; i < _inputs.Count; i++)
        {
            var now = ManifestInput.Of(_inputs[i]);
            var then = old.Inputs[i];
            if (!string.Equals(DataFiles.Full(then.Path), now.Path, StringComparison.OrdinalIgnoreCase))
            {
                return $"Data file {i + 1} was {then.Path}; this resume gives {now.Path}.";
            }
            if (then.Size != now.Size || then.Modified != now.Modified)
            {
                return $"The data file {now.Path} has changed since the run started (it was {then.Size} bytes, modified {then.Modified:u}; it is {now.Size} bytes, modified {now.Modified:u}).";
            }
        }
        return null;
    }

    /// <summary>Finishes what a crash interrupted: a block the manifest closed keeps its name, and a block file the
    /// manifest does not know (opened after the last commit) is deleted.</summary>
    private void RepairBlocks(ClassifyManifest manifest)
    {
        foreach (var b in manifest.Blocks)
        {
            string final = Path.Combine(_folder, b.File);
            if (!File.Exists(final) && File.Exists(final + ".tmp"))
            {
                File.Move(final + ".tmp", final);
            }
        }
        var keep = manifest.Open.Select(o => Path.GetFullPath(Path.Combine(_folder, o.File + ".tmp"))).ToHashSet(StringComparer.OrdinalIgnoreCase);
        var outputs = _rules.OutputFolders().Append(ClassifyRules.FailedOutput);
        foreach (var output in outputs)
        {
            string dir = Path.Combine(_folder, output);
            if (!Directory.Exists(dir))
            {
                continue;
            }
            foreach (var tmp in Directory.EnumerateFiles(dir, "part-*.tmp"))
            {
                if (!keep.Contains(Path.GetFullPath(tmp)))
                {
                    File.Delete(tmp);
                }
            }
        }
    }

    private static readonly Regex PartNumber = new(@"part-(\d+)\.", RegexOptions.CultureInvariant);

    private BlockWriter Writer(RunState state, string output)
    {
        if (state.Writers.TryGetValue(output, out var w))
        {
            return w;
        }
        string format = output == ClassifyRules.FailedOutput ? "jsonl"
            : _rules.Outputs.TryGetValue(output, out var spec) ? spec.Format
            : _rules.Outputs.FirstOrDefault(o => o.Value.HeldOut is not null && OutputSpec.HeldOutName(o.Key) == output).Value is { } parent ? parent.Format
            : "jsonl";
        var m = state.Manifest;
        int next = m.Blocks.Concat(m.Open).Where(b => b.Output == output)
            .Select(b => PartNumber.Match(b.File) is { Success: true } x ? int.Parse(x.Groups[1].Value, System.Globalization.CultureInfo.InvariantCulture) + 1 : 0)
            .DefaultIfEmpty(0).Max();
        // A block left open is reopened with its own number; the next new one follows it.
        w = new BlockWriter(_folder, output, format, _rules.Block.Rows, _rules.Block.Bytes, next,
            m.Columns.TryGetValue(output, out var cols) ? cols : null);
        state.Writers[output] = w;
        return w;
    }

    private async Task<ClassifyResult> RunSessionAsync(RunState state, ChannelWriter<RoutedRow>? sink, CancellationToken ct)
    {
        var m = state.Manifest;
        var counts = m.Counts;
        var position = m.Position;
        bool resumed = _options.Resume && (counts.Read > 0 || position.Ordinal > 0 || position.Input > 0);
        // A run paused just as its last output filled has nothing left to write: it finishes at once.
        _enough = _gate.AllFull(counts);
        Log(state, Totals(state, new ClassifyLogEvent("start")
        {
            RulesHash = m.RulesHash,
            RulesName = m.RulesName,
            Inputs = _inputs.Count,
            Resumed = resumed,
        }));

        using var run = CancellationTokenSource.CreateLinkedTokenSource(ct);
        var token = run.Token;
        using var slots = new SemaphoreSlim(_slotCount, _slotCount);
        var work = Channel.CreateUnbounded<Item>(new UnboundedChannelOptions { SingleWriter = true });
        var done = Channel.CreateUnbounded<Item>(new UnboundedChannelOptions { SingleReader = true });
        string? limitReason = null;

        // The reader: rows in order, before-rules, items of one request's rows.
        var reader = Task.Factory.StartNew(() =>
        {
            long seq = 0;
            long readThisSession = 0;
            try
            {
                for (int i = position.Input; i < _inputs.Count && !Stopping(token); i++)
                {
                    state.BytesBefore = m.Inputs.Take(i).Sum(x => x.Size);
                    var at = i == position.Input && (position.Ordinal > 0 || position.Offset > 0)
                        ? new RowPosition(position.Ordinal, position.Offset)
                        : (RowPosition?)null;
                    using var rows = RowReader.Open(_inputs[i], _rules.Input.ToOptions(), at);
                    Item? item = null;
                    foreach (var row in rows)
                    {
                        if (Stopping(token))
                        {
                            break;
                        }
                        if (item is null)
                        {
                            slots.Wait(token);
                            if (Stopping(token))
                            {
                                slots.Release();
                                break;
                            }
                            item = new Item(seq++, i);
                        }
                        item.Rows.Add(row);
                        // Duplicates first, so a duplicate costs no request; then the before-rules; with no classifier,
                        // the rules too (on the columns), so no row of the item waits for a request.
                        var first = _deduper is not null && _deduper.Check(row, i) is { IsDuplicate: true } dup
                            ? _engine.Duplicate(row, dup, _rules.Dedupe!.Output)
                            : _engine.Before(row);
                        item.Matches.Add(first ?? (_none ? _engine.DecideWithoutClassifier(row) : null));
                        long now = Interlocked.Increment(ref _inFlight);
                        long peak;
                        while (now > (peak = Interlocked.Read(ref _peakInFlight)) && Interlocked.CompareExchange(ref _peakInFlight, now, peak) != peak)
                        {
                        }
                        Volatile.Write(ref state.ReadingBytes, rows.FileBytesRead);
                        if (item.Rows.Count >= _rowsPerItem)
                        {
                            work.Writer.TryWrite(item);
                            item = null;
                        }
                        if (_options.Limit is { } limit && ++readThisSession >= limit)
                        {
                            limitReason = $"the row limit ({limit}) was reached";
                            _pause = true;
                            break;
                        }
                    }
                    if (item is not null)
                    {
                        work.Writer.TryWrite(item);
                    }
                    if (!Stopping(token))
                    {
                        Volatile.Write(ref state.ReadingBytes, rows.FileLength);
                    }
                }
            }
            catch (OperationCanceledException) when (token.IsCancellationRequested)
            {
            }
            catch (Exception e) when (e is IOException or FormatException or InvalidDataException or UnauthorizedAccessException or System.Text.Json.JsonException
                                          or NotSupportedException or HttpRequestException)
            {
                Fatal($"A data file cannot be read: {e.Message}", run);
            }
            finally
            {
                work.Writer.TryComplete();
            }
        }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);

        // The workers: one request at a time each.
        var workers = Enumerable.Range(0, Math.Max(1, _rules.Classifier.Concurrency)).Select(_ => Task.Run(async () =>
        {
            try
            {
                await foreach (var item in work.Reader.ReadAllAsync(token).ConfigureAwait(false))
                {
                    if (await DecideAsync(state, item, run).ConfigureAwait(false))
                    {
                        done.Writer.TryWrite(item);
                    }
                }
            }
            catch (OperationCanceledException) when (token.IsCancellationRequested)
            {
            }
        }, CancellationToken.None)).ToArray();
        var allDone = Task.WhenAll(workers).ContinueWith(_ => done.Writer.TryComplete(), TaskScheduler.Default);

        // A PAUSE file written by anyone.
        using var watch = CancellationTokenSource.CreateLinkedTokenSource(token);
        var pauseWatch = Task.Run(async () =>
        {
            string pauseFile = Path.Combine(_folder, ClassifyRuns.PauseFile);
            try
            {
                while (!watch.Token.IsCancellationRequested)
                {
                    if (File.Exists(pauseFile))
                    {
                        _pause = true;
                    }
                    await Task.Delay(250, watch.Token).ConfigureAwait(false);
                }
            }
            catch (OperationCanceledException)
            {
            }
        }, CancellationToken.None);

        // The router: back into input order, the rules, the writers.
        var pending = new Dictionary<long, Item>();
        long next = 0;
        bool interrupted = false;
        try
        {
            Task<bool>? waiting = null;
            Task? timer = null;
            while (true)
            {
                waiting ??= done.Reader.WaitToReadAsync(token).AsTask();
                timer ??= Task.Delay(_options.ProgressInterval, token);
                var first = await Task.WhenAny(waiting, timer).ConfigureAwait(false);
                if (first == waiting)
                {
                    if (!await waiting.ConfigureAwait(false))
                    {
                        break;
                    }
                    waiting = null;
                    while (done.Reader.TryRead(out var item))
                    {
                        pending[item.Seq] = item;
                    }
                    while (pending.Remove(next, out var ready))
                    {
                        await RouteAsync(state, ready, sink, token).ConfigureAwait(false);
                        next++;
                        slots.Release();
                    }
                }
                else
                {
                    await timer.ConfigureAwait(false);
                    timer = null;
                }
                token.ThrowIfCancellationRequested();
                var elapsed = state.Clock.Elapsed;
                if (elapsed - state.LastCheckpointAt >= _options.CheckpointInterval)
                {
                    Checkpoint(state, closeFull: true, closeAll: false);
                }
                if (elapsed - state.LastProgressAt >= _options.ProgressInterval)
                {
                    LogProgress(state);
                }
            }
        }
        catch (OperationCanceledException) when (token.IsCancellationRequested)
        {
            interrupted = true;
        }
        finally
        {
            run.Cancel();
            try
            {
                await Task.WhenAll(workers.Append(reader).Append(allDone).Append(pauseWatch)).ConfigureAwait(false);
            }
            catch (OperationCanceledException)
            {
            }
        }

        // How it ended.
        ClassifyRunState end;
        string? reason;
        string? error = _fatal;
        if (error is not null)
        {
            end = ClassifyRunState.Stopped;
            reason = error;
            m.Stopped = error;
            Checkpoint(state, closeFull: true, closeAll: false);
            Log(state, new ClassifyLogEvent("error") { Message = error, Fatal = true });
        }
        else if (interrupted)
        {
            end = ClassifyRunState.Stopped;
            reason = "stopped";
            m.Stopped = reason;
            Checkpoint(state, closeFull: true, closeAll: false);
        }
        else if (_enough)
        {
            end = ClassifyRunState.Finished;
            reason = EndedEarlyReason;
            m.Finished = true;
            m.EndedEarly = EndedEarlyReason;
            Checkpoint(state, closeFull: true, closeAll: true);
            TryDelete(Path.Combine(_folder, ClassifyRuns.PauseFile));
        }
        else if (_pause)
        {
            end = ClassifyRunState.Paused;
            reason = limitReason ?? "a pause was asked for";
            m.Paused = true;
            Checkpoint(state, closeFull: true, closeAll: true);
            TryDelete(Path.Combine(_folder, ClassifyRuns.PauseFile));
        }
        else
        {
            end = ClassifyRunState.Finished;
            reason = "every row was read";
            m.Finished = true;
            Checkpoint(state, closeFull: true, closeAll: true);
        }
        string kind = end switch
        {
            ClassifyRunState.Finished => "finished",
            ClassifyRunState.Paused => "paused",
            _ => "stopped",
        };
        Log(state, Totals(state, new ClassifyLogEvent(kind) { Reason = reason, Message = error, EndedEarly = m.EndedEarly }));
        WriteReport(m, end);
        return new ClassifyResult
        {
            State = end,
            Reason = reason,
            Error = error,
            Folder = _folder,
            Counts = m.Counts.Clone(),
            Blocks = m.Blocks.ToList(),
            Seconds = m.Seconds,
        };
    }

    private bool Stopping(CancellationToken token) => _pause || _enough || token.IsCancellationRequested;

    /// <summary>Why a run finished before the end of its data.</summary>
    public const string EndedEarlyReason = "every output reached its limit, so the rest of the data was not read";

    /// <summary>Writes <c>report.json</c> for the session that ended; a report that cannot be written is not the
    /// run's failure (<c>classify report</c> makes it again from the manifest).</summary>
    private void WriteReport(ClassifyManifest m, ClassifyRunState end)
    {
        try
        {
            ClassifyReport.Build(_folder, m, _rules, end).Save();
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
        }
    }

    private void Fatal(string message, CancellationTokenSource run)
    {
        if (_fatal is null)
        {
            _fatal = message;
        }
        run.Cancel();
    }

    /// <summary>Asks the classifier about the item's rows that need it. Rows whose request failed for the server's
    /// reasons are asked again in rounds: while every request fails the rounds go on (the failure limit ends them);
    /// once other requests succeed, two more rounds, then the rows fail. False when the run is stopping.</summary>
    private async Task<bool> DecideAsync(RunState state, Item item, CancellationTokenSource run)
    {
        var token = run.Token;
        item.Decisions = new Decision?[item.Rows.Count];
        var ask = Enumerable.Range(0, item.Rows.Count).Where(i => item.Matches[i] is null).ToList();
        long mark = _client.SuccessfulRequests;
        int aliveRounds = 0;
        while (ask.Count > 0)
        {
            var decisions = await _client.DecideAsync(ask.Select(i => item.Rows[i]).ToList(), token).ConfigureAwait(false);
            var again = new List<int>();
            for (int k = 0; k < ask.Count; k++)
            {
                if (decisions[k].Failed && decisions[k].Transient)
                {
                    again.Add(ask[k]);
                }
                item.Decisions[ask[k]] = decisions[k];
            }
            if (decisions.Any(d => d.Failed))
            {
                LogRequestError(state, decisions.First(d => d.Failed).Error!);
            }
            if (_client.ConsecutiveFailedRequests >= _options.FailureLimit)
            {
                Fatal($"The classifier failed {_options.FailureLimit} requests in a row (the last: {_client.LastError}). " +
                      "The run stopped; resume it when the server is back.", run);
                return false;
            }
            if (again.Count == 0)
            {
                break;
            }
            long successes = _client.SuccessfulRequests;
            if (successes > mark)
            {
                aliveRounds++;
                mark = successes;
            }
            if (aliveRounds >= 2)
            {
                break;  // the server answers others: these rows fail
            }
            token.ThrowIfCancellationRequested();
            ask = again;
        }
        return true;
    }

    private void LogRequestError(RunState state, string error)
    {
        lock (state)
        {
            var now = state.Clock.Elapsed;
            if (now - state.LastErrorLogAt < TimeSpan.FromSeconds(1))
            {
                return;
            }
            state.LastErrorLogAt = now;
            Log(state, new ClassifyLogEvent("error") { Message = error, Fatal = false });
        }
    }

    private async Task RouteAsync(RunState state, Item item, ChannelWriter<RoutedRow>? sink, CancellationToken token)
    {
        var m = state.Manifest;
        for (int i = 0; i < item.Rows.Count; i++)
        {
            var row = item.Rows[i];
            var decision = item.Decisions.Length > i ? item.Decisions[i] : null;
            var match = item.Matches[i] ?? _engine.Decide(row, decision ?? Decision.Fail("no decision was made"));
            // The output's sample, limit and held-out split; a held-out row goes to the twin and does not train.
            match = _gate.Apply(row, match, m.Counts);
            var routed = new RoutedRow(item.Input, row, decision, match, _engine.Trains(match.Output));
            bool full = match.Output is { } output && Writer(state, output).Write(match.Record);
            m.Counts.Add(routed);
            m.Lengths.Add(routed);
            if (match.Output is not null && match.Stage != RuleStage.Failed && _gate.AllFull(m.Counts))
            {
                _enough = true;     // the reader stops; rows already read are routed (over the limits) and the run finishes
            }
            m.Position = new ManifestPosition(item.Input, row.Ordinal + 1, row.Offset, m.Counts.Read);
            Interlocked.Decrement(ref _inFlight);
            _options.Routed?.Invoke(routed);
            if (full)
            {
                // The block closes at its row: what was routed so far is exactly what the writers hold.
                Checkpoint(state, closeFull: true, closeAll: false);
            }
            if (sink is not null)
            {
                await sink.WriteAsync(routed, token).ConfigureAwait(false);
            }
        }
    }

    /// <summary>Syncs the open blocks, closes the full ones (or all), rewrites the manifest, then gives the closed
    /// blocks their names. The manifest names a closed block before its file is renamed, so a crash in between is
    /// finished by the next resume.</summary>
    private void Checkpoint(RunState state, bool closeFull, bool closeAll)
    {
        var m = state.Manifest;
        var closed = new List<BlockInfo>();
        foreach (var w in state.Writers.Values)
        {
            if ((closeAll && w.OpenFile is not null) || (closeFull && w.IsFull))
            {
                closed.Add(w.Seal()!);
            }
            else
            {
                w.Flush();
            }
            if (w.Columns is { } cols && w.Format == "csv")
            {
                m.Columns[w.Output] = cols.ToList();
            }
        }
        m.Blocks.AddRange(closed);
        m.Open = state.Writers.Values.Select(w => w.Open).Where(o => o is not null).Select(o => o!).ToList();
        m.Updated = DateTime.UtcNow;
        m.Seconds = state.SecondsBefore + state.Clock.Elapsed.TotalSeconds;
        // The rows seen are durable before the manifest counts them (it may hold more: rows the reader is ahead by).
        _deduper?.Commit();
        _options.Committing?.Invoke(m.Position);
        m.Save(_folder);
        foreach (var b in closed)
        {
            BlockWriter.Commit(_folder, b);
            Log(state, new ClassifyLogEvent("block") { Output = b.Output, File = b.File, Rows = b.Rows, Bytes = b.Bytes });
        }
        state.LastCheckpointAt = state.Clock.Elapsed;
    }

    private void LogProgress(RunState state)
    {
        var now = state.Clock.Elapsed;
        double span = (now - state.LastProgressAt).TotalSeconds;
        long read = state.Manifest.Counts.Read;
        if (span > 0)
        {
            state.RowsPerSecond = (read - state.LastProgressRead) / span;
        }
        state.LastProgressRead = read;
        state.LastProgressAt = now;
        Log(state, Totals(state, new ClassifyLogEvent("progress")));
    }

    private ClassifyLogEvent Totals(RunState state, ClassifyLogEvent e)
    {
        var c = state.Manifest.Counts;
        long bytesRead = Math.Min(state.BytesTotal, state.BytesBefore + Volatile.Read(ref state.ReadingBytes));
        return e with
        {
            Read = c.Read,
            Skipped = c.Skipped,
            Decided = c.Decided,
            Dropped = c.Dropped,
            Failed = c.Failed,
            ExactDuplicates = _rules.Dedupe is null ? null : c.ExactDuplicates,
            FuzzyDuplicates = _rules.Dedupe is null ? null : c.FuzzyDuplicates,
            Unsampled = _gate.Active ? new Dictionary<string, long>(c.Unsampled) : null,
            OverLimit = _gate.Active ? new Dictionary<string, long>(c.OverLimit) : null,
            Outputs = new Dictionary<string, long>(c.Outputs),
            Labels = new Dictionary<string, long>(c.Labels),
            RowsPerSecond = state.RowsPerSecond,
            BytesRead = bytesRead,
            BytesTotal = state.BytesTotal,
            InFlight = InFlight,
            Seconds = state.SecondsBefore + state.Clock.Elapsed.TotalSeconds,
        };
    }

    private void Log(RunState state, ClassifyLogEvent e)
    {
        e = e with { Time = DateTime.UtcNow };
        lock (state.Log)
        {
            state.Log.WriteLine(e.ToLine());
        }
        try
        {
            Progress?.Invoke(e);
        }
        catch (Exception)
        {
            // A listener's failure is not the run's.
        }
    }

    private static void TryDelete(string path)
    {
        try
        {
            File.Delete(path);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
        }
    }
}
