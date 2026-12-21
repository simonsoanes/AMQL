using System.Diagnostics;
using System.Text.Json.Nodes;
using Amql.Classify;
using Amql.Train;

namespace Amql.Cli;

/// <summary>One <c>classify</c> line of <c>train.log.jsonl</c>: where classification stands beside training.</summary>
/// <param name="Step">The trainer's step when the line was written.</param>
/// <param name="RowsRead">Rows the classifier routed (over the whole run, resumes included).</param>
/// <param name="Kept">Rows that gave training sequences.</param>
/// <param name="Dropped">Rows sent to no output.</param>
/// <param name="Failed">Rows that could not be read or decided.</param>
/// <param name="Unusable">Rows of a training output that gave no sequence (an empty completion, or one longer than a sequence).</param>
/// <param name="Sequences">Training sequences stored.</param>
/// <param name="RowsPerSecond">Rows routed a second since the last line.</param>
/// <param name="WaitedSeconds">Seconds the trainer has waited for data in this session.</param>
/// <param name="Finished">The inputs were read to their end: the number of sequences is known.</param>
/// <param name="ExactDuplicates">Rows that repeat an earlier row exactly (the rules' <c>dedupe</c>; also in
/// <paramref name="Dropped"/>, or among the rows written to another output); null when the rules look for none.</param>
/// <param name="FuzzyDuplicates">Rows that nearly repeat an earlier row; null when the rules look for none.</param>
public sealed record ClassifyTrainRecord(int Step, long RowsRead, long Kept, long Dropped, long Failed, long Unusable, long Sequences,
    double RowsPerSecond, double WaitedSeconds, bool Finished, long? ExactDuplicates = null, long? FuzzyDuplicates = null);

/// <summary>How <see cref="ClassifiedStream"/> runs, beside the rules.</summary>
public sealed class ClassifiedStreamOptions
{
    /// <summary>Training sequences stored that training has not reached yet, at most (<c>--classify-ahead</c>); the
    /// classifier waits beyond it.</summary>
    public long Ahead { get; init; } = 4096;

    /// <summary>Resume the classification folder's run (its manifest) and the store.</summary>
    public bool Resume { get; init; }

    /// <summary>Resume although the rules or an input changed.</summary>
    public bool Force { get; init; }

    /// <summary>How often a <c>classify</c> line is written.</summary>
    public TimeSpan ReportInterval { get; init; } = TimeSpan.FromSeconds(10);

    /// <summary>The pipeline's own options (commits, progress, the failure limit); its Resume, Force, Routed and
    /// Committing are set here.</summary>
    public ClassifyRunOptions Pipeline { get; init; } = new();

    public int PageSequences { get; init; } = 256;
    public int MaxPages { get; init; } = 8;
}

/// <summary>
/// The training data of <c>train --classify</c>: a classification run (<see cref="ClassifyPipeline"/>) over plain
/// data in <c>&lt;run&gt;/classified/</c>, whose rows routed to a training output are tokenised and appended to a
/// <see cref="SequenceStore"/> as they arrive, read by the trainer by position (<see cref="ISequenceStream"/>).
/// <para><b>In step.</b> Rows reach the store on the pipeline's router, in input order, before any commit that
/// includes them; at each pipeline commit the store commits first (its files synced, then its index), then the
/// pipeline writes its manifest. The trainer reads committed sequences only (a read past the last commit commits
/// first), so its checkpoint's position never passes the store's. The store is therefore never behind the manifest
/// nor the checkpoint; it may be ahead of the manifest (rows committed by the store after the manifest's last commit),
/// and a resume then skips that many rows as the pipeline routes them again, checking that the last one is the row the
/// store saw last. A resume replays nothing: training goes on from its checkpoint, classification from its manifest.</para>
/// <para><b>Back-pressure.</b> The router waits while the store holds <see cref="ClassifiedStreamOptions.Ahead"/>
/// sequences or more past what the trainer has asked for, which holds the pipeline's reader. A pause or a stop lets it
/// go.</para>
/// </summary>
public sealed class ClassifiedStream : ISequenceStream, IDisposable
{
    private readonly object _lock = new();
    private readonly ClassifyRules _rules;
    private readonly IReadOnlyList<string> _inputs;
    private readonly string _folder;
    private readonly HttpClient _http;
    private readonly string? _apiKey;
    private readonly ClassifiedStreamOptions _options;
    private readonly Func<JsonObject, List<TrainSequence>, string?> _tokenise;
    private readonly SequenceStore _store;
    private ClassifyPipeline? _pipeline;
    private Task? _run;
    private long _demand;
    private long _skip;
    private (int Input, long Ordinal)? _skipUntil;
    private volatile bool _draining;
    private volatile string? _stopped;
    private double _waited;
    private Timer? _timer;
    private long _lastReportRows;
    private readonly Stopwatch _clock = Stopwatch.StartNew();
    private TimeSpan _lastReportAt;
    private int _notes;

    /// <summary>
    /// Opens the store in <c>&lt;folder&gt;/sequences</c> as its last commit left it and checks it against the
    /// classification manifest in <paramref name="folder"/>. <paramref name="tokenise"/> turns a training record
    /// (<c>text</c>, or <c>prompt</c> and <c>completion</c>) into sequences, or says in a word why it gives none.
    /// </summary>
    public ClassifiedStream(ClassifyRules rules, IReadOnlyList<string> inputs, string folder, HttpClient http, string? apiKey,
        Func<JsonObject, List<TrainSequence>, string?> tokenise, ClassifiedStreamOptions? options = null)
    {
        _rules = rules;
        _inputs = inputs;
        _folder = Path.GetFullPath(folder);
        _http = http;
        _apiKey = apiKey;
        _tokenise = tokenise;
        _options = options ?? new ClassifiedStreamOptions();
        _store = SequenceStore.Open(Path.Combine(_folder, SequenceStore.FolderName), _options.PageSequences, _options.MaxPages);
        var manifest = ClassifyManifest.TryLoad(_folder);
        long committed = manifest?.Position.Rows ?? 0;
        if (manifest is null && _store.RowsSeen > 0)
        {
            _store.Dispose();
            throw new ClassifyException($"{_folder} holds training sequences but no classification manifest: the run's classified data is damaged.");
        }
        if (_store.RowsSeen < committed)
        {
            _store.Dispose();
            throw new ClassifyException($"The sequence store in {_folder} has seen {_store.RowsSeen} rows, fewer than the {committed} the " +
                                        "classification committed: the store is behind, which a crash cannot cause. The run's classified data is damaged.");
        }
        _skip = _store.RowsSeen - committed;
        _skipUntil = _skip > 0 ? _store.Last : null;
        HasRun = manifest is not null;
    }

    /// <summary>The folder held a classification run when the stream was opened.</summary>
    public bool HasRun { get; }

    /// <summary>The store (for the tests).</summary>
    public SequenceStore Store => _store;

    /// <summary>The pipeline, once started.</summary>
    public ClassifyPipeline? Pipeline => _pipeline;

    /// <summary>How the classification ended this session, once it has.</summary>
    public ClassifyResult? Result => _pipeline?.Result;

    /// <summary>Called with a <c>classify</c> line every <see cref="ClassifiedStreamOptions.ReportInterval"/>, when the
    /// inputs are exhausted and when the stream stops. From a timer's thread.</summary>
    public Action<ClassifyTrainRecord>? Report { get; init; }

    /// <summary>Called with a note about a row that gave no training sequence (the first 20 of them).</summary>
    public Action<string>? Note { get; init; }

    /// <summary>Called once when classification stops before the inputs are exhausted (the classifier failed, the
    /// server went), with why: the trainer pauses on it.</summary>
    public Action<string>? OnStopped { get; init; }

    /// <summary>The trainer's step, for the <c>classify</c> lines.</summary>
    public Func<int>? Step { get; init; }

    /// <summary>For the tests of crashes: called at <c>"store"</c> (a pipeline commit, before the store commits) and
    /// <c>"manifest"</c> (after the store committed, before the pipeline writes its manifest). Throwing there stops
    /// the pipeline with its files as a crash at that point leaves them; <see cref="Abandon"/> then closes the store
    /// without committing.</summary>
    public Action<string>? Fault { get; init; }

    /// <summary>Rows skipped at the start of this session because the store had them already.</summary>
    public long SkippedOnResume { get; private set; }

    public long Available
    {
        get
        {
            lock (_lock)
            {
                return _store.Durable;
            }
        }
    }

    public long? Total
    {
        get
        {
            lock (_lock)
            {
                return _store.Finished ? _store.Count : null;
            }
        }
    }

    public string? Stopped => _stopped;

    /// <summary>Seconds the trainer has waited for data in this session.</summary>
    public double WaitedSeconds
    {
        get
        {
            lock (_lock)
            {
                return _waited;
            }
        }
    }

    /// <summary>Starts classifying (nothing to do when the store already holds every row).</summary>
    public void Start()
    {
        if (_store.Finished)
        {
            return;
        }
        var o = _options.Pipeline;
        _pipeline = new ClassifyPipeline(_rules, _inputs, _folder, _http, _apiKey, new ClassifyRunOptions
        {
            Resume = HasRun || _options.Resume,
            Force = _options.Force,
            Limit = o.Limit,
            FailureLimit = o.FailureLimit,
            ProgressInterval = o.ProgressInterval,
            CheckpointInterval = o.CheckpointInterval,
            RoutedBuffer = o.RoutedBuffer,
            Routed = OnRouted,
            Committing = OnCommitting,
        });
        _timer = new Timer(_ => ReportNow(), null, _options.ReportInterval, _options.ReportInterval);
        _run = Task.Run(async () =>
        {
            string? stop = null;
            try
            {
                var result = await _pipeline.RunAsync().ConfigureAwait(false);
                if (result.State == ClassifyRunState.Finished && _skip > 0)
                {
                    stop = $"the classification finished with {_skip} row(s) the sequence store holds still to come: the run's classified data does not agree";
                }
                else if (result.State == ClassifyRunState.Finished)
                {
                    lock (_lock)
                    {
                        _store.Finish();
                        Monitor.PulseAll(_lock);
                    }
                    ReportNow();
                }
                else if (!_draining)
                {
                    stop = result.Error ?? $"classification ended early ({result.Reason})";
                }
            }
            catch (Exception e)
            {
                stop = e.Message;
            }
            if (stop is not null)
            {
                _stopped = $"the classifier stopped: {stop}";
                lock (_lock)
                {
                    Monitor.PulseAll(_lock);
                }
                OnStopped?.Invoke(_stopped);
                ReportNow();
            }
        });
    }

    /// <summary>A routed row, on the pipeline's router: to the store (or counted), then wait while the store is far
    /// enough ahead of training.</summary>
    private void OnRouted(RoutedRow row)
    {
        lock (_lock)
        {
            if (_abandoned)
            {
                throw new OperationCanceledException("abandoned: nothing more is stored");
            }
            if (_skip > 0)
            {
                _skip--;
                SkippedOnResume++;
                if (_skip == 0 && _skipUntil is { } last && (last.Input != row.Input || last.Ordinal != row.Row.Ordinal))
                {
                    throw new ClassifyException($"Resuming, the classification gave row {row.Row.Ordinal} of input {row.Input + 1} where the " +
                                                $"sequence store's last row was row {last.Ordinal} of input {last.Input + 1}: the run's classified data does not agree.");
                }
                return;
            }
            if (row.Failed)
            {
                _store.SkipRow(row.Input, row.Row.Ordinal, StoreRow.Failed);
            }
            else if (row.Output is null)
            {
                _store.SkipRow(row.Input, row.Row.Ordinal, StoreRow.Dropped, row.Match.Duplicate?.Kind ?? DedupeKind.New);
            }
            else if (!row.Train)
            {
                _store.SkipRow(row.Input, row.Row.Ordinal, StoreRow.Other, row.Match.Duplicate?.Kind ?? DedupeKind.New);
            }
            else
            {
                var record = new JsonObject();
                foreach (var (k, v) in row.Match.Record)
                {
                    record[k] = v;
                }
                var sequences = new List<TrainSequence>();
                string? problem = _tokenise(record, sequences);
                if (problem is null && sequences.Count > 0)
                {
                    _store.AddRow(row.Input, row.Row.Ordinal, sequences);
                    Monitor.PulseAll(_lock);
                }
                else
                {
                    _store.SkipRow(row.Input, row.Row.Ordinal, StoreRow.Unusable);
                    if (_notes++ < 20)
                    {
                        Note?.Invoke($"row {row.Row.Ordinal + 1} of {Path.GetFileName(_inputs[row.Input])} is not trained on: {problem ?? "no tokens"}" +
                                     (_notes == 20 ? " (further such rows are counted in the classify lines, not noted)" : ""));
                    }
                }
            }
            // Back-pressure: hold the pipeline while the store is far enough ahead of what training asked for.
            while (!_draining && _store.Count - _demand >= _options.Ahead)
            {
                Monitor.Wait(_lock, 250);
            }
        }
    }

    /// <summary>A pipeline commit, before its manifest is written: the store commits first.</summary>
    private void OnCommitting(ManifestPosition position)
    {
        lock (_lock)
        {
            if (_abandoned)
            {
                throw new OperationCanceledException("abandoned: nothing more is committed");
            }
            Fault?.Invoke("store");
            _store.Commit();
            Fault?.Invoke("manifest");
        }
    }

    public bool WaitFor(long end, TimeSpan timeout)
    {
        lock (_lock)
        {
            if (end > _demand)
            {
                _demand = end;
                Monitor.PulseAll(_lock);
            }
            var started = Stopwatch.GetTimestamp();
            try
            {
                while (true)
                {
                    if (_store.Finished)
                    {
                        return true;
                    }
                    if (_store.Count >= end)
                    {
                        if (_store.Durable < end)
                        {
                            _store.Commit();    // what training reads is committed first
                        }
                        return true;
                    }
                    var left = timeout - Stopwatch.GetElapsedTime(started);
                    if (_stopped is not null || left <= TimeSpan.Zero)
                    {
                        return false;
                    }
                    Monitor.Wait(_lock, left);
                }
            }
            finally
            {
                _waited += Stopwatch.GetElapsedTime(started).TotalSeconds;
            }
        }
    }

    public TrainSequence Read(long position)
    {
        lock (_lock)
        {
            return _store.Read(position);
        }
    }

    /// <summary>The <c>classify</c> line now.</summary>
    public ClassifyTrainRecord Snapshot()
    {
        lock (_lock)
        {
            var now = _clock.Elapsed;
            double span = (now - _lastReportAt).TotalSeconds;
            double rate = span > 0 ? (_store.RowsSeen - _lastReportRows) / span : 0;
            bool dedupe = _rules.Dedupe is not null;
            return new ClassifyTrainRecord(Step?.Invoke() ?? 0, _store.RowsSeen, _store.Kept, _store.Dropped, _store.Failed, _store.Unusable,
                _store.Count, Math.Round(rate, 2), Math.Round(_waited, 3), _store.Finished,
                dedupe ? _store.ExactDuplicates : null, dedupe ? _store.FuzzyDuplicates : null);
        }
    }

    private void ReportNow()
    {
        if (Report is null)
        {
            return;
        }
        ClassifyTrainRecord record;
        lock (_lock)
        {
            record = Snapshot();
            _lastReportRows = _store.RowsSeen;
            _lastReportAt = _clock.Elapsed;
        }
        try
        {
            Report(record);
        }
        catch (Exception)
        {
            // The report's failure is not the run's.
        }
    }

    /// <summary>Ends classification for this session: the pipeline pauses (what is in flight is decided and stored,
    /// every block closed, the manifest committed), the store commits, a last line is reported. Resumable.</summary>
    public void Stop()
    {
        _draining = true;
        _pipeline?.RequestPause();
        lock (_lock)
        {
            Monitor.PulseAll(_lock);
        }
        try
        {
            _run?.Wait();
        }
        catch (AggregateException)
        {
            // Reported through Stopped.
        }
        _timer?.Dispose();
        _timer = null;
        lock (_lock)
        {
            if (_store.Count > _store.Durable || !File.Exists(Path.Combine(_folder, SequenceStore.FolderName, SequenceStore.IndexFile)))
            {
                _store.Commit();
            }
        }
        if (_run is not null)
        {
            ReportNow();
        }
        _run = null;
    }

    /// <summary>For the tests of crashes: lets the pipeline go and closes the store's files as they are, committing
    /// nothing (what was appended since the last commit stays in the files, as the system may have written it).</summary>
    public void Abandon()
    {
        _abandoned = true;
        _draining = true;
        _pipeline?.RequestPause();
        lock (_lock)
        {
            Monitor.PulseAll(_lock);
        }
        try
        {
            _run?.Wait();
        }
        catch (AggregateException)
        {
        }
        _timer?.Dispose();
        _run = null;
        _store.Dispose();
    }

    private volatile bool _abandoned;

    public void Dispose()
    {
        if (_abandoned)
        {
            return;
        }
        Stop();
        _store.Dispose();
    }
}
