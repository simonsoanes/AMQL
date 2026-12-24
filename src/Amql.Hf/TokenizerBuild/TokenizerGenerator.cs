using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Hf.Tokenizers;

namespace Amql.Hf.TokenizerBuild;

/// <summary>How a generation runs: where (a run folder, or none for an estimate), what model the
/// estimates are for, and who hears about it.</summary>
public sealed class TokenizerRunOptions
{
    /// <summary>The run folder (log, control, state, result). Null: nothing is written (estimate).</summary>
    public string? RunDir { get; init; }

    /// <summary>Continue the run in <see cref="RunDir"/> from its saved state.</summary>
    public bool Resume { get; init; }

    /// <summary>Resume even though the corpus is not the one the run started on.</summary>
    public bool Force { get; init; }

    public TokenizerModelFacts? Model { get; init; }

    /// <summary>Every event as it is logged (the CLI prints from these).</summary>
    public Action<JsonObject>? OnEvent { get; init; }

    /// <summary>Corpus reading progress, in bytes.</summary>
    public Action<string, long>? OnReading { get; init; }

    public CancellationToken Cancel { get; init; }

    /// <summary>Keep every point in the result (estimate's curve).</summary>
    public bool KeepPoints { get; init; }

    /// <summary>Seconds between points at most (besides every <c>report_every</c> merges).</summary>
    public double PointSeconds { get; init; } = 2;

    /// <summary>Seconds between looks at control.json.</summary>
    public double ControlSeconds { get; init; } = 0.25;
}

/// <summary>What a generation ended with.</summary>
public sealed class TokenizerRunResult
{
    public required TokenizerBuilder Builder { get; init; }
    public required int Vocab { get; init; }
    public required long Tokens { get; init; }
    public required double BytesPerToken { get; init; }
    public long? Params { get; init; }
    public double? EmbeddingShare { get; init; }
    public required double Seconds { get; init; }
    public required IReadOnlyList<string> Files { get; init; }

    /// <summary><c>target</c>, <c>sweet_spot</c>, <c>exhausted</c> or <c>stopped</c>.</summary>
    public required string StoppedBecause { get; init; }
    public SweetSpot? SweetSpot { get; init; }
    public required IReadOnlyList<JsonObject> Points { get; init; }
}

/// <summary>
/// Runs a generation: stages, the sweet spot, points in <c>tokenizer.log.jsonl</c>, changes read from
/// <c>control.json</c>, the merges saved in <c>state/merges.bin</c> for a resume, and the tokenizer
/// files at the end. The log's events and the control fields are the contract with Studio, as
/// docs/tokenizer-generator.md lists them.
/// </summary>
public sealed class TokenizerGenerator
{
    public const string LogFile = "tokenizer.log.jsonl";
    public const string ControlFile = "control.json";
    public const string StateFile = "state/merges.bin";

    private static readonly string[] NeedsRereading =
        ["split", "splitters", "hard_splitters", "normalizer", "system_tokens", "tokens", "digit_group", "reserved"];

    private readonly TokenizerBuilder _b;
    private readonly TokenizerRunOptions _o;
    private readonly TokenizerEstimator _est;
    private readonly List<TokenizerStage> _stages;
    private readonly List<JsonObject> _points = [];
    private readonly Stopwatch _clock = Stopwatch.StartNew();
    private int _stage;
    private bool _paused;
    private string? _stopRequest;
    private DateTime _controlStamp = DateTime.MinValue;
    private string? _controlText;
    private double _lastControlLook = -1;
    private double _lastPoint;
    private int _mergesAtLastPoint;
    private double _rateClock;
    private int _rateMerges;
    private double _rate;
    private int _savedMerges;
    private bool _stateDirty = true;

    private TokenizerGenerator(TokenizerBuilder builder, TokenizerRunOptions options, int stage)
    {
        _b = builder;
        _o = options;
        _stages = builder.Spec.EffectiveStages();
        _stage = Math.Min(stage, _stages.Count - 1);
        _est = new TokenizerEstimator(options.Model, builder.Trainer.BaseVocab, builder.Trainer.BaseTokens, builder.Trainer.Bytes);
        _est.Configure(builder.Spec);
        _est.Reevaluate(builder.Trainer.Merges);
    }

    private TokenizerSpec Spec => _b.Spec;
    private BpeTrainer T => _b.Trainer;

    // ── entry points ─────────────────────────────────────────────────────

    /// <summary>A new generation from data (or, with <see cref="TokenizerRunOptions.Resume"/>, the
    /// run in the folder continued; then <paramref name="spec"/> and <paramref name="data"/> may be
    /// null and are read from the run).</summary>
    public static TokenizerRunResult Run(TokenizerSpec? spec, IReadOnlyList<string>? data, long? sampleBytes, TokenizerRunOptions options)
    {
        if (options.Resume)
        {
            return Resume(data, options);
        }
        spec ??= new TokenizerSpec();
        if (data is { Count: > 0 })
        {
            spec.Data = TokenizerCorpus.Files(data).Select(Amql.Hf.Datasets.DataFiles.Full).ToList();
        }
        spec.SampleBytes = sampleBytes;
        if (options.RunDir is { } run && File.Exists(Path.Combine(run, LogFile)))
        {
            throw new TokenizerException($"'{run}' already holds a tokenizer run: --resume continues it, or give another --out");
        }
        if (spec.IsAuto && options.Model is null)
        {
            throw new TokenizerException("finding the sweet spot (--vocab auto) needs the model: a container, or --hidden with --body-params or --layers");
        }
        var builder = TokenizerBuilder.Open(spec, spec.Data, sampleBytes, b => options.OnReading?.Invoke("reading", b));
        return Run(builder, options);
    }

    /// <summary>Runs a builder (a new one, or one continued from a tokenizer's merges: <c>adapt</c>).</summary>
    public static TokenizerRunResult Run(TokenizerBuilder builder, TokenizerRunOptions options)
    {
        if (builder.Spec.IsAuto && options.Model is null)
        {
            throw new TokenizerException("finding the sweet spot (--vocab auto) needs the model: a container, or --hidden with --body-params or --layers");
        }
        var generator = new TokenizerGenerator(builder, options, StageFor(builder));
        return generator.Loop(resumedFrom: null);
    }

    private static int StageFor(TokenizerBuilder builder)
    {
        // A builder continued from merges starts in the first stage it has not finished.
        var stages = builder.Spec.EffectiveStages();
        for (int i = 0; i < stages.Count - 1; i++)
        {
            if (stages[i].UntilVocab is not { } until || builder.Trainer.Vocab < until)
            {
                return i;
            }
        }
        return stages.Count - 1;
    }

    private static TokenizerRunResult Resume(IReadOnlyList<string>? data, TokenizerRunOptions options)
    {
        string run = options.RunDir ?? throw new TokenizerException("--resume needs the run folder (--out)");
        string specPath = Path.Combine(run, TokenizerSpec.FileName);
        string statePath = Path.Combine(run, StateFile);
        if (!File.Exists(specPath) || !File.Exists(statePath))
        {
            throw new TokenizerException($"'{run}' has no saved tokenizer run ({TokenizerSpec.FileName} and {StateFile})");
        }
        var spec = TokenizerSpec.Load(specPath);
        var files = data is { Count: > 0 } ? TokenizerCorpus.Files(data).Select(Amql.Hf.Datasets.DataFiles.Full).ToList() : spec.Data;
        spec.Data = files;
        var (merges, segmentsFrom, stage) = ReadState(statePath);
        var builder = TokenizerBuilder.Open(spec, files, spec.SampleBytes, b => options.OnReading?.Invoke("reading", b));
        string? savedHash = (string?)spec.Provenance?["corpus"]?["hash"];
        if (savedHash is not null && savedHash != builder.Corpus.Hash && !options.Force)
        {
            throw new TokenizerException($"the corpus changed since the run started ({savedHash} → {builder.Corpus.Hash}); --force continues anyway");
        }
        builder.Trainer.Restore(merges, segmentsFrom, segmentsFrom is not null ? builder.Segments() : null);
        var generator = new TokenizerGenerator(builder, options, stage) { _savedMerges = merges.Count, _stateDirty = false };
        return generator.Loop(resumedFrom: builder.Trainer.Vocab);
    }

    // ── the loop ─────────────────────────────────────────────────────────

    private TokenizerRunResult Loop(int? resumedFrom)
    {
        try
        {
            return LoopCore(resumedFrom);
        }
        catch (Exception ex) when (_started)
        {
            // After start, a failure is logged so a reader of the log sees why the run ended.
            try { Emit("error", new JsonObject { ["message"] = ex.Message }); } catch (IOException) { }
            throw;
        }
    }

    private bool _started;

    private TokenizerRunResult LoopCore(int? resumedFrom)
    {
        if (_o.RunDir is { } run)
        {
            Directory.CreateDirectory(Path.Combine(run, "state"));
            SaveSpec();
            // A control.json already there is from before this run started: not applied.
            string control = Path.Combine(run, ControlFile);
            if (File.Exists(control))
            {
                _controlStamp = File.GetLastWriteTimeUtc(control);
                _controlText = File.ReadAllText(control);
            }
        }
        Emit("start", new JsonObject
        {
            ["spec"] = Spec.ToJson(),
            ["corpus"] = _b.Corpus.ToJson(),
            ["model"] = _o.Model?.ToJson(),
            ["resumed_from"] = resumedFrom,
        });
        _started = true;
        EnterStage(_stage);
        Point();

        string stopped;
        while (true)
        {
            if (_o.Cancel.IsCancellationRequested)
            {
                stopped = "stopped";
                break;
            }
            PollControl();
            if (_paused)
            {
                Thread.Sleep(100);
                continue;
            }
            if (_stopRequest is { } request)
            {
                if (request == "best" && _o.Model is not null)
                {
                    var best = _est.Evaluate(T.Vocab, T.Merges, exhausted: false);
                    TruncateTo(Math.Max(best.Vocab, MinVocab));
                }
                stopped = "stopped";
                break;
            }
            var stage = _stages[_stage];
            bool last = _stage == _stages.Count - 1;
            if (stage.UntilVocab is { } until && !stage.UntilAuto && T.Vocab >= until)
            {
                if (last)
                {
                    stopped = "target";
                    break;
                }
                EnterStage(_stage + 1);
                continue;
            }
            if (last && stage.UntilAuto)
            {
                var spot = _est.Evaluate(T.Vocab, T.Merges, exhausted: false);
                if (spot.Confirmed)
                {
                    FinishAtSweetSpot(spot);
                    stopped = "sweet_spot";
                    break;
                }
            }
            if (T.Vocab >= Spec.MaxVocab)
            {
                if (last && stage.UntilAuto)
                {
                    FinishAtSweetSpot(_est.Evaluate(T.Vocab, T.Merges, exhausted: true));
                    stopped = "sweet_spot";
                }
                else
                {
                    stopped = "target";
                }
                break;
            }
            var merge = T.Step();
            if (merge is null)
            {
                if (!last)
                {
                    EnterStage(_stage + 1);
                    continue;
                }
                if (stage.UntilAuto && _o.Model is not null)
                {
                    FinishAtSweetSpot(_est.Evaluate(T.Vocab, T.Merges, exhausted: true));
                }
                stopped = "exhausted";
                break;
            }
            _stateDirty = true;
            _est.Observe(T.Vocab, merge.Value.Count, merge.Value.TokensAfter);
            double now = _clock.Elapsed.TotalSeconds;
            if (T.Merges.Count - _mergesAtLastPoint >= Math.Max(1, Spec.ReportEvery) || now - _lastPoint >= _o.PointSeconds)
            {
                Point();
            }
        }

        Point();
        var files = new List<string>();
        if (_o.RunDir is { } dir)
        {
            SaveState();
            SaveSpec();
            files.AddRange(_b.Write(dir, contextLength: _o.Model?.ContextLength));
        }
        long tokens = T.Tokens;
        var result = new TokenizerRunResult
        {
            Builder = _b,
            Vocab = T.Vocab,
            Tokens = tokens,
            BytesPerToken = (double)T.Bytes / Math.Max(1, tokens),
            Params = _est.Params(T.Vocab),
            EmbeddingShare = _est.EmbeddingShare(T.Vocab),
            Seconds = _clock.Elapsed.TotalSeconds,
            Files = files,
            StoppedBecause = stopped,
            SweetSpot = _sweetSpot,
            Points = _points,
        };
        Emit("done", new JsonObject
        {
            ["vocab"] = result.Vocab,
            ["tokens"] = result.Tokens,
            ["bytes_per_token"] = Round(result.BytesPerToken),
            ["params"] = result.Params,
            ["embedding_share"] = result.EmbeddingShare is { } s ? Round(s) : null,
            ["seconds"] = Round(result.Seconds),
            ["files"] = new JsonArray(files.Select(f => (JsonNode)f).ToArray()),
            ["stopped_because"] = stopped,
        });
        return result;
    }

    private int MinVocab => Math.Max(T.BaseVocab, Spec.MinVocab ?? T.BaseVocab);

    private SweetSpot? _sweetSpot;

    private void FinishAtSweetSpot(SweetSpot spot)
    {
        int vocab = Math.Min(T.Vocab, Math.Max(spot.Vocab, MinVocab));
        TruncateTo(vocab);
        long tokens = vocab == T.BaseVocab ? T.BaseTokens : T.Merges[^1].TokensAfter;
        _sweetSpot = spot with { Vocab = vocab, Cost = _est.Cost(vocab, tokens), Confirmed = true };
        Emit("sweet_spot", new JsonObject
        {
            ["vocab"] = vocab,
            ["bound_by"] = spot.BoundBy,
            ["cost"] = _est.Cost(vocab, tokens),
            ["bytes_per_token"] = Round((double)T.Bytes / Math.Max(1, tokens)),
            ["params"] = _est.Params(vocab),
        });
    }

    private void TruncateTo(int vocab)
    {
        if (vocab < T.Vocab)
        {
            T.Truncate(vocab);
            _est.Reevaluate(T.Merges);
            _stateDirty = true;
            _savedMerges = Math.Min(_savedMerges, T.Merges.Count);
            _rewriteState = true;
        }
    }

    private bool _rewriteState;

    private void EnterStage(int index)
    {
        _stage = index;
        var stage = _stages[index];
        _b.EnterStage(stage);
        var rules = T.Rules;
        Emit("stage", new JsonObject
        {
            ["index"] = index,
            ["level"] = TokenizerSpec.LevelName(stage.Level),
            ["until_vocab"] = stage.UntilAuto ? "auto" : stage.UntilVocab is { } u ? u : null,
            ["max_token_bytes"] = rules.MaxTokenBytes,
            ["max_word_bytes"] = rules.MaxWordBytes,
            ["max_words"] = rules.MaxWords,
            ["min_count"] = rules.MinCount,
        });
    }

    // ── points ───────────────────────────────────────────────────────────

    private void Point()
    {
        double now = _clock.Elapsed.TotalSeconds;
        int merges = T.Merges.Count;
        if (now - _rateClock >= 1 || _rateMerges > merges)
        {
            if (now > _rateClock && merges >= _rateMerges)
            {
                _rate = (merges - _rateMerges) / (now - _rateClock);
            }
            _rateClock = now;
            _rateMerges = merges;
        }
        int vocab = T.Vocab;
        long tokens = T.Tokens;
        long? lastCount = merges > 0 ? T.Merges[^1].Count : null;
        var stage = _stages[_stage];
        int? target = stage.UntilAuto ? null : _stages[^1].UntilVocab is { } u && !_stages[^1].UntilAuto ? Math.Min(u, Spec.MaxVocab) : null;
        long? parameters = _est.Params(vocab);
        int start = Math.Max(0, merges - 8);
        var newest = new JsonArray();
        for (int i = merges - 1; i >= start; i--)
        {
            newest.Add(T.TokenText(T.BaseVocab + i));
        }
        JsonObject? best = null;
        if (_o.Model is not null)
        {
            var spot = _est.Evaluate(vocab, T.Merges, exhausted: false);
            best = new JsonObject { ["vocab"] = spot.Vocab, ["cost"] = spot.Cost, ["bound_by"] = spot.BoundBy };
        }
        var point = new JsonObject
        {
            ["vocab"] = vocab,
            ["merges"] = merges,
            ["tokens"] = tokens,
            ["bytes_per_token"] = Round((double)T.Bytes / Math.Max(1, tokens)),
            ["cost"] = _est.Cost(vocab, tokens),
            ["cost_relative"] = _est.CostRelative(vocab, tokens) is { } cr ? Round(cr) : null,
            ["params"] = parameters,
            ["embedding_params"] = _est.EmbeddingParams(vocab),
            ["embedding_share"] = _est.EmbeddingShare(vocab) is { } es ? Round(es) : null,
            ["model_bytes"] = parameters * _o.Model?.BytesPerParam,
            ["train_bytes"] = parameters * 16,
            ["last_count"] = lastCount,
            ["support_ok"] = lastCount is { } lc ? _est.SupportOk(lc, tokens) : null,
            ["entropy_bits_per_byte"] = Round(T.EntropyBitsPerByte),
            ["word_coverage"] = T.WordCoverage is { } wc ? Round(wc) : null,
            ["longest_token_bytes"] = T.LongestTokenBytes,
            ["newest"] = newest,
            ["merges_per_second"] = Round(_rate),
            ["eta_seconds"] = target is { } t && _rate > 0 ? Round(Math.Max(0, t - vocab) / _rate) : null,
            ["best"] = best,
            // Beyond the design's list: the stage, and how far the context reaches in bytes.
            ["stage"] = _stage,
            ["level"] = TokenizerSpec.LevelName(T.Rules.Level),
            ["context_bytes"] = _o.Model?.ContextLength is { } ctx ? (long)(ctx * (double)T.Bytes / Math.Max(1, tokens)) : null,
        };
        _lastPoint = now;
        _mergesAtLastPoint = merges;
        var logged = Emit("point", point);
        if (_o.KeepPoints)
        {
            _points.Add(logged);
        }
        if (_o.RunDir is not null && _stateDirty)
        {
            SaveState();
        }
    }

    private static double Round(double v) => Math.Round(v, 6);

    // ── control ──────────────────────────────────────────────────────────

    private void PollControl()
    {
        if (_o.RunDir is not { } run)
        {
            return;
        }
        double now = _clock.Elapsed.TotalSeconds;
        if (_lastControlLook >= 0 && now - _lastControlLook < _o.ControlSeconds)
        {
            return;
        }
        _lastControlLook = now;
        string path = Path.Combine(run, ControlFile);
        if (!File.Exists(path))
        {
            return;
        }
        DateTime stamp = File.GetLastWriteTimeUtc(path);
        // A file timestamp can be coarse: two writes close together may share one. So a file written
        // in the last two seconds is read again and applied when its text differs.
        if (stamp == _controlStamp && DateTime.UtcNow - stamp > TimeSpan.FromSeconds(2))
        {
            return;
        }
        string text;
        JsonObject control;
        try
        {
            text = File.ReadAllText(path);
            if (stamp == _controlStamp && text == _controlText)
            {
                return;
            }
            control = JsonNode.Parse(text)!.AsObject();
        }
        catch (Exception e) when (e is IOException or JsonException or InvalidOperationException or NullReferenceException)
        {
            // Mid-write, or not JSON: looked at again next time.
            return;
        }
        _controlStamp = stamp;
        _controlText = text;
        ApplyControl(control);
    }

    /// <summary>Applies one control request and answers it with a <c>control</c> event (and a point).</summary>
    public void ApplyControl(JsonObject control)
    {
        var applied = new JsonArray();
        var refused = new JsonObject();
        int? truncatedTo = null;
        bool rulesChanged = false, estimatesChanged = false;
        var stage = _stages[_stage];

        void Truncated(int vocab)
        {
            int before = T.Vocab;
            TruncateTo(vocab);
            if (T.Vocab < before)
            {
                truncatedTo = T.Vocab;
            }
        }

        foreach (var (field, value) in control)
        {
            try
            {
                switch (field)
                {
                    case "seq":
                        continue;
                    case "pause":
                    {
                        bool pause = value!.GetValue<bool>();
                        if (pause != _paused)
                        {
                            _paused = pause;
                            Emit(pause ? "paused" : "resumed", new JsonObject { ["vocab"] = T.Vocab });
                        }
                        break;
                    }
                    case "stop":
                    {
                        string how = value!.GetValue<string>();
                        if (how is not ("here" or "best"))
                        {
                            refused[field] = "stop is \"here\" or \"best\"";
                            continue;
                        }
                        if (how == "best" && _o.Model is null)
                        {
                            refused[field] = "\"best\" needs the model for the estimates";
                            continue;
                        }
                        _stopRequest = how;
                        _paused = false;
                        break;
                    }
                    case "vocab":
                    {
                        var last = _stages[^1];
                        if (value is JsonValue v && v.TryGetValue(out string? s) && s == "auto")
                        {
                            if (_o.Model is null)
                            {
                                refused[field] = "auto needs the model for the estimates";
                                continue;
                            }
                            Spec.Vocab = null;
                            last.UntilAuto = true;
                            last.UntilVocab = null;
                            SyncLastStage();
                            break;
                        }
                        int target = value!.GetValue<int>();
                        if (target < MinVocab || target > Spec.MaxVocab)
                        {
                            refused[field] = $"must be between {MinVocab} and max_vocab {Spec.MaxVocab}";
                            continue;
                        }
                        Spec.Vocab = target;
                        last.UntilAuto = false;
                        last.UntilVocab = target;
                        SyncLastStage();
                        if (target < T.Vocab)
                        {
                            Truncated(target);
                            if (_stage != _stages.Count - 1)
                            {
                                _stage = _stages.Count - 1;
                                rulesChanged = true;
                            }
                        }
                        break;
                    }
                    case "rollback":
                    {
                        int to = value!.GetValue<int>();
                        if (to < T.BaseVocab || to > T.Vocab)
                        {
                            refused[field] = $"must be between {T.BaseVocab} and the current size {T.Vocab}";
                            continue;
                        }
                        Truncated(to);
                        rulesChanged = true;
                        break;
                    }
                    case "level":
                        stage.Level = TokenizerSpec.ParseLevel(value!.GetValue<string>());
                        if (Spec.Stages.Count == 0) Spec.Level = stage.Level;
                        rulesChanged = true;
                        break;
                    case "max_token_bytes":
                        stage.MaxTokenBytes = Positive(value, 2);
                        if (Spec.Stages.Count == 0) Spec.MaxTokenBytes = stage.MaxTokenBytes.Value;
                        rulesChanged = true;
                        break;
                    case "max_word_bytes":
                        stage.MaxWordBytes = Positive(value, 2);
                        if (Spec.Stages.Count == 0) Spec.MaxWordBytes = stage.MaxWordBytes.Value;
                        rulesChanged = true;
                        break;
                    case "max_words":
                        stage.MaxWords = Positive(value, 1);
                        if (Spec.Stages.Count == 0) Spec.MaxWords = stage.MaxWords.Value;
                        rulesChanged = true;
                        break;
                    case "min_count":
                        stage.MinCount = Positive(value, 1);
                        if (Spec.Stages.Count == 0) Spec.MinCount = stage.MinCount.Value;
                        rulesChanged = true;
                        break;
                    case "max_vocab":
                    {
                        int max = Positive(value, T.BaseVocab);
                        Spec.MaxVocab = max;
                        _est.MaxVocab = max;
                        estimatesChanged = true;
                        if (max < T.Vocab)
                        {
                            Truncated(max);
                        }
                        break;
                    }
                    case "support":
                        Spec.Support = value!.GetValue<long>();
                        estimatesChanged = true;
                        break;
                    case "max_embedding_share":
                    {
                        double share = value!.GetValue<double>();
                        if (share is <= 0 or >= 1)
                        {
                            refused[field] = "must be between 0 and 1";
                            continue;
                        }
                        Spec.MaxEmbeddingShare = share;
                        estimatesChanged = true;
                        break;
                    }
                    case "train_tokens":
                        Spec.TrainTokens = value is null ? null : value.GetValue<long>();
                        estimatesChanged = true;
                        break;
                    case "patience":
                        Spec.Patience = value is null ? null : Positive(value, 1);
                        estimatesChanged = true;
                        break;
                    case "ban":
                    {
                        var reasons = new List<string>();
                        foreach (var item in AsList(value))
                        {
                            var (removed, why) = T.Ban(item, _b.Nfc);
                            if (why is not null)
                            {
                                reasons.Add($"{item}: {why}");
                                continue;
                            }
                            if (!Spec.Ban.Contains(item)) Spec.Ban.Add(item);
                            if (removed > 0)
                            {
                                truncatedTo = T.Vocab;
                                _rewriteState = true;
                                _savedMerges = 0;
                                estimatesChanged = true;
                                rulesChanged = true;
                            }
                        }
                        if (reasons.Count > 0)
                        {
                            refused[field] = string.Join("; ", reasons);
                        }
                        break;
                    }
                    case "pin":
                    {
                        var reasons = new List<string>();
                        foreach (var item in AsList(value))
                        {
                            if (T.Pin(item, _b.Nfc) is { } why)
                            {
                                reasons.Add($"{item}: {why}");
                            }
                        }
                        _stateDirty = true;
                        estimatesChanged = true;
                        if (reasons.Count > 0)
                        {
                            refused[field] = string.Join("; ", reasons);
                        }
                        break;
                    }
                    case "snapshot":
                        if (value!.GetValue<bool>())
                        {
                            Snapshot();
                        }
                        break;
                    case var f when NeedsRereading.Contains(f):
                        refused[field] = "changing it needs the corpus read again: start again, or use tokenizer adapt";
                        continue;
                    default:
                        refused[field] = "unknown field";
                        continue;
                }
                applied.Add(field);
            }
            catch (Exception e) when (e is InvalidOperationException or FormatException or TokenizerException or NullReferenceException or ArgumentException)
            {
                refused[field] = e.Message;
            }
        }
        if (rulesChanged)
        {
            _b.EnterStage(_stages[_stage]);
            // A schedule keeps the stage's new settings in the spec too.
            if (_stage < Spec.Stages.Count)
            {
                var saved = Spec.Stages[_stage];
                var now = _stages[_stage];
                saved.Level = now.Level;
                saved.MaxTokenBytes = now.MaxTokenBytes;
                saved.MaxWordBytes = now.MaxWordBytes;
                saved.MaxWords = now.MaxWords;
                saved.MinCount = now.MinCount;
            }
        }
        if (estimatesChanged || truncatedTo is not null)
        {
            _est.Configure(Spec);
            _est.Reevaluate(T.Merges);
        }
        var answer = new JsonObject
        {
            ["seq"] = control["seq"]?.DeepClone(),
            ["applied"] = applied,
            ["refused"] = refused,
        };
        if (truncatedTo is { } tt)
        {
            answer["truncated_to"] = tt;
        }
        Emit("control", answer);
        SaveSpec();
        Point();
    }

    private void SyncLastStage()
    {
        if (Spec.Stages.Count > 0)
        {
            var last = Spec.Stages[^1];
            last.UntilVocab = _stages[^1].UntilVocab;
            last.UntilAuto = _stages[^1].UntilAuto;
        }
    }

    private static int Positive(JsonNode? value, int least)
    {
        int v = value!.GetValue<int>();
        if (v < least)
        {
            throw new ArgumentException($"must be at least {least}");
        }
        return v;
    }

    private static IEnumerable<string> AsList(JsonNode? value) => value switch
    {
        JsonArray a => a.Select(x => x!.GetValue<string>()),
        JsonValue v => [v.GetValue<string>()],
        _ => [],
    };

    private void Snapshot()
    {
        if (_o.RunDir is not { } run)
        {
            return;
        }
        _b.Write(run, contextLength: _o.Model?.ContextLength);
        Emit("snapshot", new JsonObject { ["vocab"] = T.Vocab, ["path"] = Path.GetFullPath(Path.Combine(run, "tokenizer.json")) });
    }

    // ── files ────────────────────────────────────────────────────────────

    /// <summary>Logs an event and hands it on, as read back from its line (so a reader in the process
    /// sees exactly what a reader of the file sees).</summary>
    private JsonObject Emit(string name, JsonObject fields)
    {
        var e = new JsonObject { ["event"] = name, ["time"] = DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture) };
        foreach (var (k, v) in fields.ToList())
        {
            fields.Remove(k);
            e[k] = v;
        }
        string line = e.ToJsonString();
        if (_o.RunDir is { } run)
        {
            File.AppendAllText(Path.Combine(run, LogFile), line + "\n", new UTF8Encoding(false));
        }
        var parsed = JsonNode.Parse(line)!.AsObject();
        _o.OnEvent?.Invoke(parsed);
        return parsed;
    }

    private void SaveSpec()
    {
        if (_o.RunDir is not { } run)
        {
            return;
        }
        var spec = Spec.Clone();
        var provenance = spec.Provenance ?? new JsonObject();
        provenance["corpus"] = _b.Corpus.ToJson();
        spec.Provenance = provenance;
        string path = Path.Combine(run, TokenizerSpec.FileName);
        spec.Save(path + ".tmp");
        File.Move(path + ".tmp", path, true);
        _b.Spec.Provenance = provenance;
    }

    private const uint StateMagic = 0x4B544D41; // "AMTK"
    private const int StateHeaderBytes = 20;
    private const int RecordBytes = 32;

    /// <summary>Writes <c>state/merges.bin</c>: a header (magic, version, segments-from or -1, stage,
    /// count) and per merge left, right (int32), count, joins, tokens after (int64). Appends when
    /// only merges were added; rewrites after a truncation.</summary>
    private void SaveState()
    {
        if (_o.RunDir is not { } run)
        {
            return;
        }
        string path = Path.Combine(run, StateFile);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        var merges = T.Merges;
        bool rewrite = _rewriteState || !File.Exists(path) || _savedMerges > merges.Count;
        using (var fs = new FileStream(path, rewrite ? FileMode.Create : FileMode.Open, FileAccess.ReadWrite))
        using (var w = new BinaryWriter(fs))
        {
            int from = rewrite ? 0 : _savedMerges;
            fs.Position = 0;
            w.Write(StateMagic);
            w.Write(1);
            w.Write(T.SegmentsFrom ?? -1);
            w.Write(_stage);
            w.Write(merges.Count);
            fs.Position = StateHeaderBytes + (long)from * RecordBytes;
            for (int i = from; i < merges.Count; i++)
            {
                var m = merges[i];
                w.Write(m.Left);
                w.Write(m.Right);
                w.Write(m.Count);
                w.Write(m.Applied);
                w.Write(m.TokensAfter);
            }
            fs.SetLength(StateHeaderBytes + (long)merges.Count * RecordBytes);
        }
        _savedMerges = merges.Count;
        _rewriteState = false;
        _stateDirty = false;
    }

    /// <summary>Reads <c>state/merges.bin</c>.</summary>
    public static (List<BpeMerge> Merges, int? SegmentsFrom, int Stage) ReadState(string path)
    {
        using var r = new BinaryReader(File.OpenRead(path));
        if (r.ReadUInt32() != StateMagic || r.ReadInt32() != 1)
        {
            throw new TokenizerException($"'{path}' is not a tokenizer run's saved state");
        }
        int segmentsFrom = r.ReadInt32();
        int stage = r.ReadInt32();
        int count = r.ReadInt32();
        var merges = new List<BpeMerge>(count);
        for (int i = 0; i < count; i++)
        {
            merges.Add(new BpeMerge(r.ReadInt32(), r.ReadInt32(), r.ReadInt64(), r.ReadInt64(), r.ReadInt64()));
        }
        return (merges, segmentsFrom < 0 ? null : segmentsFrom, stage);
    }
}
