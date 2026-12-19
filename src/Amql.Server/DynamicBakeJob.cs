using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Cli;
using Amql.Inference.DynamicAdapters;

namespace Amql.Server;

// ── A bake inside the serving process (docs/server.md, "Dynamic adapters", "Baking on the server") ─────────
//
// The bake of amql-cli dynamic-adapters bake (DynamicBake.BakePrefix), run on a thread of its own at below-normal
// priority over the engine and weights the model already serves from: every piece of its device work is a guest turn
// of the model's batch scheduler (BatchScheduler.Guest.cs), so requests keep being admitted and decoded between
// them. A version whose gate passes is kept ready (a caller's bake) or activated and the host refreshed at once (an
// automatic one, or "activate": true); a rejected, failed or cancelled one leaves the active version as it was. Only a
// finished version (ready or active) is ever sent to the peers, never anything of a bake in progress.

/// <summary>The options of a bake, as <c>POST …/dynamic-adapters/bake</c> takes them (the CLI's, by their JSON names).</summary>
public sealed record DynamicBakeOptions
{
    public long MinSeen { get; init; } = 20;
    public double Holdout { get; init; } = 0.2;
    public int MaxPerScenario { get; init; } = 24;
    public int MaxTokens { get; init; } = 4096;
    public IReadOnlyList<int>? Layers { get; init; }
    public int Rank { get; init; } = 8;
    public double Alpha { get; init; } = 16;
    public double LearningRate { get; init; } = 2e-3;
    public int Steps { get; init; } = 120;
    public int BatchSize { get; init; } = 24;
    public int EvalEvery { get; init; } = 10;
    public double StopMargin { get; init; } = 0.03;
    public bool EarlyStop { get; init; } = true;
    public double MinPass { get; init; } = 0.9;
    public double MinTail { get; init; } = 0.9;
    public bool Force { get; init; }
    public bool DryRun { get; init; }

    /// <summary>Whether a version that passes its gate is served at once. A bake a caller asks for keeps it as
    /// <c>ready</c> (verified, not served) unless it says <c>"activate": true</c>; one started in auto mode activates.</summary>
    public bool Activate { get; init; }

    /// <summary>The bake's settings over a model's store: these options, and the container and store named for the
    /// log (the server's bake opens neither: it has both).</summary>
    public DynamicBakeSettings Settings(string containerDir, string root) => new()
    {
        ContainerDir = containerDir,
        Root = root,
        MinSeen = MinSeen,
        Holdout = Holdout,
        MaxPerScenario = MaxPerScenario,
        MaxTokens = MaxTokens,
        Layers = Layers,
        Rank = Rank,
        Alpha = Alpha,
        LearningRate = LearningRate,
        Steps = Steps,
        BatchSize = BatchSize,
        EvalEvery = EvalEvery,
        MinPass = MinPass,
        MinTail = MinTail,
        StopMargin = StopMargin,
        EarlyStop = EarlyStop,
        Force = Force,
        DryRun = DryRun,
        Activate = Activate,
    };

    /// <summary>As JSON, by the names the route takes.</summary>
    public JsonObject ToJson() => new()
    {
        ["min_seen"] = MinSeen,
        ["holdout"] = Holdout,
        ["max_per_scenario"] = MaxPerScenario,
        ["max_tokens"] = MaxTokens,
        ["layers"] = Layers is null ? null : new JsonArray(Layers.Select(l => (JsonNode?)l).ToArray()),
        ["rank"] = Rank,
        ["alpha"] = Alpha,
        ["lr"] = LearningRate,
        ["steps"] = Steps,
        ["batch"] = BatchSize,
        ["eval_every"] = EvalEvery,
        ["min_pass"] = MinPass,
        ["min_tail"] = MinTail,
        ["stop_margin"] = StopMargin,
        ["early_stop"] = EarlyStop,
        ["force"] = Force,
        ["dry_run"] = DryRun,
        ["activate"] = Activate,
    };

    /// <summary>The options a request body sets, over the defaults; a value out of its range is a 400.</summary>
    public static DynamicBakeOptions From(JsonElement body)
    {
        var o = new DynamicBakeOptions();
        long? Long(string name) => body.TryGetProperty(name, out var v) && v.ValueKind != JsonValueKind.Null
            ? v.ValueKind == JsonValueKind.Number && v.TryGetInt64(out long x) ? x : throw new ApiException(400, $"'{name}' is a whole number", param: name)
            : null;
        double? Double(string name) => body.TryGetProperty(name, out var v) && v.ValueKind != JsonValueKind.Null
            ? v.ValueKind == JsonValueKind.Number ? v.GetDouble() : throw new ApiException(400, $"'{name}' is a number", param: name)
            : null;
        int Int(string name, int def, int min, int max = int.MaxValue)
        {
            long? x = Long(name);
            return x is null ? def : x >= min && x <= max ? (int)x.Value : throw new ApiException(400, $"'{name}' is from {min} to {max}", param: name);
        }
        double Real(string name, double def, double min, double max, bool maxOpen = false)
        {
            double? x = Double(name);
            return x is null ? def
                : x >= min && (maxOpen ? x < max : x <= max) && double.IsFinite(x.Value) ? x.Value
                : throw new ApiException(400, $"'{name}' is from {min.ToString(CultureInfo.InvariantCulture)} to {max.ToString(CultureInfo.InvariantCulture)}{(maxOpen ? " (not included)" : "")}", param: name);
        }
        IReadOnlyList<int>? layers = null;
        if (body.TryGetProperty("layers", out var lv) && lv.ValueKind != JsonValueKind.Null)
        {
            layers = lv.ValueKind == JsonValueKind.Array && lv.EnumerateArray().All(e => e.ValueKind == JsonValueKind.Number && e.TryGetInt32(out int l) && l >= 0)
                ? lv.EnumerateArray().Select(e => e.GetInt32()).Distinct().Order().ToList()
                : throw new ApiException(400, "'layers' is a list of layer numbers", param: "layers");
            if (layers.Count == 0)
            {
                throw new ApiException(400, "'layers' names no layer (leave it out for the default)", param: "layers");
            }
        }
        return o with
        {
            MinSeen = Long("min_seen") is { } ms ? ms >= 1 ? ms : throw new ApiException(400, "'min_seen' is 1 or more", param: "min_seen") : o.MinSeen,
            Holdout = Real("holdout", o.Holdout, 0, 1, maxOpen: true),
            MaxPerScenario = Int("max_per_scenario", o.MaxPerScenario, 1),
            MaxTokens = Int("max_tokens", o.MaxTokens, 16),
            Layers = layers,
            Rank = Int("rank", o.Rank, 1, 256),
            Alpha = Real("alpha", o.Alpha, 1e-6, 1e6),
            LearningRate = Real("lr", o.LearningRate, 1e-9, 1),
            Steps = Int("steps", o.Steps, 1, 100_000),
            BatchSize = Int("batch", o.BatchSize, 0),
            EvalEvery = Int("eval_every", o.EvalEvery, 1),
            MinPass = Real("min_pass", o.MinPass, 0, 1),
            MinTail = Real("min_tail", o.MinTail, 0, 1),
            StopMargin = Real("stop_margin", o.StopMargin, 0, 1),
            EarlyStop = body.TryGetProperty("early_stop", out var es) && es.ValueKind != JsonValueKind.Null
                ? es.ValueKind is JsonValueKind.True or JsonValueKind.False ? es.GetBoolean() : throw new ApiException(400, "'early_stop' is true or false", param: "early_stop")
                : o.EarlyStop,
            Force = ManagementRoutes.Flag(body, "force"),
            DryRun = ManagementRoutes.Flag(body, "dry_run"),
            Activate = ManagementRoutes.Flag(body, "activate"),
        };
    }
}

/// <summary>
/// One bake run by the server over the model it serves: its state, phase, progress, losses, the verdict on each
/// prefix, the time each phase took and the lines the bake printed. Thread-safe to read while it runs.
/// </summary>
public sealed class DynamicBakeJob
{
    /// <summary>The most log lines a job keeps (the oldest go first).</summary>
    public const int MaxLines = 20_000;

    /// <summary>The log lines <c>GET</c> answers when it is not asked for more.</summary>
    public const int TailLines = 40;

    private readonly object _sync = new();
    private readonly List<string> _lines = [];
    private int _dropped;
    private readonly List<JsonObject> _losses = [];
    private readonly List<JsonObject> _evals = [];
    private readonly JsonArray _peers = [];
    private readonly List<DynamicBakeOutcome> _results = [];
    private readonly Dictionary<string, double> _seconds = new(StringComparer.Ordinal);
    private readonly CancellationTokenSource _cancel = new();
    private readonly TaskCompletionSource _done = new(TaskCreationOptions.RunContinuationsAsynchronously);
    private string _state = "queued", _phase = "queued";
    private string? _error, _cancelReason, _prefix;
    private int _step;
    private long _deviceTicks, _waitTicks, _turns;
    private DateTime? _started, _ended;

    internal DynamicBakeJob(string id, string model, string trigger, DynamicBakeOptions options, IReadOnlyList<string> prefixes)
    {
        Id = id;
        Model = model;
        Trigger = trigger;
        Options = options;
        Prefixes = prefixes;
        Created = DateTime.UtcNow;
    }

    public string Id { get; }
    public string Model { get; }

    /// <summary><c>request</c> (a caller asked) or <c>auto</c> (the server started it: <c>--dynamic-adapters auto</c>).</summary>
    public string Trigger { get; }

    public DynamicBakeOptions Options { get; }

    /// <summary>The prefixes it bakes, in order.</summary>
    public IReadOnlyList<string> Prefixes { get; }

    public DateTime Created { get; }

    /// <summary><c>queued</c>, <c>running</c>, then <c>activated</c>, <c>ready</c> (verified, not served), <c>rejected</c>, <c>nothing_to_bake</c>, <c>dry_run</c>,
    /// <c>failed</c> or <c>cancelled</c>.</summary>
    public string State
    {
        get
        {
            lock (_sync)
            {
                return _state;
            }
        }
    }

    /// <summary>Whether it has not ended.</summary>
    public bool Running => State is "queued" or "running";

    /// <summary>Completes when it has ended.</summary>
    public Task Done => _done.Task;

    internal CancellationToken Token => _cancel.Token;

    /// <summary>The prefix outcomes so far.</summary>
    public IReadOnlyList<DynamicBakeOutcome> Results
    {
        get
        {
            lock (_sync)
            {
                return _results.ToList();
            }
        }
    }

    /// <summary>Asks it to stop: it stops at its next check, which is between two training turns at the latest.</summary>
    internal bool Cancel(string why)
    {
        lock (_sync)
        {
            if (_state is not ("queued" or "running"))
            {
                return false;
            }
            _cancelReason ??= why;
        }
        _cancel.Cancel();
        return true;
    }

    /// <summary>A device turn of the bake: <paramref name="work"/> as a guest of <paramref name="turn"/>, timed.</summary>
    internal void Turn(Action<Action> turn, Action work)
    {
        long asked = Stopwatch.GetTimestamp();
        long entered = 0;
        turn(() =>
        {
            entered = Stopwatch.GetTimestamp();
            work();
        });
        long left = Stopwatch.GetTimestamp();
        Interlocked.Add(ref _waitTicks, (entered == 0 ? left : entered) - asked);
        Interlocked.Add(ref _deviceTicks, entered == 0 ? 0 : left - entered);
        Interlocked.Increment(ref _turns);
    }

    /// <summary>Runs the bake on the calling thread (the job's own), each prefix in turn; after a version is activated,
    /// <paramref name="activated"/> puts it into service and says how it went.</summary>
    internal void Run(Func<string, TextWriter, DynamicBakeProgress, CancellationToken, DynamicBakeOutcome> bakePrefix,
        Func<DynamicBakeOutcome, string> activated, string root, string container, Func<DynamicBakeOutcome, JsonArray?>? replicate = null)
    {
        var started = Stopwatch.StartNew();
        lock (_sync)
        {
            _state = "running";
            _started = DateTime.UtcNow;
        }
        var writer = new LineWriter(this);
        var progress = new DynamicBakeProgress
        {
            Phase = p =>
            {
                lock (_sync)
                {
                    _phase = p;
                }
            },
            Entry = Entry,
        };
        string end;
        try
        {
            writer.WriteLine($"root:      {root}");
            writer.WriteLine($"model:     {Model} ({container}), trained on the serving engine between requests");
            foreach (string hash in Prefixes)
            {
                _cancel.Token.ThrowIfCancellationRequested();
                lock (_sync)
                {
                    _prefix = hash;
                    _step = 0;
                }
                writer.WriteLine();
                var outcome = bakePrefix(hash, writer, progress, _cancel.Token);
                if (outcome.Kind == "activated")
                {
                    var sw = Stopwatch.StartNew();
                    string served = activated(outcome);
                    var seconds = outcome.Seconds.ToDictionary(p => p.Key, p => p.Value, StringComparer.Ordinal);
                    seconds["activate"] = seconds.GetValueOrDefault("activate") + sw.Elapsed.TotalSeconds;
                    outcome = outcome with { Seconds = seconds };
                    writer.WriteLine(served);
                }
                else if (outcome.Kind == "ready")
                {
                    writer.WriteLine($"  not served until activated: POST /v1/models/{Model}/dynamic-adapters/{hash}/activate");
                }
                if (outcome.Kind is "activated" or "ready" && replicate?.Invoke(outcome) is { } peers)
                {
                    foreach (var p in peers.OfType<JsonObject>())
                    {
                        writer.WriteLine($"  peer {p["address"]} {p["model"] ?? "(no model)"}: {p["state"]}{(p["detail"] is { } d ? $" ({d})" : "")}");
                        lock (_sync)
                        {
                            _peers.Add(p.DeepClone());
                        }
                    }
                }
                lock (_sync)
                {
                    _results.Add(outcome);
                    foreach (var (k, v) in outcome.Seconds)
                    {
                        _seconds[k] = _seconds.GetValueOrDefault(k) + v;
                    }
                }
            }
            writer.WriteLine();
            DynamicBake.PrintSummary(Results, writer);
            var kinds = Results.Select(r => r.Kind).ToList();
            end = kinds.Contains("activated") ? "activated"
                : kinds.Contains("ready") ? "ready"
                : kinds.Contains("rejected") ? "rejected"
                : kinds.Count > 0 && kinds.All(k => k == "dry_run") ? "dry_run"
                : "nothing_to_bake";
        }
        catch (OperationCanceledException) when (_cancel.IsCancellationRequested)
        {
            end = "cancelled";
            writer.WriteLine($"cancelled: {_cancelReason}");
        }
        catch (Exception e)
        {
            end = "failed";
            lock (_sync)
            {
                _error = e.Message;
            }
            writer.WriteLine($"failed: {e.Message}");
            ServerApp.Log($"{Model}: dynamic bake {Id} failed: {e}");
        }
        lock (_sync)
        {
            _state = end;
            _phase = "done";
            _ended = DateTime.UtcNow;
            _seconds["total"] = started.Elapsed.TotalSeconds;
        }
        _done.TrySetResult();
    }

    private void Entry(JsonObject entry)
    {
        lock (_sync)
        {
            switch ((string?)entry["kind"])
            {
                case "step":
                    _step = entry["step"]?.GetValue<int>() ?? _step;
                    if (_losses.Count < 10_000)
                    {
                        _losses.Add(new JsonObject { ["prefix"] = _prefix, ["step"] = _step, ["loss"] = Round(entry["loss"]) });
                    }
                    break;
                case "eval":
                    if (_evals.Count < 1_000)
                    {
                        _evals.Add(new JsonObject
                        {
                            ["prefix"] = _prefix,
                            ["step"] = entry["step"]?.DeepClone(),
                            ["set"] = entry["set"]?.DeepClone(),
                            ["exact"] = entry["exact"]?.DeepClone(),
                            ["of"] = entry["of"]?.DeepClone(),
                            ["loss"] = Round(entry["loss"]),
                        });
                    }
                    break;
            }
        }
    }

    private static JsonNode? Round(JsonNode? x) => x is JsonValue v && v.TryGetValue(out double d) && double.IsFinite(d) ? Math.Round(d, 6) : null;

    private void Add(string line)
    {
        lock (_sync)
        {
            _lines.Add(line);
            if (_lines.Count > MaxLines)
            {
                int over = _lines.Count - MaxLines;
                _lines.RemoveRange(0, over);
                _dropped += over;
            }
        }
    }

    /// <summary>
    /// The job as <c>GET …/dynamic-adapters/bake</c> answers it: with the log lines from <paramref name="since"/> on
    /// (their index counted from the job's first line), else its last <see cref="TailLines"/>.
    /// </summary>
    public JsonObject ToJson(int? since = null)
    {
        lock (_sync)
        {
            int total = _dropped + _lines.Count;
            int from = since is { } s ? Math.Clamp(s, _dropped, total) : Math.Max(_dropped, total - TailLines);
            var last = _results.LastOrDefault(r => r.Version is not null) ?? _results.LastOrDefault();
            double device = Stopwatch.GetElapsedTime(0, Interlocked.Read(ref _deviceTicks)).TotalSeconds;
            double wait = Stopwatch.GetElapsedTime(0, Interlocked.Read(ref _waitTicks)).TotalSeconds;
            var seconds = new JsonObject();
            foreach (string phase in new[] { "select", "train", "evaluate", "verify", "activate", "total" })
            {
                seconds[phase] = Math.Round(_seconds.GetValueOrDefault(phase), 3);
            }
            if (_state == "running" && _started is { } st)
            {
                seconds["total"] = Math.Round((DateTime.UtcNow - st).TotalSeconds, 3);
            }
            seconds["device"] = Math.Round(device, 3);
            seconds["waiting_for_turns"] = Math.Round(wait, 3);
            return new JsonObject
            {
                ["id"] = Id,
                ["model"] = Model,
                ["trigger"] = Trigger,
                ["state"] = _state,
                ["phase"] = _phase,
                ["prefixes"] = new JsonArray(Prefixes.Select(p => (JsonNode?)p).ToArray()),
                ["prefix"] = _prefix,
                ["step"] = _step,
                ["steps"] = Options.Steps,
                ["turns"] = Interlocked.Read(ref _turns),
                ["options"] = Options.ToJson(),
                ["created"] = Created.ToString("o", CultureInfo.InvariantCulture),
                ["started"] = _started?.ToString("o", CultureInfo.InvariantCulture),
                ["ended"] = _ended?.ToString("o", CultureInfo.InvariantCulture),
                ["error"] = _error,
                ["cancelled"] = _state == "cancelled" ? _cancelReason : null,
                ["version"] = last?.Version,
                ["baked_tools"] = last is null ? null : new JsonArray(last.Baked.Select(t => (JsonNode?)t).ToArray()),
                ["saved_tokens_per_request"] = last?.SavedPerRequest,
                ["saved_tokens_seen"] = last?.SavedSeen,
                ["verify"] = last?.ToJson()["verify"]?.DeepClone(),
                ["gate"] = last?.Gate,
                ["seconds"] = seconds,
                ["losses"] = new JsonArray(_losses.Select(l => (JsonNode?)l.DeepClone()).ToArray()),
                ["evals"] = new JsonArray(_evals.Select(l => (JsonNode?)l.DeepClone()).ToArray()),
                ["results"] = new JsonArray(_results.Select(r => (JsonNode?)r.ToJson()).ToArray()),
                ["peers"] = _peers.DeepClone(),
                ["log_from"] = from,
                ["log_next"] = total,
                ["log"] = new JsonArray(_lines.Skip(from - _dropped).Select(l => (JsonNode?)l).ToArray()),
            };
        }
    }

    // What the bake prints, kept a line at a time.
    private sealed class LineWriter(DynamicBakeJob job) : TextWriter
    {
        private readonly StringBuilder _line = new();

        public override Encoding Encoding => Encoding.UTF8;

        public override void Write(char value)
        {
            if (value == '\n')
            {
                job.Add(_line.ToString().TrimEnd('\r'));
                _line.Clear();
            }
            else
            {
                _line.Append(value);
            }
        }

        public override void Write(string? value)
        {
            foreach (char c in value ?? "")
            {
                Write(c);
            }
        }

        public override void WriteLine(string? value)
        {
            Write(value);
            Write('\n');
        }

        public override void WriteLine() => Write('\n');
    }
}
