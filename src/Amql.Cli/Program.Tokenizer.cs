using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Hf;
using Amql.Hf.TokenizerBuild;

namespace Amql.Cli;

/// <summary>
/// <c>amql-cli tokenizer generate | estimate | status | inspect</c>: the tokenizer generator
/// (docs/tokenizer-generator.md). <c>apply</c>, <c>adapt</c> and <c>diff</c> are dispatched here too
/// and are not built yet.
/// </summary>
internal static partial class Program
{
    /// <summary>Options of the tokenizer commands that take a value (so positionals are found around them).</summary>
    private static readonly string[] TokenizerValueOptions =
    [
        "--data", "--out", "--sample-bytes", "--level", "--vocab", "--min-vocab", "--max-vocab", "--split", "--digit-group",
        "--splitter", "--hard-splitter", "--max-token-bytes", "--max-word-bytes", "--max-words", "--min-count", "--support",
        "--stage", "--normalizer", "--reserved", "--system-token", "--no-system-token", "--system-token-group",
        "--no-system-token-group", "--system-tokens", "--token", "--max-embedding-share", "--train-tokens",
        "--epochs", "--patience", "--report-every", "--hidden", "--body-params", "--layers", "--context", "--top",
        "--points", "--max-minutes",
        // apply, adapt, diff
        "--tokenizer", "--init", "--out-run", "--grow", "--shrink", "--ban", "--pin", "--retrain", "--seed",
        // --ngram-embed's table (Program.NGramEmbed.cs)
        "--ngram-layer", "--ngram-n", "--ngram-dim", "--ngram-rows-per-head",
    ];

    /// <summary>The options that change the system tokens (adapt starts from the container's own list).</summary>
    private static readonly string[] TokenizerSystemTokenOptions =
    [
        "--system-token", "--no-system-token", "--system-token-group", "--no-system-token-group",
        "--no-default-system-tokens", "--system-tokens",
    ];

    private static int TokenizerCommand(string[] args)
    {
        string sub = args.Length > 0 ? args[0]
            : throw new CliException("tokenizer needs a subcommand: generate, estimate, status, inspect, apply, adapt, diff, convert");
        return sub switch
        {
            "generate" => TokenizerGenerate(args[1..]),
            "estimate" => TokenizerEstimate(args[1..]),
            "status" => TokenizerStatus(args[1..]),
            "inspect" => TokenizerInspect(args[1..]),
            // The re-map: Program.TokenizerApply.cs.
            "apply" => TokenizerApply(args[1..]),
            "adapt" => TokenizerAdapt(args[1..]),
            "diff" => TokenizerDiffCommand(args[1..]),
            "convert" => TokenizerConvert(args[1..]),
            _ => throw new CliException($"unknown tokenizer subcommand '{sub}' (generate, estimate, status, inspect, apply, adapt, diff, convert)"),
        };
    }

    /// <summary>
    /// tokenizer convert &lt;checkpoint-dir&gt; [&lt;container-dir&gt;] [--force]: a tokenizer.json made from a checkpoint's
    /// slow tokenizer files (vocab.json, merges.txt, tokenizer_config.json), written into the container (else the
    /// checkpoint), for a checkpoint that ships no tokenizer.json.
    /// </summary>
    private static int TokenizerConvert(string[] args)
    {
        var positional = Positionals(args);
        string from = positional.Length > 0 ? positional[0] : throw new CliException("tokenizer convert needs the checkpoint folder");
        string to = positional.Length > 1 ? positional[1] : from;
        string target = Path.Combine(to, "tokenizer.json");
        if (File.Exists(target) && !HasOption(args, "--force"))
        {
            throw new CliException($"{target} exists already (--force replaces it)");
        }
        if (!SlowTokenizerFiles.Write(from, to, out string? why))
        {
            throw new CliException($"{from}: cannot make a tokenizer.json: {why}");
        }
        var made = HfTokenizer.FromTokenizerFile(target);
        Console.WriteLine($"tokenizer.json written to {to}: {made.VocabSize} tokens");
        return ExitOk;
    }

    /// <summary>Every value given to a repeatable option, as typed (no comma splitting: "," can be a splitter).</summary>
    private static List<string> RepeatedValues(string[] args, string name)
    {
        var values = new List<string>();
        for (int i = 0; i < args.Length - 1; i++)
        {
            if (args[i] == name)
            {
                values.Add(args[i + 1]);
            }
        }
        return values;
    }

    private static long? LongOptionOrNull(string[] args, string name) =>
        OptionValue(args, name) is { } s ? ParseCount(s, name) : null;

    /// <summary>A count with an optional k/M/G suffix (decimal: 10M is 10,000,000).</summary>
    private static long ParseCount(string s, string name)
    {
        double scale = 1;
        string body = s.Trim();
        switch (char.ToUpperInvariant(body[^1]))
        {
            case 'K': scale = 1e3; body = body[..^1]; break;
            case 'M': scale = 1e6; body = body[..^1]; break;
            case 'G': scale = 1e9; body = body[..^1]; break;
        }
        return double.TryParse(body, NumberStyles.Float, CultureInfo.InvariantCulture, out double v)
            ? (long)(v * scale)
            : throw new CliException($"{name} '{s}' is not a number");
    }


    /// <summary>
    /// The system tokens from the command line: the defaults (or only <c>core</c> with
    /// <c>--no-default-system-tokens</c>, or the list in <c>--system-tokens file.json</c>), then groups on
    /// and off, purposes removed, and <c>--system-token purpose=text</c> / <c>--system-token text</c>.
    /// </summary>
    private static List<SystemToken> TokenizerSystemTokensFrom(string[] args, List<SystemToken>? start = null)
    {
        try
        {
            List<SystemToken> tokens;
            if (OptionValue(args, "--system-tokens") is { } file)
            {
                if (HasOption(args, "--no-default-system-tokens") || RepeatedValues(args, "--system-token-group").Count > 0 ||
                    RepeatedValues(args, "--no-system-token-group").Count > 0)
                {
                    throw new CliException("--system-tokens replaces the defaults: it does not combine with the group options");
                }
                tokens = SystemTokens.Load(file);
            }
            else
            {
                tokens = HasOption(args, "--no-default-system-tokens") ? SystemTokens.ForGroups([]) : start is not null ? [.. start] : SystemTokens.Defaults();
                foreach (string g in RepeatedValues(args, "--system-token-group"))
                {
                    SystemTokens.SetGroup(tokens, g, on: true);
                }
                foreach (string g in RepeatedValues(args, "--no-system-token-group"))
                {
                    SystemTokens.SetGroup(tokens, g, on: false);
                }
            }
            foreach (string p in RepeatedValues(args, "--no-system-token"))
            {
                SystemTokens.Remove(tokens, p);
            }
            foreach (string value in RepeatedValues(args, "--system-token"))
            {
                int eq = value.IndexOf('=');
                if (eq > 0 && SystemTokens.Known(value[..eq]) is { } known)
                {
                    SystemTokens.Set(tokens, known.Name, TokenizerSpec.Unescape(value[(eq + 1)..]));
                }
                else
                {
                    SystemTokens.Set(tokens, null, TokenizerSpec.Unescape(value));
                }
            }
            SystemTokens.Validate(tokens);
            return tokens;
        }
        catch (TokenizerException e)
        {
            throw new CliException(e.Message);
        }
    }

    /// <summary>The settings from the command line, over the defaults.</summary>
    private static TokenizerSpec TokenizerSpecFrom(string[] args, TokenizerSpec? start = null)
    {
        // With a starting spec (tokenizer adapt), only the options given change it.
        bool adapt = start is not null;
        var spec = start?.Clone() ?? new TokenizerSpec();
        int? Int(string name) => OptionValue(args, name) is { } s
            ? int.TryParse(s, NumberStyles.Integer, CultureInfo.InvariantCulture, out int v) ? v : throw new CliException($"{name} '{s}' is not a whole number")
            : null;
        double? Double(string name) => OptionValue(args, name) is { } s
            ? double.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out double v) ? v : throw new CliException($"{name} '{s}' is not a number")
            : null;
        if (OptionValue(args, "--level") is { } level) spec.Level = TokenizerSpec.ParseLevel(level);
        if (OptionValue(args, "--vocab") is { } vocab)
        {
            spec.Vocab = vocab == "auto" ? null : (int)ParseCount(vocab, "--vocab");
        }
        else if (!adapt)
        {
            spec.Vocab = null;
        }
        spec.MinVocab = Int("--min-vocab") ?? spec.MinVocab;
        if (OptionValue(args, "--max-vocab") is { } maxVocab) spec.MaxVocab = (int)ParseCount(maxVocab, "--max-vocab");
        if (OptionValue(args, "--split") is { } split) spec.Split = split;
        spec.DigitGroup = Int("--digit-group") ?? spec.DigitGroup;
        if (!adapt || RepeatedValues(args, "--splitter").Count > 0) spec.Splitters = RepeatedValues(args, "--splitter").Select(TokenizerSpec.Unescape).ToList();
        var hard = RepeatedValues(args, "--hard-splitter").Select(TokenizerSpec.Unescape).ToList();
        if (HasOption(args, "--no-hard-splitters"))
        {
            spec.HardSplitters = [];
        }
        else if (hard.Count > 0)
        {
            spec.HardSplitters = hard;
        }
        spec.MaxTokenBytes = Int("--max-token-bytes") ?? spec.MaxTokenBytes;
        spec.MaxWordBytes = Int("--max-word-bytes") ?? spec.MaxWordBytes;
        spec.MaxWords = Int("--max-words") ?? spec.MaxWords;
        spec.MinCount = Int("--min-count") ?? spec.MinCount;
        spec.Support = LongOptionOrNull(args, "--support") ?? spec.Support;
        if (!adapt || RepeatedValues(args, "--stage").Count > 0) spec.Stages = RepeatedValues(args, "--stage").Select(TokenizerStage.Parse).ToList();
        if (OptionValue(args, "--normalizer") is { } norm) spec.Normalizer = norm;
        spec.Reserved = Int("--reserved") ?? spec.Reserved;
        if (!adapt || TokenizerSystemTokenOptions.Any(o => HasOption(args, o))) spec.SystemTokens = TokenizerSystemTokensFrom(args, start?.SystemTokens);
        if (!adapt || RepeatedValues(args, "--token").Count > 0) spec.Tokens = RepeatedValues(args, "--token").Select(TokenizerSpec.Unescape).ToList();
        spec.ChatTemplate = !HasOption(args, "--no-chat-template") && (!adapt || spec.ChatTemplate);
        spec.MaxEmbeddingShare = Double("--max-embedding-share") ?? spec.MaxEmbeddingShare;
        spec.TrainTokens = LongOptionOrNull(args, "--train-tokens") ?? spec.TrainTokens;
        spec.Epochs = Double("--epochs") ?? spec.Epochs;
        spec.Patience = Int("--patience") ?? spec.Patience;
        spec.ReportEvery = Int("--report-every") ?? spec.ReportEvery;
        try
        {
            spec.Validate();
        }
        catch (TokenizerException e)
        {
            throw new CliException(e.Message);
        }
        return spec;
    }

    /// <summary>The model the estimates are for: a container given first, or --hidden with
    /// --body-params or --layers; null when neither is given.</summary>
    private static TokenizerModelFacts? TokenizerModelFrom(string[] args)
    {
        string? container = FirstPositional(args, TokenizerValueOptions);
        if (container is not null)
        {
            if (!File.Exists(Path.Combine(container, "index.json")))
            {
                throw new CliException($"'{container}' is not a container (no index.json)");
            }
            return TokenizerModelFacts.FromContainer(container);
        }
        if (IntOptionOrNull(args, "--hidden") is { } hidden)
        {
            try
            {
                return TokenizerModelFacts.FromNumbers(hidden, LongOptionOrNull(args, "--body-params"), IntOptionOrNull(args, "--layers"),
                    HasOption(args, "--untied"), LongOptionOrNull(args, "--context"));
            }
            catch (TokenizerException e)
            {
                throw new CliException(e.Message);
            }
        }
        return null;
    }

    private static string Num(long? v) => v is { } x ? x.ToString("N0", CultureInfo.InvariantCulture) : "-";

    private static string Fixed(double? v, string format = "0.000") => v is { } x ? x.ToString(format, CultureInfo.InvariantCulture) : "-";

    /// <summary>One line for a point event.</summary>
    private static string PointLine(JsonObject p)
    {
        string best = p["best"] is JsonObject b ? $"  best {Num((long?)b["vocab"])} ({(string?)b["bound_by"]})" : "";
        return $"vocab {Num((long?)p["vocab"]),9}  bytes/token {Fixed((double?)p["bytes_per_token"])}  " +
               $"cost {Fixed((double?)p["cost_relative"])}  params {Num((long?)p["params"])}  " +
               $"emb {Fixed((double?)p["embedding_share"] * 100, "0.0")}%  last {Num((long?)p["last_count"])}{best}";
    }

    private static int TokenizerGenerate(string[] args)
    {
        string run = OptionValue(args, "--out") ?? throw new CliException("tokenizer generate needs --out <run-folder>");
        // --apply: put the result into the container given (Program.TokenizerApply.cs), checked before generating.
        string? applyTo = null;
        if (HasOption(args, "--apply"))
        {
            applyTo = FirstPositional(args, TokenizerValueOptions) ?? throw new CliException("tokenizer generate --apply needs the container first: tokenizer generate <container> --data … --out <run> --apply");
            TokenizerApplyPrecheck(applyTo, args, fresh: TokenizerApplyFresh(applyTo, args));
        }
        bool resume = HasOption(args, "--resume");
        var data = RepeatedValues(args, "--data");
        if (!resume && data.Count == 0)
        {
            throw new CliException("tokenizer generate needs --data <file> (plain text, or JSONL of {\"text\"} or {\"prompt\",\"completion\"})");
        }
        var spec = resume ? null : TokenizerSpecFrom(args);
        var model = TokenizerModelFrom(args);
        if (resume && model is null && TokenizerSpec.Load(Path.Combine(run, TokenizerSpec.FileName)).IsAuto)
        {
            throw new CliException("this run finds the sweet spot: give the container (or --hidden …) again to resume it");
        }
        bool json = HasOption(args, "--json");
        using var cancel = new CancellationTokenSource();
        ConsoleCancelEventHandler stop = (_, e) =>
        {
            e.Cancel = true;
            cancel.Cancel();
        };
        Console.CancelKeyPress += stop;
        try
        {
            CliProgress.Phase("reading");
            var result = TokenizerGenerator.Run(spec, data, LongOptionOrNull(args, "--sample-bytes"), new TokenizerRunOptions
            {
                RunDir = run,
                Resume = resume,
                Force = HasOption(args, "--force"),
                Model = model,
                Cancel = cancel.Token,
                OnReading = (_, bytes) => CliProgress.Advance(bytes),
                OnEvent = e => TokenizerEventLine(e, json),
            });
            if (json)
            {
                Console.WriteLine(TokenizerResultJson(result).ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
            }
            else
            {
                Console.WriteLine($"done:   {result.StoppedBecause} at {Num(result.Vocab)} tokens in the vocabulary, {result.BytesPerToken:0.000} bytes per token, {result.Seconds:0.0} s");
                foreach (var f in result.Files)
                {
                    Console.WriteLine($"wrote:  {f}");
                }
            }
            CliProgress.Complete($"{result.Vocab} tokens");
            if (applyTo is not null && result.StoppedBecause != "stopped")
            {
                return TokenizerApplyRun(applyTo, run, args, fresh: TokenizerApplyFresh(applyTo, args), levelChanged: null);
            }
            if (applyTo is not null)
            {
                Console.WriteLine($"not applied: the run was stopped; amql-cli tokenizer apply {applyTo} --tokenizer {run} --in-place applies it");
            }
            return ExitOk;
        }
        catch (TokenizerException e)
        {
            throw new CliException(e.Message);
        }
        finally
        {
            Console.CancelKeyPress -= stop;
        }
    }

    private static void TokenizerEventLine(JsonObject e, bool json)
    {
        string name = (string)e["event"]!;
        if (json)
        {
            return;
        }
        switch (name)
        {
            case "start":
                var c = e["corpus"]!;
                Console.WriteLine($"corpus: {Num((long?)c["bytes"])} bytes in {c["files"]} file(s), {Num((long?)c["pieces"])} pieces, {Num((long?)c["distinct_pieces"])} distinct, hash {c["hash"]}");
                if (e["model"] is JsonObject m)
                {
                    Console.WriteLine($"model:  hidden {m["hidden"]}, {((bool)m["tied"]! ? "tied" : "untied")} head, body {Num((long?)m["body_params"])} parameters ({Num((long?)m["active_body_params"])} active)");
                }
                if (e["resumed_from"] is JsonValue r)
                {
                    Console.WriteLine($"resumed at {Num((long)r)}");
                }
                break;
            case "stage":
                Console.WriteLine($"stage {(int)e["index"]! + 1}: {e["level"]} until {e["until_vocab"]?.ToString() ?? "no merge is left"}");
                break;
            case "point":
                Console.WriteLine(PointLine(e));
                CliProgress.Phase("merging");
                CliProgress.Advance((long)e["vocab"]!, -1, $"{Fixed((double?)e["bytes_per_token"])} bytes/token");
                break;
            case "sweet_spot":
                Console.WriteLine($"sweet spot: {Num((long?)e["vocab"])} (bound by {e["bound_by"]}), {Fixed((double?)e["bytes_per_token"])} bytes per token, {Num((long?)e["params"])} parameters");
                break;
            case "control":
                Console.WriteLine($"control: applied {e["applied"]?.ToJsonString()}, refused {e["refused"]?.ToJsonString()}" +
                                  (e["truncated_to"] is { } t ? $", back to {t}" : ""));
                break;
            case "paused" or "resumed":
                Console.WriteLine($"{name} at {e["vocab"]}");
                break;
            case "snapshot":
                Console.WriteLine($"snapshot at {e["vocab"]}: {e["path"]}");
                break;
        }
    }

    private static JsonObject TokenizerResultJson(TokenizerRunResult r)
    {
        var o = new JsonObject
        {
            ["vocab"] = r.Vocab,
            ["tokens"] = r.Tokens,
            ["bytes"] = r.Builder.Trainer.Bytes,
            ["bytes_per_token"] = r.BytesPerToken,
            ["params"] = r.Params,
            ["embedding_share"] = r.EmbeddingShare,
            ["seconds"] = r.Seconds,
            ["stopped_because"] = r.StoppedBecause,
            ["corpus"] = r.Builder.Corpus.ToJson(),
            ["files"] = new JsonArray(r.Files.Select(f => (JsonNode)f).ToArray()),
        };
        if (r.SweetSpot is { } s)
        {
            o["sweet_spot"] = new JsonObject { ["vocab"] = s.Vocab, ["bound_by"] = s.BoundBy, ["cost"] = s.Cost };
        }
        return o;
    }

    private static int TokenizerEstimate(string[] args)
    {
        var data = RepeatedValues(args, "--data");
        if (data.Count == 0)
        {
            throw new CliException("tokenizer estimate needs --data <file>");
        }
        var spec = TokenizerSpecFrom(args);
        var model = TokenizerModelFrom(args);
        bool json = HasOption(args, "--json");
        try
        {
            var result = TokenizerGenerator.Run(spec, data, LongOptionOrNull(args, "--sample-bytes"), new TokenizerRunOptions
            {
                Model = model,
                KeepPoints = true,
                OnReading = (_, bytes) => CliProgress.Advance(bytes),
                OnEvent = e =>
                {
                    if (!json && (string?)e["event"] is "point")
                    {
                        CliProgress.Advance((long)e["vocab"]!);
                    }
                },
            });
            int every = IntOption(args, "--points", 40);
            var points = result.Points;
            var shown = points.Where((_, i) => i % Math.Max(1, points.Count / Math.Max(1, every)) == 0 || i == points.Count - 1).ToList();
            if (json)
            {
                var o = TokenizerResultJson(result);
                o["model"] = model?.ToJson();
                o["curve"] = new JsonArray(points.Select(p => (JsonNode)p.DeepClone()).ToArray());
                Console.WriteLine(o.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
                return ExitOk;
            }
            Console.WriteLine($"corpus: {Num(result.Builder.Trainer.Bytes)} bytes, {Num(result.Builder.Corpus.Pieces)} pieces, {Num(result.Builder.Corpus.Units.Text.Length)} distinct");
            Console.WriteLine($"{"vocab",9} {"bytes/tok",9} {"tokens",13} {"cost",7} {"params",13} {"emb%",6} {"last",9}");
            foreach (var p in shown)
            {
                Console.WriteLine($"{Num((long?)p["vocab"]),9} {Fixed((double?)p["bytes_per_token"]),9} {Num((long?)p["tokens"]),13} " +
                                  $"{Fixed((double?)p["cost_relative"]),7} {Num((long?)p["params"]),13} {Fixed((double?)p["embedding_share"] * 100, "0.0"),6} {Num((long?)p["last_count"]),9}");
            }
            if (result.SweetSpot is { } s)
            {
                Console.WriteLine($"sweet spot: {Num(s.Vocab)} (bound by {s.BoundBy})");
            }
            Console.WriteLine($"ended: {result.StoppedBecause} at {Num(result.Vocab)}, {result.Seconds:0.0} s");
            return ExitOk;
        }
        catch (TokenizerException e)
        {
            throw new CliException(e.Message);
        }
    }

    private static int TokenizerStatus(string[] args)
    {
        string run = FirstPositional(args, TokenizerValueOptions) ?? throw new CliException("tokenizer status needs the run folder");
        string log = Path.Combine(run, TokenizerGenerator.LogFile);
        if (!File.Exists(log))
        {
            throw new CliException($"'{run}' has no {TokenizerGenerator.LogFile}");
        }
        JsonObject? lastPoint = null, lastEvent = null, done = null, sweet = null;
        bool paused = false;
        foreach (var line in File.ReadLines(log))
        {
            if (line.Trim().Length == 0)
            {
                continue;
            }
            JsonObject e;
            try
            {
                e = JsonNode.Parse(line)!.AsObject();
            }
            catch (JsonException)
            {
                continue;
            }
            lastEvent = e;
            switch ((string?)e["event"])
            {
                case "point": lastPoint = e; break;
                case "done": done = e; break;
                case "sweet_spot": sweet = e; break;
                case "paused": paused = true; break;
                case "resumed": paused = false; break;
                case "start": done = null; break;
            }
        }
        string state = done is not null ? "done" : paused ? "paused" : "running or interrupted";
        if (HasOption(args, "--json"))
        {
            Console.WriteLine(new JsonObject
            {
                ["state"] = state,
                ["last_point"] = lastPoint?.DeepClone(),
                ["sweet_spot"] = sweet?.DeepClone(),
                ["done"] = done?.DeepClone(),
                ["last_event"] = lastEvent?.DeepClone(),
            }.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
            return ExitOk;
        }
        Console.WriteLine($"run:    {Path.GetFullPath(run)}");
        Console.WriteLine($"state:  {state}" + (done is not null ? $" ({done["stopped_because"]})" : ""));
        if (lastPoint is not null)
        {
            Console.WriteLine($"last:   {lastPoint["time"]}");
            Console.WriteLine($"        {PointLine(lastPoint)}");
        }
        if (sweet is not null)
        {
            Console.WriteLine($"sweet spot: {Num((long?)sweet["vocab"])} (bound by {sweet["bound_by"]})");
        }
        return ExitOk;
    }

    private static readonly JsonSerializerOptions TokenizerTextJson = new() { Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

    private static int TokenizerInspect(string[] args)
    {
        string dir = FirstPositional(args, TokenizerValueOptions) ?? throw new CliException("tokenizer inspect needs a folder with tokenizer.json");
        string path = Path.Combine(dir, "tokenizer.json");
        if (!File.Exists(path))
        {
            throw new CliException($"'{dir}' has no tokenizer.json");
        }
        int top = IntOption(args, "--top", 20);
        var tokenizer = HfTokenizer.FromTokenizerFile(path);
        var root = JsonNode.Parse(File.ReadAllBytes(path))!.AsObject();
        var vocab = root["model"]?["vocab"]?.AsObject();
        var splits = root["pre_tokenizer"]?["pretokenizers"]?.AsArray()
            .Where(p => (string?)p!["type"] == "Split").Select(p => (string?)p!["pattern"]?["Regex"]).ToList() ?? [];
        var o = new JsonObject
        {
            ["vocab_size"] = tokenizer.VocabSize,
            ["merges"] = tokenizer.MergeCount,
            ["added_tokens"] = tokenizer.AddedTokens.Count,
            ["splits"] = new JsonArray(splits.Select(s => (JsonNode?)s).ToArray()),
        };
        string specPath = Path.Combine(dir, TokenizerSpec.FileName);
        if (File.Exists(specPath))
        {
            var spec = TokenizerSpec.Load(specPath);
            o["level"] = TokenizerSpec.LevelName(spec.EffectiveStages()[^1].Level);
            o["generated"] = true;
            o["system_tokens"] = new JsonArray(spec.SystemTokens.Select(t => (JsonNode)new JsonObject
            {
                ["purpose"] = t.Purpose,
                ["text"] = t.Text,
                ["id"] = tokenizer.AddedTokens.FirstOrDefault(a => a.Content == t.Text)?.Id,
                ["special"] = t.Special,
            }).ToArray());
        }
        // Token lengths in bytes (byte-level vocabularies: one character per byte).
        var lengths = new SortedDictionary<int, int>();
        var longest = new List<(int Id, string Text, int Bytes)>();
        if (vocab is not null)
        {
            var added = new HashSet<int>(tokenizer.AddedTokens.Select(a => a.Id));
            foreach (var (text, idNode) in vocab)
            {
                int id = (int)idNode!;
                if (added.Contains(id))
                {
                    continue;
                }
                int bytes = tokenizer.DecodeBytes([id], false).Length;
                lengths[bytes] = lengths.GetValueOrDefault(bytes) + 1;
                longest.Add((id, tokenizer.DecodeText([id], false), bytes));
            }
        }
        o["lengths"] = new JsonObject(lengths.Select(kv => KeyValuePair.Create(kv.Key.ToString(CultureInfo.InvariantCulture), (JsonNode?)kv.Value)));
        o["longest"] = new JsonArray(longest.OrderByDescending(t => t.Bytes).ThenBy(t => t.Id).Take(top)
            .Select(t => (JsonNode)new JsonObject { ["id"] = t.Id, ["text"] = t.Text, ["bytes"] = t.Bytes }).ToArray());
        if (RepeatedValues(args, "--data") is { Count: > 0 } data)
        {
            long bytes = 0, tokens = 0;
            var counts = new Dictionary<int, long>();
            foreach (var doc in TokenizerCorpus.Documents(data, LongOptionOrNull(args, "--sample-bytes"), File.Exists(Path.Combine(dir, TokenizerSpec.FileName)) ? TokenizerSpec.Load(Path.Combine(dir, TokenizerSpec.FileName)).HardSplitters : ["\n"]))
            {
                var ids = tokenizer.EncodeToIds(doc);
                tokens += ids.Count;
                bytes += System.Text.Encoding.UTF8.GetByteCount(doc);
                foreach (int id in ids)
                {
                    counts[id] = counts.GetValueOrDefault(id) + 1;
                }
            }
            o["data"] = new JsonObject
            {
                ["bytes"] = bytes,
                ["tokens"] = tokens,
                ["bytes_per_token"] = tokens > 0 ? (double)bytes / tokens : null,
                ["tokens_used"] = counts.Count,
                ["tokens_unused"] = tokenizer.VocabSize - counts.Count,
                ["most_used"] = new JsonArray(counts.OrderByDescending(kv => kv.Value).ThenBy(kv => kv.Key).Take(top)
                    .Select(kv => (JsonNode)new JsonObject { ["id"] = kv.Key, ["text"] = tokenizer.DecodeText([kv.Key], false), ["count"] = kv.Value }).ToArray()),
            };
        }
        o = JsonNode.Parse(o.ToJsonString())!.AsObject();
        if (HasOption(args, "--json"))
        {
            Console.WriteLine(o.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
            return ExitOk;
        }
        Console.WriteLine($"tokenizer: {Path.GetFullPath(path)}");
        Console.WriteLine($"vocab:     {Num(tokenizer.VocabSize)} ({Num(tokenizer.MergeCount)} merges, {tokenizer.AddedTokens.Count} added tokens)" +
                          (o["level"] is { } lv ? $", generated at level {lv}" : ""));
        foreach (var s in splits)
        {
            Console.WriteLine($"split:     {s}");
        }
        if (o["system_tokens"] is JsonArray system)
        {
            Console.WriteLine("system tokens:");
            foreach (var t in system)
            {
                Console.WriteLine($"  {(int?)t!["id"],8}  {(string?)t["purpose"] ?? "(custom)",-20}  {JsonSerializer.Serialize((string?)t["text"], TokenizerTextJson)}");
            }
        }
        Console.WriteLine("lengths:   " + string.Join("  ", lengths.Select(kv => $"{kv.Key}B:{kv.Value}")));
        Console.WriteLine("longest:");
        foreach (var t in longest.OrderByDescending(t => t.Bytes).ThenBy(t => t.Id).Take(top))
        {
            Console.WriteLine($"  {t.Id,8}  {t.Bytes,3}B  {JsonSerializer.Serialize(t.Text, TokenizerTextJson)}");
        }
        if (o["data"] is JsonObject d)
        {
            Console.WriteLine($"data:      {Num((long?)d["bytes"])} bytes, {Num((long?)d["tokens"])} tokens, {Fixed((double?)d["bytes_per_token"])} bytes per token, {Num((long?)d["tokens_unused"])} tokens unused");
            Console.WriteLine("most used:");
            foreach (var t in d["most_used"]!.AsArray())
            {
                Console.WriteLine($"  {(int)t!["id"]!,8}  {Num((long?)t["count"]),12}  {JsonSerializer.Serialize((string?)t["text"], TokenizerTextJson)}");
            }
        }
        return ExitOk;
    }
}
