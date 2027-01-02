using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Cli;
using Amql.Train.Block;

namespace Amql.Server;

/// <summary>
/// A drafter run's request (<c>POST /amql/drafter-runs/{name}</c>), checked and with every default filled in, as the run
/// folder keeps it (<c>request.json</c>; never a Hub token). Its fields are <c>snake_case</c>:
/// <c>model</c> (required: a loaded model), <c>data</c> (Hub datasets <c>hf://datasets/owner/name</c> or files under
/// the training folder; default the public Tulu 3 mixture with its refusal and multilingual parts left out),
/// <c>skip_sources</c>, <c>held_out</c> (a file of prompts under the training folder, a line each; default the first
/// <c>held</c> user turns of the data, left out of the stream), <c>start</c> (<c>mtp</c>: from the model's own
/// one-token drafter; <c>plain</c>: fresh; <c>current</c>: the block drafter it serves), <c>layers</c>,
/// <c>window</c>, <c>selector_rank</c>, the training settings (<c>tokens</c>, <c>anchor_share</c>,
/// <c>greedy_share</c>, <c>lr</c>, <c>warmup</c>, <c>constant_lr</c>, <c>schedule_tokens</c>, <c>weighting</c>,
/// <c>dpace_alpha</c>, <c>token_loss</c>, <c>lk_eta</c>, <c>selector_weight</c>, <c>selector_warmup</c>,
/// <c>selector_ramp</c>, <c>selector_stop_gradient</c>, <c>anchors</c>, <c>per_sequence</c>, <c>max_tokens</c>,
/// <c>max_positions</c>, <c>held</c>, <c>eval_every</c>, <c>save_every</c>, <c>buffer_gb</c>, <c>train_memory_gb</c>,
/// <c>headroom_gb</c>, <c>seed</c>, <c>optimizer</c>: <c>rowan</c> by default or <c>adamw</c>, <c>rowan_trust</c>) and
/// <c>resume_after_restart</c> (default false). There is no promote field: a
/// run never promotes itself; only a <c>promote</c> call does.
/// </summary>
internal sealed record DrafterRequest(string Model, string Start, int Layers, int Window, int SelectorRank, string? HeldOut,
    DrafterJobOptions Options, bool ResumeAfterRestart, bool Online = false)
{
    private static readonly HashSet<string> Known = new(StringComparer.Ordinal)
    {
        "model", "data", "skip_sources", "held_out", "start", "layers", "window", "selector_rank", "tokens", "anchor_share", "greedy_share",
        "lr", "warmup", "constant_lr", "schedule_tokens", "weighting", "dpace_alpha", "token_loss", "lk_eta", "selector_weight", "selector_warmup",
        "selector_ramp", "selector_stop_gradient", "anchors", "per_sequence", "max_tokens", "max_positions", "held", "eval_every", "save_every",
        "buffer_gb", "train_memory_gb", "headroom_gb", "seed", "resume_after_restart", "hfToken",
        "temperature", "all_rows", "accumulate", "beta1", "beta2", "decay", "own_targets", "optimizer", "rowan_trust", "online",
    };

    private static ApiException Bad(string param, string message) => new(400, message, code: "invalid_argument", param: param);

    private static string? Text(JsonElement o, string name) => o.TryGetProperty(name, out var v) && v.ValueKind != JsonValueKind.Null
        ? v.ValueKind == JsonValueKind.String ? v.GetString() : throw Bad(name, $"'{name}' is text") : null;

    private static double Number(JsonElement o, string name, double fallback, double min, double max)
    {
        if (!o.TryGetProperty(name, out var v) || v.ValueKind == JsonValueKind.Null)
        {
            return fallback;
        }
        if (v.ValueKind != JsonValueKind.Number || !v.TryGetDouble(out double d) || double.IsNaN(d) || d < min || d > max)
        {
            throw Bad(name, $"'{name}' is a number from {min.ToString(CultureInfo.InvariantCulture)} to {max.ToString(CultureInfo.InvariantCulture)}");
        }
        return d;
    }

    private static int Whole(JsonElement o, string name, int fallback, int min, int max)
    {
        double d = Number(o, name, fallback, min, max);
        return d == Math.Floor(d) ? (int)d : throw Bad(name, $"'{name}' is a whole number");
    }

    private static bool Flag(JsonElement o, string name, bool fallback = false) => o.TryGetProperty(name, out var v) ? v.ValueKind switch
    {
        JsonValueKind.True => true,
        JsonValueKind.False => false,
        JsonValueKind.Null => fallback,
        _ => throw Bad(name, $"'{name}' is true or false"),
    } : fallback;

    private static List<string>? List(JsonElement o, string name)
    {
        if (!o.TryGetProperty(name, out var v) || v.ValueKind == JsonValueKind.Null)
        {
            return null;
        }
        if (v.ValueKind == JsonValueKind.String)
        {
            return [v.GetString()!];
        }
        if (v.ValueKind != JsonValueKind.Array || v.EnumerateArray().Any(x => x.ValueKind != JsonValueKind.String))
        {
            throw Bad(name, $"'{name}' is a list of text");
        }
        return v.EnumerateArray().Select(x => x.GetString()!).ToList();
    }

    /// <summary>A data source: a Hub dataset, or a file or folder under the training folder (nothing outside it).</summary>
    internal static string Source(string value, string trainRoot, string param)
    {
        if (value.StartsWith("hf://", StringComparison.OrdinalIgnoreCase))
        {
            return value.StartsWith("hf://datasets/", StringComparison.OrdinalIgnoreCase) && value.Length > "hf://datasets/".Length
                ? value : throw Bad(param, $"'{value}' is not a Hub dataset (hf://datasets/owner/name)");
        }
        string root = Path.GetFullPath(trainRoot).TrimEnd('/', '\\') + Path.DirectorySeparatorChar;
        string full = Path.GetFullPath(Path.IsPathRooted(value) ? value : Path.Combine(trainRoot, value));
        if (!full.StartsWith(root, StringComparison.OrdinalIgnoreCase))
        {
            throw Bad(param, $"'{value}' is outside the training folder: a run reads a Hub dataset or a file sent there");
        }
        return File.Exists(full) || Directory.Exists(full) ? full : throw Bad(param, $"there is no '{value}' in the training folder");
    }

    public static DrafterRequest Parse(JsonElement o, string trainRoot)
    {
        if (o.ValueKind != JsonValueKind.Object)
        {
            throw Bad("body", "the body is a JSON object");
        }
        if (o.EnumerateObject().Select(p => p.Name).FirstOrDefault(n => !Known.Contains(n)) is { } unknown)
        {
            throw Bad(unknown, $"'{unknown}' is not a drafter run setting");
        }
        string model = Text(o, "model") is { Length: > 0 } m ? m : throw Bad("model", "'model' (the id of a loaded model) is required");
        bool online = Flag(o, "online");
        string start = Text(o, "start") ?? (online ? "plain" : "mtp");
        if (start is not ("mtp" or "plain" or "current"))
        {
            throw Bad("start", "'start' is \"mtp\" (from the model's one-token drafter), \"plain\" (fresh) or \"current\" (the block drafter it serves)");
        }
        var data = List(o, "data")?.Select(d => Source(d, trainRoot, "data")).ToList();
        var skips = List(o, "skip_sources");
        if (online)
        {
            if (data is { Count: > 0 } || skips is { Count: > 0 } || Text(o, "held_out") is not null)
                throw Bad("online", "Online runs generate their own requests and answers. Omit data, skip_sources and held_out.");
            data = [];
        }
        else if (data is null or { Count: 0 })
        {
            data = [DrafterJob.DefaultData];
            skips ??= [.. DrafterJob.DefaultSkips];
        }
        string? held = Text(o, "held_out") is { } h ? Source(h, trainRoot, "held_out") : null;
        if (held is not null && !File.Exists(held))
        {
            throw Bad("held_out", "'held_out' is a file of prompts, a line each");
        }
        BlockWeighting weighting;
        BlockTokenLoss tokenLoss;
        try
        {
            weighting = DrafterJob.Weighting(Text(o, "weighting") ?? "decay");
            tokenLoss = DrafterJob.TokenLoss(Text(o, "token_loss") ?? "ce");
        }
        catch (Exception e)
        {
            throw Bad(o.TryGetProperty("weighting", out _) ? "weighting" : "token_loss", e.Message);
        }
        var optimizer = (Text(o, "optimizer") ?? "rowan").ToLowerInvariant() switch
        {
            "rowan" => BlockOptimizer.Rowan,
            "adamw" => BlockOptimizer.AdamW,
            _ => throw Bad("optimizer", "'optimizer' is \"rowan\" (the default) or \"adamw\""),
        };
        int? anchors = o.TryGetProperty("anchors", out var av) && av.ValueKind != JsonValueKind.Null ? Whole(o, "anchors", 128, online ? 1 : 8, 4096) : online ? 4 : null;
        var options = new DrafterJobOptions
        {
            Data = data, Skips = skips ?? [],
            Tokens = (long)Number(o, "tokens", 5e6, online ? 1 : 1e3, 1e11),
            GreedyShare = Number(o, "greedy_share", 0.25, 0, 1),
            MaxTokens = Whole(o, "max_tokens", online ? 128 : 768, 16, 1 << 16),
            MaxPositions = Whole(o, "max_positions", online ? 512 : 4096, 64, 1 << 17),
            Held = Whole(o, "held", 32, 1, 4096),
            Weighting = weighting, DpaceAlpha = Number(o, "dpace_alpha", 0.5, 0, 1),
            TokenLoss = tokenLoss, LkEta = Number(o, "lk_eta", 3.0, 0, 100),
            SelectorStopGradient = Flag(o, "selector_stop_gradient"),
            Anchors = anchors,
            AnchorShare = Number(o, "anchor_share", 0.25, 1e-3, 1),
            PerSequence = Whole(o, "per_sequence", 32, 1, 4096),
            LearningRate = Number(o, "lr", 3e-4, 1e-8, 1),
            Warmup = Whole(o, "warmup", 200, 0, 10_000_000),
            ScheduleTokens = (long)Number(o, "schedule_tokens", 0, 0, 1e12),
            ConstantRate = Flag(o, "constant_lr"),
            SelectorWeight = Number(o, "selector_weight", 1.0, 0, 100),
            SelectorWarmup = Number(o, "selector_warmup", 0.0005, 0, 1),
            SelectorRamp = Number(o, "selector_ramp", 0.0005, 0, 1),
            EvalEvery = (long)Number(o, "eval_every", 250_000, 1e3, 1e12),
            SaveEvery = Whole(o, "save_every", 1000, 1, 10_000_000),
            BufferGb = Number(o, "buffer_gb", 4, 0.1, 1024),
            TrainMemoryGb = Number(o, "train_memory_gb", 8, 1, 1024),
            HeadroomGb = Number(o, "headroom_gb", 1.5, 0, 1024),
            Seed = Whole(o, "seed", 1, 0, int.MaxValue),
            Temperature = Number(o, "temperature", 0, 0, 10),
            AllRows = Flag(o, "all_rows"),
            Accumulate = Whole(o, "accumulate", 1, 1, 4096),
            Beta1 = Number(o, "beta1", 0.9, 0, 0.999999),
            Beta2 = Number(o, "beta2", 0.95, 0, 0.999999),
            Decay = Number(o, "decay", 7.0, 0.01, 1000),
            OwnTargets = Flag(o, "own_targets"),
            Optimizer = optimizer,
            RowanTrust = Number(o, "rowan_trust", 0.01, 0, 1000),
        };
        if (online && (optimizer != BlockOptimizer.Rowan || tokenLoss != BlockTokenLoss.CrossEntropy ||
            options.Temperature != 0 || options.Accumulate != 1 || options.OwnTargets))
            throw Bad("online", "Online runs require Rowan, greedy responses, cross-entropy and one update per answer.");
        return new DrafterRequest(model, start, Whole(o, "layers", online ? 1 : 3, 1, 64), Whole(o, "window", online ? 512 : 2048, 16, 1 << 17),
            Whole(o, "selector_rank", online ? 8 : 0, 0, 4096), held, options, Flag(o, "resume_after_restart"), online);
    }

    public JsonObject ToJson() => new()
    {
        ["model"] = Model,
        ["online"] = Online,
        ["data"] = new JsonArray(Options.Data.Select(d => (JsonNode?)d).ToArray()),
        ["skip_sources"] = new JsonArray(Options.Skips.Select(d => (JsonNode?)d).ToArray()),
        ["held_out"] = HeldOut,
        ["start"] = Start,
        ["layers"] = Layers,
        ["window"] = Window,
        ["selector_rank"] = SelectorRank,
        ["tokens"] = Options.Tokens,
        ["anchor_share"] = Options.AnchorShare,
        ["greedy_share"] = Options.GreedyShare,
        ["lr"] = Options.LearningRate,
        ["warmup"] = Options.Warmup,
        ["constant_lr"] = Options.ConstantRate,
        ["schedule_tokens"] = Options.ScheduleTokens,
        ["weighting"] = Options.Weighting switch
        {
            BlockWeighting.Dpace => "dpace", BlockWeighting.DpaceCumulative => "dpace-cumulative",
            BlockWeighting.DpaceContinuation => "dpace-continuation", _ => "decay",
        },
        ["dpace_alpha"] = Options.DpaceAlpha,
        ["token_loss"] = Options.TokenLoss switch
        {
            BlockTokenLoss.Kl => "kl", BlockTokenLoss.Tv => "tv", BlockTokenLoss.Lk => "lk", BlockTokenLoss.LkAlpha => "lk-alpha",
            BlockTokenLoss.Renyi => "renyi", _ => "ce",
        },
        ["lk_eta"] = Options.LkEta,
        ["selector_weight"] = Options.SelectorWeight,
        ["selector_warmup"] = Options.SelectorWarmup,
        ["selector_ramp"] = Options.SelectorRamp,
        ["selector_stop_gradient"] = Options.SelectorStopGradient,
        ["anchors"] = Options.Anchors,
        ["per_sequence"] = Options.PerSequence,
        ["max_tokens"] = Options.MaxTokens,
        ["max_positions"] = Options.MaxPositions,
        ["held"] = Options.Held,
        ["eval_every"] = Options.EvalEvery,
        ["save_every"] = Options.SaveEvery,
        ["buffer_gb"] = Options.BufferGb,
        ["train_memory_gb"] = Options.TrainMemoryGb,
        ["headroom_gb"] = Options.HeadroomGb,
        ["seed"] = Options.Seed,
        ["temperature"] = Options.Temperature,
        ["all_rows"] = Options.AllRows,
        ["accumulate"] = Options.Accumulate,
        ["beta1"] = Options.Beta1,
        ["beta2"] = Options.Beta2,
        ["decay"] = Options.Decay,
        ["own_targets"] = Options.OwnTargets,
        ["optimizer"] = Options.Optimizer == BlockOptimizer.Rowan ? "rowan" : "adamw",
        ["rowan_trust"] = Options.RowanTrust,
        ["resume_after_restart"] = ResumeAfterRestart,
    };

    /// <summary>The request a run folder keeps; its paths were checked when it was sent.</summary>
    public static DrafterRequest Read(string dir)
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, DrafterRunRoutes.RequestFile)));
        var o = doc.RootElement;
        var data = o.GetProperty("data").EnumerateArray().Select(x => x.GetString()!).ToList();
        // Paths were made full and checked at the POST: read as they are, under any training folder.
        string root = Path.GetPathRoot(Path.GetFullPath(dir))!;
        var parsed = Parse(Without(o, "data", "held_out", "promote"), root);
        return parsed with
        {
            HeldOut = o.TryGetProperty("held_out", out var h) && h.ValueKind == JsonValueKind.String ? h.GetString() : null,
            Options = new DrafterJobOptions
            {
                Data = data, Skips = o.GetProperty("skip_sources").EnumerateArray().Select(x => x.GetString()!).ToList(),
                Tokens = parsed.Options.Tokens, GreedyShare = parsed.Options.GreedyShare, MaxTokens = parsed.Options.MaxTokens,
                MaxPositions = parsed.Options.MaxPositions, Held = parsed.Options.Held, Weighting = parsed.Options.Weighting,
                DpaceAlpha = parsed.Options.DpaceAlpha, TokenLoss = parsed.Options.TokenLoss, LkEta = parsed.Options.LkEta,
                SelectorStopGradient = parsed.Options.SelectorStopGradient, Anchors = parsed.Options.Anchors, AnchorShare = parsed.Options.AnchorShare,
                PerSequence = parsed.Options.PerSequence, LearningRate = parsed.Options.LearningRate, Warmup = parsed.Options.Warmup,
                ScheduleTokens = parsed.Options.ScheduleTokens, ConstantRate = parsed.Options.ConstantRate, SelectorWeight = parsed.Options.SelectorWeight,
                SelectorWarmup = parsed.Options.SelectorWarmup, SelectorRamp = parsed.Options.SelectorRamp, EvalEvery = parsed.Options.EvalEvery,
                SaveEvery = parsed.Options.SaveEvery, BufferGb = parsed.Options.BufferGb, TrainMemoryGb = parsed.Options.TrainMemoryGb,
                HeadroomGb = parsed.Options.HeadroomGb, Seed = parsed.Options.Seed,
                Temperature = parsed.Options.Temperature, AllRows = parsed.Options.AllRows, Accumulate = parsed.Options.Accumulate,
                Beta1 = parsed.Options.Beta1, Beta2 = parsed.Options.Beta2, Decay = parsed.Options.Decay, OwnTargets = parsed.Options.OwnTargets,
                // A run kept from before Rowan was the default names no optimiser: it started, and carries on, under AdamW.
                Optimizer = o.TryGetProperty("optimizer", out _) ? parsed.Options.Optimizer : BlockOptimizer.AdamW,
                RowanTrust = parsed.Options.RowanTrust,
            },
        };
    }

    private static JsonElement Without(JsonElement o, params string[] names)
    {
        var copy = JsonNode.Parse(o.GetRawText())!.AsObject();
        foreach (var n in names)
        {
            copy.Remove(n);
        }
        using var doc = JsonDocument.Parse(copy.ToJsonString());
        return doc.RootElement.Clone();
    }
}
