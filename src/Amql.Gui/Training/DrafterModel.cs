using System.Globalization;
using System.IO;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.Json.Serialization;
using Amql.Gui.Services;

namespace Amql.Gui.Training;

// Drafter runs (/amql/drafter-runs on a server, src/Amql.Server/DrafterRunRoutes.cs) as AMQL Studio sees them, without
// any UI: the Drafter page's settings and the request they become, a run's status as the server gives it, the folder
// Studio keeps for a run (what it last saw, never a token), what to do next as a run goes (measure it once it has
// finished, promote it only when asked and the gate passed), and the step a pipeline hands to a server. Both the page
// and the pipeline use it; the tests compile this file.

/// <summary>The Drafter page's form: where the run goes, the model it is for, its data and its training settings.</summary>
public sealed class DrafterSettings
{
    /// <summary>The public chat mixture a run reads when no data is named: no download, the server streams it.</summary>
    public const string DefaultDataset = "hf://datasets/allenai/tulu-3-sft-mixture";

    /// <summary>The server the run goes to: a remote server's id, or empty for this computer's own server.</summary>
    public string Target { get; set; } = string.Empty;

    /// <summary>The id of the model the drafter is for; the server must have it loaded.</summary>
    public string Model { get; set; } = string.Empty;

    /// <summary>True: a Hugging Face dataset the server streams (<see cref="Dataset"/>); false: files under the
    /// server's training folder (<see cref="DataFiles"/>).</summary>
    public bool UseDataset { get; set; } = true;

    /// <summary>The Hugging Face dataset, <c>hf://datasets/owner/name</c>.</summary>
    public string Dataset { get; set; } = DefaultDataset;

    /// <summary>Files or folders under the server's training folder, as paths there.</summary>
    public List<string> DataFiles { get; set; } = new();

    /// <summary>How many tokens of the data the run trains on.</summary>
    public long Tokens { get; set; } = 5_000_000;

    /// <summary><c>mtp</c> (from the model's own one-token drafter), <c>plain</c> (fresh) or <c>current</c> (the block
    /// drafter it serves).</summary>
    public string Start { get; set; } = "mtp";

    /// <summary>A file of prompts under the server's training folder, a line each; empty for the first user turns of the data.</summary>
    public string HeldOut { get; set; } = string.Empty;

    // Advanced: the server's defaults unless changed.
    public int SelectorRank { get; set; }
    public int Layers { get; set; } = 3;
    public int Window { get; set; } = 2048;
    public double AnchorShare { get; set; } = 0.25;

    /// <summary>decay, dpace, dpace-cumulative or dpace-continuation.</summary>
    public string Weighting { get; set; } = "decay";

    /// <summary>ce, kl, tv, lk, lk-alpha or renyi.</summary>
    public string TokenLoss { get; set; } = "ce";

    public double LearningRate { get; set; } = 3e-4;

    /// <summary>The folder Studio keeps for the run (its name is the run's name on the server); empty for a new one.</summary>
    public string RunDirectory { get; set; } = string.Empty;

    /// <summary>A Hugging Face token for a gated dataset: sent in the request, held in memory only, never saved.</summary>
    [JsonIgnore]
    public string? HfToken { get; set; }

    [JsonIgnore]
    public bool IsLocal => Target.Trim().Length == 0;

    public static readonly string[] Starts = ["mtp", "plain", "current"];
    public static readonly string[] Weightings = ["decay", "dpace", "dpace-cumulative", "dpace-continuation"];
    public static readonly string[] TokenLosses = ["ce", "kl", "tv", "lk", "lk-alpha", "renyi"];

    public DrafterSettings Clone()
    {
        var copy = (DrafterSettings)MemberwiseClone();
        copy.DataFiles = new List<string>(DataFiles);
        return copy;
    }

    /// <summary>What stops the form from starting a run, in words; empty when it can.</summary>
    public List<string> Problems()
    {
        var p = new List<string>();
        if (Model.Trim().Length == 0)
        {
            p.Add("Choose the model the drafter is for (it must be loaded on the server).");
        }
        if (UseDataset && !(Dataset.Trim().StartsWith("hf://datasets/", StringComparison.OrdinalIgnoreCase) && Dataset.Trim().Length > "hf://datasets/".Length))
        {
            p.Add("The dataset is a Hugging Face dataset written hf://datasets/owner/name.");
        }
        if (!UseDataset && DataFiles.All(f => f.Trim().Length == 0))
        {
            p.Add("Name at least one file under the server's training folder, or use a Hugging Face dataset.");
        }
        if (Tokens < 1000)
        {
            p.Add("The token budget is at least 1,000.");
        }
        if (!Starts.Contains(Start))
        {
            p.Add("Start is mtp, plain or current.");
        }
        if (!Weightings.Contains(Weighting))
        {
            p.Add("Weighting is " + string.Join(", ", Weightings) + ".");
        }
        if (!TokenLosses.Contains(TokenLoss))
        {
            p.Add("Token loss is " + string.Join(", ", TokenLosses) + ".");
        }
        if (Layers is < 1 or > 64)
        {
            p.Add("Layers is from 1 to 64.");
        }
        if (Window is < 16 or > 1 << 17)
        {
            p.Add("Window is from 16 to 131,072.");
        }
        if (SelectorRank is < 0 or > 4096)
        {
            p.Add("Selector rank is from 0 to 4,096.");
        }
        if (AnchorShare is < 1e-3 or > 1)
        {
            p.Add("Anchor share is from 0.001 to 1.");
        }
        if (LearningRate is < 1e-8 or > 1 || double.IsNaN(LearningRate))
        {
            p.Add("Learning rate is from 1e-8 to 1.");
        }
        return p;
    }

    /// <summary>
    /// The body of <c>POST /amql/drafter-runs/{name}</c>. The default dataset is left for the server to fill in, so its
    /// refusal and multilingual parts stay left out (the server skips them only for its own default). A run never
    /// promotes itself: the request carries no promotion; promoting is a separate, explicit step. The Hugging Face token
    /// goes in only when one was given.
    /// </summary>
    public JsonObject RequestBody()
    {
        var o = new JsonObject { ["model"] = Model.Trim() };
        if (!UseDataset)
        {
            o["data"] = new JsonArray(DataFiles.Select(f => f.Trim()).Where(f => f.Length > 0).Select(f => (JsonNode?)f).ToArray());
        }
        else if (!string.Equals(Dataset.Trim(), DefaultDataset, StringComparison.OrdinalIgnoreCase))
        {
            o["data"] = new JsonArray(Dataset.Trim());
        }
        if (HeldOut.Trim().Length > 0)
        {
            o["held_out"] = HeldOut.Trim();
        }
        o["start"] = Start;
        o["tokens"] = Tokens;
        o["layers"] = Layers;
        o["window"] = Window;
        o["selector_rank"] = SelectorRank;
        o["anchor_share"] = AnchorShare;
        o["weighting"] = Weighting;
        o["token_loss"] = TokenLoss;
        o["lr"] = LearningRate;
        if (HfToken is { Length: > 0 } token)
        {
            o["hfToken"] = token;
        }
        return o;
    }
}

/// <summary>What the Drafter page remembers between sessions (in settings.json, or a pipeline stage's).</summary>
public sealed class DrafterPageSettings
{
    public DrafterSettings Form { get; set; } = new();

    /// <summary>The folder Studio keeps its drafter runs in; empty for the default (beside the training runs).</summary>
    public string Folder { get; set; } = string.Empty;
}

// ── a run as the server gives it ────────────────────────────────────────────

/// <summary>A held-out score: the loss and how often a whole block of drafts was kept, row by row.</summary>
public sealed record DrafterEval(long Tokens, long Anchors, long Step, double? Loss, double? KeptABlock,
    IReadOnlyList<double> RowsKept, IReadOnlyList<double> RowsGivenPrevious, double? Seconds);

/// <summary>One figure of the measure's gate: its value, the bar it must reach (none for a figure only shown), whether
/// it passed (null for one with no bar) and the server's words.</summary>
public sealed record DrafterFigure(string Name, string Value, string? Bar, bool? Pass, string? Detail, double? ValueNumber, double? BarNumber);

public sealed record DrafterMeasure(bool Passed, string? Measured, IReadOnlyList<DrafterFigure> Figures);

/// <summary>A promotion: the new store version of the served container (this node only) and the reload it took, or why
/// it failed. <paramref name="RolledBack"/>: the model's reload failed, so the server went back to the version before.</summary>
public sealed record DrafterPromotion(bool Promoted, string? Container, string? FromVersion, string? ToVersion, string? Peers, string? At, string? Error,
    bool RolledBack = false, string? Reload = null, double? OutageMs = null);

/// <summary>A drafter run's status (<c>GET /amql/drafter-runs/{name}</c>).</summary>
/// <param name="State">new, starting, preparing, held-out, running, pausing, paused, finished, stopped, failed,
/// interrupted, measuring, measured (the gate passed), rejected (the gate failed) or promoted.</param>
public sealed record DrafterRunInfo(string Name, string State, string? Model, string? Start, long TokensBudget, long TokensSeen,
    long AnchorsTrained, long Step, double Progress, DrafterEval? HeldOut, string? Message, string? Note,
    double? TrainerAnchorsPerSecond, double? MakingTokensPerSecond, string? SpeedNote,
    IReadOnlyList<(string Name, string Value)> Memory, DrafterMeasure? Measure, DrafterPromotion? Promotion, string? Folder = null)
{
    /// <summary>The training goes on (or is about to): it is followed.</summary>
    public bool Training => State is "new" or "starting" or "preparing" or "held-out" or "running" or "pausing";

    public bool Going => Training || State == "measuring";

    public static DrafterRunInfo From(JsonObject o)
    {
        var speed = o["speed"] as JsonObject;
        var memory = new List<(string, string)>();
        if (o["memory"] is JsonObject m)
        {
            foreach (var (k, v) in m)
            {
                if (v is not null)
                {
                    memory.Add((k, Text(v) ?? v.ToJsonString()));
                }
            }
        }
        return new DrafterRunInfo(
            Str(o, "name") ?? "", Str(o, "state") ?? "", Str(o, "model"), Str(o, "start"),
            Long(o, "tokens_budget") ?? 0, Long(o, "tokens_seen") ?? 0, Long(o, "anchors_trained") ?? 0, Long(o, "step") ?? 0,
            Num(o, "progress") ?? 0, o["held_out"] is JsonObject h ? Eval(h) : null,
            Str(o, "message"), Str(o, "note"),
            speed is null ? null : Num(speed, "trainer_anchors_per_second"), speed is null ? null : Num(speed, "making_tokens_per_second"),
            speed is null ? null : Str(speed, "note"),
            memory, o["measure"] is JsonObject me ? MeasureOf(me) : null, o["promotion"] is JsonObject p ? PromotionOf(p) : null,
            Str(o, "folder"));
    }

    private static DrafterEval Eval(JsonObject h) => new(
        Long(h, "tokens") ?? 0, Long(h, "anchors") ?? 0, Long(h, "step") ?? 0, Num(h, "loss"), Num(h, "kept_a_block"),
        Numbers(h, "rows_kept"), Numbers(h, "rows_given_previous"), Num(h, "seconds"));

    public static DrafterMeasure MeasureOf(JsonObject m) => new(
        m["passed"] is JsonValue pv && pv.TryGetValue<bool>(out var passed) && passed, Str(m, "measured"),
        (m["figures"] as JsonArray ?? []).OfType<JsonObject>().Select(f => new DrafterFigure(
            Str(f, "name") ?? "", Text(f["value"]) ?? "–", Text(f["bar"]),
            f["pass"] is JsonValue fp && fp.TryGetValue<bool>(out var pass) ? pass : null, Str(f, "detail"),
            Num(f, "value"), Num(f, "bar"))).ToList());

    public static DrafterPromotion PromotionOf(JsonObject p) => new(
        p["promoted"] is JsonValue v && v.TryGetValue<bool>(out var b) && b, Str(p, "container"), Text(p["from_version"]), Text(p["to_version"]),
        Str(p, "peers"), Str(p, "at"), Str(p, "error"),
        p["rolled_back"] is JsonValue rb && rb.TryGetValue<bool>(out var back) && back, Str(p, "reload"),
        p["update"] is JsonObject u ? Num(u, "outage_ms") : null);

    private static string? Str(JsonObject o, string name) => o[name] is JsonValue v && v.TryGetValue<string>(out var s) ? s : null;

    private static double? Num(JsonObject o, string name) => o[name] is JsonValue v && v.TryGetValue<double>(out var d) ? d : null;

    private static long? Long(JsonObject o, string name) => Num(o, name) is { } d ? (long)d : null;

    private static IReadOnlyList<double> Numbers(JsonObject o, string name) =>
        (o[name] as JsonArray ?? []).Select(x => x is JsonValue v && v.TryGetValue<double>(out var d) ? d : double.NaN).ToList();

    /// <summary>A value as words: text as it is, a number in short form, true/false, other JSON as written.</summary>
    internal static string? Text(JsonNode? n) => n switch
    {
        null => null,
        JsonValue v when v.TryGetValue<string>(out var s) => s,
        JsonValue v when v.TryGetValue<bool>(out var b) => b ? "yes" : "no",
        JsonValue v when v.TryGetValue<double>(out var d) => d.ToString(Math.Abs(d) >= 1000 ? "N0" : "0.####", CultureInfo.InvariantCulture),
        _ => n.ToJsonString(),
    };
}

// ── the folder Studio keeps for a run ───────────────────────────────────────

/// <summary>
/// What Studio keeps of a drafter run in its folder (<c>drafter-run.json</c>): the server it is on, its name there, what
/// is to be done with it as it goes, and the status last seen. Never a token or a key.
/// </summary>
public sealed class DrafterRunRecord
{
    /// <summary>The server: a remote server's id, or empty for this computer's own.</summary>
    public string Target { get; set; } = string.Empty;

    /// <summary>The server's name as it was when the run started.</summary>
    public string ServerLabel { get; set; } = string.Empty;

    /// <summary>The run's name on the server (the folder's name).</summary>
    public string Run { get; set; } = string.Empty;

    public string Model { get; set; } = string.Empty;

    public DateTime Started { get; set; }

    /// <summary>Measure it once its training has finished.</summary>
    public bool MeasureWhenFinished { get; set; } = true;

    /// <summary>Promote it once its measure passed the gate (a pipeline stage that asks for it); off by default.</summary>
    public bool PromoteIfGatePasses { get; set; }

    /// <summary>Handed to a server's pipeline: that server measures and promotes it, not Studio.</summary>
    public string? Orchestrated { get; set; }

    /// <summary>A step Studio asked for and the server refused, in words; null when none.</summary>
    public string? Problem { get; set; }

    /// <summary>The run's status as last seen (the server's JSON).</summary>
    public JsonObject? Info { get; set; }

    [JsonIgnore]
    public DrafterRunInfo? Status => Info is null ? null : DrafterRunInfo.From(Info);
}

/// <summary>Drafter run folders on this computer.</summary>
public static class DrafterRuns
{
    public const string FileName = "drafter-run.json";

    private static readonly JsonSerializerOptions Json = new()
    {
        WriteIndented = true,
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
    };

    public static bool IsRun(string dir) => File.Exists(Path.Combine(dir, FileName));

    /// <summary>The record in a run folder; null when there is none or it cannot be read.</summary>
    public static DrafterRunRecord? Read(string dir)
    {
        try
        {
            return IsRun(dir) ? JsonSerializer.Deserialize<DrafterRunRecord>(File.ReadAllText(Path.Combine(dir, FileName)), Json) : null;
        }
        catch (Exception e) when (e is IOException or JsonException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    /// <summary>Writes the record (through a temporary file). The token never reaches it: the record has none.</summary>
    public static void Write(string dir, DrafterRunRecord record)
    {
        Directory.CreateDirectory(dir);
        string path = Path.Combine(dir, FileName), tmp = path + ".tmp";
        File.WriteAllText(tmp, JsonSerializer.Serialize(record, Json));
        File.Move(tmp, path, overwrite: true);
    }

    /// <summary>A run name a server takes (letters, digits, '.', '_', '-'; 64 at most).</summary>
    public static string RunName(string directory)
    {
        string name = Path.GetFileName(directory.TrimEnd('/', '\\'));
        name = new string(name.Select(c => char.IsAsciiLetterOrDigit(c) || c is '.' or '_' or '-' ? c : '-').ToArray()).Replace("..", "-");
        return name.Length > 64 ? name[..64] : name.Length == 0 ? "drafter" : name;
    }
}

// ── what to do next ─────────────────────────────────────────────────────────

/// <summary>What a run's driver does next, from the state the server gives.</summary>
public enum DrafterAction
{
    /// <summary>It goes on (training or measuring): ask again shortly.</summary>
    Wait,

    /// <summary>Its training finished: ask for its measure.</summary>
    Measure,

    /// <summary>Its measure passed the gate and promotion was asked for: promote it.</summary>
    Promote,

    /// <summary>Nothing more to do: measured (passed or refused by the gate), promoted, or finished with no measure asked.</summary>
    Done,

    /// <summary>Paused, or interrupted by a restart: it can be resumed.</summary>
    Paused,

    Stopped,

    Failed,
}

public static class DrafterFlow
{
    /// <summary>The next step for a run in <paramref name="state"/>. Promotion only when it was asked for
    /// (<paramref name="promoteIfGatePasses"/>) and the measure passed the gate; a refused gate is done, not a failure.</summary>
    public static DrafterAction Next(string state, bool measureWhenFinished, bool promoteIfGatePasses) => state switch
    {
        "new" or "starting" or "preparing" or "held-out" or "running" or "pausing" or "measuring" => DrafterAction.Wait,
        "finished" => measureWhenFinished ? DrafterAction.Measure : DrafterAction.Done,
        "measured" => promoteIfGatePasses ? DrafterAction.Promote : DrafterAction.Done,
        "rejected" or "promoted" => DrafterAction.Done,
        "paused" or "interrupted" => DrafterAction.Paused,
        "stopped" => DrafterAction.Stopped,
        _ => DrafterAction.Failed,
    };

    /// <summary>A share as a percentage ("41.2%").</summary>
    public static string Percent(double share) => (share * 100).ToString("0.0", CultureInfo.InvariantCulture) + "%";

    /// <summary>The figures the gate refused, named with the server's words ("agreement (0.876 under 0.97)").</summary>
    public static List<string> FailingFigures(DrafterMeasure? measure) =>
        measure?.Figures.Where(f => f.Pass == false).Select(f => f.Detail is { Length: > 0 } d ? $"{f.Name} ({d})" : f.Name).ToList() ?? [];

    /// <summary>A gate refusal in words, as the stage says it.</summary>
    public static string GateRefusal(string run, DrafterMeasure? measure)
    {
        var failed = FailingFigures(measure);
        return $"Measured: the gate refused {run}{(failed.Count > 0 ? ": " + string.Join("; ", failed) : "")}. Nothing served changed.";
    }

    /// <summary>Where an unpromoted drafter is (the run folder the server names, else where it keeps it), and that
    /// putting it into service is a separate step.</summary>
    public static string WhereItIs(string run, string server, string? folder = null) =>
        $"The drafter stays in its run folder on {server} ({(folder is { Length: > 0 } f ? f : $".drafter-runs/{run} in its training runs folder")}); it serves nothing. " +
        "Putting it into service is a separate, explicit step: Promote on the Drafter page, once the gate passes.";

    /// <summary>What the Promote confirmation says: the reload and its wait, the conversations not carried over, this node only.</summary>
    public static string PromoteWarning(string run, string model, string server) =>
        $"Promote {run}'s drafter into {model} on {server}?" + Environment.NewLine + Environment.NewLine +
        $"• {model} reloads: its requests wait until the reload is done." + Environment.NewLine +
        "• Its kept conversations are not carried over: each one's next turn reads its prompt again." + Environment.NewLine +
        $"• Only this node changes ({server}); peers keep the drafter they serve." + Environment.NewLine + Environment.NewLine +
        "It makes a new store version of the served container; Roll back drafter returns to the one before. " +
        "The server refuses it unless the measure passed the gate.";

    /// <summary>A promotion in words: what it made, or that it was rolled back, or why it failed.</summary>
    public static string Describe(DrafterPromotion p) =>
        p.Promoted
            ? $"Promoted: {p.Container} version {p.FromVersion} → {p.ToVersion}" + (p.At is { } at ? $" at {at}" : "") + "." +
              (p.Reload is { Length: > 0 } reload ? $" Reload: {reload}." : "") +
              (p.OutageMs is { } ms ? $" Outage {ms:N0} ms." : "") +
              $" {(p.Peers is { Length: > 0 } peers ? "Peers: " + peers : "It changed this node only.")}"
            : p.RolledBack
                ? $"Not promoted: the model's reload failed, so the server rolled back to the version before{(p.Error is { Length: > 0 } e ? ": " + e : ".")}"
                : $"Not promoted{(p.Error is { Length: > 0 } e2 ? ": " + e2 : ".")}";

    /// <summary>The step a pipeline handed to a server runs: the request as the start body, promoted by the step after
    /// a passing measure only when the stage asks for it.</summary>
    public static JsonObject Step(string id, string title, string url, string? key, string run, JsonObject request, bool promoteIfGatePasses)
    {
        var step = new JsonObject
        {
            ["id"] = id, ["title"] = title, ["url"] = url.TrimEnd('/'), ["run"] = run, ["kind"] = "drafter",
            ["start"] = request,
            ["result"] = promoteIfGatePasses ? "promote" : "none",
        };
        if (key is { Length: > 0 })
        {
            step["key"] = key;      // held in the pipeline server's memory only
        }
        return step;
    }
}

// ── driving a run ───────────────────────────────────────────────────────────

/// <summary>What a drafter run is asked of its server; the server client over HTTP, a fake in the tests.</summary>
public interface IDrafterServer
{
    Task<ApiResult<JsonObject>> StartDrafterRunAsync(string run, JsonObject request, CancellationToken cancel = default);
    Task<ApiResult<JsonObject>> GetDrafterRunAsync(string run, CancellationToken cancel = default);
    Task<ApiResult<JsonObject>> MeasureDrafterRunAsync(string run, CancellationToken cancel = default);
    Task<ApiResult<JsonObject>> PromoteDrafterRunAsync(string run, CancellationToken cancel = default);
}

/// <summary>One look at a run, and the step its state calls for.</summary>
public static class DrafterDriver
{
    /// <summary>
    /// Reads the run's status into <paramref name="record"/>, then takes the step it calls for: its measure once it has
    /// finished, its promotion once the measure passed and promotion was asked for. A refusal of a step goes into
    /// <see cref="DrafterRunRecord.Problem"/>. Answers the action decided (after the step, the run's state is read again
    /// at the next look). A run handed to a server's pipeline is only read: that server takes its steps.
    /// </summary>
    public static async Task<DrafterAction> LookAsync(IDrafterServer server, DrafterRunRecord record, CancellationToken cancel = default)
    {
        var got = await server.GetDrafterRunAsync(record.Run, cancel);
        if (!got.Ok)
        {
            record.Problem = got.Status == 404 && !got.RouteMissing ? $"The server has no drafter run named {record.Run}."
                : got.RouteMissing ? "The server has no drafter runs (it is older than this Studio): update it."
                : $"The server did not answer: {got.Error}";
            return got.Status == 404 || got.RouteMissing ? DrafterAction.Failed : DrafterAction.Wait;
        }
        record.Info = got.Value;
        var info = DrafterRunInfo.From(got.Value!);
        var action = DrafterFlow.Next(info.State, record.MeasureWhenFinished, record.PromoteIfGatePasses);
        if (record.Orchestrated is not null)
        {
            return action is DrafterAction.Measure or DrafterAction.Promote ? DrafterAction.Wait : action;
        }
        if (action == DrafterAction.Measure)
        {
            var m = await server.MeasureDrafterRunAsync(record.Run, cancel);
            record.Problem = m.Ok ? null : $"Its measure did not start: {m.Error}";
            if (m.Ok && m.Value is { } after)
            {
                record.Info = after;
            }
        }
        else if (action == DrafterAction.Promote)
        {
            var p = await server.PromoteDrafterRunAsync(record.Run, cancel);
            if (p.Ok)
            {
                record.Problem = null;
                record.Info!["promotion"] = p.Value!.DeepClone();
                record.Info["state"] = "promoted";
            }
            else
            {
                record.Problem = $"It passed its gate, but was not promoted: {p.Error}";
                record.PromoteIfGatePasses = false;     // asked once; promote again by hand
            }
        }
        return action;
    }
}
