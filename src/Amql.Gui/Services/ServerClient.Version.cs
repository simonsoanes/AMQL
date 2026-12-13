using System.Globalization;
using System.Net.Http;
using System.Text.Json.Nodes;

namespace Amql.Gui.Services;

// What build a server runs and whether a newer one is waiting (docs/cluster-update.md, "Versions and update checks"):
// GET /amql/version, POST /amql/update/check, and POST/GET /amql/update to start an update and follow it.
public sealed partial class ServerClient
{
    private static readonly TimeSpan CheckTimeout = TimeSpan.FromMinutes(2);

    /// <summary><c>GET /amql/version</c>; from a server too old for it, the build its <c>/health</c> reports
    /// (<see cref="ServerVersion.Reported"/> false).</summary>
    public async Task<ApiResult<ServerVersion>> GetVersionAsync(CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Get, "/amql/version", null, ReadTimeout, cancel);
        if (r.RouteMissing)
        {
            var health = await SendJsonAsync(HttpMethod.Get, "/health", null, ReadTimeout, cancel);
            return health.Map(n => VersionJson.FromHealth(n as JsonObject ?? new JsonObject()));
        }
        return r.Map(n => VersionJson.Version(n as JsonObject ?? new JsonObject()));
    }

    /// <summary><c>POST /amql/update/check</c>: the server fetches its branch and compares it with its own build.</summary>
    public async Task<ApiResult<UpdateCheck>> CheckForUpdateAsync(CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Post, "/amql/update/check", new JsonObject(), CheckTimeout, cancel);
        return r.Map(n => VersionJson.Check(n as JsonObject ?? new JsonObject()));
    }

    /// <summary><c>POST /amql/update</c> with the server's defaults: build its branch, update its peers, then itself.</summary>
    public async Task<ApiResult<UpdateRunStatus>> StartUpdateAsync(CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Post, "/amql/update", new JsonObject { ["mode"] = "full" }, ProbeTimeout, cancel);
        return r.Map(n => VersionJson.Run(n as JsonObject ?? new JsonObject()));
    }

    /// <summary><c>GET /amql/update</c>: the current or last update.</summary>
    public async Task<ApiResult<UpdateRunStatus>> GetUpdateAsync(CancellationToken cancel = default)
    {
        var r = await SendJsonAsync(HttpMethod.Get, "/amql/update", null, ReadTimeout, cancel);
        return r.Map(n => VersionJson.Run(n as JsonObject ?? new JsonObject()));
    }
}

/// <summary>A server's build as <c>GET /amql/version</c> reports it.</summary>
/// <param name="Reported">False when the server predates <c>/amql/version</c> and only its build string is known.</param>
public sealed record ServerVersion(string Version, string? Commit, string Build, DateTimeOffset? Built, DateTimeOffset? Started,
    string? Os, string? Repo, string? Ref, bool CanCheck, bool CanUpdate, string? Reason, string Phase, UpdateCheck? LastCheck, bool Reported)
{
    public string? CommitShort => Commit is { Length: > 7 } c ? c[..7] : Commit;

    /// <summary>One line for a page: <c>1.0.0 · commit 0c53da4 · built 13 Dec 2026 00:00</c>.</summary>
    public string Describe()
    {
        var parts = new List<string> { Version };
        if (CommitShort is { } c)
        {
            parts.Add($"commit {c}");
        }
        if (Built is { } b)
        {
            parts.Add($"built {b.ToLocalTime().ToString("d MMM yyyy HH:mm", CultureInfo.CurrentCulture)}");
        }
        if (Phase is not ("idle" or "done" or "failed"))
        {
            parts.Add($"updating: {Phase}");
        }
        if (!Reported)
        {
            parts.Add("an older build: update it to check for updates from here");
        }
        return string.Join(" · ", parts);
    }
}

/// <summary>A commit on the server's branch that its build does not have.</summary>
public sealed record UpdateCommit(string Commit, DateTimeOffset? Date, string Subject)
{
    public string Short => Commit.Length > 7 ? Commit[..7] : Commit;
}

/// <summary>What <c>POST /amql/update/check</c> found.</summary>
/// <param name="Available">The branch has commits the build lacks; null when that could not be told.</param>
public sealed record UpdateCheck(string? Ref, string? Current, string? Latest, int? Behind, int? Ahead, bool? Available,
    IReadOnlyList<UpdateCommit> Commits, DateTimeOffset? Checked, string? Error)
{
    /// <summary>One line for a page.</summary>
    public string Describe()
    {
        string branch = $"origin/{Ref ?? "main"}";
        string Short(string? c) => c is { Length: > 7 } ? c[..7] : c ?? "?";
        if (Behind is { } behind)
        {
            string text = behind == 0
                ? $"Up to date with {branch}"
                : $"{behind} newer commit{(behind == 1 ? "" : "s")} on {branch} ({Short(Latest)})";
            if (Ahead is > 0)
            {
                text += $"; this build has {Ahead} commit{(Ahead == 1 ? "" : "s")} {branch} does not";
            }
            return text;
        }
        if (Available == true)
        {
            return $"{branch} is at {Short(Latest)}, not this build's {Short(Current)}" + (Error is null ? "" : $" ({Error})");
        }
        return Error ?? $"Checked {branch}";
    }
}

/// <summary>An update run as <c>GET /amql/update</c> reports it.</summary>
public sealed record UpdateRunStatus(string Phase, string? Error, string? TargetBuild, IReadOnlyList<string> Log)
{
    public bool Running => Phase is not ("idle" or "done" or "failed");
}

public static class VersionJson
{
    private static string? S(JsonObject o, string name) => ServerClient.Str(o, name);

    private static DateTimeOffset? Time(JsonObject o, string name) =>
        S(o, name) is { } t && DateTimeOffset.TryParse(t, CultureInfo.InvariantCulture, DateTimeStyles.RoundtripKind, out var d) ? d : null;

    public static ServerVersion Version(JsonObject o)
    {
        var update = ClusterJson.Get(o, "update") as JsonObject ?? new JsonObject();
        string build = S(o, "build") ?? "";
        return new ServerVersion(S(o, "version") ?? build.Split('+')[0], S(o, "commit"), build, Time(o, "built"), Time(o, "started"),
            S(o, "os"), S(update, "repo"), S(update, "ref"), ClusterJson.Bool(update, "can_check") == true,
            ClusterJson.Bool(update, "can_update") == true, S(update, "reason"), S(update, "phase") ?? "idle",
            ClusterJson.Get(update, "last_check") is JsonObject last ? Check(last) : null, Reported: true);
    }

    /// <summary>A server too old for <c>/amql/version</c>: what its <c>/health</c> says.</summary>
    public static ServerVersion FromHealth(JsonObject o)
    {
        string build = S(o, "build") ?? "unknown";
        int plus = build.IndexOf('+');
        string? commit = plus >= 0 ? build[(plus + 1)..] : null;
        return new ServerVersion(plus >= 0 ? build[..plus] : build, commit, build, null, Time(o, "started"), null, null, null,
            CanCheck: false, CanUpdate: false, Reason: "this server's build predates update checks", Phase: "idle", LastCheck: null, Reported: false);
    }

    public static UpdateCheck Check(JsonObject o) => new(S(o, "ref"), S(o, "current"), S(o, "latest"),
        ClusterJson.Long(o, "behind") is { } b ? (int)b : null, ClusterJson.Long(o, "ahead") is { } a ? (int)a : null,
        ClusterJson.Bool(o, "available"),
        ClusterJson.Objects(o, "commits").Select(c => new UpdateCommit(S(c, "commit") ?? "", Time(c, "date"), S(c, "subject") ?? "")).ToList(),
        Time(o, "checked"), S(o, "error"));

    public static UpdateRunStatus Run(JsonObject o) => new(S(o, "phase") ?? "idle", S(o, "error"), S(o, "target_build"),
        (ClusterJson.Get(o, "log") as JsonArray ?? []).Select(l => l?.GetValue<string>() ?? "").ToList());
}
