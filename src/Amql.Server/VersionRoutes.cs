using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;

namespace Amql.Server;

/// <summary>
/// What a server runs and whether a newer build is waiting (docs/cluster-update.md, "Versions and update checks").
/// <c>GET /amql/version</c> names this build: its version, the commit it was built from, when it was built and
/// started, the checkout it updates from and whether it can update itself, with the last update check.
/// <c>POST /amql/update/check</c> fetches the branch in that checkout (nothing else in it changes) and answers how
/// many commits the branch has that this build does not, and the reverse.
/// </summary>
internal static class VersionRoutes
{
    private static readonly JsonSerializerOptions Json = new()
    {
        Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
    };

    private static readonly SemaphoreSlim CheckGate = new(1, 1);
    private static JsonObject? _lastCheck;

    public static void Map(WebApplication app, ServerSettings settings)
    {
        app.MapGet("/amql/version", () => Results.Json(Describe(), Json));

        app.MapPost("/amql/update/check", (Delegate)(async (HttpContext ctx) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            using var doc = await ManagementRoutes.Body(ctx, required: false) ?? JsonDocument.Parse("{}");
            var body = doc.RootElement;
            string? Str(string name) => body.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.String &&
                                        v.GetString() is { Length: > 0 } s ? s : null;
            string? repo = Str("repo") ?? Repo();
            if (repo is null)
            {
                throw new ApiException(409,
                    "this server does not know the AMQL checkout it was built from: give 'repo' or start it with AMQL_REPO_DIR set",
                    "conflict", "no_repo");
            }
            if (!Directory.Exists(repo))
            {
                throw new ApiException(400, $"the checkout '{repo}' does not exist here", param: "repo");
            }
            string branch = Str("ref") ?? Ref();
            await CheckGate.WaitAsync(ctx.RequestAborted);
            try
            {
                var check = await CheckAsync(repo, branch, Commit, ctx.RequestAborted);
                _lastCheck = check;
                return Results.Json(check, Json);
            }
            finally
            {
                CheckGate.Release();
            }
        }));
    }

    /// <summary>The version part of the build (before the <c>+commit</c>).</summary>
    public static string Version => SelfUpdate.Build.Split('+')[0];

    /// <summary>The full commit this build was compiled from, or null when the build does not carry one.</summary>
    public static string? Commit => CommitOf(SelfUpdate.Build);

    internal static string? CommitOf(string build)
    {
        int plus = build.IndexOf('+');
        if (plus < 0)
        {
            return null;
        }
        string c = build[(plus + 1)..].Split('.', '-')[0];
        return c.Length >= 7 && c.All(Uri.IsHexDigit) ? c.ToLowerInvariant() : null;
    }

    /// <summary>When the running binaries were written (the server assembly's file time).</summary>
    private static DateTimeOffset? Built()
    {
        try
        {
            string path = typeof(VersionRoutes).Assembly.Location;
            return path.Length > 0 ? File.GetLastWriteTimeUtc(path) : null;
        }
        catch (IOException)
        {
            return null;
        }
    }

    /// <summary>Whether <c>POST /amql/update</c> can rebuild and replace this server: its prep publishes for
    /// linux-arm64 with bash, so only there; null when it can, else why not.</summary>
    internal static string? CannotUpdate() =>
        !OperatingSystem.IsLinux() ? "a server updates itself only on Linux; rebuild and restart it by hand"
        : RuntimeInformation.OSArchitecture != Architecture.Arm64 ? "a server updates itself only on linux-arm64 (the build it publishes)"
        : null;

    public static JsonObject Describe()
    {
        string? repo = Repo();
        string? cannot = CannotUpdate();
        return new JsonObject
        {
            ["version"] = Version,
            ["commit"] = Commit,
            ["commit_short"] = Commit is { } c ? c[..Math.Min(7, c.Length)] : null,
            ["build"] = SelfUpdate.Build,
            ["built"] = Built()?.ToString("O", CultureInfo.InvariantCulture),
            ["started"] = SelfUpdate.Started,
            ["runtime"] = RuntimeInformation.FrameworkDescription,
            ["os"] = RuntimeInformation.OSDescription,
            ["architecture"] = RuntimeInformation.OSArchitecture.ToString().ToLowerInvariant(),
            ["update"] = new JsonObject
            {
                ["repo"] = repo,
                ["ref"] = Ref(),
                ["can_check"] = repo is not null,
                ["can_update"] = cannot is null && repo is not null,
                ["reason"] = cannot ?? (repo is null ? "the server does not know the AMQL checkout it was built from (AMQL_REPO_DIR)" : null),
                ["phase"] = SelfUpdate.Status()?["phase"]?.GetValue<string>() ?? "idle",
                ["last_check"] = _lastCheck?.DeepClone(),
            },
        };
    }

    /// <summary>The checkout this server updates from: AMQL_REPO_DIR, else the one its stage was built from
    /// (<c>build-info.json</c> beside the binaries), else the git checkout the binaries sit in (a developer's build).</summary>
    internal static string? Repo()
    {
        if (Environment.GetEnvironmentVariable("AMQL_REPO_DIR") is { Length: > 0 } env)
        {
            return env;
        }
        if (BuildInfo()?["repo"]?.GetValue<string>() is { Length: > 0 } staged && Directory.Exists(staged))
        {
            return staged;
        }
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            if (Directory.Exists(Path.Combine(dir.FullName, ".git")) || File.Exists(Path.Combine(dir.FullName, ".git")))
            {
                return dir.FullName;
            }
        }
        return null;
    }

    /// <summary>The branch to compare with: the one the stage was built from, else <c>main</c>.</summary>
    internal static string Ref() => BuildInfo()?["ref"]?.GetValue<string>() is { Length: > 0 } r ? r : "main";

    private static JsonObject? BuildInfo()
    {
        try
        {
            string marker = Path.Combine(AppContext.BaseDirectory, "build-info.json");
            return File.Exists(marker) ? JsonNode.Parse(File.ReadAllText(marker)) as JsonObject : null;
        }
        catch (Exception e) when (e is IOException or JsonException or InvalidOperationException)
        {
            return null;
        }
    }

    /// <summary>
    /// Fetches <paramref name="branch"/> from <c>origin</c> into <paramref name="repo"/> (only <c>FETCH_HEAD</c> and the
    /// remote-tracking ref move; the working tree and branches are untouched) and compares it with <paramref name="current"/>:
    /// <c>behind</c>, the branch's commits this build lacks (the newest 20 listed); <c>ahead</c>, this build's commits the
    /// branch lacks. Never throws for a git failure: it answers <c>error</c> instead.
    /// </summary>
    internal static async Task<JsonObject> CheckAsync(string repo, string branch, string? current, CancellationToken cancel)
    {
        var answer = new JsonObject
        {
            ["repo"] = repo,
            ["ref"] = branch,
            ["current"] = current,
            ["checked"] = DateTimeOffset.UtcNow.ToString("O", CultureInfo.InvariantCulture),
        };
        var fetch = await Git(repo, cancel, "fetch", "--quiet", "origin", branch);
        if (fetch.Code != 0)
        {
            answer["error"] = $"git fetch origin {branch} failed: {Last(fetch.Error)}";
            return answer;
        }
        var latest = await Git(repo, cancel, "rev-parse", "FETCH_HEAD");
        string head = latest.Output.Trim();
        answer["latest"] = head;
        answer["latest_short"] = head.Length >= 7 ? head[..7] : head;
        if (current is null)
        {
            answer["available"] = null;
            answer["error"] = "this build does not carry the commit it was built from, so it cannot be compared";
            return answer;
        }
        var known = await Git(repo, cancel, "cat-file", "-e", current + "^{commit}");
        if (known.Code != 0)
        {
            answer["available"] = !head.StartsWith(current, StringComparison.OrdinalIgnoreCase);
            answer["error"] = $"the checkout does not hold this build's commit {current[..Math.Min(7, current.Length)]}, so how far apart they are is unknown";
            return answer;
        }
        int behind = int.Parse((await Git(repo, cancel, "rev-list", "--count", $"{current}..{head}")).Output.Trim(), CultureInfo.InvariantCulture);
        int ahead = int.Parse((await Git(repo, cancel, "rev-list", "--count", $"{head}..{current}")).Output.Trim(), CultureInfo.InvariantCulture);
        answer["behind"] = behind;
        answer["ahead"] = ahead;
        answer["available"] = behind > 0;
        var commits = new JsonArray();
        if (behind > 0)
        {
            var log = await Git(repo, cancel, "log", "-n", "20", "--format=%H%x09%cI%x09%s", $"{current}..{head}");
            foreach (string line in log.Output.Split('\n', StringSplitOptions.RemoveEmptyEntries))
            {
                var parts = line.TrimEnd('\r').Split('\t', 3);
                if (parts.Length == 3)
                {
                    commits.Add(new JsonObject { ["commit"] = parts[0], ["date"] = parts[1], ["subject"] = parts[2] });
                }
            }
        }
        answer["commits"] = commits;
        return answer;
    }

    private static string Last(string text) =>
        text.Split('\n', StringSplitOptions.RemoveEmptyEntries).Select(l => l.Trim()).LastOrDefault(l => l.Length > 0) ?? "(no output)";

    private static async Task<(int Code, string Output, string Error)> Git(string repo, CancellationToken cancel, params string[] args)
    {
        var psi = new ProcessStartInfo
        {
            FileName = "git",
            WorkingDirectory = repo,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
        };
        psi.ArgumentList.Add("-C");
        psi.ArgumentList.Add(repo);
        foreach (string a in args)
        {
            psi.ArgumentList.Add(a);
        }
        // A fetch that needs credentials fails rather than waiting for someone to type them.
        psi.Environment["GIT_TERMINAL_PROMPT"] = "0";
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(cancel);
        timeout.CancelAfter(TimeSpan.FromSeconds(90));
        try
        {
            using var p = Process.Start(psi)!;
            var output = p.StandardOutput.ReadToEndAsync(timeout.Token);
            var error = p.StandardError.ReadToEndAsync(timeout.Token);
            try
            {
                await p.WaitForExitAsync(timeout.Token);
            }
            catch (OperationCanceledException)
            {
                try
                {
                    p.Kill(entireProcessTree: true);
                }
                catch (InvalidOperationException)
                {
                }
                return (-1, "", cancel.IsCancellationRequested ? "cancelled" : "git did not finish within 90 s");
            }
            return (p.ExitCode, await output, await error);
        }
        catch (System.ComponentModel.Win32Exception e)
        {
            return (-1, "", $"git could not be run: {e.Message}");
        }
    }
}
