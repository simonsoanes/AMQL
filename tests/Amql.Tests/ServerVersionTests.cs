using System.Diagnostics;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json.Nodes;
using Amql.Gui.Services;
using Amql.Inference;
using Amql.Server;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;

namespace Amql.Tests;

/// <summary>
/// A server's version and its update check (docs/cluster-update.md, "Versions and update checks"): the commit read
/// from the build, the comparison with a branch fetched from a throwaway origin (behind, ahead, the newer commits, a
/// commit the checkout does not hold, a fetch that fails), and the routes as Studio's client reads them. On the CPU,
/// with git; no network.
/// </summary>
public sealed class ServerVersionTests : IDisposable
{
    private readonly TempDir _work = new();

    public void Dispose()
    {
        // git writes its objects read-only, which Windows will not delete.
        foreach (string file in Directory.EnumerateFiles(_work.Path, "*", SearchOption.AllDirectories))
        {
            File.SetAttributes(file, FileAttributes.Normal);
        }
        _work.Dispose();
    }

    private static string Git(string dir, params string[] args)
    {
        var psi = new ProcessStartInfo("git") { RedirectStandardOutput = true, RedirectStandardError = true, UseShellExecute = false };
        foreach (string a in new[] { "-C", dir, "-c", "user.name=test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false" }.Concat(args))
        {
            psi.ArgumentList.Add(a);
        }
        using var p = Process.Start(psi)!;
        string output = p.StandardOutput.ReadToEnd();
        string error = p.StandardError.ReadToEnd();
        p.WaitForExit();
        Assert.True(p.ExitCode == 0, $"git {string.Join(' ', args)}: {error}");
        return output.Trim();
    }

    private string Commit(string dir, string subject)
    {
        File.AppendAllText(Path.Combine(dir, "file.txt"), subject + "\n");
        Git(dir, "add", "file.txt");
        Git(dir, "commit", "-q", "-m", subject);
        return Git(dir, "rev-parse", "HEAD");
    }

    /// <summary>An origin, the checkout a server builds from, and another clone that pushes newer commits.</summary>
    private (string Checkout, string Other, string Built) Repos()
    {
        string origin = Path.Combine(_work.Path, "origin.git");
        string checkout = Path.Combine(_work.Path, "checkout");
        string other = Path.Combine(_work.Path, "other");
        Directory.CreateDirectory(origin);
        Git(origin, "init", "-q", "--bare", "-b", "main");
        Directory.CreateDirectory(checkout);
        Git(checkout, "init", "-q", "-b", "main");
        Git(checkout, "remote", "add", "origin", origin);
        string built = Commit(checkout, "the build the server runs");
        Git(checkout, "push", "-q", "origin", "main");
        Git(_work.Path, "clone", "-q", origin, other);
        return (checkout, other, built);
    }

    [Theory]
    [InlineData("1.0.0+0c53da4459a32ee1a9b1b22cd960d4c89e231f6d", "0c53da4459a32ee1a9b1b22cd960d4c89e231f6d")]
    [InlineData("1.0.0+0C53DA4", "0c53da4")]
    [InlineData("1.0.0", null)]
    [InlineData("1.0.0+local", null)]
    [InlineData("unknown", null)]
    public void The_commit_is_read_from_the_build(string build, string? commit) =>
        Assert.Equal(commit, VersionRoutes.CommitOf(build));

    [Fact]
    public async Task A_branch_with_newer_commits_is_behind_and_lists_them()
    {
        var (checkout, other, built) = Repos();
        Commit(other, "first newer");
        string latest = Commit(other, "second newer");
        Git(other, "push", "-q", "origin", "main");

        var check = await VersionRoutes.CheckAsync(checkout, "main", built, CancellationToken.None);

        Assert.Null(check["error"]);
        Assert.Equal(latest, (string?)check["latest"]);
        Assert.Equal(2, (int?)check["behind"]);
        Assert.Equal(0, (int?)check["ahead"]);
        Assert.True((bool?)check["available"]);
        var subjects = check["commits"]!.AsArray().Select(c => (string?)c!["subject"]).ToList();
        Assert.Equal(["second newer", "first newer"], subjects);
        // Only the fetch happened: the checkout's own branch did not move.
        Assert.Equal(built, Git(checkout, "rev-parse", "HEAD"));
    }

    [Fact]
    public async Task A_build_at_the_branch_is_up_to_date_and_one_ahead_says_so()
    {
        var (checkout, _, built) = Repos();
        var same = await VersionRoutes.CheckAsync(checkout, "main", built, CancellationToken.None);
        Assert.Equal(0, (int?)same["behind"]);
        Assert.False((bool?)same["available"]);
        Assert.Empty(same["commits"]!.AsArray());

        string local = Commit(checkout, "not pushed yet");
        var ahead = await VersionRoutes.CheckAsync(checkout, "main", local, CancellationToken.None);
        Assert.Equal(0, (int?)ahead["behind"]);
        Assert.Equal(1, (int?)ahead["ahead"]);
        Assert.False((bool?)ahead["available"]);
    }

    [Fact]
    public async Task A_commit_the_checkout_does_not_hold_or_a_failed_fetch_is_an_error_not_a_throw()
    {
        var (checkout, _, _) = Repos();
        var unknown = await VersionRoutes.CheckAsync(checkout, "main", "1234567890abcdef1234567890abcdef12345678", CancellationToken.None);
        Assert.Contains("does not hold", (string?)unknown["error"]);
        Assert.True((bool?)unknown["available"]);
        Assert.Null(unknown["behind"]);

        var missing = await VersionRoutes.CheckAsync(checkout, "no-such-branch", "1234567", CancellationToken.None);
        Assert.Contains("git fetch origin no-such-branch failed", (string?)missing["error"]);
        Assert.Null(missing["latest"]);
    }

    [Fact]
    public async Task The_routes_answer_the_version_and_a_check_as_Studio_reads_them()
    {
        var (checkout, other, _) = Repos();
        Commit(other, "newer");
        Git(other, "push", "-q", "origin", "main");

        var registry = new ModelRegistry(new LocalModelLoader(warm: false));
        await using var app = ServerApp.Build(registry, new ServerSettings(ApiKey: "k", DefaultMaxTokens: 2));
        app.Urls.Add("http://127.0.0.1:0");
        await app.StartAsync();
        string url = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        var client = new ServerClient(url, "k");

        var version = await client.GetVersionAsync();
        Assert.True(version.Ok, version.Error);
        Assert.True(version.Value!.Reported);
        Assert.Equal(SelfUpdate.Build, version.Value.Build);
        Assert.Equal(VersionRoutes.Commit, version.Value.Commit);
        Assert.NotNull(version.Value.Started);
        Assert.Equal("idle", version.Value.Phase);
        Assert.Equal(OperatingSystem.IsLinux() && System.Runtime.InteropServices.RuntimeInformation.OSArchitecture ==
                     System.Runtime.InteropServices.Architecture.Arm64 && version.Value.Repo is not null, version.Value.CanUpdate);
        Assert.StartsWith(VersionRoutes.Version, version.Value.Describe());

        // The key is needed, as for every /amql route.
        Assert.Equal(401, (await new ServerClient(url, "wrong").GetVersionAsync()).Status);

        // A check against the throwaway checkout (this test build's commit is not in it).
        using var http = new HttpClient();
        using var request = new HttpRequestMessage(HttpMethod.Post, url + "/amql/update/check")
        {
            Content = new StringContent(new JsonObject { ["repo"] = checkout }.ToJsonString(), Encoding.UTF8, "application/json"),
        };
        request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", "k");
        using var response = await http.SendAsync(request);
        string text = await response.Content.ReadAsStringAsync();
        Assert.True(response.IsSuccessStatusCode, text);
        var check = VersionJson.Check(JsonNode.Parse(text)!.AsObject());
        Assert.Equal("main", check.Ref);
        Assert.Equal(Git(checkout, "rev-parse", "origin/main"), check.Latest);
        if (VersionRoutes.Commit is not null)
        {
            Assert.True(check.Available);
            Assert.Contains("does not hold", check.Error);
        }

        // The last check is kept with the version.
        var again = await client.GetVersionAsync();
        Assert.Equal(check.Latest, again.Value!.LastCheck?.Latest);

        // A checkout that is not there is refused before git runs.
        using var bad = new HttpRequestMessage(HttpMethod.Post, url + "/amql/update/check")
        {
            Content = new StringContent("""{"repo":"Z:\\no\\such\\checkout"}""", Encoding.UTF8, "application/json"),
        };
        bad.Headers.Authorization = new AuthenticationHeaderValue("Bearer", "k");
        using var refused = await http.SendAsync(bad);
        Assert.Equal(400, (int)refused.StatusCode);
        await registry.DisposeAsync();
    }

    [Fact]
    public void Studio_words_a_check()
    {
        var behind = new UpdateCheck("main", "aaaaaaaa", "bbbbbbbbb", 3, 0, true, [], null, null);
        Assert.Equal("3 newer commits on origin/main (bbbbbbb)", behind.Describe());
        var current = new UpdateCheck("main", "aaaaaaaa", "aaaaaaaa", 0, 2, false, [], null, null);
        Assert.Equal("Up to date with origin/main; this build has 2 commits origin/main does not", current.Describe());
        var failed = new UpdateCheck("main", null, null, null, null, null, [], null, "git fetch origin main failed: no network");
        Assert.Equal("git fetch origin main failed: no network", failed.Describe());

        var old = VersionJson.FromHealth(new JsonObject { ["build"] = "1.0.0+0c53da4459a3", ["started"] = "2026-12-13T00:00:51Z" });
        Assert.False(old.Reported);
        Assert.False(old.CanCheck);
        Assert.Equal("0c53da4", old.CommitShort);
        Assert.Contains("older build", old.Describe());
    }
}
