using System.Collections.Concurrent;
using System.Net;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace Amql.Hf.Datasets;

/// <summary>
/// A Hugging Face dataset as typed: <c>hf://datasets/owner/name[@revision][/path-or-glob][?config=…&amp;split=…]</c>,
/// or its page's address (<c>https://huggingface.co/datasets/owner/name</c>, with <c>/tree/&lt;rev&gt;/&lt;dir&gt;</c>,
/// <c>/blob/…</c> or <c>/resolve/…</c>). A revision holding a slash is written escaped (<c>@refs%2Fconvert%2Fparquet</c>).
/// </summary>
public sealed record HfDatasetRef(string Repo, string Revision = "main", string? Path = null, string? Config = null, string? Split = null)
{
    public const string Scheme = "hf://datasets/";

    private static readonly Regex RepoPart = new(@"^[A-Za-z0-9][\w.\-]*$", RegexOptions.CultureInvariant);

    /// <summary>The reference written out as <c>hf://datasets/…</c>, the form the inputs lists keep.</summary>
    public string Spec
    {
        get
        {
            var sb = new StringBuilder(Scheme).Append(Repo);
            if (Revision != "main")
            {
                sb.Append('@').Append(Revision.Replace("%", "%25").Replace("/", "%2F"));
            }
            if (!string.IsNullOrEmpty(Path))
            {
                sb.Append('/').Append(Path);
            }
            var query = new List<string>();
            if (!string.IsNullOrEmpty(Config)) query.Add("config=" + Uri.EscapeDataString(Config));
            if (!string.IsNullOrEmpty(Split)) query.Add("split=" + Uri.EscapeDataString(Split));
            if (query.Count > 0)
            {
                sb.Append('?').Append(string.Join('&', query));
            }
            return sb.ToString();
        }
    }

    public string PageUrl => "https://huggingface.co/datasets/" + Repo;

    public override string ToString() => Spec;

    /// <summary>The dataset a text names, or null when it names none (a local path, say).</summary>
    public static HfDatasetRef? TryParse(string? text)
    {
        string s = (text ?? "").Trim();
        if (s.Length == 0)
        {
            return null;
        }
        string? query = null;
        if (s.StartsWith(Scheme, StringComparison.OrdinalIgnoreCase))
        {
            s = s[Scheme.Length..];
            int q = s.IndexOf('?');
            if (q >= 0)
            {
                query = s[(q + 1)..];
                s = s[..q];
            }
            var parts = s.Split('/');
            if (parts.Length < 2)
            {
                return null;
            }
            string owner = parts[0], name = parts[1], revision = "main";
            int at = name.IndexOf('@');
            if (at >= 0)
            {
                revision = Uri.UnescapeDataString(name[(at + 1)..]);
                name = name[..at];
            }
            if (!RepoPart.IsMatch(owner) || !RepoPart.IsMatch(name) || revision.Length == 0)
            {
                return null;
            }
            string? path = parts.Length > 2 ? string.Join('/', parts[2..]).Trim('/') : null;
            return WithQuery(new HfDatasetRef($"{owner}/{name}", revision, string.IsNullOrEmpty(path) ? null : path), query);
        }
        foreach (var host in new[] { "https://huggingface.co/datasets/", "http://huggingface.co/datasets/", "https://hf.co/datasets/", "huggingface.co/datasets/" })
        {
            if (!s.StartsWith(host, StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }
            s = s[host.Length..];
            int q = s.IndexOfAny(['?', '#']);
            if (q >= 0)
            {
                query = s[q] == '?' ? s[(q + 1)..].Split('#')[0] : null;
                s = s[..q];
            }
            var parts = s.Split('/', StringSplitOptions.RemoveEmptyEntries);
            if (parts.Length < 2 || !RepoPart.IsMatch(parts[0]) || !RepoPart.IsMatch(parts[1]))
            {
                return null;
            }
            string revision = "main";
            string? path = null;
            if (parts.Length >= 4 && parts[2] is "tree" or "blob" or "resolve")
            {
                revision = Uri.UnescapeDataString(parts[3]);
                path = parts.Length > 4 ? string.Join('/', parts[4..].Select(Uri.UnescapeDataString)) : null;
            }
            // The viewer's address (…/viewer/<config>/<split>) chooses a config and a split.
            if (parts.Length >= 3 && parts[2] == "viewer")
            {
                var r = new HfDatasetRef($"{parts[0]}/{parts[1]}", "main", null, parts.Length > 3 ? parts[3] : null, parts.Length > 4 ? parts[4] : null);
                return WithQuery(r, query);
            }
            return WithQuery(new HfDatasetRef($"{parts[0]}/{parts[1]}", revision, path), query);
        }
        return null;
    }

    private static HfDatasetRef WithQuery(HfDatasetRef r, string? query)
    {
        if (string.IsNullOrEmpty(query))
        {
            return r;
        }
        foreach (var pair in query.Split('&', StringSplitOptions.RemoveEmptyEntries))
        {
            int eq = pair.IndexOf('=');
            string key = (eq < 0 ? pair : pair[..eq]).ToLowerInvariant();
            string value = eq < 0 ? "" : Uri.UnescapeDataString(pair[(eq + 1)..].Replace('+', ' '));
            r = key switch
            {
                "config" or "subset" or "name" => r with { Config = value.Length == 0 ? null : value },
                "split" => r with { Split = value.Length == 0 ? null : value },
                "revision" => r with { Revision = value.Length == 0 ? "main" : value },
                _ => r,
            };
        }
        return r;
    }

    /// <summary>True for a revision that is a commit (40 hex digits): what a resolved file is pinned to.</summary>
    public bool IsPinned => Revision.Length == 40 && Revision.All(Uri.IsHexDigit);
}

/// <summary>One file of a dataset at a commit: what an input expands to. <see cref="Id"/> is the input's name from then
/// on (in a run's manifest, the tokenizer's record of its data), so a resume reads exactly these bytes.</summary>
public sealed record HfDataFile(string Repo, string Commit, string Path, long Size)
{
    public string Id => $"{HfDatasetRef.Scheme}{Repo}@{Commit}/{Path}";
}

/// <summary>A config of a dataset and its splits, each with its files' count and size.</summary>
public sealed record HfConfigInfo(string Name, bool IsDefault, IReadOnlyList<HfSplitInfo> Splits);

public sealed record HfSplitInfo(string Name, int Files, long Bytes);

/// <summary>What a dataset offers: its commit, configs and splits, and where their files come from.</summary>
public sealed class HfDatasetInfo
{
    public required string Repo { get; init; }
    public required string Commit { get; init; }
    public required IReadOnlyList<HfConfigInfo> Configs { get; init; }

    /// <summary>"files" (the repository's own data files) or "parquet export" (the Hub's converted copy).</summary>
    public required string Source { get; init; }

    public bool Gated { get; init; }
    public IReadOnlyList<string> Notes { get; init; } = [];
}

/// <summary>What an input of a dataset resolved to: the files, in order, and anything worth saying about them.</summary>
public sealed class HfResolution
{
    public required HfDatasetRef Ref { get; init; }
    public required IReadOnlyList<HfDataFile> Files { get; init; }
    public string? Config { get; init; }
    public IReadOnlyList<string> Splits { get; init; } = [];
    public IReadOnlyList<string> Notes { get; init; } = [];
    public long Bytes => Files.Sum(f => f.Size);
}

/// <summary>A dataset the Hub refused or that has no data this can read; the message says what to do.</summary>
public sealed class HfDatasetException(string message, Exception? inner = null) : IOException(message, inner);

/// <summary>
/// Hugging Face datasets as inputs, read where they are: an input naming a dataset resolves (one listing of the
/// repository at a commit) to its data files, and each file is read over HTTP range requests as it is consumed, so
/// nothing is downloaded to disk first.
/// <para>Which files: a path or glob names them (<c>*</c> within a folder, <c>**</c> across folders); otherwise the
/// config and split choose them, from the dataset card's <c>configs</c>, or for a repository without them from the files'
/// names (<c>train</c>, <c>validation</c>/<c>valid</c>/<c>dev</c>/<c>val</c>, <c>test</c>/<c>eval</c>). With no split
/// given, <c>train</c> when there is one, else every split. A dataset with no file this reads (Parquet, JSONL, JSON,
/// CSV, TSV, text, each but Parquet also gzipped) falls back on the Hub's Parquet export (<c>refs/convert/parquet</c>).</para>
/// <para>A token for gated or private datasets: <c>HF_TOKEN</c>, <c>HUGGING_FACE_HUB_TOKEN</c> or the file
/// <c>huggingface-cli login</c> writes. <c>HF_ENDPOINT</c> changes the Hub's address.</para>
/// </summary>
public static class HfDatasets
{
    private static readonly string[] DataExtensions = [".parquet", ".jsonl", ".ndjson", ".json", ".csv", ".tsv", ".txt"];

    private static readonly HashSet<string> MetadataFiles = new(StringComparer.OrdinalIgnoreCase)
    {
        "dataset_info.json", "dataset_infos.json", "dataset_dict.json", "state.json", "config.json", "croissant.json",
    };

    private static readonly (string Split, string[] Words)[] SplitWords =
    [
        ("train", ["train", "training"]),
        ("validation", ["validation", "valid", "dev", "val"]),
        ("test", ["test", "testing", "eval", "evaluation"]),
    ];

    private static readonly object Gate = new();
    private static HttpClient? s_http;
    private static HttpMessageHandler? s_handler;
    private static readonly ConcurrentDictionary<string, long> Sizes = new(StringComparer.Ordinal);
    private static readonly ConcurrentDictionary<string, HfResolution> Resolved = new(StringComparer.Ordinal);
    private static readonly ConcurrentDictionary<string, string> Redirects = new(StringComparer.Ordinal);

    /// <summary>The Hub: <c>HF_ENDPOINT</c>, else https://huggingface.co.</summary>
    public static string Endpoint => (Environment.GetEnvironmentVariable("HF_ENDPOINT") is { Length: > 0 } e ? e : "https://huggingface.co").TrimEnd('/');

    /// <summary>The Hub's dataset viewer service (for the Parquet export).</summary>
    internal static string ViewerEndpoint { get; set; } = "https://datasets-server.huggingface.co";

    /// <summary>For the tests: every request goes to <paramref name="handler"/> (null: the network again), and what was
    /// learned of datasets is forgotten.</summary>
    internal static void UseHandler(HttpMessageHandler? handler)
    {
        lock (Gate)
        {
            s_handler = handler;
            s_http = null;
        }
        Sizes.Clear();
        Resolved.Clear();
        Redirects.Clear();
    }

    internal static HttpClient Http
    {
        get
        {
            lock (Gate)
            {
                if (s_http is null)
                {
                    var client = s_handler is { } h
                        ? new HttpClient(h, disposeHandler: false)
                        : new HttpClient(new SocketsHttpHandler
                        {
                            AutomaticDecompression = DecompressionMethods.None,
                            PooledConnectionLifetime = TimeSpan.FromMinutes(5),
                            ConnectTimeout = TimeSpan.FromSeconds(30),
                        });
                    client.Timeout = Timeout.InfiniteTimeSpan;
                    client.DefaultRequestHeaders.UserAgent.ParseAdd("amql/0.x");
                    s_http = client;
                }
                return s_http;
            }
        }
    }

    private static readonly AsyncLocal<string?> s_token = new();

    /// <summary>The token sent to the Hub: the one <see cref="UseToken"/> set for this flow of work, else this machine's
    /// (<see cref="HfDownloader.ResolveToken"/>); null for none.</summary>
    public static string? Token() => s_token.Value ?? HfDownloader.ResolveToken();

    /// <summary>
    /// Sends <paramref name="token"/> to the Hub, in place of this machine's, for the work done until the result is
    /// disposed (this async flow and the tasks it starts): how a server looks up a dataset with the token a client sent.
    /// The token is held in memory only. Null or empty changes nothing.
    /// </summary>
    public static IDisposable UseToken(string? token)
    {
        string? before = s_token.Value;
        if (!string.IsNullOrWhiteSpace(token))
        {
            s_token.Value = token.Trim();
        }
        return new Restore(() => s_token.Value = before);
    }

    private sealed class Restore(Action undo) : IDisposable
    {
        public void Dispose() => undo();
    }

    /// <summary>What resolutions are cached under: the spec, and which token read it (a gated dataset one token can
    /// read is not answered from the cache to another).</summary>
    private static string CacheKey(string spec) =>
        Token() is { } t ? spec + "\n" + Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(System.Text.Encoding.UTF8.GetBytes(t)))[..16] : spec;

    /// <summary>Whether a text names a dataset (or one file of one) rather than a local path.</summary>
    public static bool IsDataset(string? input) => HfDatasetRef.TryParse(input) is not null;

    // ── resolving ────────────────────────────────────────────────────────

    /// <summary>
    /// The files an input names, in order. A file already pinned to a commit (what a resolution gives) is returned as
    /// it is, with no request. Throws <see cref="HfDatasetException"/> with the reason in words.
    /// </summary>
    public static HfResolution Resolve(string input, CancellationToken cancel = default)
    {
        var r = HfDatasetRef.TryParse(input) ?? throw new HfDatasetException($"{input} does not name a Hugging Face dataset (hf://datasets/owner/name)");
        if (r.IsPinned && r.Path is { } p && !HasGlob(p) && IsDataFile(p) && r.Config is null && r.Split is null)
        {
            var file = new HfDataFile(r.Repo, r.Revision, p, Sizes.TryGetValue($"{HfDatasetRef.Scheme}{r.Repo}@{r.Revision}/{p}", out long known) ? known : -1);
            return new HfResolution { Ref = r, Files = [file] };
        }
        string key = CacheKey(r.Spec);
        if (Resolved.TryGetValue(key, out var cached))
        {
            return cached;
        }
        var result = ResolveCore(r, cancel);
        foreach (var f in result.Files)
        {
            Sizes[f.Id] = f.Size;
        }
        Resolved[key] = result;
        return result;
    }

    /// <summary>The configs and splits a dataset offers, for choosing among them.</summary>
    public static HfDatasetInfo Describe(string input, CancellationToken cancel = default)
    {
        var r = HfDatasetRef.TryParse(input) ?? throw new HfDatasetException($"{input} does not name a Hugging Face dataset (owner/name)");
        var repo = LoadRevision(r, cancel);
        var configs = CardConfigs(repo);
        if (configs.Count > 0)
        {
            return new HfDatasetInfo
            {
                Repo = r.Repo, Commit = repo.Sha, Source = "files", Gated = repo.Gated,
                Configs = configs.Select(c => new HfConfigInfo(c.Name, c.IsDefault,
                    c.Splits.Select(s =>
                    {
                        var files = Match(repo.Files, s.Patterns);
                        return new HfSplitInfo(s.Split, files.Count, files.Sum(f => f.Size));
                    }).ToList())).ToList(),
            };
        }
        var inferred = InferSplits(repo.Files);
        if (inferred.Count > 0)
        {
            return new HfDatasetInfo
            {
                Repo = r.Repo, Commit = repo.Sha, Source = "files", Gated = repo.Gated,
                Configs = [new HfConfigInfo("default", true, inferred.Select(s => new HfSplitInfo(s.Key, s.Value.Count, s.Value.Sum(f => f.Size))).ToList())],
            };
        }
        var export = LoadExport(r, cancel);
        return new HfDatasetInfo
        {
            Repo = r.Repo, Commit = export.Commit, Source = "parquet export", Gated = repo.Gated, Notes = export.Notes,
            Configs = export.Files.GroupBy(f => f.Config).Select((g, i) => new HfConfigInfo(g.Key, i == 0,
                g.GroupBy(f => f.Split).Select(s => new HfSplitInfo(s.Key, s.Count(), s.Sum(f => f.File.Size))).ToList())).ToList(),
        };
    }

    private static HfResolution ResolveCore(HfDatasetRef r, CancellationToken cancel)
    {
        var repo = LoadRevision(r, cancel);
        if (r.Path is { } path)
        {
            List<HfDataFile> files;
            if (HasGlob(path))
            {
                files = Match(repo.Files, [path]);
            }
            else if (repo.Files.FirstOrDefault(f => f.Path == path) is { } one)
            {
                files = [one];
            }
            else
            {
                string dir = path.TrimEnd('/') + "/";
                files = repo.Files.Where(f => f.Path.StartsWith(dir, StringComparison.Ordinal) && IsDataFile(f.Path)).ToList();
            }
            if (files.Count == 0)
            {
                throw new HfDatasetException($"{r.Repo} has no data file at {path} (revision {r.Revision}). " +
                                             $"Files are read from Parquet, JSONL, JSON, CSV, TSV and text; see {r.PageUrl}/tree/{Uri.EscapeDataString(r.Revision)}");
            }
            return new HfResolution { Ref = r, Files = files };
        }

        var configs = CardConfigs(repo);
        if (configs.Count > 0)
        {
            var config = r.Config is { } wanted
                ? configs.FirstOrDefault(c => c.Name == wanted) ?? throw new HfDatasetException(
                    $"{r.Repo} has no config '{wanted}'; it has {string.Join(", ", configs.Select(c => c.Name))}")
                : configs.FirstOrDefault(c => c.IsDefault) ?? configs.FirstOrDefault(c => c.Name == "default") ?? configs[0];
            var splits = PickSplits(config.Splits.Select(s => s.Split).ToList(), r.Split, r.Repo, config.Name);
            var files = new List<HfDataFile>();
            foreach (var split in splits)
            {
                foreach (var f in Match(repo.Files, config.Splits.Where(s => s.Split == split).SelectMany(s => s.Patterns).ToList()))
                {
                    if (!files.Contains(f))
                    {
                        files.Add(f);
                    }
                }
            }
            if (files.Count > 0)
            {
                return new HfResolution { Ref = r, Files = files, Config = config.Name, Splits = splits };
            }
        }
        else if (r.Config is null or "default")
        {
            var inferred = InferSplits(repo.Files);
            if (inferred.Count > 0)
            {
                var splits = PickSplits(inferred.Keys.ToList(), r.Split, r.Repo, "default");
                return new HfResolution
                {
                    Ref = r, Files = splits.SelectMany(s => inferred[s]).ToList(), Config = "default", Splits = splits,
                };
            }
        }

        // No file this reads (a loading script, archives, Arrow): the Hub's Parquet export.
        var export = LoadExport(r, cancel);
        var names = export.Files.Select(f => f.Config).Distinct().ToList();
        string configName = r.Config is { } c
            ? names.Contains(c) ? c : throw new HfDatasetException($"{r.Repo} has no config '{c}' in its Parquet export; it has {string.Join(", ", names)}")
            : names.Contains("default") ? "default" : names[0];
        var exportSplits = PickSplits(export.Files.Where(f => f.Config == configName).Select(f => f.Split).Distinct().ToList(), r.Split, r.Repo, configName);
        return new HfResolution
        {
            Ref = r,
            Config = configName,
            Splits = exportSplits,
            Files = export.Files.Where(f => f.Config == configName && exportSplits.Contains(f.Split)).Select(f => f.File).ToList(),
            Notes = ["read from the Hub's Parquet export (refs/convert/parquet): the repository holds no data file this reads", .. export.Notes],
        };
    }

    private static List<string> PickSplits(List<string> available, string? wanted, string repo, string config)
    {
        if (available.Count == 0)
        {
            throw new HfDatasetException($"{repo} (config {config}) lists no splits");
        }
        if (wanted is not null)
        {
            var asked = wanted.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).ToList();
            foreach (var s in asked)
            {
                if (!available.Contains(s))
                {
                    throw new HfDatasetException($"{repo} (config {config}) has no split '{s}'; it has {string.Join(", ", available)}");
                }
            }
            return asked;
        }
        return available.Contains("train") ? ["train"] : available.Distinct().ToList();
    }

    // ── the repository ───────────────────────────────────────────────────

    private sealed record RepoListing(string Sha, List<HfDataFile> Files, JsonElement? Card, bool Gated);

    private sealed record CardConfig(string Name, bool IsDefault, List<(string Split, List<string> Patterns)> Splits);

    private static RepoListing LoadRevision(HfDatasetRef r, CancellationToken cancel)
    {
        string url = $"{Endpoint}/api/datasets/{r.Repo}/revision/{Uri.EscapeDataString(r.Revision)}";
        using var doc = GetJson(url, r, cancel);
        var root = doc.RootElement;
        string sha = root.TryGetProperty("sha", out var s) && s.ValueKind == JsonValueKind.String ? s.GetString()! : r.Revision;
        bool gated = root.TryGetProperty("gated", out var g) && g.ValueKind == JsonValueKind.String;
        var files = new List<HfDataFile>();
        if (root.TryGetProperty("siblings", out var siblings) && siblings.ValueKind == JsonValueKind.Array)
        {
            foreach (var f in siblings.EnumerateArray())
            {
                string name = f.GetProperty("rfilename").GetString()!;
                long size = f.TryGetProperty("size", out var z) && z.ValueKind == JsonValueKind.Number ? z.GetInt64()
                    : f.TryGetProperty("lfs", out var lfs) && lfs.ValueKind == JsonValueKind.Object && lfs.TryGetProperty("size", out var ls) ? ls.GetInt64()
                    : -1;
                files.Add(new HfDataFile(r.Repo, sha, name, size));
            }
        }
        files.Sort((a, b) => string.CompareOrdinal(a.Path, b.Path));
        JsonElement? card = root.TryGetProperty("cardData", out var c) && c.ValueKind == JsonValueKind.Object ? c.Clone() : null;
        return new RepoListing(sha, files, card, gated);
    }

    private static List<CardConfig> CardConfigs(RepoListing repo)
    {
        var list = new List<CardConfig>();
        if (repo.Card is not { } card || !card.TryGetProperty("configs", out var configs) || configs.ValueKind != JsonValueKind.Array)
        {
            return list;
        }
        foreach (var c in configs.EnumerateArray())
        {
            if (c.ValueKind != JsonValueKind.Object)
            {
                continue;
            }
            string name = c.TryGetProperty("config_name", out var n) && n.ValueKind == JsonValueKind.String ? n.GetString()! : "default";
            bool isDefault = c.TryGetProperty("default", out var d) && d.ValueKind == JsonValueKind.True;
            var splits = new List<(string, List<string>)>();
            if (c.TryGetProperty("data_files", out var df))
            {
                switch (df.ValueKind)
                {
                    case JsonValueKind.String:
                        splits.Add(("train", [df.GetString()!]));
                        break;
                    case JsonValueKind.Array:
                        var loose = new List<string>();
                        foreach (var item in df.EnumerateArray())
                        {
                            if (item.ValueKind == JsonValueKind.String)
                            {
                                loose.Add(item.GetString()!);
                            }
                            else if (item.ValueKind == JsonValueKind.Object)
                            {
                                string split = item.TryGetProperty("split", out var sp) && sp.ValueKind == JsonValueKind.String ? sp.GetString()! : "train";
                                var patterns = item.TryGetProperty("path", out var p)
                                    ? p.ValueKind == JsonValueKind.Array ? p.EnumerateArray().Where(x => x.ValueKind == JsonValueKind.String).Select(x => x.GetString()!).ToList()
                                    : p.ValueKind == JsonValueKind.String ? [p.GetString()!] : []
                                    : [];
                                splits.Add((split, patterns));
                            }
                        }
                        if (loose.Count > 0)
                        {
                            splits.Add(("train", loose));
                        }
                        break;
                    case JsonValueKind.Object:
                        foreach (var p in df.EnumerateObject())
                        {
                            splits.Add((p.Name, p.Value.ValueKind == JsonValueKind.Array
                                ? p.Value.EnumerateArray().Where(x => x.ValueKind == JsonValueKind.String).Select(x => x.GetString()!).ToList()
                                : p.Value.ValueKind == JsonValueKind.String ? [p.Value.GetString()!] : []));
                        }
                        break;
                }
            }
            if (splits.Count > 0)
            {
                list.Add(new CardConfig(name, isDefault, splits));
            }
        }
        return list;
    }

    /// <summary>The data files of a repository without configs in its card, by split, as the files' names say.</summary>
    private static Dictionary<string, List<HfDataFile>> InferSplits(List<HfDataFile> files)
    {
        var data = files.Where(f => IsDataFile(f.Path) && !f.Path.Split('/').Any(seg => seg.StartsWith('.') || seg.StartsWith("__"))).ToList();
        var bySplit = new Dictionary<string, List<HfDataFile>>(StringComparer.Ordinal);
        foreach (var f in data)
        {
            var words = Regex.Split(f.Path.ToLowerInvariant(), "[^a-z]+").Where(w => w.Length > 0).ToHashSet();
            string? split = SplitWords.FirstOrDefault(s => s.Words.Any(words.Contains)).Split;
            if (split is not null)
            {
                (bySplit.TryGetValue(split, out var l) ? l : bySplit[split] = new()).Add(f);
            }
        }
        if (bySplit.Count == 0 && data.Count > 0)
        {
            bySplit["train"] = data;
        }
        // In the Hub's order: train, validation, test.
        return SplitWords.Where(s => bySplit.ContainsKey(s.Split)).ToDictionary(s => s.Split, s => bySplit[s.Split]);
    }

    private sealed record ExportFile(string Config, string Split, HfDataFile File);

    private sealed record Export(string Commit, List<ExportFile> Files, List<string> Notes);

    private const string ExportRevision = "refs/convert/parquet";

    private static Export LoadExport(HfDatasetRef r, CancellationToken cancel)
    {
        using var doc = GetJson($"{ViewerEndpoint}/parquet?dataset={Uri.EscapeDataString(r.Repo)}", r, cancel, viewer: true);
        var root = doc.RootElement;
        var notes = new List<string>();
        if (root.TryGetProperty("partial", out var partial) && partial.ValueKind == JsonValueKind.True)
        {
            notes.Add("the Hub's Parquet export of this dataset is partial (the first 5 GB of each split)");
        }
        var commit = LoadRevision(r with { Revision = ExportRevision, Path = null }, cancel).Sha;
        var files = new List<ExportFile>();
        string marker = "/resolve/" + Uri.EscapeDataString(ExportRevision) + "/";
        if (root.TryGetProperty("parquet_files", out var list) && list.ValueKind == JsonValueKind.Array)
        {
            foreach (var f in list.EnumerateArray())
            {
                string url = f.GetProperty("url").GetString()!;
                int at = url.IndexOf(marker, StringComparison.OrdinalIgnoreCase);
                if (at < 0)
                {
                    continue;
                }
                string path = Uri.UnescapeDataString(url[(at + marker.Length)..]);
                files.Add(new ExportFile(f.GetProperty("config").GetString()!, f.GetProperty("split").GetString()!,
                    new HfDataFile(r.Repo, commit, path, f.TryGetProperty("size", out var z) && z.ValueKind == JsonValueKind.Number ? z.GetInt64() : -1)));
            }
        }
        if (files.Count == 0)
        {
            throw new HfDatasetException($"{r.Repo} has no data file this reads (Parquet, JSONL, JSON, CSV, TSV, text) and no Parquet export on the Hub.");
        }
        return new Export(commit, files, notes);
    }

    private static JsonDocument GetJson(string url, HfDatasetRef r, CancellationToken cancel, bool viewer = false)
    {
        for (int attempt = 1; ; attempt++)
        {
            try
            {
                using var request = new HttpRequestMessage(HttpMethod.Get, url);
                if (Token() is { } token)
                {
                    request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", token);
                }
                using var response = Http.Send(request, HttpCompletionOption.ResponseContentRead, cancel);
                if (!response.IsSuccessStatusCode)
                {
                    if (IsTransient(response.StatusCode) && attempt < 4)
                    {
                        Thread.Sleep(TimeSpan.FromSeconds(attempt));
                        continue;
                    }
                    throw Refusal(response.StatusCode, r, viewer);
                }
                using var body = response.Content.ReadAsStream(cancel);
                return JsonDocument.Parse(body);
            }
            catch (HttpRequestException e) when (attempt < 4 && !cancel.IsCancellationRequested)
            {
                Thread.Sleep(TimeSpan.FromSeconds(attempt));
                _ = e;
            }
            catch (HttpRequestException e)
            {
                throw new HfDatasetException($"the Hub cannot be reached for {r.Repo}: {e.Message}", e);
            }
            catch (JsonException e)
            {
                throw new HfDatasetException($"the Hub's answer about {r.Repo} is not JSON: {e.Message}", e);
            }
        }
    }

    internal static bool IsTransient(HttpStatusCode status) =>
        status is HttpStatusCode.RequestTimeout or HttpStatusCode.TooManyRequests or HttpStatusCode.BadGateway
            or HttpStatusCode.ServiceUnavailable or HttpStatusCode.GatewayTimeout or HttpStatusCode.InternalServerError;

    internal static HfDatasetException Refusal(HttpStatusCode status, HfDatasetRef r, bool viewer = false) => status switch
    {
        HttpStatusCode.Unauthorized or HttpStatusCode.Forbidden => new HfDatasetException(Token() is null
            ? $"{r.Repo} needs a Hugging Face token ({(int)status}): it is private or gated. Accept its terms at {r.PageUrl}, then set HF_TOKEN (or run 'huggingface-cli login')."
            : $"the Hub refused access to {r.Repo} ({(int)status}). If it is gated, accept its terms at {r.PageUrl}; check the token can read it."),
        HttpStatusCode.NotFound => new HfDatasetException(viewer
            ? $"{r.Repo} has no data file this reads and the Hub has no Parquet export of it."
            : $"{r.Repo} (revision {r.Revision}) was not found on the Hub (check the name; a private dataset also answers 404 without a token)."),
        _ => new HfDatasetException($"the Hub answered {(int)status} {status} for {r.Repo}"),
    };

    // ── files ────────────────────────────────────────────────────────────

    /// <summary>Whether a file is data this reads: Parquet, JSONL, JSON, CSV, TSV or text (each but Parquet also .gz),
    /// and not the metadata a dataset repository keeps beside its data.</summary>
    public static bool IsDataFile(string path)
    {
        string name = path[(path.LastIndexOf('/') + 1)..];
        if (MetadataFiles.Contains(name) || name.StartsWith('.'))
        {
            return false;
        }
        string lower = name.ToLowerInvariant();
        if (lower.EndsWith(".gz", StringComparison.Ordinal))
        {
            lower = lower[..^3];
            if (lower.EndsWith(".parquet", StringComparison.Ordinal))
            {
                return false;
            }
        }
        return DataExtensions.Any(e => lower.EndsWith(e, StringComparison.Ordinal));
    }

    internal static bool HasGlob(string path) => path.IndexOfAny(['*', '?', '[', '{']) >= 0;

    /// <summary>The data files matching any of the patterns (fsspec globs relative to the repository root), in order.</summary>
    private static List<HfDataFile> Match(List<HfDataFile> files, IReadOnlyList<string> patterns)
    {
        var regexes = patterns.Select(p => GlobRegex(p.TrimStart('/'))).ToList();
        return files.Where(f => IsDataFile(f.Path) && regexes.Any(x => x.IsMatch(f.Path))).ToList();
    }

    /// <summary>A glob as a regular expression: <c>*</c> and <c>?</c> within a folder, <c>**</c> across folders,
    /// <c>{a,b}</c> alternatives, <c>[…]</c> character classes.</summary>
    internal static Regex GlobRegex(string glob)
    {
        var sb = new StringBuilder("^");
        int braces = 0;
        for (int i = 0; i < glob.Length; i++)
        {
            char ch = glob[i];
            switch (ch)
            {
                case '*' when i + 1 < glob.Length && glob[i + 1] == '*':
                    i++;
                    if (i + 1 < glob.Length && glob[i + 1] == '/')
                    {
                        i++;
                        sb.Append("(?:.*/)?");
                    }
                    else
                    {
                        sb.Append(".*");
                    }
                    break;
                case '*':
                    sb.Append("[^/]*");
                    break;
                case '?':
                    sb.Append("[^/]");
                    break;
                case '{':
                    braces++;
                    sb.Append("(?:");
                    break;
                case '}' when braces > 0:
                    braces--;
                    sb.Append(')');
                    break;
                case ',' when braces > 0:
                    sb.Append('|');
                    break;
                case '[':
                    int end = glob.IndexOf(']', i + 1);
                    if (end > i)
                    {
                        string cls = glob[(i + 1)..end];
                        sb.Append('[').Append(cls.StartsWith('!') ? "^" + Regex.Escape(cls[1..]) : Regex.Escape(cls)).Append(']');
                        i = end;
                    }
                    else
                    {
                        sb.Append(@"\[");
                    }
                    break;
                default:
                    sb.Append(Regex.Escape(ch.ToString()));
                    break;
            }
        }
        // A pattern naming a folder takes the files below it.
        sb.Append("(?:/.*)?$");
        return new Regex(sb.ToString(), RegexOptions.CultureInvariant);
    }

    /// <summary>The address one file of a dataset is fetched from.</summary>
    internal static string FileUrl(HfDataFile f) =>
        $"{Endpoint}/datasets/{f.Repo}/resolve/{Uri.EscapeDataString(f.Commit)}/{string.Join('/', f.Path.Split('/').Select(Uri.EscapeDataString))}";

    /// <summary>The size of a pinned file: known from its resolution, else asked of the Hub (one byte's range).</summary>
    internal static long SizeOf(HfDataFile f, CancellationToken cancel = default)
    {
        if (f.Size >= 0)
        {
            return f.Size;
        }
        if (Sizes.TryGetValue(f.Id, out long known) && known >= 0)
        {
            return known;
        }
        using var stream = new HttpRangeStream(f, -1);
        Sizes[f.Id] = stream.Length;
        return stream.Length;
    }

    internal static void RememberSize(HfDataFile f, long size) => Sizes[f.Id] = size;

    internal static bool TryRedirect(string url, out string target) => Redirects.TryGetValue(CacheKey(url), out target!);

    internal static void Redirected(string url, string target) => Redirects[CacheKey(url)] = target;

    internal static void ForgetRedirect(string url) => Redirects.TryRemove(CacheKey(url), out _);
}
