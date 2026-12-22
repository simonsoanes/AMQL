using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Amql.Gui.Services;

/// <summary>
/// How the app starts amql-server, without the UI (so it can be tested): the profile's flags, its models as a
/// <c>--config</c> file, and the process's start information, with the cluster key in the environment
/// (<c>AMQL_CLUSTER_KEY</c>) and never on the command line, which the page shows and the OS lists.
/// </summary>
public static class ServerLaunch
{
    /// <summary>The process to start: <paramref name="fileName"/> with <paramref name="prefix"/> (a <c>dotnet</c> run's
    /// assembly, say), <c>--config <paramref name="configPath"/></c> when there are models, and the profile's flags;
    /// <c>AMQL_API_KEY</c> and the saved cluster key (unprotected from <paramref name="secretFolder"/>) in its environment.</summary>
    /// <returns>The start information and the command line as the page shows it.</returns>
    public static (ProcessStartInfo Info, string CommandLine) StartInfo(string fileName, IEnumerable<string> prefix, string? workingDirectory,
        string? configPath, ServerProfile profile, string secretFolder)
    {
        var argv = new List<string>(prefix);
        if (configPath is not null)
        {
            argv.Add("--config");
            argv.Add(configPath);
        }
        argv.AddRange(Arguments(profile));
        var psi = new ProcessStartInfo
        {
            FileName = fileName,
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            CreateNoWindow = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8,
        };
        if (workingDirectory is not null)
        {
            psi.WorkingDirectory = workingDirectory;
        }
        foreach (var a in argv)
        {
            psi.ArgumentList.Add(a);
        }
        if (!string.IsNullOrWhiteSpace(profile.ApiKey))
        {
            psi.Environment["AMQL_API_KEY"] = profile.ApiKey.Trim();
        }
        // The cluster key goes in the environment, never on the command line.
        foreach (var (name, value) in ClusterModel.ServerEnvironment(profile.Cluster, secretFolder))
        {
            psi.Environment[name] = value;
        }
        return (psi, Quote(fileName) + " " + string.Join(' ', argv.Select(Quote)));
    }

    /// <summary>Server flags from the profile (everything but the models, which go in the config file).</summary>
    public static List<string> Arguments(ServerProfile p)
    {
        string Num(double v) => v.ToString("0.###", CultureInfo.InvariantCulture);
        var a = new List<string>
        {
            "--urls", $"http://{(p.ListenOnNetwork ? "0.0.0.0" : "127.0.0.1")}:{p.Port}",
        };
        if (p.Device == "cpu") a.Add("--cpu");
        else if (p.GpuDevice is { Length: > 0 } gpu) { a.Add("--gpu-device"); a.Add(gpu); }
        if (p.MaxRamGb is { } ram) { a.Add("--max-ram"); a.Add(Num(ram)); }
        if (p.GpuMemoryGb is { } vram && p.Device != "cpu") { a.Add("--gpu-memory"); a.Add(Num(vram)); }
        if (p.GpuFormat is { Length: > 0 } f) { a.Add("--gpu-format"); a.Add(f); }
        if (p.KvFormat is { Length: > 0 } kv) { a.Add("--kv-format"); a.Add(kv); }
        if (p.NgramPin is { Length: > 0 } pin) { a.Add("--ngram-pin"); a.Add(pin); }
        if (p.NgramFormat is { Length: > 0 } ngf) { a.Add("--ngram-format"); a.Add(ngf); }
        if (p.Think) a.Add("--think");
        if (p.ThinkingBudget is { } budget && budget > 0) { a.Add("--thinking-budget"); a.Add(budget.ToString(CultureInfo.InvariantCulture)); }
        if (p.MaxTokens is { } mt) { a.Add("--max-tokens"); a.Add(mt.ToString(CultureInfo.InvariantCulture)); }
        if (p.Temperature is { } t) { a.Add("--temperature"); a.Add(Num(t)); }
        if (p.TopP is { } tp) { a.Add("--top-p"); a.Add(Num(tp)); }
        if (p.TopK is { } tk) { a.Add("--top-k"); a.Add(tk.ToString(CultureInfo.InvariantCulture)); }
        if (p.Vote is { } vote and > 0) { a.Add("--vote"); a.Add(vote.ToString(CultureInfo.InvariantCulture)); }
        if (p.Vote is > 0 && p.VoteTemperature is { } vt) { a.Add("--vote-temperature"); a.Add(Num(vt)); }
        if (p.NoWarm) a.Add("--no-warm");
        if (p.NoBatch) a.Add("--no-batch");
        if (p.NoPrefixReuse) a.Add("--no-prefix-reuse");
        if (p.KvDisk && !p.NoPrefixReuse) a.Add("--kv-disk");
        if (p.KvRestart && !p.NoPrefixReuse) a.Add("--kv-restart");
        if (p.NoKvPeers) a.Add("--no-kv-peers");
        if (p.KvGpuReserveGb is { } kvReserve) { a.Add("--kv-gpu-reserve"); a.Add(Num(kvReserve)); }
        if (p.KvGpuBudgetGb is { } kvBudget) { a.Add("--kv-gpu-budget"); a.Add(Num(kvBudget)); }
        if (p.KvIdleSeconds is { } kvIdle) { a.Add("--kv-idle"); a.Add(Num(kvIdle)); }
        if ((p.KvDisk || p.KvRestart) && !p.NoPrefixReuse && p.KvDiskBudgetGb is { } kvDiskBudget) { a.Add("--kv-disk-budget"); a.Add(Num(kvDiskBudget)); }
        if (p.KvExpireSeconds is { } kvExpire) { a.Add("--kv-expire"); a.Add(Num(kvExpire)); }
        if (p.BatchBf16) a.Add("--batch-bf16");
        if (p.NoLoopGuard) a.Add("--no-loop-guard");
        if (p.FreeToolCalls) a.Add("--free-tool-calls");
        if (p.NoMentionRule) a.Add("--no-mention-rule");
        if (p.NoAnnounceRule) a.Add("--no-announce-rule");
        if (p.AllowRepeatedCalls) a.Add("--allow-repeated-calls");
        if (p.KeepLineMarks) a.Add("--keep-line-marks");
        if (p.StallRule is { } k && k > 0) { a.Add("--stall-rule"); a.Add(k.ToString(CultureInfo.InvariantCulture)); }
        if (p.LoopIterations is { } passes && passes > 0) { a.Add("--loop-iterations"); a.Add(passes.ToString(CultureInfo.InvariantCulture)); }
        if (p.LoopExit is { Length: > 0 } loopExit) { a.Add("--loop-exit"); a.Add(loopExit.Trim()); }
        foreach (var relation in p.CheckBeforeFinish.Where(x => !string.IsNullOrWhiteSpace(x)))
        {
            a.Add("--check-before-finish");
            a.Add(relation.Trim());
        }
        if (p.ContextContrast is { } contrast && contrast > 0)
        {
            a.Add("--contrast");
            a.Add(contrast.ToString("0.###", CultureInfo.InvariantCulture));
            if (!string.IsNullOrWhiteSpace(p.ContrastMessages)) { a.Add("--contrast-messages"); a.Add(p.ContrastMessages.Trim()); }
            if (p.ContrastThinking) a.Add("--contrast-thinking");
        }
        if (p.SeenValues?.Trim() is { Length: > 0 } seen) { a.Add("--seen-values"); a.Add(seen.Replace(" ", "", StringComparison.Ordinal)); }
        foreach (var pack in p.NGramPacks.Where(x => !string.IsNullOrWhiteSpace(x)))
        {
            a.Add("--ngram-pack");
            a.Add(pack);
        }
        foreach (var pack in (p.MemoryPacks ?? []).Where(x => !string.IsNullOrWhiteSpace(x)))
        {
            a.Add("--memory-pack");
            a.Add(pack);
        }
        a.AddRange(ClusterModel.ServerArguments(p.Cluster));
        a.AddRange(SplitArguments(p.ExtraArguments));
        return a;
    }

    /// <summary>A model as a --config entry, which is also the body of PUT /v1/models/{id}.</summary>
    public static JsonObject ModelEntry(ServedModel m)
    {
        var o = new JsonObject
        {
            ["id"] = m.EffectiveId,
            ["path"] = Path.GetFullPath(m.Path),
        };
        if (m.Adapters.Count > 0) o["adapters"] = new JsonArray(m.Adapters.Select(x => (JsonNode?)Path.GetFullPath(x)).ToArray());
        if (m.Format is { Length: > 0 } f) o["format"] = f;
        if (m.MaxContext.Trim() is { Length: > 0 } context) o["max_context"] = context;
        if (m.Think is { } think) o["think"] = think;
        if (m.MaxTokens is { } mt) o["max_tokens"] = mt;
        if (m.Temperature is { } t) o["temperature"] = t;
        if (m.TopP is { } tp) o["top_p"] = tp;
        if (m.TopK is { } tk) o["top_k"] = tk;
        return o;
    }

    /// <summary>Writes the models as an amql-server --config file in <paramref name="folder"/> and returns its path.</summary>
    public static string WriteConfig(IEnumerable<ServedModel> models, string folder)
    {
        var array = new JsonArray();
        foreach (var m in models)
        {
            array.Add(ModelEntry(m));
        }
        Directory.CreateDirectory(folder);
        string path = Path.Combine(folder, "server-models.json");
        File.WriteAllText(path, new JsonObject { ["models"] = array }.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        return path;
    }

    public static IEnumerable<string> SplitArguments(string text)
    {
        var current = new StringBuilder();
        bool quoted = false, any = false;
        foreach (char c in text ?? string.Empty)
        {
            if (c == '"')
            {
                quoted = !quoted;
                any = true;
            }
            else if (char.IsWhiteSpace(c) && !quoted)
            {
                if (any)
                {
                    yield return current.ToString();
                    current.Clear();
                    any = false;
                }
            }
            else
            {
                current.Append(c);
                any = true;
            }
        }
        if (any)
        {
            yield return current.ToString();
        }
    }

    private static string Quote(string a) => a.Length == 0 || a.Any(char.IsWhiteSpace) ? $"\"{a}\"" : a;
}
