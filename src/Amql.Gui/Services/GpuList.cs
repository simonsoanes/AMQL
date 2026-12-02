using System.Diagnostics;
using System.IO;
using System.Text.Json;

namespace Amql.Gui.Services;

/// <summary>One GPU AMQL can run on, as <c>amql-cli gpus --json</c> lists it.</summary>
public sealed record GpuChoice(string Id, string Vendor, string Name, long MemoryBytes, bool Integrated, bool IsDefault)
{
    /// <summary>"AMD Radeon RX 6800S — 8 GB (amd:1)"; integrated GPUs say so.</summary>
    public string Label =>
        $"{Name} — {MemoryBytes / (double)(1L << 30):0} GB{(Integrated ? ", integrated" : "")} ({Id})";
}

/// <summary>The GPUs on this machine, the one AMQL picks by default, and why a
/// vendor's library could not be used (vendor → reason).</summary>
public sealed record GpuListing(IReadOnlyList<GpuChoice> Gpus, string? DefaultId, IReadOnlyDictionary<string, string> Problems)
{
    public GpuChoice? Default => Gpus.FirstOrDefault(g => g.Id == DefaultId);

    /// <summary>The GPU a run uses for this choice: the default for "" (automatic), else the one named.</summary>
    public GpuChoice? For(string? id) => string.IsNullOrEmpty(id) ? Default : Gpus.FirstOrDefault(g => g.Id == id);

    /// <summary>"Automatic (NVIDIA GeForce RTX 5090)", or "Automatic (CPU: no GPU found)".</summary>
    public string AutomaticLabel => Default is { } d ? $"Automatic ({d.Name})" : "Automatic (no GPU found: CPU)";
}

/// <summary>
/// Lists the GPUs through amql-cli, once per GUI session (call <see cref="Refresh"/>
/// after installing a driver or SDK), so the GUI never loads CUDA or HIP itself.
/// </summary>
public static class GpuList
{
    private static Task<GpuListing?>? _listing;
    private static readonly object Lock = new();

    /// <summary>The GPUs, or null when amql-cli cannot be found or run.</summary>
    public static Task<GpuListing?> GetAsync()
    {
        lock (Lock)
        {
            return _listing ??= Task.Run(LoadAsync);
        }
    }

    public static void Refresh()
    {
        lock (Lock)
        {
            _listing = null;
        }
    }

    private static async Task<GpuListing?> LoadAsync()
    {
        var cli = ToolLocator.Find(ToolLocator.Cli);
        if (cli is null)
        {
            return null;
        }
        try
        {
            var psi = new ProcessStartInfo(cli.FileName)
            {
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                CreateNoWindow = true,
                WorkingDirectory = cli.WorkingDirectory,
            };
            foreach (var a in cli.PrefixArguments)
            {
                psi.ArgumentList.Add(a);
            }
            psi.ArgumentList.Add("gpus");
            psi.ArgumentList.Add("--json");
            // List every GPU, whatever the user's environment asks a run to use.
            psi.Environment.Remove("AMQL_GPU_DEVICE");
            using var p = Process.Start(psi);
            if (p is null)
            {
                return null;
            }
            var stderr = p.StandardError.ReadToEndAsync();
            string output = await p.StandardOutput.ReadToEndAsync();
            await stderr;
            // Running from source (dotnet run) may print build lines first: the JSON starts at a line "{".
            int start = output.StartsWith('{') ? 0 : output.IndexOf("\n{", StringComparison.Ordinal) + 1;
            if (start < 0 || start >= output.Length || output[start] != '{')
            {
                return null;
            }
            await p.WaitForExitAsync().WaitAsync(TimeSpan.FromSeconds(30));
            return Parse(output[start..]);
        }
        catch (Exception e) when (e is System.ComponentModel.Win32Exception or InvalidOperationException
                                      or TimeoutException or IOException or JsonException)
        {
            return null;
        }
    }

    /// <summary>Reads <c>amql-cli gpus --json</c>.</summary>
    public static GpuListing Parse(string json)
    {
        using var doc = JsonDocument.Parse(json);
        var root = doc.RootElement;
        var gpus = new List<GpuChoice>();
        if (root.TryGetProperty("gpus", out var list) && list.ValueKind == JsonValueKind.Array)
        {
            foreach (var g in list.EnumerateArray())
            {
                gpus.Add(new GpuChoice(
                    g.GetProperty("id").GetString() ?? "",
                    g.TryGetProperty("vendor", out var v) ? v.GetString() ?? "" : "",
                    g.TryGetProperty("name", out var n) ? n.GetString() ?? "" : "",
                    g.TryGetProperty("memory_bytes", out var m) && m.TryGetInt64(out long bytes) ? bytes : 0,
                    g.TryGetProperty("integrated", out var i) && i.ValueKind == JsonValueKind.True,
                    g.TryGetProperty("default", out var d) && d.ValueKind == JsonValueKind.True));
            }
        }
        string? defaultId = root.TryGetProperty("default", out var def) && def.ValueKind == JsonValueKind.String
            ? def.GetString()
            : null;
        var problems = new Dictionary<string, string>();
        if (root.TryGetProperty("libraries", out var libs) && libs.ValueKind == JsonValueKind.Object)
        {
            foreach (var p in libs.EnumerateObject())
            {
                problems[p.Name] = p.Value.GetString() ?? "";
            }
        }
        return new GpuListing(gpus, defaultId, problems);
    }
}
