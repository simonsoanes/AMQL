using System.Globalization;
using System.Text.Json;
using Amql.Inference;
using Amql.Inference.Memory;

namespace Amql.Server;

/// <summary>
/// Memory packs on the server (<c>--memory-pack</c>): loaded at startup, off for every request
/// unless it names them (<c>"memory_packs": ["name"]</c>), and refused on a model other than the
/// one a pack was built on. <c>"memory_lambda"</c> overrides the cap on λ per request. See
/// <see cref="MemoryPrior"/> and docs/memory-packs.md.
/// </summary>
public sealed class ServerMemory
{
    public Dictionary<string, MemoryPack> Packs { get; } = new(StringComparer.Ordinal);

    /// <summary>How a named pack is mixed in, unless a request says otherwise.</summary>
    public MemoryPrior Defaults { get; private set; } = new([]);

    private static double Num(string s) => double.Parse(s, CultureInfo.InvariantCulture);

    /// <summary>Takes a <c>--memory-*</c> option; false when <paramref name="option"/> is not one.</summary>
    public bool Parse(string option, Func<string> next)
    {
        var d = Defaults;
        switch (option)
        {
            case "--memory-pack":
                var pack = MemoryPack.Load(next());
                if (Packs.Remove(pack.Name, out var replaced))
                {
                    replaced.Dispose();
                }
                Packs[pack.Name] = pack;
                return true;
            case "--memory-lambda": Defaults = With(d, lambda: Num(next())); return true;
            case "--memory-model-confident": Defaults = With(d, confident: Num(next())); return true;
            case "--memory-k": Defaults = With(d, k: int.Parse(next(), CultureInfo.InvariantCulture)); return true;
            case "--memory-probes": Defaults = With(d, probes: int.Parse(next(), CultureInfo.InvariantCulture)); return true;
            case "--memory-far": Defaults = With(d, far: Num(next())); return true;
            default: return false;
        }
    }

    private static MemoryPrior With(MemoryPrior d, IReadOnlyList<MemoryPack>? packs = null, double? lambda = null, double? confident = null,
        int? k = null, int? probes = null, double? far = null) => new(packs ?? d.Packs)
    {
        Lambda = lambda ?? d.Lambda, ModelConfident = confident ?? d.ModelConfident, K = k ?? d.K, Probes = probes ?? d.Probes,
        Far = far ?? d.Far, Near = d.Near, Temperature = d.Temperature,
    };

    /// <summary>Says at startup what was loaded and which models each pack serves.</summary>
    public void Log(IEnumerable<ModelHost> models)
    {
        foreach (var pack in Packs.Values)
        {
            var serves = models.Where(m => m.Generator?.MemoryKey == pack.Model).Select(m => m.Id).ToList();
            Console.WriteLine($"memory:    pack {pack.Name}, {pack.Count:N0} states ({pack.Dim} of {pack.Width}, {pack.Cells:N0} cells, " +
                              $"{pack.Bytes / 1048576.0:F0} MB) from {pack.Source}; " +
                              (serves.Count > 0 ? $"serves {string.Join(", ", serves)} when a request names it" : $"no loaded model is the one it was built on ({pack.Model})"));
        }
    }

    /// <summary>The model's key for packs, or null when it has none (no final norm).</summary>
    public static string? KeyOf(DecodeSession session)
    {
        try
        {
            return MemoryPack.ModelKey(session.Runtime.Plan, session.Runtime.Weights);
        }
        catch (Exception e) when (e is UnsupportedOperatorException or InvalidOperationException or KeyNotFoundException)
        {
            return null;
        }
    }

    /// <summary>The memory a request is mixed with: the packs it names in <c>memory_packs</c> (none
    /// when it names none: memory is off by default), with <c>memory_lambda</c> as the cap.</summary>
    public MemoryPrior? For(JsonElement body, ModelHost model)
    {
        if (!body.TryGetProperty("memory_packs", out var named) || named.ValueKind == JsonValueKind.Null)
        {
            return null;
        }
        if (named.ValueKind != JsonValueKind.Array)
        {
            throw new ApiException(400, "'memory_packs' is a list of pack names", param: "memory_packs");
        }
        var chosen = named.EnumerateArray().Select(n => n.GetString() is { } id && Packs.TryGetValue(id, out var pack)
            ? pack
            : throw new ApiException(400, $"no memory pack named '{n}' is loaded ({string.Join(", ", Packs.Keys)})", param: "memory_packs")).Distinct().ToList();
        if (chosen.Count == 0)
        {
            return null;
        }
        var generator = model.Generator!;
        foreach (var pack in chosen.Where(p => p.Model != generator.MemoryKey))
        {
            throw new ApiException(400, $"memory pack '{pack.Name}' was built on model {pack.Model}; '{model.Id}' is {generator.MemoryKey ?? "a model without a final norm"}",
                param: "memory_packs");
        }
        if (generator.Batch is null)
        {
            throw new ApiException(400, $"memory packs read the model's state from the GPU engine's batches, and '{model.Id}' runs without them ({generator.BatchRefusal})",
                param: "memory_packs");
        }
        double? lambda = body.TryGetProperty("memory_lambda", out var l) && l.ValueKind == JsonValueKind.Number ? l.GetDouble() : null;
        if (lambda is < 0 or > 0.95)
        {
            throw new ApiException(400, "'memory_lambda' is 0 to 0.95", param: "memory_lambda");
        }
        return With(Defaults, chosen, lambda);
    }
}
