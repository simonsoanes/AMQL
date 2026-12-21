using System.Globalization;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

namespace Amql.Persona;

// Which model a server's GET /v1/models lists, and which is the largest (docs/persona-vectors.md, section 9: the judge
// and the generator are the user's choice, defaulting to the largest model the chosen server serves). Shared by the
// CLI's --judge/--generator and Studio's judge picker, so both read "largest" the same way.

/// <summary>A model a server lists, with what it says about its size.</summary>
/// <param name="Id">The model's id, as a request names it.</param>
/// <param name="State">AMQL's <c>state</c> (<c>loaded</c>, …), when the server says.</param>
/// <param name="Capabilities">AMQL's <c>capabilities</c>; empty from other servers.</param>
/// <param name="Parameters">A parameter count the server reports (<c>parameters</c>, <c>parameter_count</c>,
/// <c>num_parameters</c>, <c>params</c>), when it reports one.</param>
/// <param name="Bytes">A weight size in bytes it reports (<c>weight_bytes</c>, <c>size</c>, <c>size_bytes</c>).</param>
/// <param name="Fingerprint">The weights' fingerprint the server reports, when it does.</param>
public sealed record ListedModel(string Id, string? State, IReadOnlyList<string> Capabilities, double? Parameters, double? Bytes, string? Fingerprint)
{
    /// <summary>A model that lists no capabilities (a server other than AMQL) is taken to chat.</summary>
    public bool Chats => Capabilities.Count == 0 || Capabilities.Contains("chat.completions");
}

/// <summary>Reading <c>GET /v1/models</c> and choosing the largest model.</summary>
public static partial class ServerModels
{
    [GeneratedRegex(@"(?<![A-Za-z0-9.])(?:(?<experts>\d+)x)?(?<n>\d+(?:\.\d+)?)\s*(?<unit>[bBmMtT])(?![A-Za-z])")]
    private static partial Regex SizeInName();

    /// <summary>The models of a <c>/v1/models</c> reply, with any size each reports.</summary>
    public static List<ListedModel> Parse(string json)
    {
        var list = new List<ListedModel>();
        JsonNode? root;
        try
        {
            root = JsonNode.Parse(json);
        }
        catch (System.Text.Json.JsonException e)
        {
            throw new HttpRequestException($"the server's model list is not JSON: {e.Message}", e);
        }
        if (root?["data"] is not JsonArray data)
        {
            return list;
        }
        static double? Num(JsonObject m, params string[] names)
        {
            foreach (string n in names)
            {
                if (m[n] is JsonValue v)
                {
                    if (v.TryGetValue(out double d) && d > 0)
                    {
                        return d;
                    }
                    if (v.TryGetValue(out string? s) && double.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out d) && d > 0)
                    {
                        return d;
                    }
                }
            }
            return null;
        }
        foreach (var node in data)
        {
            if (node is not JsonObject m || (string?)m["id"] is not { } id)
            {
                continue;
            }
            var caps = m["capabilities"] is JsonArray a ? a.Select(c => (string?)c).OfType<string>().ToList() : new List<string>();
            list.Add(new ListedModel(id, (string?)m["state"], caps,
                Num(m, "parameters", "parameter_count", "num_parameters", "params"),
                Num(m, "weight_bytes", "size_bytes", "size"),
                (string?)m["fingerprint"]));
        }
        return list;
    }

    /// <summary>A size read from a model's id, in parameters: <c>35b</c>, <c>0.8B</c>, <c>8x7b</c> (56 billion),
    /// <c>350m</c>; for an id with two sizes (<c>35b-a3b</c>, total and active) the larger. Null when none.</summary>
    public static double? SizeFromName(string id)
    {
        double? best = null;
        foreach (Match m in SizeInName().Matches(id))
        {
            double n = double.Parse(m.Groups["n"].Value, CultureInfo.InvariantCulture);
            double unit = char.ToLowerInvariant(m.Groups["unit"].Value[0]) switch { 'm' => 1e6, 'b' => 1e9, _ => 1e12 };
            double experts = m.Groups["experts"].Success ? double.Parse(m.Groups["experts"].Value, CultureInfo.InvariantCulture) : 1;
            double size = n * unit * experts;
            if (best is null || size > best)
            {
                best = size;
            }
        }
        return best;
    }

    /// <summary>
    /// The largest chat model a server lists, and how it was chosen. "Largest" is read, in this order: a parameter
    /// count the server reports; else a weight size in bytes it reports; else a size in the model's id (<c>35b</c>,
    /// <c>0.8b</c>, <c>8x7b</c>). A model with a reported count outranks one sized from its name. Ties go to a loaded
    /// model, then the order listed. When no model has any size, the first loaded chat model is taken (else the
    /// first listed), and the reason says so: name the model to choose another.
    /// </summary>
    public static (ListedModel Model, string Reason) Largest(IReadOnlyList<ListedModel> models)
    {
        var chat = models.Where(m => m.Chats).ToList();
        if (chat.Count == 0)
        {
            throw new InvalidOperationException(models.Count == 0 ? "the server lists no models" : "the server lists no chat model (none has chat.completions)");
        }
        // Rank: 2 a reported count, 1 a reported byte size, 0 a size in the name.
        var sized = chat.Select((m, i) => (m, i, rank: m.Parameters is not null ? 2 : m.Bytes is not null ? 1 : SizeFromName(m.Id) is not null ? 0 : -1,
                size: m.Parameters ?? m.Bytes ?? SizeFromName(m.Id) ?? 0))
            .Where(x => x.rank >= 0).ToList();
        if (sized.Count > 0)
        {
            int top = sized.Max(x => x.rank);
            var pick = sized.Where(x => x.rank == top)
                .OrderByDescending(x => x.size).ThenByDescending(x => x.m.State == "loaded").ThenBy(x => x.i).First();
            string how = top switch
            {
                2 => $"the largest by the parameter count the server reports ({Human(pick.size)})",
                1 => $"the largest by the weight size the server reports ({pick.size / 1e9:0.#} GB)",
                _ => $"the largest by the size in its name ({Human(pick.size)}); the server reports no sizes",
            };
            return (pick.m, how);
        }
        var loaded = chat.FirstOrDefault(m => m.State == "loaded");
        return (loaded ?? chat[0], "no model's size is known (the server reports none and no id names one): " +
            (loaded is not null ? "the first loaded chat model" : "the first chat model listed") + " was taken; name one with <server>:<model> to choose");
    }

    public static string Human(double n) => n >= 1e12 ? $"{n / 1e12:0.##}T" : n >= 1e9 ? $"{n / 1e9:0.##}B" : $"{n / 1e6:0.##}M";

    /// <summary>What a listed model's size is, for a picker: its parameters, else its weights' bytes, else the size in its id.</summary>
    public static string Size(ListedModel m) =>
        m.Parameters is { } p ? Human(p) + " parameters"
        : m.Bytes is { } b ? $"{b / 1e9:0.#} GB of weights"
        : SizeFromName(m.Id) is { } n ? "~" + Human(n) + " (from its name)"
        : "";
}
