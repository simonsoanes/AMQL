using System.Text.Json;

namespace Amql.Server;

/// <summary>
/// The tools a request reaches through one generic function instead of a definition each (docs/server.md, "Tools called through
/// a wrapper"): <c>"amql": {"call_tool": {"function": "call_tool", "tools": [{"name": "…", "parameters": {…}}]}}</c>. The
/// model is told of them in the prompt's own words and calls them as <c>call_tool {"name": …, "arguments": {…}}</c>. The
/// schemas are read here for the call grammar alone (<see cref="ToolGrammar.WithWrapped"/>): they never reach the prompt, so a
/// request renders, caches and reuses the same tokens with them or without. Only the wrong shape is a 400.
/// </summary>
internal sealed record WrappedTools(string Function, IReadOnlyList<WrappedTools.Entry> Tools, string? TooMany = null)
{
    public const string Header = "X-Amql-Call-Tool";

    /// <summary>The most tools one request holds a wrapper to, and the most characters of schemas. Past either, none are held.</summary>
    public const int Most = 1024, MostSchema = 8 << 20;

    /// <summary>The properties of the wrapper that name the tool and carry its arguments.</summary>
    public const string Name = "name", Arguments = "arguments";

    /// <param name="Schema">Its parameters' JSON Schema, or null: that of the request's own function of this name, if there is one.</param>
    internal readonly record struct Entry(string Name, JsonElement? Schema);

    public static WrappedTools? Read(JsonElement body)
    {
        if (body.ValueKind != JsonValueKind.Object || !body.TryGetProperty("amql", out var own) || own.ValueKind != JsonValueKind.Object ||
            !own.TryGetProperty("call_tool", out var v) || v.ValueKind == JsonValueKind.Null)
        {
            return null;
        }
        static ApiException Bad() => new(400,
            "'amql.call_tool' is {\"function\": \"…\", \"tools\": [{\"name\": \"…\", \"parameters\": {…}}]}", param: "amql.call_tool");
        if (v.ValueKind != JsonValueKind.Object || !v.TryGetProperty("tools", out var list) || list.ValueKind != JsonValueKind.Array)
        {
            throw Bad();
        }
        string function = !v.TryGetProperty("function", out var f) ? "call_tool"
            : f.ValueKind == JsonValueKind.String && f.GetString() is { Length: > 0 } named ? named : throw Bad();
        if (list.GetArrayLength() > Most)
        {
            return new WrappedTools(function, [], $"more than {Most} tools");
        }
        var tools = new List<Entry>();
        var seen = new HashSet<string>(StringComparer.Ordinal);
        long size = 0;
        foreach (var t in list.EnumerateArray())
        {
            if (t.ValueKind != JsonValueKind.Object || !t.TryGetProperty("name", out var n) || n.ValueKind != JsonValueKind.String || n.GetString() is not { Length: > 0 } name)
            {
                throw Bad();
            }
            JsonElement? schema = t.TryGetProperty("parameters", out var p) && p.ValueKind != JsonValueKind.Null ? p : null;
            size += schema?.GetRawText().Length ?? 0;
            if (seen.Add(name))
            {
                tools.Add(new Entry(name, schema));
            }
        }
        return size > MostSchema ? new WrappedTools(function, [], $"more than {MostSchema} characters of schemas")
            : tools.Count == 0 ? null : new WrappedTools(function, tools);
    }

    /// <summary>The tools compiled for a request that offers <paramref name="tools"/>, and what the header says of it. No grammar
    /// where there is nothing to hold.</summary>
    public (WrapperGrammar? Grammar, string Said) For(IReadOnlyList<JsonElement>? tools, bool callsHeld)
    {
        static string N(string name) => Uri.EscapeDataString(name);
        if (TooMany is not null)
        {
            return (null, "ignored: " + TooMany);
        }
        if (!callsHeld)
        {
            return (null, "ignored: calls are not held to the tools");
        }
        if (Declared(tools, Function) is not { } wrapper)
        {
            return (null, $"ignored: no function {N(Function)}");
        }
        if (!wrapper.TryGetProperty("properties", out var props) || props.ValueKind != JsonValueKind.Object ||
            !props.TryGetProperty(Name, out _) || !props.TryGetProperty(Arguments, out _))
        {
            return (null, $"ignored: {N(Function)} does not take {Name} and {Arguments}");
        }
        var held = new List<(string, JsonSchemaNode)>();
        var free = new List<string>();
        foreach (var (name, schema) in Tools)
        {
            if (name == Function)
            {
                continue;   // not through itself
            }
            var (node, anything) = OpenSchema.Arguments(schema ?? Declared(tools, name));
            held.Add((name, node));
            if (anything)
            {
                free.Add(N(name));
            }
        }
        if (held.Count == 0)
        {
            return (null, "ignored: no tools");
        }
        string said = $"{N(Function)}: {held.Count} tools";
        if (free.Count > 0)
        {
            said += $"; any arguments: {string.Join(", ", free.Take(8))}{(free.Count > 8 ? $" and {free.Count - 8} more" : "")}";
        }
        return (new WrapperGrammar(Function, held), said);
    }

    // The parameters of one of the request's own functions ({} where it gives none), or null when it has no such function.
    private static JsonElement? Declared(IReadOnlyList<JsonElement>? tools, string name)
    {
        foreach (var t in tools ?? [])
        {
            var f = t.TryGetProperty("function", out var fn) ? fn : t;
            if (f.TryGetProperty("name", out var n) && n.ValueKind == JsonValueKind.String && n.GetString() == name)
            {
                return f.TryGetProperty("parameters", out var p) && p.ValueKind == JsonValueKind.Object ? p : NoParameters;
            }
        }
        return null;
    }

    private static readonly JsonElement NoParameters = JsonDocument.Parse("""{"properties":{}}""").RootElement.Clone();
}

/// <summary>A wrapper function's tools, each with the object its arguments are held to.</summary>
public sealed record WrapperGrammar(string Function, IReadOnlyList<(string Name, JsonSchemaNode Arguments)> Tools);
