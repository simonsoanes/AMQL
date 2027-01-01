using System.Collections.Concurrent;
using System.Text.Json;

namespace Amql.Server;

/// <summary>
/// A tool's argument schema compiled so that a call the schema allows can always be written: <see cref="JsonSchemaNode.Compile"/>
/// holds a value to what a union or a keyword it does not know leaves of a schema, and here such a value is free instead.
/// Used for tools reached through a wrapper function (<see cref="WrappedTools"/>), whose schemas come from anywhere.
/// </summary>
/// <remarks>
/// What is held is the same: <c>type</c>, <c>properties</c>, <c>required</c>, <c>items</c>, <c>enum</c>, <c>const</c>,
/// <c>maxLength</c>, and what descriptions say of properties that go together. An object takes undeclared properties only where
/// its schema lets it: <c>additionalProperties</c> that is not false, <c>patternProperties</c>, a composition that may declare
/// more, or no <c>properties</c> at all. A <c>$ref</c> is compiled once, so a schema may refer to itself.
/// </remarks>
internal sealed class OpenSchema
{
    // A value the model writes for a file is as long as the file.
    private const int LongestString = 1 << 22;
    private const int MostDepth = 64;

    /// <summary>Any value at all, and so is everything in it.</summary>
    public static readonly JsonSchemaNode Any = MakeAny();

    private static readonly string[] MayDeclareMore =
        ["patternProperties", "allOf", "if", "then", "else", "dependentSchemas", "dependencies", "unevaluatedProperties"];

    // By the schema's text. An agent sends its whole catalogue with every pass, and only the parse is then paid again.
    private static readonly ConcurrentDictionary<string, (JsonSchemaNode, bool)> Known = new(StringComparer.Ordinal);
    private static long _knownSize;
    private const long MostKnown = 16 << 20;   // characters

    private readonly JsonElement _root;
    private readonly Dictionary<string, JsonSchemaNode> _refs = new(StringComparer.Ordinal);
    private readonly HashSet<JsonSchemaNode> _unfinished = new(ReferenceEqualityComparer.Instance);

    private OpenSchema(JsonElement root) => _root = root;

    /// <summary>The object a call's arguments are held to, and whether the schema holds them to nothing (it is missing, or says
    /// nothing this build reads). Shared between requests: never changed.</summary>
    public static (JsonSchemaNode Node, bool Free) Arguments(JsonElement? schema)
    {
        string text = schema?.GetRawText() ?? "";
        if (Known.TryGetValue(text, out var known))
        {
            return known;
        }
        var made = Compiled(schema);
        if (Interlocked.Add(ref _knownSize, text.Length) > MostKnown)
        {
            Known.Clear();
            Interlocked.Exchange(ref _knownSize, text.Length);
        }
        Known[text] = made;
        return made;
    }

    private static (JsonSchemaNode Node, bool Free) Compiled(JsonElement? schema)
    {
        var node = schema is { ValueKind: JsonValueKind.Object } s ? new OpenSchema(s).Compile(s, 0) : Any;
        if (ReferenceEquals(node, Any) || !node.Obj)
        {
            return (new JsonSchemaNode { Obj = true, AnyOrder = true, Properties = [], Extra = Any }, true);
        }
        node = node.Clone();
        node.Arr = node.Str = node.Num = node.Int = node.Bool = node.Null = false;
        node.Enum = null;
        return (node, node.Properties is { Count: 0 } && node.Extra is not null);
    }

    private static JsonSchemaNode MakeAny()
    {
        var any = JsonSchemaNode.Any();
        any.MaxLength = LongestString;
        any.AnyOrder = true;
        any.Properties = [];
        any.Extra = any;
        any.Items = any;
        return any;
    }

    private JsonSchemaNode Compile(JsonElement s, int depth)
    {
        if (s.ValueKind != JsonValueKind.Object || depth > MostDepth)
        {
            return Any;
        }
        var node = Stated(s, depth);
        if (ReferenceEquals(node, Any) || !s.TryGetProperty("nullable", out var nullable) || nullable.ValueKind != JsonValueKind.True)
        {
            return node;
        }
        if (_unfinished.Contains(node))
        {
            return Any;
        }
        node = node.Clone();   // it may be one others refer to
        node.Enum = node.Enum?.ToList();
        AllowNull(node);
        return node;
    }

    private JsonSchemaNode Stated(JsonElement s, int depth)
    {
        if (s.TryGetProperty("$ref", out var r))
        {
            return r.ValueKind == JsonValueKind.String && !s.TryGetProperty("properties", out _) ? Referred(r.GetString()!, depth) : Any;
        }
        var node = new JsonSchemaNode
        {
            MaxLength = s.TryGetProperty("maxLength", out var ml) && ml.ValueKind == JsonValueKind.Number && ml.TryGetInt32(out int most) && most >= 0
                ? most : LongestString,
        };
        bool typed = false;
        if (s.TryGetProperty("type", out var type))
        {
            var names = type.ValueKind == JsonValueKind.Array ? type.EnumerateArray().ToList() : [type];
            if (names.Count == 0 || !names.All(t => t.ValueKind == JsonValueKind.String && Allow(node, t.GetString()!)))
            {
                return Any;   // a type this build does not know
            }
            typed = true;
        }
        if (s.TryGetProperty("enum", out var en) && en.ValueKind == JsonValueKind.Array && en.GetArrayLength() > 0)
        {
            node.Enum = en.EnumerateArray().Select(JsonSchemaNode.Compact).ToList();
            typed = true;
        }
        if (s.TryGetProperty("const", out var only))
        {
            node.Enum = [JsonSchemaNode.Compact(only)];
            typed = true;
        }
        bool declares = s.TryGetProperty("properties", out var props) && props.ValueKind == JsonValueKind.Object;
        bool lists = s.TryGetProperty("items", out var items);
        node.Obj |= declares;
        node.Arr |= lists;
        typed |= declares || lists;

        var alternatives = new[] { "anyOf", "oneOf" }
            .SelectMany(u => s.TryGetProperty(u, out var alts) && alts.ValueKind == JsonValueKind.Array ? alts.EnumerateArray() : Enumerable.Empty<JsonElement>()).ToList();
        if (!typed)
        {
            // One schema under allOf is how some generators describe a reference.
            return alternatives.Count > 0 ? Union(alternatives, depth)
                : s.TryGetProperty("allOf", out var all) && all.ValueKind == JsonValueKind.Array && all.GetArrayLength() == 1 ? Compile(all[0], depth + 1)
                : Any;
        }
        if (node.Arr)
        {
            node.Items = lists && !s.TryGetProperty("prefixItems", out _) ? Compile(items, depth + 1) : Any;
        }
        if (node.Obj)
        {
            Object(node, s, declares ? props : default, alternatives, depth);
        }
        return node;
    }

    private void Object(JsonSchemaNode node, JsonElement s, JsonElement props, List<JsonElement> alternatives, int depth)
    {
        var required = s.TryGetProperty("required", out var req) && req.ValueKind == JsonValueKind.Array
            ? req.EnumerateArray().Where(x => x.ValueKind == JsonValueKind.String).Select(x => x.GetString()!).ToHashSet(StringComparer.Ordinal)
            : [];
        node.Properties = [];
        if (props.ValueKind == JsonValueKind.Object)
        {
            foreach (var p in props.EnumerateObject())
            {
                node.Properties.Add((p.Name, Compile(p.Value, depth + 1), required.Contains(p.Name) && Writable(p.Name)));
            }
            JsonSchemaNode.Relate(node, props);
        }
        bool open = MayDeclareMore.Any(k => s.TryGetProperty(k, out _)) ||
            alternatives.Any(a => a.ValueKind == JsonValueKind.Object && (a.TryGetProperty("properties", out _) || a.TryGetProperty("$ref", out _)));
        if (s.TryGetProperty("additionalProperties", out var more))
        {
            node.Extra = more.ValueKind == JsonValueKind.False ? null : open ? Any : Compile(more, depth + 1);
        }
        else if (props.ValueKind != JsonValueKind.Object)
        {
            open = true;
        }
        if (open)
        {
            node.Extra ??= Any;
        }
        // Required but not described: a call needs it, with any value.
        foreach (string name in required.Where(n => Writable(n) && node.Properties.All(p => p.Name != n)))
        {
            node.Properties.Add((name, Any, true));
            node.OnlyFor?.Add(null);
            node.Excludes?.Add(0);
        }
        if (node.Properties.Count > 64)
        {
            node.Excludes = null;   // a bit each
        }
        node.AnyOrder = node.Properties.Count <= 64;
    }

    /// <summary>One of several schemas. What they agree on is held; where two say different things of the same kind of value,
    /// that kind is free.</summary>
    private JsonSchemaNode Union(List<JsonElement> alternatives, int depth)
    {
        var alts = alternatives.Select(a => Compile(a, depth + 1)).ToList();
        if (alts.Any(a => ReferenceEquals(a, Any) || _unfinished.Contains(a)))
        {
            return Any;
        }
        if (alts.Count == 1)
        {
            return alts[0];
        }
        var node = new JsonSchemaNode { AnyOrder = true };
        // Nothing but null: it adds null to the others.
        static bool NullOnly(JsonSchemaNode a) => a.Enum is { } e ? e.All(v => v == "null") : a.Null && !(a.Obj || a.Arr || a.Str || a.Num || a.Int || a.Bool);
        bool takesNull = alts.Any(NullOnly);
        alts.RemoveAll(NullOnly);
        if (alts.Count > 0 && alts.All(a => a.Enum is not null))
        {
            node.Enum = alts.SelectMany(a => a.Enum!).Distinct().ToList();
        }
        else
        {
            foreach (var a in alts)
            {
                if (a.Enum is null)
                {
                    node.Obj |= a.Obj; node.Arr |= a.Arr; node.Str |= a.Str; node.Num |= a.Num; node.Int |= a.Int; node.Bool |= a.Bool; node.Null |= a.Null;
                }
                foreach (string v in a.Enum ?? [])
                {
                    _ = v[0] switch { '{' => node.Obj = true, '[' => node.Arr = true, '"' => node.Str = true, 't' or 'f' => node.Bool = true, 'n' => node.Null = true, _ => node.Num = true };
                }
            }
            JsonSchemaNode? Single(Func<JsonSchemaNode, bool> kind) => alts.Where(a => a.Enum is not null || kind(a)).ToList() is [{ Enum: null } one] ? one : null;
            if (Single(a => a.Obj) is { } o)
            {
                (node.Properties, node.Extra, node.AnyOrder, node.Discriminator, node.OnlyFor, node.Excludes) =
                    (o.Properties, o.Extra, o.AnyOrder, o.Discriminator, o.OnlyFor, o.Excludes);
            }
            else
            {
                (node.Properties, node.Extra) = ([], Any);
            }
            node.Items = Single(a => a.Arr)?.Items ?? Any;
            node.MaxLength = Single(a => a.Str)?.MaxLength ?? LongestString;
        }
        if (takesNull)
        {
            AllowNull(node);
        }
        return node;
    }

    private JsonSchemaNode Referred(string reference, int depth)
    {
        if (_refs.TryGetValue(reference, out var known))
        {
            return known;
        }
        JsonElement target;
        try
        {
            target = JsonSchemaNode.Resolve(_root, reference);
        }
        catch (ArgumentException)
        {
            return _refs[reference] = Any;
        }
        // Filled in below: what it refers to may refer back to it.
        var node = _refs[reference] = new JsonSchemaNode();
        _unfinished.Add(node);
        var compiled = Compile(target, depth + 1);
        node.Become(_unfinished.Contains(compiled) ? Any : compiled);
        _unfinished.Remove(node);
        return ReferenceEquals(compiled, Any) ? _refs[reference] = Any : node;
    }

    private static bool Allow(JsonSchemaNode node, string type)
    {
        switch (type)
        {
            case "object": node.Obj = true; return true;
            case "array": node.Arr = true; return true;
            case "string": node.Str = true; return true;
            case "number": node.Num = true; return true;
            case "integer": node.Int = true; return true;
            case "boolean": node.Bool = true; return true;
            case "null": node.Null = true; return true;
            default: return false;
        }
    }

    private static void AllowNull(JsonSchemaNode node)
    {
        node.Null = true;
        if (node.Enum is { } values && !values.Contains("null"))
        {
            values.Add("null");
        }
    }

    // A key takes no escapes, so one that needs them cannot be asked for.
    private static bool Writable(string name) => name.All(c => c >= ' ' && c is not ('"' or '\\'));
}
