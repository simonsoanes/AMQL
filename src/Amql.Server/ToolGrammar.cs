using System.Text.Json;

namespace Amql.Server;

/// <summary>What constrained decoding asks of a grammar: whether a piece of text may come
/// next, taking it, and whether the reply may end where it stands.</summary>
public interface ITokenConstraint
{
    bool Accepts(string text);

    void Advance(string text);

    bool CanEnd { get; }
}

/// <summary>The tools a request offers, compiled for <see cref="CallConstraint"/>: each
/// tool's parameters, which are required, and the schema of those that are not plain text.</summary>
public sealed class ToolGrammar
{
    /// <param name="Choices">For a string enum: the values, written bare as a template that writes strings bare does.</param>
    /// <param name="Seen">For a string held to the values seen in the conversation (<see cref="WithSeen"/>): those values.</param>
    public sealed record Parameter(string Name, bool Required, JsonSchemaNode? Json, IReadOnlyList<string>? Choices = null,
        SeenValues? Seen = null);

    /// <param name="Arguments">The arguments as one object, for a syntax that writes them as one.</param>
    /// <param name="Through">For a wrapper (<see cref="WithWrapped"/>): what it takes once its first parameter names a tool, by
    /// that name. Until then it takes only the name.</param>
    public sealed record Tool(string Name, IReadOnlyList<Parameter> Parameters, JsonSchemaNode Arguments, IReadOnlyDictionary<string, Tool>? Through = null);

    // A value the model writes for a file is as long as the file.
    private const int LongestString = 1 << 22;

    public IReadOnlyList<Tool> Tools { get; }

    private ToolGrammar(IReadOnlyList<Tool> tools) => Tools = tools;

    /// <summary>Compiles chat-form tools (<c>{"type":"function","function":{name, parameters}}</c>).
    /// A parameter typed string (or not typed) is free text; any other is held to its schema
    /// as JSON. A schema this build cannot compile leaves that parameter free text.</summary>
    public static ToolGrammar Compile(IReadOnlyList<JsonElement> tools)
    {
        var list = new List<Tool>();
        foreach (var t in tools)
        {
            var f = t.TryGetProperty("function", out var fn) ? fn : t;
            if (!f.TryGetProperty("name", out var n) || n.GetString() is not { Length: > 0 } name)
            {
                continue;
            }
            var parameters = new List<Parameter>();
            if (f.TryGetProperty("parameters", out var ps) && ps.ValueKind == JsonValueKind.Object &&
                ps.TryGetProperty("properties", out var props) && props.ValueKind == JsonValueKind.Object)
            {
                var required = ps.TryGetProperty("required", out var req) && req.ValueKind == JsonValueKind.Array
                    ? req.EnumerateArray().Select(x => x.GetString()).ToHashSet()
                    : new HashSet<string?>();
                foreach (var p in props.EnumerateObject())
                {
                    JsonSchemaNode? json = null;
                    List<string>? choices = null;
                    try
                    {
                        var node = JsonSchemaNode.Compile(p.Value);
                        if (node.Enum is { } values && values.All(e => e.StartsWith('"')))
                        {
                            // A string enum: one of its values, bare.
                            choices = values.Select(e => JsonSerializer.Deserialize<string>(e)!).ToList();
                        }
                        else if (!node.Str)
                        {
                            json = node;   // not text: held to its schema as JSON
                        }
                    }
                    catch (ArgumentException)
                    {
                    }
                    parameters.Add(new Parameter(p.Name, required.Contains(p.Name), json, choices));
                }
            }
            list.Add(new Tool(name, parameters, ArgumentsOf(f.TryGetProperty("parameters", out var all) ? all : default)));
        }
        return new ToolGrammar(list);
    }

    /// <summary>
    /// This grammar with the arguments <paramref name="seen"/> names held to the values seen in the
    /// conversation: a string written bare (between a template's parameter marks) or in JSON may then
    /// only be one of them, ended where a whole value is. Only plain string arguments are held (not an
    /// enum, which has its own list, nor an array or an object), and only those named, so a tool that
    /// creates things stays free. Unchanged when <paramref name="seen"/> is null or names nothing here.
    /// </summary>
    public ToolGrammar WithSeen(SeenArguments? seen)
    {
        if (seen is null || seen.Values.Count == 0 || !Tools.Any(t => seen.Rule.Arguments.ContainsKey(t.Name)))
        {
            return this;
        }
        var tools = new List<Tool>();
        foreach (var tool in Tools)
        {
            if (!seen.Rule.Arguments.ContainsKey(tool.Name))
            {
                tools.Add(tool);
                continue;
            }
            var parameters = tool.Parameters.Select(p => p.Json is null && p.Choices is null && seen.Rule.Holds(tool.Name, p.Name)
                ? p with { Seen = seen.Values } : p).ToList();
            tools.Add(tool with { Parameters = parameters, Arguments = Held(tool.Name, tool.Arguments, seen) });
        }
        return new ToolGrammar(tools);
    }

    // A string and nothing else: no list of its own, no other type it may be.
    private static bool Plain(JsonSchemaNode node) => node.Str && node.Enum is null && !node.Obj && !node.Arr;

    /// <summary>
    /// This grammar with the calls of one function, a wrapper that takes a tool's <c>name</c> and <c>arguments</c>, held to the
    /// tools it reaches: the name comes first and is one of theirs, and the arguments are then that tool's, which may be left
    /// out only where it requires none. Other parameters the wrapper declares come after. Unchanged when
    /// <paramref name="wrapped"/> is null or its function is not one of these tools.
    /// </summary>
    public ToolGrammar WithWrapped(WrapperGrammar? wrapped, SeenArguments? seen = null)
    {
        if (wrapped is null || Tools.FirstOrDefault(t => t.Name == wrapped.Function) is not { } wrapper)
        {
            return this;
        }
        var names = wrapped.Tools.Select(t => t.Name).ToList();
        var name = new Parameter(WrappedTools.Name, true, null, new NameChoices(names));
        var named = new JsonSchemaNode { Str = true, Enum = names.Select(n => JsonSerializer.Serialize(n)).Order(StringComparer.Ordinal).ToList(), EnumSorted = true };
        var others = wrapper.Parameters.Where(p => p.Name is not (WrappedTools.Name or WrappedTools.Arguments)).ToList();
        var otherNodes = (wrapper.Arguments.Properties ?? []).Where(p => p.Name is not (WrappedTools.Name or WrappedTools.Arguments)).ToList();

        var through = new Dictionary<string, Tool>(StringComparer.Ordinal);
        var byValue = new Dictionary<string, (JsonSchemaNode, bool)>(StringComparer.Ordinal);
        foreach (var (tool, schema) in wrapped.Tools)
        {
            var arguments = seen is not null && seen.Values.Count > 0 ? Held(tool, schema, seen) : schema;
            bool required = arguments.Properties!.Any(p => p.Required);
            byValue[JsonSerializer.Serialize(tool)] = (arguments, required);
            through[tool] = new Tool(wrapper.Name, [name, new Parameter(WrappedTools.Arguments, required, arguments), .. others], new JsonSchemaNode
            {
                Obj = true, AnyOrder = true, Properties = [(WrappedTools.Name, named, true), (WrappedTools.Arguments, arguments, required), .. otherNodes],
            });
        }
        var whole = new JsonSchemaNode
        {
            // In this order: the name is known before the arguments start.
            Obj = true, Properties = [(WrappedTools.Name, named, true), (WrappedTools.Arguments, JsonSchemaNode.AnyObject(), false), .. otherNodes],
            Discriminator = 0, ByValue = byValue,
        };
        return new ToolGrammar(Tools.Select(t => ReferenceEquals(t, wrapper) ? new Tool(t.Name, [name], whole, through) : t).ToList());
    }

    // The arguments of a tool with those a rule names held to the values seen.
    private static JsonSchemaNode Held(string tool, JsonSchemaNode arguments, SeenArguments seen)
    {
        if (arguments.Properties is not { } props || !props.Any(p => Plain(p.Node) && seen.Rule.Holds(tool, p.Name)))
        {
            return arguments;
        }
        arguments = arguments.Clone();
        arguments.Properties = props.Select(p =>
        {
            if (!Plain(p.Node) || !seen.Rule.Holds(tool, p.Name))
            {
                return p;
            }
            var held = p.Node.Clone();
            held.Seen = seen.Values;
            return (p.Name, held, p.Required);
        }).ToList();
        return arguments;
    }

    /// <summary>A long list of choices, looked up in order rather than one by one: every candidate token asks.</summary>
    internal sealed class NameChoices(IReadOnlyList<string> names) : IReadOnlyList<string>
    {
        private readonly string[] _sorted = names.Order(StringComparer.Ordinal).ToArray();

        public int Count => _sorted.Length;

        public string this[int index] => _sorted[index];

        public bool Holds(string name) => Array.BinarySearch(_sorted, name, StringComparer.Ordinal) >= 0;

        /// <summary>Whether a name starts with <paramref name="start"/> (or is it).</summary>
        public bool Starts(string start)
        {
            int at = Array.BinarySearch(_sorted, start, StringComparer.Ordinal);
            return at >= 0 || (~at < _sorted.Length && _sorted[~at].StartsWith(start, StringComparison.Ordinal));
        }

        public IEnumerator<string> GetEnumerator() => ((IEnumerable<string>)_sorted).GetEnumerator();

        System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator() => GetEnumerator();
    }

    /// <summary>The schema a tool's arguments are held to: its parameters, in any order.</summary>
    private static JsonSchemaNode ArgumentsOf(JsonElement parameters)
    {
        var node = new JsonSchemaNode { Obj = true, AnyOrder = true, Properties = new() };
        if (parameters.ValueKind != JsonValueKind.Object || !parameters.TryGetProperty("properties", out var props) || props.ValueKind != JsonValueKind.Object)
        {
            return node;
        }
        try
        {
            node = JsonSchemaNode.Compile(parameters);
        }
        catch (ArgumentException)
        {
            // Something in it does not compile: that parameter takes any value.
            var required = parameters.TryGetProperty("required", out var req) && req.ValueKind == JsonValueKind.Array
                ? req.EnumerateArray().Select(x => x.GetString()).ToHashSet()
                : new HashSet<string?>();
            foreach (var p in props.EnumerateObject())
            {
                JsonSchemaNode value;
                try
                {
                    value = JsonSchemaNode.Compile(p.Value);
                }
                catch (ArgumentException)
                {
                    value = JsonSchemaNode.Any();
                }
                node.Properties!.Add((p.Name, value, required.Contains(p.Name)));
            }
        }
        node.Obj = true;
        node.Arr = node.Str = node.Num = node.Int = node.Bool = node.Null = false;
        node.Relax(LongestString);
        return node;
    }
}
