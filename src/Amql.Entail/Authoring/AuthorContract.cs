using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

namespace Amql.Entail.Authoring;

// ── entail author: contracts ──
//
// A contract is the whole statement of a bounded task: typed inputs in an explicit order, the type of the
// result, a checker that computes the expected result independently, and optionally the local operations a
// model may implement and compose. Nothing in a contract is evaluated: checkers are complete tables or the
// identity of a trusted built-in. See docs/entail-authoring.md for the schema.

/// <summary>The type of an input, a result or an intermediate value.</summary>
public enum AuthorType
{
    /// <summary>False or true; a bit input, a Boolean result. Written 0 and 1 in tables and frames.</summary>
    Bool,
    /// <summary>A whole number from 0 to 9.</summary>
    Digit,
    /// <summary>A signed whole number within <see cref="AuthorLimits.IntermediateBound"/>: only inside an expression.</summary>
    Int,
}

/// <summary>One named, typed input slot. Order is the order in the contract's array, never a JSON key order.</summary>
public sealed record AuthorInput(string Name, AuthorType Type);

/// <summary>
/// An independent reference: a complete table over the inputs' domain in lexicographic order (last slot varying
/// fastest), or the identity of a built-in checker resolved by application code.
/// </summary>
public sealed record AuthorChecker(string Kind, IReadOnlyList<int>? Values, string? Id, int Version)
{
    public string Identity => Kind == "table" ? "table:" + AuthorDigest.Of(string.Join(",", Values!)) : $"builtin:{Id}@{Version}";
}

/// <summary>A local operation a model may implement: positional inputs (a, b, …), a result type and its own checker.</summary>
public sealed record AuthorOperation(string Id, IReadOnlyList<AuthorType> Inputs, AuthorType Output, string Description, AuthorChecker Checker);

/// <summary>Bounds on a run. Every one of them is written into the run's manifest.</summary>
public sealed record AuthorLimits
{
    public int MaxInputs { get; init; } = 4;
    public long MaxDomain { get; init; } = 100_000;
    public int MaxNodes { get; init; } = 96;
    public int MaxDepth { get; init; } = 12;
    public int IntermediateBound { get; init; } = 1000;
    public int Repairs { get; init; } = 2;
    public int SearchCandidates { get; init; } = 100_000;
    public int SearchCost { get; init; } = 7;
    public int ModelCalls { get; init; } = 64;
    public int MaxReplyChars { get; init; } = 2048;
    public int MaxProgramChars { get; init; } = 400_000;
    public int WallSeconds { get; init; } = 3600;

    public JsonObject ToJson() => new()
    {
        ["max_inputs"] = MaxInputs, ["max_domain"] = MaxDomain, ["max_nodes"] = MaxNodes, ["max_depth"] = MaxDepth,
        ["intermediate_bound"] = IntermediateBound, ["repairs"] = Repairs, ["search_candidates"] = SearchCandidates,
        ["search_cost"] = SearchCost, ["model_calls"] = ModelCalls, ["max_reply_chars"] = MaxReplyChars,
        ["max_program_chars"] = MaxProgramChars, ["wall_seconds"] = WallSeconds,
    };

    private static readonly Dictionary<string, Func<AuthorLimits, long, AuthorLimits>> Setters = new(StringComparer.Ordinal)
    {
        ["max_inputs"] = (l, v) => l with { MaxInputs = (int)v }, ["max_domain"] = (l, v) => l with { MaxDomain = v },
        ["max_nodes"] = (l, v) => l with { MaxNodes = (int)v }, ["max_depth"] = (l, v) => l with { MaxDepth = (int)v },
        ["intermediate_bound"] = (l, v) => l with { IntermediateBound = (int)v }, ["repairs"] = (l, v) => l with { Repairs = (int)v },
        ["search_candidates"] = (l, v) => l with { SearchCandidates = (int)v }, ["search_cost"] = (l, v) => l with { SearchCost = (int)v },
        ["model_calls"] = (l, v) => l with { ModelCalls = (int)v }, ["max_reply_chars"] = (l, v) => l with { MaxReplyChars = (int)v },
        ["max_program_chars"] = (l, v) => l with { MaxProgramChars = (int)v }, ["wall_seconds"] = (l, v) => l with { WallSeconds = (int)v },
    };

    /// <summary>Hard ceilings no contract or request can raise past: the resource cap the docs state.</summary>
    public static readonly AuthorLimits Ceiling = new()
    {
        MaxInputs = 6, MaxDomain = 1_000_000, MaxNodes = 512, MaxDepth = 32, IntermediateBound = 1_000_000, Repairs = 8,
        SearchCandidates = 1_000_000, SearchCost = 12, ModelCalls = 1024, MaxReplyChars = 16_384, MaxProgramChars = 4_000_000, WallSeconds = 86_400,
    };

    /// <summary>These limits with the given overrides, each checked against <see cref="Ceiling"/>.</summary>
    public AuthorLimits With(JsonObject? overrides, List<string> problems, string where)
    {
        var result = this;
        if (overrides is null)
            return result;
        // Read back from text, so every value is a plain JSON number whatever type it was built from.
        var ceiling = JsonNode.Parse(Ceiling.ToJson().ToJsonString())!.AsObject();
        foreach (var (key, node) in overrides)
        {
            if (!Setters.TryGetValue(key, out var set))
            {
                problems.Add($"{where}: unknown limit '{key}'");
                continue;
            }
            if (node is not JsonValue v || !v.TryGetValue(out long value) || value < 1)
            {
                problems.Add($"{where}.{key}: a whole number of at least 1");
                continue;
            }
            if (value > ceiling[key]!.GetValue<long>())
            {
                problems.Add($"{where}.{key}: {value} is above the ceiling of {ceiling[key]}");
                continue;
            }
            result = set(result, value);
        }
        return result;
    }
}

/// <summary>How a valid frame is written: the opening mark, the separator between values and the closing mark.</summary>
public sealed record AuthorFrame(string Open, string Separator, string Close)
{
    public static readonly AuthorFrame Default = new("@", ":", "?");

    public string Write(IReadOnlyList<int> values) => Open + string.Join(Separator, values) + Close;
}

/// <summary>A validated contract.</summary>
public sealed class AuthorContract
{
    public const int SchemaVersion = 1;
    private static readonly Regex Name = new("^[A-Za-z_][A-Za-z0-9_]{0,31}$", RegexOptions.Compiled);

    /// <summary>Words of the expression grammar, which no name may take.</summary>
    public static readonly IReadOnlySet<string> Reserved = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
        { "and", "or", "not", "true", "false", "min", "max", "abs", "if" };

    public required string Id { get; init; }
    public required IReadOnlyList<AuthorInput> Inputs { get; init; }
    public required AuthorType Output { get; init; }
    public required string Goal { get; init; }
    public required AuthorChecker Checker { get; init; }
    public required IReadOnlyList<AuthorOperation> Operations { get; init; }
    public required AuthorLimits Limits { get; init; }
    public required AuthorFrame Frame { get; init; }
    /// <summary>The canonical text the contract was read from, and its digest: what a run's manifest records.</summary>
    public required string Canonical { get; init; }
    public string Digest => AuthorDigest.Of(Canonical);

    public IReadOnlyList<AuthorType> InputTypes => Inputs.Select(i => i.Type).ToList();

    /// <summary>The goal's reference table, expanded from a built-in checker when it is one.</summary>
    public IReadOnlyList<int> GoalTable => AuthorCheckers.Table(Checker, InputTypes, Output);

    public static AuthorContract Parse(string json, AuthorLimits? defaults = null)
    {
        var problems = new List<string>();
        var contract = TryParse(json, problems, defaults);
        if (contract is null)
            throw new AuthorException(AuthorFault.InvalidContract, string.Join("\n", problems));
        return contract;
    }

    public static AuthorContract? TryParse(string json, List<string> problems, AuthorLimits? defaults = null)
    {
        JsonObject root;
        try
        {
            root = JsonNode.Parse(json, documentOptions: new JsonDocumentOptions { AllowTrailingCommas = false, CommentHandling = JsonCommentHandling.Disallow })
                as JsonObject ?? throw new JsonException("not an object");
        }
        catch (JsonException e)
        {
            problems.Add($"not a JSON object: {e.Message}");
            return null;
        }
        Unknown(root, "$", problems, "version", "id", "inputs", "output", "goal", "checker", "operations", "limits", "frame");
        if ((int?)Number(root["version"]) != SchemaVersion)
            problems.Add($"$.version: must be {SchemaVersion}");
        string id = Text(root, "id", "$", problems) ?? "";
        if (id.Length > 0 && !Name.IsMatch(id))
            problems.Add("$.id: 1 to 32 letters, digits or '_', not starting with a digit");
        string goal = Text(root, "goal", "$", problems) ?? "";

        var limits = (defaults ?? new AuthorLimits()).With(root["limits"] as JsonObject, problems, "$.limits");
        if (root["limits"] is not null and not JsonObject)
            problems.Add("$.limits: an object");

        var inputs = new List<AuthorInput>();
        if (root["inputs"] is JsonArray list)
        {
            for (int i = 0; i < list.Count; i++)
            {
                string at = $"$.inputs[{i}]";
                if (list[i] is not JsonObject o)
                {
                    problems.Add($"{at}: an object");
                    continue;
                }
                Unknown(o, at, problems, "name", "type");
                string? name = Text(o, "name", at, problems);
                var type = InputType(Text(o, "type", at, problems), at, problems);
                if (name is null || type is null)
                    continue;
                if (!Name.IsMatch(name) || Reserved.Contains(name))
                    problems.Add($"{at}.name: '{name}' is not a usable name (letters, digits and '_', not a reserved word)");
                else if (inputs.Any(x => string.Equals(x.Name, name, StringComparison.OrdinalIgnoreCase)))
                    problems.Add($"{at}.name: '{name}' is used twice");
                else
                    inputs.Add(new AuthorInput(name, type.Value));
            }
            if (list.Count == 0)
                problems.Add("$.inputs: at least one input");
            if (list.Count > limits.MaxInputs)
                problems.Add($"$.inputs: {list.Count} inputs, above the limit of {limits.MaxInputs}");
        }
        else
            problems.Add("$.inputs: an array of {name, type}");
        var output = ResultType(Text(root, "output", "$", problems), "$.output", problems);

        var frame = AuthorFrame.Default;
        if (root["frame"] is JsonObject f)
        {
            Unknown(f, "$.frame", problems, "open", "separator", "close");
            frame = new AuthorFrame(Mark(f, "open", frame.Open, problems), Mark(f, "separator", frame.Separator, problems), Mark(f, "close", frame.Close, problems));
            if (new[] { frame.Open, frame.Separator, frame.Close }.Distinct().Count() < 3)
                problems.Add("$.frame: open, separator and close must differ");
        }
        else if (root["frame"] is not null)
            problems.Add("$.frame: an object");

        AuthorChecker? checker = null;
        if (output is not null && root["inputs"] is JsonArray all && inputs.Count == all.Count)
            checker = ReadChecker(root["checker"], "$.checker", inputs.Select(x => x.Type).ToList(), output.Value, limits, problems);

        var operations = new List<AuthorOperation>();
        if (root["operations"] is JsonArray ops)
        {
            for (int i = 0; i < ops.Count; i++)
            {
                string at = $"$.operations[{i}]";
                if (ops[i] is not JsonObject o)
                {
                    problems.Add($"{at}: an object");
                    continue;
                }
                Unknown(o, at, problems, "id", "inputs", "output", "description", "checker");
                string? opId = Text(o, "id", at, problems);
                string description = Text(o, "description", at, problems) ?? "";
                var opOutput = ResultType(Text(o, "output", at, problems), at + ".output", problems);
                var types = new List<AuthorType>();
                if (o["inputs"] is JsonArray ts && ts.Count > 0)
                {
                    for (int j = 0; j < ts.Count; j++)
                        if (InputType((string?)(ts[j] as JsonValue), $"{at}.inputs[{j}]", problems) is { } t)
                            types.Add(t);
                    if (ts.Count > limits.MaxInputs)
                        problems.Add($"{at}.inputs: {ts.Count} inputs, above the limit of {limits.MaxInputs}");
                }
                else
                    problems.Add($"{at}.inputs: a non-empty array of types");
                if (opId is null || opOutput is null)
                    continue;
                if (!Name.IsMatch(opId) || Reserved.Contains(opId))
                    problems.Add($"{at}.id: '{opId}' is not a usable name");
                else if (operations.Any(x => string.Equals(x.Id, opId, StringComparison.OrdinalIgnoreCase)) ||
                         inputs.Any(x => string.Equals(x.Name, opId, StringComparison.OrdinalIgnoreCase)) ||
                         string.Equals(opId, id, StringComparison.OrdinalIgnoreCase))
                    problems.Add($"{at}.id: '{opId}' collides with another name in the contract");
                else if (types.Count == (o["inputs"] as JsonArray)?.Count &&
                         ReadChecker(o["checker"], at + ".checker", types, opOutput.Value, limits, problems) is { } c)
                    operations.Add(new AuthorOperation(opId, types, opOutput.Value, description, c));
            }
        }
        else if (root["operations"] is not null)
            problems.Add("$.operations: an array");

        if (problems.Count > 0 || checker is null || output is null)
            return null;
        // The canonical form: what the run records and digests. Key order is fixed here, not taken from the input.
        var canonical = new JsonObject
        {
            ["version"] = SchemaVersion, ["id"] = id, ["goal"] = goal,
            ["inputs"] = new JsonArray(inputs.Select(x => (JsonNode)new JsonObject { ["name"] = x.Name, ["type"] = TypeName(x.Type, input: true) }).ToArray()),
            ["output"] = TypeName(output.Value, input: false),
            ["checker"] = CheckerJson(checker),
            ["operations"] = new JsonArray(operations.Select(op => (JsonNode)new JsonObject
            {
                ["id"] = op.Id, ["inputs"] = new JsonArray(op.Inputs.Select(t => (JsonNode)TypeName(t, input: true)).ToArray()),
                ["output"] = TypeName(op.Output, input: false), ["description"] = op.Description, ["checker"] = CheckerJson(op.Checker),
            }).ToArray()),
            ["frame"] = new JsonObject { ["open"] = frame.Open, ["separator"] = frame.Separator, ["close"] = frame.Close },
            ["limits"] = limits.ToJson(),
        };
        return new AuthorContract
        {
            Id = id, Inputs = inputs, Output = output.Value, Goal = goal, Checker = checker, Operations = operations,
            Limits = limits, Frame = frame, Canonical = canonical.ToJsonString(),
        };
    }

    public AuthorOperation? Operation(string id) => Operations.FirstOrDefault(o => string.Equals(o.Id, id, StringComparison.Ordinal));

    public static string TypeName(AuthorType t, bool input) => t switch
    {
        AuthorType.Bool => input ? "bit" : "bool",
        AuthorType.Digit => "digit",
        _ => "int",
    };

    private static JsonObject CheckerJson(AuthorChecker c) => c.Kind == "table"
        ? new JsonObject { ["kind"] = "table", ["values"] = new JsonArray(c.Values!.Select(v => (JsonNode)v).ToArray()) }
        : new JsonObject { ["kind"] = "builtin", ["id"] = c.Id, ["version"] = c.Version };

    private static AuthorChecker? ReadChecker(JsonNode? node, string at, IReadOnlyList<AuthorType> inputs, AuthorType output, AuthorLimits limits, List<string> problems)
    {
        if (node is not JsonObject o)
        {
            problems.Add($"{at}: a checker object ({{\"kind\":\"table\",\"values\":[…]}} or {{\"kind\":\"builtin\",\"id\":…,\"version\":…}})");
            return null;
        }
        long size;
        try
        {
            size = AuthorDomain.Size(inputs);
        }
        catch (OverflowException)
        {
            problems.Add($"{at}: the input domain is too large to count");
            return null;
        }
        if (size > limits.MaxDomain)
        {
            problems.Add($"{at}: the input domain has {size} tuples, above the limit of {limits.MaxDomain}");
            return null;
        }
        switch ((string?)(o["kind"] as JsonValue))
        {
            case "table":
            {
                Unknown(o, at, problems, "kind", "values");
                if (o["values"] is not JsonArray values)
                {
                    problems.Add($"{at}.values: an array");
                    return null;
                }
                if (values.Count != size)
                {
                    problems.Add($"{at}.values: {values.Count} entries, but the domain has {size} tuples (an incomplete or oversized table)");
                    return null;
                }
                var table = new List<int>(values.Count);
                int max = output == AuthorType.Bool ? 1 : 9;
                for (int i = 0; i < values.Count; i++)
                {
                    if (values[i] is not JsonValue v || !v.TryGetValue(out int x) || x < 0 || x > max)
                    {
                        problems.Add($"{at}.values[{i}]: {values[i]?.ToJsonString() ?? "null"} is outside the result's domain 0..{max}");
                        return null;
                    }
                    table.Add(x);
                }
                return new AuthorChecker("table", table, null, 0);
            }
            case "builtin":
            {
                Unknown(o, at, problems, "kind", "id", "version");
                string? id = Text(o, "id", at, problems);
                int version = (int?)Number(o["version"]) ?? 0;
                if (id is null)
                    return null;
                var c = new AuthorChecker("builtin", null, id, version);
                if (!AuthorCheckers.Known(c, inputs, output, out var why))
                {
                    problems.Add($"{at}: {why}");
                    return null;
                }
                return c;
            }
            default:
                problems.Add($"{at}.kind: 'table' or 'builtin'");
                return null;
        }
    }

    private static string Mark(JsonObject o, string key, string fallback, List<string> problems)
    {
        if (o[key] is null)
            return fallback;
        string? s = (string?)(o[key] as JsonValue);
        if (s is not { Length: 1 } || char.IsLetterOrDigit(s[0]) || char.IsWhiteSpace(s[0]) || s[0] is '{' or '}' or '"' or '\\' or '-' || s[0] > '~')
        {
            problems.Add($"$.frame.{key}: one printable ASCII character that is not a letter, digit, blank, brace, quote, backslash or '-'");
            return fallback;
        }
        return s;
    }

    private static AuthorType? InputType(string? s, string at, List<string> problems) => s switch
    {
        "bit" => AuthorType.Bool,
        "digit" => AuthorType.Digit,
        null => null,
        _ => Fail<AuthorType?>(problems, $"{at}: input type '{s}' is not 'bit' or 'digit'"),
    };

    private static AuthorType? ResultType(string? s, string at, List<string> problems) => s switch
    {
        "bool" => AuthorType.Bool,
        "digit" => AuthorType.Digit,
        null => null,
        _ => Fail<AuthorType?>(problems, $"{at}: result type '{s}' is not 'bool' or 'digit'"),
    };

    private static T Fail<T>(List<string> problems, string message)
    {
        problems.Add(message);
        return default!;
    }

    private static string? Text(JsonObject o, string key, string at, List<string> problems)
    {
        if (o[key] is JsonValue v && v.TryGetValue(out string? s) && s.Length > 0)
            return s;
        problems.Add($"{at}.{key}: a non-empty string");
        return null;
    }

    private static long? Number(JsonNode? n) => n is JsonValue v && v.TryGetValue(out long x) ? x : null;

    private static void Unknown(JsonObject o, string at, List<string> problems, params string[] known)
    {
        foreach (var (key, _) in o)
            if (Array.IndexOf(known, key) < 0)
                problems.Add($"{at}: unknown field '{key}'");
    }
}

/// <summary>The finite domain of a list of input types, enumerated in lexicographic order with the last slot fastest.</summary>
public static class AuthorDomain
{
    public static int Width(AuthorType t) => t == AuthorType.Bool ? 2 : 10;

    /// <summary>The number of tuples, with checked arithmetic.</summary>
    public static long Size(IReadOnlyList<AuthorType> types)
    {
        long n = 1;
        foreach (var t in types)
            n = checked(n * Width(t));
        return n;
    }

    public static IEnumerable<int[]> Tuples(IReadOnlyList<AuthorType> types)
    {
        long size = Size(types);
        var xs = new int[types.Count];
        for (long k = 0; k < size; k++)
        {
            long rest = k;
            for (int i = types.Count - 1; i >= 0; i--)
            {
                int w = Width(types[i]);
                xs[i] = (int)(rest % w);
                rest /= w;
            }
            yield return (int[])xs.Clone();
        }
    }

    /// <summary>The position of a tuple in the table, or -1 when a value is outside its slot's domain.</summary>
    public static long Index(IReadOnlyList<AuthorType> types, IReadOnlyList<int> values)
    {
        long index = 0;
        for (int i = 0; i < types.Count; i++)
        {
            int w = Width(types[i]);
            if (values[i] < 0 || values[i] >= w)
                return -1;
            index = index * w + values[i];
        }
        return index;
    }
}

/// <summary>Trusted built-in checkers, resolved by identity in application code. A contract can name one; it cannot add one.</summary>
public static class AuthorCheckers
{
    private sealed record Builtin(string Id, int Version, int Arity, AuthorType Input, AuthorType Output, Func<int[], int> Compute);

    // Versioned: a changed definition is a new version, so an old run's evidence never silently applies to it.
    private static readonly Builtin[] Registry =
    {
        new("parity", 1, -1, AuthorType.Bool, AuthorType.Bool, xs => xs.Sum() % 2),
        new("majority", 1, -1, AuthorType.Bool, AuthorType.Bool, xs => xs.Sum() * 2 > xs.Length ? 1 : 0),
        new("all", 1, -1, AuthorType.Bool, AuthorType.Bool, xs => xs.All(x => x == 1) ? 1 : 0),
        new("any", 1, -1, AuthorType.Bool, AuthorType.Bool, xs => xs.Any(x => x == 1) ? 1 : 0),
        new("count_capped", 1, -1, AuthorType.Bool, AuthorType.Digit, xs => Math.Min(9, xs.Sum())),
        new("sum_capped", 1, -1, AuthorType.Digit, AuthorType.Digit, xs => Math.Min(9, xs.Sum())),
        new("abs_diff", 1, 2, AuthorType.Digit, AuthorType.Digit, xs => Math.Abs(xs[0] - xs[1])),
        new("manhattan_capped", 1, 4, AuthorType.Digit, AuthorType.Digit, xs => Math.Min(9, Math.Abs(xs[0] - xs[2]) + Math.Abs(xs[1] - xs[3]))),
    };

    public static IEnumerable<string> Names => Registry.Select(b => $"{b.Id}@{b.Version}");

    public static bool Known(AuthorChecker c, IReadOnlyList<AuthorType> inputs, AuthorType output, out string why)
    {
        var b = Registry.FirstOrDefault(x => x.Id == c.Id && x.Version == c.Version);
        if (b is null)
        {
            why = $"no built-in checker '{c.Id}' version {c.Version} (known: {string.Join(", ", Names)})";
            return false;
        }
        if ((b.Arity > 0 && inputs.Count != b.Arity) || inputs.Any(t => t != b.Input) || output != b.Output)
        {
            why = $"built-in checker '{c.Id}@{c.Version}' takes {(b.Arity > 0 ? b.Arity.ToString() : "any number of")} " +
                  $"{AuthorContract.TypeName(b.Input, true)} inputs and gives {AuthorContract.TypeName(b.Output, false)}";
            return false;
        }
        why = "";
        return true;
    }

    /// <summary>The checker's complete table over the domain.</summary>
    public static IReadOnlyList<int> Table(AuthorChecker c, IReadOnlyList<AuthorType> inputs, AuthorType output)
    {
        if (c.Kind == "table")
            return c.Values!;
        if (!Known(c, inputs, output, out var why))
            throw new AuthorException(AuthorFault.InvalidContract, why);
        var b = Registry.First(x => x.Id == c.Id && x.Version == c.Version);
        return AuthorDomain.Tuples(inputs).Select(b.Compute).ToList();
    }
}

public static class AuthorDigest
{
    public static string Of(string text) => Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(text))).ToLowerInvariant();

    public static string OfFile(string path) => Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(path))).ToLowerInvariant();
}

/// <summary>Why a step did not succeed. Each is reported separately: a timeout is never a failed reasoning test.</summary>
public enum AuthorFault
{
    InvalidContract,
    UnsupportedSyntax,
    TypeError,
    ModelError,
    CompilerDivergence,
    Infrastructure,
    VerifierFailure,
    BudgetExhausted,
    Cancelled,
    QualificationFailed,
    Tampered,
}

public sealed class AuthorException(AuthorFault fault, string message) : Exception(message)
{
    public AuthorFault Fault { get; } = fault;
}
