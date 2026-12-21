using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Amql.Classify;

/// <summary>A rules file could not be read: the message says where and what, in words.</summary>
public sealed class ClassifyRulesException(string message, Exception? inner = null) : Exception(message, inner);

/// <summary>
/// Everything about how a data set is read, judged and written: one <c>*.classify.json</c> document
/// (docs/classify.md, "Rules file"). Studio saves and reloads it; the CLI takes it with <c>--rules</c>.
/// The API key is never in it.
/// </summary>
public sealed partial class ClassifyRules
{
    /// <summary>The extension of a rules file.</summary>
    public const string Extension = ".classify.json";

    public int Version { get; set; } = 1;
    public string? Name { get; set; }
    public InputSpec Input { get; set; } = new();
    public ClassifierSpec Classifier { get; set; } = new();

    /// <summary>Rules tried before the classifier is asked; they see columns only.</summary>
    public List<RuleSpec> Before { get; set; } = new();

    /// <summary>Rules tried on the decision, in order; the first that matches decides the row.</summary>
    public List<RuleSpec> Rules { get; set; } = new();

    /// <summary>What happens to a row no rule matched. Missing in the file: the row is dropped.</summary>
    public RuleOutcome Otherwise { get; set; } = new();

    /// <summary>The output sets by name, in the file's order.</summary>
    public OrderedDictionary<string, OutputSpec> Outputs { get; set; } = new(StringComparer.Ordinal);

    public BlockSpec Block { get; set; } = new();

    // ── reading ──────────────────────────────────────────────────────────

    /// <summary>Reads a rules file.</summary>
    public static ClassifyRules Load(string path)
    {
        string text;
        try
        {
            text = File.ReadAllText(path);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            throw new ClassifyRulesException($"The rules file {path} cannot be read: {e.Message}", e);
        }
        return Parse(text);
    }

    /// <summary>Reads rules from their JSON text.</summary>
    public static ClassifyRules Parse(string json)
    {
        JsonNode? root;
        try
        {
            root = JsonNode.Parse(json, documentOptions: new JsonDocumentOptions { AllowTrailingCommas = true, CommentHandling = JsonCommentHandling.Skip });
        }
        catch (JsonException e)
        {
            throw new ClassifyRulesException($"The rules are not valid JSON: {e.Message}", e);
        }
        if (root is not JsonObject o)
        {
            throw new ClassifyRulesException("The rules must be a JSON object.");
        }
        return FromJson(o);
    }

    public static ClassifyRules FromJson(JsonObject o)
    {
        var r = new ClassifyRules
        {
            Version = (int)(Long(o, "version", "version") ?? 1),
            Name = Str(o, "name", "name"),
        };
        if (Obj(o, "input", "input") is { } input)
        {
            r.Input = new InputSpec
            {
                Format = Str(input, "format", "input.format") ?? "auto",
                Delimiter = Str(input, "delimiter", "input.delimiter"),
                Header = Bool(input, "header", "input.header"),
                RecordPath = Str(input, "recordPath", "input.recordPath"),
                Columns = Strings(input, "columns", "input.columns") ?? new List<string>(),
            };
        }
        if (Obj(o, "classifier", "classifier") is { } c)
        {
            var spec = new ClassifierSpec
            {
                Kind = Str(c, "kind", "classifier.kind") ?? "classify",
                Server = Str(c, "server", "classifier.server") ?? "",
                Model = Str(c, "model", "classifier.model"),
                Text = Str(c, "text", "classifier.text"),
                Premise = Str(c, "premise", "classifier.premise"),
                Hypothesis = Str(c, "hypothesis", "classifier.hypothesis"),
                Questions = Obj(c, "questions", "classifier.questions")?.DeepClone().AsObject(),
                Answer = Str(c, "answer", "classifier.answer"),
                Batch = (int)(Long(c, "batch", "classifier.batch") ?? 32),
                Concurrency = (int)(Long(c, "concurrency", "classifier.concurrency") ?? 4),
                TimeoutSeconds = Double(c, "timeoutSeconds", "classifier.timeoutSeconds") ?? 120,
                Retries = (int)(Long(c, "retries", "classifier.retries") ?? 5),
            };
            switch (c["state"])
            {
                case null:
                    break;
                case JsonValue v when v.TryGetValue(out string? s):
                    spec.State = s;
                    break;
                case JsonArray:
                    spec.StateColumns = Strings(c, "state", "classifier.state");
                    break;
                default:
                    throw new ClassifyRulesException("classifier.state must be a template (text) or a list of column names.");
            }
            r.Classifier = spec;
        }
        r.Before = RuleList(o, "before");
        r.Rules = RuleList(o, "rules");
        if (Obj(o, "otherwise", "otherwise") is { } otherwise)
        {
            r.Otherwise = Outcome(otherwise, "otherwise");
        }
        if (Obj(o, "outputs", "outputs") is { } outputs)
        {
            foreach (var (name, node) in outputs)
            {
                string where = $"outputs.{name}";
                if (node is not JsonObject spec)
                {
                    throw new ClassifyRulesException($"{where} must be an object with format, record and train.");
                }
                r.Outputs[name] = new OutputSpec
                {
                    Format = Str(spec, "format", where + ".format") ?? "jsonl",
                    Record = Map(spec, "record", where + ".record"),
                    Train = Bool(spec, "train", where + ".train") ?? false,
                    Sample = Double(spec, "sample", where + ".sample"),
                    Limit = Long(spec, "limit", where + ".limit"),
                    HeldOut = ReadHeldOut(spec, where + ".heldOut"),
                };
            }
        }
        if (Obj(o, "block", "block") is { } block)
        {
            r.Block = new BlockSpec
            {
                Rows = Long(block, "rows", "block.rows") ?? 100_000,
                Megabytes = Double(block, "megabytes", "block.megabytes") ?? 256,
            };
        }
        r.Dedupe = ReadDedupe(o);
        return r;
    }

    private static List<RuleSpec> RuleList(JsonObject o, string name)
    {
        var list = new List<RuleSpec>();
        switch (o[name])
        {
            case null:
                return list;
            case JsonArray a:
                for (int i = 0; i < a.Count; i++)
                {
                    string where = $"{name}[{i + 1}]";
                    if (a[i] is not JsonObject rule)
                    {
                        throw new ClassifyRulesException($"{where} must be an object with name, when and then.");
                    }
                    list.Add(new RuleSpec
                    {
                        Name = Str(rule, "name", where + ".name"),
                        When = rule["when"] is null ? null : Group(rule["when"], where + ".when"),
                        Then = Obj(rule, "then", where + ".then") is { } then ? Outcome(then, where + ".then") : new RuleOutcome(),
                    });
                }
                return list;
            default:
                throw new ClassifyRulesException($"{name} must be a list of rules.");
        }
    }

    private static ConditionGroup Group(JsonNode? node, string where)
    {
        if (node is not JsonObject o)
        {
            throw new ClassifyRulesException($"{where} must be an object with \"all\" or \"any\".");
        }
        bool any = o.ContainsKey("any");
        if (any && o.ContainsKey("all"))
        {
            throw new ClassifyRulesException($"{where} has both \"all\" and \"any\"; use one.");
        }
        var list = o[any ? "any" : "all"];
        var group = new ConditionGroup { Any = any };
        if (list is null)
        {
            return group;
        }
        if (list is not JsonArray a)
        {
            throw new ClassifyRulesException($"{where}.{(any ? "any" : "all")} must be a list of conditions.");
        }
        for (int i = 0; i < a.Count; i++)
        {
            string at = $"{where}.{(any ? "any" : "all")}[{i + 1}]";
            if (a[i] is not JsonObject c)
            {
                throw new ClassifyRulesException($"{at} must be an object with field, op and value.");
            }
            group.Conditions.Add(new Condition
            {
                Field = Str(c, "field", at + ".field") ?? "",
                Op = Str(c, "op", at + ".op") ?? "",
                Value = c["value"]?.DeepClone(),
            });
        }
        return group;
    }

    private static HeldOutSpec? ReadHeldOut(JsonObject spec, string where)
    {
        if (Obj(spec, "heldOut", where) is not { } h)
        {
            return null;
        }
        return new HeldOutSpec
        {
            Share = Double(h, "share", where + ".share") ?? 0.02,
            By = h["by"] switch
            {
                null => new List<string>(),
                JsonValue v when v.TryGetValue(out string? one) => [one],
                _ => Strings(h, "by", where + ".by") ?? new List<string>(),
            },
        };
    }

    /// <summary>The folders a run writes rows to: each output, and after it its held-out twin when it has one.</summary>
    public IEnumerable<string> OutputFolders()
    {
        foreach (var (name, spec) in Outputs)
        {
            yield return name;
            if (spec.HeldOut is not null)
            {
                yield return OutputSpec.HeldOutName(name);
            }
        }
    }

    private static RuleOutcome Outcome(JsonObject o, string where) => new()
    {
        Output = Str(o, "output", where + ".output"),
        Set = Map(o, "set", where + ".set"),
    };

    // ── writing ──────────────────────────────────────────────────────────

    private static readonly JsonSerializerOptions Indented = new()
    {
        WriteIndented = true,
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
    };

    private static readonly JsonSerializerOptions Compact = new()
    {
        WriteIndented = false,
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
    };

    /// <summary>The rules as JSON, every property in a fixed order (the order of docs/classify.md).</summary>
    public JsonObject ToJson()
    {
        var c = Classifier;
        var o = new JsonObject
        {
            ["version"] = Version,
            ["name"] = Name,
            ["input"] = new JsonObject
            {
                ["format"] = Input.Format,
                ["delimiter"] = Input.Delimiter,
                ["header"] = Input.Header,
                ["recordPath"] = Input.RecordPath,
                ["columns"] = new JsonArray(Input.Columns.Select(x => (JsonNode?)x).ToArray()),
            },
            ["classifier"] = new JsonObject
            {
                ["kind"] = c.Kind,
                ["server"] = c.Server,
                ["model"] = c.Model,
                ["text"] = c.Text,
                ["premise"] = c.Premise,
                ["hypothesis"] = c.Hypothesis,
                ["state"] = c.StateColumns is { } cols ? new JsonArray(cols.Select(x => (JsonNode?)x).ToArray()) : (JsonNode?)c.State,
                ["questions"] = c.Questions?.DeepClone(),
                ["answer"] = c.Answer,
                ["batch"] = c.Batch,
                ["concurrency"] = c.Concurrency,
                ["timeoutSeconds"] = c.TimeoutSeconds,
                ["retries"] = c.Retries,
            },
            ["before"] = new JsonArray(Before.Select(x => (JsonNode?)RuleJson(x)).ToArray()),
            ["rules"] = new JsonArray(Rules.Select(x => (JsonNode?)RuleJson(x)).ToArray()),
            ["otherwise"] = OutcomeJson(Otherwise),
            ["outputs"] = OutputsJson(),
            ["block"] = new JsonObject { ["rows"] = Block.Rows, ["megabytes"] = Block.Megabytes },
        };
        if (Dedupe is { } dedupe)
        {
            // Before block; left out when off, so rules without it keep their text and their hash.
            var block = o["block"];
            o.Remove("block");
            o["dedupe"] = DedupeJson(dedupe);
            o["block"] = block;
        }
        return o;
    }

    private JsonObject OutputsJson()
    {
        var o = new JsonObject();
        foreach (var (name, spec) in Outputs)
        {
            var x = new JsonObject
            {
                ["format"] = spec.Format,
                ["record"] = MapJson(spec.Record),
                ["train"] = spec.Train,
            };
            // Written only when set, so rules without them keep their text and their hash.
            if (spec.Sample is { } sample)
            {
                x["sample"] = sample;
            }
            if (spec.Limit is { } limit)
            {
                x["limit"] = limit;
            }
            if (spec.HeldOut is { } held)
            {
                x["heldOut"] = new JsonObject
                {
                    ["share"] = held.Share,
                    ["by"] = new JsonArray(held.By.Select(b => (JsonNode?)b).ToArray()),
                };
            }
            o[name] = x;
        }
        return o;
    }

    private static JsonObject RuleJson(RuleSpec rule)
    {
        var o = new JsonObject { ["name"] = rule.Name };
        if (rule.When is { } when)
        {
            o["when"] = new JsonObject
            {
                [when.Any ? "any" : "all"] = new JsonArray(when.Conditions.Select(c =>
                {
                    var co = new JsonObject { ["field"] = c.Field, ["op"] = c.Op };
                    if (c.Value is not null)
                    {
                        co["value"] = c.Value.DeepClone();
                    }
                    return (JsonNode?)co;
                }).ToArray()),
            };
        }
        o["then"] = OutcomeJson(rule.Then);
        return o;
    }

    private static JsonObject OutcomeJson(RuleOutcome outcome)
    {
        var o = new JsonObject { ["output"] = outcome.Output };
        if (outcome.Set is { Count: > 0 } set)
        {
            o["set"] = MapJson(set);
        }
        return o;
    }

    private static JsonObject? MapJson(OrderedDictionary<string, string>? map)
    {
        if (map is null)
        {
            return null;
        }
        var o = new JsonObject();
        foreach (var (k, v) in map)
        {
            o[k] = v;
        }
        return o;
    }

    /// <summary>The rules as indented JSON text.</summary>
    public string ToJsonText() => ToJson().ToJsonString(Indented);

    /// <summary>Writes the rules (indented, stable order), through a temporary file so a reader never sees half.</summary>
    public void Save(string path)
    {
        string? dir = System.IO.Path.GetDirectoryName(System.IO.Path.GetFullPath(path));
        if (dir is not null)
        {
            Directory.CreateDirectory(dir);
        }
        string tmp = path + ".tmp";
        File.WriteAllText(tmp, ToJsonText() + "\n", new UTF8Encoding(false));
        File.Move(tmp, path, overwrite: true);
    }

    public ClassifyRules Clone() => FromJson(ToJson());

    /// <summary>
    /// A hash of what decides the results: the SHA-256 (lower-case hex) of the canonical JSON of the rules without
    /// <c>name</c>, <c>block</c> and the classifier's <c>server</c>, <c>batch</c>, <c>concurrency</c>,
    /// <c>timeoutSeconds</c> and <c>retries</c>, which change how a run goes but not what it writes, and without
    /// <c>dedupe.memoryMegabytes</c> (which rows are duplicates does not depend on it: a smaller budget only moves
    /// tables to files). The rest of <c>dedupe</c> is in it: switching deduplication on or off, or changing what it
    /// compares, changes which rows are written, so a resume is refused (rules without <c>dedupe</c> hash as they did
    /// before it existed). An output's <c>sample</c>, <c>limit</c> and <c>heldOut</c> are in it too (they decide which
    /// rows are written where) and are left out of the JSON when not set, so rules without them hash as before. A
    /// resume is refused when the hash changed.
    /// </summary>
    public string Hash()
    {
        var o = ToJson();
        o.Remove("name");
        o.Remove("block");
        var c = o["classifier"]!.AsObject();
        foreach (var k in new[] { "server", "batch", "concurrency", "timeoutSeconds", "retries" })
        {
            c.Remove(k);
        }
        (o["dedupe"] as JsonObject)?.Remove("memoryMegabytes");
        byte[] bytes = Encoding.UTF8.GetBytes(o.ToJsonString(Compact));
        return Convert.ToHexStringLower(SHA256.HashData(bytes));
    }

    // ── helpers ──────────────────────────────────────────────────────────

    private static string? Str(JsonObject o, string name, string where) => o[name] switch
    {
        null => null,
        JsonValue v when v.TryGetValue(out string? s) => s,
        _ => throw new ClassifyRulesException($"{where} must be text."),
    };

    private static bool? Bool(JsonObject o, string name, string where) => o[name] switch
    {
        null => null,
        JsonValue v when v.TryGetValue(out bool b) => b,
        _ => throw new ClassifyRulesException($"{where} must be true or false."),
    };

    private static double? Double(JsonObject o, string name, string where) => o[name] switch
    {
        null => null,
        JsonValue v when v.GetValueKind() == JsonValueKind.Number => double.Parse(v.ToJsonString(), NumberStyles.Float, CultureInfo.InvariantCulture),
        JsonValue v when v.TryGetValue(out string? s) && double.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out double d) => d,
        _ => throw new ClassifyRulesException($"{where} must be a number."),
    };

    private static long? Long(JsonObject o, string name, string where)
    {
        double? d = Double(o, name, where);
        if (d is null)
        {
            return null;
        }
        if (d != Math.Floor(d.Value) || double.IsInfinity(d.Value))
        {
            throw new ClassifyRulesException($"{where} must be a whole number.");
        }
        return (long)d.Value;
    }

    private static JsonObject? Obj(JsonObject o, string name, string where) => o[name] switch
    {
        null => null,
        JsonObject x => x,
        _ => throw new ClassifyRulesException($"{where} must be an object."),
    };

    private static List<string>? Strings(JsonObject o, string name, string where) => o[name] switch
    {
        null => null,
        JsonArray a => a.Select((n, i) => n is JsonValue v && v.TryGetValue(out string? s)
            ? s
            : throw new ClassifyRulesException($"{where}[{i + 1}] must be text.")).ToList(),
        _ => throw new ClassifyRulesException($"{where} must be a list of text."),
    };

    private static OrderedDictionary<string, string>? Map(JsonObject o, string name, string where)
    {
        if (Obj(o, name, where) is not { } m)
        {
            return null;
        }
        var map = new OrderedDictionary<string, string>(StringComparer.Ordinal);
        foreach (var (k, v) in m)
        {
            map[k] = v is JsonValue jv && jv.TryGetValue(out string? s) ? s : throw new ClassifyRulesException($"{where}.{k} must be a template (text).");
        }
        return map;
    }
}

/// <summary>How the input is read (<c>input</c>). <see cref="Columns"/> is what detection found when the rules were
/// made; the rules may use only columns a file has.</summary>
public sealed class InputSpec
{
    /// <summary><c>auto</c>, <c>csv</c>, <c>tsv</c>, <c>jsonl</c> or <c>json</c>.</summary>
    public string Format { get; set; } = "auto";

    /// <summary>One character (or <c>\t</c>, <c>tab</c>) overriding detection for delimited text; null detects.</summary>
    public string? Delimiter { get; set; }

    /// <summary>Whether the first line is a header; null detects.</summary>
    public bool? Header { get; set; }

    public string? RecordPath { get; set; }
    public List<string> Columns { get; set; } = new();

    /// <summary>The delimiter as a character, or null when none is set or it is not one character.</summary>
    public char? DelimiterChar => Delimiter switch
    {
        null or "" => null,
        "\\t" or "tab" or "TAB" => '\t',
        { Length: 1 } d => d[0],
        _ => null,
    };

    /// <summary>The options a reader takes.</summary>
    public InputOptions ToOptions() => new()
    {
        Format = Format,
        Delimiter = DelimiterChar,
        Header = Header,
        RecordPath = string.IsNullOrWhiteSpace(RecordPath) ? null : RecordPath,
    };
}

/// <summary>Which server and model judge the rows, and what each request carries (<c>classifier</c>).</summary>
public sealed class ClassifierSpec
{
    /// <summary><c>classify</c> (<c>POST /v1/classify</c>), <c>decisions</c> (<c>POST /v1/decisions</c>) or <c>none</c>
    /// (no classifier: no server, no model, no request; the rules see columns only).</summary>
    public string Kind { get; set; } = "classify";

    /// <summary>The server's base URL, <c>http://host:port</c>.</summary>
    public string Server { get; set; } = "";

    /// <summary>The model's id on the server; null lets the server choose (it does when one model can serve).</summary>
    public string? Model { get; set; }

    /// <summary>classify: the one input, a template.</summary>
    public string? Text { get; set; }

    /// <summary>classify: a pair's premise and hypothesis, templates.</summary>
    public string? Premise { get; set; }

    public string? Hypothesis { get; set; }

    /// <summary>decisions: the state as a template (a string state). Null when <see cref="StateColumns"/> is used.</summary>
    public string? State { get; set; }

    /// <summary>decisions: the state as an object of these columns.</summary>
    public List<string>? StateColumns { get; set; }

    /// <summary>decisions: the request's <c>questions</c>, verbatim.</summary>
    public JsonObject? Questions { get; set; }

    /// <summary>decisions: the question whose answer is the row's label (may be left out when there is one question).</summary>
    public string? Answer { get; set; }

    /// <summary>Rows a request (classify only; decisions is one row a request).</summary>
    public int Batch { get; set; } = 32;

    /// <summary>Requests in flight.</summary>
    public int Concurrency { get; set; } = 4;

    public double TimeoutSeconds { get; set; } = 120;

    /// <summary>Times a failed request is tried again, with exponential back-off.</summary>
    public int Retries { get; set; } = 5;

    public bool IsDecisions => string.Equals(Kind, "decisions", StringComparison.OrdinalIgnoreCase);

    /// <summary>No classifier is asked: the run filters, dedupes and sorts on the columns alone.</summary>
    public bool IsNone => string.Equals(Kind, "none", StringComparison.OrdinalIgnoreCase);

    /// <summary>Rows that travel together through a run: <see cref="Batch"/> for classify (one request), 1 for
    /// decisions (one request a row), and for none (no request) <see cref="NoneRowsPerItem"/>.</summary>
    public int RowsPerRequest => IsNone ? NoneRowsPerItem : IsDecisions ? 1 : Math.Max(1, Batch);

    /// <summary>Rows that travel together through a run that asks no classifier.</summary>
    public const int NoneRowsPerItem = 256;

    /// <summary>The question whose answer is the label: <see cref="Answer"/>, or the only question.</summary>
    public string? AnswerQuestion => !string.IsNullOrWhiteSpace(Answer) ? Answer
        : Questions is { Count: 1 } q ? q.First().Key
        : null;
}

/// <summary>A rule: a name, when it matches, and what it does.</summary>
public sealed class RuleSpec
{
    public string? Name { get; set; }

    /// <summary>Null or empty: always matches.</summary>
    public ConditionGroup? When { get; set; }

    public RuleOutcome Then { get; set; } = new();
}

/// <summary>Conditions that must all hold (<c>all</c>) or of which one must (<c>any</c>). Empty: true.</summary>
public sealed class ConditionGroup
{
    public bool Any { get; set; }
    public List<Condition> Conditions { get; set; } = new();
}

/// <summary>
/// One test: <see cref="Field"/> is <c>label</c>, <c>confidence</c>, <c>score:&lt;label&gt;</c>,
/// <c>answer:&lt;question&gt;</c>, <c>column:&lt;name&gt;</c>, a column name, or a count of a column's characters,
/// words or lines (<c>chars:&lt;name&gt;</c>, <c>words:&lt;name&gt;</c>, <c>lines:&lt;name&gt;</c>); <see cref="Op"/> is one of
/// <see cref="Operators"/>; <see cref="Value"/> is text, a number, or for <c>in</c> a list.
/// </summary>
public sealed class Condition
{
    public static readonly IReadOnlyList<string> Operators =
        ["equals", "not-equals", "in", "contains", "matches", "not-matches", "empty", "not-empty", ">", ">=", "<", "<="];

    public string Field { get; set; } = "";
    public string Op { get; set; } = "equals";
    public JsonNode? Value { get; set; }
}

/// <summary>Where a matched row goes: an output's name, or null to drop it; <see cref="Set"/> adds or replaces
/// columns (templates) before it is written.</summary>
public sealed class RuleOutcome
{
    public string? Output { get; set; }
    public OrderedDictionary<string, string>? Set { get; set; }
}

/// <summary>An output set: <c>jsonl</c> or <c>csv</c>; <see cref="Record"/> maps each written field to a template
/// (null writes every input column, then <c>label</c> and <c>confidence</c>); <see cref="Train"/> marks the rows an
/// in-flight run learns from.</summary>
public sealed class OutputSpec
{
    /// <summary>What is added to an output's name to name the folder of its held-out rows.</summary>
    public const string HeldOutSuffix = "-heldout";

    public string Format { get; set; } = "jsonl";
    public OrderedDictionary<string, string>? Record { get; set; }
    public bool Train { get; set; }

    /// <summary>The share of the rows the rules send here that is kept (more than 0, at most 1), chosen by a hash of
    /// the row's key so the same rows are kept every time; null keeps every row. The rest are dropped and counted.</summary>
    public double? Sample { get; set; }

    /// <summary>The most rows this output (with its held-out twin) takes; later rows for it are dropped and counted
    /// as over the limit. Null: no limit.</summary>
    public long? Limit { get; set; }

    /// <summary>A share of the rows held out into <c>&lt;name&gt;-heldout/</c>, by a hash of their key; null: none.</summary>
    public HeldOutSpec? HeldOut { get; set; }

    /// <summary>The folder of an output's held-out rows.</summary>
    public static string HeldOutName(string output) => output + HeldOutSuffix;
}

/// <summary>
/// Rows held out of an output into its twin, <c>&lt;output&gt;-heldout/</c> (same format and record): a row goes
/// there when a hash of its key falls below <see cref="Share"/>. The key is the <see cref="By"/> columns after the
/// dedupe normalisation (no <see cref="By"/>: the dedupe fields, or every column), so rows that share a key land on
/// the same side whatever their order, in every run and every resume.
/// </summary>
public sealed class HeldOutSpec
{
    /// <summary>The share held out, more than 0 and less than 1.</summary>
    public double Share { get; set; } = 0.02;

    /// <summary>The columns whose values make the key; empty: the dedupe fields, or every column.</summary>
    public List<string> By { get; set; } = new();
}

/// <summary>When a block is closed: at <see cref="Rows"/> rows or <see cref="Megabytes"/>, whichever comes first.</summary>
public sealed class BlockSpec
{
    public long Rows { get; set; } = 100_000;
    public double Megabytes { get; set; } = 256;

    public long Bytes => (long)Math.Max(1, Megabytes * 1024 * 1024);
}
