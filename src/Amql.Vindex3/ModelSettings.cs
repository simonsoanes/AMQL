using System.Globalization;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Amql.Vindex3;

public enum SettingKind
{
    /// <summary>One of <see cref="ModelSetting.Choices"/>.</summary>
    Choice,

    /// <summary>On or off.</summary>
    Toggle,

    /// <summary>A whole number.</summary>
    Integer,

    /// <summary>Any number.</summary>
    Number,
}

/// <summary>One value of a <see cref="SettingKind.Choice"/>, and what a person is shown for it.</summary>
public sealed record SettingChoice(string Value, string Label)
{
    /// <summary>Whether it means anything for a container; null when it always does.</summary>
    public Func<SystemGraph, bool>? Offered { get; init; }
}

/// <summary>
/// One setting a model can carry. Everything a screen, the server's JSON and the command line need to show, check
/// and explain it is here, so a new entry in <see cref="ModelSettings.Catalogue"/> appears in all of them.
/// </summary>
/// <param name="Key">Its name in the file and in JSON.</param>
/// <param name="Group">The heading it is shown under.</param>
/// <param name="Unset">What happens when it is not set, for people ("the server's own").</param>
public sealed record ModelSetting(string Key, string Group, string Title, string Help, SettingKind Kind, string Unset)
{
    public IReadOnlyList<SettingChoice> Choices { get; init; } = [];

    public double? Min { get; init; }

    public double? Max { get; init; }

    public string? Unit { get; init; }

    /// <summary>Read as the model loads: a change reaches a running model when it next loads.</summary>
    public bool NeedsReload { get; init; }

    /// <summary>Why the setting does nothing for this container, or null when it does something.</summary>
    public Func<SystemGraph, string?>? Idle { get; init; }

    /// <summary>The value as it is stored, from JSON or from text as a person types it; throws
    /// <see cref="FormatException"/> with what is wrong.</summary>
    public JsonNode Check(JsonNode value)
    {
        string text = value.GetValueKind() switch
        {
            JsonValueKind.String => value.GetValue<string>().Trim(),
            JsonValueKind.True => "true",
            JsonValueKind.False => "false",
            JsonValueKind.Number => value.ToJsonString(),
            _ => throw new FormatException($"'{Key}' takes a single value"),
        };
        switch (Kind)
        {
            case SettingKind.Choice:
                return Choices.FirstOrDefault(c => c.Value.Equals(text, StringComparison.OrdinalIgnoreCase)) is { } choice ? choice.Value
                    : throw new FormatException($"'{Key}' is one of {string.Join(", ", Choices.Select(c => c.Value))}, not '{text}'");
            case SettingKind.Toggle:
                return text.ToLowerInvariant() switch
                {
                    "true" or "on" or "yes" or "1" => true,
                    "false" or "off" or "no" or "0" => false,
                    _ => throw new FormatException($"'{Key}' is on or off, not '{text}'"),
                };
            default:
                // Lengths may be written as people write them: 256K, 1M.
                double scale = Kind == SettingKind.Integer && text.Length > 1 ? char.ToUpperInvariant(text[^1]) switch { 'K' => 1 << 10, 'M' => 1 << 20, _ => 1 } : 1;
                string digits = scale == 1 ? text : text[..^1];
                if (!double.TryParse(digits, NumberStyles.Float, CultureInfo.InvariantCulture, out double number) || !double.IsFinite(number))
                {
                    throw new FormatException($"'{Key}' is a {(Kind == SettingKind.Integer ? "whole " : "")}number, not '{text}'");
                }
                number *= scale;
                if (number < (Min ?? double.MinValue) || number > (Max ?? double.MaxValue))
                {
                    throw new FormatException(FormattableString.Invariant($"'{Key}' is {Range()}, not {number}"));
                }
                if (Kind == SettingKind.Number)
                {
                    return number;
                }
                if (Key == "prompt_chunk" && number % 64 != 0)
                {
                    throw new FormatException("'prompt_chunk' must be a multiple of 64");
                }
                return number == Math.Floor(number) && Math.Abs(number) <= int.MaxValue ? (int)number
                    : throw new FormatException($"'{Key}' is a whole number, not '{text}'");
        }
    }

    /// <summary>The numbers it takes, for people; "" when any will do.</summary>
    public string Range() => (Min, Max) switch
    {
        ({ } a, { } b) => FormattableString.Invariant($"{a} to {b}"),
        ({ } a, null) => FormattableString.Invariant($"{a} or more"),
        (null, { } b) => FormattableString.Invariant($"{b} or less"),
        _ => "",
    };

    /// <summary>A stored value as a person reads it.</summary>
    public string Show(JsonNode value) => Kind switch
    {
        SettingKind.Choice => Choices.FirstOrDefault(c => c.Value == value.GetValue<string>())?.Label ?? value.ToString(),
        SettingKind.Toggle => value.GetValue<bool>() ? "on" : "off",
        _ => value.ToJsonString() + (Unit is null ? "" : " " + Unit),
    };
}

/// <summary>
/// The settings a model carries in its container (<see cref="FileName"/>): how it is to be served, wherever it is
/// served. A request's own values come first, then what a server was told for the model, then these, then what the
/// model's makers ship and the server's flags; docs/server.md, "Settings a model carries".
/// </summary>
public sealed class ModelSettings
{
    public const string FileName = "model_settings.json";

    private static readonly JsonSerializerOptions Written = new() { WriteIndented = true, Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

    public static readonly ModelSettings Empty = new(new(), new());

    /// <summary>What each drafter's weights are under in a container's graph.</summary>
    private const string BlockStack = "drafter.block", MtpStack = "mtp.stack";

    /// <summary>The drafters a container holds, by the values of <c>drafter</c>.</summary>
    public static IReadOnlyList<string> DraftersOf(SystemGraph graph)
    {
        bool Holds(string stack) => graph.Objects.Any(o => o.Id == stack && o.Representations.Count > 0);
        var found = new List<string>();
        if (Holds(BlockStack))
        {
            found.Add("block");
        }
        if (Holds(MtpStack) || graph.Components.Any(c => c.Role == ComponentRole.Drafter && c.BlockDraft is null))
        {
            found.Add("mtp");
        }
        return found;
    }

    private static string? NoDrafter(SystemGraph g) => DraftersOf(g).Count == 0 ? "this model holds no drafter" : null;

    private static string? NoTable(SystemGraph g) =>
        g.Components.Any(c => c.Execution?.NgramEmbedding is not null) ? null : "this model holds no n-gram table";

    private static string? NoExperts(SystemGraph g) =>
        g.Components.Any(c => c.Execution?.Ffn?.Moe is not null) ? null : "this model has no routed experts";

    private const string Drafting = "Drafting", Prompts = "Reading prompts", Replies = "Replies", Memory = "Memory and context", Tools = "Tool calls and loops", Experts = "Experts";

    private static readonly SettingChoice[] Modes =
    [
        new("auto", "Automatic"),
        new("all", "Drafter and copying"),
        new("drafter", "Drafter only"),
        new("copy", "Copying only"),
        new("off", "No drafting"),
    ];

    private static readonly SettingChoice[] Formats = [new("fp16", "FP16"), new("f32", "FP32"), new("nvfp4", "NVFP4")];

    /// <summary>Every setting there is, in the order they are shown.</summary>
    public static readonly IReadOnlyList<ModelSetting> Catalogue =
    [
        new("drafter", Drafting, "Drafter to load",
            "A drafter guesses the next few tokens and the model checks them together, which is faster and gives the same reply. " +
            "One is loaded at a time. None leaves its memory free; copying from the conversation still works.",
            SettingKind.Choice, "the block drafter where there is one, else the other")
        {
            Choices = [new("auto", "Automatic"), new("block", "Block drafter") { Offered = g => DraftersOf(g).Contains("block") },
                new("mtp", "Built-in drafter (MTP)") { Offered = g => DraftersOf(g).Contains("mtp") }, new("none", "None")],
            NeedsReload = true, Idle = NoDrafter,
        },
        new("draft_alone", Drafting, "One reply at a time",
            "How a reply is sped up while it is the only one running. Copying guesses that the text goes on as it did earlier in " +
            "the conversation, which suits code edits and quotes.",
            SettingKind.Choice, "drafter and copying") { Choices = Modes },
        new("draft_together", Drafting, "Several replies at once",
            "Automatic uses copying and the available drafter. The server times block drafting against plain steps and " +
            "backs off for replies where it does not help.",
            SettingKind.Choice, "automatic") { Choices = Modes },
        new("max_drafts", Drafting, "Most drafts a step",
            "The most tokens the drafter guesses at once. More is faster on predictable text and slower on the rest.",
            SettingKind.Integer, "what suits the drafter") { Min = 1, Max = 7, Unit = "tokens", Idle = NoDrafter },
        new("copy_match", Drafting, "Match before copying",
            "How many tokens must match earlier text before the rest is copied from it. Fewer copies more often and is wrong more often.",
            SettingKind.Integer, "8") { Min = 3, Max = 32, Unit = "tokens" },

        new("prompt_chunk", Prompts, "Prompt chunk size",
            "Override automatic GPU memory sizing for prompt passes. Larger chunks use more GPU memory. Choose a multiple of 64.",
            SettingKind.Integer, "automatic")
            { Min = 512, Max = 16384, Unit = "tokens", NeedsReload = true },
        new("four_bit_reads", Prompts, "Read short decisions at 4 bits",
            "For a decision model stored in 16 bits. A pass of up to this many tokens runs on a 4-bit copy of the weights, made as " +
            "the model loads, which is faster where memory is the limit (a DGX Spark: about 300). Longer passes keep the 16-bit " +
            "weights. The copy needs more memory, and some unsure answers change. 0 keeps every pass at 16 bits.",
            SettingKind.Integer, "off")
            { Min = 0, Max = 16384, Unit = "tokens", NeedsReload = true },
        new("prompt_precision", Prompts, "Prompt arithmetic",
            "How a long prompt is multiplied through a model stored in NVFP4. Rounding the inputs to 4 bits as well is faster and " +
            "costs a little accuracy. Replies are always written with 16 bits.",
            SettingKind.Choice, "the server's own (16-bit)")
        {
            Choices = [new("standard", "16-bit inputs"), new("experts", "4-bit experts"), new("all", "4-bit experts and projections")],
        },
        new("split_prompts", Prompts, "Read long prompts on two servers",
            "Half the layers of a long prompt are read by another server that serves this model and has nothing to do, up to twice as " +
            "fast. The reply is the same. It needs a fast network between them.",
            SettingKind.Toggle, "off"),
        new("reply_share", Prompts, "Replies' share beside a long prompt",
            "While a long prompt is read, the replies already being written keep at least this share of the time, and the prompt " +
            "is read in shorter pieces so that they go on often. More writes them faster and reads the prompt more slowly " +
            "while they run; 0 gives them a quarter of a second after each piece, as it was.",
            SettingKind.Integer, "50") { Min = 0, Max = 90, Unit = "%" },

        new("share_replies", Replies, "Share replies between servers",
            "When this server is already writing a reply and another one that serves this model has less to do, a new request is " +
            "answered there, conversation and all, and comes back through here.",
            SettingKind.Toggle, "on"),
        new("think", Replies, "Think before answering",
            "Whether the model reasons first when a request does not say.", SettingKind.Toggle, "the server's own"),
        new("thinking_budget", Replies, "Thinking budget",
            "Thinking is closed after this many tokens so that an answer follows; 0 never closes it.",
            SettingKind.Integer, "the server's own") { Min = 0, Unit = "tokens" },
        new("max_tokens", Replies, "Longest reply",
            "The most tokens a reply has when a request does not say, thinking included.", SettingKind.Integer, "the server's own") { Min = 1, Unit = "tokens" },
        new("temperature", Replies, "Temperature",
            "How freely tokens are chosen: 0 always takes the likeliest.", SettingKind.Number, "the model's own, else the server's") { Min = 0, Max = 2 },
        new("top_p", Replies, "Top P",
            "Choose among the likeliest tokens that together make up this share.", SettingKind.Number, "the model's own, else the server's") { Min = 0.01, Max = 1 },
        new("top_k", Replies, "Top K",
            "Choose among this many of the likeliest tokens; 0 is all of them.", SettingKind.Integer, "the model's own, else the server's") { Min = 0 },

        new("max_context", Memory, "Context length",
            "The longest conversation it takes. Past the length the model was trained to, it is stretched as chosen below.",
            SettingKind.Integer, "the length it was trained to") { Min = 256, Max = 1 << 24, Unit = "tokens", NeedsReload = true },
        new("rope_extend", Memory, "Past the trained length",
            "How positions past the trained length are handled. Only used with a context length.",
            SettingKind.Choice, "automatic")
        {
            Choices = [new("auto", "Automatic"), new("none", "As trained"), new("yarn", "YaRN"), new("ntk", "NTK"), new("linear", "Linear")],
            NeedsReload = true,
        },
        new("kv_format", Memory, "Conversation memory format",
            "How the conversation is held in GPU memory. NVFP4 takes the least and costs a little accuracy.",
            SettingKind.Choice, "what the model was tuned with, else the server's") { Choices = Formats, NeedsReload = true },
        new("ngram_format", Memory, "N-gram table format",
            "How the model's n-gram table is held in memory.", SettingKind.Choice, "what the model was tuned with, else as stored")
        {
            Choices = [new("stored", "As stored"), new("q8", "Q8"), new("nvfp4", "NVFP4")], NeedsReload = true, Idle = NoTable,
        },
        new("idle_minutes", Memory, "Unload when idle",
            "Frees the model's memory after this long without a request; the next request loads it again. 0 keeps it loaded.",
            SettingKind.Number, "stays loaded") { Min = 0, Unit = "minutes" },

        new("expert_count", Experts, "Experts a token runs",
            "The most experts each token runs in every layer. Fewer is faster and less accurate; more than the model was trained with " +
            "is slower and not known to help. -1 runs every expert, 0 the model's own number.",
            SettingKind.Integer, "the model's own") { Min = -1, Unit = "experts", Idle = NoExperts },
        new("expert_coverage", Experts, "Share of the experts' weight to keep",
            "Keeps only each token's strongest experts, as many as hold this share of the weight together, so easy tokens run fewer. " +
            "0.9 is nine tenths; 1 keeps them all.",
            SettingKind.Number, "1") { Min = 0, Max = 1, Idle = NoExperts },
        new("loop_guard", Tools, "Stop repeating replies",
            "Ends a reply, or its thinking, that has begun to repeat itself.", SettingKind.Toggle, "the server's own (on)"),
        new("tool_grammar", Tools, "Only declared tool calls",
            "Keeps a call to the tools and parameters a request offers.", SettingKind.Toggle, "the server's own (on)"),
        new("stall_calls", Tools, "Calls that bring nothing new",
            "After this many calls in a row that bring nothing new, the model is steered to do something else; 0 never does.",
            SettingKind.Integer, "the server's own (off)") { Min = 0, Max = 1000, Unit = "calls" },
        new("mention_rule", Tools, "Follow the names mentioned",
            "Steers calls to the tools and parameters the text names. For very small models; it makes larger ones call wrongly.",
            SettingKind.Toggle, "the server's own (off)"),
        new("announce_rule", Tools, "Make announced calls",
            "Opens a call when a reply ends on \"let me build it:\". For very small models.", SettingKind.Toggle, "the server's own (off)"),
        new("refuse_repeated_calls", Tools, "Refuse repeated calls",
            "Does not let the model make a call it has already made. For very small models.", SettingKind.Toggle, "the server's own (off)"),
        new("hide_line_marks", Tools, "Hide line numbers in tool results",
            "Shows the model file contents without line numbers. For very small models.", SettingKind.Toggle, "the server's own (off)"),
        new("copy_prior", Tools, "Favour copying in tool calls",
            "Leans towards text already in the conversation when a long path or name is written.", SettingKind.Toggle, "the server's own (off)"),
    ];

    private static readonly Dictionary<string, ModelSetting> ByKey = Catalogue.ToDictionary(s => s.Key);

    public static ModelSetting? Find(string key) => ByKey.GetValueOrDefault(key);

    private readonly Dictionary<string, JsonNode> _values;
    private readonly JsonObject _unknown;   // settings of a newer build, kept as they are

    private ModelSettings(Dictionary<string, JsonNode> values, JsonObject unknown) => (_values, _unknown) = (values, unknown);

    /// <summary>What was wrong with the file as it was read; empty when nothing was.</summary>
    public IReadOnlyList<string> Problems { get; private init; } = [];

    public bool IsEmpty => _values.Count == 0 && _unknown.Count == 0;

    public JsonNode? Value(string key) => Known(key) is var _ && _values.TryGetValue(key, out var v) ? v : null;

    public string? Choice(string key) => Value(key)?.GetValue<string>();

    public bool? Flag(string key) => Value(key)?.GetValue<bool>();

    public int? Whole(string key) => Value(key)?.GetValue<int>();

    public double? Number(string key) => Value(key)?.GetValue<double>();

    // A misspelt key is a mistake in the code that asks, not something to answer "not set" to.
    private static ModelSetting Known(string key) => Find(key) ?? throw new KeyNotFoundException($"there is no model setting '{key}'");

    /// <summary>The settings in a container's folder; none when it has no file. A value that does not fit is left out and
    /// named in <see cref="Problems"/>, so a bad file never stops a model.</summary>
    public static ModelSettings Load(string dir)
    {
        string path = Path.Combine(dir, FileName);
        if (!File.Exists(path))
        {
            return Empty;
        }
        JsonObject? root;
        try
        {
            root = JsonNode.Parse(File.ReadAllText(path)) as JsonObject;
        }
        catch (Exception e) when (e is JsonException or IOException or UnauthorizedAccessException)
        {
            return new(new(), new()) { Problems = [$"{FileName} could not be read: {e.Message}"] };
        }
        var values = new Dictionary<string, JsonNode>();
        var unknown = new JsonObject();
        var problems = new List<string>();
        foreach (var (key, node) in root?["settings"] as JsonObject ?? new JsonObject())
        {
            if (node is null)
            {
                continue;
            }
            if (Find(key) is not { } setting)
            {
                unknown[key] = node.DeepClone();
                problems.Add($"{FileName}: this build has no setting '{key}'");
                continue;
            }
            try
            {
                values[key] = Whole(setting.Check(node));
            }
            catch (FormatException e)
            {
                problems.Add($"{FileName}: {e.Message}");
            }
        }
        return new(values, unknown) { Problems = problems };
    }

    // A value parsed from text, so that every value is read back the same way whoever made it.
    private static JsonNode Whole(JsonNode node) => JsonNode.Parse(node.ToJsonString())!;

    /// <summary>These with <paramref name="changes"/> made: a value sets, null clears. Throws
    /// <see cref="FormatException"/>, changing nothing, for a setting there is not or a value that does not fit.</summary>
    public ModelSettings With(IEnumerable<KeyValuePair<string, JsonNode?>> changes)
    {
        var values = new Dictionary<string, JsonNode>(_values);
        var unknown = (JsonObject)_unknown.DeepClone();
        foreach (var (key, node) in changes)
        {
            if (Find(key) is not { } setting)
            {
                if (node is null && unknown.Remove(key))
                {
                    continue;
                }
                throw new FormatException($"there is no setting '{key}'; there are {string.Join(", ", Catalogue.Select(s => s.Key))}");
            }
            if (node is null)
            {
                values.Remove(key);
            }
            else
            {
                values[key] = Whole(setting.Check(node));
            }
        }
        return new(values, unknown);
    }

    /// <summary>Writes them into a container's folder, whole or not at all; the file goes when nothing is set.</summary>
    public void Save(string dir)
    {
        string path = Path.Combine(dir, FileName);
        if (IsEmpty)
        {
            File.Delete(path);
            return;
        }
        var settings = ToJson();
        foreach (var (key, node) in _unknown)
        {
            settings[key] = node?.DeepClone();
        }
        string part = path + "." + Guid.NewGuid().ToString("N")[..8] + ".part";
        try
        {
            File.WriteAllText(part, new JsonObject { ["version"] = 1, ["settings"] = settings }.ToJsonString(Written));
            File.Move(part, path, overwrite: true);
        }
        finally
        {
            File.Delete(part);
        }
    }

    /// <summary>The values set, by key.</summary>
    public JsonObject ToJson()
    {
        var o = new JsonObject();
        foreach (var s in Catalogue.Where(s => _values.ContainsKey(s.Key)))
        {
            o[s.Key] = _values[s.Key].DeepClone();
        }
        return o;
    }

    /// <summary>The keys whose values differ between these and <paramref name="other"/>.</summary>
    public IReadOnlyList<string> Differing(ModelSettings other) => Catalogue.Select(s => s.Key)
        .Where(k => !JsonNode.DeepEquals(_values.GetValueOrDefault(k), other._values.GetValueOrDefault(k))).ToList();

    /// <summary>The context extension these ask for, or null.</summary>
    public ContextExtension? Context => Whole("max_context") is { } length ? new ContextExtension(length, Choice("rope_extend") ?? ContextExtension.Auto) : null;

    /// <summary>
    /// The whole catalogue with what is set here, as a screen shows it: <c>groups</c> of settings, each with its title,
    /// help, kind, limits, value (null: not set) and, when it does nothing for this model, why (<c>idle</c>).
    /// </summary>
    public JsonObject Describe(SystemGraph? graph, Func<ModelSetting, (JsonNode? Value, string From)?>? inUse = null)
    {
        var groups = new JsonArray();
        foreach (var group in Catalogue.GroupBy(s => s.Group))
        {
            var list = new JsonArray();
            foreach (var s in group)
            {
                var o = new JsonObject
                {
                    ["key"] = s.Key, ["title"] = s.Title, ["help"] = s.Help, ["kind"] = s.Kind.ToString().ToLowerInvariant(),
                    ["value"] = _values.GetValueOrDefault(s.Key)?.DeepClone(), ["unset"] = s.Unset,
                };
                if (s.Choices.Count > 0)
                {
                    o["choices"] = new JsonArray(s.Choices.Where(c => graph is null || c.Offered?.Invoke(graph) != false || c.Value == _values.GetValueOrDefault(s.Key)?.ToString()).Select(c => (JsonNode)new JsonObject { ["value"] = c.Value, ["label"] = c.Label }).ToArray());
                }
                if (s.Min is { } min) o["min"] = min;
                if (s.Max is { } max) o["max"] = max;
                if (s.Unit is { } unit) o["unit"] = unit;
                if (s.NeedsReload) o["needs_reload"] = true;
                if (graph is not null && s.Idle?.Invoke(graph) is { } idle) o["idle"] = idle;
                if (inUse?.Invoke(s) is { } used)
                {
                    o["in_use"] = used.Value?.DeepClone();
                    o["from"] = used.From;
                }
                list.Add(o);
            }
            groups.Add(new JsonObject { ["title"] = group.Key, ["settings"] = list });
        }
        var answer = new JsonObject { ["settings"] = ToJson(), ["groups"] = groups };
        if (graph is not null)
        {
            answer["drafters"] = new JsonArray(DraftersOf(graph).Select(d => (JsonNode)d).ToArray());
        }
        if (Problems.Count > 0)
        {
            answer["problems"] = new JsonArray(Problems.Select(p => (JsonNode)p).ToArray());
        }
        return answer;
    }

    /// <summary><see cref="Describe(SystemGraph?, Func{ModelSetting, ValueTuple{JsonNode?, string}?}?)"/> of a container's folder.</summary>
    public static JsonObject DescribeDir(string dir, Func<ModelSetting, (JsonNode? Value, string From)?>? inUse = null)
    {
        using var container = Vindex3Container.Open(dir, ContextExtension.AsTrained);
        return Load(dir).Describe(container.Graph, inUse);
    }

    /// <summary>Makes the changes to a container's file; what it holds now.</summary>
    public static ModelSettings Change(string dir, IEnumerable<KeyValuePair<string, JsonNode?>> changes)
    {
        lock (ByKey)
        {
            if (!File.Exists(Path.Combine(dir, "index.json")))
            {
                throw new ContainerException($"container '{dir}' has no index.json");
            }
            var now = Load(dir).With(changes);
            now.Save(dir);
            return now;
        }
    }

    /// <summary>Gives the container in <paramref name="to"/> the settings of the one in <paramref name="from"/>
    /// (a 4-bit copy of it, or a new version that came without its own).</summary>
    public static void Carry(string from, string to)
    {
        string source = Path.Combine(from, FileName), dest = Path.Combine(to, FileName);
        if (File.Exists(source))
        {
            File.Copy(source, dest, overwrite: true);
        }
        else
        {
            File.Delete(dest);
        }
    }
}
