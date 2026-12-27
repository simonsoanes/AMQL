using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Cli;
using Amql.Inference;

namespace Amql.Server;

/// <summary>
/// The serving side of self-train (docs/entail-self-train.md, "Serving"). A routine's winning LoRA is loaded beside the
/// weights, never merged, so ordinary replies run the weights alone. Before a chat reply the router asks the model, through
/// that LoRA, the one-token question it was taught: which of its Entail programs the latest request needs, or whether a fact
/// is missing, or neither. Only the chosen program then runs for that reply; for clarify none does, and for normal all do, as without routing.
/// </summary>
/// <remarks>
/// The folder holds the LoRA and <c>router.json</c>: the instruction with <c>{request}</c> (rendered with the chat
/// template, as in training), the label of each class, and for each program class the names its adapter may have.
/// </remarks>
public sealed class EntailRouter : IDisposable
{
    public const string File = "router.json";

    private readonly string _instruction;
    private readonly Dictionary<string, string> _classByLabel;
    private readonly Dictionary<string, string[]> _adapterNames;
    private readonly Func<DeviceLora, bool>? _unload;
    private int _disposed;

    private EntailRouter(string dir, DeviceLora lora, string instruction, Dictionary<string, string> labels,
        Dictionary<string, string[]> adapters, Func<DeviceLora, bool>? unload)
    {
        Dir = dir;
        Lora = lora;
        _instruction = instruction;
        _classByLabel = labels.ToDictionary(kv => kv.Value, kv => kv.Key, StringComparer.Ordinal);
        _adapterNames = adapters;
        _unload = unload;
    }

    /// <summary>The folder it was loaded from.</summary>
    public string Dir { get; }

    /// <summary>The LoRA beside the weights that the routing question runs.</summary>
    public DeviceLora Lora { get; }

    /// <summary>The classes it can answer: the programs, clarify and normal.</summary>
    public IEnumerable<string> Classes => _classByLabel.Values;

    /// <summary>The routing description written into a routine's candidate: the run's labels.json and, per program
    /// class, the names its adapter may go by (the interface's label and program, and the folder it was found in).</summary>
    public static JsonObject Describe(string labelsJson, IReadOnlyDictionary<string, IReadOnlyList<string>> adapterNames)
    {
        var labels = JsonNode.Parse(System.IO.File.ReadAllText(labelsJson))!.AsObject();
        return new JsonObject
        {
            ["format"] = "amql-entail-router-v1",
            ["instruction"] = labels["instruction"]!.DeepClone(),
            ["labels"] = labels["labels"]!.DeepClone(),
            ["adapters"] = new JsonObject(adapterNames.Select(kv =>
                KeyValuePair.Create(kv.Key, (JsonNode?)new JsonArray(kv.Value.Select(n => (JsonNode?)n).ToArray())))),
        };
    }

    /// <summary>A router with no LoRA on any device, for testing how it reads answers and picks adapters.</summary>
    internal static EntailRouter ForTest(string instruction, Dictionary<string, string> labels, Dictionary<string, string[]> adapters) =>
        new("", null!, instruction, labels, adapters, null);

    /// <summary>Whether a folder holds a router (a LoRA and router.json).</summary>
    public static bool IsRouter(string dir) => System.IO.File.Exists(Path.Combine(dir, File)) && LoraAdapter.IsLora(dir);

    /// <summary>Loads a router's LoRA onto the device beside the weights of a batching model.</summary>
    internal static EntailRouter Load(ModelHost host, string dir)
    {
        var spec = JsonNode.Parse(System.IO.File.ReadAllText(Path.Combine(dir, File)))!.AsObject();
        string instruction = (string?)spec["instruction"] ?? throw new InvalidDataException($"{dir}/{File} has no instruction");
        if (!instruction.Contains("{request}", StringComparison.Ordinal))
            throw new InvalidDataException($"{dir}/{File}: the instruction has no {{request}}");
        var labels = spec["labels"]!.AsObject().ToDictionary(kv => kv.Key, kv => (string)kv.Value!, StringComparer.Ordinal);
        var adapters = (spec["adapters"] as JsonObject)?.ToDictionary(kv => kv.Key, kv => kv.Value!.AsArray().Select(n => (string)n!).ToArray(),
            StringComparer.Ordinal) ?? new Dictionary<string, string[]>();
        var batch = host.Generator?.Batch ?? throw new InvalidOperationException("a router runs only on a batching model");
        var lora = LoraAdapter.Load(dir, "entail-router");
        lora.ValidateAgainst(host.WeightStore ?? throw new InvalidOperationException("the model has no stored weights to check the router against"));
        var device = ModelHost.DeviceTurns.Run(() => batch.Engine.LoadLora(lora.Name, lora.Targets, 1.0));
        return new EntailRouter(dir, device, instruction, labels, adapters, batch.UnloadLora);
    }

    /// <summary>The routing prompt for a request, as training rendered it.</summary>
    public string Prompt(ChatTemplate template, string request) => template.Apply(_instruction.Replace("{request}", request, StringComparison.Ordinal));

    /// <summary>The class a reply's first word names, or null for an answer that is not a label.</summary>
    public string? ClassOf(string reply)
    {
        string first = reply.Trim().Split((char[]?)null, 2, StringSplitOptions.RemoveEmptyEntries).FirstOrDefault() ?? "";
        return _classByLabel.TryGetValue(first, out var c) ? c : null;
    }

    /// <summary>
    /// The Entail adapters a class lets run: for a program, the live adapter its names match ('-' and '_' alike, case
    /// ignored), else none; for clarify, none (the reply asks, it computes nothing). Null for normal and for an unknown
    /// class: everything runs, as without routing, so a request the router misses (a plain `48291 * 9173`, which its
    /// teaching never phrased) loses nothing. The router narrows only where it names a program.
    /// </summary>
    public IReadOnlySet<string>? AdaptersFor(string? cls, IEnumerable<string> live)
    {
        if (cls is null or SelfTrainLabels.Normal)
            return null;
        if (cls is SelfTrainLabels.Clarify)
            return new HashSet<string>(StringComparer.Ordinal);
        static string Key(string n) => n.Replace('-', '_').ToLowerInvariant();
        var names = (_adapterNames.TryGetValue(cls, out var n) ? n : []).Append(cls).Select(Key).ToHashSet();
        return live.Where(a => names.Contains(Key(a))).Take(1).ToHashSet(StringComparer.Ordinal);
    }

    /// <summary>The longest routing prompt asked, in tokens. The question is a whole read of the request through the
    /// router's LoRA, of which the reply reuses nothing: a few milliseconds for the short requests the router was taught
    /// on, but as long again as the reply's own read for a pasted document (an 80,000-token message was read twice).
    /// A longer request is not asked: it goes unrouted, and every adapter runs, as for normal.</summary>
    internal const int LongestPrompt = 2048;

    /// <summary>Whether a routing prompt of this many tokens is asked.</summary>
    internal static bool Asked(int promptTokens) => promptTokens <= LongestPrompt;

    // The answers given already, by request: every step of an agent's turn carries the same latest user message, and
    // would ask the same question again before each reply.
    private readonly Dictionary<string, string?> _answers = new(StringComparer.Ordinal);
    private const int AnswersKept = 256;

    /// <summary>The answer for a request, asked once: later calls with the same request return what was said then.</summary>
    internal string? Remembered(string request, Func<string?> ask)
    {
        string key = Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(System.Text.Encoding.UTF8.GetBytes(request)));
        lock (_answers)
        {
            if (_answers.TryGetValue(key, out var known))
                return known;
        }
        string? answer = ask();
        lock (_answers)
        {
            if (_answers.Count >= AnswersKept)
                _answers.Clear();
            _answers[key] = answer;
        }
        return answer;
    }

    /// <summary>
    /// Asks the routing question for the latest user message: one greedy token through the router's LoRA, with no Entail
    /// adapter running. Returns the class, or null when the answer is not a label or the request is too long to ask
    /// (<see cref="LongestPrompt"/>). A request asked before is answered from memory.
    /// </summary>
    internal string? Route(TextGenerator generator, string request, CancellationToken cancel)
    {
        // A token is at least one character, so a request this long in characters is surely too long: not even tokenised.
        if (request.Length > LongestPrompt * 16)
            return null;
        return Remembered(request, () =>
        {
            var prompt = generator.Tokenizer.EncodeToIds(Prompt(generator.Template, request)).ToArray();
            if (!Asked(prompt.Length))
                return null;
            var p = new GenerationParams(1, 0f, 1f, 0, []) { Lora = Lora, EntailOnly = new HashSet<string>() };
            var result = generator.Generate(prompt, p, null, cancel);
            return ClassOf(result.Text);
        });
    }

    /// <summary>Takes the LoRA off the device (once no sequence runs it).</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0)
            _unload?.Invoke(Lora);
    }
}
