using System.Globalization;
using System.Text.Json;
using Amql.Inference;

namespace Amql.Server;

/// <summary>
/// The concepts a request says its reply will need (docs/expert-hints.md): <c>"amql": {"experts": {"mathematics": 1, "python": 0.5}}</c>,
/// or <c>["mathematics"]</c> for a weight of 1 each. A weight is from -2 to 2; below 0 leans away. It is advice: a name the
/// model's map does not have, or a model with no map, changes nothing and is said in the <c>X-Amql-Experts</c> header.
/// Only the wrong shape is a 400.
/// </summary>
internal sealed record ExpertHintRequest(IReadOnlyList<KeyValuePair<string, float>> Weights)
{
    public const string Header = "X-Amql-Experts";

    /// <summary>The most concepts one request names.</summary>
    public const int Most = 32;

    public static ExpertHintRequest? Read(JsonElement body)
    {
        if (body.ValueKind != JsonValueKind.Object || !body.TryGetProperty("amql", out var own) || own.ValueKind != JsonValueKind.Object ||
            !own.TryGetProperty("experts", out var v) || v.ValueKind == JsonValueKind.Null)
        {
            return null;
        }
        static ApiException Bad() => new(400,
            $"'amql.experts' is an object of concepts and weights, or a list of concepts, at most {Most}", param: "amql.experts");
        var weights = new List<KeyValuePair<string, float>>();
        if (v.ValueKind == JsonValueKind.Array)
        {
            foreach (var name in v.EnumerateArray())
            {
                weights.Add(new(name.ValueKind == JsonValueKind.String && name.GetString() is { Length: > 0 } n ? n : throw Bad(), 1f));
            }
        }
        else if (v.ValueKind == JsonValueKind.Object)
        {
            foreach (var part in v.EnumerateObject())
            {
                weights.Add(new(part.Name, part.Value.ValueKind == JsonValueKind.Number && part.Value.TryGetDouble(out double w) && double.IsFinite(w)
                    ? (float)Math.Clamp(w, -ExpertMap.MostWeight, ExpertMap.MostWeight) : throw Bad()));
            }
        }
        else
        {
            throw Bad();
        }
        return weights.Count > Most ? throw Bad() : weights.Count == 0 ? null : new ExpertHintRequest(weights);
    }

    /// <summary>The hint for this model, and what the header says of it.</summary>
    public (ExpertHint? Hint, string Said) For(ModelHost model)
    {
        static string N(string name) => Uri.EscapeDataString(name);
        if (model.ExpertMap is not { } map)
        {
            return (null, "ignored: " + (model.ExpertMapNote is null ? "the model has no expert map" : "the model's expert map is not in use"));
        }
        var known = Weights.Where(w => map.Knows(w.Key)).ToList();
        var hint = map.Compose(known);
        var parts = new List<string>();
        if (hint is not null)
        {
            parts.Add(string.Join(", ", known.Select(w => string.Create(CultureInfo.InvariantCulture, $"{N(w.Key)}={w.Value:0.###}"))));
        }
        if (known.Count < Weights.Count)
        {
            parts.Add("unknown: " + string.Join(", ", Weights.Where(w => !map.Knows(w.Key)).Select(w => N(w.Key))));
        }
        return (hint, parts.Count == 0 ? "nothing asked" : string.Join("; ", parts));
    }
}

public sealed partial class ModelHost
{
    /// <summary>What the model's experts are for, by concept, when its container has a map and the engine takes hints.</summary>
    public ExpertMap? ExpertMap { get; private set; }

    /// <summary>Why the container's map is not in use, or null.</summary>
    public string? ExpertMapNote { get; private set; }

    /// <summary>Reads the container's expert map for the requests that name concepts. One that does not fit leaves the model as
    /// it is, and the note says why.</summary>
    private string? LoadExpertMap(GpuEngine engine)
    {
        try
        {
            if (Inference.ExpertMap.Of(Path) is not { } map)
            {
                return null;
            }
            if (engine.ExpertHintRefusal is { } refusal)
            {
                return ExpertMapNote = $"expert map not used: {refusal}";
            }
            var routed = engine.RoutedExperts;
            if (map.Layers != routed.Count || routed.Any(n => n != 0 && n != map.Experts))
            {
                return ExpertMapNote = $"expert map not used: it is of {map.Layers} layers of {map.Experts} experts, not this model's";
            }
            ExpertMap = map;
            return $"expert map ready: {map.Concepts.Count} concepts, for requests with \"amql\": {{\"experts\": ...}}";
        }
        catch (Exception e) when (e is IOException or InvalidDataException or JsonException or UnauthorizedAccessException)
        {
            return ExpertMapNote = $"expert map not used: {e.Message}";
        }
    }
}

internal sealed partial class BatchScheduler
{
    private sealed partial class Job
    {
        /// <summary>The position its hint stops at.</summary>
        public long HintEnds { get; set; }
    }

    /// <summary>Hints kept on the device for the next reply that asks the same.</summary>
    internal static int MostExpertHints = 16;

    // By the composed hint's key. Touched only by the batch's own thread.
    private readonly Dictionary<string, (DeviceExpertHint Hint, long Used)> _expertHints = new(StringComparer.Ordinal);
    private long _expertHintClock;

    /// <summary>The hints now on the device (for tests).</summary>
    internal int ExpertHintsLoaded => _expertHints.Count;

    // From here the newest message, and then the reply's first tokens, route with the reply's hint. What comes before is read
    // without, and its state is saved there, so what is kept or stored is what the model alone computes, for requests with any
    // hint or none. A prompt read further than that already (one read ahead, or sent again) is hinted from where it stands.
    private void HintExperts(Admission a, List<Job> active)
    {
        var job = a.Job;
        if (job.Run.ExpertHint is not { } asked || job.Run.ReadsAhead || job.Seq is not { } seq)
        {
            return;
        }
        int from = MarkFor(a.Prompt);
        if (from > seq.Position && from < a.Prompt.Length)
        {
            Read(job, seq, a.Prompt, from, active);   // kept states are off: nothing stopped it there
        }
        job.HintEnds = a.Prompt.Length + asked.ReplyTokens;
        Device(() =>
        {
            if (!_expertHints.TryGetValue(asked.Key, out var kept))
            {
                foreach (var old in _expertHints.OrderBy(h => h.Value.Used).ToList())
                {
                    if (_expertHints.Count < MostExpertHints)
                    {
                        break;
                    }
                    if (!_engine.RunsExpertHint(old.Value.Hint))
                    {
                        _engine.FreeExpertHint(old.Value.Hint);
                        _expertHints.Remove(old.Key);
                    }
                }
                kept.Hint = _engine.LoadExpertHint(asked.ByLayer, asked.Weighs);
            }
            _expertHints[asked.Key] = (kept.Hint, ++_expertHintClock);
            _engine.SetExpertHint(seq, kept.Hint);
            return 0;
        });
    }

    /// <summary>Hints that have done their work stop: the first tokens settle what a reply is about, and after them a hint only
    /// costs it (docs/expert-hints.md, "What was measured").</summary>
    private void EndExpertHints(List<Job> active)
    {
        foreach (var job in active)
        {
            if (job.Seq is { } seq && seq.Position >= job.HintEnds)
            {
                DropExpertHint(seq);
            }
        }
    }

    // A reply ends: its sequence is kept for others without the hint.
    private void DropExpertHint(GpuSequence seq)
    {
        if (GpuEngine.ExpertHintOf(seq) is not null)
        {
            Device(() =>
            {
                _engine.SetExpertHint(seq, null);
                return 0;
            });
        }
    }
}
