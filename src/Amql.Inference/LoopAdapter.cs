using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;
using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Inference;

// ── a loop adapter: a range of layers run several times, chosen per sequence ────────
//
// The layers [Start, End) run T times over the same rows with the model's own weights. Pass 0 is the
// model as it stands. Every later pass begins from a gated entry (the residual that entered pass 0, the
// residual the pass before left, and a low-rank read of both) and is joined, before some of its layers,
// by a gated low-rank read of what the pass before left. The gates depend on how many passes were run and
// how many are to come. Each pass has caches and recurrent states of its own. T = 1 is the model.
//
// This file is the adapter itself (its tensors, its folder on disk, its gates), known to both engines.
// The managed runtime is GenericRuntime.LoopAdapter.cs, the device engine GpuEngine.LoopAdapter.cs;
// docs/loop-adapters.md has the mathematics.

/// <summary>A low-rank read of a grouped-RMS-normed row: <c>up · (down · x)</c>.</summary>
public sealed record LoopLowRank(float[] Down, float[] Up, int Rank, int Inputs);

/// <summary>Gates over the residual's width: a base, and an addend for each pass slot and each slot of passes to come.</summary>
public sealed record LoopGate(float[] Base, float[]? ByPass, float[]? ByLeft)
{
    /// <summary><c>tanh</c> of the gate for the slots.</summary>
    public float[] At(int pass, int left)
    {
        int n = Base.Length;
        var g = new float[n];
        for (int i = 0; i < n; i++)
        {
            float v = Base[i];
            if (ByPass is not null)
            {
                v += ByPass[pass * n + i];
            }
            if (ByLeft is not null)
            {
                v += ByLeft[left * n + i];
            }
            g[i] = MathF.Tanh(v);
        }
        return g;
    }
}

/// <summary>What joins the residual before one layer of every pass after the first.</summary>
public sealed record LoopMixer(float[] Norm, LoopLowRank Read, LoopGate Gain, LoopGate Scale);

public sealed class LoopAdapter
{
    public const string ManifestFile = "loop_adapter.json", TensorFile = "loop_adapter.safetensors";
    private const string Format = "amql-loop-adapter";

    /// <summary>The most passes a sequence may ask for. The gates' slots are clamped, so the arithmetic has no limit
    /// of its own; this one bounds a request's memory and time.</summary>
    public const int MostPasses = 16;

    public required string Name { get; init; }
    public string? Source { get; init; }
    public required int Start { get; init; }
    public required int End { get; init; }
    public required int Streams { get; init; }
    public required int Hidden { get; init; }
    public required float Eps { get; init; }

    /// <summary>The passes a request gets when it names the adapter without a count.</summary>
    public required int DefaultPasses { get; init; }

    /// <summary>The most passes it was trained on; further ones reuse the last trained slots.</summary>
    public required int TrainedPasses { get; init; }

    /// <summary>Slots of the per-pass gate tables (0: the gates do not depend on the pass).</summary>
    public required int Slots { get; init; }

    public required float[] PreviousNorm { get; init; }
    public required float[] AnchorNorm { get; init; }
    public required LoopLowRank Entry { get; init; }
    public required LoopGate Carry { get; init; }
    public required LoopGate Inject { get; init; }

    /// <summary>By the layer each joins before.</summary>
    public required IReadOnlyDictionary<int, LoopMixer> Mixers { get; init; }

    /// <summary>SHA-256 of the tensor file it was read from ("" for one made in memory).</summary>
    public string Fingerprint { get; private init; } = "";

    public int Width => Streams * Hidden;
    public int Span => End - Start;

    /// <summary>The gate slots of pass <paramref name="pass"/> (1-based among the extra ones) of <paramref name="passes"/>.</summary>
    public (int Pass, int Left) SlotsFor(int pass, int passes)
    {
        if (pass < 1 || pass >= passes)
        {
            throw new ArgumentOutOfRangeException(nameof(pass), $"pass {pass} of {passes}");
        }
        int cap = Math.Max(0, Math.Min(Slots - 1, TrainedPasses - 2));
        return (Math.Clamp(pass - 1, 0, cap), Math.Clamp(passes - 1 - pass, 0, cap));
    }

    /// <summary>Why a pass count cannot be run, or null.</summary>
    public static string? PassesRefusal(int passes) => passes < 1 ? $"a loop of {passes} passes (1 is the model alone)"
        : passes > MostPasses ? $"a loop of {passes} passes; at most {MostPasses}" : null;

    /// <summary>Why the adapter cannot run on a plan, or null.</summary>
    public string? Refusal(ComponentOpPlan plan)
    {
        if (plan.RunsByVisit)
        {
            return "the model already runs by a schedule of visits";
        }
        if (plan.Diffusion is not null || plan.ReadsWhole)
        {
            return "a model that reads its rows whole";
        }
        if (plan.ResidualStreams != Streams || plan.HiddenSize != Hidden)
        {
            return $"it is for a residual of {Streams} x {Hidden}, this model's is {plan.ResidualStreams} x {plan.HiddenSize}";
        }
        if (Start < 0 || End <= Start || End > plan.Layers.Count)
        {
            return $"it loops layers {Start} to {End - 1} of a model with {plan.Layers.Count}";
        }
        for (int i = Start; i < End; i++)
        {
            if (plan.Layers[i].Ngram is not null)
            {
                return $"layer {i} of the loop adds an n-gram embedding";
            }
            if (plan.Layers[i].Attention?.Window is not null)
            {
                return $"layer {i} of the loop attends over a sliding window";
            }
        }
        return Mixers.Keys.FirstOrDefault(l => l < Start || l >= End, -1) is var out_ and >= 0
            ? $"it joins before layer {out_}, outside its loop" : null;
    }

    // ── on disk ────────────────────────────────────────────────────────────

    /// <summary>The folder a container keeps its loop adapters in, each in a folder of its name.</summary>
    public static string FolderOf(string container) => Path.Combine(container, "adapters", "loops");

    /// <summary>The loop adapters attached to a container.</summary>
    public static IReadOnlyList<string> AttachedTo(string container) =>
        Directory.Exists(FolderOf(container))
            ? Directory.GetDirectories(FolderOf(container)).Where(d => File.Exists(Path.Combine(d, ManifestFile))).Order(StringComparer.Ordinal).ToList()
            : [];

    private sealed record Manifest(string Format, int Version, string Name, string? Source, int Start, int End, int Streams, int Hidden,
        float Eps, [property: JsonPropertyName("default_passes")] int DefaultPasses, [property: JsonPropertyName("trained_passes")] int TrainedPasses,
        int Slots, [property: JsonPropertyName("entry_rank")] int EntryRank, [property: JsonPropertyName("mixer_rank")] int MixerRank, int[] Mixers);

    private static readonly JsonSerializerOptions s_json = new() { PropertyNamingPolicy = JsonNamingPolicy.CamelCase, WriteIndented = true };

    public void Save(string folder)
    {
        Directory.CreateDirectory(folder);
        var tensors = new List<TensorPayload>();
        void Add(string name, float[]? values, params long[] shape)
        {
            if (values is not null)
            {
                tensors.Add(new TensorPayload
                {
                    Name = name, Dtype = Dtype.F32, Shape = shape,
                    Data = System.Runtime.InteropServices.MemoryMarshal.AsBytes(values.AsSpan()).ToArray(),
                });
            }
        }
        void Gate(string name, LoopGate g)
        {
            Add(name + ".base", g.Base, Width);
            Add(name + ".by_pass", g.ByPass, Slots, Width);
            Add(name + ".by_left", g.ByLeft, Slots, Width);
        }
        void Low(string name, LoopLowRank r)
        {
            Add(name + ".down", r.Down, r.Rank, r.Inputs);
            Add(name + ".up", r.Up, Width, r.Rank);
        }
        Add("entry.previous_norm", PreviousNorm, Width);
        Add("entry.anchor_norm", AnchorNorm, Width);
        Low("entry", Entry);
        Gate("entry.carry", Carry);
        Gate("entry.inject", Inject);
        foreach (var (layer, m) in Mixers)
        {
            Add($"mixer.{layer}.norm", m.Norm, Width);
            Low($"mixer.{layer}", m.Read);
            Gate($"mixer.{layer}.gain", m.Gain);
            Gate($"mixer.{layer}.scale", m.Scale);
        }
        SafetensorsWriter.Write(Path.Combine(folder, TensorFile), tensors);
        File.WriteAllText(Path.Combine(folder, ManifestFile), JsonSerializer.Serialize(new Manifest(Format, 1, Name, Source, Start, End, Streams, Hidden,
            Eps, DefaultPasses, TrainedPasses, Slots, Entry.Rank, Mixers.Values.FirstOrDefault()?.Read.Rank ?? 0, Mixers.Keys.Order().ToArray()), s_json));
    }

    public static LoopAdapter Load(string folder)
    {
        var m = JsonSerializer.Deserialize<Manifest>(File.ReadAllText(Path.Combine(folder, ManifestFile)), s_json);
        if (m is not { Format: Format, Version: 1, Mixers: not null } || m.Streams < 1 || m.Hidden < 1 || m.EntryRank < 1 || m.Slots < 0)
        {
            throw new ContainerException($"'{folder}' is not a loop adapter this build reads");
        }
        string path = Path.Combine(folder, TensorFile);
        using var file = SafetensorsFile.Open(path);
        int width = m.Streams * m.Hidden;
        float[] Read(string name, long count)
        {
            var values = file.DecodeF32(name);
            return values.LongLength == count ? values
                : throw new ContainerException($"loop adapter '{m.Name}': {name} holds {values.LongLength} values, not {count}");
        }
        LoopGate Gate(string name) => new(Read(name + ".base", width),
            file.Contains(name + ".by_pass") ? Read(name + ".by_pass", (long)m.Slots * width) : null,
            file.Contains(name + ".by_left") ? Read(name + ".by_left", (long)m.Slots * width) : null);
        LoopLowRank Low(string name, int rank, int inputs) =>
            new(Read(name + ".down", (long)rank * inputs), Read(name + ".up", (long)width * rank), rank, inputs);
        string fingerprint;
        using (var bytes = File.OpenRead(path))
        {
            fingerprint = Convert.ToHexStringLower(SHA256.HashData(bytes));
        }
        return new LoopAdapter
        {
            Name = m.Name, Source = m.Source, Start = m.Start, End = m.End, Streams = m.Streams, Hidden = m.Hidden, Eps = m.Eps,
            DefaultPasses = m.DefaultPasses, TrainedPasses = m.TrainedPasses, Slots = m.Slots,
            PreviousNorm = Read("entry.previous_norm", width), AnchorNorm = Read("entry.anchor_norm", width),
            Entry = Low("entry", m.EntryRank, 2 * width), Carry = Gate("entry.carry"), Inject = Gate("entry.inject"),
            Mixers = m.Mixers.ToDictionary(l => l, l => new LoopMixer(Read($"mixer.{l}.norm", width), Low($"mixer.{l}", m.MixerRank, width),
                Gate($"mixer.{l}.gain"), Gate($"mixer.{l}.scale"))),
            Fingerprint = fingerprint,
        };
    }

    // ── the unrolled plan (the managed runtime) ────────────────────────────

    /// <summary>The plan with the loop's extra passes written out as layers of their own, over the same weights: the
    /// managed runtime runs it layer by layer. One pass is the plan itself.</summary>
    public ComponentOpPlan Unroll(ComponentOpPlan plan, int passes)
    {
        if ((Refusal(plan) ?? PassesRefusal(passes)) is { } why)
        {
            throw new UnsupportedOperatorException($"loop adapter '{Name}': {why}");
        }
        if (passes == 1)
        {
            return plan;
        }
        var core = plan.Layers.GetRange(Start, Span);
        var layers = plan.Layers.GetRange(0, End);
        for (int p = 1; p < passes; p++)
        {
            layers.AddRange(core);
        }
        layers.AddRange(plan.Layers.GetRange(End, plan.Layers.Count - End));
        return plan.WithLoopRun(layers, new LoopRun(this, passes));
    }
}

/// <summary>A loop adapter written out over a plan's layers (<see cref="LoopAdapter.Unroll"/>).</summary>
public sealed record LoopRun(LoopAdapter Adapter, int Passes);
