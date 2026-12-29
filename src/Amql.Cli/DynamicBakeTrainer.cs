using System.Text.Json.Nodes;
using Amql.Hf;
using Amql.Inference;
using Amql.Merge;
using Amql.Vindex3;

namespace Amql.Cli;

/// <summary>
/// How a bake trains its LoRA and decodes its evaluations: offline over a container it opens itself
/// (<see cref="ContainerBakeTrainer"/>), or on an engine a server lends while it serves
/// (<see cref="LeaseBakeTrainer"/>). The rest of the bake is the same for both.
/// </summary>
public interface IDynamicBakeTrainer
{
    /// <summary>Where the forward pass runs, as the bake prints it.</summary>
    string Describe { get; }

    /// <summary>The model name the container records (written with the LoRA as its base).</summary>
    string ContainerModel { get; }

    /// <summary>The layers a bake trains when it is not told: the last four that can carry a LoRA.</summary>
    List<int> DefaultLayers(int count = 4);

    /// <summary>Trains on <paramref name="train"/>, evaluating on <paramref name="eval"/> before and after.</summary>
    LoraTrainReport Train(IReadOnlyList<LoraExample> train, IReadOnlyList<LoraExample> eval, LoraTrainOptions options,
        Action<object> log, CancellationToken cancel);
}

/// <summary>The model a bake renders, reads and trains with: its chat template, tokenizer and stop tokens as the
/// server has them, and how it trains.</summary>
public sealed record DynamicBakeModel(ChatTemplate Template, HfTokenizer Tokenizer, IReadOnlySet<int>? StopTokens, IDynamicBakeTrainer Trainer);

/// <summary>The offline bake's trainer: the container opened on first use (the weights loaded by the trainer itself),
/// the forward pass managed or on a device engine of its own (<c>--device</c>).</summary>
public sealed class ContainerBakeTrainer(string containerDir, string component, bool device, WeightWorkingSet? workingSet)
    : IDynamicBakeTrainer, IDisposable
{
    private Vindex3Container? _container;

    private Vindex3Container Container => _container ??= Vindex3Container.Open(containerDir);

    public string Describe => device ? "forward pass on the device engine" : "managed forward pass";

    public string ContainerModel => Container.Index.Model;

    public List<int> DefaultLayers(int count = 4)
    {
        using var operands = Container.CreateOperandStore();
        return DynamicBake.DefaultLayers(Planner.Plan(Container, component, operands), count);
    }

    public LoraTrainReport Train(IReadOnlyList<LoraExample> train, IReadOnlyList<LoraExample> eval, LoraTrainOptions options,
        Action<object> log, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        return LoraTrainer.Train(Container, component, train, eval, options with { DeviceForward = device, WorkingSet = workingSet }, log);
    }

    public void Dispose() => _container?.Dispose();
}

/// <summary>A serving engine's trainer: no weights loaded, every piece of device work in one of the lease's turns,
/// between the server's own (<see cref="LoraTrainer.Train(LoraEngineLease, IReadOnlyList{LoraExample}, IReadOnlyList{LoraExample}, LoraTrainOptions, Action{object}, CancellationToken)"/>).</summary>
public sealed class LeaseBakeTrainer(LoraEngineLease lease, string containerModel) : IDynamicBakeTrainer
{
    public string Describe => "on the serving engine, in turns between the server's own";

    public string ContainerModel => containerModel;

    public List<int> DefaultLayers(int count = 4) => DynamicBake.DefaultLayers(lease.Plan, count);

    public LoraTrainReport Train(IReadOnlyList<LoraExample> train, IReadOnlyList<LoraExample> eval, LoraTrainOptions options,
        Action<object> log, CancellationToken cancel) =>
        LoraTrainer.Train(lease, train, eval, options, log, cancel);
}

/// <summary>What a bake reports as it goes: its phase (<c>select</c>, <c>train</c>, <c>verify</c>, <c>activate</c>) and
/// each of the trainer's log entries.</summary>
public sealed class DynamicBakeProgress
{
    public Action<string>? Phase { get; init; }

    public Action<JsonObject>? Entry { get; init; }
}

/// <summary>
/// What one prefix's bake came to. <see cref="Kind"/> is <c>skipped</c>, <c>nothing_to_bake</c>, <c>up_to_date</c>,
/// <c>dry_run</c>, <c>activated</c>, <c>ready</c> (verified and kept, not served) or <c>rejected</c>; <see cref="Summary"/> is the line the bake's summary prints.
/// The rest is set as far as the bake went.
/// </summary>
public sealed record DynamicBakeOutcome(string Prefix, string Kind, string Summary)
{
    public string? Version { get; init; }
    public IReadOnlyList<string> Baked { get; init; } = [];
    public int SavedPerRequest { get; init; }
    public long SavedSeen { get; init; }
    public int TrainedOn { get; init; }
    public int HeldOut { get; init; }
    public int StepsRun { get; init; }

    /// <summary>Why training stopped before its last step (it passed the gate with margin at an evaluation), or null.</summary>
    public string? StopReason { get; init; }
    public double InitialLoss { get; init; } = double.NaN;
    public double FinalLoss { get; init; } = double.NaN;
    public (DynamicRates Before, DynamicRates After)? Head { get; init; }
    public (DynamicRates Before, DynamicRates After)? Tail { get; init; }
    public string? Gate { get; init; }
    public bool Forced { get; init; }

    /// <summary>Seconds by phase: <c>select</c> (promote, estimate, split and build), <c>train</c> (the training steps),
    /// <c>evaluate</c> (the rest of the trainer's time: its evaluations and setting up), <c>verify</c>, <c>activate</c>.</summary>
    public IReadOnlyDictionary<string, double> Seconds { get; init; } = new Dictionary<string, double>();

    /// <summary>As JSON, for a server's bake job.</summary>
    public JsonObject ToJson()
    {
        static JsonNode? Finite(double x) => double.IsFinite(x) ? JsonValue.Create(Math.Round(x, 6)) : null;
        var o = new JsonObject
        {
            ["prefix"] = Prefix,
            ["outcome"] = Kind,
            ["summary"] = Summary,
            ["version"] = Version,
            ["baked_tools"] = new JsonArray(Baked.Select(t => (JsonNode?)t).ToArray()),
            ["saved_tokens_per_request"] = SavedPerRequest,
            ["saved_tokens_seen"] = SavedSeen,
            ["trained_on"] = TrainedOn,
            ["held_out"] = HeldOut,
            ["steps_run"] = StepsRun,
            ["stop_reason"] = StopReason,
            ["initial_loss"] = Finite(InitialLoss),
            ["final_loss"] = Finite(FinalLoss),
            ["verify"] = Head is { } h && Tail is { } t ? new JsonObject
            {
                ["head"] = new JsonObject { ["before"] = h.Before.ToJson(), ["after"] = h.After.ToJson() },
                ["tail"] = new JsonObject { ["before"] = t.Before.ToJson(), ["after"] = t.After.ToJson() },
            } : null,
            ["gate"] = Gate,
            ["forced"] = Forced,
            ["seconds"] = new JsonObject(Seconds.Select(p => KeyValuePair.Create(p.Key, (JsonNode?)Math.Round(p.Value, 3)))),
        };
        return o;
    }
}
