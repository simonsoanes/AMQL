using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using Amql.Vindex3;

namespace Amql.Inference.Distributed;

/// <summary>What one node holds of one operator.</summary>
public enum ShardKind
{
    /// <summary>Nothing: the node is not called for this operator.</summary>
    None,

    /// <summary>Units <c>[Start, Start + Count)</c> of a divisible operator: KV-head
    /// groups of a softmax attention, 32-row blocks of a dense FFN.</summary>
    Range,

    /// <summary>The whole operator.</summary>
    Whole,
}

/// <summary>One node's share of one operator (see <see cref="ShardKind"/>).</summary>
public readonly record struct OperatorShard(ShardKind Kind, int Start, int Count)
{
    public static readonly OperatorShard None = new(ShardKind.None, 0, 0);
    public static readonly OperatorShard Whole = new(ShardKind.Whole, 0, 0);
    public static OperatorShard Units(int start, int count) => count == 0 ? None : new(ShardKind.Range, start, count);

    public bool Holds => Kind != ShardKind.None;

    public override string ToString() => Kind switch
    {
        ShardKind.None => "-",
        ShardKind.Whole => "all",
        _ => $"{Start}+{Count}",
    };
}

/// <summary>How an operator of the plan divides: by what unit, how many, how big.</summary>
public sealed record ShardOperator(int Layer, bool Ffn, string What, bool Divisible, int Units, int UnitRows, long Bytes, long UnitBytes)
{
    /// <summary>The operator's own label, as <c>--tp-plan</c> prints it.</summary>
    public string Label => $"{Layer}.{(Experts ? "experts" : Ffn ? "ffn" : "mixer")}";

    /// <summary>A layer's routed experts divided by expert (<see cref="ShardDivisions.Experts"/>):
    /// the third operator slot beside the mixer and the FFN (<see cref="Ffn"/> is then true too).</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public bool Experts { get; init; }

    /// <summary>Bytes that go with the first unit, beyond its share of <see cref="Bytes"/>
    /// (a shared expert and its gate, placed with the experts' first unit).</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public long FirstBytes { get; init; }

    /// <summary>Which slot of its layer the operator fills.</summary>
    [JsonIgnore]
    public ShardSlot Slot =>Experts ? ShardSlot.Experts : Ffn ? ShardSlot.Ffn : ShardSlot.Mixer;
}

/// <summary>A layer's operator slots: its mixer, its (dense) FFN, its routed experts.</summary>
public enum ShardSlot
{
    Mixer,
    Ffn,
    Experts,
}

/// <summary>The divisions of the second round (docs/tensor-parallel.md) a plan may make: an
/// operator whose division is not allowed is placed whole, as in the first round.</summary>
[Flags]
public enum ShardDivisions
{
    /// <summary>None of them (training's plans; the first round's).</summary>
    None = 0,

    Experts = 1,
    IndexedAttention = 2,
    LinearAttention = 4,
    Vocabulary = 8,

    All = Experts | IndexedAttention | LinearAttention | Vocabulary,
}

/// <summary>
/// The head divided by vocabulary rows (docs/tensor-parallel.md, "The head and the embedding,
/// by vocabulary"): units of <see cref="ShardPlan.VocabularyUnitRows"/> stored rows of the
/// projection, the last one shorter; a padded table's rows past <see cref="Rows"/> are in no
/// unit (never read, never scored).
/// </summary>
/// <param name="Operator">The head as a divisible operator (its <see cref="ShardOperator.Layer"/> is
/// -1: it is in no layer, and runs after every layer); not in <see cref="ShardPlan.Operators"/>.</param>
/// <param name="Shards">Each node's units.</param>
/// <param name="Rows">The scored vocabulary.</param>
/// <param name="EmbeddingOnDevice">An untied embedding table on the coordinator's device; false
/// when it is read a row at a time on the host (no device bytes), and always false for a tied
/// table, whose rows are the head's.</param>
public sealed record ShardHead(ShardOperator Operator, OperatorShard[] Shards, int Rows, bool EmbeddingOnDevice);

/// <summary>Planning settings: the context each node's KV share is sized for, the KV
/// format, the FFN unit, and how bytes are counted.</summary>
public sealed class ShardOptions
{
    /// <summary>Stored vocabulary rows per unit of a divided head (1,024; tests of small
    /// vocabularies take fewer).</summary>
    public int VocabularyUnitRows { get; init; } = ShardPlan.VocabularyUnitRows;

    /// <summary>Which second-round divisions the plan may make (every one, for inference;
    /// training passes none, so its plans keep those operators whole).</summary>
    public ShardDivisions Divisions { get; init; } =
        ShardDivisions.Experts | ShardDivisions.IndexedAttention | ShardDivisions.LinearAttention | ShardDivisions.Vocabulary;

    /// <summary>Why a stored tensor cannot be served as a slice, or null when it can
    /// (<see cref="WeightLoader.SliceRefusal"/>); the planner asks before it divides an operator of
    /// the second round and places it whole with the reason otherwise. Null: every cut is taken.</summary>
    [JsonIgnore]
    public Func<OperandRef, TensorSlice, string?>? SliceRefusal { get; init; }

    /// <summary>Positions a sequence's KV cache is planned for (a node's attention share
    /// includes its heads' cache at this length).</summary>
    public long PlannedContext { get; init; } = 8192;

    /// <summary>Sequences planned for at <see cref="PlannedContext"/> each.</summary>
    public int PlannedSequences { get; init; } = 1;

    /// <summary>The KV format the nodes will store: <c>fp16</c>, <c>f32</c> or <c>nvfp4</c>.</summary>
    public string KvFormat { get; init; } = "fp16";

    /// <summary>FFN rows per unit (a multiple of 32 keeps 4-bit block scales whole).</summary>
    public int FfnUnitRows { get; init; } = 32;

    /// <summary>Bytes of one exchange's partial on the device (a prompt chunk's rows × hidden × 4): the size of
    /// each staging buffer the coordinator allocates for workers' partials, counted in its fixed bytes
    /// (<see cref="ShardPlanner.StagingBytes"/>). Inference sets it (the coordinator and every node's join alike);
    /// zero (training) counts none.</summary>
    public long ExchangeBytes { get; init; }

    /// <summary>Stored bytes of a tensor (the container's, block scales included); null
    /// counts two bytes an element from the plan's shapes.</summary>
    [JsonIgnore]
    public Func<OperandRef, long>? BytesOf { get; init; }

    /// <summary>Bytes an element of a small tensor costs: a norm's weight or bias, a projection's
    /// bias, a router's scale or the experts' selection bias, which the planner otherwise counts at
    /// its own fixed 4 (f32). Training supplies one that counts a trained tensor's gradient and both
    /// AdamW moments beside its value (16 an element); null counts 4, as inference does.</summary>
    [JsonIgnore]
    public Func<OperandRef, int>? ElementBytesOf { get; init; }

    /// <summary>Device bytes of the drafter the coordinator runs beside the model (an MTP layer's
    /// weights and its own KV cache at the planned context, or a drafter's weights, and their
    /// scratch): a fixed piece of node 0 (docs/tensor-parallel.md, "Built: speculative decoding").</summary>
    public long DrafterBytes { get; init; }

    /// <summary>Layers whose mixer is placed whole on the coordinator, whatever else could divide it:
    /// a drafter there reads their caches.</summary>
    public IReadOnlyList<int> CoordinatorMixers { get; init; } = [];
}

/// <summary>
/// Which node holds which part of every layer's mixer and FFN (see
/// docs/tensor-parallel.md, "Capacity"). Node 0 is the coordinator: it also holds every
/// norm, the residual and the final norm, and the embedding and the head unless the head is
/// divided by vocabulary (<see cref="Head"/>). Built by
/// <see cref="ShardPlanner.Build"/>, deterministic from the plan and the capacities,
/// so every node can rebuild it and compare <see cref="Fingerprint"/>.
/// </summary>
public sealed class ShardPlan
{
    internal ShardPlan(long[] capacities, long[] bytes, long fixedBytes, ShardOperator[] operators, OperatorShard[][] mixers,
        OperatorShard[][] ffns, ShardOptions options, OperatorShard[][]? experts = null, ShardHead? head = null)
    {
        Capacities = capacities;
        Bytes = bytes;
        FixedBytes = fixedBytes;
        Operators = operators;
        Mixers = mixers;
        Ffns = ffns;
        ExpertShards = experts ?? mixers.Select(r => Enumerable.Repeat(OperatorShard.None, r.Length).ToArray()).ToArray();
        _expertsDivided = new bool[mixers.Length];
        foreach (var op in operators.Where(o => o.Experts))
        {
            _expertsDivided[op.Layer] = true;
        }
        PlannedContext = options.PlannedContext;
        PlannedSequences = options.PlannedSequences;
        KvFormat = options.KvFormat;
        FfnUnitRows = options.FfnUnitRows;
        Divisions = options.Divisions;
        DrafterBytes = options.DrafterBytes;
        CoordinatorMixers = [.. options.CoordinatorMixers];
        Head = head;
        Fingerprint = ComputeFingerprint();
    }

    /// <summary>
    /// The plan of a data-parallel training run (docs/training.md, "Data-parallel"): every node holds the whole model,
    /// so nothing is assigned; it names the nodes, their capacity weights and <paramref name="tag"/> (what the run
    /// agreed, hashed by the caller), under a format no tensor-parallel plan has, so the two never share a fingerprint.
    /// </summary>
    public static ShardPlan Replicas(IReadOnlyList<long> capacities, string tag) =>
        new([.. capacities], [.. capacities], 0, [], [], [], new ShardOptions { KvFormat = "replica-" + tag, PlannedContext = 0 });

    /// <summary>Bytes of the drafter among the coordinator's fixed pieces (0: none planned for).</summary>
    public long DrafterBytes { get; }

    /// <summary>Bytes of the coordinator's staging buffers for workers' partials among its fixed pieces
    /// (<see cref="ShardPlanner.StagingBytes"/>; 0 when none are counted). Not part of the fingerprint.</summary>
    public long StagingBytes { get; internal init; }

    /// <summary>The layers whose mixer the plan was asked to keep whole on the coordinator (a
    /// drafter there reads their caches). The assignment shows them; this is what to ask again.</summary>
    public IReadOnlyList<int> CoordinatorMixers { get; }

    /// <summary>Stored vocabulary rows per unit of a divided head, unless the options say otherwise.</summary>
    public const int VocabularyUnitRows = 1024;

    /// <summary>The head divided by vocabulary rows, or null when it is whole on the
    /// coordinator (with the embedding), as in the first round.</summary>
    public ShardHead? Head { get; }

    /// <summary>Why the head was not divided although the vocabulary division was allowed (a row cut
    /// its stored format cannot take), or null. Not part of the fingerprint: the assignment already is.</summary>
    public string? HeadWhole { get; internal init; }

    /// <summary>What a node holds of the head: its units of a divided head, or (undivided)
    /// all of it on the coordinator.</summary>
    public OperatorShard HeadShard(int node) =>
        Head is { } h ? h.Shards[node] : node == 0 ? OperatorShard.Whole : OperatorShard.None;

    /// <summary>The scored vocabulary rows <c>[Start, Start + Count)</c> a node holds of a
    /// divided head (none: count 0).</summary>
    public (int Start, int Count) HeadRows(int node)
    {
        if (Head is not { } h || h.Shards[node] is not { Kind: ShardKind.Range } s)
        {
            return (0, 0);
        }
        int unit = h.Operator.UnitRows;
        int start = s.Start * unit;
        return (start, Math.Min(h.Rows, (s.Start + s.Count) * unit) - start);
    }

    /// <summary>The nodes other than the coordinator that hold part of a divided head.</summary>
    public IEnumerable<int> HeadHolders()
    {
        for (int n = 1; n < Nodes; n++)
        {
            if (HeadShard(n).Holds)
            {
                yield return n;
            }
        }
    }

    /// <summary>Nodes, the coordinator first.</summary>
    public int Nodes => Capacities.Count;

    public int Layers => Mixers.Length;

    /// <summary>Bytes each node offered.</summary>
    public IReadOnlyList<long> Capacities { get; }

    /// <summary>Bytes each node was given (weights and planned KV cache).</summary>
    public IReadOnlyList<long> Bytes { get; }

    /// <summary>Bytes of the coordinator's fixed pieces (embedding, head, norms).</summary>
    public long FixedBytes { get; }

    /// <summary>Every placeable operator, by layer (mixer, then FFN).</summary>
    public IReadOnlyList<ShardOperator> Operators { get; }

    // [layer][node]
    private OperatorShard[][] Mixers { get; }
    private OperatorShard[][] Ffns { get; }
    private OperatorShard[][] ExpertShards { get; }
    private readonly bool[] _expertsDivided;

    public long PlannedContext { get; }
    public int PlannedSequences { get; }
    public string KvFormat { get; }
    public int FfnUnitRows { get; }

    /// <summary>The divisions the plan was made with.</summary>
    public ShardDivisions Divisions { get; }

    /// <summary>A stable hash of the assignment (and what it was planned for): two
    /// nodes that agree on it hold complementary shards.</summary>
    public string Fingerprint { get; }

    /// <summary>Settings the coordinator chose for this cluster by default (not part of the
    /// fingerprint), each as a line for people, e.g. a precision applied because the weights are 4-bit.</summary>
    public IReadOnlyList<string> Defaults { get; internal set; } = [];

    public OperatorShard Mixer(int layer, int node) => Mixers[layer][node];

    public OperatorShard Ffn(int layer, int node) => Ffns[layer][node];

    /// <summary>The node's share of the layer's routed experts when they are divided by
    /// expert (<see cref="ExpertsDivided"/>): units are experts. None otherwise (the experts
    /// are then part of the FFN slot, whole).</summary>
    public OperatorShard Experts(int layer, int node) => ExpertShards[layer][node];

    /// <summary>Whether the layer's routed experts are their own operator, divided by expert:
    /// the coordinator routes, holders compute their experts, a dense FFN beside them is the
    /// FFN slot (by rows).</summary>
    public bool ExpertsDivided(int layer) => _expertsDivided[layer];

    /// <summary>Whether the layer's dense FFN (beside divided experts) and its experts go to their
    /// workers in one exchange: every worker holds part of both or of neither. The message then
    /// carries both inputs (the experts' input and selection as side data) and each holder returns
    /// both partials, one after the other; they are summed apart, as two exchanges would.</summary>
    public bool ExpertsFolded(int layer)
    {
        _folded ??= Enumerable.Range(0, Layers).Select(Folds).ToArray();
        return _folded[layer];
    }

    private bool[]? _folded;

    private bool Folds(int layer)
    {
        if (!_expertsDivided[layer] || !Operators.Any(o => o.Layer == layer && o.Slot == ShardSlot.Ffn))
        {
            return false;
        }
        for (int n = 1; n < Nodes; n++)
        {
            if (Ffns[layer][n].Holds != ExpertShards[layer][n].Holds)
            {
                return false;
            }
        }
        return true;
    }

    /// <summary>Whether the layer's attention has a block-sparse indexer and is divided by KV
    /// heads (<see cref="ShardDivisions.IndexedAttention"/>): the indexer is then whole on the
    /// coordinator, which selects each row's blocks and sends the block list ([rows x topK] int32)
    /// as the mixer exchange's side data; holders attend over it with their heads only.</summary>
    public bool SelectsOnCoordinator(int layer, ComponentOpPlan full) =>
        full.Layers[layer].Attention?.Indexer is not null
        && Operators.Any(o => o.Layer == layer && o.Slot == ShardSlot.Mixer && o.Divisible);

    public OperatorShard Shard(int layer, ShardSlot slot, int node) => slot switch
    {
        ShardSlot.Mixer => Mixers[layer][node],
        ShardSlot.Ffn => Ffns[layer][node],
        _ => ExpertShards[layer][node],
    };

    /// <summary>The nodes other than the coordinator that hold part of an operator.</summary>
    public IEnumerable<int> Holders(int layer, bool ffn) => Holders(layer, ffn ? ShardSlot.Ffn : ShardSlot.Mixer);

    /// <summary>The nodes other than the coordinator that hold part of the operator in a slot.</summary>
    public IEnumerable<int> Holders(int layer, ShardSlot slot)
    {
        for (int n = 1; n < Nodes; n++)
        {
            if (Shard(layer, slot, n).Holds)
            {
                yield return n;
            }
        }
    }

    /// <summary>Whether the node holds part of any operator.</summary>
    public bool HoldsAny(int node)
    {
        for (int l = 0; l < Layers; l++)
        {
            if (Mixers[l][node].Holds || Ffns[l][node].Holds || ExpertShards[l][node].Holds)
            {
                return true;
            }
        }
        return Head is not null && HeadShard(node).Holds;
    }

    private string Canonical()
    {
        var sb = new StringBuilder();
        sb.Append(CultureInfo.InvariantCulture, $"tp1;n{Nodes};ctx{PlannedContext}x{PlannedSequences};kv{KvFormat};u{FfnUnitRows};");
        for (int l = 0; l < Layers; l++)
        {
            sb.Append(CultureInfo.InvariantCulture, $"L{l}:");
            for (int n = 0; n < Nodes; n++)
            {
                sb.Append(Mixers[l][n].ToString()).Append(',');
            }
            sb.Append('|');
            for (int n = 0; n < Nodes; n++)
            {
                sb.Append(Ffns[l][n].ToString()).Append(',');
            }
            if (_expertsDivided[l])
            {
                // Only where experts are their own operator: a plan without (training's) reads as before.
                sb.Append("|E");
                for (int n = 0; n < Nodes; n++)
                {
                    sb.Append(ExpertShards[l][n].ToString()).Append(',');
                }
            }
            sb.Append(';');
        }
        if (Head is { } head)
        {
            // Only a divided head adds to the text: a plan without one keeps its fingerprint.
            sb.Append(CultureInfo.InvariantCulture, $"H{head.Rows}u{head.Operator.UnitRows}:");
            for (int n = 0; n < Nodes; n++)
            {
                sb.Append(head.Shards[n].ToString()).Append(',');
            }
            sb.Append(head.EmbeddingOnDevice ? "|e;" : "|h;");
        }
        if (DrafterBytes > 0)
        {
            // Only a plan with a drafter adds to the text: one without keeps its fingerprint.
            sb.Append(CultureInfo.InvariantCulture, $"D{DrafterBytes};");
        }
        return sb.ToString();
    }

    private string ComputeFingerprint() =>
        Convert.ToHexString(SHA256.HashData(Encoding.ASCII.GetBytes(Canonical()))).ToLowerInvariant()[..32];

    /// <summary>The plan for people: what each node offered and was given, and for every
    /// layer what each node holds of its mixer and its FFN.</summary>
    public string Describe()
    {
        var sb = new StringBuilder();
        sb.AppendLine(CultureInfo.InvariantCulture, $"shard plan {Fingerprint}: {Nodes} nodes, planned for {PlannedSequences} x {PlannedContext} positions ({KvFormat} KV)");
        for (int n = 0; n < Nodes; n++)
        {
            sb.AppendLine(CultureInfo.InvariantCulture,
                $"  node {n}{(n == 0 ? " (coordinator)" : "")}: {Gb(Bytes[n])} of {Gb(Capacities[n])} ({100.0 * Bytes[n] / Math.Max(1, Capacities[n]):F0}%)");
        }
        foreach (string line in Defaults)
        {
            sb.AppendLine(CultureInfo.InvariantCulture, $"  default: {line}");
        }
        // The fixed pieces: the embedding and head unless the head is divided (then the embedding only
        // when it is on the device), every norm, and routers beside divided experts.
        string routers = (Operators.Any(o => o.Experts) ? ", routers" : "") + (DrafterBytes > 0 ? $", the drafter {Gb(DrafterBytes)}" : "") +
            (StagingBytes > 0 ? $", staging buffers {Gb(StagingBytes)}" : "");
        if (Head is { } divided)
        {
            string pieces = divided.EmbeddingOnDevice ? "embedding, norms" : "norms";
            string lookups = divided.EmbeddingOnDevice ? "embedding lookups on the device" : "embedding rows read on the host (no device bytes)";
            sb.AppendLine(CultureInfo.InvariantCulture, $"  fixed on node 0: {Gb(FixedBytes)} ({pieces}{routers}); {lookups}");
        }
        else
        {
            string whole = HeadWhole is null ? "" : "; the head is whole: " + HeadWhole;
            sb.AppendLine(CultureInfo.InvariantCulture, $"  fixed on node 0: {Gb(FixedBytes)} (embedding, head, norms{routers}){whole}");
        }
        int kindWidth = Operators.Any(o => o.Experts) ? 7 : 5;
        sb.Append("  layer  ").Append("op".PadRight(kindWidth)).Append("  units");
        for (int n = 0; n < Nodes; n++)
        {
            sb.Append(CultureInfo.InvariantCulture, $"  {"node " + n,-12}");
        }
        sb.AppendLine();
        foreach (var op in Operators)
        {
            string kind = (op.Experts ? "experts" : op.Ffn ? "ffn" : "mixer").PadRight(kindWidth);
            sb.Append(CultureInfo.InvariantCulture, $"  {op.Layer,5}  {kind}  {(op.Divisible ? op.Units.ToString(CultureInfo.InvariantCulture) : "whole"),5}");
            for (int n = 0; n < Nodes; n++)
            {
                var s = Shard(op.Layer, op.Slot, n);
                string cell = s.Kind switch
                {
                    ShardKind.None => "-",
                    ShardKind.Whole => "whole",
                    _ => $"[{s.Start}, {s.Start + s.Count})",
                };
                sb.Append(CultureInfo.InvariantCulture, $"  {cell,-12}");
            }
            sb.Append("  ").Append(op.What).AppendLine();
        }
        if (Head is { } head)
        {
            sb.Append(CultureInfo.InvariantCulture, $"  {"",5}  {"head",-5}  {head.Operator.Units,5}");
            for (int n = 0; n < Nodes; n++)
            {
                var s = head.Shards[n];
                string cell = s.Holds ? $"[{s.Start}, {s.Start + s.Count})" : "-";
                sb.Append(CultureInfo.InvariantCulture, $"  {cell,-12}");
            }
            sb.Append("  ").Append(head.Operator.What).AppendLine();
        }
        return sb.ToString();
    }

    internal static string Gb(long bytes) => (bytes / 1e9).ToString("F2", CultureInfo.InvariantCulture) + " GB";

    // ── JSON ─────────────────────────────────────────────────────────────────

    private sealed class Dto
    {
        public long[] Capacities { get; set; } = [];
        public long[] Bytes { get; set; } = [];
        public long FixedBytes { get; set; }
        public long PlannedContext { get; set; }
        public int PlannedSequences { get; set; }
        public string KvFormat { get; set; } = "";
        public int FfnUnitRows { get; set; }
        public List<ShardOperator> Operators { get; set; } = [];
        public List<List<int[]>> Mixers { get; set; } = [];
        public List<List<int[]>> Ffns { get; set; } = [];

        // Absent from a plan with no experts divided (as every plan before them was).
        [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
        public List<List<int[]>>? Experts { get; set; }

        [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
        public int Divisions { get; set; }

        public string Fingerprint { get; set; } = "";
        public List<string> Defaults { get; set; } = [];

        // A divided head (absent in a plan without one).
        [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
        public ShardOperator? HeadOperator { get; set; }

        [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
        public List<int[]>? Head { get; set; }

        [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
        public int HeadRows { get; set; }

        [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
        public bool EmbeddingOnDevice { get; set; }

        [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
        public string? HeadWhole { get; set; }

        // The drafter's fixed bytes on the coordinator (absent without one).
        [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
        public long DrafterBytes { get; set; }

        [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
        public int[]? CoordinatorMixers { get; set; }

        // The coordinator's staging buffers among its fixed bytes (absent when none are counted).
        [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
        public long StagingBytes { get; set; }
    }

    private static int[] Encode(OperatorShard s) => [(int)s.Kind, s.Start, s.Count];

    private static OperatorShard Decode(int[] v) => new((ShardKind)v[0], v[1], v[2]);

    public string ToJson() => JsonSerializer.Serialize(new Dto
    {
        Capacities = [.. Capacities],
        Bytes = [.. Bytes],
        FixedBytes = FixedBytes,
        PlannedContext = PlannedContext,
        PlannedSequences = PlannedSequences,
        KvFormat = KvFormat,
        FfnUnitRows = FfnUnitRows,
        Operators = [.. Operators],
        Mixers = Mixers.Select(r => r.Select(Encode).ToList()).ToList(),
        Ffns = Ffns.Select(r => r.Select(Encode).ToList()).ToList(),
        Experts = _expertsDivided.Any(d => d) ? ExpertShards.Select(r => r.Select(Encode).ToList()).ToList() : null,
        Divisions = (int)Divisions,
        Fingerprint = Fingerprint,
        Defaults = [.. Defaults],
        HeadOperator = Head?.Operator,
        Head = Head?.Shards.Select(Encode).ToList(),
        HeadRows = Head?.Rows ?? 0,
        EmbeddingOnDevice = Head?.EmbeddingOnDevice ?? false,
        HeadWhole = HeadWhole,
        DrafterBytes = DrafterBytes,
        CoordinatorMixers = CoordinatorMixers.Count > 0 ? [.. CoordinatorMixers] : null,
        StagingBytes = StagingBytes,
    });

    /// <summary>A plan read back; refuses one whose fingerprint does not match its assignment.</summary>
    public static ShardPlan FromJson(string json)
    {
        var dto = JsonSerializer.Deserialize<Dto>(json) ?? throw new InvalidDataException("an empty shard plan");
        var head = dto.Head is { } shards && dto.HeadOperator is { } headOp
            ? new ShardHead(headOp, shards.Select(Decode).ToArray(), dto.HeadRows, dto.EmbeddingOnDevice)
            : null;
        var plan = new ShardPlan(dto.Capacities, dto.Bytes, dto.FixedBytes, [.. dto.Operators],
            dto.Mixers.Select(r => r.Select(Decode).ToArray()).ToArray(),
            dto.Ffns.Select(r => r.Select(Decode).ToArray()).ToArray(),
            new ShardOptions
            {
                PlannedContext = dto.PlannedContext, PlannedSequences = dto.PlannedSequences, KvFormat = dto.KvFormat, FfnUnitRows = dto.FfnUnitRows,
                Divisions = (ShardDivisions)dto.Divisions, DrafterBytes = dto.DrafterBytes, CoordinatorMixers = dto.CoordinatorMixers ?? [],
            },
            dto.Experts?.Select(r => r.Select(Decode).ToArray()).ToArray(), head) { HeadWhole = dto.HeadWhole, StagingBytes = dto.StagingBytes };
        if (plan.Fingerprint != dto.Fingerprint)
        {
            throw new InvalidDataException($"shard plan fingerprint {dto.Fingerprint} does not match its assignment ({plan.Fingerprint})");
        }
        plan.Defaults = dto.Defaults ?? [];
        return plan;
    }
}

/// <summary>A model that does not fit the capacities given, with the numbers.</summary>
public sealed class ShardPlanException(string message) : InvalidOperationException(message);
