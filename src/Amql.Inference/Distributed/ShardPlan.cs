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
    public string Label => $"{Layer}.{(Ffn ? "ffn" : "mixer")}";
}

/// <summary>The divisions of the second round (docs/tensor-parallel.md) a plan may make: an
/// operator whose division is not allowed is placed whole, as in the first round.</summary>
[Flags]
public enum ShardDivisions
{
    Experts = 1,
    IndexedAttention = 2,
    LinearAttention = 4,
    Vocabulary = 8,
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

    /// <summary>Stored bytes of a tensor (the container's, block scales included); null
    /// counts two bytes an element from the plan's shapes.</summary>
    [JsonIgnore]
    public Func<OperandRef, long>? BytesOf { get; init; }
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
        OperatorShard[][] ffns, ShardOptions options, ShardHead? head = null)
    {
        Capacities = capacities;
        Bytes = bytes;
        FixedBytes = fixedBytes;
        Operators = operators;
        Mixers = mixers;
        Ffns = ffns;
        PlannedContext = options.PlannedContext;
        PlannedSequences = options.PlannedSequences;
        KvFormat = options.KvFormat;
        FfnUnitRows = options.FfnUnitRows;
        Head = head;
        Fingerprint = ComputeFingerprint();
    }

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

    public long PlannedContext { get; }
    public int PlannedSequences { get; }
    public string KvFormat { get; }
    public int FfnUnitRows { get; }

    /// <summary>A stable hash of the assignment (and what it was planned for): two
    /// nodes that agree on it hold complementary shards.</summary>
    public string Fingerprint { get; }

    /// <summary>Settings the coordinator chose for this cluster by default (not part of the
    /// fingerprint), each as a line for people, e.g. a precision applied because the weights are 4-bit.</summary>
    public IReadOnlyList<string> Defaults { get; internal set; } = [];

    public OperatorShard Mixer(int layer, int node) => Mixers[layer][node];

    public OperatorShard Ffn(int layer, int node) => Ffns[layer][node];

    /// <summary>The nodes other than the coordinator that hold part of an operator.</summary>
    public IEnumerable<int> Holders(int layer, bool ffn)
    {
        var row = ffn ? Ffns[layer] : Mixers[layer];
        for (int n = 1; n < row.Length; n++)
        {
            if (row[n].Holds)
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
            if (Mixers[l][node].Holds || Ffns[l][node].Holds)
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
        if (Head is { } divided)
        {
            string pieces = divided.EmbeddingOnDevice ? "norms, embedding" : "norms";
            string lookups = divided.EmbeddingOnDevice ? "embedding lookups on the device" : "embedding rows read on the host (no device bytes)";
            sb.AppendLine(CultureInfo.InvariantCulture, $"  fixed on node 0: {Gb(FixedBytes)} ({pieces}); {lookups}");
        }
        else
        {
            string whole = HeadWhole is null ? "" : "; the head is whole: " + HeadWhole;
            sb.AppendLine(CultureInfo.InvariantCulture, $"  fixed on node 0: {Gb(FixedBytes)} (embedding, head, norms){whole}");
        }
        sb.Append("  layer  op     units");
        for (int n = 0; n < Nodes; n++)
        {
            sb.Append(CultureInfo.InvariantCulture, $"  {"node " + n,-12}");
        }
        sb.AppendLine();
        foreach (var op in Operators)
        {
            sb.Append(CultureInfo.InvariantCulture, $"  {op.Layer,5}  {(op.Ffn ? "ffn" : "mixer"),-5}  {(op.Divisible ? op.Units.ToString(CultureInfo.InvariantCulture) : "whole"),5}");
            for (int n = 0; n < Nodes; n++)
            {
                var s = op.Ffn ? Ffns[op.Layer][n] : Mixers[op.Layer][n];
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
        Fingerprint = Fingerprint,
        Defaults = [.. Defaults],
        HeadOperator = Head?.Operator,
        Head = Head?.Shards.Select(Encode).ToList(),
        HeadRows = Head?.Rows ?? 0,
        EmbeddingOnDevice = Head?.EmbeddingOnDevice ?? false,
        HeadWhole = HeadWhole,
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
            new ShardOptions { PlannedContext = dto.PlannedContext, PlannedSequences = dto.PlannedSequences, KvFormat = dto.KvFormat, FfnUnitRows = dto.FfnUnitRows },
            head) { HeadWhole = dto.HeadWhole };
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
