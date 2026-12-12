using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Merge;

/// <summary>Whether two states of a model compute with the same weights, bit for bit: on the device engine
/// (<see cref="WeightLoader.DeviceValues"/>: a BF16-stored matrix a LoRA touches is rounded back to BF16) and on the
/// managed path (<see cref="WeightLoader.ManagedValues"/>: widened to f32, never rounded back). Null
/// <see cref="FirstDifference"/> when both are true.</summary>
public sealed record EffectiveComparison(bool Device, bool Managed, string? FirstDifference)
{
    public bool Unchanged => Device && Managed;
}

/// <summary>
/// Compares a container with LoRAs over it (at their weights, composed as a server composes them) against another,
/// as <c>POST /amql/containers/{name}/commit</c> reports <c>effective_weights_unchanged</c> (docs/server.md). A segment
/// whose recorded SHA-256 is the same in both indexes and that no LoRA of either side touches is taken as the same
/// bytes; in any other segment each tensor no LoRA touches is compared byte for byte, and each tensor a LoRA touches
/// (on either side) is built both ways and compared bit for bit. So the cost is reading the segments that changed.
/// </summary>
public static class EffectiveWeights
{
    public static EffectiveComparison Compare(string beforeDir, IReadOnlyList<(string Dir, double Weight)> beforeLoras,
        string afterDir, IReadOnlyList<(string Dir, double Weight)> afterLoras, CancellationToken cancel = default)
    {
        using var before = Vindex3Container.Open(beforeDir);
        using var after = Vindex3Container.Open(afterDir);
        using var beforeStore = before.CreateOperandStore();
        using var afterStore = after.CreateOperandStore();
        var beforePatch = LoraAdapter.Compose(beforeLoras.Select(l => (LoraAdapter.Load(l.Dir), l.Weight)).ToList());
        var afterPatch = LoraAdapter.Compose(afterLoras.Select(l => (LoraAdapter.Load(l.Dir), l.Weight)).ToList());
        var patched = (beforePatch?.Entries ?? []).Concat(afterPatch?.Entries ?? []).Select(e => e.Key).ToHashSet(StringComparer.Ordinal);
        var beforeWeights = new WeightLoader(beforeStore, beforePatch);
        var afterWeights = new WeightLoader(afterStore, afterPatch);

        var objects = beforeStore.ObjectIds.Order(StringComparer.Ordinal).ToList();
        if (!objects.SequenceEqual(afterStore.ObjectIds.Order(StringComparer.Ordinal)))
            return new EffectiveComparison(false, false, "the containers hold other weight objects");
        bool device = true, managed = true;
        string? first = null;
        void Differs(string what, bool onDevice, bool onManaged)
        {
            device &= !onDevice;
            managed &= !onManaged;
            first ??= what;
        }
        foreach (string obj in objects)
        {
            var b = before.Index.Representations[before.CanonicalRepresentationId(obj)];
            var a = after.Index.Representations[after.CanonicalRepresentationId(obj)];
            bool touched = patched.Any(k => k.StartsWith(obj + "/", StringComparison.Ordinal));
            if (b.SegmentSha256 == a.SegmentSha256 && !touched)
                continue;
            using var bs = SegmentFile.Open(Path.Combine(beforeDir, b.Segment));
            using var segment = SegmentFile.Open(Path.Combine(afterDir, a.Segment));
            var bt = bs.Header.Tensors.Select(t => (t.Name, t.Dtype, Shape: string.Join("x", t.Shape))).Order().ToList();
            if (!bt.SequenceEqual(segment.Header.Tensors.Select(t => (t.Name, t.Dtype, Shape: string.Join("x", t.Shape))).Order()))
            {
                Differs($"{obj} holds other tensors, types or shapes", true, true);
                continue;
            }
            foreach (var t in bs.Header.Tensors)
            {
                cancel.ThrowIfCancellationRequested();
                string key = obj + "/" + t.Name;
                if (!patched.Contains(key))
                {
                    if (!bs.ReadBytes(t.Name, SegmentRead.Once).AsSpan().SequenceEqual(segment.ReadBytes(t.Name, SegmentRead.Once)))
                        Differs($"{key}: stored bytes", true, true);
                    continue;
                }
                var operand = new OperandRef(obj, t.Name);
                int rows = checked((int)t.Shape[0]), cols = checked((int)t.Shape[1]);
                var (bb, bf) = beforeWeights.DeviceValues(operand, rows, cols);
                var (ab, af) = afterWeights.DeviceValues(operand, rows, cols);
                bool sameDevice = bb is not null && ab is not null ? bb.AsSpan().SequenceEqual(ab)
                    : bf is not null && af is not null && Bits(bf).SequenceEqual(Bits(af));
                bool sameManaged = Bits(beforeWeights.ManagedValues(operand, rows, cols)).SequenceEqual(Bits(afterWeights.ManagedValues(operand, rows, cols)));
                if (!sameDevice || !sameManaged)
                    Differs($"{key}: {(sameDevice ? "" : "device")}{(sameDevice || sameManaged ? "" : " and ")}{(sameManaged ? "" : "managed")} values", !sameDevice, !sameManaged);
            }
        }
        return new EffectiveComparison(device, managed, first);

        static ReadOnlySpan<int> Bits(float[] values) => System.Runtime.InteropServices.MemoryMarshal.Cast<float, int>(values);
    }
}
