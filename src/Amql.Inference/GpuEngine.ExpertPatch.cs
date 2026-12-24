using Amql.Vindex3;

namespace Amql.Inference;

public sealed partial class GpuEngine
{
    // A stack owns one contiguous allocation of codes or BF16 words. Resolve
    // ranges relative to this leaf (a tied operand can appear in other leaves).
    // If any changed dependency cannot be placed, replay the whole leaf.
    private bool PrepareExpertRows(WeightScope scope, WeightLoader weights, HashSet<OperandRef> changed,
        GpuEngine shadow, List<(IntPtr, IntPtr, long)> copies)
    {
        var ranges = new List<(IntPtr Target, byte[] Data, int Start, int Length)>();
        if (!ExpertChanges(scope, weights, changed, ranges)) return false;
        StageExpertChanges(shadow, copies, ranges);
        return true;
    }

    private bool ExpertChanges(WeightScope scope, WeightLoader weights, HashSet<OperandRef> changed,
        List<(IntPtr Target, byte[] Data, int Start, int Length)> ranges)
    {
        var matrix = scope.Result;
        if (_shard is not null || _builtSlices is not null || scope.ExpertRows is not { } parts ||
            matrix.Type is not (NVFP4 or BF16) || parts.Sum(p => p.Rows) != matrix.Rows) return false;
        long total = (long)matrix.Rows * matrix.Cols;
        long expected = matrix.Type == NVFP4 ? total / 2 : total * 2;
        if (!scope.Allocs.Contains((matrix.Ptr, expected))) return false;

        var remaining = scope.Reads.Where(changed.Contains).ToHashSet();
        long first = 0;
        foreach (var (operand, rows) in parts)
        {
            long offset = first * matrix.Cols;
            first += rows;
            if (!changed.Contains(operand)) continue;
            remaining.Remove(operand);
            long count = (long)rows * matrix.Cols;
            if (matrix.Type == BF16)
            {
                if (weights.Store.DtypeOf(operand.ObjectId, operand.TensorName) != Amql.Safetensors.Dtype.BF16 ||
                    weights.DeviceSource(operand, rows, matrix.Cols).Bf16 is not { } bits ||
                    bits.LongLength != count || count > Array.MaxLength / 2) return false;
                var data = System.Runtime.InteropServices.MemoryMarshal.AsBytes(bits.AsSpan()).ToArray();
                ranges.Add((matrix.Ptr + (nint)(offset * 2), data, 0, data.Length));
                continue;
            }

            // Native training changes codes alone. Other overlays, scale
            // changes and transitions to a different representation need replay.
            WeightPatchEntry? old = null, next = null;
            _builtPatch?.TryGet(operand.ObjectId, operand.TensorName, out old);
            weights.Patch?.TryGet(operand.ObjectId, operand.TensorName, out next);
            if (old is { Native: null } || next is { Native: null } ||
                (old?.Native ?? next?.Native) is not { } basis ||
                basis.Rows != rows || basis.Cols != matrix.Cols || offset % 2 != 0 ||
                basis.Original.LongLength * 2 != count) return false;
            if (next?.Native is { } target && !ReferenceEquals(basis, target) &&
                (target.Rows != rows || target.Cols != matrix.Cols || target.Global != basis.Global ||
                 !target.Scales.AsSpan().SequenceEqual(basis.Scales) ||
                 !target.Original.AsSpan().SequenceEqual(basis.Original))) return false;
            var before = old?.Native?.Codes ?? basis.Original;
            var after = next?.Native?.Codes ?? basis.Original;
            if (before.Length != after.Length || after.Length != basis.Original.Length) return false;
            foreach (var (at, size) in ChangedPages(before, after))
                ranges.Add((matrix.Ptr + (nint)(offset / 2 + at), after, at, size));
        }
        return remaining.Count == 0;
    }

    private static void StageExpertChanges(GpuEngine shadow, List<(IntPtr, IntPtr, long)> copies,
        List<(IntPtr Target, byte[] Data, int Start, int Length)> ranges)
    {

        // Pack adjacent staging data together to avoid an allocation per page.
        for (int i = 0; i < ranges.Count;)
        {
            int end = i, bytes = 0;
            while (end < ranges.Count && (end == i || (long)bytes + ranges[end].Length <= 8L << 20))
                bytes += ranges[end++].Length;
            var stage = new byte[bytes];
            int at = 0;
            for (int j = i; j < end; j++)
            {
                var r = ranges[j];
                r.Data.AsSpan(r.Start, r.Length).CopyTo(stage.AsSpan(at));
                at += r.Length;
            }
            var ptr = shadow.UploadBytes(stage);
            at = 0;
            for (; i < end; i++)
            {
                var r = ranges[i];
                copies.Add((r.Target, ptr + at, r.Length));
                at += r.Length;
            }
        }
    }

    internal static IEnumerable<(int Offset, int Size)> ChangedPages(byte[] before, byte[] after)
    {
        if (before.Length != after.Length) throw new ArgumentException("expert code lengths differ");
        int start = -1;
        for (int at = 0; at < after.Length;)
        {
            int size = Math.Min(4096, after.Length - at);
            if (!before.AsSpan(at, size).SequenceEqual(after.AsSpan(at, size)))
            {
                if (start < 0) start = at;
            }
            else if (start >= 0)
            {
                yield return (start, at - start);
                start = -1;
            }
            at += size;
        }
        if (start >= 0) yield return (start, after.Length - start);
    }
}
