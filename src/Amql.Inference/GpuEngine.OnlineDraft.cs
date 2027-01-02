using System.Runtime.InteropServices;

namespace Amql.Inference;

public sealed partial class GpuEngine
{
    // The server holds the engine turn for this entire sequence. Never capture the
    // caller's transient tap pointer in a decode graph.
    private sealed class OnlineCapture(IntPtr target, int capacity, int[] slots, int width, IntPtr ids)
    {
        public readonly IntPtr Target = target;
        public readonly int Capacity = capacity;
        public readonly int[] Slots = slots;
        public readonly int Width = width;
        public readonly IntPtr Ids = ids;
        public int Position;
    }

    private OnlineCapture? _onlineCapture;

    // Models with no existing block head use the same default tap recipe as Attach.BlockPlain.
    public IReadOnlyList<int> OnlineTapLayers => BlockTapLayers ??
        Enumerable.Range(0, 5).Select(i => _layers.Length / 2 + i * Math.Max(1, _layers.Length / 10))
            .Where(i => i > 0 && i < _layers.Length).ToArray();

    private void CaptureLayer(OnlineCapture capture, int layer, IntPtr source, int stride, int rows)
    {
        int slot = capture.Slots[layer];
        if (slot < 0) return;
        if (capture.Position < 0 || rows > capture.Capacity - capture.Position)
            throw new InvalidOperationException("Online tap capacity exceeded.");
        long offset = (long)capture.Position * capture.Width + (long)slot * _hidden;
        Check(Native.amqe_copy_rows(_engine, capture.Target + (nint)(offset * 4), (nuint)capture.Width * 4,
            source, (nuint)stride * 4, (nuint)_hidden * 4, rows), "online layer taps");
    }

    private void ReadWinners(OnlineCapture capture, int rows)
    {
        for (int i = 0; i < rows; i++)
            Check(Native.amqe_argmax(_engine, _logits + (nint)((long)i * Scored * 4), Scored,
                capture.Ids + i * 4, IntPtr.Zero), "online argmax");
        Check(Native.amqe_download(_engine, _hostLogits, capture.Ids, (nuint)rows * 4), "online token ids");
    }

    /// <summary>Collect a prompt and its greedy continuation. Verification writes speculative
    /// rows in place. Rejected rows get overwritten at the next accepted position. Only token
    /// IDs cross to the host for the control loop. The caller owns capacityRows × tapWidth floats laid out as
    /// tapLayers, which must be this engine's <see cref="OnlineTapLayers"/> in order, and tapWidth their count ×
    /// the hidden width: the rows are written in the engine's layout, so a buffer for other layers (or as many
    /// others) is refused before anything is written, not overrun or filled from the wrong layers.</summary>
    public int[] OnlineDraftReply(int[] prompt, IReadOnlySet<int> stop, int maxTokens, IntPtr taps, IReadOnlyList<int> tapLayers,
        int tapWidth, int capacityRows, CancellationToken cancel)
    {
        RefuseDistributed("an online draft");
        if (_visits is not null) throw NotOnVisits("an online draft");
        if (prompt.Length == 0 || prompt.Length > capacityRows || maxTokens < 0 || taps == IntPtr.Zero)
            throw new ArgumentException("Invalid online prompt, tap destination or token budget.");
        if (_onlineCapture is not null) throw new InvalidOperationException("Online capture already active.");
        var layers = OnlineTapLayers;
        if (layers.Count == 0) throw new InvalidOperationException("No available layers to tap.");
        if (!tapLayers.SequenceEqual(layers))
            throw new ArgumentException($"The tap buffer is laid out for layers {string.Join(", ", tapLayers)}, but this engine taps {string.Join(", ", layers)}.",
                nameof(tapLayers));
        if ((long)tapWidth != (long)layers.Count * _hidden)
            throw new ArgumentException($"The tap buffer's rows are {tapWidth} floats, but this engine taps {layers.Count} layers of {_hidden}.",
                nameof(tapWidth));
        var slots = Enumerable.Repeat(-1, _layers.Length).ToArray();
        for (int i = 0; i < layers.Count; i++) slots[layers[i]] = i;
        int end = prompt.Length + Math.Min(maxTokens, capacityRows - prompt.Length);
        var result = new List<int>(end);
        result.AddRange(prompt);
        cancel.ThrowIfCancellationRequested();
        var seq = NewSequence();
        IntPtr ids = IntPtr.Zero;
        try
        {
            ids = Alloc((MaxDrafts + 1) * 4);
            var capture = new OnlineCapture(taps, capacityRows, slots, checked(layers.Count * _hidden), ids);
            _onlineCapture = capture;
            Reserve(seq, end + MaxDrafts + 1);
            PrefillCore(seq, prompt, true, null);
            ReadWinners(capture, 1);
            int next = Marshal.ReadInt32(_hostLogits);
            while (result.Count < end)
            {
                cancel.ThrowIfCancellationRequested();
                int count = Math.Min(_block is { } d ? Math.Min(MaxDrafts, d.Block - 1) : MaxDrafts, end - result.Count - 1);
                int[] drafts = count > 0 && HasDrafter ? Draft(seq, next, count) : [];
                int[] batch = [next, .. drafts];
                capture.Position = result.Count;
                Verify(seq, batch);
                ReadWinners(capture, batch.Length);
                int accepted = 0;
                bool done;
                do
                {
                    result.Add(batch[accepted]);
                    done = stop.Contains(batch[accepted]);
                    next = Marshal.ReadInt32(_hostLogits, accepted * 4);
                    accepted++;
                } while (!done && accepted < batch.Length && next == batch[accepted]);
                Accept(seq, accepted);
                if (done) break;
            }
            Check(Native.amqe_sync(_engine), "online reply");
            return result.ToArray();
        }
        finally
        {
            _onlineCapture = null;
            Release(seq);
            if (ids != IntPtr.Zero) Free(ids);
        }
    }
}
