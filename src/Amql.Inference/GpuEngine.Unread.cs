namespace Amql.Inference;

// ── a prompt chunk whose last residual nothing reads ────────────────────────
//
// Only a prompt's last row reaches the head. In every chunk before it the last layer's output is
// computed and dropped: what later passes need from that layer is its KV rows, its indexer's keys
// or its recurrent state, all written before its attention or output projection runs. Such a chunk
// stops there. No value anything reads changes, so the logits keep their bits.
//
// The callers say when a pass is unread (GpuEngine.PrefillCore, SharedPass) and the default is
// read; a probe, a tap, calibration or training that looks at the last layer turns it off here.

public sealed partial class GpuEngine
{
    /// <summary>Whether an unread chunk's last layer stops at its caches and states
    /// (<c>AMQL_SKIP_UNREAD=0</c> runs it whole). Settable for the parity tests.</summary>
    internal static bool SkipUnread { get; set; } = Environment.GetEnvironmentVariable("AMQL_SKIP_UNREAD") != "0";

    /// <summary>Prompt passes whose last layer stopped at its caches and states (for tests).</summary>
    internal long UnreadLayersSkipped { get; private set; }

    /// <summary>The layer an unread pass stops in, or -1 when something looks at it after all.</summary>
    private int StateOnlyLayer()
    {
        if (!SkipUnread || _shard is not null || _allHidden is not null || _capture is not null || _gramLayer >= 0 ||
            _lowerLayer >= 0 || _massOut != IntPtr.Zero || PrefillResidualSink is not null ||
            ResidualTap is not null || MixerInputTap is not null ||
            QueryProbe is not null || BlockListProbe is not null || SelectionProbe is not null || RoutingTap is not null)
        {
            return -1;
        }
        UnreadLayersSkipped++;
        return _layers.Length - 1;
    }
}
