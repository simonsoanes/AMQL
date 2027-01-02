using Amql.Inference;

namespace Amql.Server;

// ── Virtual tokens on the batch path (docs/prompt-prefix-tuning.md, "Serving"; GenerationRun.Virtual.cs) ───────────
//
// The reply's prompt starts with its adapter's P ids. A prompt adapter's rows are a span over the embeddings there
// (Spans), read with the prompt as an image's are. A prefix adapter's keys and values are written into a fresh
// sequence's caches (GpuEngine.PrimeVirtualPrefix) once it is reserved, and the prompt is read from P on. A sequence
// reused from anywhere (kept, restored from disk or a peer, a stored system block, a restart point) that reaches P or
// further holds the rows already, because it was made under the same ids; one that holds part of a prefix only starts
// again from nothing, since a prefix goes in whole.

internal sealed partial class BatchScheduler
{
    /// <summary>Why the engine runs no virtual tokens of kind <paramref name="tuning"/>; null when it runs them.</summary>
    internal string? VirtualTokensRefusal(VirtualTuning tuning) => _engine.VirtualTokensRefusal(tuning);

    /// <summary>On the device's thread, in Prepare: a reused sequence that holds some but not all of the reply's prefix
    /// starts again at position 0 (true). The sequence was made under the same ids, so this does not happen in practice.</summary>
    private bool PartPrefix(Job job, GpuSequence seq)
    {
        if (job.Run.Virtual is not { Tuning: VirtualTuning.Prefix } adapter || seq.Position <= 0 || seq.Position >= adapter.Tokens)
        {
            return false;
        }
        _engine.Reset(seq);
        job.Readers = null;
        job.PreviousContext = null;
        return true;
    }

    /// <summary>In Prepare, once the sequence is reserved: writes the reply's prefix into a sequence that does not hold
    /// it yet. Returns the positions not to be read: P then (written rather than read), else <paramref name="reused"/>.</summary>
    private int PrimeVirtual(Job job, GpuSequence seq, int reused, long planned)
    {
        if (job.Run.Virtual is not { Tuning: VirtualTuning.Prefix } adapter || seq.Position >= adapter.Tokens)
        {
            return reused;
        }
        Device(() =>
        {
            _engine.PrimeVirtualPrefix(seq, adapter, planned);
            return 0;
        });
        return seq.Position;
    }
}
