using Amql.Inference;

namespace Amql.Server;

internal sealed partial class BatchScheduler
{
    /// <summary>Whether a sequence's state is the weights' alone: neither a LoRA of its own, nor further passes of a loop
    /// adapter, nor another number of experts made it. Only such states are paged out, stored for a system block or given to a peer.</summary>
    private static bool PlainState(GpuSequence seq) => GpuEngine.LoraOf(seq) is null && seq.Passes == 1 && GpuEngine.ExpertLimitOf(seq) is null;
}
