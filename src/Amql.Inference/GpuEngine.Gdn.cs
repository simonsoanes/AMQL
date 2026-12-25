namespace Amql.Inference;

public sealed partial class GpuEngine
{
    /// <summary>Rows from which a lone sequence's Gated DeltaNet runs as a prompt (<c>amqe_gdn_prompt</c>): its
    /// recurrence in one pass, with little written to device memory. Below it, and for a verify that saves a state a
    /// row, <c>amqe_gdn</c>. <c>AMQE_GDN_PROMPT=0</c> turns it off.</summary>
    internal static int GdnPromptFrom = 64;

    /// <summary>One sequence's Gated DeltaNet after its in-projection: <paramref name="state"/> and
    /// <paramref name="history"/> advance in place, <paramref name="output"/> takes the gated, normalised rows.</summary>
    private void Gdn(LayerDevice l, LinearAttentionOp lin, IntPtr proj, int inWidth, int rows, IntPtr state, IntPtr history,
        IntPtr output, IntPtr stateSnap, IntPtr histSnap)
    {
        int rc = -100;
        if (rows >= GdnPromptFrom && stateSnap == IntPtr.Zero && histSnap == IntPtr.Zero)
        {
            rc = Native.amqe_gdn_prompt(_engine, proj, inWidth, rows, lin.KeyDim, lin.ValueDim,
                lin.NumKHeads, lin.NumVHeads, lin.HeadKDim, lin.HeadVDim, l.ConvW, lin.ConvKernel, history,
                l.ALog, l.DtBias, l.GdnNormW, (float)lin.NormEps, state, _conv, output, lin.SigmoidGate ? 1 : 0);
        }
        if (rc == -100)
        {
            rc = Native.amqe_gdn(_engine, proj, inWidth, rows, lin.KeyDim, lin.ValueDim,
                lin.NumKHeads, lin.NumVHeads, lin.HeadKDim, lin.HeadVDim, l.ConvW, lin.ConvKernel, history,
                l.ALog, l.DtBias, l.GdnNormW, (float)lin.NormEps, state, _conv, _qk, _gb, output,
                stateSnap, histSnap, lin.SigmoidGate ? 1 : 0);
        }
        Check(rc, "gated deltanet");
    }
}
