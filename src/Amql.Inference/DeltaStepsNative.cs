using System.Runtime.InteropServices;

namespace Amql.Inference;

/// <summary>
/// The device counterparts of <see cref="DeltaStepsKernel"/>
/// (native/amql_cuda/amql_streams.cu). Every pointer is device memory; each
/// buffer has its own row stride in floats. Neither entry keeps state, reads a
/// position or uses scratch, and a row's arithmetic does not depend on the
/// rows beside it, so calls may be captured into a step's graph and rows of
/// different sequences may share a launch.
/// </summary>
internal static class DeltaStepsNative
{
    private const string Lib = "amql_cuda";

    /// <summary>
    /// <see cref="DeltaStepsKernel.Recurrent"/> on the device. Per row:
    /// q [keyGroups · kDim], k [steps · keyGroups · kDim], v [steps · heads · vDim],
    /// beta [steps · heads] (sigmoid applied), g [heads] the log-decay, or with
    /// <paramref name="decayPerKey"/> = 1 [heads · kDim]. <paramref name="headMajor"/> 1 lays
    /// k, v and beta out [head, step, dim], 0 [step, head, dim]. q and k arrive raw.
    /// The state is f32 [heads][kDim][vDim], caller-owned and advanced in place: with
    /// <paramref name="state"/> the rows are one sequence's in order; with
    /// <paramref name="states"/> (a device array of <paramref name="rows"/> pointers,
    /// <paramref name="state"/> zero) row r is one token of the sequence whose state is
    /// states[r]. output [rows, heads · vDim], head-major. 0, a negative status, or -100
    /// for a geometry it does not take (vDim over 1024).
    /// </summary>
    [DllImport(Lib)]
    public static extern int amqe_delta_steps(IntPtr e, IntPtr q, int ldq, IntPtr k, int ldk, IntPtr v, int ldv,
        IntPtr g, int ldg, IntPtr beta, int ldb, int rows, int steps, int keyGroups, int heads, int kDim, int vDim,
        int headMajor, int decayPerKey, IntPtr state, IntPtr states, IntPtr output, int ldo);

    /// <summary>
    /// <see cref="DeltaStepsKernel.GatedGroupNorm"/> on the device: output = x · silu(z), each run
    /// of <paramref name="group"/> channels RMS-normalised, times weight [width]. output may be x.
    /// </summary>
    [DllImport(Lib)]
    public static extern int amqe_gated_group_norm(IntPtr e, IntPtr x, int ldx, IntPtr z, int ldz, int rows, int width, int group,
        IntPtr weight, float eps, IntPtr output, int ldo);
}
