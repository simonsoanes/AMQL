using System.Runtime.InteropServices;
using Amql.Inference;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// The device delta-steps recurrence and gated group norm (amqe_delta_steps, amqe_gated_group_norm)
/// against <see cref="DeltaStepsKernel"/> on random inputs: a whole sequence in one launch, the same
/// tokens one launch each on a carried state, and one token each of several sequences in one launch
/// (a table of states). Outputs and the states left behind. Skips without a CUDA device.
/// </summary>
[Collection("gpu")]
public class DeltaStepsDeviceTests
{
    private const string Lib = "amql_cuda";
    [DllImport(Lib)] private static extern int amqe_create(out IntPtr engine);
    [DllImport(Lib)] private static extern void amqe_destroy(IntPtr engine);
    [DllImport(Lib)] private static extern int amqe_alloc(out IntPtr ptr, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_free(IntPtr ptr);
    [DllImport(Lib)] private static extern int amqe_upload(IntPtr e, IntPtr dst, float[] src, nuint bytes);
    [DllImport(Lib, EntryPoint = "amqe_upload")] private static extern int amqe_upload_pointers(IntPtr e, IntPtr dst, long[] src, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_download(IntPtr e, float[] dst, IntPtr src, nuint bytes);

    [Theory]
    [InlineData(1, 4, 4, 8, 8, true, false)]     // one write: the one-step rule
    [InlineData(3, 4, 4, 8, 8, true, false)]     // head-major, a key group a head
    [InlineData(3, 4, 4, 8, 8, false, false)]    // step-major
    [InlineData(3, 2, 4, 16, 12, false, false)]  // keys shared by two value heads
    [InlineData(2, 1, 6, 12, 40, true, false)]   // one key group for every head
    [InlineData(3, 24, 24, 128, 64, true, false)]
    [InlineData(1, 4, 4, 8, 8, true, true)]      // the decay per key channel
    [InlineData(3, 2, 4, 16, 12, false, true)]
    public void Recurrence_Matches_The_Managed_Kernel(int steps, int groups, int heads, int kDim, int vDim, bool headMajor, bool perKey)
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        const int tokens = 37, seqs = 3;
        var rng = new Random(steps * 131 + groups * 17 + heads + kDim + vDim + (headMajor ? 1 : 0));
        float[] Random(int n, double scale, double shift = 0)
        {
            var a = new float[n];
            for (int i = 0; i < n; i++)
            {
                a[i] = (float)(shift + scale * (rng.NextDouble() + rng.NextDouble() + rng.NextDouble() - 1.5));
            }
            return a;
        }
        int qw = groups * kDim, kw = steps * groups * kDim, vw = steps * heads * vDim, gw = perKey ? heads * kDim : heads, bw = steps * heads;
        int ow = heads * vDim, stateFloats = heads * kDim * vDim;
        // Strides wider than the rows, so a stride mistaken for a width shows.
        int ldq = qw + 4, ldk = kw + 8, ldv = vw + 4, ldg = gw + 4, ldb = bw + 4, ldo = ow + 8;
        var order = headMajor ? DeltaStepOrder.HeadMajor : DeltaStepOrder.StepMajor;

        float[][] Pad(float[] rows, int width, int ld)
        {
            var padded = new float[tokens * ld];
            for (int t = 0; t < tokens; t++)
            {
                Array.Copy(rows, t * width, padded, t * ld, width);
            }
            return [rows, padded];
        }
        // A sequence's inputs: tight for the managed kernel, strided for the device.
        (float[][] Q, float[][] K, float[][] V, float[][] G, float[][] B) Inputs()
        {
            var beta = Random(tokens * bw, 2).Select(x => 1f / (1f + MathF.Exp(-x))).ToArray();
            var g = Random(tokens * gw, 1, -1).Select(x => -MathF.Abs(x)).ToArray();
            return (Pad(Random(tokens * qw, 1), qw, ldq), Pad(Random(tokens * kw, 1), kw, ldk), Pad(Random(tokens * vw, 1), vw, ldv),
                Pad(g, gw, ldg), Pad(beta, bw, ldb));
        }
        var inputs = Enumerable.Range(0, seqs).Select(_ => Inputs()).ToArray();
        var expected = new float[seqs][];
        var expectedState = new float[seqs][];
        for (int s = 0; s < seqs; s++)
        {
            var state = new LinearAttentionState(heads, kDim, vDim, 1, 1);
            var (q, k, v, g, b) = inputs[s];
            expected[s] = DeltaStepsKernel.Recurrent(new Tensor2D(q[0], tokens, qw), new Tensor2D(k[0], tokens, kw),
                new Tensor2D(v[0], tokens, vw), new Tensor2D(g[0], tokens, gw), new Tensor2D(b[0], tokens, bw),
                steps, groups, heads, kDim, vDim, order, state, perKey).Data.ToArray();
            expectedState[s] = new float[stateFloats];
            for (int h = 0; h < heads; h++)
            {
                Buffer.BlockCopy(state.S[h], 0, expectedState[s], h * kDim * vDim * 4, kDim * vDim * 4);
            }
        }

        Assert.Equal(0, amqe_create(out var e));
        var held = new List<IntPtr>();
        IntPtr Device(int floats, float[]? from = null)
        {
            Assert.Equal(0, amqe_alloc(out var p, (nuint)Math.Max(4, floats) * 4));
            held.Add(p);
            if (from is not null)
            {
                Assert.Equal(0, amqe_upload(e, p, from, (nuint)floats * 4));
            }
            return p;
        }
        float[] Read(IntPtr p, int floats)
        {
            var host = new float[floats];
            Assert.Equal(0, amqe_download(e, host, p, (nuint)floats * 4));
            return host;
        }
        void Close(float[] want, float[] got, int width, int ld, string what)
        {
            double worst = 0;
            for (int t = 0; t < want.Length / width; t++)
            {
                for (int i = 0; i < width; i++)
                {
                    double w = want[t * width + i], d = Math.Abs(w - got[t * ld + i]);
                    worst = Math.Max(worst, d / Math.Max(1.0, Math.Abs(w)));
                }
            }
            Assert.True(worst < 2e-4, $"{what}: worst difference {worst:G4}");
        }
        try
        {
            var dq = inputs.Select(i => Device(tokens * ldq, i.Q[1])).ToArray();
            var dk = inputs.Select(i => Device(tokens * ldk, i.K[1])).ToArray();
            var dv = inputs.Select(i => Device(tokens * ldv, i.V[1])).ToArray();
            var dg = inputs.Select(i => Device(tokens * ldg, i.G[1])).ToArray();
            var db = inputs.Select(i => Device(tokens * ldb, i.B[1])).ToArray();
            int hm = headMajor ? 1 : 0, pk = perKey ? 1 : 0;

            // A whole sequence in one launch.
            IntPtr state = Device(stateFloats, new float[stateFloats]), output = Device(tokens * ldo);
            Assert.Equal(0, DeltaStepsNative.amqe_delta_steps(e, dq[0], ldq, dk[0], ldk, dv[0], ldv, dg[0], ldg, db[0], ldb, tokens,
                steps, groups, heads, kDim, vDim, hm, pk, state, IntPtr.Zero, output, ldo));
            Close(expected[0], Read(output, tokens * ldo), ow, ldo, "whole sequence");
            Close(expectedState[0], Read(state, stateFloats), stateFloats, stateFloats, "whole sequence, state");

            // The same tokens, a launch each on the carried state.
            IntPtr state1 = Device(stateFloats, new float[stateFloats]), output1 = Device(tokens * ldo);
            for (int t = 0; t < tokens; t++)
            {
                Assert.Equal(0, DeltaStepsNative.amqe_delta_steps(e, dq[0] + t * ldq * 4, ldq, dk[0] + t * ldk * 4, ldk, dv[0] + t * ldv * 4, ldv,
                    dg[0] + t * ldg * 4, ldg, db[0] + t * ldb * 4, ldb, 1, steps, groups, heads, kDim, vDim, hm, pk,
                    state1, IntPtr.Zero, output1 + t * ldo * 4, ldo));
            }
            var whole = Read(output, tokens * ldo);
            var stepped = Read(output1, tokens * ldo);
            for (int t = 0; t < tokens; t++)
            {
                Assert.Equal(whole.AsSpan(t * ldo, ow).ToArray(), stepped.AsSpan(t * ldo, ow).ToArray());   // bit for bit
            }
            Assert.Equal(Read(state, stateFloats), Read(state1, stateFloats));

            // One token each of several sequences in one launch: row r on states[r].
            var states = Enumerable.Range(0, seqs).Select(_ => Device(stateFloats, new float[stateFloats])).ToArray();
            Assert.Equal(0, amqe_alloc(out var table, (nuint)seqs * 8));
            held.Add(table);
            Assert.Equal(0, amqe_upload_pointers(e, table, states.Select(p => (long)p).ToArray(), (nuint)seqs * 8));
            IntPtr bq = Device(seqs * ldq), bk = Device(seqs * ldk), bv = Device(seqs * ldv), bg = Device(seqs * ldg), bb = Device(seqs * ldb);
            IntPtr bo = Device(seqs * ldo);
            float[] Row(float[] strided, int t, int ld) => strided.AsSpan(t * ld, ld).ToArray();
            var batched = new float[seqs][];
            for (int s = 0; s < seqs; s++)
            {
                batched[s] = new float[tokens * ow];
            }
            for (int t = 0; t < tokens; t++)
            {
                Assert.Equal(0, amqe_upload(e, bq, inputs.SelectMany(i => Row(i.Q[1], t, ldq)).ToArray(), (nuint)(seqs * ldq) * 4));
                Assert.Equal(0, amqe_upload(e, bk, inputs.SelectMany(i => Row(i.K[1], t, ldk)).ToArray(), (nuint)(seqs * ldk) * 4));
                Assert.Equal(0, amqe_upload(e, bv, inputs.SelectMany(i => Row(i.V[1], t, ldv)).ToArray(), (nuint)(seqs * ldv) * 4));
                Assert.Equal(0, amqe_upload(e, bg, inputs.SelectMany(i => Row(i.G[1], t, ldg)).ToArray(), (nuint)(seqs * ldg) * 4));
                Assert.Equal(0, amqe_upload(e, bb, inputs.SelectMany(i => Row(i.B[1], t, ldb)).ToArray(), (nuint)(seqs * ldb) * 4));
                Assert.Equal(0, DeltaStepsNative.amqe_delta_steps(e, bq, ldq, bk, ldk, bv, ldv, bg, ldg, bb, ldb, seqs,
                    steps, groups, heads, kDim, vDim, hm, pk, IntPtr.Zero, table, bo, ldo));
                var rows = Read(bo, seqs * ldo);
                for (int s = 0; s < seqs; s++)
                {
                    Array.Copy(rows, s * ldo, batched[s], t * ow, ow);
                }
            }
            for (int s = 0; s < seqs; s++)
            {
                Close(expected[s], batched[s], ow, ow, $"batched, sequence {s}");
                Close(expectedState[s], Read(states[s], stateFloats), stateFloats, stateFloats, $"batched, sequence {s}, state");
            }
            // Sequence 0 in a batch is the same arithmetic as alone.
            for (int t = 0; t < tokens; t++)
            {
                Assert.Equal(whole.AsSpan(t * ldo, ow).ToArray(), batched[0].AsSpan(t * ow, ow).ToArray());
            }
        }
        finally
        {
            foreach (var p in held)
            {
                amqe_free(p);
            }
            amqe_destroy(e);
        }
    }

    [Theory]
    [InlineData(5, 32, 8)]
    [InlineData(3, 1536, 64)]
    [InlineData(1, 48, 48)]
    public void Gated_Group_Norm_Matches_The_Managed_Kernel(int rows, int width, int group)
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        var rng = new Random(rows + width + group);
        float[] Random(int n, double scale, double shift = 0) =>
            Enumerable.Range(0, n).Select(_ => (float)(shift + scale * (rng.NextDouble() * 2 - 1))).ToArray();
        float[] x = Random(rows * width, 2), z = Random(rows * width, 3), weight = Random(width, 0.3, 1);
        const double eps = 1e-5;
        var want = DeltaStepsKernel.GatedGroupNorm(new Tensor2D(x.ToArray(), rows, width), new Tensor2D(z.ToArray(), rows, width), weight, eps, group).Data;

        Assert.Equal(0, amqe_create(out var e));
        var held = new List<IntPtr>();
        IntPtr Device(float[] from)
        {
            Assert.Equal(0, amqe_alloc(out var p, (nuint)from.Length * 4));
            held.Add(p);
            Assert.Equal(0, amqe_upload(e, p, from, (nuint)from.Length * 4));
            return p;
        }
        try
        {
            IntPtr dx = Device(x), dz = Device(z), dw = Device(weight);
            Assert.Equal(0, DeltaStepsNative.amqe_gated_group_norm(e, dx, width, dz, width, rows, width, group, dw, (float)eps, dx, width));
            var got = new float[rows * width];
            Assert.Equal(0, amqe_download(e, got, dx, (nuint)got.Length * 4));
            for (int i = 0; i < got.Length; i++)
            {
                Assert.True(Math.Abs(want[i] - got[i]) < 1e-5 * Math.Max(1.0, Math.Abs(want[i])), $"element {i}: {want[i]} vs {got[i]}");
            }
        }
        finally
        {
            foreach (var p in held)
            {
                amqe_free(p);
            }
            amqe_destroy(e);
        }
    }
}
