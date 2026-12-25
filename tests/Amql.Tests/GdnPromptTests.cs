using System.Runtime.InteropServices;
using Amql.Inference;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// The Gated DeltaNet over a prompt chunk (amqe_gdn_prompt) against the recurrence written out a row at a time
/// in double: its outputs, the state and the conv history it leaves, over two chunks so that the second starts from
/// the first's. Random projections with decays from near 1 to small. Skips without a CUDA device.
/// </summary>
[Collection("gpu")]
public class GdnPromptTests(ITestOutputHelper output)
{
    private const string Lib = "amql_cuda";
    [DllImport(Lib)] private static extern int amqe_create(out IntPtr engine);
    [DllImport(Lib)] private static extern void amqe_destroy(IntPtr engine);
    [DllImport(Lib)] private static extern int amqe_alloc(out IntPtr ptr, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_free(IntPtr ptr);
    [DllImport(Lib)] private static extern int amqe_upload(IntPtr e, IntPtr dst, float[] src, nuint bytes);
    [DllImport(Lib)] private static extern int amqe_download(IntPtr e, float[] dst, IntPtr src, nuint bytes);
    [DllImport(Lib)]
    private static extern int amqe_gdn_prompt(IntPtr e, IntPtr proj, int ldp, int rows, int keyDim, int valueDim,
        int nk, int nv, int kd, int vd, IntPtr convW, int kernel, IntPtr history,
        IntPtr aLog, IntPtr dtBias, IntPtr normW, float normEps, IntPtr state, IntPtr conv, IntPtr output, int gateAct);

    [Theory]
    [InlineData(16, 32, 128, 4, 1024, 1)]   // the model's own shape
    [InlineData(16, 32, 128, 4, 77, 1)]     // a last step short of 32 rows
    [InlineData(4, 4, 128, 4, 300, 0)]
    [InlineData(8, 64, 128, 4, 96, 1)]      // many value heads a key head
    [InlineData(4, 8, 64, 3, 65, 0)]
    [InlineData(2, 4, 256, 5, 130, 1)]
    [InlineData(2, 4, 128, 6, 3, 1)]        // fewer rows than the convolution's window
    public void Matches_The_Recurrence_In_Double(int nk, int nv, int vd, int kernel, int rows, int gateAct)
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        const int kd = 128;
        int key = nk * kd, val = nv * vd, conv = 2 * key + val, width = conv + val + 2 * nv, hl = kernel - 1;
        var rng = new Random(nk * 31 + nv + vd + rows);
        float[] Random(int n, double scale, double shift = 0)
        {
            var a = new float[n];
            for (int i = 0; i < n; i++)
            {
                a[i] = (float)(shift + scale * (rng.NextDouble() + rng.NextDouble() + rng.NextDouble() - 1.5));
            }
            return a;
        }
        float[] convW = Random(conv * kernel, 1), aLog = Random(nv, 1, -1), dt = Random(nv, 1, -2), norm = Random(vd, 0.3, 1);
        float[] state = Random(nv * kd * vd, 0.1), history = Random(conv * hl, 1);
        var hostState = Array.ConvertAll(state, v => (double)v);
        var hostHistory = Array.ConvertAll(history, v => (double)v);

        Assert.Equal(0, amqe_create(out var e));
        var held = new List<IntPtr>();
        IntPtr Device(int floats, float[]? from = null)
        {
            Assert.Equal(0, amqe_alloc(out var p, (nuint)floats * 4));
            held.Add(p);
            if (from is not null)
            {
                Assert.Equal(0, amqe_upload(e, p, from, (nuint)floats * 4));
            }
            return p;
        }
        try
        {
            IntPtr dW = Device(convW.Length, convW), dA = Device(nv, aLog), dDt = Device(nv, dt), dN = Device(vd, norm);
            IntPtr dS = Device(state.Length, state), dH = Device(history.Length, history), dC = Device(rows * conv), dO = Device(rows * val);
            for (int chunk = 0; chunk < 2; chunk++)
            {
                var proj = Random(rows * width, 1);
                IntPtr dP = Device(proj.Length, proj);
                Assert.Equal(0, amqe_gdn_prompt(e, dP, width, rows, key, val, nk, nv, kd, vd, dW, kernel, dH, dA, dDt, dN, 1e-6f,
                    dS, dC, dO, gateAct));
                var o = new float[rows * val];
                Assert.Equal(0, amqe_download(e, o, dO, (nuint)o.Length * 4));
                Assert.Equal(0, amqe_download(e, state, dS, (nuint)state.Length * 4));
                Assert.Equal(0, amqe_download(e, history, dH, (nuint)history.Length * 4));
                var expected = Host(proj, width, rows, nk, nv, kd, vd, convW, kernel, hostHistory, aLog, dt, norm, hostState, gateAct);
                double outError = Relative(o, expected), stateError = Relative(state, hostState), histError = Relative(history, hostHistory);
                output.WriteLine($"chunk {chunk}: relative rms out {outError:E2}, state {stateError:E2}, history {histError:E2}");
                Assert.True(outError < 5e-6, $"outputs off by {outError:E2}");
                Assert.True(stateError < 5e-6, $"state off by {stateError:E2}");
                Assert.True(histError < 1e-7, $"history off by {histError:E2}");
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

    private static double Relative(float[] a, double[] b)
    {
        double d = 0, n = 0;
        for (int i = 0; i < a.Length; i++)
        {
            d += (a[i] - b[i]) * (a[i] - b[i]);
            n += b[i] * b[i];
        }
        return Math.Sqrt(d / Math.Max(n, 1e-300));   // NaN fails the comparison
    }

    // S ← decay·S;  δ = β·(v − Sᵀk);  S ← S + k ⊗ δ;  o = Sᵀq / √K, then the gated norm.
    private static double[] Host(float[] proj, int width, int rows, int nk, int nv, int kd, int vd, float[] w, int kernel,
        double[] history, float[] aLog, float[] dt, float[] norm, double[] state, int gateAct)
    {
        int key = nk * kd, val = nv * vd, channels = 2 * key + val, hl = kernel - 1;
        var conv = new double[rows * channels];
        for (int c = 0; c < channels; c++)
        {
            for (int r = 0; r < rows; r++)
            {
                double acc = 0;
                for (int i = 0; i < kernel; i++)
                {
                    int p = r - hl + i;
                    acc += w[c * kernel + i] * (p >= 0 ? proj[p * width + c] : history[c * hl + (-p - 1)]);
                }
                conv[r * channels + c] = acc / (1 + Math.Exp(-acc));
            }
            var before = history.AsSpan(c * hl, hl).ToArray();
            for (int i = 0; i < hl; i++)
            {
                history[c * hl + i] = rows - 1 - i >= 0 ? proj[(rows - 1 - i) * width + c] : before[i - rows];
            }
        }
        var o = new double[rows * val];
        Parallel.For(0, nv, h =>
        {
            int kh = h / (nv / nk);
            var S = state.AsSpan(h * kd * vd, kd * vd);
            var delta = new double[vd];
            for (int r = 0; r < rows; r++)
            {
                var q = conv.AsSpan(r * channels + kh * kd, kd);
                var k = conv.AsSpan(r * channels + key + kh * kd, kd);
                double qn = 0, kn = 0;
                for (int i = 0; i < kd; i++)
                {
                    qn += q[i] * q[i];
                    kn += k[i] * k[i];
                }
                qn = 1 / Math.Sqrt(qn + 1e-6);
                kn = 1 / Math.Sqrt(kn + 1e-6);
                double a = proj[r * width + channels + val + nv + h] + dt[h];
                double decay = Math.Exp(-Math.Exp(aLog[h]) * Math.Log(1 + Math.Exp(a)));
                double beta = 1 / (1 + Math.Exp(-proj[r * width + channels + val + h]));
                for (int d = 0; d < vd; d++)
                {
                    double read = 0;
                    for (int i = 0; i < kd; i++)
                    {
                        S[i * vd + d] *= decay;
                        read += S[i * vd + d] * k[i] * kn;
                    }
                    delta[d] = beta * (conv[r * channels + 2 * key + h * vd + d] - read);
                }
                double ss = 0;
                var row = o.AsSpan(r * val + h * vd, vd);
                for (int d = 0; d < vd; d++)
                {
                    double sum = 0;
                    for (int i = 0; i < kd; i++)
                    {
                        S[i * vd + d] += k[i] * kn * delta[d];
                        sum += S[i * vd + d] * q[i] * qn;
                    }
                    row[d] = sum / Math.Sqrt(kd);
                    ss += row[d] * row[d];
                }
                double inv = 1 / Math.Sqrt(ss / vd + 1e-6);
                for (int d = 0; d < vd; d++)
                {
                    double z = proj[r * width + channels + h * vd + d];
                    row[d] *= inv * norm[d] * (gateAct != 0 ? 1 / (1 + Math.Exp(-z)) : z / (1 + Math.Exp(-z)));
                }
            }
        });
        return o;
    }
}
