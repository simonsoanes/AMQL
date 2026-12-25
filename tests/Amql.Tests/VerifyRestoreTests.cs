using Amql.Hf;
using Amql.Inference;
using Amql.Merge;
using Amql.Vindex3;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// A verify that keeps some of its rows leaves the recurrent state those rows alone would have (amqe_gdn_restore):
/// for every number of rows checked and kept, the steps after it give the same bits as a sequence stepped plainly.
/// </summary>
[Collection("gpu")]
public class VerifyRestoreTests
{
    [Theory]
    [InlineData("qwen3_5-gdn", "f32")]
    [InlineData("qwen3_5-gdn", "nvfp4")]
    [InlineData("qwen4_exp-mtp-tiny", "f32")]
    public void Any_Rows_Kept_Leave_The_State_Of_Plain_Steps(string family, string kv)
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        string saved = GpuEngine.RequestedKvFormat;
        GpuEngine.RequestedKvFormat = kv;
        try
        {
            using var dir = new TempDir();
            string path = Path.Combine(dir.Path, "c");
            ModelToContainer.Encode(Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo", family), path, family,
                new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
            using var container = Vindex3Container.Open(path);
            using var store = container.CreateOperandStore();
            using var session = new DecodeSession(Planner.Plan(container, "target", store), store) { ExactGpuPrefill = true };
            var (ids, _) = ArchZooTests.Golden(family);
            session.Prefill(new[] { ids[0] });
            var e = session.DeviceEngine()!;
            GpuSequence drafted = e.NewSequence(), plain = e.NewSequence();
            Assert.Contains(drafted.State, s => s != IntPtr.Zero);
            var prompt = Enumerable.Range(0, 20).Select(i => ids[i * 3 % ids.Length]).ToArray();
            e.Prefill(drafted, prompt);
            e.Prefill(plain, prompt);
            int at = 0;
            int Next() => ids[(at++ * 5 + 2) % ids.Length];
            for (int n = GpuEngine.MaxDrafts + 1; n >= 1; n--)
            {
                for (int kept = 1; kept <= n; kept++)
                {
                    var rows = Enumerable.Range(0, n).Select(_ => Next()).ToArray();
                    e.Verify(drafted, rows);
                    var got = Enumerable.Range(0, kept).Select(r => e.HostLogits(r).ToArray()).ToArray();
                    e.Accept(drafted, kept);
                    for (int r = 0; r < kept; r++)
                    {
                        Assert.Equal(e.Step([plain], [rows[r]])[0], got[r]);
                    }
                    int then = Next();
                    Assert.Equal(e.Step([plain], [then])[0], e.Step([drafted], [then])[0]);
                }
            }
            e.Release(drafted);
            e.Release(plain);
        }
        finally
        {
            GpuEngine.RequestedKvFormat = saved;
        }
    }
}
