using Amql.Hf;
using Amql.Inference;
using Amql.Vindex3;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// A server's bake runs its device work between two iterations of the batch loop (BatchScheduler.Guest.cs). On a model
/// with a drafter an iteration of a lone reply is a draft, a verify and an accept, and what the drafter reads next (its
/// caches, its pending hidden state, the captured passes) must come through another owner's work untouched: a reply
/// speculating with a guest's prefills and steps between its iterations gives the same logits, to the bit, as alone.
/// Skips without a CUDA device.
/// </summary>
[Collection("gpu")]
public class GuestSpeculationIsolationTests : IDisposable
{
    private static string Zoo => Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo");

    private readonly string _kvFormat = GpuEngine.RequestedKvFormat;
    public GuestSpeculationIsolationTests() => GpuEngine.RequestedKvFormat = "f32";
    public void Dispose() => GpuEngine.RequestedKvFormat = _kvFormat;

    [Fact]
    public void A_speculating_reply_reads_the_same_with_another_sequences_work_between_its_iterations()
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        const string family = "qwen4_exp-mtp-tiny";
        using var dir = new TempDir();
        string containerDir = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Path.Combine(Zoo, family), containerDir, family,
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = true });
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var (ids, _) = ArchZooTests.Golden(family);
        using var session = new DecodeSession(plan, store) { ExactGpuPrefill = true };
        session.Prefill(new[] { ids[0] });
        var engine = session.DeviceEngine()!;
        Assert.True(engine.HasDrafter, "the fixture's drafter did not load: the test would not speculate");

        int[] prompt = Enumerable.Range(0, 12).Select(i => ids[(i * 3 + 1) % ids.Length]).ToArray();
        int[] other = Enumerable.Range(0, 20).Select(i => ids[(i * 5 + 2) % ids.Length]).ToArray();
        const int tokens = 32;

        // Greedy speculation as the batch loop runs it for a lone reply, each accepted row's logits kept;
        // guest(i) runs between iterations i and i + 1.
        (List<float[]> Logits, int Verifies) Speculate(Action<int>? guest)
        {
            var seq = engine.NewSequence();
            var logits = new List<float[]>();
            int verifies = 0;
            try
            {
                var first = engine.Prefill(seq, prompt);
                logits.Add(first);
                int token = Sampler.ArgMax(first);
                for (int iteration = 0; logits.Count < tokens; iteration++)
                {
                    var drafts = engine.Draft(seq, token, 3);
                    var rows = new[] { token }.Concat(drafts).ToArray();
                    engine.Verify(seq, rows);
                    verifies++;
                    int kept = 0;
                    while (true)
                    {
                        var row = engine.HostLogits(kept).ToArray();
                        logits.Add(row);
                        token = Sampler.ArgMax(row);
                        kept++;
                        if (kept == rows.Length || rows[kept] != token)
                        {
                            break;
                        }
                    }
                    engine.Accept(seq, kept);
                    guest?.Invoke(iteration);
                }
            }
            finally
            {
                engine.Release(seq);
            }
            return (logits, verifies);
        }

        var alone = Speculate(null);
        Assert.True(alone.Verifies < tokens - 1, "no draft was ever kept: the reply did not really speculate");

        // The guest: a sequence of its own, prefilled again now and then and stepped otherwise.
        var mine = engine.NewSequence();
        try
        {
            var beside = Speculate(i =>
            {
                if (i % 4 == 0)
                {
                    engine.Reset(mine);
                    engine.Prefill(mine, other);
                }
                else
                {
                    engine.Step(new[] { mine }, new[] { other[i % other.Length] });
                }
            });
            Assert.Equal(alone.Logits.Count, beside.Logits.Count);
            Assert.Equal(alone.Verifies, beside.Verifies);
            for (int i = 0; i < alone.Logits.Count; i++)
            {
                Assert.True(alone.Logits[i].AsSpan().SequenceEqual(beside.Logits[i]), $"row {i} differs with a guest's work between the iterations");
            }
        }
        finally
        {
            engine.Release(mine);
        }
    }
}
