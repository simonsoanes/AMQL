using System.Diagnostics;
using Amql.Hf;
using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Tests;

[Collection("gpu")]
public class PromptTuningGpuTests(Xunit.Abstractions.ITestOutputHelper output)
{
    [Fact]
    public void CompareServerSlicesOnRealText()
    {
        if (Environment.GetEnvironmentVariable("AMQL_TEST_TUNER_MODEL") is not { Length: > 0 } path)
        {
            return;
        }
        var tokenizer = HfTokenizer.FromTokenizerFile(Path.Combine(path, "tokenizer.json"));
        var ids = tokenizer.EncodeToIds(File.ReadAllText(Environment.GetEnvironmentVariable("AMQL_TEST_TUNER_TEXT")!)).ToArray();
        using var container = Vindex3Container.Open(path);
        using var store = container.CreateOperandStore();
        using var session = DecodeSession.Open(container, "target", store, WeightWorkingSet.OnDemandBf16);
        var engine = session.DeviceEngine() ?? throw new InvalidOperationException(session.GpuRefusal);
        var tuner = engine.PromptTuner ?? throw new InvalidOperationException("tuner disabled");
        var seq = engine.NewSequence();
        int cap = engine.PromptChunkRows;
        int size = (4096 + cap - 1) / cap * cap;
        engine.Reserve(seq, size + 128);

        (double Ms, float[] Logits) Run(int offset, bool tune)
        {
            engine.Reset(seq);
            long start = Stopwatch.GetTimestamp();
            var prefix = ids.AsSpan(offset, size);
            var empty = tune ? engine.PrefillSlice(seq, prefix, false) : engine.PrefillCore(seq, prefix, false, null);
            double ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            Assert.Empty(empty);
            var suffix = ids.AsSpan(offset + size, 128);
            var logits = tune ? engine.PrefillSlice(seq, suffix, true) : engine.PrefillCore(seq, suffix, true, null);
            Assert.Equal(size + 128, seq.Position);
            Assert.True(logits.All(float.IsFinite));
            return (ms, logits);
        }

        Run(0, false);
        int trials = 0, matches = 0;
        double maxDelta = 0;
        var ratios = new List<double>();
        while (tuner.Sampling(size, false) || ratios.Count < 7 || trials < 23)
        {
            bool sampling = tuner.Sampling(size, false);
            int rows = tuner.Rows;
            int offset = trials * 2137 % (ids.Length - size - 128);
            var first = Run(offset, trials % 2 != 0);
            var second = Run(offset, trials % 2 == 0);
            var (fixedRun, tuned) = trials % 2 == 0 ? (first, second) : (second, first);
            var delta = fixedRun.Logits.Zip(tuned.Logits, (x, y) => Math.Abs(x - y)).Max();
            bool same = Sampler.ArgMax(fixedRun.Logits) == Sampler.ArgMax(tuned.Logits);
            if (same) matches++;
            maxDelta = Math.Max(maxDelta, delta);
            if (rows == cap) Assert.Equal(0f, delta);
            if (!sampling) ratios.Add(tuned.Ms / fixedRun.Ms);
            output.WriteLine($"rows={rows} fixed={fixedRun.Ms:F1} tuned={tuned.Ms:F1} delta={delta:F4} same={same}");
            trials++;
        }
        ratios.Sort();
        output.WriteLine($"capacity={cap} selected={tuner.Rows} median ratio={ratios[ratios.Count / 2]:F3} greedy={matches}/{trials} max delta={maxDelta:F4}");
        engine.Release(seq);
        Assert.Equal(trials, matches);
        Assert.True(ratios[ratios.Count / 2] <= 1.05, "Tuned median exceeded fixed by over 5%");
    }
}
