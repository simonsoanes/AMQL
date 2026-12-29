using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Cli;
using Amql.Hf;
using Amql.Inference;
using Amql.Vindex3;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// A loop adapter (docs/loop-adapters.md) over the loop-adapter-tiny fixture: the managed runtime held to logits a PyTorch
/// reference wrote (make_loop_adapter_tiny.py), the device engine held to the managed runtime, and pass counts chosen by
/// sequence on one engine. The device tests skip without CUDA.
/// </summary>
[Collection("gpu")]
public class LoopAdapterTests
{
    private static string Fixture => Path.Combine(AppContext.BaseDirectory, "fixtures", "loop-adapter-tiny");

    private static bool GpuAvailable()
    {
        CudaShim.Reset();
        return CudaShim.Enabled;
    }

    private sealed class Tiny : IDisposable
    {
        private readonly TempDir _dir = new();
        private readonly Vindex3Container _container;
        public readonly string Folder;
        public readonly OperandStore Store;
        public readonly ComponentOpPlan Plan;
        public readonly LoopAdapter Adapter;
        public readonly int[] Ids;

        public Tiny()
        {
            Folder = Path.Combine(_dir.Path, "c");
            ModelToContainer.Encode(Path.Combine(Fixture, "model"), Folder, "loop-tiny", new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
            // Through the folder a container keeps it in, as a server reads it.
            string at = Path.Combine(LoopAdapter.FolderOf(Folder), "loop");
            LoopedCheckpointImport.Read(Path.Combine(Fixture, "ckpt.safetensors")).Save(at);
            Adapter = LoopAdapter.Load(Assert.Single(LoopAdapter.AttachedTo(Folder)));
            _container = Vindex3Container.Open(Folder);
            Store = _container.CreateOperandStore();
            Plan = Planner.Plan(_container, "target", Store);
            Ids = Golden(1).Ids;
        }

        public GpuEngine Engine(bool loop = true)
        {
            var session = new DecodeSession(Plan, Store) { ExactGpuPrefill = true };
            var engine = session.DeviceEngine();
            Assert.True(engine is not null, session.GpuRefusal);
            _sessions.Add(session);
            if (loop)
            {
                engine!.UseLoop(Adapter);
            }
            return engine!;
        }

        private readonly List<DecodeSession> _sessions = [];

        public int[] Prompt(int length) => Enumerable.Range(0, length).Select(i => Ids[(i * 3 + i / Ids.Length) % Ids.Length]).ToArray();

        public void Dispose()
        {
            _sessions.ForEach(s => s.Dispose());
            Store.Dispose();
            _container.Dispose();
            _dir.Dispose();
        }
    }

    private static (int[] Ids, float[][] Logits) Golden(int passes)
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(Fixture, "golden.json")));
        return (doc.RootElement.GetProperty("ids").EnumerateArray().Select(e => e.GetInt32()).ToArray(),
            doc.RootElement.GetProperty("logits").GetProperty(passes.ToString()).EnumerateArray()
                .Select(r => r.EnumerateArray().Select(v => v.GetSingle()).ToArray()).ToArray());
    }

    private static double Worst(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        Assert.Equal(b.Length, a.Length);
        double worst = 0;
        for (int i = 0; i < a.Length; i++)
        {
            worst = Math.Max(worst, Math.Abs(a[i] - b[i]));
        }
        return worst;
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(5)]   // past the trained count: the last trained slots
    public void Managed_Runtime_Matches_The_Reference(int passes)
    {
        using var tiny = new Tiny();
        var plan = tiny.Adapter.Unroll(tiny.Plan, passes);
        Assert.Equal(6 + 3 * (passes - 1), plan.Layers.Count);
        var golden = Golden(passes);
        var runtime = new GenericRuntime(plan, tiny.Store);
        var hidden = runtime.Embed(golden.Ids);
        var positions = Enumerable.Range(0, golden.Ids.Length).ToArray();
        for (int l = 0; l < plan.Layers.Count; l++)
        {
            hidden = runtime.RunLayerInternal(hidden, l, positions, positions, appendKv: true);
        }
        var logits = runtime.FinalNormAndHead(hidden);
        for (int t = 0; t < golden.Ids.Length; t++)
        {
            Assert.True(Worst(logits.Row(t), golden.Logits[t]) < 2e-3, $"row {t}: {Worst(logits.Row(t), golden.Logits[t])}");
        }
    }

    [Theory]
    [InlineData(2)]
    [InlineData(5)]
    public void Managed_Prompt_Then_Steps_Equals_The_Prompt(int passes)
    {
        using var tiny = new Tiny();
        var golden = Golden(passes);
        using var session = new DecodeSession(tiny.Adapter.Unroll(tiny.Plan, passes), tiny.Store) { AllowGpuEngine = false };
        Assert.True(Worst(session.Prefill(golden.Ids[..7]).FirstRow(), golden.Logits[6]) < 2e-3);
        for (int t = 7; t < golden.Ids.Length; t++)
        {
            Assert.True(Worst(session.Step(golden.Ids[t]).FirstRow(), golden.Logits[t]) < 2e-3);
        }
    }

    [Fact]
    public void One_Pass_Is_The_Plan_Itself_And_Limits_Are_Refused_By_Name()
    {
        using var tiny = new Tiny();
        Assert.Same(tiny.Plan, tiny.Adapter.Unroll(tiny.Plan, 1));
        Assert.Contains("at most 16", Assert.Throws<UnsupportedOperatorException>(() => tiny.Adapter.Unroll(tiny.Plan, 17)).Message);
        Assert.Contains("0 passes", Assert.Throws<UnsupportedOperatorException>(() => tiny.Adapter.Unroll(tiny.Plan, 0)).Message);
        Assert.Contains("takes the adapter itself", GpuEngine.Unsupported(tiny.Adapter.Unroll(tiny.Plan, 2)));
        Assert.Equal((0, 1), tiny.Adapter.SlotsFor(1, 3));
        Assert.Equal((1, 0), tiny.Adapter.SlotsFor(2, 3));
        Assert.Equal((1, 1), tiny.Adapter.SlotsFor(3, 16));   // clamped to the trained slots
    }

    [Theory]
    [InlineData("s_hat_mode", "\"mul_ref_rms\"")]
    [InlineData("mixer_source", "\"layer_tap\"")]
    [InlineData("delta_rms_match", "false")]
    [InlineData("loop_cd_omega", "0.15")]
    [InlineData("coda_lora_rank", "16")]
    public void Import_Refuses_What_The_Adapter_Does_Not_Have(string key, string value)
    {
        using var dir = new TempDir();
        string file = Path.Combine(dir.Path, "ckpt.safetensors");
        File.Copy(Path.Combine(Fixture, "ckpt.safetensors"), file);
        var json = JsonNode.Parse(File.ReadAllText(Path.Combine(Fixture, "ckpt.json")))!;
        json["loop_config"]![key] = JsonNode.Parse(value);
        File.WriteAllText(Path.ChangeExtension(file, ".json"), json.ToJsonString());
        Assert.Contains(key, Assert.ThrowsAny<Exception>(() => LoopedCheckpointImport.Read(file)).Message);
    }

    /// <summary>What a sequence says for a prompt in two parts, steps, a verify of which part is kept, and a rewind:
    /// every row's logits.</summary>
    private static List<float[]> Script(GpuEngine engine, GpuSequence seq, int[] ids, int prompt)
    {
        var rows = new List<float[]>();
        engine.Prefill(seq, ids.AsSpan(0, prompt / 2));
        rows.Add(engine.Prefill(seq, ids.AsSpan(prompt / 2, prompt - prompt / 2)));
        engine.Mark(seq);
        void Steps(int from, int count)
        {
            for (int t = from; t < from + count; t++)
            {
                rows.Add(engine.Step(new[] { seq }, new[] { ids[t] })[0]);
            }
        }
        Steps(prompt, 3);
        engine.Verify(seq, [ids[prompt + 3], ids[prompt + 4], 9, 9]);   // two right rows, two drafts that are not kept
        rows.Add(engine.HostLogits(0).ToArray());
        rows.Add(engine.HostLogits(1).ToArray());
        engine.Accept(seq, 2);
        Steps(prompt + 5, 2);
        engine.Rewind(seq);
        Steps(prompt, 2);
        return rows;
    }

    private static List<float[]> Managed(Tiny tiny, int[] ids, int prompt, int passes)
    {
        using var cpu = new DecodeSession(tiny.Adapter.Unroll(tiny.Plan, passes), tiny.Store) { AllowGpuEngine = false };
        var rows = new List<float[]> { cpu.Prefill(ids[..prompt]).FirstRow().ToArray() };
        for (int t = prompt; t < prompt + 7; t++)
        {
            rows.Add(cpu.Step(ids[t]).FirstRow().ToArray());
        }
        return [.. rows, rows[1], rows[2]];   // after the rewind
    }

    [Theory]
    [InlineData(1, 12, 0)]
    [InlineData(2, 12, 0)]
    [InlineData(3, 12, 0)]
    [InlineData(5, 12, 7)]    // (from the prompt's start, its 19th row stands at a tie: a nudge of 5e-4 to the reference moves it by 0.14)
    [InlineData(3, 700, 0)]   // longer than a slice of the low-rank reads
    public void Engine_Matches_The_Managed_Runtime(int passes, int prompt, int from)
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var tiny = new Tiny();
        var ids = tiny.Prompt(from + prompt + 8)[from..];
        var engine = tiny.Engine();
        var mine = Script(engine, engine.NewSequence(passes), ids, prompt);
        var managed = Managed(tiny, ids, prompt, passes);
        Assert.Equal(managed.Count, mine.Count);
        for (int r = 0; r < mine.Count; r++)
        {
            Assert.True(Worst(mine[r], managed[r]) < 0.02, $"row {r}: {Worst(mine[r], managed[r])}");
        }
    }

    [Fact]
    public void Passes_Are_Chosen_By_Sequence_On_One_Engine()
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var tiny = new Tiny();
        const int Prompt = 40;
        var ids = tiny.Prompt(Prompt + 8);
        List<float[]> Fresh(int passes)
        {
            var engine = tiny.Engine(loop: passes > 1);
            var rows = Script(engine, engine.NewSequence(passes), ids, Prompt);
            return rows;
        }
        var expected = new[] { 1, 2, 3, 5 }.ToDictionary(p => p, Fresh);
        Assert.NotEqual(expected[2][0], expected[3][0]);
        var one = tiny.Engine();
        foreach (int passes in new[] { 1, 3, 1, 2, 5, 1, 3 })
        {
            var seq = one.NewSequence(passes);
            Assert.Equal(6 + 3 * (passes - 1), seq.Slots);
            var rows = Script(one, seq, ids, Prompt);
            one.Release(seq);
            for (int r = 0; r < rows.Count; r++)
            {
                Assert.Equal(expected[passes][r], rows[r]);   // bit for bit
            }
        }
    }

    [Fact]
    public void Sequences_Of_Different_Passes_Share_Prompts_Steps_And_Verifies()
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var tiny = new Tiny();
        var engine = tiny.Engine();
        int[] passes = [1, 3, 2, 1, 5];
        var ids = passes.Select((_, i) => tiny.Prompt(60).Skip(i * 2).Take(30 + i).ToArray()).ToArray();
        int[] length = ids.Select(i => i.Length - 8).ToArray();

        // Alone, one after another.
        var alone = passes.Select((p, i) =>
        {
            var seq = engine.NewSequence(p);
            var rows = new List<float[]> { engine.Prefill(seq, ids[i].AsSpan(0, length[i])) };
            for (int t = 0; t < 5; t++)
            {
                rows.Add(engine.Step(new[] { seq }, new[] { ids[i][length[i] + t] })[0]);
            }
            engine.Release(seq);
            return rows;
        }).ToArray();

        var seqs = passes.Select(p => engine.NewSequence(p)).ToArray();
        var prompts = engine.PrefillMany(seqs, ids.Select((x, i) => x[..length[i]]).ToArray());
        Assert.True(engine.SharedPrefillPasses > 0);
        for (int i = 0; i < passes.Length; i++)
        {
            Assert.True(Worst(prompts[i], alone[i][0]) < 0.02, $"prompt {i}: {Worst(prompts[i], alone[i][0])}");
        }
        for (int t = 0; t < 2; t++)
        {
            var step = engine.Step(seqs, ids.Select((x, i) => x[length[i] + t]).ToArray());
            for (int i = 0; i < passes.Length; i++)
            {
                Assert.True(Worst(step[i], alone[i][1 + t]) < 0.02, $"step {t}, {i}: {Worst(step[i], alone[i][1 + t])}");
            }
        }
        // A verify of a different number of rows each; the caller's order throughout.
        int[] rows = [3, 1, 2, 1, 1];
        engine.VerifyMany(seqs, ids.Select((x, i) => x.AsSpan(length[i] + 2, rows[i]).ToArray()).ToArray());
        for (int i = 0, row = 0; i < passes.Length; i++)
        {
            for (int r = 0; r < rows[i]; r++, row++)
            {
                Assert.True(Worst(engine.HostLogits(row), alone[i][3 + r]) < 0.02, $"verify {i} row {r}");
            }
        }
        // The first row kept of each; then a step beside each other again.
        foreach (var seq in seqs)
        {
            engine.Accept(seq, 1);
        }
        var after = engine.Step(seqs, ids.Select((x, i) => x[length[i] + 3]).ToArray());
        for (int i = 0; i < passes.Length; i++)
        {
            Assert.True(Worst(after[i], alone[i][4]) < 0.02, $"after {i}: {Worst(after[i], alone[i][4])}");
        }
    }

    [Fact]
    public void A_Fork_And_A_Saved_Mark_Keep_Their_Passes()
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var tiny = new Tiny();
        var engine = tiny.Engine();
        var ids = tiny.Prompt(30);
        var seq = engine.NewSequence(3);
        engine.Prefill(seq, ids.AsSpan(0, 24));
        engine.Mark(seq);
        using var saved = new MemoryStream();
        engine.SaveMark(seq, saved);
        var fork = engine.Fork(seq);
        var expected = engine.Step(new[] { seq }, new[] { ids[24] })[0];
        Assert.Equal(3, fork.Passes);
        Assert.Equal(expected, engine.Step(new[] { fork }, new[] { ids[24] })[0]);
        saved.Position = 0;
        var restored = engine.RestoreMark(saved);
        Assert.Equal(3, restored.Passes);
        engine.Rewind(restored);
        Assert.Equal(expected, engine.Step(new[] { restored }, new[] { ids[24] })[0]);
        Assert.Throws<InvalidOperationException>(() => engine.Fork(seq, into: engine.NewSequence(2)));
    }

    [Fact]
    public void The_Engine_Refuses_By_Name()
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var tiny = new Tiny();
        var engine = tiny.Engine(loop: false);
        Assert.Contains("no loop adapter is loaded", Assert.Throws<UnsupportedOperatorException>(() => engine.NewSequence(2)).Message);
        engine.UseLoop(tiny.Adapter);
        Assert.Contains("at most 16", Assert.Throws<UnsupportedOperatorException>(() => engine.NewSequence(17)).Message);
        Assert.Contains("has the loop adapter", Assert.Throws<UnsupportedOperatorException>(() => engine.UseLoop(tiny.Adapter)).Message);
        engine.Release(engine.NewSequence(16));
    }
}
