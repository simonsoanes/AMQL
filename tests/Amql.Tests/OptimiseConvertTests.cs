using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Cli;
using Amql.Merge;
using Amql.Vindex3;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>The optimiser's convert axis: how many layers convert is searched like any other cut, the trained mixers
/// travel with the report, and replay rebuilds the selected conversion exactly.</summary>
public class OptimiseConvertTests
{
    private readonly ITestOutputHelper _output;

    public OptimiseConvertTests(ITestOutputHelper output) => _output = output;

    private static List<AttentionLayerPolicy> Rows(int layers) =>
        SyntheticModel.BuildSpec(new Dims(Layers: layers)).SystemGraph.Components.First(c => c.Role == ComponentRole.PrimaryText).Attention!;

    [Fact]
    public void Search_converts_the_most_layers_the_judge_accepts_in_ranked_order()
    {
        var rows = Rows(6);
        var ranking = new[] { 3, 1, 4, 2 };
        var offered = new List<int[]>();
        var history = new List<Trial>();
        var suite = new OptimisationSuite([new("one")], MinLayers: 6, Convert: new ConvertSettings(Calibration: "unused"));
        var best = Optimiser.Search(suite, rows,
            (p, _) => [p.Convert is { Length: > 2 } ? "changed" : "same"],
            (_, _, _) => false, history.Add, null,
            candidates =>
            {
                offered.Add(candidates.ToArray());
                return ranking.Where(candidates.Contains).ToArray();
            });
        // Every softmax layer is offered (the converter applies its own protection), once.
        Assert.Equal([0, 1, 2, 3, 4, 5], Assert.Single(offered));
        // 4 converted fails, then 2 passes, then 3 fails: the two easiest layers, in stack order.
        Assert.Equal(new[] { 4, 2, 3 }, history.Where(t => t.Stage == "convert").Select(t => t.Plan.Convert!.Length));
        Assert.Equal(new[] { 1, 3 }, best.Plan.Convert);
        // The fine stage keeps the conversion.
        Assert.All(history.Where(t => t.Stage == "fine"), t => Assert.Equal(new[] { 1, 3 }, t.Plan.Convert));
    }

    [Fact]
    public void Search_offers_no_mixer_donor_and_ranks_nothing_without_budget()
    {
        // Layer 0 is linear; the mixer stage gives it softmax layer 1's mixer, so neither may convert.
        var rows = SyntheticModel.BuildSpec(new Dims(Layers: 4, LinearLayer0: true)).SystemGraph.Components
            .First(c => c.Role == ComponentRole.PrimaryText).Attention!;
        var offered = new List<int[]>();
        var history = new List<Trial>();
        var suite = new OptimisationSuite([new("one")], MinLayers: 4, Mixer: LayerOperators.Softmax,
            Convert: new ConvertSettings(Calibration: "unused"));
        var best = Optimiser.Search(suite, rows, (_, _) => ["same"], (_, _, _) => false, history.Add, null, candidates =>
        {
            offered.Add(candidates.ToArray());
            return [];
        });
        Assert.Equal(1, best.Plan.Mixers[0]);
        Assert.Equal([2, 3], Assert.Single(offered));

        // The depth stage spends the only trial: the conversion ranking (which trains every candidate) never runs.
        offered.Clear();
        Optimiser.Search(new OptimisationSuite([new("one")], MinLayers: 3, MaxTrials: 1, Convert: new ConvertSettings(Calibration: "unused")),
            Rows(4), (_, _) => ["same"], (_, _, _) => false, _ => { }, null, candidates =>
            {
                offered.Add(candidates.ToArray());
                return [];
            });
        Assert.Empty(offered);
    }

    [Fact]
    public void Convert_off_writes_no_new_keys()
    {
        var plan = Optimiser.Empty with { Drop = [3] };
        var trial = new Trial("depth", plan, 0, true, 1, null, ["a"], 5, new TrialMetrics(100, 2.5));
        var suite = new OptimisationSuite([new("p")]);
        var web = new JsonSerializerOptions(JsonSerializerDefaults.Web);
        string text = JsonSerializer.Serialize(new { suite, trial }, web);
        Assert.DoesNotContain("convert", text, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("kvBytes", text, StringComparison.Ordinal);
        Assert.Equal("""{"drop":[3],"mixers":{},"windows":{}}""", JsonSerializer.Serialize(plan, web));
        Assert.Equal("""{"stackBytes":100,"tokensPerSecond":2.5}""", JsonSerializer.Serialize(trial.Metrics, web));
    }

    [Fact]
    public void Optimise_converts_reports_and_replays_exactly()
    {
        using var dir = new TempDir();
        string source = MixerConversionTests.Encode(dir, "llama");
        string calibration = Path.Combine(dir.Path, "calibration.txt");
        File.WriteAllText(calibration, string.Concat(Enumerable.Repeat(MixerConversionTests.Calibration, 6)));
        string suite = Path.Combine(dir.Path, "suite.json");
        File.WriteAllText(suite, JsonSerializer.Serialize(new
        {
            cases = new[] { "the quick brown", "a stitch in", "all that", "when in", "two heads are", "better late", "the pen is", "actions speak" }
                .Select(p => new { prompt = p, rejectLoops = false }).ToArray(),
            steps = 1,
            margin = 0.9,
            minLayers = 4,
            goal = "memory",
            convert = new { calibration = "calibration.txt", stepsPerLayer = 20, tokens = 1024, seqLen = 32, protectFirst = 1, protectLast = 1,
                allowManagedOnly = true, scratch = Path.Combine(dir.Path, "scratch") },
        }));
        Directory.CreateDirectory(Path.Combine(dir.Path, "scratch"));
        string report = Path.Combine(dir.Path, "report.json");
        string output = Path.Combine(dir.Path, "compact");
        var hashes = Directory.GetFiles(source, "*", SearchOption.AllDirectories)
            .ToDictionary(f => f, f => System.Security.Cryptography.SHA256.HashData(File.ReadAllBytes(f)));
        Assert.Equal(0, Optimiser.Run([source, "--suite", suite, "--report", report]));

        var root = JsonNode.Parse(File.ReadAllText(report))!;
        _output.WriteLine(root["conversion"]!.ToJsonString());
        var best = root["best"]!;
        var conversion = root["conversion"]!;
        var selected = conversion["selected"]!.AsArray().Select(n => n!.GetValue<int>()).ToArray();
        Assert.Equal(best["plan"]!["convert"]!.AsArray().Select(n => n!.GetValue<int>()), selected);
        // Layers 0 and 3 are protected; 1 and 2 are trained and ranked.
        Assert.Equal(new[] { 1, 2 }, conversion["layers"]!.AsArray().Select(n => n!["layer"]!.GetValue<int>()));
        Assert.Equal(2, conversion["ranking"]!.AsArray().Count);
        Assert.All(conversion["layers"]!.AsArray(), l => Assert.True(l!["finalRelative"]!.GetValue<double>() < l["initialRelative"]!.GetValue<double>()));
        Assert.NotEmpty(selected);
        Assert.True(conversion["kvBytesPerSequenceAfter"]!.GetValue<long>() < conversion["kvBytesPerSequenceBefore"]!.GetValue<long>());
        Assert.True(File.Exists(Path.Combine(dir.Path, conversion["weights"]!.GetValue<string>())));
        // The scratch containers are gone once the search ends.
        Assert.Empty(Directory.EnumerateFileSystemEntries(Path.Combine(dir.Path, "scratch")));
        // No drops or windows here: the KV after conversion is the KV before less what the converted layers held.
        long saved = conversion["layers"]!.AsArray().Where(l => selected.Contains(l!["layer"]!.GetValue<int>()))
            .Sum(l => l!["kvBytesSaved"]!.GetValue<long>());
        Assert.Equal(conversion["kvBytesPerSequenceBefore"]!.GetValue<long>() - saved, conversion["kvBytesPerSequenceAfter"]!.GetValue<long>());

        // Replaying writes a report that carries its own copy of the weights, so it replays in turn.
        string report2 = Path.Combine(dir.Path, "report2.json");
        Assert.Equal(0, Optimiser.Run([source, "--from-report", report, "--out", output, "--report", report2]));
        var second = JsonNode.Parse(File.ReadAllText(report2))!["conversion"]!;
        Assert.Equal("report2.mixers.safetensors", second["weights"]!.GetValue<string>());
        Assert.Equal(conversion["weightsSha256"]!.GetValue<string>(), second["weightsSha256"]!.GetValue<string>());
        Assert.Equal(0, Optimiser.Run([source, "--from-report", report2, "--out", Path.Combine(dir.Path, "compact2")]));
        using (var compact = Vindex3Container.Open(output))
        {
            Assert.True(compact.VerifyIntegrity().Ok);
            var rows = compact.Graph!.Components.First(c => c.Role == ComponentRole.PrimaryText).Attention!;
            foreach (int l in selected) Assert.Equal(LayerOperators.LinearAttention, rows[l].Operator);
            Assert.Equal(selected, compact.Index.Extra!["convert"].GetProperty("layers").EnumerateArray().Select(e => e.GetInt32()));
        }
        foreach (var f in Directory.GetFiles(output, "*", SearchOption.AllDirectories))
            Assert.Equal(File.ReadAllBytes(f), File.ReadAllBytes(Path.Combine(dir.Path, "compact2", Path.GetRelativePath(output, f))));

        // A missing weights file is a clear refusal.
        File.Delete(Path.Combine(dir.Path, "report2.mixers.safetensors"));
        Assert.Contains("missing", Cli(() =>
            Optimiser.Run([source, "--from-report", report2, "--out", Path.Combine(dir.Path, "compact3")])).Message);
        foreach (var (file, hash) in hashes)
            Assert.Equal(hash, System.Security.Cryptography.SHA256.HashData(File.ReadAllBytes(file)));

        // A tampered weights file is refused.
        File.AppendAllText(Path.Combine(dir.Path, conversion["weights"]!.GetValue<string>()), " ");
        Assert.ThrowsAny<Exception>(() => Optimiser.Run([source, "--from-report", report, "--out", Path.Combine(dir.Path, "again")]));
    }

    [Fact]
    public void Convert_is_refused_without_calibration_and_with_a_width_cut()
    {
        using var dir = new TempDir();
        string source = MixerConversionTests.Encode(dir, "llama");
        string suite = Path.Combine(dir.Path, "suite.json");
        File.WriteAllText(suite, """{"cases":[{"prompt":"ab"}],"steps":1,"convert":{}}""");
        var e = Assert.ThrowsAny<Exception>(() => Optimiser.Run([source, "--suite", suite]));
        Assert.Contains("calibration", e.Message);
        string calibration = Path.Combine(dir.Path, "c.txt");
        File.WriteAllText(calibration, MixerConversionTests.Calibration);
        e = Assert.ThrowsAny<Exception>(() => Optimiser.Run([source, "--suite", suite, "--convert", calibration, "--width-percent", "10"]));
        Assert.Contains("width", e.Message);
        e = Assert.ThrowsAny<Exception>(() => Optimiser.Run([source, "--suite", suite, "--convert-steps", "3"]));
        Assert.Contains("--convert", e.Message);

        // Head dim 16 converts into a layout the GPU engine cannot run: refused unless asked for, leaving no scratch.
        string scratch = Path.Combine(dir.Path, "scratch");
        Directory.CreateDirectory(scratch);
        string output = Path.Combine(dir.Path, "out");
        e = Cli(() => Optimiser.ConvertMixer([source, "--layers", "1", "--calibration", calibration,
            "--out", output, "--scratch", scratch]));
        Assert.Contains("GPU engine cannot run", e.Message);
        Assert.Empty(Directory.EnumerateFileSystemEntries(scratch));
        Assert.False(Path.Exists(output));

        // --out inside the source, and an existing --weights file without --force.
        e = Cli(() => Optimiser.ConvertMixer([source, "--layers", "1", "--calibration", calibration,
            "--out", Path.Combine(source, "converted"), "--allow-cpu-only"]));
        Assert.Contains("outside the source", e.Message);
        string weights = Path.Combine(dir.Path, "w.safetensors");
        File.WriteAllText(weights, "keep");
        e = Cli(() => Optimiser.ConvertMixer([source, "--layers", "1", "--calibration", calibration,
            "--out", output, "--weights", weights, "--allow-cpu-only"]));
        Assert.Contains("--force", e.Message);
        Assert.Equal("keep", File.ReadAllText(weights));

        // A quantised stack (FP8 projections with scale companions) is refused.
        string quantised = MixerConversionTests.Encode(dir, "qwen4_exp-nvfp4-tiny", "quantised");
        e = Cli(() => Optimiser.ConvertMixer([quantised, "--layers", "2", "--calibration", calibration,
            "--out", Path.Combine(dir.Path, "q-out"), "--allow-cpu-only", "--scratch", scratch]));
        Assert.Contains("quantised", e.Message);
        Assert.Empty(Directory.EnumerateFileSystemEntries(scratch));
    }

    /// <summary>The CLI's own refusal (a CliException, not a crash).</summary>
    private static Exception Cli(Func<int> run)
    {
        var e = Assert.ThrowsAny<Exception>(() => run());
        Assert.Equal("CliException", e.GetType().Name);
        return e;
    }

    /// <summary>Teacher-forced agreement with the original on held-out text: the fraction of positions whose top token
    /// matches, and the mean KL(original ‖ converted) of the next-token distributions.</summary>
    private static (double Agreement, double Kl) Fidelity(string original, string converted, int[] ids)
    {
        var p = ArchZooTests.RunPrefill(original, ids);
        var q = ArchZooTests.RunPrefill(converted, ids);
        int agree = 0;
        double kl = 0;
        for (int t = 0; t < ids.Length; t++)
        {
            double[] Soft(float[] l) { double m = l.Max(); var e = l.Select(v => Math.Exp(v - m)).ToArray(); double z = e.Sum(); return e.Select(v => v / z).ToArray(); }
            var a = Soft(p[t]);
            var b = Soft(q[t]);
            if (Array.IndexOf(p[t], p[t].Max()) == Array.IndexOf(q[t], q[t].Max())) agree++;
            for (int i = 0; i < a.Length; i++) if (a[i] > 0) kl += a[i] * Math.Log(a[i] / Math.Max(b[i], 1e-30));
        }
        return (agree / (double)ids.Length, kl / ids.Length);
    }

    /// <summary>convert-mixer on the tiny llama: the conversion initialised from attention, after attention transfer,
    /// and after end-to-end distillation, each measured against the original on held-out text.</summary>
    [Fact]
    public void Convert_mixer_transfer_and_distillation_move_towards_the_original()
    {
        using var dir = new TempDir();
        string source = MixerConversionTests.Encode(dir, "llama");
        string calibration = Path.Combine(dir.Path, "calibration.txt");
        File.WriteAllText(calibration, string.Concat(Enumerable.Repeat(MixerConversionTests.Calibration, 12)));
        var rng = new Random(11);
        int[] heldOut = Enumerable.Range(0, 96).Select(_ => 3 + rng.Next(29)).ToArray();
        (double, double) Run(string name, params string[] extra)
        {
            string output = Path.Combine(dir.Path, name);
            Assert.Equal(0, Optimiser.ConvertMixer([source, "--layers", "1,2", "--calibration", calibration, "--out", output,
                "--tokens", "2048", "--seq-len", "32", "--allow-cpu-only", .. extra]));
            MixerConversionTests.WriteCharTokenizer(output);
            var f = Fidelity(source, output, heldOut);
            _output.WriteLine($"{name}: top-1 agreement {f.Item1:P1}, KL {f.Item2:F4}");
            return f;
        }
        var init = Run("init", "--steps", "0");
        var transfer = Run("transfer", "--steps", "200", "--lr", "3e-3");
        var distilled = Run("distilled", "--steps", "200", "--lr", "3e-3", "--distill", "40", "--distill-lr", "1e-3");
        Assert.True(transfer.Item2 < init.Item2, $"transfer KL {transfer.Item2} vs init {init.Item2}");
        // Distillation trains on the converted model's own samples; on held-out text, teacher-forced, it must still
        // bring the next-token distributions closer to the original's than transfer alone.
        Assert.True(distilled.Item2 < transfer.Item2, $"distilled KL {distilled.Item2} vs transfer {transfer.Item2}");
    }
}
