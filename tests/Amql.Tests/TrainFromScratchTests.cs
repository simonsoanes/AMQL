using System.Reflection;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json.Nodes;
using Amql.Hf;
using Amql.Inference;
using Amql.Merge;
using Amql.Train;
using Amql.Vindex3;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// <c>train --new</c> (docs/training.md, "From scratch"): the created weights' scheme per tensor kind and
/// their statistics, creation as a function of the seed (directly, and through the whole command against
/// the weights the in-place bake kept), the spec's reading and refusals, the from-scratch defaults, one
/// command from a spec and a small text to a trained, served container on the CPU whose loss is clearly
/// below the uniform baseline, a resume that does not re-create, and a pause and resume bit-identical to
/// an unbroken run.
/// </summary>
public class TrainFromScratchTests
{
    private readonly ITestOutputHelper _output;

    public TrainFromScratchTests(ITestOutputHelper output) => _output = output;

    // ── fixtures ──────────────────────────────────────────────────────────

    /// <summary>A small spec, the one the whole-command tests create from: 4 layers × 64 hidden.</summary>
    private static JsonObject SpecJson(string name = "tiny") => new()
    {
        ["name"] = name,
        ["hidden"] = 64,
        ["layers"] = 4,
        ["heads"] = 4,
        ["kv-heads"] = 2,
        ["head-dim"] = 16,
        ["intermediate"] = 96,
        ["context"] = 128,
    };

    private static ModelSpec SpecOf(JsonObject spec) => new(
        ModelName: (string)spec["name"]!,
        Family: (string?)spec["family"] ?? "qwen3_5",
        HiddenSize: (int)spec["hidden"]!,
        NumLayers: (int)spec["layers"]!,
        NumQHeads: (int)spec["heads"]!,
        NumKvHeads: (int)spec["kv-heads"]!,
        HeadDim: (int)spec["head-dim"]!,
        IntermediateSize: (int)spec["intermediate"]!,
        VocabSize: (int)spec["vocab"]!,
        ContextLength: (int)spec["context"]!,
        NormEps: (double)(spec["norm-eps"] ?? 1e-5)!,
        TieEmbeddings: !(bool)(spec["untied"] ?? false)!,
        LayerTypes: spec["layer-types"] is JsonArray types
            ? types.Select(t => (string)t!).ToList()
            : Enumerable.Repeat("full_attention", (int)spec["layers"]!).ToList());

    private static string WriteSpec(string dir, JsonObject fields, string name = "spec.json")
    {
        string path = Path.Combine(dir, name);
        File.WriteAllText(path, fields.ToJsonString(new System.Text.Json.JsonSerializerOptions { WriteIndented = true }));
        return path;
    }

    /// <summary>The small text the from-scratch runs train on: 37 plain sentences, written twice (3.3 KB).</summary>
    private static string WriteText(string dir)
    {
        string[] lines =
        [
            "The little boat sailed across the quiet lake.",
            "The sun rose over the hills and the valley woke.",
            "A small bird sang in the tall tree by the water.",
            "The farmer walked to the field with his old dog.",
            "Rain fell on the roof and the windows all night.",
            "The children ran down the hill to the river.",
            "A grey cat sat on the warm stone wall.",
            "The baker made bread before the town was awake.",
            "Wind moved the wheat like a slow green sea.",
            "The old bridge crossed the river near the mill.",
            "Stars came out one by one over the village.",
            "The train whistled far away in the dark.",
            "Fish rose in the pond when the flies came out.",
            "The garden gate opened with a small rusty sound.",
            "Snow covered the road and the roofs in the morning.",
            "A lantern burned in the window of the cottage.",
            "The shepherd called his sheep home at dusk.",
            "Boats came back to the harbour with the tide.",
            "The bell of the church rang three slow times.",
            "Leaves fell from the trees and covered the path.",
            "The well was cold and deep and very old.",
            "Smoke rose from the chimney into the clear sky.",
            "The mill turned slowly in the light wind.",
            "A fox crossed the field behind the barn.",
            "The shop on the corner sold tea and bread.",
            "Morning light came through the kitchen window.",
            "The river ran fast after the long rain.",
            "Boys played football on the green until dark.",
            "A boat with a white sail came round the point.",
            "The clock on the wall ticked through the quiet hours.",
            "Geese flew south over the cold autumn fields.",
            "The path led up the hill between two hedges.",
            "Fires burned low and the night grew very still.",
            "The postman came early with two letters and a card.",
            "Waves broke white on the rocks below the tower.",
            "The moon lit the water all the way to the shore.",
        ];
        string text = string.Join('\n', lines.Concat(lines)) + '\n';
        string path = Path.Combine(dir, "text.txt");
        File.WriteAllText(path, text);
        return path;
    }

    // ── the CLI, in this process ─────────────────────────────────────────

    private static readonly Type ProgramType = typeof(Amql.Cli.CliHelp).Assembly.GetType("Amql.Cli.Program")!;

    private static object Invoke(string method, params object?[] args)
    {
        var m = ProgramType.GetMethod(method, BindingFlags.NonPublic | BindingFlags.Static | BindingFlags.Public)!;
        try
        {
            return m.Invoke(null, args)!;
        }
        catch (TargetInvocationException e) when (e.InnerException is not null)
        {
            throw e.InnerException;
        }
    }

    /// <summary><c>amql-cli train</c> run here (the trainer's console output flows to the test's).</summary>
    private static int RunCli(params string[] args) => (int)Invoke("TrainRun", new object?[] { args });

    private static (string ContainerDir, JsonObject Created) CreateNew(string specPath, string outDir, params string[] args) =>
        ((string, JsonObject))Invoke("TrainNewModel", args, specPath, outDir);

    private static (ModelSpec Spec, int? Vocab, string? Tokenizer, JsonObject Normalised) ParseSpec(string path)
    {
        var result = (ITuple)Invoke("ParseNewSpec", path);
        return ((ModelSpec)result[0]!, (int?)result[1], (string?)result[2], (JsonObject)result[3]!);
    }

    private static TrainOptions FromCli(TrainOptions? saved, params string[] args)
    {
        string[] trainArgs = ["container", .. args];
        return (TrainOptions)Invoke("TrainOptionsFrom", trainArgs, saved);
    }

    private static string Refused(Action call)
    {
        var e = Assert.ThrowsAny<Exception>(call);
        Assert.Equal("CliException", e.GetType().Name);
        return e.Message;
    }

    private static List<(int Step, double Loss)> LogSteps(string run)
    {
        var steps = new List<(int, double)>();
        foreach (string line in File.ReadLines(Path.Combine(run, "train.log.jsonl")))
        {
            if (line.Trim().Length == 0)
            {
                continue;
            }
            var e = JsonNode.Parse(line)!;
            if ((string?)e["kind"] == "step")
            {
                steps.Add(((int)e["step"]!, (double)e["loss"]!));
            }
        }
        return steps;
    }

    private static Dictionary<string, float[]> Weights(string container)
    {
        using var c = Vindex3Container.Open(container);
        using var store = c.CreateOperandStore();
        var plan = Planner.Plan(c, "target", store);
        using var model = new TrainableModel(plan, store, new CpuBackend(2), new TrainSelection(), 64);
        return model.Parameters.All.ToDictionary(p => p.Key, p => p.Value.ToArray());
    }

    // ── the scheme: statistics per kind, and the seed ────────────────────

    /// <summary>Xavier-uniform's variance: U(±√(6/(rows+cols))) has variance 2/(rows+cols)
    /// (Glorot &amp; Bengio 2010), with the residual-output scale on top.</summary>
    private static double XavierVariance(int rows, int cols, double scale = 1.0) => 2.0 / (rows + cols) * scale * scale;

    /// <summary>Sample mean and variance of a tensor's values.</summary>
    private static (double Mean, double Variance) Stats(float[] values)
    {
        double sum = 0, sumSquares = 0;
        foreach (double v in values)
        {
            sum += v;
            sumSquares += v * v;
        }
        double mean = sum / values.Length;
        return (mean, sumSquares / values.Length - mean * mean);
    }

    [Fact]
    public void The_Created_Weights_Are_The_Documented_Scheme()
    {
        using var dir = new TempDir();
        // 8 layers make the residual-output scale (1/sqrt(16)) unmistakable from 1; a wide vocabulary and
        // feed-forward make the statistics tight.
        var fields = SpecJson("scheme");
        fields["layers"] = 8;
        fields["vocab"] = 2048;
        fields["intermediate"] = 192;
        foreach (bool untied in new[] { false, true })
        {
            string c = Path.Combine(dir.Path, untied ? "untied" : "tied");
            fields["untied"] = untied;
            ModelInitializer.Create(SpecOf(fields), c, 99);
            var weights = Weights(c);
            int hidden = 64, qDim = 64, kvDim = 32, intermediate = 192, layers = 8;
            double residual = 1.0 / Math.Sqrt(2.0 * layers);

            // The tensors the architecture has — no bias, no gate beyond the feed-forward's projections.
            var expected = new List<string> { "target.embedding/weight" };
            for (int l = 0; l < layers; l++)
            {
                expected.AddRange(new[]
                {
                    $"target.decoder_stack/{l}.self_attn.q_proj.weight", $"target.decoder_stack/{l}.self_attn.k_proj.weight",
                    $"target.decoder_stack/{l}.self_attn.v_proj.weight", $"target.decoder_stack/{l}.self_attn.o_proj.weight",
                    $"target.decoder_stack/{l}.input_layernorm.weight", $"target.decoder_stack/{l}.post_attention_layernorm.weight",
                    $"target.decoder_stack/{l}.mlp.gate_proj.weight", $"target.decoder_stack/{l}.mlp.up_proj.weight",
                    $"target.decoder_stack/{l}.mlp.down_proj.weight",
                });
            }
            expected.Add("target.final_norm/weight");
            if (untied)
            {
                expected.Add("target.output_head/weight");
            }
            Assert.Equal(expected.OrderBy(k => k), weights.Keys.OrderBy(k => k));

            void Kind(string key, int rows, int cols, double scale)
            {
                var v = weights[key];
                var (mean, variance) = Stats(v);
                double want = XavierVariance(rows, cols, scale);
                // The sample variance of N values concentrates: 15% (the smaller tensors) to 3% (the embedding)
                // is several standard deviations, and the seed is fixed so the test is deterministic anyway.
                Assert.True(Math.Abs(variance - want) / want < (v.Length > 50_000 ? 0.03 : 0.15),
                    $"{key}: variance {variance:G4}, the scheme's {want:G4}");
                Assert.True(Math.Abs(mean) < 5 * Math.Sqrt(want / v.Length), $"{key}: mean {mean:G4} is not 0");
            }

            Kind("target.embedding/weight", 2048, hidden, 1.0);
            for (int l = 0; l < layers; l++)
            {
                Kind($"target.decoder_stack/{l}.self_attn.q_proj.weight", qDim, hidden, 1.0);
                Kind($"target.decoder_stack/{l}.self_attn.k_proj.weight", kvDim, hidden, 1.0);
                Kind($"target.decoder_stack/{l}.self_attn.v_proj.weight", kvDim, hidden, 1.0);
                // The two projections that write back onto the residual, scaled by 1/sqrt(2*layers) (GPT-2 §2.3).
                Kind($"target.decoder_stack/{l}.self_attn.o_proj.weight", hidden, qDim, residual);
                Kind($"target.decoder_stack/{l}.mlp.gate_proj.weight", intermediate, hidden, 1.0);
                Kind($"target.decoder_stack/{l}.mlp.up_proj.weight", intermediate, hidden, 1.0);
                Kind($"target.decoder_stack/{l}.mlp.down_proj.weight", hidden, intermediate, residual);
                // Norms start at the identity.
                Assert.All(weights[$"target.decoder_stack/{l}.input_layernorm.weight"], w => Assert.Equal(1.0f, w));
                Assert.All(weights[$"target.decoder_stack/{l}.post_attention_layernorm.weight"], w => Assert.Equal(1.0f, w));
            }
            Assert.All(weights["target.final_norm/weight"], w => Assert.Equal(1.0f, w));
            if (untied)
            {
                // The head reads the final norm's output, not the residual: unscaled Xavier.
                Kind("target.output_head/weight", 2048, hidden, 1.0);
            }
        }
    }

    [Fact]
    public void Creation_Is_A_Function_Of_The_Seed()
    {
        using var dir = new TempDir();
        var fields = SpecJson("seed");
        fields["vocab"] = 300;
        var spec = SpecOf(fields);
        string[] segments = ["segments/target.embedding.bin", "segments/target.decoder_stack.bin", "segments/target.final_norm.bin"];
        string A = Path.Combine(dir.Path, "a"), B = Path.Combine(dir.Path, "b"), C = Path.Combine(dir.Path, "c");
        ModelInitializer.Create(spec, A, 7);
        ModelInitializer.Create(spec, B, 7);
        ModelInitializer.Create(spec, C, 8);
        foreach (string segment in segments)
        {
            Assert.True(File.ReadAllBytes(Path.Combine(A, segment)).SequenceEqual(File.ReadAllBytes(Path.Combine(B, segment))),
                $"{segment} differs between two creations from seed 7");
        }
        // The random matrices differ (the final norm is 1.0 from any seed, by design).
        foreach (string segment in segments[..^1])
        {
            Assert.False(File.ReadAllBytes(Path.Combine(A, segment)).SequenceEqual(File.ReadAllBytes(Path.Combine(C, segment))),
                $"{segment} is the same from seed 7 and seed 8");
        }
    }

    // ── the spec file ─────────────────────────────────────────────────────

    [Fact]
    public void A_Spec_Is_Read_With_Defaults_And_Normalised()
    {
        using var dir = new TempDir();
        // The empty spec is create-model's defaults.
        var (spec, vocab, tokenizer, normalised) = ParseSpec(WriteSpec(dir.Path, new JsonObject()));
        Assert.Equal(("untitled-model", "qwen3_5", 768, 12, 12, 2, 64, 2048, 0, 2048, 1e-5, true),
            (spec.ModelName, spec.Family, spec.HiddenSize, spec.NumLayers, spec.NumQHeads, spec.NumKvHeads,
             spec.HeadDim, spec.IntermediateSize, spec.VocabSize, spec.ContextLength, spec.NormEps, spec.TieEmbeddings));
        Assert.Equal(Enumerable.Repeat("full_attention", 12).ToList(), spec.LayerTypes);
        Assert.Null(vocab);
        Assert.Null(tokenizer);
        Assert.Equal(12, ((JsonArray)normalised["layer-types"]!).Count);

        // Every member, with layer-types repeated to the layer count and an untied head.
        var fields = SpecJson("read");
        fields["family"] = "qwen3_5";
        fields["vocab"] = 500;
        fields["norm-eps"] = 1e-6;
        fields["untied"] = true;
        fields["layer-types"] = new JsonArray("full_attention", "linear_attention");
        fields["layers"] = 5;
        (spec, vocab, tokenizer, normalised) = ParseSpec(WriteSpec(dir.Path, fields, "full.json"));
        Assert.Equal(new[] { "full_attention", "linear_attention", "full_attention", "linear_attention", "full_attention" }, spec.LayerTypes);
        Assert.Equal(500, vocab);
        Assert.False(spec.TieEmbeddings);
        Assert.Equal(1e-6, spec.NormEps);
        Assert.Null(normalised["vocab"]);    // resolved against the tokenizer when the model is created

        // The spec's tokenizer is kept as written (relative to the spec file; resolved when the model is created).
        Directory.CreateDirectory(Path.Combine(dir.Path, "specs"));
        var tok = SpecJson("tok");
        tok["tokenizer"] = "../tok-dir";
        (spec, _, tokenizer, _) = ParseSpec(WriteSpec(Path.Combine(dir.Path, "specs"), tok));
        Assert.Equal("../tok-dir", tokenizer);
    }

    [Fact]
    public void A_Wrong_Spec_Is_Refused_By_Name()
    {
        using var dir = new TempDir();
        JsonObject Fields(JsonObject change)
        {
            var fields = SpecJson("refused");
            foreach (var (key, value) in change)
            {
                fields[key] = value?.DeepClone();
            }
            return fields;
        }
        Assert.Contains("no such file", Refused(() => ParseSpec(Path.Combine(dir.Path, "absent.json"))));
        Assert.Contains("'widht' is not a member", Refused(() => ParseSpec(WriteSpec(dir.Path, Fields(new JsonObject { ["widht"] = 64 })))));
        Assert.Contains("must be a whole number above 0", Refused(() => ParseSpec(WriteSpec(dir.Path, Fields(new JsonObject { ["hidden"] = "big" })))));
        Assert.Contains("must be a whole number above 0", Refused(() => ParseSpec(WriteSpec(dir.Path, Fields(new JsonObject { ["vocab"] = 0 })))));
        Assert.Contains("must be true or false", Refused(() => ParseSpec(WriteSpec(dir.Path, Fields(new JsonObject { ["untied"] = "yes" })))));
        Assert.Contains("'norm-eps' must be a number between 0 and 1", Refused(() => ParseSpec(WriteSpec(dir.Path, Fields(new JsonObject { ["norm-eps"] = 2 })))));
        Assert.Contains("not one this creates", Refused(() => ParseSpec(WriteSpec(dir.Path, Fields(new JsonObject { ["layer-types"] = "softmax" })))));
        Assert.Contains("3 entries but the model has 2 layers",
            Refused(() => ParseSpec(WriteSpec(dir.Path, Fields(new JsonObject { ["layers"] = 2, ["layer-types"] = new JsonArray("full_attention", "full_attention", "full_attention") })))));
        Assert.Contains("not a JSON object", Refused(() =>
        {
            string path = Path.Combine(dir.Path, "array.json");
            File.WriteAllText(path, "[1, 2]");
            ParseSpec(path);
        }));
    }

    [Fact]
    public void The_Creation_Takes_The_Tokenizer_It_Is_Given_And_Refuses_A_Disagreeing_Vocab()
    {
        using var dir = new TempDir();
        string data = TokenizerRemapTests.Corpus(dir.Path, lines: 200);
        string tokenizer = TokenizerRemapTests.Tokenizer(dir.Path, "tok", [data], 600);
        Assert.True(File.Exists(Path.Combine(tokenizer, "tokenizer.json")));
        int vocab = Amql.Hf.TokenizerBuild.TokenizerDiff.Keys(Path.Combine(tokenizer, "tokenizer.json")).Keys.Max() + 1;

        var fields = SpecJson("given");
        fields["vocab"] = vocab;
        fields["hidden"] = 32;
        fields["layers"] = 2;
        fields["heads"] = 2;
        fields["kv-heads"] = 1;
        fields["head-dim"] = 16;
        fields["intermediate"] = 48;
        fields["tokenizer"] = "../tok";   // relative to the spec file
        Directory.CreateDirectory(Path.Combine(dir.Path, "specs"));
        string specPath = WriteSpec(Path.Combine(dir.Path, "specs"), fields);
        var (container, created) = CreateNew(specPath, Path.Combine(dir.Path, "run1"));
        Assert.True(File.Exists(Path.Combine(container, "tokenizer.json")));
        Assert.Equal(vocab, (int)created["spec"]!["vocab"]!);
        Assert.Equal($"given: {Path.GetFullPath(tokenizer)}", (string)created["tokenizer"]!);

        // A --tokenizer that disagrees with the spec's is refused.
        Assert.Contains("disagree: give one of them",
            Refused(() => CreateNew(specPath, Path.Combine(dir.Path, "run-x"), "--tokenizer", dir.Path)));

        // So is a vocab that disagrees with the tokenizer taken.
        fields["vocab"] = vocab + 1;
        Assert.Contains("disagree",
            Refused(() => CreateNew(WriteSpec(Path.Combine(dir.Path, "specs"), fields, "wrong.json"), Path.Combine(dir.Path, "run2"))));
    }

    [Fact]
    public void A_Model_Once_Created_Is_Used_As_It_Is_Not_Created_Over()
    {
        using var dir = new TempDir();
        string text = WriteText(dir.Path);
        string run = Path.Combine(dir.Path, "run");
        string specPath = WriteSpec(dir.Path, SpecJson());
        var (container, created) = CreateNew(specPath, run, "--data", text);

        // A run that died before its first checkpoint left the model and run.json behind: the same spec and
        // seed use the model as it is, and a different spec is refused.
        File.WriteAllText(Path.Combine(run, "run.json"),
            new JsonObject { ["container"] = container, ["created"] = created.DeepClone() }.ToJsonString());
        var (again, same) = CreateNew(specPath, run, "--data", text);
        Assert.Equal(container, again);
        Assert.True(JsonNode.DeepEquals(created, same));

        var other = SpecJson();
        other["layers"] = 3;
        Assert.Contains("already exists", Refused(() => CreateNew(WriteSpec(dir.Path, other, "other.json"), run, "--data", text)));

        // No run.json recorded: the directory is someone's, not this command's to overwrite.
        string stray = Path.Combine(dir.Path, "stray");
        CreateNew(specPath, stray, "--data", text);
        Assert.Contains("no run of it is recorded", Refused(() => CreateNew(specPath, stray, "--data", text)));
    }

    // ── the from-scratch defaults ─────────────────────────────────────────

    [Fact]
    public void The_Scratch_Defaults_Apply_Only_When_New_And_Respect_The_Command_Line()
    {
        // Fine-tuning's defaults stand without --new.
        var fine = FromCli(null, "--steps", "3");
        Assert.Equal((1e-5, 1e-6, 0.0), (fine.LearningRate, fine.MinLearningRate, fine.WeightDecay));
        Assert.Equal((0.9, 0.95), (fine.Beta1, fine.Beta2));

        // With --new: pretraining's, each overridable.
        var o = FromCli(null, "--new", "spec.json", "--steps", "3");
        Assert.Equal((1e-3, 1e-4, 0.1), (o.LearningRate, o.MinLearningRate, o.WeightDecay));
        Assert.Equal((0.9, 0.95), (o.Beta1, o.Beta2));
        var given = FromCli(null, "--new", "spec.json", "--lr", "3e-4", "--weight-decay", "0", "--min-lr", "1e-6");
        Assert.Equal((3e-4, 1e-6, 0.0), (given.LearningRate, given.MinLearningRate, given.WeightDecay));

        // An optimiser with its own rate still wins; SOAP-Muon's betas do too.
        Assert.Equal(0.1, FromCli(null, "--new", "spec.json", "--optimizer", "sven").LearningRate);
        var soap = FromCli(null, "--new", "spec.json", "--optimizer", "soap-muon");
        Assert.Equal((1e-3, 0.1, 0.95, 0.98), (soap.LearningRate, soap.WeightDecay, soap.Beta1, soap.Beta2));

        // A resumed run keeps what it started with; --new re-given changes nothing.
        var saved = new TrainOptions { LearningRate = 5e-4, MinLearningRate = 5e-5, WeightDecay = 0.02 };
        var resumed = FromCli(saved, "--new", "spec.json");
        Assert.Equal((5e-4, 5e-5, 0.02), (resumed.LearningRate, resumed.MinLearningRate, resumed.WeightDecay));
    }

    // ── one command, and the run it makes ────────────────────────────────

    [Fact]
    public void One_Command_Creates_Tokenizes_Trains_And_Bakes()
    {
        using var dir = new TempDir();
        string text = WriteText(dir.Path);
        string spec = WriteSpec(dir.Path, SpecJson());
        string run = Path.Combine(dir.Path, "run");
        int rc = RunCli("--new", spec, "--data", text, "--out", run, "--steps", "60", "--device", "cpu", "--threads", "2",
            "--batch", "4", "--seq-len", "64", "--eval-every", "0");
        Assert.Equal(0, rc);

        // The run's record: the container it created, the seed and spec it was initialised from.
        var record = JsonNode.Parse(File.ReadAllText(Path.Combine(run, "run.json")))!;
        Assert.Equal(Path.GetFullPath(Path.Combine(run, "model")), (string)record["container"]!);
        Assert.Equal("in-place", (string)record["result"]!["kind"]!);
        var created = record["created"]!.AsObject();
        Assert.Equal(1234, (int)created["seed"]!);
        Assert.Equal("generated from the training data", (string)created["tokenizer"]!);
        Assert.Equal(64, (int)created["spec"]!["hidden"]!);
        Assert.Equal(4, ((JsonArray)created["spec"]!["layer-types"]!).Count);
        int vocab = (int)created["spec"]!["vocab"]!;
        Assert.True(vocab > 286, $"the generated tokenizer's vocabulary {vocab} is smaller than the base");

        // The tokenizer was generated from the data and put in the container.
        Assert.True(File.Exists(Path.Combine(run, "tokenizer", "tokenizer.json")));
        Assert.True(File.Exists(Path.Combine(run, "model", "tokenizer.json")));
        Assert.True(File.Exists(Path.Combine(run, "model", "generation_config.json")));

        // The from-scratch defaults the run trained with (read back from its checkpoint).
        var state = Trainer.ReadState(Trainer.LatestCheckpoint(run)!);
        Assert.Equal((1e-3, 1e-4, 0.1, 10), (state.Options.LearningRate, state.Options.MinLearningRate,
            state.Options.WeightDecay, state.Options.WarmupSteps));

        // The loss fell clearly below the uniform baseline.
        var steps = LogSteps(run);
        Assert.Equal(60, steps.Count);
        double baseline = Math.Log(vocab);
        _output.WriteLine($"vocab {vocab}: the uniform baseline is ln(vocab) = {baseline:F3} nats a token; " +
                          $"the run's first step {steps[0].Loss:F3}, its last {steps[^1].Loss:F3}");
        Assert.True(steps[0].Loss > baseline - 0.5, "the first step's loss is not a random model's");
        Assert.True(steps[^1].Loss < baseline - 2.0, $"the last loss {steps[^1].Loss:F3} is not clearly below the uniform baseline {baseline:F3}");

        // In place: the container now holds the trained weights, the run folder the initial ones.
        Assert.True(File.Exists(Path.Combine(run, "patch.originals.bin")));
    }

    [Fact]
    public void The_Initial_Weights_Are_Reproducible_From_The_Seed_Recorded_In_The_Run()
    {
        using var dir = new TempDir();
        string text = WriteText(dir.Path);
        string specPath = WriteSpec(dir.Path, SpecJson());
        string run = Path.Combine(dir.Path, "run");
        Assert.Equal(0, RunCli("--new", specPath, "--data", text, "--out", run, "--steps", "4", "--device", "cpu",
            "--threads", "2", "--batch", "4", "--seq-len", "64", "--eval-every", "0"));

        var created = JsonNode.Parse(File.ReadAllText(Path.Combine(run, "run.json")))!["created"]!.AsObject();
        // run.json's spec and seed alone rebuild the model's initial weights.
        string fresh = Path.Combine(dir.Path, "fresh");
        ModelInitializer.Create(SpecOf(created["spec"]!.AsObject()), fresh, (int)created["seed"]!);
        var expected = Weights(fresh);

        var originals = new Dictionary<string, byte[]>();
        using (var r = new BinaryReader(File.OpenRead(Path.Combine(run, "patch.originals.bin"))))
        {
            int count = r.ReadInt32();
            for (int i = 0; i < count; i++)
            {
                originals[r.ReadString()] = r.ReadBytes(r.ReadInt32());
            }
        }
        Assert.Equal(expected.Count, originals.Count);
        foreach (var (key, bytes) in originals)
        {
            float[] want = expected[key];
            Assert.Equal(want.Length * 4, bytes.Length);
            for (int i = 0; i < want.Length; i++)
            {
                Assert.Equal(want[i], BitConverter.ToSingle(bytes, i * 4));
            }
        }
    }

    [Fact]
    public void A_Resume_Does_Not_Recreate_The_Model()
    {
        using var dir = new TempDir();
        string text = WriteText(dir.Path);
        string spec = WriteSpec(dir.Path, SpecJson());
        string run = Path.Combine(dir.Path, "run");
        Assert.Equal(0, RunCli("--new", spec, "--data", text, "--out", run, "--steps", "12", "--device", "cpu",
            "--threads", "2", "--batch", "4", "--seq-len", "64", "--eval-every", "0"));
        var before = JsonNode.Parse(File.ReadAllText(Path.Combine(run, "run.json")))!["created"]!.DeepClone();
        var first = LogSteps(run);

        // The same command with --resume and more steps: the model is not created or re-initialised.
        Assert.Equal(0, RunCli("--new", spec, "--data", text, "--out", run, "--resume", "--steps", "24",
            "--device", "cpu", "--threads", "2", "--eval-every", "0"));
        var record = JsonNode.Parse(File.ReadAllText(Path.Combine(run, "run.json")))!;
        Assert.True(JsonNode.DeepEquals(before, record["created"]), "the run's creation record changed on resume");
        var steps = LogSteps(run);
        Assert.Equal(24, steps.Count);
        // Had the model been re-created, the resumed steps would start over at a random model's loss.
        _output.WriteLine($"first step {steps[0].Loss:F3}, step 12 {steps[11].Loss:F3}, first resumed step {steps[12].Loss:F3}");
        Assert.True(steps[12].Loss < steps[0].Loss - 0.6,
            $"the first resumed step's loss {steps[12].Loss:F3} is not a continuation of the run ({steps[11].Loss:F3} at step 12)");
        Assert.True(steps[12].Loss < steps[0].Loss, "the resumed run lost ground against its first step");

        // A run that did not create its model refuses --new on resume.
        string normal = Path.Combine(dir.Path, "normal");
        Assert.Equal(0, RunCli((string)record["container"]!, "--data", text, "--out", normal, "--steps", "2",
            "--device", "cpu", "--threads", "2", "--eval-every", "0"));
        Assert.Contains("not --new", Refused(() => RunCli("--new", spec, "--data", text, "--out", normal, "--resume",
            "--steps", "3", "--device", "cpu", "--threads", "2", "--eval-every", "0")));
    }

    [Fact]
    public void The_Baked_Container_Is_Served_By_The_Runtime_And_Matches_The_Trainer()
    {
        using var dir = new TempDir();
        string text = WriteText(dir.Path);
        string spec = WriteSpec(dir.Path, SpecJson());
        string run = Path.Combine(dir.Path, "run");
        Assert.Equal(0, RunCli("--new", spec, "--data", text, "--out", run, "--steps", "40", "--device", "cpu",
            "--threads", "2", "--batch", "4", "--seq-len", "64", "--eval-every", "0"));
        string model = Path.Combine(run, "model");

        var ids = HfTokenizer.FromModelDir(model).EncodeToIds(File.ReadAllText(text)).Take(24).ToArray();

        // The runtime serves the baked container; the trainer over it computes the same logits.
        float[][] runtime = ArchZooTests.RunPrefill(model, ids);
        using var container = Vindex3Container.Open(model);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        using var trained = new TrainableModel(plan, store, new CpuBackend(2), new TrainSelection(), 32);
        float[] got = trained.Logits(new TokenBatch { Ids = ids, Targets = ids, Batch = 1, Seq = ids.Length });
        int vocab = plan.Output!.VocabSize;
        double worst = 0;
        for (int t = 0; t < ids.Length; t++)
        {
            for (int i = 0; i < vocab; i++)
            {
                double e = runtime[t][i], g = got[t * vocab + i];
                worst = Math.Max(worst, Math.Abs(e - g));
                Assert.True(Math.Abs(e - g) < 3e-4 + 1e-4 * Math.Abs(e),
                    $"position {t} logit {i}: the runtime's {e:G4}, the trainer's {g:G4}");
            }
        }
        _output.WriteLine($"worst logit difference {worst:G3} over {ids.Length} positions and {vocab} logits");

        // And the model it baked is the one that learned: its cross-entropy over the training text is far
        // below the uniform baseline.
        double ce = 0;
        int scored = 0;
        for (int t = 0; t + 1 < ids.Length; t++)
        {
            double max = runtime[t].Max();
            double sum = runtime[t].Sum(l => Math.Exp(l - max));
            ce += -(runtime[t][ids[t + 1]] - max - Math.Log(sum));
            scored++;
        }
        _output.WriteLine($"cross-entropy over the first {scored} predictions {ce / scored:F3} against the uniform baseline {Math.Log(vocab):F3}");
        Assert.True(ce / scored < Math.Log(vocab) - 1.5,
            $"the baked model's cross-entropy {ce / scored:F3} is not clearly below the uniform baseline {Math.Log(vocab):F3}");
    }

    // ── pause and resume, bit for bit ─────────────────────────────────────

    private sealed class Loaded : IDisposable
    {
        public required Vindex3Container Container { get; init; }
        public required OperandStore Store { get; init; }
        public required TrainableModel Model { get; init; }

        public void Dispose()
        {
            Model.Dispose();
            Store.Dispose();
            Container.Dispose();
        }
    }

    private static List<TrainSequence> Sequences(int seed = 5, int count = 6, int vocab = 300)
    {
        var rng = new Random(seed);
        var list = new List<TrainSequence>();
        for (int s = 0; s < count; s++)
        {
            var ids = Enumerable.Range(0, 12).Select(_ => rng.Next(vocab)).ToArray();
            list.Add(new TrainSequence(ids, Enumerable.Repeat(true, ids.Length).ToArray()));
        }
        return list;
    }

    private static TrainState RunTrainer(string container, string outDir, TrainOptions? fresh, int stopAfter, Action<Loaded>? end = null)
    {
        var c = Vindex3Container.Open(container);
        var store = c.CreateOperandStore();
        var plan = Planner.Plan(c, "target", store);
        using var loaded = new Loaded { Container = c, Store = store, Model = new TrainableModel(plan, store, new CpuBackend(2), new TrainSelection(), 16) };
        TrainState state;
        if (fresh is null)
        {
            string latest = Trainer.LatestCheckpoint(outDir)!;
            state = Trainer.ReadState(latest);
            Trainer.Restore(loaded.Model, latest, moments: true);
        }
        else
        {
            state = new TrainState { Model = "tiny", Options = fresh };
        }
        var pause = new PauseControl();
        var trainer = new Trainer(loaded.Model, state, Sequences(), Sequences(seed: 4, count: 4), outDir, (kind, _) =>
        {
            if (kind == "step" && state.Step >= stopAfter)
            {
                pause.Request("test");
            }
        });
        var done = trainer.Run(pause);
        end?.Invoke(loaded);
        return done;
    }

    [Fact]
    public void A_Pause_And_Resume_Is_Bit_Identical_To_An_Unbroken_Run()
    {
        using var dir = new TempDir();
        var fields = SpecJson("tiny");
        fields["vocab"] = 300;
        string container = Path.Combine(dir.Path, "c");
        ModelInitializer.Create(SpecOf(fields), container, 11);
        string straight = Path.Combine(dir.Path, "straight");
        string broken = Path.Combine(dir.Path, "broken");
        Directory.CreateDirectory(straight);
        Directory.CreateDirectory(broken);
        TrainOptions Options() => new()
        {
            Steps = 7, LearningRate = 1e-3, MinLearningRate = 1e-4, WarmupSteps = 1, Schedule = LrSchedule.Cosine,
            WeightDecay = 0.1, Batch = 8, Accumulate = 1, SeqLen = 16, SaveEvery = 0, SaveMinutes = 0, EvalEvery = 0, Keep = 1,
        };
        float[][]? a = null, b = null;
        var unbroken = RunTrainer(container, straight, Options(), 99, l => a = l.Model.Parameters.Trainable.Select(p => p.Value.ToArray()).ToArray());
        Assert.True(unbroken.Finished);
        var paused = RunTrainer(container, broken, Options(), 2);
        Assert.Equal(2, paused.Step);
        var resumed = RunTrainer(container, broken, null, 99, l => b = l.Model.Parameters.Trainable.Select(p => p.Value.ToArray()).ToArray());
        Assert.True(resumed.Finished);
        Assert.Equal(unbroken.History.Select(h => h.Loss), resumed.History.Select(h => h.Loss));
        Assert.Equal(unbroken.History.Select(h => h.GradNorm), resumed.History.Select(h => h.GradNorm));
        Assert.Equal(a!.Length, b!.Length);
        for (int i = 0; i < a.Length; i++)
        {
            Assert.True(a[i].AsSpan().SequenceEqual(b[i]), $"weight {i} differs between the unbroken and the resumed run");
        }
    }

    // ── the start-up note on routed experts ──────────────────────────────

    [Fact]
    public void Routed_Experts_Are_Detected_For_The_Start_Up_Note()
    {
        // A routed-expert plan (the zoo's Mixtral) is detected…
        using (var fixture = new TrainArchTests.Fixture("mixtral"))
        {
            Assert.True((bool)Invoke("HasRoutedExperts", fixture.Plan));
        }
        // …and the models --new creates, dense, are not.
        using var dir = new TempDir();
        string c = Path.Combine(dir.Path, "c");
        var dense = SpecJson();
        dense["vocab"] = 300;
        ModelInitializer.Create(SpecOf(dense), c, 5);
        using var container = Vindex3Container.Open(c);
        using var store = container.CreateOperandStore();
        Assert.False((bool)Invoke("HasRoutedExperts", Planner.Plan(container, "target", store)));
    }
}
