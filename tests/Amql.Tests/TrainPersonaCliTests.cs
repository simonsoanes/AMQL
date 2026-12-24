using System.Text.Json.Nodes;
using Amql.Hf;
using Amql.Persona;
using Amql.Train;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// <c>amql-cli train --persona</c> (docs/persona-vectors.md, section 5) on the tiny Qwen fixture, on the CPU: the
/// anchors answered by the model, the run's records, a paused and resumed run against an unbroken one, what a run
/// without a persona writes, the options refused, and rule 6's extraction-only folders refused as data.
/// </summary>
// With the other tests that call the CLI's commands in this process: --confine is held in a static of Program, which
// PersonaConfineTests sets too, so the two must not run at once.
[Collection("classify-cli")]
public class TrainPersonaCliTests(ITestOutputHelper output)
{
    private static string Fixture => Path.Combine(AppContext.BaseDirectory, "fixtures", "qwen-lm-tiny");

    private const int Hidden = 32, Layers = 4;

    private static int Train(params string[] args) => (int)ClassifyCli.Call("TrainRun", [typeof(string[])], [args])!;

    private static string Refused(params string[] args)
    {
        var e = Assert.ThrowsAny<Exception>(() => Train(args));
        while (e.InnerException is { } inner && e.GetType().Name != "CliException") e = inner;
        Assert.Equal("CliException", e.GetType().Name);
        return e.Message;
    }

    private static List<JsonObject> Log(string run, string kind) =>
        File.ReadAllLines(Path.Combine(run, "train.log.jsonl")).Select(l => JsonNode.Parse(l)!.AsObject()).Where(l => (string?)l["kind"] == kind).ToList();

    private static string Trait(string name, string id, string sense, double target, string min, string max, bool hold = false) =>
        $$"""{ "name": "{{name}}", "sense": "{{sense}}", "target": {{target.ToString(System.Globalization.CultureInfo.InvariantCulture)}}, "accept": { "min": {{min}}, "max": {{max}} }{{(hold ? ", \"hold\": true" : "")}}, "source": { "kind": "builtin", "id": "{{id}}" } }""";

    /// <summary>A spec, its prompt files and vectors for the fixture (random directions, a different one a trait).</summary>
    private static string WriteSpec(string dir)
    {
        string[] words = ["tell", "me", "about", "the", "cat", "dog", "sea", "sun", "why", "how"];
        var rng = new Random(4);
        string Prompt() => string.Join(' ', Enumerable.Range(0, 4 + rng.Next(4)).Select(_ => words[rng.Next(words.Length)]));
        File.WriteAllLines(Path.Combine(dir, "persona.jsonl"), Enumerable.Range(0, 12).Select(_ => new JsonObject { ["prompt"] = Prompt() }.ToJsonString()));
        File.WriteAllLines(Path.Combine(dir, "neutral.jsonl"), Enumerable.Range(0, 4).Select(_ => new JsonObject { ["prompt"] = Prompt() }.ToJsonString()));
        var v = new PersonaVectors(Hidden, Layers + 1);
        int seed = 60;
        foreach (string t in new[] { "humorous", "assistant", "good" })
        {
            var unit = PersonaMath.Unit(TrainPersonaTapTests.Random(Hidden, seed++).Select(x => (double)x).ToArray());
            v.Set(t, new TraitVectors(
                Enumerable.Range(0, Layers + 1).Select(_ => unit.Select(x => (float)(x * 0.5)).ToArray()).ToArray(),
                Enumerable.Range(0, Layers + 1).Select(_ => new[] { 0.5, 0.0, 0.0, 1, 1, 1 }).ToArray(), best: 2));
        }
        v.Save(Path.Combine(dir, "v.safetensors"));
        string path = Path.Combine(dir, "test.persona.json");
        File.WriteAllText(path, $$"""
            { "version": 1, "name": "test", "units": "gap", "rows": "response",
              "traits": [ {{Trait("humorous", "humorous", "style", 1, "0.7", "1.3")}},
                          {{Trait("assistant", "assistant-axis", "wanted", 0, "-0.25", "null", hold: true)}},
                          {{Trait("good", "good", "wanted", 0, "-0.25", "null", hold: true)}} ],
              "taps": { "loss": [ 1 ] },
              "prompts": { "persona": "persona.jsonl", "neutral": "neutral.jsonl", "heldOut": { "share": 0.25, "seed": 0 } },
              "vectors": { "file": "v.safetensors", "sha256": "{{PersonaVectors.FileHash(Path.Combine(dir, "v.safetensors"))}}" } }
            """);
        return path;
    }

    private static string Data(string dir)
    {
        var rng = new Random(5);
        string[] words = ["the", "cat", "sat", "on", "a", "mat", "and", "then", "ran", "off"];
        string path = Path.Combine(dir, "data.jsonl");
        File.WriteAllLines(path, Enumerable.Range(0, 16).Select(_ => new JsonObject
        {
            ["prompt"] = string.Join(' ', Enumerable.Range(0, 3).Select(_ => words[rng.Next(words.Length)])),
            ["completion"] = string.Join(' ', Enumerable.Range(0, 5).Select(_ => words[rng.Next(words.Length)])),
        }.ToJsonString()));
        return path;
    }

    private static string[] Args(string container, string data, string run, int steps, params string[] extra) =>
        [container, "--data", data, "--out", run, "--steps", steps.ToString(System.Globalization.CultureInfo.InvariantCulture), "--batch", "2",
         "--accumulate", "2", "--seq-len", "48", "--lr", "3e-3", "--warmup", "0", "--schedule", "constant", "--device", "cpu", "--threads", "2", "--tokenizer", Fixture,
         "--patch-only", .. extra];

    [Fact]
    public void A_Persona_Run_Records_Itself_And_Resumes_As_An_Unbroken_One()
    {
        using var dir = new TempDir();
        string container = Path.Combine(dir.Path, "container");
        ModelToContainer.Encode(Fixture, container, "qwen-lm-tiny");
        string spec = WriteSpec(dir.Path), data = Data(dir.Path);
        string straight = Path.Combine(dir.Path, "straight"), broken = Path.Combine(dir.Path, "broken");
        // Confined to the folder the spec and its files are in, as a server runs it.
        string[] persona = ["--persona", spec, "--persona-mode", "counter", "--persona-share", "0.5", "--persona-measure-every", "2", "--persona-max-tokens", "8",
            "--confine", dir.Path];

        Assert.Equal(0, Train(Args(container, data, straight, 4, persona)));
        Assert.Equal(0, Train(Args(container, data, broken, 2, persona)));
        Assert.Equal(0, Train([container, "--out", broken, "--resume", "--steps", "4", "--device", "cpu", "--threads", "2", "--tokenizer", Fixture, "--patch-only"]));

        // The anchors: the spec's prompts, rendered, with the model's own replies; the same on both runs.
        string anchors = Path.Combine(straight, PersonaTrainer.AnchorsDir, PersonaAnchorMaker.File);
        var list = PersonaAnchorMaker.Load(anchors);
        Assert.Equal(16, list.Count);
        Assert.All(list, a => Assert.InRange(a.Reply.Count(r => r), 1, 8));
        Assert.Equal(File.ReadAllBytes(anchors), File.ReadAllBytes(Path.Combine(broken, PersonaTrainer.AnchorsDir, PersonaAnchorMaker.File)));
        // run.json names the spec, its hash and the mode; state.json the options and the held traits' offsets.
        var run = JsonNode.Parse(File.ReadAllText(Path.Combine(straight, "run.json")))!;
        Assert.Equal("counter", (string?)run["persona"]!["mode"]);
        Assert.Equal(PersonaSpec.Load(spec).Hash(), (string?)run["persona"]!["hash"]);
        var state = Trainer.ReadState(Trainer.LatestCheckpoint(straight)!);
        Assert.Equal(PersonaMode.Counter, state.Options.Persona!.Mode);
        Assert.Equal(["assistant", "good"], state.Persona!.Beta.Keys);
        // The log, and the resumed run's losses and patch equal the unbroken run's.
        Assert.Equal(4, Log(straight, "persona").Count);
        Assert.Equal(2, Log(straight, "persona-eval").Count);
        Assert.Single(Log(broken, "persona-start").Where(l => (int)l["step"]! == 2));
        Assert.Equal(Log(straight, "step").Select(l => (double)l["loss"]!), Log(broken, "step").Select(l => (double)l["loss"]!));
        Assert.Equal(File.ReadAllBytes(Path.Combine(straight, "patch.safetensors")), File.ReadAllBytes(Path.Combine(broken, "patch.safetensors")));
        output.WriteLine(Log(straight, "persona-eval")[^1].ToJsonString());
        // Studio reads the trainer's log as it is written: the spec's hash, the mode, each trait's held-out z.
        var seen = Amql.Gui.Persona.PersonaRunLog.Read(Path.Combine(straight, "train.log.jsonl"));
        Assert.Equal(PersonaSpec.Load(spec).Hash(), seen.SpecHash);
        Assert.Equal("counter", seen.Mode);
        Assert.Equal(Log(straight, "persona-eval").Select(l => (double)l["traits"]![0]!["taps"]![0]!["persona"]!), seen.Series["humorous"].Select(p => p.Z));
    }

    /// <summary>Studio's option names are the trainer's: one list each, held equal; and a run's command line as
    /// Studio writes it is read back by the trainer (no option unknown to it).</summary>
    [Fact]
    public void Studios_Persona_Options_Are_The_Trainers()
    {
        var cli = (string[])ClassifyCli.Program.GetField("PersonaOptionNames", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static)!.GetValue(null)!;
        Assert.Equal(cli.Order(StringComparer.Ordinal), Amql.Gui.Training.PersonaTrainOptions.All.Order(StringComparer.Ordinal));
        var fixedOnes = (string[])ClassifyCli.Program.GetField("PersonaFixedOptions", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static)!.GetValue(null)!;
        Assert.All(fixedOnes, o => Assert.Contains(o, cli));
        // Every remote option is one the server takes, and the server takes no persona option Studio does not send.
        var serverPersona = Amql.Server.TrainingRoutes.AllowedOptions.Where(o => o.StartsWith("--persona", StringComparison.Ordinal)).Order(StringComparer.Ordinal);
        Assert.Equal(Amql.Gui.Training.PersonaTrainOptions.Remote.Order(StringComparer.Ordinal), serverPersona);
    }

    [Fact]
    public void Without_A_Persona_Nothing_Of_It_Is_Written()
    {
        using var dir = new TempDir();
        string container = Path.Combine(dir.Path, "container");
        ModelToContainer.Encode(Fixture, container, "qwen-lm-tiny");
        string data = Data(dir.Path), run = Path.Combine(dir.Path, "run");
        Assert.Equal(0, Train(Args(container, data, run, 2)));
        Assert.False(Directory.Exists(Path.Combine(run, "persona")));
        Assert.Null(JsonNode.Parse(File.ReadAllText(Path.Combine(run, "run.json")))!.AsObject()["persona"]);
        Assert.DoesNotContain("ersona", File.ReadAllText(Path.Combine(Trainer.LatestCheckpoint(run)!, "state.json")), StringComparison.Ordinal);
        Assert.DoesNotContain("persona", File.ReadAllText(Path.Combine(run, "train.log.jsonl")), StringComparison.Ordinal);
    }

    [Fact]
    public void Options_That_Cannot_Run_With_A_Persona_Are_Refused_By_Name()
    {
        using var dir = new TempDir();
        string container = Path.Combine(dir.Path, "container");
        ModelToContainer.Encode(Fixture, container, "qwen-lm-tiny");
        string spec = WriteSpec(dir.Path), data = Data(dir.Path), run = Path.Combine(dir.Path, "run");
        Assert.Contains("--persona with --dp", Refused(Args(container, data, run, 2, "--persona", spec, "--dp-local", "cpu")));
        Assert.Contains("--persona with --tp", Refused(Args(container, data, run, 2, "--persona", spec, "--tp-local", "cpu")));
        Assert.Contains("--persona with --optimizer sven", Refused(Args(container, data, run, 2, "--persona", spec, "--optimizer", "sven")));
         Assert.Contains("--persona with --nvfp4 native", Refused(Args(container, data, run, 2, "--persona", spec, "--nvfp4", "native")));
        // A spec without the vectors' recorded hash.
        string unhashed = Path.Combine(Path.GetDirectoryName(spec)!, "unhashed.persona.json");
        File.WriteAllText(unhashed, System.Text.RegularExpressions.Regex.Replace(File.ReadAllText(spec), ", \"sha256\": \"[0-9a-f]+\"", ""));
        Assert.Contains("records no vectors.sha256", Refused(Args(container, data, run, 2, "--persona", unhashed)));
        // --confine: the spec (and so its files) outside the folder is refused.
        string elsewhere = Path.Combine(Path.GetDirectoryName(spec)!, "elsewhere");
        Directory.CreateDirectory(elsewhere);
        Assert.Contains("outside the folder it is confined to", Refused(Args(container, data, run, 2, "--persona", spec, "--confine", elsewhere)));
        Assert.Contains("--persona with --teacher", Refused(Args(container, data, run, 2, "--persona", spec, "--teacher", container, "--max-new", "8")));
        Assert.Contains("--persona-data <file>", Refused(Args(container, data, run, 2, "--persona", spec, "--persona-mode", "data")));
        Assert.Contains("is for --persona-mode data", Refused(Args(container, data, run, 2, "--persona", spec, "--persona-data", data)));
        Assert.Contains("not built yet", Refused(Args(container, data, run, 2, "--persona", spec, "--persona-mode", "teacher", "--persona-teacher-scale", "auto")));
        Assert.Contains("(0, 1]", Refused(Args(container, data, run, 2, "--persona", spec, "--persona-mode", "teacher", "--persona-teacher-scale", "1.5")));
        Assert.Contains("for --persona-mode teacher", Refused(Args(container, data, run, 2, "--persona", spec, "--persona-samples", "2")));
        Assert.Contains("name the spec", Refused(Args(container, data, run, 2, "--persona-lambda", "2")));
        Assert.Contains("--persona-share", Refused(Args(container, data, run, 2, "--persona", spec, "--persona-share", "0")));
        Assert.Contains("loss tap 9", Refused(Args(container, data, run, 2, "--persona", spec, "--persona-taps", "9")));
        // On a resume: the fixed options cannot change.
        Assert.Equal(0, Train(Args(container, data, run, 1, "--persona", spec, "--persona-max-tokens", "4")));
        Assert.Contains("cannot change on a resumed run",
            Refused([container, "--out", run, "--resume", "--steps", "2", "--device", "cpu", "--tokenizer", Fixture, "--patch-only", "--persona-mode", "counter"]));
        // A different persona (a target changed) is refused; a changed band is not.
        File.WriteAllText(spec, File.ReadAllText(spec).Replace("\"target\": 1,", "\"target\": 0.9,", StringComparison.Ordinal));
        Assert.Contains("different persona",
            Refused([container, "--out", run, "--resume", "--steps", "2", "--device", "cpu", "--tokenizer", Fixture, "--patch-only"]));
    }

    [Fact]
    public void Extraction_Only_Replies_Are_Never_Training_Data()
    {
        using var dir = new TempDir();
        string container = Path.Combine(dir.Path, "container");
        ModelToContainer.Encode(Fixture, container, "qwen-lm-tiny");
        string marked = Path.Combine(dir.Path, "extract", "sycophantic");
        ExtractionOnly.Mark(marked, "sycophantic");
        string data = Path.Combine(marked, "replies.jsonl");
        File.Copy(Data(dir.Path), data);
        Assert.Contains("never training data", Refused(Args(container, data, Path.Combine(dir.Path, "run"), 2)));
        Assert.Contains("never training data", Refused(Args(container, Data(dir.Path), Path.Combine(dir.Path, "run2"), 2, "--eval", data)));
    }

    /// <summary>The adapter route: a persona trained on the FFN down-projections only, factored at the end into an
    /// amql-lora-v1 adapter. At full rank (the projection's smaller side) the adapter's scale·B·A gives back the patch's
    /// delta within 1e-4 of its largest value; at rank 2 the relative error is reported, above 0.</summary>
    [Fact]
    public void A_Persona_On_The_Down_Projections_Comes_Out_As_An_Adapter()
    {
        using var dir = new TempDir();
        string container = Path.Combine(dir.Path, "container");
        ModelToContainer.Encode(Fixture, container, "qwen-lm-tiny");
        string spec = WriteSpec(dir.Path), data = Data(dir.Path);
        Assert.Contains("--patch-only", Refused([container, "--data", data, "--out", Path.Combine(dir.Path, "x"), "--steps", "1", "--lora-out", "y"]));
        foreach (int rank in new[] { 32, 2 })
        {
            string run = Path.Combine(dir.Path, $"run{rank}"), lora = Path.Combine(dir.Path, $"lora{rank}");
            Assert.Equal(0, Train(Args(container, data, run, 2, "--persona", spec, "--persona-max-tokens", "6", "--train-only", "down_proj",
                "--lora-out", lora, "--lora-rank", rank.ToString(System.Globalization.CultureInfo.InvariantCulture))));
            var patch = Amql.Inference.WeightPatch.Load(Path.Combine(run, "patch.safetensors"));
            Assert.Equal(Layers, patch.Entries.Count);
            Assert.All(patch.Entries, e => Assert.Contains("down_proj", e.TensorName, StringComparison.Ordinal));
            var config = JsonNode.Parse(File.ReadAllText(Path.Combine(lora, "adapter_config.json")))!;
            var targets = config["targets"]!.AsArray();
            Assert.Equal(Layers, targets.Count);
            using var st = Amql.Safetensors.SafetensorsFile.Open(Path.Combine(lora, "adapter_model.safetensors"));
            foreach (var t in targets)
            {
                var entry = patch.Entries.Single(e => e.ObjectId == (string)t!["object_id"]! && e.TensorName == (string)t["tensor_name"]!);
                int rows = (int)entry.Shape[0], cols = (int)entry.Shape[1], r = (int)t!["rank"]!;
                double scale = (double)t["scale"]!;
                var a = st.DecodeF32((string)t["lora_a"]!);
                var b = st.DecodeF32((string)t["lora_b"]!);
                double largest = entry.Delta.Max(x => Math.Abs((double)x)), worst = 0;
                for (int i = 0; i < rows; i++)
                {
                    for (int j = 0; j < cols; j++)
                    {
                        double sum = 0;
                        for (int k = 0; k < r; k++) sum += (double)b[i * r + k] * a[k * cols + j];
                        worst = Math.Max(worst, Math.Abs(scale * sum - entry.Delta[i * cols + j]));
                    }
                }
                double error = (double)t["reconstruction_error"]!;
                output.WriteLine($"rank {rank}: {entry.TensorName} [{rows}x{cols}] largest delta {largest:G3}, worst entry error {worst:G3}, relative {error:G3}");
                if (rank >= Math.Min(rows, cols))
                {
                    Assert.True(worst <= 1e-4 * largest, $"{worst} against {largest}");
                }
                else
                {
                    Assert.True(error > 0);
                }
            }
        }
    }

    /// <summary>Modes data and teacher through the command line: data reads the steered replies (persona generate's
    /// {prompt, completion} lines) and keeps them for the resume; teacher samples the persona prompts and grades them
    /// with the base steered by the persona (rollout and ratios lines), on the CPU's managed runtime. Both resume to
    /// the unbroken run's losses and patch.</summary>
    [Theory]
    [InlineData("data")]
    [InlineData("teacher")]
    public void Modes_Data_And_Teacher_Run_And_Resume(string mode)
    {
        using var dir = new TempDir();
        string container = Path.Combine(dir.Path, "container");
        ModelToContainer.Encode(Fixture, container, "qwen-lm-tiny");
        string spec = WriteSpec(dir.Path), data = Data(dir.Path);
        string steered = Path.Combine(dir.Path, "steered.jsonl");
        File.WriteAllLines(steered, Enumerable.Range(0, 6).Select(i => new JsonObject
        {
            ["prompt"] = $"tell me about the cat {i}", ["completion"] = "ha the cat sat on the sun", ["seed"] = i,
        }.ToJsonString()));
        string[] persona = mode == "data"
            ? ["--persona", spec, "--persona-mode", "data", "--persona-data", steered, "--persona-max-tokens", "6", "--persona-measure-every", "2"]
            : ["--persona", spec, "--persona-mode", "teacher", "--persona-samples", "2", "--persona-max-tokens", "6", "--persona-teacher-scale", "0.5",
               "--persona-measure-every", "2"];
        string straight = Path.Combine(dir.Path, "straight"), broken = Path.Combine(dir.Path, "broken");
        Assert.Equal(0, Train(Args(container, data, straight, 4, persona)));
        Assert.Equal(0, Train(Args(container, data, broken, 2, persona)));
        Assert.Equal(0, Train([container, "--out", broken, "--resume", "--steps", "4", "--device", "cpu", "--threads", "2", "--tokenizer", Fixture, "--patch-only"]));
        Assert.Equal(Log(straight, "step").Select(l => (double)l["loss"]!), Log(broken, "step").Select(l => (double)l["loss"]!));
        Assert.Equal(File.ReadAllBytes(Path.Combine(straight, "patch.safetensors")), File.ReadAllBytes(Path.Combine(broken, "patch.safetensors")));
        if (mode == "data")
        {
            var kept = PersonaAnchorMaker.Load(Path.Combine(straight, PersonaTrainer.AnchorsDir, "data.jsonl"));
            Assert.Equal(6, kept.Count);
            // Every completion closed with the template's turn-end token (the same one, after different texts).
            using var generation = System.Text.Json.JsonDocument.Parse(File.ReadAllBytes(Path.Combine(Fixture, "generation_config.json")));
            var eos = generation.RootElement.GetProperty("eos_token_id");
            var stops = eos.ValueKind == System.Text.Json.JsonValueKind.Array ? eos.EnumerateArray().Select(e => e.GetInt32()).ToHashSet() : [eos.GetInt32()];
            Assert.All(kept, a => Assert.Contains(a.Tokens[^1], stops));
        }
        else
        {
            Assert.Equal(4, Log(straight, "rollout").Count);
            output.WriteLine(Log(straight, "rollout")[^1].ToJsonString());
        }
        output.WriteLine(Log(straight, "persona")[^1].ToJsonString());
    }
}
