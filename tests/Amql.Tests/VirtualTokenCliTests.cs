using System.Diagnostics;
using System.Text.Json.Nodes;
using Amql.Inference;

namespace Amql.Tests;

/// <summary>
/// <c>train --tune prompt|prefix</c> and <c>virtual-tokens</c> through the real amql-cli on the CPU: a tiny
/// create-model container with a generated tokenizer, a run that ends with an adapter and leaves the container's files
/// as they were, a resume that continues it, refusals, and bake / run / unbake.
/// </summary>
public sealed class VirtualTokenCliTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "amql-vt-cli-" + Guid.NewGuid().ToString("N")[..8]);

    public VirtualTokenCliTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try
        {
            Directory.Delete(_dir, recursive: true);
        }
        catch (IOException)
        {
        }
    }

    private static (int Code, string Output) Cli(params string[] args)
    {
        var psi = new ProcessStartInfo("dotnet") { RedirectStandardOutput = true, RedirectStandardError = true, UseShellExecute = false, CreateNoWindow = true };
        psi.ArgumentList.Add(Path.Combine(AppContext.BaseDirectory, "amql-cli.dll"));
        foreach (var a in args)
        {
            psi.ArgumentList.Add(a);
        }
        psi.Environment["AMQL_GPU"] = "off";
        psi.Environment["CUDA_VISIBLE_DEVICES"] = "-1";
        using var p = Process.Start(psi)!;
        var err = p.StandardError.ReadToEndAsync();
        string output = p.StandardOutput.ReadToEnd();
        p.WaitForExit();
        return (p.ExitCode, output + err.Result);
    }

    private static string Ok(params string[] args)
    {
        var (code, output) = Cli(args);
        Assert.True(code == 0, $"amql-cli {string.Join(' ', args)}:\n{output}");
        return output;
    }

    private string Model()
    {
        string data = TokenizerRemapTests.Corpus(_dir, 400, seed: 3);
        string c = Path.Combine(_dir, "c");
        Ok("create-model", "--out", c, "--hidden", "64", "--layers", "2", "--heads", "4", "--kv-heads", "2", "--head-dim", "16", "--intermediate", "128", "--context", "256");
        Ok("tokenizer", "generate", c, "--data", data, "--out", Path.Combine(_dir, "tok"), "--vocab", "400", "--apply");
        return c;
    }

    private static Dictionary<string, byte[]> Files(string dir) => Directory.EnumerateFiles(dir, "*", SearchOption.AllDirectories)
        .ToDictionary(f => Path.GetRelativePath(dir, f), File.ReadAllBytes);

    [TokenizerCliFact]
    public void Prompt_And_Prefix_Runs_End_With_An_Adapter_Resume_And_Bake()
    {
        string c = Model();
        string data = TokenizerRemapTests.Corpus(_dir, 60, seed: 9);
        var before = Files(c);
        foreach (string tune in new[] { "prompt", "prefix" })
        {
            string run = Path.Combine(_dir, "run-" + tune);
            Ok("train", c, "--tune", tune, "--virtual-tokens", "4", "--data", data, "--out", run, "--steps", "3", "--seq-len", "32",
                "--batch", "2", "--device", "cpu", "--eval-every", "0");
        }
        foreach (string tune in new[] { "prompt", "prefix" })
        {
            string run = Path.Combine(_dir, "run-" + tune);
            var adapter = VirtualTokenAdapter.Load(Path.Combine(run, "adapter"));
            Assert.Equal(tune == "prompt" ? VirtualTuning.Prompt : VirtualTuning.Prefix, adapter.Tuning);
            Assert.Equal(4, adapter.Tokens);
            Assert.Equal(3, (int)adapter.Trained!["steps"]!);
            // A resume with more steps continues from the checkpoint.
            // A resume with more steps continues from the checkpoint; the prefix run's without --tune, as a server resumes.
            string output = tune == "prompt"
                ? Ok("train", c, "--tune", tune, "--out", run, "--resume", "--steps", "5", "--device", "cpu")
                : Ok("train", c, "--out", run, "--resume", "--steps", "5", "--device", "cpu", "--patch-only");
            Assert.Contains("resumed:   step 3 of 5", output);
            Assert.Equal(5, (int)VirtualTokenAdapter.Load(Path.Combine(run, "adapter")).Trained!["steps"]!);
            var log = File.ReadAllLines(Path.Combine(run, "train.log.jsonl")).Select(l => JsonNode.Parse(l)!).Where(n => (string?)n["kind"] == "step").ToList();
            Assert.Equal([1, 2, 3, 4, 5], log.Select(n => (int)n["step"]!));
        }
        // The container's files are as they were: nothing of the model changed.
        var after = Files(c);
        Assert.Equal(before.Keys.Order(), after.Keys.Order());
        Assert.All(before, kv => Assert.Equal(kv.Value, after[kv.Key]));

        // Refusals: what changes the weights, and an unknown kind.
        var (code, refused) = Cli("train", c, "--tune", "prompt", "--data", data, "--out", Path.Combine(_dir, "bad"), "--steps", "1", "--train-only", "q_proj", "--device", "cpu");
        Assert.NotEqual(0, code);
        Assert.Contains("--train-only", refused);
        (code, refused) = Cli("train", c, "--tune", "middle", "--data", data, "--out", Path.Combine(_dir, "bad2"), "--steps", "1", "--device", "cpu");
        Assert.NotEqual(0, code);
        Assert.Contains("full, prompt or prefix", refused);

        // Bake: copied in and the default, so a run with no adapter named uses it; unbake takes it out again.
        string prompt = Path.Combine(_dir, "run-prompt", "adapter");
        string plain = Ok("virtual-tokens", "run", c, "--prompt", "the", "--max-tokens", "6");
        Assert.Contains("none (the model alone)", plain);
        Ok("virtual-tokens", "bake", prompt, c, "--name", "house");
        Assert.Equal("house", VirtualTokenDefaults.DefaultName(c));
        string baked = Ok("virtual-tokens", "run", c, "--prompt", "the", "--max-tokens", "6");
        Assert.Contains("'house', 4 tokens", baked);
        Assert.Contains("none (the model alone)", Ok("virtual-tokens", "run", c, "--prompt", "the", "--max-tokens", "6", "--no-default"));
        Ok("virtual-tokens", "unbake", c, "house");
        Assert.Null(VirtualTokenDefaults.DefaultName(c));
        Assert.Empty(VirtualTokenDefaults.List(c));
        // The weights were never touched by the bake either.
        var end = Files(c).Where(kv => !kv.Key.StartsWith(VirtualTokenDefaults.Folder, StringComparison.Ordinal)).ToDictionary();
        Assert.All(before, kv => Assert.Equal(kv.Value, end[kv.Key]));
    }
}
