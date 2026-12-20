using System.Diagnostics;
using System.Text.Json.Nodes;
using Amql.Hf.TokenizerBuild;
using Amql.Merge;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// The tokenizer commands and their training through amql-cli (docs/tokenizer-generator.md, "Testing"):
/// create-model --tokenizer, the tokenizer's hash refusing a resume, bits per byte in the train log, and the whole
/// path on a tiny model: create, generate --apply, train, adapt --grow, stage 1 (--train-rows new). CPU only.
/// </summary>
public sealed class TokenizerRetrainCliTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "amql-retrain-" + Guid.NewGuid().ToString("N")[..8]);
    private readonly ITestOutputHelper _out;

    public TokenizerRetrainCliTests(ITestOutputHelper output)
    {
        _out = output;
        Directory.CreateDirectory(_dir);
    }

    public void Dispose()
    {
        try
        {
            Directory.Delete(_dir, true);
        }
        catch (IOException)
        {
        }
    }

    private (int Code, string Output) Cli(params string[] args)
    {
        var info = new ProcessStartInfo(Path.Combine(AppContext.BaseDirectory, OperatingSystem.IsWindows() ? "amql-cli.exe" : "amql-cli"))
        {
            UseShellExecute = false, RedirectStandardOutput = true, RedirectStandardError = true, CreateNoWindow = true,
        };
        foreach (string a in args) info.ArgumentList.Add(a);
        using var p = Process.Start(info)!;
        try
        {
            p.PriorityClass = ProcessPriorityClass.BelowNormal;
        }
        catch (Exception)
        {
        }
        var stderr = p.StandardError.ReadToEndAsync();
        string stdout = p.StandardOutput.ReadToEnd();
        p.WaitForExit();
        string all = stdout + stderr.Result;
        _out.WriteLine($"> amql-cli {string.Join(' ', args)}  (exit {p.ExitCode})\n{all}");
        return (p.ExitCode, all);
    }

    private static string[] Model(string outDir) =>
        ["create-model", "--out", outDir, "--hidden", "64", "--layers", "2", "--heads", "4", "--kv-heads", "2", "--head-dim", "16",
         "--intermediate", "128", "--context", "256"];

    private static string[] Train(string container, string data, string run, params string[] more) =>
        ["train", container, "--data", data, "--out", run, "--device", "cpu", "--threads", "4", "--seq-len", "64", "--batch", "4", .. more];

    private static List<JsonObject> Log(string run, string kind) =>
        File.ReadLines(Path.Combine(run, "train.log.jsonl")).Select(l => JsonNode.Parse(l)!.AsObject()).Where(n => (string?)n["kind"] == kind).ToList();

    [Fact]
    public void Create_Model_Takes_The_Vocabulary_And_Files_From_A_Tokenizer()
    {
        string data = TokenizerRemapTests.Corpus(_dir);
        string tok = TokenizerRemapTests.Tokenizer(_dir, "tok", [data], 600);
        string c = Path.Combine(_dir, "c");
        var (code, output) = Cli([.. Model(c), "--tokenizer", tok]);
        Assert.Equal(0, code);
        Assert.Contains("amql-cli train", output);
        Assert.DoesNotContain("fine-tune", output);
        var head = JsonNode.Parse(File.ReadAllText(Path.Combine(c, "system_graph.json")))!["components"]![0]!["execution"]!["head"]!;
        Assert.Equal(600, (int)head["vocab_size"]!);
        Assert.Equal(File.ReadAllBytes(Path.Combine(tok, "tokenizer.json")), File.ReadAllBytes(Path.Combine(c, "tokenizer.json")));
        Assert.True(File.Exists(Path.Combine(c, "tokenizer_spec.json")));

        var (refused, says) = Cli([.. Model(Path.Combine(_dir, "c2")), "--tokenizer", tok, "--vocab", "512"]);
        Assert.NotEqual(0, refused);
        Assert.Contains("disagree", says);
    }

    [Fact]
    public void A_Resume_After_The_Tokenizer_Changed_Is_Refused_And_Bits_Per_Byte_Are_Logged()
    {
        string data = TokenizerRemapTests.Corpus(_dir);
        string eval = TokenizerRemapTests.Corpus(_dir, 60, seed: 11);
        string tok = TokenizerRemapTests.Tokenizer(_dir, "tok", [data], 600);
        string c = Path.Combine(_dir, "c");
        Assert.Equal(0, Cli([.. Model(c), "--tokenizer", tok]).Code);
        string run = Path.Combine(_dir, "run");
        var (code, output) = Cli(Train(c, data, run, "--steps", "3", "--eval", eval, "--eval-every", "3", "--lr", "1e-3", "--warmup", "0"));
        Assert.Equal(0, code);
        Assert.Contains("bpb", output);

        // run.json holds the tokenizer's hash.
        string? hash = (string?)JsonNode.Parse(File.ReadAllText(Path.Combine(run, "run.json")))!["tokenizerHash"];
        Assert.False(string.IsNullOrEmpty(hash));

        // Bits per byte: the eval line's is the loss over the evaluation text's bytes per target, in bits.
        var e0 = Log(run, "eval").Single();
        double loss = (double)e0["loss"]!, bpb = (double)e0["bits_per_byte"]!;
        double bytesPerTarget = loss / bpb / Math.Log(2);
        var tokenizer = Amql.Hf.HfTokenizer.FromTokenizerFile(Path.Combine(c, "tokenizer.json"));
        string text = File.ReadAllText(eval);
        double average = (double)System.Text.Encoding.UTF8.GetByteCount(text) / tokenizer.EncodeToIds(text).Count;
        Assert.InRange(bytesPerTarget, average * 0.9, average * 1.1);
        var last = Log(run, "step").Last();
        Assert.NotNull(last["bits_per_byte"]);
        Assert.NotNull(last["eval_bits_per_byte"]);

        // Another tokenizer in the container, then a resume of the run: refused, and the run is untouched.
        string grown = TokenizerRemapTests.Grown(_dir, "tok800", tok, [data], 800);
        TokenizerRemap.Plan(c, grown, new TokenizerRemapOptions { InPlace = true }).Write();
        var (resumed, says) = Cli("train", c, "--out", run, "--resume", "--steps", "6", "--device", "cpu");
        Assert.NotEqual(0, resumed);
        Assert.Contains("the tokenizer changed", says);
        Assert.Equal(3, Log(run, "step").Count);
    }

    [Fact]
    public void Train_Rows_Is_Refused_With_Train_Only_And_Without_A_Change_Report()
    {
        string data = TokenizerRemapTests.Corpus(_dir);
        string tok = TokenizerRemapTests.Tokenizer(_dir, "tok", [data], 600);
        string c = Path.Combine(_dir, "c");
        Assert.Equal(0, Cli([.. Model(c), "--tokenizer", tok]).Code);
        var (a, sa) = Cli(Train(c, data, Path.Combine(_dir, "r1"), "--steps", "1", "--train-rows", "new"));
        Assert.NotEqual(0, a);
        Assert.Contains(TokenizerRemap.ReportFile, sa);
        File.WriteAllText(Path.Combine(_dir, "ids.txt"), "5 6 7");
        var (b, sb) = Cli(Train(c, data, Path.Combine(_dir, "r2"), "--steps", "1", "--train-rows", Path.Combine(_dir, "ids.txt"), "--train-only", "x"));
        Assert.NotEqual(0, b);
        Assert.Contains("--train-only", sb);
    }

    /// <summary>
    /// The path the document describes, end to end: a new model, a tokenizer generated and applied, pre-training, a
    /// grow by 200 tokens with adapt, and stage 1 (the new rows only). Bits per byte on held-out text, which compare
    /// across the two tokenizers: before the grow, just after it, and after stage 1, which must not be worse than
    /// before the grow.
    /// </summary>
    [Fact]
    public void End_To_End_Grow_Then_Stage_One_Is_Not_Worse_In_Bits_Per_Byte()
    {
        string data = TokenizerRemapTests.Corpus(_dir, 1000, seed: 7);
        string eval = TokenizerRemapTests.Corpus(_dir, 120, seed: 11);
        string c = Path.Combine(_dir, "c");
        Assert.Equal(0, Cli(Model(c)).Code);
        Assert.Equal(0, Cli("tokenizer", "generate", c, "--data", data, "--out", Path.Combine(_dir, "tok"), "--vocab", "600", "--apply").Code);

        string pre = Path.Combine(_dir, "pre");
        Assert.Equal(0, Cli(Train(c, data, pre, "--epochs", "2", "--lr", "3e-3", "--warmup", "5", "--eval", eval, "--eval-every", "1000")).Code);
        double beforeGrow = (double)Log(pre, "step").Last()["eval_bits_per_byte"]!;

        string c2 = Path.Combine(_dir, "c2");
        var (adapted, output) = Cli("tokenizer", "adapt", c, "--data", data, "--out-run", Path.Combine(_dir, "adapt"), "--grow", "200", "--out", c2);
        Assert.Equal(0, adapted);
        var change = JsonNode.Parse(File.ReadAllText(Path.Combine(c2, TokenizerRemap.ReportFile)))!;
        Assert.Equal(800, (int)change["new_size"]!);
        var stage1 = change["recommended"]!.AsArray().First(s => (int)s!["stage"]! == 1)!;
        Assert.Contains("--train-rows", stage1["command"]!.ToString());

        // Stage 1 as recommended, with the held-out text to measure it.
        string s1 = Path.Combine(_dir, "s1");
        var args = stage1["args"]!.AsArray().Select(a => (string)a!).ToList();
        int outAt = args.IndexOf("--out");
        args[outAt + 1] = s1;
        Assert.Equal(0, Cli([.. args, "--device", "cpu", "--threads", "4", "--seq-len", "64", "--batch", "4", "--eval", eval, "--eval-every", "1000"]).Code);
        double afterApply = (double)Log(s1, "eval").Single()["bits_per_byte"]!;
        double afterStage1 = (double)Log(s1, "step").Last()["eval_bits_per_byte"]!;
        _out.WriteLine($"bits per byte: before the grow {beforeGrow:F4}, after apply {afterApply:F4}, after stage 1 {afterStage1:F4}; " +
                       $"tokens per byte {change["data"]!["tokens_per_byte_before"]} -> {change["data"]!["tokens_per_byte_after"]}, affected {change["affected"]}");
        Assert.True(afterStage1 <= beforeGrow, $"after stage 1 {afterStage1} is worse than before the grow {beforeGrow}");
    }
}
