using Amql.Entail;
using Amql.Hf;

namespace Amql.Tests;

public class EntailCognitionTests
{
    // Each example ends with its expected one-token response.
    [Theory]
    [InlineData("contradiction", "1C", "1a01a09a00 1a01a91a09a01 1a91a09a01 1a01b99a00")]
    [InlineData("constraints", "1R", "1a09a00 1a02a09a01 2a09a0X 1a01b02a09b00")]
    [InlineData("assumptions", "1A", "1a09a01 1a02a09a02 2a01b09a02")]
    [InlineData("verify", "1V", "1a31b49a71 1a31b49a80 1a81b39b51 1a91b99a80 1a09a0X")]
    [InlineData("goal-stack", "1G", "1a21a79a07 1a21a72a09a02 2a09a0X 1a11a21a31a41a52a09a0X")]
    [InlineData("backtrack", "1B", "1a72a01a39a03 1a72a01a33a09a07 1b32a01a63a09a0X 1b32a01b63a09b03")]
    [InlineData("progress", "1P", "1a01a91a09a01 1a01b09b00 1a51a51a69a00")]
    [InlineData("branch", "1D", "1a32a39a0X 1a32a49a03 1a31b42a39b04")]
    [InlineData("answer-lock", "1L", "1a31a49a04 2a31a49a03 2a31a42a09a00")]
    [InlineData("registers", "2R", "1a01b99a00 1a72a09a0X 1d71d99d09")]
    [InlineData("fact-store", "2F", "1a01a99a00 1c71b99c07 1b09a0X")]
    [InlineData("supersede", "2S", "1a12a81a19a08 1b32a89b03 1a92a09a00")]
    [InlineData("entity-state", "2E", "1a32a49a03 2a41a39a14 1a12b29a1X")]
    [InlineData("provenance", "2P", "1a32a49a14 1a32a41a59a1X 2a49a1X 1a32a49a03")]
    [InlineData("timeline", "2T", "1a81b31c39a02 1a81b31c39c00 1a91b41a09b01")]
    [InlineData("ledger", "2L", "1a32a63a49a05 1a93a99a00 1a92a13a19a0X 1a03a19a0X 2a19a0X")]
    [InlineData("set-memory", "2M", "1a01a09a01 1a02a09a00 1a01b09c00 1a01a92a09a91")]
    [InlineData("task-memory", "2K", "1a03a09a03 1a03a01a02a09a02 1a04a09a04 1a09a01")]
    [InlineData("error-classify", "3E", "1a41b41c09a00 1a41b01c09a01 1a21c19a02 1a21c29a03 1a21c39a04 1a41c09a0X")]
    [InlineData("regression", "3R", "1a31b29a00 1a01b09a01 1a31b99a02 1a39a0X")]
    [InlineData("coverage", "3C", "1a01b02a09a00 1a02a02a09a01 1a01b09a12 1a02b09a20 2b01b09b21 2a09a0X")]
    [InlineData("invariants", "3I", "1a01b91c09a01 1a21b31c39a01 1a21b41c59a00 1a41b11c29a0X")]
    [InlineData("adapter-conflict", "3A", "1a41b41c01d19a01 1a21b41c01d19a00 1a41b41c01d09a00 1a01b09a11")]
    [InlineData("experiment", "3T", "1a21b31c41d59a01 1a21b31c41d29a00 1a21b31c49a0X 1a21b39b13")]
    [InlineData("entail-lint", "3L", "1a03a02a04a09a00 1a01a09a01 1b02a09a02 4a03a09a03 3a09a04")]
    [InlineData("promotion", "3P", "1a51b51c01d09a01 1a51b71c01d19a00 1a51b41c11d09a00 1a51b79a0X")]
    [InlineData("citation", "4C", "1a01a99a91 1a01a99a50 1a01a09a01")]
    [InlineData("grounding", "4G", "1a12a33a39a01 1a12a33a49a00 1a12a33a31a29a00 2a33a31a19a00")]
    [InlineData("numeric-grounding", "4N", "1a01b01c11d19a01 1a11b01c11d19a00 1a01b01c11d29a00 1a01b09a0X")]
    [InlineData("unknown", "4U", "1a09a00 1a42a09a0X 1a39b0X 1b29b02")]
    [InlineData("evidence-conflict", "4E", "1a01b09a00 1a41c39a01 1a41c31c49a00 1b31b29a0X")]
    [InlineData("freshness", "4F", "1a31b51c29a01 1a31b51c19a00 1a91b21c99a0X 1a01b01c09a01")]
    [InlineData("quotation", "4Q", "1a01a72a02a79a01 1a01a72a72a09a00 1a02a02a09a00 2a01a09a0X")]
    public void Frames(string name, string tag, string examples)
    {
        var folder = tag[0] switch { '1' => "reasoning", '2' => "memory", '3' => "self-improvement", _ => "factual" };
        var source = File.ReadAllText(EntailTests.RepoFile("scripts", "entail", folder, name + ".entail.txt"));
        var stream = new EntailStream(EntailCompiler.Compile(source));
        using var dir = new TempDir();
        var model = Environment.GetEnvironmentVariable("AMQL_COGNITION_TOKENIZER");
        var tokenizer = model == null ? null : HfTokenizer.FromModelDir(model);
        if (model != null)
            EntailSparseAdapter.Write(source, model, dir.Path);
        using var adapter = model == null ? null : EntailSparseAdapter.Open(dir.Path, model);

        void Check(string text, string expected = "")
        {
            var actual = stream.Answer(text.Select(c => c.ToString()));
            Assert.True(expected == actual, $"{name} {text} expected '{expected}', got '{actual}'");
            if (adapter == null || tokenizer == null) return;
            var ids = tokenizer.EncodeToIds(text);
            for (int i = 0; i < ids.Count; i++)
            {
                var verdict = adapter.Step(ids[i]);
                if (i == ids.Count - 1 && expected.Length > 0)
                    Assert.Equal(tokenizer.EncodeToIds(expected).Single(), verdict.Say);
                else
                    Assert.True(verdict.Silent, $"{name} fired early on {text} at {i}");
            }
            if (expected.Length > 0)
                Assert.True(adapter.Step(tokenizer.EncodeToIds(expected).Single()).Silent);
        }

        foreach (string example in examples.Split(' '))
        {
            Check($"@{tag}{example[..^1]}", example[^1..]);
            Check("9a0");
            Check($"@{tag}9a0", name == "set-memory" ? "0" : "X");
        }
        if (name == "supersede")
        {
            var noise = string.Concat(Enumerable.Repeat("2b92c3", 2048));
            Check("@2S1a7" + noise + "9a0", "7");
            Check("@2S1a7" + noise + "2a41a79a0", "4");
        }
        if (name == "quotation")
        {
            foreach (int count in new[] { 192, 193 })
                Check("@4Q" + string.Concat(Enumerable.Repeat("1a7", count)) +
                      string.Concat(Enumerable.Repeat("2a7", count)) + "9a0", count == 192 ? "1" : "X");
        }
        Check("A normal answer with 1a7 and 9a0.");
        Check("@0Z1a79a0");
        foreach (var other in new[] { "1C", "1R", "1A", "1V", "1G", "1B", "1P", "1D", "1L",
                                      "2R", "2F", "2S", "2E", "2P", "2T", "2L", "2M", "2K",
                                      "3E", "3R", "3C", "3I", "3A", "3T", "3L", "3P",
                                      "4C", "4G", "4N", "4U", "4E", "4F", "4Q" })
            if (other != tag) Check($"@{other}1a79a0");
        Check($"@{tag}1a!9a0");
        Check($"@{tag}1z79a0");
        Check($"@{tag}8a09a0");
    }
}
