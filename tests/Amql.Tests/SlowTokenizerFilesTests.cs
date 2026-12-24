using System.Text.Json.Nodes;
using Amql.Hf;

namespace Amql.Tests;

public class SlowTokenizerFilesTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "amql-slow-tok-" + Guid.NewGuid().ToString("N"));

    public SlowTokenizerFilesTests() => Directory.CreateDirectory(_dir);

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    /// <summary>A byte-level BPE vocabulary: the 256 byte symbols, then the merges' results.</summary>
    private void WriteSlow(string tokenizerClass)
    {
        var vocab = new JsonObject();
        var bytes = Enumerable.Range('!', '~' - '!' + 1).Concat(Enumerable.Range('¡', '¬' - '¡' + 1)).Concat(Enumerable.Range('®', 'ÿ' - '®' + 1)).ToList();
        var symbols = new List<string>();
        int extra = 0;
        for (int b = 0; b < 256; b++)
        {
            symbols.Add(((char)(bytes.Contains(b) ? b : 256 + extra++)).ToString());
        }
        for (int i = 0; i < symbols.Count; i++)
        {
            vocab[symbols[i]] = i;
        }
        vocab["he"] = 256;
        vocab["ll"] = 257;
        vocab["hell"] = 258;
        vocab["hello"] = 259;
        File.WriteAllText(Path.Combine(_dir, "vocab.json"), vocab.ToJsonString());
        File.WriteAllText(Path.Combine(_dir, "merges.txt"), "#version: 0.2\nh e\nl l\nhe ll\nhell o\n");
        File.WriteAllText(Path.Combine(_dir, "tokenizer_config.json"), new JsonObject
        {
            ["tokenizer_class"] = tokenizerClass,
            ["added_tokens_decoder"] = new JsonObject
            {
                ["260"] = new JsonObject { ["content"] = "<|end|>", ["special"] = true },
            },
        }.ToJsonString());
    }

    [Fact]
    public void Slow_Files_Become_A_Tokenizer_That_Merges_And_Keeps_Its_Added_Tokens()
    {
        WriteSlow("Qwen2Tokenizer");
        Assert.True(SlowTokenizerFiles.HasOnlySlow(_dir));
        Assert.True(SlowTokenizerFiles.Write(_dir, _dir, out string? why), why);
        Assert.False(SlowTokenizerFiles.HasOnlySlow(_dir));
        var tokenizer = HfTokenizer.FromTokenizerFile(Path.Combine(_dir, "tokenizer.json"));
        Assert.Equal([259, 260], tokenizer.EncodeToIds("hello<|end|>").ToArray());
        Assert.Equal("hello<|end|>", tokenizer.Decode([259, 260]));
    }

    [Fact]
    public void A_Tokenizer_Class_Whose_Split_Pattern_Is_Not_Known_Is_Refused_With_The_Reason()
    {
        WriteSlow("SomeOtherTokenizer");
        Assert.Null(SlowTokenizerFiles.Convert(_dir, out string? why));
        Assert.Contains("SomeOtherTokenizer", why);
        Assert.False(File.Exists(Path.Combine(_dir, "tokenizer.json")));
    }
}
