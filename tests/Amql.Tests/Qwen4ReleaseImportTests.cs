using System.Text.Json.Nodes;
using Amql.Hf;
using Amql.Safetensors;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// The released Qwen4 (Qwen4-35B-A3B) names the family <c>qwen4_moe</c> /
/// <c>qwen4_moe_text</c>, nests the text config under <c>text_config</c> and puts
/// the decoder under <c>model.language_model.</c>; its tensors are otherwise the
/// preview's. The tiny preview fixture rewritten in that form must import and
/// give the same transformers logits.
/// </summary>
public class Qwen4ReleaseImportTests
{
    private static string Zoo => Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo");

    internal static string ReleaseShaped(TempDir dir, string family = "qwen4_exp-tiny")
    {
        string src = Path.Combine(Zoo, family), dst = Path.Combine(dir.Path, "release");
        Directory.CreateDirectory(dst);
        var text = JsonNode.Parse(File.ReadAllText(Path.Combine(src, "config.json")))!.AsObject();
        text["model_type"] = "qwen4_moe_text";
        text.Remove("architectures");
        var root = new JsonObject
        {
            ["architectures"] = new JsonArray("Qwen4MoeForConditionalGeneration"),
            ["model_type"] = "qwen4_moe",
            ["tie_word_embeddings"] = text["tie_word_embeddings"]?.DeepClone() ?? false,
            ["text_config"] = text,
        };
        File.WriteAllText(Path.Combine(dst, "config.json"), root.ToJsonString());
        var tensors = new List<TensorPayload>();
        using (var st = SafetensorsFile.Open(Path.Combine(src, "model.safetensors")))
        {
            foreach (var name in st.TensorNames)
            {
                var info = st.GetTensor(name);
                string renamed = name.StartsWith("model.", StringComparison.Ordinal) ? "model.language_model." + name["model.".Length..] : name;
                tensors.Add(new TensorPayload { Name = renamed, Dtype = info.Dtype, Shape = info.Shape.ToArray(), Data = st.ReadBytes(name) });
            }
        }
        SafetensorsWriter.Write(Path.Combine(dst, "model.safetensors"), tensors);
        return dst;
    }

    [Fact]
    public void Release_Names_Import_And_Match_The_Preview_Golden()
    {
        using var dir = new TempDir();
        string containerDir = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(ReleaseShaped(dir), containerDir, "qwen4-release",
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        var (ids, golden) = ArchZooTests.Golden("qwen4_exp-tiny");
        var got = ArchZooTests.RunPrefill(containerDir, ids);
        Assert.Equal(golden.Length, got.Length);
        for (int t = 0; t < golden.Length; t++)
        {
            for (int i = 0; i < golden[t].Length; i++)
            {
                Assert.True(Math.Abs(got[t][i] - golden[t][i]) < 2e-3,
                    $"position {t} logit {i}: transformers {golden[t][i]}, release-named import {got[t][i]}");
            }
        }
    }

    /// <summary>A checkpoint whose tokenizer is code keeps a <c>tokenizer.json</c> and a Jinja
    /// template in a folder of their own; the container takes them from there.</summary>
    [Fact]
    public void A_Tokenizer_In_Its_Own_Folder_Travels_With_The_Container()
    {
        using var dir = new TempDir();
        string checkpoint = ReleaseShaped(dir);
        string compat = Path.Combine(checkpoint, "tokenizer-compat");
        Directory.CreateDirectory(compat);
        File.WriteAllText(Path.Combine(compat, "tokenizer.json"), "{\"model\":{}}");
        File.WriteAllText(Path.Combine(compat, "chat_template.jinja"), "{{ messages }}");
        File.WriteAllText(Path.Combine(checkpoint, "tokenizer_config.json"), "{\"tokenizer_class\":\"CodeOnly\"}");
        File.WriteAllText(Path.Combine(compat, "tokenizer_config.json"), "{\"tokenizer_class\":\"PreTrainedTokenizerFast\"}");
        string containerDir = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(checkpoint, containerDir, "qwen4-release",
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        Assert.True(File.Exists(Path.Combine(containerDir, "tokenizer.json")));
        Assert.Equal("{{ messages }}", File.ReadAllText(Path.Combine(containerDir, "chat_template.jinja")));
        Assert.Contains("PreTrainedTokenizerFast", File.ReadAllText(Path.Combine(containerDir, "tokenizer_config.json")));
    }
}
