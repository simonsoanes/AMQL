using System.Text.Json;
using Amql.Inference;
using Amql.Vindex3;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// Which KV cache format an engine stores when nobody names one: the format its container records it was tuned
/// with, and FP16 where the container records none. A format that was asked for wins over the container's, and a
/// cluster's plan over both.
/// </summary>
public class KvFormatChoiceTests
{
    private static Vindex3Index Index(string? quantisation) => new()
    {
        Version = Vindex3Index.CurrentSchema, Model = "m", Family = "f", HiddenSize = 16, NumLayers = 1,
        Extra = quantisation is null ? null : new Dictionary<string, JsonElement>
        {
            ["quantisation"] = JsonDocument.Parse(quantisation).RootElement.Clone(),
        },
    };

    [Theory]
    [InlineData("""{"format":"nvfp4","kv_format":"nvfp4"}""", "nvfp4")]
    [InlineData("""{"kv_format":"FP4"}""", "nvfp4")]
    [InlineData("""{"kv_format":"fp16"}""", "fp16")]
    [InlineData("""{"kv_format":"f32"}""", "f32")]
    [InlineData("""{"format":"nvfp4"}""", null)]          // 4-bit weights say nothing about the cache
    [InlineData("""{"kv_format":"sevenbit"}""", null)]    // a format this build does not know
    [InlineData("""{"kv_format":4}""", null)]
    [InlineData("""["kv_format"]""", null)]
    [InlineData(null, null)]
    public void A_container_records_the_format_it_was_tuned_with(string? quantisation, string? expected)
    {
        Assert.Equal(expected, Planner.TunedKvFormat(Index(quantisation)));
    }

    [Theory]
    [InlineData(null, null, null, "fp16")]
    [InlineData(null, null, "nvfp4", "nvfp4")]       // nobody asked: the container's
    [InlineData(null, "fp16", "nvfp4", "fp16")]      // asked for: over the container's
    [InlineData("f32", "fp16", "nvfp4", "f32")]      // a cluster's plan: over both
    public void The_format_asked_for_wins_then_the_containers_then_fp16(string? planned, string? asked, string? tuned, string expected)
    {
        Assert.Equal(expected, GpuEngine.ResolveKvFormat(planned, asked, tuned));
    }
}
