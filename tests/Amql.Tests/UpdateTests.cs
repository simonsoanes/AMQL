using System.Text.Json;
using Amql.Server;

namespace Amql.Tests;

/// <summary>
/// The self-update request contract and the drain's idea of an inference path
/// (docs/cluster-update.md). The replace mechanism itself is exercised live against a
/// running server; these pin the parsing and the paths a drain refuses.
/// </summary>
public sealed class UpdateTests
{
    private static JsonElement Json(string s) => JsonDocument.Parse(s).RootElement.Clone();

    [Fact]
    public void A_Replace_Is_This_Server_Alone_Whatever_Its_Peers()
    {
        var peers = new[] { "http://10.0.0.3:8010" };
        Assert.Empty(UpdateRequest.Parse(Json("""{"mode":"replace","stage":"/s"}"""), null, peers).Nodes);
        Assert.Equal(peers, UpdateRequest.Parse(Json("""{"mode":"full","stage":"/s"}"""), null, peers).Nodes);
        Assert.Equal(new[] { "http://10.0.0.9:8010" },
            UpdateRequest.Parse(Json("""{"mode":"replace","stage":"/s","nodes":["http://10.0.0.9:8010"]}"""), null, peers).Nodes);
    }

    [Fact]
    public void Parse_Defaults()
    {
        var req = UpdateRequest.Parse(Json("{}"), null);
        Assert.Equal("full", req.Mode);
        Assert.Equal("main", req.Ref);
        Assert.Equal(10, req.DrainMinutes);
        Assert.Empty(req.Nodes);
        // No explicit stage: prep names it by the commit being built (never the running dir).
        Assert.Empty(req.Stage);
    }

    [Fact]
    public void Parse_Reads_Nodes_And_Settings()
    {
        var req = UpdateRequest.Parse(Json("""
            {"mode":"replace","stage":"/mnt/cluster/amql-new","ref":"dev","drain_minutes":5,
             "nodes":["http://a:8010","http://b:8010"]}
            """), "key");
        Assert.Equal("replace", req.Mode);
        Assert.Equal("/mnt/cluster/amql-new", req.Stage);
        Assert.Equal("dev", req.Ref);
        Assert.Equal(5, req.DrainMinutes);
        Assert.Equal(new[] { "http://a:8010", "http://b:8010" }, req.Nodes);
        Assert.Equal("key", req.ApiKey);
    }

    [Theory]
    [InlineData("""{"mode":"bogus"}""")]
    [InlineData("""{"drain_minutes":0}""")]
    [InlineData("""{"drain_minutes":1000}""")]
    public void Parse_Rejects_Bad_Input(string body)
    {
        Assert.Throws<ApiException>(() => UpdateRequest.Parse(Json(body), null));
    }

    [Theory]
    [InlineData("/v1/chat/completions", true)]
    [InlineData("/v1/responses", true)]
    [InlineData("/v1/decisions", true)]
    [InlineData("/v1/systemone", true)]
    [InlineData("/api/v1/decisions", true)]
    [InlineData("/v1/embeddings", true)]
    [InlineData("/v1/classify", true)]
    [InlineData("/v1/models", false)]
    [InlineData("/v1/models/x/load", false)]
    [InlineData("/health", false)]
    [InlineData("/amql/update", false)]
    [InlineData("/amql/status", false)]
    public void Inference_Paths(string path, bool inference)
    {
        Assert.Equal(inference, SelfUpdate.IsInferencePath(path));
        // Not draining: nothing is blocked, whatever the path.
        Assert.False(SelfUpdate.Blocks(path));
    }
}
