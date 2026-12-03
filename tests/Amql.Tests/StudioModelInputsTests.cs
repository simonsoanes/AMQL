using System.Text.Json;
using Amql.Gui.Services;
using Amql.Vindex3;
using Xunit;

namespace Amql.Tests;

/// <summary>The input types Studio shows beside a model's kind: text, then what each
/// perception component of its graph declares.</summary>
public class StudioModelInputsTests
{
    private static Component Text() => new() { Id = "target", Role = ComponentRole.PrimaryText, SourceArtifact = "model", NumLayers = 2, HiddenSize = 64 };

    private static Component Perceives(string id, string modality) => new()
    {
        Id = id, Role = ComponentRole.Perception, SourceArtifact = id, NumLayers = 2, HiddenSize = 64,
        Perception = JsonSerializer.SerializeToElement(new { modality, transform = new { kind = "encoder" } }),
    };

    private static SystemGraph Graph(params Component[] components) =>
        new() { Schema = SystemGraph.CurrentSchema, Components = components.ToList(), Objects = [], Edges = [] };

    [Fact]
    public void A_Text_Model_Takes_Text_Only() =>
        Assert.Equal(["text"], ModelInputs.Of(Graph(Text())));

    [Fact]
    public void Each_Perception_Component_Adds_Its_Modality_Once_In_Order() =>
        Assert.Equal(["text", "image", "audio", "video"],
            ModelInputs.Of(Graph(Text(), Perceives("video", "Video"), Perceives("vision", "image"),
                Perceives("audio", "audio"), Perceives("vision2", "image"))));

    [Fact]
    public void A_Perception_Component_Without_A_Modality_Adds_Nothing()
    {
        var bare = new Component { Id = "vision", Role = ComponentRole.Perception, SourceArtifact = "v", NumLayers = 1, HiddenSize = 8 };
        Assert.Equal(["text"], ModelInputs.Of(Graph(Text(), bare)));
    }
}
