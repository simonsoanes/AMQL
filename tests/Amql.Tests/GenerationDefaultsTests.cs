using Amql.Server;

namespace Amql.Tests;

public class GenerationDefaultsTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("amql-gendefaults-").FullName;

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    private void Write(string json) => File.WriteAllText(Path.Combine(_dir, "generation_config.json"), json);

    [Fact]
    public void FillsSamplingTheModelShips()
    {
        Write("""{"do_sample": true, "temperature": 0.7, "top_k": 20, "top_p": 0.95, "eos_token_id": [1, 2]}""");
        var d = GenerationDefaults.Fill(new ModelDefaults(), _dir);
        Assert.Equal(0.7f, d.Temperature);
        Assert.Equal(0.95f, d.TopP);
        Assert.Equal(20, d.TopK);
    }

    [Fact]
    public void ConfiguredValuesWin()
    {
        Write("""{"temperature": 1.0, "top_k": 20, "top_p": 0.95}""");
        var d = GenerationDefaults.Fill(new ModelDefaults(TopP: 0.8f, TopK: 0) { ThinkingBudget = 512 }, _dir);
        Assert.Equal(1.0f, d.Temperature);
        Assert.Equal(0.8f, d.TopP);
        Assert.Equal(0, d.TopK);
        Assert.Equal(512, d.ThinkingBudget);
    }

    [Fact]
    public void GreedyOrMissingConfigChangesNothing()
    {
        Assert.Equal(new ModelDefaults(), GenerationDefaults.Fill(new ModelDefaults(), _dir));
        Write("""{"do_sample": false, "temperature": 0.6, "top_p": 0.9}""");
        Assert.Equal(new ModelDefaults(), GenerationDefaults.Fill(new ModelDefaults(), _dir));
    }
}
