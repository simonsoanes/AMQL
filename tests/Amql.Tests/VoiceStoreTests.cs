using Amql.Server;

namespace Amql.Tests;

public class VoiceStoreTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "amql-voices-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        if (Directory.Exists(_dir))
        {
            Directory.Delete(_dir, recursive: true);
        }
    }

    [Fact]
    public void A_Voice_Keeps_Its_Speed_And_Is_Found_By_Alias()
    {
        var store = new VoiceStore(_dir);
        var added = store.Add("cori", [1, 2, 3], ".wav", null, ["en_GB-cori-medium"]);
        Assert.Equal(1, added.Speed);
        Assert.Equal(1.1, store.SetSpeed("en_GB-cori-medium", 1.1)!.Speed);
        var read = store.Resolve("cori")!;
        Assert.Equal(1.1, read.Speed);
        Assert.Equal(["en_GB-cori-medium"], read.Aliases);
        Assert.Equal(1.1, read.ToJson()["speed"]!.GetValue<double>());
        Assert.Null(store.SetSpeed("nobody", 1.1));
        Assert.Throws<ApiException>(() => store.SetSpeed("cori", 9));
    }

    [Fact]
    public void A_Voice_Written_Before_Speeds_Reads_As_Its_Own_Pace()
    {
        Directory.CreateDirectory(Path.Combine(_dir, "old"));
        File.WriteAllBytes(Path.Combine(_dir, "old", "reference.wav"), [1]);
        File.WriteAllText(Path.Combine(_dir, "old", "voice.json"),
            """{"name":"old","aliases":[],"transcript":null,"reference":"reference.wav","created":"2026-12-19T14:10:05.2286845Z"}""");
        Assert.Equal(1, new VoiceStore(_dir).Resolve("old")!.Speed);
    }
}
