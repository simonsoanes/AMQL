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
    public void Omitted_Voice_Requires_A_Sole_Voice_Or_A_Default()
    {
        var store = new VoiceStore(_dir);
        Assert.Null(store.ResolveDefault());
        store.Add("cori", [1], ".wav", null, []);
        Assert.Equal("cori", store.ResolveDefault()!.Name);
        store.Add("other", [2], ".wav", null, []);
        Assert.Null(store.ResolveDefault());
        store.Add("third", [3], ".wav", null, ["Default"]);
        Assert.Equal("third", store.ResolveDefault()!.Name);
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
    public void A_Voice_Keeps_Its_Credit_And_An_Update_Changes_Only_What_It_Names()
    {
        var store = new VoiceStore(_dir);
        store.Add("jenny", [1, 2, 3], ".wav", null, ["en_GB-jenny_dioco-medium"], 1.1,
            new VoiceCredit("Jenny (Dioco)", "attribution required", "https://github.com/dioco-group/jenny-tts-dataset"));
        var read = store.Resolve("en_GB-jenny_dioco-medium")!;
        Assert.Equal("Jenny (Dioco)", read.Credit!.Attribution);
        Assert.Equal("attribution required", read.ToJson()["license"]!.GetValue<string>());
        var updated = store.Update("jenny", null, new VoiceCredit(null, "see the source", null))!;
        Assert.Equal(("Jenny (Dioco)", "see the source", "https://github.com/dioco-group/jenny-tts-dataset", 1.1),
            (updated.Credit!.Attribution, updated.Credit.License, updated.Credit.Source, updated.Speed));
        Assert.Equal(1.2, store.Update("jenny", 1.2, null)!.Speed);
        Assert.Equal("Jenny (Dioco)", store.Resolve("jenny")!.Credit!.Attribution);
        Assert.Null(store.Add("own", [1], ".wav", null, [], 1, new VoiceCredit(null, null, null)).Credit);
        Assert.Null(store.Resolve("own")!.ToJson()["attribution"]);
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
