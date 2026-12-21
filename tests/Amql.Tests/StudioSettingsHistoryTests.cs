using Amql.Gui.Services;

namespace Amql.Tests;

/// <summary>
/// Studio's history of configurations (src/Amql.Gui/Services/SettingsHistory.cs, compiled into this project): record,
/// the newest-entry dedupe, the cap, stepping, an edit after stepping back, a damaged file, deep copies, the file.
/// </summary>
public sealed class StudioSettingsHistoryTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "amql-studio-history-" + Guid.NewGuid().ToString("N"));

    public StudioSettingsHistoryTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try
        {
            Directory.Delete(_dir, recursive: true);
        }
        catch (IOException)
        {
        }
    }

    public sealed class Config
    {
        public string Name { get; set; } = "";
        public int Steps { get; set; }
        public List<string> Files { get; set; } = new();
    }

    private string PathOf(string name = "history.json") => Path.Combine(_dir, name);

    private static readonly DateTime At = new(2026, 12, 20, 14, 2, 0);

    [Fact]
    public void Empty_HasNothingToShow()
    {
        var h = new SettingsHistory<Config>(PathOf());
        Assert.Equal(0, h.Count);
        Assert.Equal(-1, h.Index);
        Assert.Null(h.Current);
        Assert.False(h.CanEarlier);
        Assert.False(h.CanLater);
        Assert.Null(h.Earlier());
        Assert.Null(h.Later());
        Assert.Equal("No history yet", h.Describe());
    }

    [Fact]
    public void Record_AppendsAsNewest_MovesToIt_AndDescribesIt()
    {
        var h = new SettingsHistory<Config>(PathOf());
        Assert.True(h.Record(new Config { Name = "a", Steps = 1 }, "edited", At));
        Assert.True(h.Record(new Config { Name = "b", Steps = 2 }, "started run x", At.AddMinutes(1)));
        Assert.Equal(2, h.Count);
        Assert.Equal(1, h.Index);
        Assert.Equal("b", h.Current!.Value.Name);
        Assert.Equal("started run x", h.Current.What);
        Assert.Equal("2 of 2 · started run x · 2026-12-20 14:03", h.Describe());
        Assert.Equal(new[] { "a", "b" }, h.Entries.Select(e => e.Value.Name));
    }

    [Fact]
    public void Record_SameAsNewest_ChangesNothing()
    {
        var h = new SettingsHistory<Config>(PathOf());
        h.Record(new Config { Name = "a" }, "edited");
        Assert.False(h.Record(new Config { Name = "a" }, "started run a"));
        Assert.Equal(1, h.Count);
        Assert.Equal("edited", h.Current!.What);
        // Equal to an older entry is not equal to the newest: it is recorded.
        h.Record(new Config { Name = "b" }, "edited");
        Assert.True(h.Record(new Config { Name = "a" }, "edited"));
        Assert.Equal(3, h.Count);
    }

    [Fact]
    public void Record_TrimsToCapacity_DroppingTheOldest()
    {
        var h = new SettingsHistory<Config>(PathOf(), capacity: 3);
        for (int i = 0; i < 5; i++)
        {
            h.Record(new Config { Steps = i }, "edited");
        }
        Assert.Equal(3, h.Count);
        Assert.Equal(new[] { 2, 3, 4 }, h.Entries.Select(e => e.Value.Steps));
        Assert.Equal(2, h.Index);
        var again = new SettingsHistory<Config>(PathOf(), capacity: 3);
        Assert.Equal(new[] { 2, 3, 4 }, again.Entries.Select(e => e.Value.Steps));
    }

    [Fact]
    public void Earlier_AndLater_StepWithoutRecording()
    {
        var h = new SettingsHistory<Config>(PathOf());
        for (int i = 1; i <= 3; i++)
        {
            h.Record(new Config { Steps = i }, $"started run {i}", At);
        }
        Assert.True(h.CanEarlier);
        Assert.False(h.CanLater);
        Assert.Equal(2, h.Earlier()!.Value.Steps);
        Assert.Equal(1, h.Earlier()!.Value.Steps);
        Assert.Null(h.Earlier());
        Assert.Equal(0, h.Index);
        Assert.False(h.CanEarlier);
        Assert.Equal("1 of 3 · started run 1 · 2026-12-20 14:02", h.Describe());
        Assert.Equal(2, h.Later()!.Value.Steps);
        Assert.Equal(3, h.Later()!.Value.Steps);
        Assert.Null(h.Later());
        Assert.Equal(3, h.Count);
        h.MoveTo(-5);
        Assert.Equal(0, h.Index);
        h.MoveTo(99);
        Assert.Equal(2, h.Index);
    }

    [Fact]
    public void EditAfterSteppingBack_AppendsANewNewest_NeverRewritesTheOldEntry()
    {
        var h = new SettingsHistory<Config>(PathOf());
        h.Record(new Config { Name = "first" }, "started run first");
        h.Record(new Config { Name = "second" }, "started run second");
        var loaded = h.Earlier()!.Value;
        loaded.Name = "first, changed";
        Assert.True(h.Record(loaded, "edited"));
        Assert.Equal(3, h.Count);
        Assert.Equal(2, h.Index);
        Assert.Equal(new[] { "first", "second", "first, changed" }, h.Entries.Select(e => e.Value.Name));
    }

    [Fact]
    public void Entries_AreDeepCopies()
    {
        var h = new SettingsHistory<Config>(PathOf());
        var live = new Config { Name = "a", Files = { "x.csv" } };
        h.Record(live, "edited");
        live.Name = "changed";
        live.Files.Add("y.csv");
        Assert.Equal("a", h.Current!.Value.Name);
        Assert.Equal(new[] { "x.csv" }, h.Current.Value.Files);
        // What is handed out is a copy too.
        var handed = h.Current.Value;
        handed.Files.Clear();
        Assert.Equal(new[] { "x.csv" }, h.Current.Value.Files);
        Assert.Equal(new[] { "x.csv" }, h.Entries[0].Value.Files);
    }

    [Fact]
    public void Saved_AndLoadedAgain_AtTheNewest()
    {
        var h = new SettingsHistory<Config>(PathOf());
        h.Record(new Config { Name = "a" }, "edited", At);
        h.Record(new Config { Name = "b", Files = { "f" } }, "started run b", At.AddHours(1));
        h.Earlier();
        Assert.False(File.Exists(PathOf() + ".tmp"));
        var again = new SettingsHistory<Config>(PathOf());
        Assert.Equal(2, again.Count);
        Assert.Equal(1, again.Index);
        Assert.Equal("b", again.Current!.Value.Name);
        Assert.Equal(new[] { "f" }, again.Current.Value.Files);
        Assert.Equal("started run b", again.Current.What);
        Assert.Equal(At.AddHours(1), again.Current.Time);
    }

    [Theory]
    [InlineData("")]
    [InlineData("{ not json")]
    [InlineData("[1, 2, 3]")]
    [InlineData("{ \"entries\": 5 }")]
    public void DamagedFile_IsAnEmptyHistory(string text)
    {
        File.WriteAllText(PathOf(), text);
        var h = new SettingsHistory<Config>(PathOf());
        Assert.Equal(0, h.Count);
        Assert.True(h.Record(new Config { Name = "a" }, "edited"));
        Assert.Equal(1, new SettingsHistory<Config>(PathOf()).Count);
    }

    [Fact]
    public void DamagedEntry_IsLeftOut_TheRestLoad()
    {
        File.WriteAllText(PathOf(), """
            { "version": 1, "entries": [
              { "time": "2026-12-20T14:02:00", "what": "edited", "value": { "name": "a", "steps": 1 } },
              { "time": "2026-12-20T14:03:00", "what": "edited", "value": { "name": "b", "steps": "many" } },
              "junk",
              { "time": "never", "what": "started run c", "value": { "name": "c", "steps": 3 } }
            ] }
            """);
        var h = new SettingsHistory<Config>(PathOf());
        Assert.Equal(new[] { "a", "c" }, h.Entries.Select(e => e.Value.Name));
        Assert.Equal(DateTime.MinValue, h.Current!.Time);
    }

    [Fact]
    public void UnwritableFolder_KeepsTheHistoryInMemory()
    {
        // A path under an existing file cannot be created.
        string file = PathOf("plain.txt");
        File.WriteAllText(file, "x");
        var h = new SettingsHistory<Config>(Path.Combine(file, "history.json"));
        Assert.True(h.Record(new Config { Name = "a" }, "edited"));
        Assert.Equal(1, h.Count);
    }

    [Fact]
    public void IsCurrent_AndIsNewest_CompareAsJson()
    {
        var h = new SettingsHistory<Config>(PathOf());
        Assert.False(h.IsCurrent(new Config()));
        h.Record(new Config { Name = "a" }, "edited");
        h.Record(new Config { Name = "b" }, "edited");
        h.Earlier();
        Assert.True(h.IsCurrent(new Config { Name = "a" }));
        Assert.False(h.IsNewest(new Config { Name = "a" }));
        Assert.True(h.IsNewest(new Config { Name = "b" }));
    }
}
