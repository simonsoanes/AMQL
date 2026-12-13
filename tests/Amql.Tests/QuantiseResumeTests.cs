using Amql.Hf;
using Amql.Merge;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// A quantise run stopped part way carries on when run again into the same
/// folder: the weights it rounded are read back, not rounded again, and the
/// finished container is the one an unbroken run writes, byte for byte. A rerun
/// with other settings, or into a finished container, is refused. Rounding to
/// nearest, so no GPU is needed.
/// </summary>
public class QuantiseResumeTests
{
    private static string Zoo => Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo");

    private static string Encode(TempDir dir)
    {
        string containerDir = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Path.Combine(Zoo, "qwen3_5-gdn"), containerDir, "qwen3_5-gdn",
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        return containerDir;
    }

    private static QuantiseOptions Nearest(Fp4Format format = Fp4Format.Nvfp4, CancellationToken cancel = default, Action<string>? rounded = null) =>
        new(format) { Rounding = Fp4Rounding.Nearest, Cancel = cancel, Rounded = rounded };

    /// <summary>Runs into <paramref name="outDir"/> and stops once <paramref name="after"/> weights are rounded.</summary>
    private static void Stop(string source, string outDir, int after)
    {
        using var stop = new CancellationTokenSource();
        int n = 0;
        Assert.ThrowsAny<OperationCanceledException>(() => QuantiseContainer.Transform(source, outDir,
            Nearest(cancel: stop.Token, rounded: _ => { if (++n == after) stop.Cancel(); })));
        Assert.Equal(after, n);
        Assert.True(Directory.Exists(Path.Combine(outDir, QuantiseProgress.DirName)));
        Assert.False(File.Exists(Path.Combine(outDir, "index.json")));
    }

    private static Dictionary<string, byte[]> Files(string dir) =>
        Directory.EnumerateFiles(dir, "*", SearchOption.AllDirectories)
            .ToDictionary(f => Path.GetRelativePath(dir, f).Replace('\\', '/'), File.ReadAllBytes);

    [Fact]
    public void A_Stopped_Run_Carries_On_To_The_Container_An_Unbroken_Run_Writes()
    {
        using var dir = new TempDir();
        string source = Encode(dir);
        string whole = Path.Combine(dir.Path, "whole"), broken = Path.Combine(dir.Path, "broken");
        var report = QuantiseContainer.Transform(source, whole, Nearest());
        Assert.True(report.Quantised > 4);

        Stop(source, broken, after: 3);
        // A saved weight damaged on disk is rounded again, not read.
        var saved = Directory.EnumerateFiles(Path.Combine(broken, QuantiseProgress.DirName, "weights"), "*.seg", SearchOption.AllDirectories).ToList();
        Assert.Equal(3, saved.Count);
        File.WriteAllBytes(saved[0], new byte[10]);

        int again = 0;
        var carried = QuantiseContainer.Transform(source, broken, Nearest(rounded: _ => again++));
        Assert.Equal(report.Quantised - 2, again);
        Assert.Equal(report.Quantised, carried.Quantised);
        Assert.Equal(report.Kept, carried.Kept);
        Assert.Equal(report.BytesAfter, carried.BytesAfter);
        Assert.Contains(carried.Notes, n => n.Contains("carried on", StringComparison.Ordinal));

        Assert.False(Directory.Exists(Path.Combine(broken, QuantiseProgress.DirName)));
        var want = Files(whole);
        var got = Files(broken);
        Assert.Equal(want.Keys.Order(), got.Keys.Order());
        foreach (var (name, bytes) in want)
        {
            Assert.True(bytes.AsSpan().SequenceEqual(got[name]), $"{name} differs from the unbroken run's");
        }
    }

    [Fact]
    public void A_Run_Stopped_Twice_Still_Carries_On()
    {
        using var dir = new TempDir();
        string source = Encode(dir);
        string whole = Path.Combine(dir.Path, "whole"), broken = Path.Combine(dir.Path, "broken");
        var report = QuantiseContainer.Transform(source, whole, Nearest());
        Stop(source, broken, after: 2);
        Stop(source, broken, after: 2);
        int again = 0;
        QuantiseContainer.Transform(source, broken, Nearest(rounded: _ => again++));
        Assert.Equal(report.Quantised - 4, again);
        Assert.Equal(File.ReadAllText(Path.Combine(whole, "index.json")), File.ReadAllText(Path.Combine(broken, "index.json")));
    }

    [Fact]
    public void A_Rerun_With_Other_Settings_Or_Into_A_Finished_Container_Is_Refused()
    {
        using var dir = new TempDir();
        string source = Encode(dir);
        string broken = Path.Combine(dir.Path, "broken"), whole = Path.Combine(dir.Path, "whole");
        Stop(source, broken, after: 1);
        var other = Assert.Throws<MergeException>(() => QuantiseContainer.Transform(source, broken, Nearest(Fp4Format.Mxfp4)));
        Assert.Contains("format", other.Message);
        // The stopped run is left as it was, and still carries on.
        QuantiseContainer.Transform(source, broken, Nearest());

        QuantiseContainer.Transform(source, whole, Nearest());
        var finished = Assert.Throws<MergeException>(() => QuantiseContainer.Transform(source, whole, Nearest()));
        Assert.Contains("finished", finished.Message);

        string stranger = Path.Combine(dir.Path, "stranger");
        Directory.CreateDirectory(stranger);
        File.WriteAllText(Path.Combine(stranger, "notes.txt"), "mine");
        var full = Assert.Throws<MergeException>(() => QuantiseContainer.Transform(source, stranger, Nearest()));
        Assert.Contains("not empty", full.Message);
    }
}
