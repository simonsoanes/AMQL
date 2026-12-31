using System.Runtime.CompilerServices;
using System.Text.RegularExpressions;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// The prebuilt-library cache keys a library by a hash of its sources, so a source missing from the cache's
/// list lets a library built without it be fetched for a tree that has it.
/// </summary>
public sealed class NativeSourceListTests
{
    [Theory]
    [InlineData("binary-cache.sh", "^sources=.*$")]
    [InlineData("binary-cache.ps1", @"^\$Sources\s*=\s*@\([^)]*\)")]
    [InlineData("build-cuda.cmd", "^set AMQL_CUDA_SOURCES=.*$")]
    public void Every_List_Names_The_Sources_The_Linux_Build_Compiles(string file, string list)
    {
        var built = Listed("build-cuda.sh", "^AMQL_CUDA_SOURCES=.*$");
        Assert.Contains("amql_engine.cu", built);
        Assert.Equal(built, Listed(file, list));
    }

    private static SortedSet<string> Listed(string file, string list, [CallerFilePath] string here = "")
    {
        string text = File.ReadAllText(Path.Combine(Path.GetDirectoryName(here)!, "..", "..", "native", "amql_cuda", file));
        var match = Regex.Match(text, list, RegexOptions.Multiline);
        Assert.True(match.Success, $"{file} has no source list");
        return new(Regex.Matches(match.Value, @"\w+\.cu\b").Select(m => m.Value), StringComparer.Ordinal);
    }
}
