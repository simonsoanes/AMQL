using System.Runtime.CompilerServices;
using System.Text.RegularExpressions;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// Every kernel the engine starts with <c>launch()</c> (native/amql_cuda/amql_engine.h) may start before the one ahead of
/// it has finished, and has to wait for it itself. One that does not is a race that a fast GPU hides: the recurrence's
/// history advance overwrote what the convolution before it was reading, on a DGX Spark, in prompts of a few rows past 8.
/// </summary>
public sealed class DependentLaunchTests
{
    [Fact]
    public void Every_Kernel_Launched_Early_Waits_For_The_One_Before()
    {
        string native = Path.Combine(Path.GetDirectoryName(Here())!, "..", "..", "native", "amql_cuda");
        if (!Directory.Exists(native))
        {
            return;   // built elsewhere: the sources are not here
        }
        int seen = 0;
        var without = new List<string>();
        foreach (string file in Directory.GetFiles(native, "*.cu"))
        {
            string text = File.ReadAllText(file);
            foreach (Match launch in Regex.Matches(text, @"(?<![\w<])launch\s*\(\s*(\w+)").DistinctBy(m => m.Groups[1].Value))
            {
                string name = launch.Groups[1].Value;
                var kernel = Regex.Match(text, @"__global__[^;{}]*?\b" + name + @"\s*\(");
                if (!kernel.Success)
                {
                    continue;   // a kernel passed on by a helper, seen where it is named
                }
                seen++;
                if (!Body(text, kernel.Index + kernel.Length).Contains("pdl_"))
                {
                    without.Add($"{Path.GetFileName(file)}: {name}");
                }
            }
        }
        Assert.True(seen > 40, $"only {seen} kernels found: has launch() changed?");
        Assert.True(without.Count == 0, "launched without pdl_enter() or pdl_wait(): " + string.Join(", ", without));
    }

    private static string Body(string text, int from)
    {
        int start = text.IndexOf('{', from), depth = 0;
        for (int i = start; i < text.Length; i++)
        {
            depth += text[i] == '{' ? 1 : text[i] == '}' ? -1 : 0;
            if (depth == 0)
            {
                return text[start..i];
            }
        }
        return text[start..];
    }

    private static string Here([CallerFilePath] string path = "") => path;
}
