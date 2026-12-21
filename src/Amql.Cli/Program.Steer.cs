using System.Globalization;
using Amql.Inference;

namespace Amql.Cli;

// ── --steer and --cap: residual steering for generate and chat ──────────────
//
// docs/persona-vectors.md, section 5: try a persona (or any direction) by hand, and run the assistant-axis cap.
//   --steer <file>          a steering file (amql-steer-v1), a persona vectors.safetensors (<file>:<trait> for one of
//                           several) or a probe file (amql-probe-v1)
//   --steer-scale <a>       the addends' scale (vectors: gap units; probe: raw units; a steering file's own scales
//                           are multiplied by it); default 1
//   --steer-taps <list>     the taps to add at, for a vectors or probe file: 3,5,7 or 3-7 (visits from 0)
//   --steer-rows all|response   which rows a vectors or probe file's addends change (default all)
//   --cap <file>            a steering file of clamps (the cap), applied after any --steer ops at the same tap

internal static partial class Program
{
    /// <summary>The steering the command's options ask for, or null when none do.</summary>
    internal static ResidualSteering? SteeringOption(string[] args)
    {
        string? steer = OptionValue(args, "--steer");
        string? cap = OptionValue(args, "--cap");
        string? scaleText = OptionValue(args, "--steer-scale");
        string? tapsText = OptionValue(args, "--steer-taps");
        string? rowsText = OptionValue(args, "--steer-rows");
        if (steer is null && (scaleText ?? tapsText ?? rowsText) is not null)
        {
            throw new CliException("--steer-scale, --steer-taps and --steer-rows go with --steer <file>");
        }
        if (steer is null && cap is null)
        {
            return null;
        }
        try
        {
            ResidualSteering? result = null;
            if (steer is not null)
            {
                float scale = 1f;
                if (scaleText is not null && (!float.TryParse(scaleText, NumberStyles.Float, CultureInfo.InvariantCulture, out scale) || !float.IsFinite(scale)))
                {
                    throw new CliException($"--steer-scale {scaleText}: not a number");
                }
                bool? response = rowsText switch
                {
                    null => null,
                    "all" => false,
                    "response" => true,
                    _ => throw new CliException($"--steer-rows {rowsText}: all or response"),
                };
                result = ResidualSteeringFile.Load(steer, new ResidualSteeringFile.Options(TapList(tapsText), scale, null, response));
            }
            if (cap is not null)
            {
                var clamps = ResidualSteeringFile.Load(cap);
                if (clamps.Addends.Any())
                {
                    throw new CliException($"--cap {cap}: a cap is clamps only; give addends with --steer");
                }
                result = result is null ? clamps : result.Then(clamps);
            }
            Console.WriteLine($"steering:  {DescribeSteering(result!)}");
            return result;
        }
        catch (Exception e) when (e is ArgumentException or FormatException or NotSupportedException or FileNotFoundException)
        {
            throw new CliException(e.Message);
        }
    }

    /// <summary>One line: the addends and clamps, by tap.</summary>
    internal static string DescribeSteering(ResidualSteering steering)
    {
        static string Taps(IEnumerable<ResidualOp> ops) => string.Join(",", ops.Select(o => o.Tap).Distinct().Order());
        var parts = new List<string>();
        var adds = steering.Addends.ToList();
        if (adds.Count > 0)
        {
            double norm = adds.Max(a => Math.Sqrt(a.Scaled().Sum(v => (double)v * v)));
            parts.Add($"{adds.Count} addend{(adds.Count == 1 ? "" : "s")} at tap {Taps(adds)} (largest |a·v| {norm:G3})" +
                      (adds.Any(a => a.ResponseOnly) ? ", response rows" : ""));
        }
        var clamps = steering.Clamps.ToList();
        if (clamps.Count > 0)
        {
            parts.Add($"{clamps.Count} clamp{(clamps.Count == 1 ? "" : "s")} at tap {Taps(clamps)}" +
                      (clamps.Any(c => c.ResponseOnly) ? ", response rows" : ""));
        }
        return string.Join("; ", parts);
    }

    /// <summary>"3,5,7" or "3-7" or a mix; null for none.</summary>
    internal static int[]? TapList(string? text)
    {
        if (text is null)
        {
            return null;
        }
        var taps = new List<int>();
        foreach (var part in text.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries))
        {
            int dash = part.IndexOf('-', 1);
            if (dash > 0 && int.TryParse(part[..dash], CultureInfo.InvariantCulture, out int a) &&
                int.TryParse(part[(dash + 1)..], CultureInfo.InvariantCulture, out int b) && a <= b)
            {
                taps.AddRange(Enumerable.Range(a, b - a + 1));
            }
            else if (int.TryParse(part, CultureInfo.InvariantCulture, out int t))
            {
                taps.Add(t);
            }
            else
            {
                throw new CliException($"--steer-taps {text}: taps are numbers or ranges, such as 3,5 or 3-7");
            }
        }
        if (taps.Count == 0 || taps.Distinct().Count() != taps.Count)
        {
            throw new CliException($"--steer-taps {text}: no taps, or one named twice");
        }
        return taps.ToArray();
    }
}
