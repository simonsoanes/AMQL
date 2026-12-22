using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace Amql.Train;

/// <summary>A prompt of reward training: its tokens, its text as the data has it, and what the data expects of a
/// completion (one of the two, or neither with a scorer).</summary>
public sealed record RewardPrompt(int[] Tokens, string Text, string? Expect = null, string? ExpectRegex = null);

/// <summary>A completion to score: its text (without the stop token it ended on) and how many tokens were sampled.</summary>
public sealed record RewardItem(RewardPrompt Prompt, string Completion, int Tokens);

/// <summary>A reward could not be computed: the run pauses at the last finished step.</summary>
public sealed class RewardException(string message) : Exception(message);

/// <summary>Scores completions; higher is better. Throws <see cref="RewardException"/> when it cannot.</summary>
public interface IRewardSource
{
    double[] Score(IReadOnlyList<RewardItem> items);
}

/// <summary>
/// The built-in reward: 1 when the completion is what the data line expects, else 0, less the length penalty.
/// <c>"expect"</c> matches when the two are equal after trimming, folding every run of white space to one space and
/// ignoring case; <c>"expect_regex"</c> when the pattern (.NET, culture-invariant, case-sensitive) matches anywhere in
/// the completion.
/// </summary>
public sealed class ExpectReward : IRewardSource
{
    /// <summary>The longest one pattern may take over one completion; one that takes longer pauses the run (scoring it 0
    /// would make the reward depend on the machine's speed).</summary>
    public static readonly TimeSpan MatchTimeout = TimeSpan.FromSeconds(5);

    private readonly double _lengthPenalty;
    private readonly int _maxNew;
    private readonly Dictionary<string, Regex> _patterns = new(StringComparer.Ordinal);

    public ExpectReward(double lengthPenalty, int maxNewTokens)
    {
        _lengthPenalty = lengthPenalty;
        _maxNew = maxNewTokens;
    }

    public static Regex Pattern(string pattern) => new(pattern, RegexOptions.CultureInvariant, MatchTimeout);

    public static string Normalise(string text) =>
        string.Join(' ', text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)).ToUpperInvariant();

    public double[] Score(IReadOnlyList<RewardItem> items) => items.Select(item =>
    {
        bool right;
        if (item.Prompt.ExpectRegex is { } pattern)
        {
            if (!_patterns.TryGetValue(pattern, out var regex))
            {
                _patterns[pattern] = regex = Pattern(pattern);
            }
            try
            {
                right = regex.IsMatch(item.Completion);
            }
            catch (RegexMatchTimeoutException)
            {
                throw new RewardException($"the pattern {pattern} took over {MatchTimeout.TotalSeconds:F0} s on one completion: simplify it");
            }
        }
        else if (item.Prompt.Expect is { } expected)
        {
            right = Normalise(item.Completion) == Normalise(expected);
        }
        else
        {
            throw new InvalidOperationException("a prompt with no \"expect\" or \"expect_regex\" needs a scorer");
        }
        return (right ? 1.0 : 0.0) - _lengthPenalty * item.Tokens / _maxNew;
    }).ToArray();
}

/// <summary>
/// A scorer outside the process. Its command line is run by the system's shell once for each call (a step's
/// completions, or an evaluation's), in the current folder. It reads one JSON object a line on standard input,
/// <c>{"prompt": …, "completion": …}</c> in UTF-8, until the end of the input, and writes one finite number a line
/// (invariant culture), in the same order, then exits 0. Blank lines are passed over; anything it has to say goes to
/// standard error. Another exit code, another number of lines, a line that is not a finite number, or no end within
/// the time-out (it is then killed with its children) is a failure; it is not tried again.
/// </summary>
public sealed class CommandReward : IRewardSource
{
    private static readonly JsonSerializerOptions Json = new() { Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping };
    private readonly string _command;
    private readonly TimeSpan _timeout;

    public CommandReward(string command, TimeSpan timeout)
    {
        _command = command;
        _timeout = timeout;
    }

    public double[] Score(IReadOnlyList<RewardItem> items)
    {
        if (items.Count == 0)
        {
            return [];
        }
        var utf8 = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false);
        var start = new ProcessStartInfo
        {
            RedirectStandardInput = true, RedirectStandardOutput = true, RedirectStandardError = true, UseShellExecute = false, CreateNoWindow = true,
            StandardInputEncoding = utf8, StandardOutputEncoding = utf8, StandardErrorEncoding = utf8,
        };
        if (OperatingSystem.IsWindows())
        {
            start.FileName = Environment.GetEnvironmentVariable("ComSpec") is { Length: > 0 } shell ? shell : "cmd.exe";
            start.Arguments = $"/d /s /c \"{_command}\"";       // /s: cmd takes off the outer quotes only
        }
        else
        {
            start.FileName = "/bin/sh";
            start.ArgumentList.Add("-c");
            start.ArgumentList.Add(_command);
        }
        Process process;
        try
        {
            process = Process.Start(start) ?? throw new RewardException($"the scorer could not be started: {_command}");
        }
        catch (Exception e) when (e is System.ComponentModel.Win32Exception or IOException)
        {
            throw new RewardException($"the scorer could not be started ({e.Message}): {_command}");
        }
        using (process)
        {
            // All three pipes at once: a scorer may answer, or complain, before it has read everything.
            var output = process.StandardOutput.ReadToEndAsync();
            var errors = process.StandardError.ReadToEndAsync();
            var input = Task.Run(() =>
            {
                try
                {
                    using var writer = process.StandardInput;
                    foreach (var item in items)
                    {
                        writer.Write(JsonSerializer.Serialize(new { prompt = item.Prompt.Text, completion = item.Completion }, Json));
                        writer.Write('\n');
                    }
                }
                catch (IOException)
                {
                    // It stopped reading: its exit code and its lines say whether that was a failure.
                }
            });
            if (!Task.WaitAll([output, errors, input], _timeout) || !process.WaitForExit(_timeout))
            {
                try
                {
                    process.Kill(entireProcessTree: true);
                }
                catch (Exception e) when (e is InvalidOperationException or System.ComponentModel.Win32Exception or AggregateException)
                {
                    // It ended meanwhile.
                }
                throw new RewardException($"the scorer did not finish {items.Count} completions within {_timeout.TotalSeconds:G4} s: {_command}");
            }
            string said = errors.Result.Trim();
            string tail = said.Length == 0 ? "" : $"; it said: {(said.Length > 500 ? "…" + said[^500..] : said)}";
            if (process.ExitCode != 0)
            {
                throw new RewardException($"the scorer exited with code {process.ExitCode}: {_command}{tail}");
            }
            var lines = output.Result.Split('\n').Select(l => l.Trim()).Where(l => l.Length > 0).ToList();
            if (lines.Count != items.Count)
            {
                throw new RewardException($"the scorer wrote {lines.Count} lines for {items.Count} completions: {_command}{tail}");
            }
            return lines.Select((line, i) =>
                double.TryParse(line, NumberStyles.Float, CultureInfo.InvariantCulture, out double value) && double.IsFinite(value) ? value
                    : throw new RewardException($"the scorer's line {i + 1} is not a finite number ('{(line.Length > 80 ? line[..80] + "…" : line)}'): {_command}{tail}"))
                .ToArray();
        }
    }
}
