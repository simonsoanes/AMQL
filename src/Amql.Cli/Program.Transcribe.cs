using System.Diagnostics;
using System.Text.Json;
using Amql.Inference;
using Amql.Inference.Audio;
using Amql.Vindex3;

namespace Amql.Cli;

internal static partial class Program
{
    /// <summary>
    /// transcribe &lt;container&gt; &lt;audio file | folder&gt; [--language L] [--prompt text]
    ///   [--max-tokens N] [--limit N] [--reference ref.json] [--json out.json]
    /// Speech to text on the GPU with a container that has an audio encoder. A folder is read
    /// through its transcripts.jsonl ({"file", "text"} per line) when it has one, which gives each
    /// clip a reference for the word error rate; --reference compares the tokens said with another
    /// implementation's ({"file", "tokens"} per clip).
    /// </summary>
    private static int Transcribe(string[] args)
    {
        string containerDir = Arg(args, 0) ?? throw new CliException("transcribe needs a container directory");
        string input = Arg(args, 1) ?? throw new CliException("transcribe needs an audio file or a folder of them");
        string? language = OptionValue(args, "--language");
        string? context = OptionValue(args, "--prompt");
        int maxTokens = IntOption(args, "--max-tokens", 448);
        int limit = IntOption(args, "--limit", int.MaxValue);
        string? jsonOut = OptionValue(args, "--json");

        var clips = new List<(string Path, string? Text)>();
        if (Directory.Exists(input))
        {
            string list = Path.Combine(input, "transcripts.jsonl");
            if (File.Exists(list))
            {
                foreach (var line in File.ReadLines(list).Where(l => l.Trim().Length > 0))
                {
                    using var doc = JsonDocument.Parse(line);
                    clips.Add((Path.Combine(input, doc.RootElement.GetProperty("file").GetString()!),
                        doc.RootElement.TryGetProperty("text", out var t) ? t.GetString() : null));
                }
            }
            else
            {
                clips.AddRange(Directory.EnumerateFiles(input).Where(f => f.EndsWith(".wav", StringComparison.OrdinalIgnoreCase) ||
                    f.EndsWith(".flac", StringComparison.OrdinalIgnoreCase)).Order().Select(f => (f, (string?)null)));
            }
        }
        else
        {
            clips.Add((input, null));
        }
        clips = clips.Take(limit).ToList();

        var reference = new Dictionary<string, int[]>(StringComparer.OrdinalIgnoreCase);
        if (OptionValue(args, "--reference") is { } refPath)
        {
            using var doc = JsonDocument.Parse(File.ReadAllBytes(refPath));
            foreach (var r in doc.RootElement.EnumerateArray())
            {
                reference[r.GetProperty("file").GetString()!] = r.GetProperty("tokens").EnumerateArray().Select(e => e.GetInt32()).ToArray();
            }
        }

        string tokenizerDir = ResolveTokenizerDir(containerDir, args);
        var tokenizer = Tokenizer(tokenizerDir);
        var template = ChatTemplate.Load(tokenizerDir) ?? throw new CliException($"no chat template at {tokenizerDir}");
        var stops = ResolveStopTokens(tokenizerDir, tokenizer);

        using var container = Vindex3Container.Open(containerDir);
        var audioPlan = AudioPlan.Build(container, out string? reason) ?? throw new CliException(reason!);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var load = Stopwatch.StartNew();
        using var session = new DecodeSession(plan, store);
        session.Prefill([stops.First()]);
        var engine = session.DeviceEngine() ?? throw new CliException("transcribe needs the CUDA engine");
        var transcriber = new SpeechTranscriber(engine, audioPlan, store, tokenizer, template, stops);
        Console.WriteLine($"loaded in {load.Elapsed.TotalSeconds:F1} s; {clips.Count} clip(s)");

        int words = 0, errors = 0, compared = 0, matched = 0;
        double audioSeconds = 0, wallMs = 0;
        var results = new List<Dictionary<string, object?>>();
        foreach (var (path, text) in clips)
        {
            var clip = AudioFile.Read(File.ReadAllBytes(path));
            var samples = audioPlan.Hear(clip);
            double seconds = clip.Frames / (double)clip.SampleRate;
            var clock = Stopwatch.StartNew();
            var heard = transcriber.Transcribe(samples, language, context, maxTokens);
            double ms = clock.Elapsed.TotalMilliseconds;
            audioSeconds += seconds;
            wallMs += ms;
            var entry = new Dictionary<string, object?>
            {
                ["file"] = Path.GetFileName(path), ["seconds"] = Math.Round(seconds, 3), ["language"] = heard.Language,
                ["text"] = heard.Text, ["tokens"] = heard.Tokens, ["ms"] = Math.Round(ms, 1),
                ["encode_ms"] = Math.Round(heard.EncodeMs, 1), ["prefill_ms"] = Math.Round(heard.PrefillMs, 1),
                ["decode_ms"] = Math.Round(heard.DecodeMs, 1), ["first_token_ms"] = Math.Round(heard.FirstTokenMs, 1),
            };
            string note = "";
            if (reference.TryGetValue(Path.GetFileName(path), out var said))
            {
                var expected = said.Where(x => !stops.Contains(x)).ToArray();   // a reference may list the end token
                compared++;
                int same = 0;
                while (same < expected.Length && same < heard.Tokens.Length && expected[same] == heard.Tokens[same])
                {
                    same++;
                }
                bool all = same == expected.Length && same == heard.Tokens.Length;
                matched += all ? 1 : 0;
                entry["reference_match"] = all;
                entry["first_difference"] = all ? null : same;
                note += all ? " [tokens match]" : $" [tokens differ at {same} of {expected.Length}]";
            }
            if (text is not null)
            {
                var r = WordErrorRate.Words(text);
                int e = WordErrorRate.Errors(r, WordErrorRate.Words(heard.Text));
                words += r.Length;
                errors += e;
                entry["reference_text"] = text;
                entry["word_errors"] = e;
                entry["reference_words"] = r.Length;
                note += $" [{e}/{r.Length} word errors]";
            }
            results.Add(entry);
            Console.WriteLine($"{Path.GetFileName(path)} {seconds:F1}s in {ms:F0} ms (encode {heard.EncodeMs:F0}, prefill {heard.PrefillMs:F0}, " +
                $"first token {heard.FirstTokenMs:F0}){note}: {heard.Text}");
        }
        Console.WriteLine($"audio {audioSeconds:F1} s in {wallMs / 1000:F1} s (x{audioSeconds * 1000 / Math.Max(wallMs, 1):F1} real time)");
        if (compared > 0)
        {
            Console.WriteLine($"tokens: {matched}/{compared} clips say exactly the reference's tokens");
        }
        if (words > 0)
        {
            Console.WriteLine($"word error rate: {errors}/{words} = {100.0 * errors / words:F2}%");
        }
        if (jsonOut is not null)
        {
            File.WriteAllText(jsonOut, JsonSerializer.Serialize(new Dictionary<string, object?>
            {
                ["container"] = containerDir, ["clips"] = results, ["token_match"] = compared > 0 ? $"{matched}/{compared}" : null,
                ["word_errors"] = errors, ["reference_words"] = words,
                ["wer"] = words > 0 ? Math.Round(100.0 * errors / words, 3) : null,
                ["audio_seconds"] = Math.Round(audioSeconds, 2), ["wall_seconds"] = Math.Round(wallMs / 1000, 2),
            }, new JsonSerializerOptions { WriteIndented = true }));
        }
        return 0;
    }
}
