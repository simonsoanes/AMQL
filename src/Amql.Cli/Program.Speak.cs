using System.Diagnostics;
using System.Text.Json;
using Amql.Inference;
using Amql.Inference.Audio;
using Amql.Inference.Speech;
using Amql.Vindex3;

namespace Amql.Cli;

internal static partial class Program
{
    /// <summary>
    /// speak &lt;container&gt; (--text "words" | --reference reference.json) [--voice clip.wav | --speaker vector.json]
    ///   [--language L] [--seed N] [--greedy] [--max-frames N] [--cpu] [--codes out.json] [--out speech.wav]
    /// --voice takes the speaker from a recording through the container's speaker encoder; --out
    /// decodes the frames to audio through its codec decoder.
    /// speak &lt;container&gt; --similarity a.wav b.wav ... : the cosine between every pair of recordings'
    /// speaker embeddings (the container's speaker encoder), and each file's mean against the first
    /// --group files (default 1).
    /// Text to codec frames with a container that has a speech generator. --reference reads another
    /// implementation's output (scripts/voice/tts_reference.py): its prompt ids, speaker row and frames,
    /// runs those frames through both decoders teacher-forced and says how often the top code of every
    /// head agrees with the reference's, overall and where the reference's top two were clearly apart.
    /// </summary>
    private static int Speak(string[] args)
    {
        string containerDir = Arg(args, 0) ?? throw new CliException("speak needs a container directory");
        if (args.Contains("--similarity"))
        {
            return SpeakerSimilarity(containerDir, args);
        }
        string? text = OptionValue(args, "--text");
        string? referencePath = OptionValue(args, "--reference");
        if (text is null && referencePath is null)
        {
            throw new CliException("speak needs --text or --reference");
        }
        bool cpu = args.Contains("--cpu");

        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var plan = SpeechPlan.Build(container, store, out string? reason) ?? throw new CliException(reason!);
        var load = Stopwatch.StartNew();
        DecodeSession? mainSession = null, depthSession = null;
        IRowDecoder main, depth;
        if (cpu)
        {
            main = new CpuRowDecoder(Planner.Plan(container, "target", store), store);
            depth = new CpuRowDecoder(Planner.Plan(container, SpeechPlan.Depth, store), store);
        }
        else
        {
            mainSession = new DecodeSession(Planner.Plan(container, "target", store), store);
            depthSession = new DecodeSession(Planner.Plan(container, SpeechPlan.Depth, store), store);
            mainSession.Prefill([0]);
            depthSession.Prefill([0]);
            main = new GpuRowDecoder(mainSession.DeviceEngine() ?? throw new CliException("speak needs the CUDA engine (or --cpu)"));
            depth = new GpuRowDecoder(depthSession.DeviceEngine()!);
        }
        Console.WriteLine($"loaded in {load.Elapsed.TotalSeconds:F1} s");
        var generator = new SpeechGenerator(plan, main, depth);
        try
        {
            if (referencePath is not null)
            {
                return CompareSpeech(plan, generator, referencePath, OptionValue(args, "--language"));
            }
            float[] speaker;
            if (OptionValue(args, "--voice") is { } voicePath)
            {
                var encoder = SpeakerEncoderPlan.Build(container, out string? why) ?? throw new CliException(why!);
                var clip = AudioFile.Read(File.ReadAllBytes(voicePath));
                var clock24 = Stopwatch.StartNew();
                speaker = encoder.Embed(store, Resampler.Resample(clip.Mono(), clip.SampleRate, encoder.FrontEnd.SampleRate));
                Console.WriteLine($"speaker from {Path.GetFileName(voicePath)} in {clock24.ElapsedMilliseconds} ms");
            }
            else
            {
                speaker = OptionValue(args, "--speaker") is { } speakerPath
                    ? JsonSerializer.Deserialize<float[]>(File.ReadAllText(speakerPath))!
                    : new float[plan.Width];
            }
            string tokenizerDir = ResolveTokenizerDir(containerDir, args);
            var tokenizer = Tokenizer(tokenizerDir);
            var ids = tokenizer.EncodeToIds(plan.Prompt.Text.Replace("{text}", text, StringComparison.Ordinal)).ToList();
            var (rows, trailing) = plan.PromptRows(ids, speaker, OptionValue(args, "--language"));
            var sampling = (args.Contains("--greedy") ? SpeechSampling.Greedy : new SpeechSampling()) with
            {
                Seed = IntOption(args, "--seed", 0),
                MaxFrames = IntOption(args, "--max-frames", 2048),
            };
            var clock = Stopwatch.StartNew();
            double first = 0;
            var frames = generator.Generate(rows, trailing, sampling, f =>
            {
                first = first == 0 ? clock.Elapsed.TotalMilliseconds : first;
                return true;
            });
            double ms = clock.Elapsed.TotalMilliseconds;
            Console.WriteLine($"{frames.Count} frames ({frames.Count / 12.5:F2} s of speech) in {ms:F0} ms; first frame {first:F0} ms; " +
                $"{frames.Count / 12.5 / (ms / 1000):F1}x real time");
            if (OptionValue(args, "--codes") is { } codesOut)
            {
                File.WriteAllText(codesOut, JsonSerializer.Serialize(frames));
            }
            if (OptionValue(args, "--out") is { } wavOut)
            {
                var codec = CodecDecoderPlan.Build(container, out string? why) ?? throw new CliException(why!);
                var decode = Stopwatch.StartNew();
                var samples = codec.DecodeChunked(store, frames.SelectMany(f => f).ToArray(), frames.Count);
                File.WriteAllBytes(wavOut, AudioFile.WriteWav(samples, codec.SampleRate, 1));
                Console.WriteLine($"wrote {wavOut}: {samples.Length / (double)codec.SampleRate:F2} s, decoded in {decode.ElapsedMilliseconds} ms");
            }
            return 0;
        }
        finally
        {
            main.Dispose();
            depth.Dispose();
            mainSession?.Dispose();
            depthSession?.Dispose();
        }
    }

    private static int SpeakerSimilarity(string containerDir, string[] args)
    {
        var files = args.SkipWhile(a => a != "--similarity").Skip(1).TakeWhile(a => !a.StartsWith("--", StringComparison.Ordinal))
            .SelectMany(a => Directory.Exists(a) ? Directory.EnumerateFiles(a, "*.wav").Order() : (IEnumerable<string>)[a]).ToList();
        int group = IntOption(args, "--group", 1);
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var encoder = SpeakerEncoderPlan.Build(container, out string? why) ?? throw new CliException(why!);
        var rows = files.Select(f =>
        {
            var clip = AudioFile.Read(File.ReadAllBytes(f));
            var e = encoder.Embed(store, Resampler.Resample(clip.Mono(), clip.SampleRate, encoder.FrontEnd.SampleRate));
            double n = Math.Sqrt(e.Sum(v => (double)v * v));
            return e.Select(v => v / n).ToArray();
        }).ToList();
        double Cos(int a, int b) => rows[a].Zip(rows[b]).Sum(p => p.First * p.Second);
        for (int i = 0; i < files.Count; i++)
        {
            var against = Enumerable.Range(0, Math.Min(group, files.Count)).Where(j => j != i).ToList();
            string mean = against.Count == 0 ? "" : $"  mean vs first {group}: {against.Average(j => Cos(i, j)):F3}";
            Console.WriteLine($"{Path.GetFileName(files[i]),-28} " + string.Join(" ", Enumerable.Range(0, files.Count).Select(j => $"{Cos(i, j):F3}")) + mean);
        }
        return 0;
    }

    private static int CompareSpeech(SpeechPlan plan, SpeechGenerator generator, string referencePath, string? language)
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(referencePath));
        var root = doc.RootElement;
        var speaker = root.GetProperty("speaker").EnumerateArray().Select(v => v.GetSingle()).ToArray();
        int all = 0, agree = 0, clear = 0, clearAgree = 0;
        foreach (var sentence in root.GetProperty("sentences").EnumerateArray())
        {
            var ids = sentence.GetProperty("prompt_ids").EnumerateArray().Select(v => v.GetInt32()).ToList();
            var frames = sentence.GetProperty("frames").EnumerateArray().Select(f => f.EnumerateArray().Select(v => v.GetInt32()).ToArray()).ToList();
            var top = sentence.GetProperty("top").EnumerateArray().Select(v => v.GetInt32()).ToArray();
            var margin = sentence.GetProperty("margin").EnumerateArray().Select(v => v.GetSingle()).ToArray();
            var (rows, trailing) = plan.PromptRows(ids, speaker, language);
            var clock = Stopwatch.StartNew();
            var ours = generator.TeacherForced(rows, trailing, frames);
            if (ours.Count != top.Length)
            {
                throw new CliException($"{ours.Count} heads read, the reference has {top.Length}");
            }
            int same = 0, sameClear = 0, clearHere = 0;
            for (int i = 0; i < top.Length; i++)
            {
                bool match = ours[i] == top[i];
                same += match ? 1 : 0;
                if (margin[i] > 0.5f)
                {
                    clearHere++;
                    sameClear += match ? 1 : 0;
                }
            }
            all += top.Length;
            agree += same;
            clear += clearHere;
            clearAgree += sameClear;
            Console.WriteLine($"{frames.Count,4} frames  top code {same}/{top.Length} ({100.0 * same / top.Length:F1}%)  " +
                $"clear {sameClear}/{clearHere}  {clock.Elapsed.TotalMilliseconds:F0} ms  {sentence.GetProperty("text").GetString()}");
        }
        Console.WriteLine($"all: top code {agree}/{all} ({100.0 * agree / all:F2}%); where the reference's top two are 0.5 apart {clearAgree}/{clear} ({100.0 * clearAgree / clear:F2}%)");
        return 0;
    }
}
