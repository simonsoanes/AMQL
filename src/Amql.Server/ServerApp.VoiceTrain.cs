using System.Globalization;
using System.IO.Compression;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Inference.Audio;
using Amql.Inference.Speech;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Http.Features;

namespace Amql.Server;

public static partial class ServerApp
{
    /// <summary>Audio a training run takes from a folder or a zip, by extension.</summary>
    private static readonly string[] AudioExtensions = [".wav", ".flac", ".mp3", ".ogg", ".opus"];

    /// <summary>
    /// <c>POST /amql/voices/train</c>: a voice cloned from recordings of one speaker, its pace set and its likeness
    /// and intelligibility measured, as multipart/form-data:
    /// <list type="bullet">
    /// <item><c>file</c> (repeat it): the speaker's recordings (WAV, FLAC, MP3, Ogg Opus, or a zip of them). Long ones are
    /// cut at their pauses. The first pieces, about <c>reference_seconds</c> (default 18) of them, become the voice's
    /// reference; up to <c>held_out</c> (default 6) of the rest are kept back to measure the clone against.</item>
    /// <item><c>name</c>, and optionally <c>aliases</c> (comma-separated), <c>attribution</c>, <c>license</c>, <c>source</c>,
    /// as for <c>POST /amql/voices</c>. A voice of that name is replaced.</item>
    /// <item><c>language</c>: a language the speech model knows (else it follows the text).</item>
    /// <item><c>pace</c>: <c>own</c> (the speaker's pace in the held-out recordings), <c>model</c> (speed 1), <c>match</c>
    /// (the pace of the <c>pace_file</c> recordings, another voice to stand in for; the default when there are any), or
    /// words a minute.</item>
    /// <item><c>sentences</c>: lines for the clone to say when measuring; else what the held-out recordings say.</item>
    /// <item><c>model</c>, <c>transcriber</c>: the speech and transcription models (<c>none</c>: no transcription).</item>
    /// </list>
    /// The reply is a stream of server-sent events: <c>progress</c> with a <c>message</c>, then <c>done</c> with the
    /// <c>voice</c> and a <c>report</c> (or <c>error</c>). The report and the recordings it was made from (the held-out
    /// pieces, the clone saying the same, the pace recordings) are kept in the voice's <c>training</c> folder.
    /// </summary>
    private static async Task TrainVoice(HttpContext ctx, ModelRegistry models, ServerSettings settings)
    {
        var store = Voices(settings);
        if (!ctx.Request.HasFormContentType)
        {
            throw new ApiException(400, "send the recordings as multipart/form-data with 'name' and 'file' fields", param: "file");
        }
        if (ctx.Features.Get<IHttpMaxRequestBodySizeFeature>() is { IsReadOnly: false } limit)
        {
            limit.MaxRequestBodySize = 2L << 30;
        }
        var form = await ctx.Request.ReadFormAsync(new Microsoft.AspNetCore.Http.Features.FormOptions { MultipartBodyLengthLimit = 2L << 30 }, ctx.RequestAborted);
        string? Field(string n) => form.TryGetValue(n, out var v) && v.Count > 0 && !string.IsNullOrWhiteSpace(v[0]) ? v[0]!.Trim() : null;
        double Number(string n, double fallback, double low, double high)
        {
            if (Field(n) is not { } text)
            {
                return fallback;
            }
            return double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out double x) && x >= low && x <= high
                ? x : throw new ApiException(400, $"'{n}' is '{text}'; give {low} to {high}", param: n);
        }
        string name = VoiceStore.CheckName(Field("name") ?? throw new ApiException(400, "'name' is required", param: "name"));
        var aliases = Field("aliases")?.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries) ?? [];
        foreach (string alias in aliases)
        {
            if (store.Resolve(alias) is { } other && other.Name != name)
            {
                throw new ApiException(409, $"'{alias}' already names the voice '{other.Name}'", param: "aliases");
            }
        }
        var credit = new VoiceCredit(Field("attribution"), Field("license"), Field("source"));
        string? language = Field("language");
        double referenceSeconds = Number("reference_seconds", 18, 3, 120);
        int heldOut = (int)Number("held_out", 6, 0, 50);
        var sentences = Field("sentences")?.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Where(l => l.Length > 0).ToList();
        var recordings = await Recordings(form.Files.GetFiles("file"), "file", ctx.RequestAborted);
        var paceRecordings = await Recordings(form.Files.GetFiles("pace_file"), "pace_file", ctx.RequestAborted);
        if (recordings.Count == 0)
        {
            throw new ApiException(400, "send the speaker's recordings as 'file' (one or more, or a zip)", param: "file");
        }
        var pace = VoiceTraining.PaceTarget.Parse(Field("pace"), paceRecordings.Count > 0);
        if (pace is VoiceTraining.PaceTarget.Match && paceRecordings.Count == 0)
        {
            throw new ApiException(400, "pace 'match' needs the recordings to match as 'pace_file'", param: "pace_file");
        }

        using var speechName = JsonDocument.Parse(new JsonObject { ["model"] = Field("model") }.ToJsonString());
        var speechModel = await Route(ctx, models, speechName.RootElement, Capability.Speech);
        var synthesizer = speechModel.Synthesizer!;
        if (!synthesizer.Clones)
        {
            throw new ApiException(400, $"model '{speechModel.Id}' has no speaker encoder, so it cannot take a voice from recordings", param: "model");
        }
        if (!synthesizer.Knows(language))
        {
            throw new ApiException(400, $"this model does not know the language '{language}': ask for one of {string.Join(", ", synthesizer.Languages)}, or name none and it follows the text", param: "language");
        }
        ModelHost? asrModel = null;
        string? transcriberName = Field("transcriber");
        if (transcriberName != "none" && (transcriberName is not null || models.Models.Any(m => m.Capabilities is { } c && c.HasFlag(Capability.Transcription))))
        {
            using var asrName = JsonDocument.Parse(new JsonObject { ["model"] = transcriberName }.ToJsonString());
            asrModel = await Route(ctx, models, asrName.RootElement, Capability.Transcription);
        }
        if (asrModel is null && (pace is VoiceTraining.PaceTarget.Own or VoiceTraining.PaceTarget.Match || sentences is null))
        {
            throw new ApiException(400, "without a transcription model, give 'sentences' and a 'pace' of model or words a minute", param: "transcriber");
        }

        int rate = synthesizer.SampleRate;
        var pieces = recordings.SelectMany(r => VoiceTraining.Pieces(Resampler.Resample(r.Clip.Mono(), r.Clip.SampleRate, rate), rate)).ToList();
        var (reference, used) = VoiceTraining.Reference(pieces, rate, referenceSeconds);
        if (reference.Length < rate * 3)
        {
            throw new ApiException(400, $"the recordings hold {reference.Length / (double)rate:F1} s of speech; give at least 3 s, better {referenceSeconds:F0} s and more to hold out", param: "file");
        }
        var held = pieces.Skip(used).Take(heldOut).ToList();
        if (held.Count == 0 && pace is VoiceTraining.PaceTarget.Own)
        {
            throw new ApiException(400, $"all {pieces.Count} pieces of speech went into the reference, so none is left to take the speaker's pace from: send more, or give 'pace'", param: "file");
        }

        var voice = store.Add(name, AudioFile.WriteWav(reference, rate, 1), ".wav", null, aliases, 1, credit);
        ctx.Response.ContentType = "text/event-stream";
        ctx.Response.Headers.CacheControl = "no-cache";
        var cancel = ctx.RequestAborted;
        async Task Send(JsonObject e)
        {
            await ctx.Response.WriteAsync($"data: {e.ToJsonString(Json)}\n\n", cancel);
            await ctx.Response.Body.FlushAsync(cancel);
        }
        Task Say(string message)
        {
            Log($"voice training '{name}': {message}");
            return Send(new JsonObject { ["type"] = "progress", ["message"] = message });
        }
        try
        {
            await Say($"{recordings.Count} recording{(recordings.Count == 1 ? "" : "s")}, {pieces.Count} pieces of speech ({pieces.Sum(p => p.Length) / (double)rate:F0} s); " +
                $"reference {reference.Length / (double)rate:F1} s from {used}, {held.Count} held out ({held.Sum(p => p.Length) / (double)rate:F1} s)");

            async Task<string> Hear(float[] samples)
            {
                var recognizer = asrModel!.Recognizer!;
                string? asked = language is not null && recognizer.Languages is { } known &&
                    (known.ContainsKey(language.ToLowerInvariant()) || known.Values.Any(n => n.Equals(language, StringComparison.OrdinalIgnoreCase))) ? language : null;
                double seconds = samples.Length / (double)rate;
                var t = await Locked(asrModel, cancel, () => recognizer.Transcribe(new AudioClip(rate, 1, samples), asked, null, (int)(seconds * 12) + 64));
                return t.Text.Trim();
            }

            var heldTexts = new List<string>();
            if (asrModel is not null)
            {
                foreach (var piece in held)
                {
                    heldTexts.Add(await Hear(piece));
                }
            }
            double? realPace = heldTexts.Count > 0 ? VoiceTraining.Pace(held.Zip(heldTexts), rate) : null;
            double? matchPace = null;
            var paceAudio = new List<float[]>();
            var paceTexts = new List<string>();
            if (paceRecordings.Count > 0 && asrModel is not null)
            {
                paceAudio = paceRecordings.Select(r => VoiceTraining.Trim(Resampler.Resample(r.Clip.Mono(), r.Clip.SampleRate, rate), rate)).ToList();
                foreach (var p in paceAudio)
                {
                    paceTexts.Add(await Hear(p));
                }
                matchPace = VoiceTraining.Pace(paceAudio.Zip(paceTexts), rate);
            }
            // Pace is words a minute, which depends on the words (long compounds are said fewer to the minute), so the
            // clone's pace is measured on what the target's was: what the speaker or the matched recordings said.
            var heard = (pace is VoiceTraining.PaceTarget.Match ? paceTexts : heldTexts).Where(t => VoiceTraining.Units(t).Count > 0).ToList();
            var texts = sentences ?? heard;
            if (texts.Count == 0)
            {
                throw new ApiException(400, "the transcriber heard no words in the recordings; give 'sentences'");
            }
            var paceLines = pace is VoiceTraining.PaceTarget.Own or VoiceTraining.PaceTarget.Match ? heard : texts;
            if (realPace is not null || matchPace is not null)
            {
                await Say($"pace: the speaker {realPace?.ToString("F0", CultureInfo.InvariantCulture) ?? "-"} a minute" +
                    (matchPace is { } m ? $", the recordings to match {m:F0}" : ""));
            }

            var speaker = await Locked(speechModel, cancel, () => synthesizer.Speaker(voice));
            async Task<List<float[]>> SayAll(List<string> lines, double speed, int seed)
            {
                var said = new List<float[]>();
                for (int i = 0; i < lines.Count; i++)
                {
                    var audio = new List<float>();
                    await Locked(speechModel, cancel, () => synthesizer.Speak(lines[i], speaker, language, new SpeechSampling { Seed = seed * 100 + i },
                        a => audio.AddRange(a), cancel, speed));
                    said.Add(audio.ToArray());
                }
                return said;
            }

            double speed = 1;
            double? before = null;
            double? target = pace switch
            {
                VoiceTraining.PaceTarget.Own => realPace,
                VoiceTraining.PaceTarget.Match => matchPace,
                VoiceTraining.PaceTarget.Fixed f => f.PerMinute,
                _ => null,
            };
            if (target is { } goal)
            {
                await Say($"saying {paceLines.Count} lines twice at the model's own pace");
                var first = (await SayAll(paceLines, 1, 1)).Concat(await SayAll(paceLines, 1, 2)).ToList();
                before = VoiceTraining.Pace(first.Zip(paceLines.Concat(paceLines)), rate);
                speed = Math.Round(Math.Clamp(goal / before.Value, 0.5, 2.0), 2);
                voice = store.Update(name, speed, null) ?? voice;
                await Say($"the clone says {before:F0} a minute at speed 1; the voice's speed is now {speed.ToString("F2", CultureInfo.InvariantCulture)} for {goal:F0}");
            }

            await Say($"saying {texts.Count} lines twice at speed {speed.ToString("F2", CultureInfo.InvariantCulture)} to measure the clone");
            var seedOne = await SayAll(texts, speed, 3);
            var seedTwo = await SayAll(texts, speed, 4);
            var clones = seedOne.Concat(seedTwo).ToList();
            // The clone's pace now, on the lines the target was measured on (else not comparable with it).
            double? after = texts == paceLines ? VoiceTraining.Pace(clones.Zip(texts.Concat(texts)), rate) : null;

            // The clone's pace from two seeds varies run to run by several percent. The time-stretch scales pace by
            // the speed, so these lines give a second measure of the pace at speed 1: the speed is set again from both
            // (four seeds), and when it moves by more than 2% the lines are said again at it for the checks.
            double? firstSpeed = null;
            if (after is { } now && target is { } aim && before is { } atOne)
            {
                await Say($"the clone now says {now:F0} a minute, for {aim:F0}");
                double settled = Math.Round(Math.Clamp(aim / ((atOne + now / speed) / 2), 0.5, 2.0), 2);
                if (Math.Abs(settled / speed - 1) > 0.02)
                {
                    firstSpeed = speed;
                    speed = settled;
                    voice = store.Update(name, speed, null) ?? voice;
                    await Say($"from both measures the voice's speed is now {speed.ToString("F2", CultureInfo.InvariantCulture)}; saying the lines again at it");
                    seedOne = await SayAll(texts, speed, 5);
                    seedTwo = await SayAll(texts, speed, 6);
                    clones = seedOne.Concat(seedTwo).ToList();
                    after = VoiceTraining.Pace(clones.Zip(texts.Concat(texts)), rate);
                    await Say($"the clone now says {after:F0} a minute, for {aim:F0}");
                }
            }
            var report = new JsonObject
            {
                ["recordings"] = recordings.Count,
                ["pieces"] = pieces.Count,
                ["reference_seconds"] = Math.Round(reference.Length / (double)rate, 1),
                ["reference_pieces"] = used,
                ["held_out"] = held.Count,
                ["lines"] = texts.Count,
                ["language"] = language,
                ["pace_target"] = pace switch
                {
                    VoiceTraining.PaceTarget.Own => "own",
                    VoiceTraining.PaceTarget.Match => "match",
                    VoiceTraining.PaceTarget.Fixed => "fixed",
                    _ => "model",
                },
                ["pace"] = new JsonObject
                {
                    ["speaker"] = Round(realPace),
                    ["match"] = Round(matchPace),
                    ["target"] = Round(target),
                    ["clone_at_speed_1"] = Round(before),
                    ["clone"] = Round(after),
                    ["measured_on"] = pace is VoiceTraining.PaceTarget.Match ? "what the recordings to match say"
                        : pace is VoiceTraining.PaceTarget.Own ? "what the held-out recordings say" : "the lines given",
                    ["unit"] = "words a minute (characters for Chinese and Japanese)",
                },
                ["speed"] = speed,
                ["speed_first"] = firstSpeed,
            };

            if (asrModel is not null)
            {
                await Say("transcribing the clone");
                int errors = 0, units = 0;
                var misheard = new JsonArray();
                for (int i = 0; i < clones.Count; i++)
                {
                    string got = await Hear(clones[i]);
                    var (e, n) = VoiceTraining.Errors(texts[i % texts.Count], got);
                    errors += e;
                    units += n;
                    if (e > 0)
                    {
                        misheard.Add(new JsonObject { ["said"] = texts[i % texts.Count], ["heard"] = got, ["errors"] = e });
                    }
                }
                report["error_rate"] = units > 0 ? Math.Round(errors / (double)units, 4) : null;
                report["misheard"] = misheard;
                await Say($"the transcriber got {units - errors} of {units} right ({errors / (double)Math.Max(1, units):P1} wrong)");
            }

            if (held.Count > 0)
            {
                await Say("comparing the speaker rows");
                var real = new List<float[]>();
                foreach (var piece in held)
                {
                    real.Add(await Locked(speechModel, cancel, () => synthesizer.Embed(piece, rate)));
                }
                double cloneOne = VoiceTraining.Likeness(await Locked(speechModel, cancel, () => synthesizer.Embed(VoiceTraining.Join(seedOne, rate, 0.3), rate)), real);
                double cloneTwo = VoiceTraining.Likeness(await Locked(speechModel, cancel, () => synthesizer.Embed(VoiceTraining.Join(seedTwo, rate, 0.3), rate)), real);
                var similarity = new JsonObject
                {
                    ["real"] = held.Count > 1 ? Math.Round(Enumerable.Range(0, real.Count).Average(i => VoiceTraining.Likeness(real[i], real, i)), 3) : null,
                    ["clone"] = Math.Round((cloneOne + cloneTwo) / 2, 3),
                };
                if (paceAudio.Count > 0)
                {
                    var joined = VoiceTraining.Join(paceAudio, rate, 0.3);
                    similarity["match"] = Math.Round(VoiceTraining.Likeness(await Locked(speechModel, cancel, () => synthesizer.Embed(joined, rate)), real), 3);
                }
                report["similarity"] = similarity;
                await Say($"likeness to the held-out recordings: other real ones {similarity["real"]?.ToString() ?? "-"}, the clone {similarity["clone"]}" +
                    (similarity["match"] is { } sm ? $", the recordings matched for pace {sm}" : ""));
            }

            string dir = Path.Combine(Path.GetDirectoryName(voice.Reference)!, "training");
            Directory.CreateDirectory(dir);
            File.WriteAllBytes(Path.Combine(dir, "clone.wav"), AudioFile.WriteWav(VoiceTraining.Join(seedOne, rate), rate, 1));
            if (held.Count > 0)
            {
                File.WriteAllBytes(Path.Combine(dir, "real.wav"), AudioFile.WriteWav(VoiceTraining.Join(held, rate), rate, 1));
            }
            if (paceAudio.Count > 0)
            {
                File.WriteAllBytes(Path.Combine(dir, "match.wav"), AudioFile.WriteWav(VoiceTraining.Join(paceAudio, rate), rate, 1));
            }
            File.WriteAllText(Path.Combine(dir, "report.json"), report.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
            Log($"voice training '{name}': done; speed {speed:F2}, pace {after?.ToString("F0", CultureInfo.InvariantCulture) ?? "-"}, error rate {report["error_rate"]?.ToString() ?? "-"}");
            await Send(new JsonObject { ["type"] = "done", ["voice"] = voice.ToJson(), ["report"] = report });
        }
        catch (Exception e) when (e is not OperationCanceledException || !cancel.IsCancellationRequested)
        {
            Log($"voice training '{name}' failed: {e.Message}");
            await Send(new JsonObject { ["type"] = "error", ["message"] = $"{e.Message} (the voice '{name}' is stored at speed {voice.Speed:F2})" });
        }
    }

    private static double? Round(double? x) => x is { } v ? Math.Round(v, 1) : null;

    /// <summary>The audio among uploaded files, zips opened, in name order.</summary>
    private static async Task<List<(string Name, AudioClip Clip)>> Recordings(IReadOnlyList<IFormFile> files, string field, CancellationToken cancel)
    {
        var found = new List<(string Name, byte[] Bytes)>();
        foreach (var file in files)
        {
            using var bytes = new MemoryStream();
            await file.CopyToAsync(bytes, cancel);
            if (file.FileName.EndsWith(".zip", StringComparison.OrdinalIgnoreCase))
            {
                bytes.Position = 0;
                using var zip = new ZipArchive(bytes, ZipArchiveMode.Read);
                foreach (var entry in zip.Entries.Where(e => AudioExtensions.Contains(Path.GetExtension(e.Name).ToLowerInvariant()) && !e.FullName.Contains("__MACOSX")))
                {
                    using var inner = entry.Open();
                    using var copy = new MemoryStream();
                    await inner.CopyToAsync(copy, cancel);
                    found.Add((entry.FullName, copy.ToArray()));
                }
            }
            else
            {
                found.Add((file.FileName, bytes.ToArray()));
            }
        }
        var clips = new List<(string, AudioClip)>();
        foreach (var (name, bytes) in found.OrderBy(f => f.Name, StringComparer.Ordinal))
        {
            try
            {
                clips.Add((name, AudioFile.Read(bytes)));
            }
            catch (AudioException e)
            {
                throw new ApiException(400, $"{name}: {e.Message}", param: field);
            }
        }
        return clips;
    }
}
