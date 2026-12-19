using System.Text.Json;
using Amql.Vindex3;

namespace Amql.Inference.Audio;

/// <summary>A container's speaker encoder as its perception component describes it: a front end
/// and a program from the front end's rows (frames × mel bins) to one embedding.</summary>
public sealed class SpeakerEncoderPlan
{
    public const string Tower = "speaker.perception_tower";
    public const string Modality = "audio_reference";

    public required LogMelSpec FrontEnd { get; init; }
    public required TowerProgram Program { get; init; }

    /// <summary>The embedding's width.</summary>
    public int Width => Program.OutWidth;

    public static SpeakerEncoderPlan? Build(Vindex3Container container, out string? reason)
    {
        var facts = SpeechModuleFacts.Find(container, Modality, Tower, out reason);
        if (facts is not { } f)
        {
            return null;
        }
        var plan = new SpeakerEncoderPlan
        {
            FrontEnd = LogMelSpec.FromJson(f.GetProperty("front_end")),
            Program = TowerProgram.FromJson(f.GetProperty("program")),
        };
        plan.FrontEnd.Check();
        plan.Program.Check();
        return plan;
    }

    /// <summary>The front end's features as the program takes them: rows of frames, a column per mel bin.</summary>
    public static float[] Rows(LogMelFeatures features)
    {
        var rows = new float[features.Values.Length];
        for (int b = 0; b < features.Bins; b++)
        {
            for (int t = 0; t < features.Frames; t++)
            {
                rows[(long)t * features.Bins + b] = features.Values[(long)b * features.Frames + t];
            }
        }
        return rows;
    }

    /// <summary>The speaker embedding of a mono clip at <see cref="LogMelSpec.SampleRate"/>, on the CPU.</summary>
    public float[] Embed(OperandStore store, float[] samples)
    {
        var features = LogMel.Compute(samples, FrontEnd);
        if (features.Frames == 0)
        {
            throw new ArgumentException($"a clip of {samples.Length} samples is too short for a speaker embedding");
        }
        var output = new TowerCpu(Program, store, Tower).RunRows(Rows(features), features.Frames, features.Bins, out int rows);
        if (rows != 1)
        {
            throw new ContainerException($"the speaker encoder put out {rows} rows; one was expected");
        }
        return output;
    }
}

/// <summary>A container's codec decoder: a program from codes (frames × codebooks) to samples
/// (one column), and how the reference decodes a long run of frames in chunks.</summary>
public sealed class CodecDecoderPlan
{
    public const string Tower = "codec.perception_tower";
    public const string Modality = "codec_codes";

    public required TowerProgram Program { get; init; }
    public required int Codebooks { get; init; }
    public required int SamplesPerFrame { get; init; }
    public required int SampleRate { get; init; }

    /// <summary>Frames decoded at a time, and frames of the run before each chunk decoded with it and dropped.</summary>
    public required int ChunkFrames { get; init; }
    public required int LeftContext { get; init; }

    public static CodecDecoderPlan? Build(Vindex3Container container, out string? reason)
    {
        var facts = SpeechModuleFacts.Find(container, Modality, Tower, out reason);
        if (facts is not { } f)
        {
            return null;
        }
        var chunk = f.GetProperty("decode_chunk");
        var plan = new CodecDecoderPlan
        {
            Program = TowerProgram.FromJson(f.GetProperty("program")),
            Codebooks = f.GetProperty("codebooks").GetInt32(),
            SamplesPerFrame = f.GetProperty("samples_per_frame").GetInt32(),
            SampleRate = f.GetProperty("sample_rate").GetInt32(),
            ChunkFrames = chunk.GetProperty("frames").GetInt32(),
            LeftContext = chunk.GetProperty("left_context").GetInt32(),
        };
        plan.Program.Check();
        return plan;
    }

    /// <summary>Samples for codes [frames × <see cref="Codebooks"/>], frame by frame, in one pass (no chunks).
    /// A negative code (padding) is read as 0.</summary>
    public float[] Decode(OperandStore store, int[] codes, int frames)
    {
        if (codes.Length != (long)frames * Codebooks)
        {
            throw new ArgumentException($"{codes.Length} codes are not {frames} frames of {Codebooks}");
        }
        if (frames == 0)
        {
            return [];
        }
        var input = new float[codes.Length];
        for (int i = 0; i < codes.Length; i++)
        {
            input[i] = Math.Max(0, codes[i]);
        }
        var output = new TowerCpu(Program, store, Tower).RunRows(input, frames, Codebooks, out int rows);
        // A codec whose last samples need the frame after them ends short by less than a frame.
        if (rows > (long)frames * SamplesPerFrame || rows <= (long)(frames - 1) * SamplesPerFrame)
        {
            throw new ContainerException($"the codec decoder put out {rows} samples for {frames} frames of {SamplesPerFrame}");
        }
        return output;
    }

    /// <summary>As the reference decodes: chunks of <paramref name="chunkFrames"/> frames (default
    /// <see cref="ChunkFrames"/>), each decoded alone with up to <paramref name="leftContext"/> frames
    /// before it (default <see cref="LeftContext"/>) whose samples are dropped.</summary>
    public float[] DecodeChunked(OperandStore store, int[] codes, int frames, int? chunkFrames = null, int? leftContext = null)
    {
        int size = chunkFrames ?? ChunkFrames, context = leftContext ?? LeftContext;
        if (size <= 0 || context < 0)
        {
            throw new ArgumentException("a chunk holds at least one frame and the left context is not negative");
        }
        var pcm = new List<float>(frames * SamplesPerFrame);
        for (int start = 0; start < frames;)
        {
            int end = Math.Min(start + size, frames);
            // As the reference: the whole context when there are more frames before the chunk than it, else all of them;
            // each chunk's samples from its own first frame on (all of them, short of any tail the codec holds back).
            int ctx = start - context > 0 ? context : start;
            int from = start - ctx;
            var part = Decode(store, codes[(from * Codebooks)..(end * Codebooks)], end - from);
            pcm.AddRange(part.AsSpan(ctx * SamplesPerFrame));
            start = end;
        }
        return [.. pcm];
    }
}

internal static class SpeechModuleFacts
{
    public static JsonElement? Find(Vindex3Container container, string modality, string tower, out string? reason)
    {
        reason = null;
        var graph = container.Graph;
        var component = graph?.Components.FirstOrDefault(c => c.Role == ComponentRole.Perception &&
            c.Perception is { ValueKind: JsonValueKind.Object } p && p.TryGetProperty("modality", out var m) && m.GetString() == modality);
        if (component?.Perception is not { } facts || graph!.Objects.FirstOrDefault(o => o.Id == tower) is not { Representations.Count: > 0 })
        {
            reason = $"the container has no {modality} module";
            return null;
        }
        return facts;
    }
}
