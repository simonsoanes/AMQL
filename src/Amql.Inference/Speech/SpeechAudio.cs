using Amql.Inference.Audio;
using Amql.Vindex3;

namespace Amql.Inference.Speech;

/// <summary>Codec frames to samples: <c>codes</c> is [frames × codebooks], row-major.</summary>
public interface ISpeechCodec
{
    int SampleRate { get; }
    int SamplesPerFrame { get; }
    int Codebooks { get; }

    /// <summary>Frames of left context the decoder needs for a group's samples to match a whole decode closely.</summary>
    int LeftContext { get; }

    float[] Decode(int[] codes, int frames);
}

/// <summary>The codec decoder on the CPU runtime.</summary>
public sealed class CpuSpeechCodec(CodecDecoderPlan plan, OperandStore store) : ISpeechCodec
{
    public int SampleRate => plan.SampleRate;
    public int SamplesPerFrame => plan.SamplesPerFrame;
    public int Codebooks => plan.Codebooks;
    public int LeftContext => plan.LeftContext;
    public float[] Decode(int[] codes, int frames) => plan.Decode(store, codes, frames);
}

/// <summary>
/// Turns frames into samples as they are said: a group is decoded with up to
/// <see cref="ISpeechCodec.LeftContext"/> frames before it, and only its own samples are kept, as the
/// reference decodes in chunks. The first group is small, so the first audio does not wait; later ones
/// are larger, so the context is paid for less often.
/// </summary>
public sealed class SpeechStream(ISpeechCodec codec, int firstGroup = 3, int group = 12)
{
    private readonly List<int[]> _frames = [];
    private int _decoded;

    /// <summary>Frames said so far.</summary>
    public int Frames => _frames.Count;

    /// <summary>Adds a frame; gives the samples of a group when one is complete, else empty.</summary>
    public float[] Add(int[] frame)
    {
        _frames.Add(frame);
        int want = _decoded == 0 ? firstGroup : group;
        return _frames.Count - _decoded >= want ? Flush() : [];
    }

    /// <summary>The samples of the frames not yet decoded.</summary>
    public float[] Flush()
    {
        int end = _frames.Count;
        if (end == _decoded)
        {
            return [];
        }
        int start = Math.Max(0, _decoded - codec.LeftContext);
        var codes = _frames.Skip(start).Take(end - start).SelectMany(f => f).ToArray();
        var samples = codec.Decode(codes, end - start);
        int skip = (_decoded - start) * codec.SamplesPerFrame;
        _decoded = end;
        return samples[skip..];
    }
}
