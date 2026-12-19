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
    private long _emitted;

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
        // A decode from frame `start` gives samples from start × samples-per-frame on. A codec whose
        // last samples need the frame after them ends short of its frames; what it held back comes
        // with the next group, whose context reaches back over it.
        long skip = _emitted - (long)start * codec.SamplesPerFrame;
        if (skip < 0)
        {
            throw new InvalidOperationException($"the codec's left context of {codec.LeftContext} frames does not reach the {-skip} samples held back");
        }
        _decoded = end;
        _emitted = Math.Max(_emitted, (long)start * codec.SamplesPerFrame + samples.Length);
        return skip >= samples.Length ? [] : samples[(int)skip..];
    }
}

/// <summary>The codec decoder and speaker encoder on a device engine of their own.</summary>
public sealed class GpuSpeechCodec : ISpeechCodec, IDisposable
{
    private readonly GpuEngine _engine;
    private readonly CodecDecoderPlan _plan;

    /// <param name="leftContext">Frames of context before each streamed group (default: the codec's own chunk rule).</param>
    public GpuSpeechCodec(CodecDecoderPlan plan, SpeakerEncoderPlan? speaker, OperandStore store, int? leftContext = null)
    {
        _engine = GpuEngine.ForSignalPrograms() ?? throw new InvalidOperationException("the codec decoder on the device needs CUDA");
        _engine.UseSpeechModules(speaker, plan, store);
        _plan = plan;
        LeftContext = leftContext ?? plan.LeftContext;
        HasSpeaker = speaker is not null;
    }

    public int SampleRate => _plan.SampleRate;
    public int SamplesPerFrame => _plan.SamplesPerFrame;
    public int Codebooks => _plan.Codebooks;
    public int LeftContext { get; }
    public bool HasSpeaker { get; }

    public float[] Decode(int[] codes, int frames) => _engine.DecodeCodes(codes, frames);

    /// <summary>As the reference decodes a whole utterance: in chunks with left context.</summary>
    public float[] DecodeChunked(int[] codes, int frames) => _engine.DecodeCodesChunked(codes, frames);

    /// <summary>The speaker row of a recording at the speaker encoder's rate.</summary>
    public float[] SpeakerEmbedding(float[] samples) => _engine.SpeakerEmbedding(samples);

    public void Dispose() => _engine.Dispose();
}
