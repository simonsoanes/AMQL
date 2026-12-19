using System.Runtime.InteropServices;

namespace Amql.Gui.Services;

/// <summary>
/// Plays 16-bit mono PCM as it arrives, through the Windows waveOut API: each <see cref="Write"/> queues a
/// buffer behind the ones still playing, so speech streamed from the server is heard while the rest is made.
/// </summary>
public sealed class PcmPlayer : IDisposable
{
    private const int WaveMapper = -1, WhdrDone = 1;
    private const short WaveFormatPcm = 1;

    [StructLayout(LayoutKind.Sequential)]
    private struct WaveFormatEx
    {
        public short FormatTag, Channels;
        public int SamplesPerSec, AvgBytesPerSec;
        public short BlockAlign, BitsPerSample, Size;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct WaveHdr
    {
        public IntPtr Data;
        public int BufferLength, BytesRecorded;
        public IntPtr User;
        public int Flags, Loops;
        public IntPtr Next, Reserved;
    }

    [DllImport("winmm.dll")] private static extern int waveOutOpen(out IntPtr handle, int device, ref WaveFormatEx format, IntPtr callback, IntPtr instance, int flags);
    [DllImport("winmm.dll")] private static extern int waveOutPrepareHeader(IntPtr handle, IntPtr header, int size);
    [DllImport("winmm.dll")] private static extern int waveOutUnprepareHeader(IntPtr handle, IntPtr header, int size);
    [DllImport("winmm.dll")] private static extern int waveOutWrite(IntPtr handle, IntPtr header, int size);
    [DllImport("winmm.dll")] private static extern int waveOutReset(IntPtr handle);
    [DllImport("winmm.dll")] private static extern int waveOutClose(IntPtr handle);

    private static readonly int HeaderSize = Marshal.SizeOf<WaveHdr>();
    private readonly IntPtr _handle;
    private readonly List<IntPtr> _queued = [];
    private byte _odd;
    private bool _hasOdd;

    public PcmPlayer(int sampleRate)
    {
        var format = new WaveFormatEx
        {
            FormatTag = WaveFormatPcm, Channels = 1, SamplesPerSec = sampleRate, AvgBytesPerSec = sampleRate * 2,
            BlockAlign = 2, BitsPerSample = 16,
        };
        int status = waveOutOpen(out _handle, WaveMapper, ref format, IntPtr.Zero, IntPtr.Zero, 0);
        if (status != 0)
        {
            throw new InvalidOperationException($"no audio output (waveOutOpen {status})");
        }
    }

    /// <summary>Queues PCM bytes (little-endian 16-bit); a byte left over from an odd count waits for the next call.</summary>
    public void Write(ReadOnlySpan<byte> pcm)
    {
        Release(wait: false);
        if (pcm.IsEmpty)
        {
            return;
        }
        int length = pcm.Length + (_hasOdd ? 1 : 0);
        int even = length & ~1;
        if (even == 0)
        {
            _odd = pcm[0];
            _hasOdd = true;
            return;
        }
        var data = Marshal.AllocHGlobal(even);
        int at = 0;
        if (_hasOdd)
        {
            Marshal.WriteByte(data, _odd);
            at = 1;
        }
        int take = even - at;
        Marshal.Copy(pcm[..take].ToArray(), 0, data + at, take);
        _hasOdd = take < pcm.Length;
        if (_hasOdd)
        {
            _odd = pcm[take];
        }
        var header = Marshal.AllocHGlobal(HeaderSize);
        Marshal.StructureToPtr(new WaveHdr { Data = data, BufferLength = even }, header, false);
        waveOutPrepareHeader(_handle, header, HeaderSize);
        waveOutWrite(_handle, header, HeaderSize);
        _queued.Add(header);
    }

    /// <summary>Waits until everything queued has played.</summary>
    public async Task DrainAsync(CancellationToken cancel = default)
    {
        while (Release(wait: false) > 0)
        {
            await Task.Delay(50, cancel);
        }
    }

    /// <summary>Frees the buffers that have played; gives how many are still queued.</summary>
    private int Release(bool wait)
    {
        for (int i = _queued.Count - 1; i >= 0; i--)
        {
            var header = _queued[i];
            var hdr = Marshal.PtrToStructure<WaveHdr>(header);
            if (!wait && (hdr.Flags & WhdrDone) == 0)
            {
                continue;
            }
            waveOutUnprepareHeader(_handle, header, HeaderSize);
            Marshal.FreeHGlobal(hdr.Data);
            Marshal.FreeHGlobal(header);
            _queued.RemoveAt(i);
        }
        return _queued.Count;
    }

    /// <summary>Stops at once, dropping what has not played.</summary>
    public void Dispose()
    {
        waveOutReset(_handle);   // marks every queued buffer done
        Release(wait: true);
        waveOutClose(_handle);
    }
}
