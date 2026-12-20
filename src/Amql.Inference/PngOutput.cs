using System.Buffers.Binary;
using System.IO.Compression;

namespace Amql.Inference;

public static class PngOutput
{
    public static byte[] Encode(RgbImage image, CancellationToken cancel = default)
    {
        using var output = new MemoryStream();
        output.Write([137, 80, 78, 71, 13, 10, 26, 10]);
        Span<byte> header = stackalloc byte[13];
        header.Clear();
        BinaryPrimitives.WriteInt32BigEndian(header, image.Width);
        BinaryPrimitives.WriteInt32BigEndian(header[4..], image.Height);
        header[8] = 8;
        header[9] = 2;
        Chunk("IHDR"u8, header);
        using var data = new MemoryStream();
        using (var z = new ZLibStream(data, CompressionLevel.Fastest, true))
        {
            int stride = image.Width * 3;
            for (int y = 0; y < image.Height; y++)
            {
                cancel.ThrowIfCancellationRequested();
                z.WriteByte(0);
                z.Write(image.Pixels.AsSpan(y * stride, stride));
            }
        }
        Chunk("IDAT"u8, data.GetBuffer().AsSpan(0, (int)data.Length));
        Chunk("IEND"u8, []);
        return output.ToArray();

        void Chunk(ReadOnlySpan<byte> type, ReadOnlySpan<byte> payload)
        {
            Span<byte> word = stackalloc byte[4];
            BinaryPrimitives.WriteInt32BigEndian(word, payload.Length);
            output.Write(word);
            int start = (int)output.Position;
            output.Write(type);
            output.Write(payload);
            uint crc = uint.MaxValue;
            foreach (byte b in output.GetBuffer().AsSpan(start, 4 + payload.Length))
            {
                crc ^= b;
                for (int i = 0; i < 8; i++) crc = (crc >> 1) ^ ((crc & 1) == 0 ? 0 : 0xedb88320u);
            }
            BinaryPrimitives.WriteUInt32BigEndian(word, ~crc);
            output.Write(word);
        }
    }
}
