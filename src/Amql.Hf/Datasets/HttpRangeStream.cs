using System.Net;
using System.Net.Http.Headers;

namespace Amql.Hf.Datasets;

/// <summary>
/// One file of a dataset on the Hub as a read-only, seekable stream over HTTP range requests: reading goes on through
/// one response while the reads follow each other, a seek elsewhere starts a new range, and what was read last (up to a
/// megabyte) is kept so a short step back costs no request. A dropped connection carries on from where it was, up to
/// five times. <see cref="ReadAt"/> fetches an exact range (for Parquet's column chunks). Nothing is written to disk.
/// </summary>
public sealed class HttpRangeStream : Stream
{
    private const int BufferSize = 1 << 20;
    private const int Attempts = 5;

    private readonly HfDataFile _file;
    private readonly string _url;
    private readonly byte[] _buffer = new byte[BufferSize];
    private long _bufferStart;
    private int _bufferLength;
    private HttpResponseMessage? _response;
    private Stream? _body;
    private long _bodyPosition;
    private long _position;
    private long _length;

    /// <param name="length">The file's size when known; -1 asks the Hub.</param>
    public HttpRangeStream(HfDataFile file, long length = -1)
    {
        _file = file;
        _url = HfDatasets.FileUrl(file);
        _length = length >= 0 ? length : file.Size;
        if (_length < 0)
        {
            // One byte's range answers with the whole size in Content-Range.
            var probe = ReadAt(0, 1, allowShort: true);
            _ = probe;
        }
    }

    public HfDataFile File => _file;

    public override bool CanRead => true;
    public override bool CanSeek => true;
    public override bool CanWrite => false;
    public override long Length => _length;

    public override long Position
    {
        get => _position;
        set => _position = Math.Clamp(value, 0, Math.Max(0, _length));
    }

    public override long Seek(long offset, SeekOrigin origin)
    {
        Position = origin switch
        {
            SeekOrigin.Begin => offset,
            SeekOrigin.Current => _position + offset,
            _ => _length + offset,
        };
        return _position;
    }

    public override int Read(byte[] buffer, int offset, int count) => Read(buffer.AsSpan(offset, count));

    public override int ReadByte()
    {
        if (_position >= _bufferStart && _position < _bufferStart + _bufferLength)
        {
            return _buffer[(int)(_position++ - _bufferStart)];
        }
        Span<byte> one = stackalloc byte[1];
        return Read(one) == 1 ? one[0] : -1;
    }

    public override int Read(Span<byte> destination)
    {
        if (destination.Length == 0 || _position >= _length)
        {
            return 0;
        }
        if (_position < _bufferStart || _position >= _bufferStart + _bufferLength)
        {
            Fill(_position);
            if (_bufferLength == 0)
            {
                return 0;
            }
        }
        int at = (int)(_position - _bufferStart);
        int n = Math.Min(destination.Length, _bufferLength - at);
        _buffer.AsSpan(at, n).CopyTo(destination);
        _position += n;
        return n;
    }

    /// <summary>Refills the buffer from <paramref name="at"/>: from the open response when it is there, else from a new range.</summary>
    private void Fill(long at)
    {
        for (int attempt = 1; ; attempt++)
        {
            try
            {
                if (_body is null || _bodyPosition != at)
                {
                    Open(at);
                }
                int total = 0;
                int want = (int)Math.Min(BufferSize, _length - at);
                // A few reads, so a step back over what was just read finds it in the buffer.
                while (total < want && total < (64 << 10))
                {
                    int n = _body!.Read(_buffer, total, want - total);
                    if (n <= 0)
                    {
                        break;
                    }
                    total += n;
                }
                if (total == 0 && want > 0)
                {
                    throw new IOException($"the Hub's answer for {_file.Path} ended at byte {at:N0} of {_length:N0}");
                }
                _bufferStart = at;
                _bufferLength = total;
                _bodyPosition = at + total;
                return;
            }
            catch (Exception e) when (attempt < Attempts && e is IOException or HttpRequestException && e is not HfDatasetException)
            {
                CloseBody();
                Thread.Sleep(TimeSpan.FromSeconds(attempt));
            }
        }
    }

    private void Open(long at)
    {
        CloseBody();
        var response = Send(at, null, out _);
        _response = response;
        _body = response.Content.ReadAsStream();
        _bodyPosition = at;
    }

    /// <summary>Exactly <paramref name="count"/> bytes from <paramref name="offset"/>, in one range request (retried).</summary>
    public byte[] ReadAt(long offset, int count) => ReadAt(offset, count, allowShort: false);

    private byte[] ReadAt(long offset, int count, bool allowShort)
    {
        for (int attempt = 1; ; attempt++)
        {
            try
            {
                using var response = Send(offset, offset + count - 1, out _);
                using var body = response.Content.ReadAsStream();
                var bytes = new byte[count];
                int total = 0;
                while (total < count)
                {
                    int n = body.Read(bytes, total, count - total);
                    if (n <= 0)
                    {
                        break;
                    }
                    total += n;
                }
                if (total < count && !allowShort)
                {
                    throw new IOException($"the Hub sent {total:N0} of {count:N0} bytes of {_file.Path} from byte {offset:N0}");
                }
                return total == count ? bytes : bytes[..total];
            }
            catch (Exception e) when (attempt < Attempts && e is IOException or HttpRequestException && e is not HfDatasetException)
            {
                Thread.Sleep(TimeSpan.FromSeconds(attempt));
            }
        }
    }

    /// <summary>A range request; follows the Hub's redirect to its CDN once and reuses the signed address until it is refused.</summary>
    private HttpResponseMessage Send(long from, long? to, out bool redirected)
    {
        redirected = HfDatasets.TryRedirect(_url, out string target);
        string url = redirected ? target : _url;
        for (int round = 0; round < 2; round++)
        {
            var request = new HttpRequestMessage(HttpMethod.Get, url);
            request.Headers.Range = new RangeHeaderValue(from, to);
            if (!redirected && HfDatasets.Token() is { } token)
            {
                request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", token);
            }
            HttpResponseMessage response;
            try
            {
                response = HfDatasets.Http.Send(request, HttpCompletionOption.ResponseHeadersRead);
            }
            finally
            {
                request.Dispose();
            }
            if (redirected && response.StatusCode is HttpStatusCode.Forbidden or HttpStatusCode.Unauthorized or HttpStatusCode.NotFound or HttpStatusCode.Gone)
            {
                // The signed address expired: ask the Hub again.
                response.Dispose();
                HfDatasets.ForgetRedirect(_url);
                url = _url;
                redirected = false;
                continue;
            }
            if (response.StatusCode == HttpStatusCode.RequestedRangeNotSatisfiable)
            {
                response.Dispose();
                throw new IOException($"{_file.Path}: byte {from:N0} is past the end of the file");
            }
            if (!response.IsSuccessStatusCode)
            {
                var status = response.StatusCode;
                response.Dispose();
                if (HfDatasets.IsTransient(status))
                {
                    throw new IOException($"the Hub answered {(int)status} {status} for {_file.Path}");
                }
                throw HfDatasets.Refusal(status, new HfDatasetRef(_file.Repo, _file.Commit, _file.Path));
            }
            if (response.StatusCode != HttpStatusCode.PartialContent && from > 0)
            {
                response.Dispose();
                throw new HfDatasetException($"the server for {_file.Path} does not answer range requests, so it cannot be read where it is");
            }
            if (!redirected && response.RequestMessage?.RequestUri is { } final && final.ToString() != _url)
            {
                HfDatasets.Redirected(_url, final.ToString());
            }
            if (response.Content.Headers.ContentRange?.Length is { } total)
            {
                if (_length < 0)
                {
                    _length = total;
                    HfDatasets.RememberSize(_file, total);
                }
            }
            else if (_length < 0 && response.StatusCode == HttpStatusCode.OK && response.Content.Headers.ContentLength is { } whole)
            {
                _length = whole;
                HfDatasets.RememberSize(_file, whole);
            }
            return response;
        }
        throw new HfDatasetException($"the Hub keeps refusing {_file.Path}");
    }

    private void CloseBody()
    {
        _body?.Dispose();
        _response?.Dispose();
        _body = null;
        _response = null;
    }

    public override void Flush()
    {
    }

    public override void SetLength(long value) => throw new NotSupportedException();

    public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();

    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            CloseBody();
        }
        base.Dispose(disposing);
    }
}
