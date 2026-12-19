using System.IO;
using System.Net.Http;
using System.Text.Json.Nodes;

namespace Amql.Gui.Services;

public sealed partial class ServerClient
{
    /// <summary>Sends an audio file to <c>/v1/audio/transcriptions</c> with <c>stream</c> on; each piece of the
    /// transcript goes to <paramref name="onText"/> as it is said. Returns the whole transcript.</summary>
    public async Task<string> TranscribeAsync(string file, string model, string? language, Action<string> onText, CancellationToken cancel)
    {
        var request = Request(HttpMethod.Post, "/v1/audio/transcriptions");
        var form = new MultipartFormDataContent
        {
            { new ByteArrayContent(await File.ReadAllBytesAsync(file, cancel)), "file", Path.GetFileName(file) },
            { new StringContent(model), "model" },
            { new StringContent("true"), "stream" },
        };
        if (!string.IsNullOrWhiteSpace(language))
        {
            form.Add(new StringContent(language.Trim()), "language");
        }
        request.Content = form;
        using var response = await _http.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, cancel);
        if (!response.IsSuccessStatusCode)
        {
            string error = await response.Content.ReadAsStringAsync(cancel);
            string message = JsonNode.Parse(error)?["error"]?["message"]?.GetValue<string>() ?? error;
            throw new HttpRequestException($"HTTP {(int)response.StatusCode}: {message}");
        }
        using var reader = new StreamReader(await response.Content.ReadAsStreamAsync(cancel));
        string? line;
        string text = "";
        while ((line = await reader.ReadLineAsync(cancel)) is not null)
        {
            if (!line.StartsWith("data: ", StringComparison.Ordinal))
            {
                continue;
            }
            var e = JsonNode.Parse(line[6..]);
            switch (e?["type"]?.GetValue<string>())
            {
                case "transcript.text.delta":
                    onText(e["delta"]!.GetValue<string>());
                    break;
                case "transcript.text.done":
                    text = e["text"]!.GetValue<string>();
                    break;
                default:
                    if (e?["error"]?["message"]?.GetValue<string>() is { } failed)
                    {
                        throw new HttpRequestException(failed);
                    }
                    break;
            }
        }
        return text;
    }

    /// <summary>The voices of <c>/v1/audio/voices</c>, by name.</summary>
    public async Task<List<string>> VoicesAsync(CancellationToken cancel)
    {
        using var response = await _http.SendAsync(Request(HttpMethod.Get, "/v1/audio/voices"), cancel);
        string body = await response.Content.ReadAsStringAsync(cancel);
        if (!response.IsSuccessStatusCode)
        {
            throw new HttpRequestException($"HTTP {(int)response.StatusCode}: {JsonNode.Parse(body)?["error"]?["message"]?.GetValue<string>() ?? body}");
        }
        return JsonNode.Parse(body)!["data"]!.AsArray().Select(v => v!["id"]!.GetValue<string>()).ToList();
    }

    /// <summary>Says <paramref name="text"/> through <c>/v1/audio/speech</c> as a streamed WAV, read to the end;
    /// returns the WAV (its lengths filled in) and the seconds until the first audio came. With
    /// <paramref name="onAudio"/>, it is handed the sample rate and each piece of 16-bit PCM as it arrives.</summary>
    public async Task<(byte[] Wav, double FirstAudio)> SpeakAsync(string text, string model, string voice, CancellationToken cancel,
        Action<int, byte[]>? onAudio = null)
    {
        var request = Request(HttpMethod.Post, "/v1/audio/speech");
        request.Content = new StringContent(new JsonObject { ["model"] = model, ["input"] = text, ["voice"] = voice, ["response_format"] = "wav" }.ToJsonString(),
            System.Text.Encoding.UTF8, "application/json");
        var clock = System.Diagnostics.Stopwatch.StartNew();
        using var response = await _http.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, cancel);
        if (!response.IsSuccessStatusCode)
        {
            string error = await response.Content.ReadAsStringAsync(cancel);
            throw new HttpRequestException($"HTTP {(int)response.StatusCode}: {JsonNode.Parse(error)?["error"]?["message"]?.GetValue<string>() ?? error}");
        }
        double first = clock.Elapsed.TotalSeconds;
        using var stream = await response.Content.ReadAsStreamAsync(cancel);
        using var all = new MemoryStream();
        var buffer = new byte[16384];
        int read;
        while ((read = await stream.ReadAsync(buffer, cancel)) > 0)
        {
            long before = all.Length;
            all.Write(buffer, 0, read);
            // The first 44 bytes are the header (the rate at 24); the rest is PCM, handed on as it comes.
            if (onAudio is not null && all.Length > 44)
            {
                int rate = BitConverter.ToInt32(all.GetBuffer(), 24);
                long from = Math.Max(before, 44);
                onAudio(rate, all.GetBuffer().AsSpan((int)from, (int)(all.Length - from)).ToArray());
            }
        }
        var wav = all.ToArray();
        if (wav.Length >= 44)
        {
            BitConverter.TryWriteBytes(wav.AsSpan(4), wav.Length - 8);
            BitConverter.TryWriteBytes(wav.AsSpan(40), wav.Length - 44);
        }
        return (wav, first);
    }
}
