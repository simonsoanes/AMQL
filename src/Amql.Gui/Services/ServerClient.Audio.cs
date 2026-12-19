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
}
