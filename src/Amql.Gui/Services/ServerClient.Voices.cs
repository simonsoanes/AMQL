using System.IO;
using System.Net.Http;
using System.Text.Json.Nodes;

namespace Amql.Gui.Services;

public sealed partial class ServerClient
{
    /// <summary>
    /// Trains a voice on the server (<c>POST /amql/voices/train</c>): sends <paramref name="fields"/> (name, aliases,
    /// credits, language, pace and the rest, as the endpoint names them), the speaker's <paramref name="recordings"/>
    /// and any <paramref name="paceRecordings"/>, and hands each progress message to <paramref name="onProgress"/>.
    /// Returns the <c>done</c> event (the stored voice and its report); throws with the server's message on an error.
    /// </summary>
    public async Task<JsonObject> TrainVoiceAsync(IReadOnlyDictionary<string, string> fields, IReadOnlyList<string> recordings,
        IReadOnlyList<string> paceRecordings, Action<string> onProgress, CancellationToken cancel)
    {
        var form = new MultipartFormDataContent();
        foreach (var (key, value) in fields)
        {
            if (!string.IsNullOrWhiteSpace(value))
            {
                form.Add(new StringContent(value.Trim()), key);
            }
        }
        foreach (string file in recordings)
        {
            form.Add(new ByteArrayContent(await File.ReadAllBytesAsync(file, cancel)), "file", Path.GetFileName(file));
        }
        foreach (string file in paceRecordings)
        {
            form.Add(new ByteArrayContent(await File.ReadAllBytesAsync(file, cancel)), "pace_file", Path.GetFileName(file));
        }
        var request = Request(HttpMethod.Post, "/amql/voices/train");
        request.Content = form;
        using var response = await _http.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, cancel);
        if (!response.IsSuccessStatusCode)
        {
            string error = await response.Content.ReadAsStringAsync(cancel);
            string message = (JsonNode.Parse(error) as JsonObject)?["error"]?["message"]?.GetValue<string>() ?? error;
            throw new HttpRequestException($"HTTP {(int)response.StatusCode}: {message}");
        }
        using var reader = new StreamReader(await response.Content.ReadAsStreamAsync(cancel));
        while (await reader.ReadLineAsync(cancel) is { } line)
        {
            if (!line.StartsWith("data: ", StringComparison.Ordinal) || JsonNode.Parse(line[6..]) is not JsonObject e)
            {
                continue;
            }
            switch ((string?)e["type"])
            {
                case "progress":
                    onProgress((string?)e["message"] ?? "");
                    break;
                case "error":
                    throw new HttpRequestException((string?)e["message"] ?? "the run failed");
                case "done":
                    return e;
            }
        }
        throw new HttpRequestException("the server ended the reply before the run was done");
    }
}
