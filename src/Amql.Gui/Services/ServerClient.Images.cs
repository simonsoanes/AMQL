using System.Net.Http;
using System.Net.Http.Json;
using System.Text.Json.Nodes;

namespace Amql.Gui.Services;

public sealed partial class ServerClient
{
    public async Task<byte[]> GenerateImageAsync(string model, string prompt, string size, int? seed, CancellationToken cancel)
    {
        using var request = Request(HttpMethod.Post, "/v1/images/generations");
        var body = new JsonObject { ["model"] = model, ["prompt"] = prompt, ["size"] = size };
        if (seed.HasValue) body["seed"] = seed.Value;
        request.Content = JsonContent.Create(body);
        using var response = await _http.SendAsync(request, cancel);
        var result = await response.Content.ReadFromJsonAsync<JsonObject>(cancel);
        if (!response.IsSuccessStatusCode)
            throw new HttpRequestException(result?["error"]?["message"]?.ToString() ?? response.StatusCode.ToString());
        return Convert.FromBase64String(result?["data"]?[0]?["b64_json"]?.GetValue<string>()
            ?? throw new HttpRequestException("Missing image data"));
    }
}
