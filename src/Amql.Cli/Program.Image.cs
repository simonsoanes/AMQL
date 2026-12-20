using System.Net.Http.Json;
using System.Text.Json.Nodes;

namespace Amql.Cli;

internal static partial class Program
{
    private static int ImageCommand(string[] args)
    {
        string? prompt = OptionValue(args, "--prompt");
        if (string.IsNullOrWhiteSpace(prompt))
            throw new CliException("image --prompt TEXT [--container DIR | --server URL] [--model ID] [--size WIDTHxHEIGHT] [--seed INT] [--out image.png]");
        string server = OptionValue(args, "--server") ?? "http://127.0.0.1:8000";
        string path = OptionValue(args, "--out") ?? "image.png";
        var body = new JsonObject { ["prompt"] = prompt, ["size"] = OptionValue(args, "--size") ?? "1024x1024" };
        if (OptionValue(args, "--model") is { } model) body["model"] = model;
        if (OptionValue(args, "--seed") is { } seed)
            body["seed"] = int.TryParse(seed, out int n) ? n : throw new CliException("--seed needs an integer");
        if (OptionValue(args, "--container") is { } directory)
        {
            if (OptionValue(args, "--server") != null || body.ContainsKey("model"))
                throw new CliException("Use --container alone for local inference.");
            string[] dims = body["size"]!.ToString().Split('x');
            if (dims.Length != 2 || !int.TryParse(dims[0], out int w) || !int.TryParse(dims[1], out int h))
                throw new CliException("Use --size WIDTHxHEIGHT.");
            using var engine = Amql.Inference.NativeImageModel.Load(directory);
            var rgb = engine.Generate(prompt, w, h, body["seed"]?.GetValue<int>() ?? Random.Shared.Next());
            return SavePng(path, Amql.Inference.PngOutput.Encode(rgb));
        }
        using var client = new HttpClient { Timeout = TimeSpan.FromMinutes(16) };
        if (OptionValue(args, "--api-key") is { } key)
            client.DefaultRequestHeaders.Authorization = new("Bearer", key);
        using var response = client.PostAsJsonAsync(server.TrimEnd('/') + "/v1/images/generations", body).GetAwaiter().GetResult();
        var result = response.Content.ReadFromJsonAsync<JsonObject>().GetAwaiter().GetResult();
        if (!response.IsSuccessStatusCode)
            throw new CliException(result?["error"]?["message"]?.ToString() ?? response.StatusCode.ToString());
        byte[] bytes = Convert.FromBase64String(result?["data"]?[0]?["b64_json"]?.GetValue<string>()
            ?? throw new CliException("Missing image data"));
        return SavePng(path, bytes);
    }

    private static int SavePng(string path, byte[] bytes)
    {
        using var output = new FileStream(path, FileMode.CreateNew, FileAccess.Write);
        output.Write(bytes);
        Console.WriteLine(path);
        return 0;
    }
}
