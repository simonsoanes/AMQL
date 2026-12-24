using System.Text.Json;
using System.Text.Json.Nodes;

namespace Amql.Server;

public sealed record ImageRequest(string Prompt, string Size, int? Seed);

public interface IImageBackend
{
    string Id { get; }
    string Quantization { get; }
    Task<byte[]> GeneratePngAsync(ImageRequest request, CancellationToken cancel);
}

internal sealed class NativeImageBackend : IImageBackend, IDisposable
{
    private readonly Amql.Inference.NativeImageModel _model;
    public string Id { get; }
    public string Quantization => _model.Quantization;
    public IDisposable SuspendResidency() => _model.SuspendResidency(background: true);
    public void Dispose() => _model.Dispose();

    public static bool IsImageContainer(string path)
    {
        if (!File.Exists(Path.Combine(path, "system_graph.json"))) return false;
        try
        {
            using var container = Amql.Vindex3.Vindex3Container.Open(path);
            return container.Graph?.Image != null;
        }
        catch (Exception e) when (e is IOException or JsonException or Amql.Vindex3.ContainerException)
        {
            // Keep the normal model loader's diagnostics for unreadable containers.
            return false;
        }
    }

    public NativeImageBackend(string spec)
    {
        int eq = spec.IndexOf('=');
        Id = eq < 0 ? "image" : spec[..eq];
        if (string.IsNullOrWhiteSpace(Id) || Id.Contains('/'))
            throw new ArgumentException("Invalid image model ID.");
        _model = Amql.Inference.NativeImageModel.Load(spec[(eq + 1)..], work =>
            ModelHost.DeviceTurns.Run(() => { work(); return true; }));
    }

    public Task<byte[]> GeneratePngAsync(ImageRequest request, CancellationToken cancel)
    {
        var dimensions = request.Size.Split('x');
        int width = int.Parse(dimensions[0]), height = int.Parse(dimensions[1]);
        _model.ValidateSize(width, height);
        return Task.Run(() =>
        {
            using var demand = Amql.Inference.Scheduling.GpuGovernor.Shared.Open(Amql.Inference.Scheduling.GpuWork.Interactive);
            var rgb = _model.Generate(request.Prompt, width, height, request.Seed ?? Random.Shared.Next(), cancel);
            return Amql.Inference.PngOutput.Encode(rgb, cancel);
        }, cancel);
    }
}

// Foreground requests never wait on an image. Recheck after every wakeup so a
// burst of queued images cannot monopolize the worker between chat turns.
internal sealed class ImageQueue
{
    private readonly SemaphoreSlim _slot = new(1);
    private readonly object _sync = new();
    private int _active;
    private TaskCompletionSource? _idle;

    public IDisposable Foreground()
    {
        lock (_sync)
        {
            if (++_active == 1) _idle = new(TaskCreationOptions.RunContinuationsAsynchronously);
        }
        return new Lease(this);
    }

    private sealed class Lease(ImageQueue queue) : IDisposable
    {
        public void Dispose()
        {
            lock (queue._sync)
            {
                if (--queue._active == 0) queue._idle!.SetResult();
            }
        }
    }

    public async Task<byte[]> Run(IImageBackend backend, ImageRequest request, CancellationToken cancel)
    {
        await _slot.WaitAsync(cancel);
        try
        {
            while (true)
            {
                Task idle;
                lock (_sync)
                {
                    if (_active == 0) break;
                    idle = _idle!.Task;
                }
                await idle.WaitAsync(cancel);
            }
            cancel.ThrowIfCancellationRequested();
            return await backend.GeneratePngAsync(request, cancel);
        }
        finally { _slot.Release(); }
    }
}

public static partial class ServerApp
{
    private static JsonObject ImageJson(IImageBackend backend) => new()
    {
        ["id"] = backend.Id, ["object"] = "model", ["owned_by"] = "amql",
        ["created"] = 0, ["output_type"] = "image", ["quantization"] = backend.Quantization,
        ["capabilities"] = JsonSerializer.SerializeToNode(CapabilityNames(Capability.ImageGeneration)),
    };

    private static async Task<IResult> GenerateImage(HttpContext ctx, IImageBackend? backend, ImageQueue queue)
    {
        using var doc = await ReadBody(ctx);
        var body = doc.RootElement;
        if (body.ValueKind != JsonValueKind.Object) throw new ApiException(400, "Expected a JSON object");
        string? Field(string key) => !body.TryGetProperty(key, out var v) ? null :
            v.ValueKind == JsonValueKind.String ? v.GetString() : throw new ApiException(400, $"{key} must be a string");
        int? Number(string key) => !body.TryGetProperty(key, out var v) ? null :
            v.ValueKind == JsonValueKind.Number && v.TryGetInt32(out int n) ? n : throw new ApiException(400, $"{key} must be an integer");
        string? prompt = Field("prompt");
        if (string.IsNullOrWhiteSpace(prompt) || prompt.Length > 16384)
            throw new ApiException(400, "Provide a nonempty prompt up to 16384 characters");
        string size = Field("size") ?? "1024x1024";
        var dimensions = size.Split('x');
        if (dimensions.Length != 2 || dimensions.Any(d => !int.TryParse(d, System.Globalization.NumberStyles.None,
                System.Globalization.CultureInfo.InvariantCulture, out int pixels) || pixels is < 1 or > 4096))
            throw new ApiException(400, "size must be WIDTHxHEIGHT, up to 4096 per side");
        if (Number("n") is not (null or 1) || Field("response_format") is not (null or "b64_json"))
            throw new ApiException(400, "Only n=1 and response_format=b64_json are supported");
        var request = new ImageRequest(prompt, size, Number("seed"));
        if (Field("model") is { } model && model != backend?.Id) throw ModelRegistry.NotFound(model);
        if (backend == null) throw new ApiException(503, "No image generator configured", "server_error");
        byte[] png;
        try
        {
            png = await queue.Run(backend, request, ctx.RequestAborted);
        }
        catch (Amql.Inference.ImageException e)
        {
            throw new ApiException(400, e.Message);
        }
        catch (OperationCanceledException) when (!ctx.RequestAborted.IsCancellationRequested)
        {
            throw new ApiException(504, "Image generation timed out", "server_error");
        }
        catch (Exception e) when (e is not OperationCanceledException)
        {
            Log($"Image generation failed: {e}");
            throw new ApiException(500, "Image generation failed", "server_error");
        }
        if (png.Length > 32 << 20 || !png.AsSpan().StartsWith(new byte[] { 137, 80, 78, 71, 13, 10, 26, 10 }))
            throw new ApiException(500, "Expected a PNG up to 32 MiB", "server_error");
        return Results.Json(new { created = DateTimeOffset.UtcNow.ToUnixTimeSeconds(), data = new[] { new { b64_json = png } } });
    }
}
