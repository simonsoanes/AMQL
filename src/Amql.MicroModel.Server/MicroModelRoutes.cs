using System.Net.WebSockets;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.MicroModel.Engine;
using Amql.MicroModel.Hosting;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;

namespace Amql.MicroModel.Server;

/// <summary>How the routes fit their server.</summary>
public sealed class MicroModelRouteOptions
{
    /// <summary>
    /// Called before any route that changes a model (create, delete, snapshot, promote, rollback, checkpoint, train,
    /// observe, and binding or predicting on the live model, which learns); it throws to refuse. The server's own API
    /// key check runs before every route already.
    /// </summary>
    public Action<HttpContext>? Manager { get; init; }

    /// <summary>Cancelled when the server begins to stop: open streams close (before the host checkpoints and goes).</summary>
    public CancellationToken Stopping { get; init; }

    /// <summary>Frames one stream connection may send a second; past it the connection is slowed, not closed.</summary>
    public int MaxFramesPerSecond { get; init; } = 20_000;

    /// <summary>Stream connections open at once, from everyone; past it a new one is refused with 429.</summary>
    public int MaxStreams { get; init; } = 1024;

    /// <summary>Stream connections open at once from one client address; past it a new one is refused with 429.</summary>
    public int MaxStreamsPerClient { get; init; } = 64;
}

/// <summary>
/// <c>/amql/micromodels</c>: the JSON control plane and the binary data plane (docs/micromodels.md). Micromodels are
/// models of the server's model list (the catalog); these routes are their own operations.
/// <code>
/// POST   /amql/micromodels                          create an empty live model (MicroModelSpec JSON)
/// GET    /amql/micromodels                          list
/// GET    /amql/micromodels/manifest                 descriptors of the promoted versions
/// GET    /amql/micromodels/stream                   WebSocket, binary frames (MicroWire)
/// GET    /amql/micromodels/{key}                    describe (with its live counters and latencies)
/// DELETE /amql/micromodels/{key}                    delete: unlisted, its container deleted
/// GET    /amql/micromodels/{key}/versions           versions
/// POST   /amql/micromodels/{key}/snapshot           freeze the live weights as a version ({"promote": true})
/// POST   /amql/micromodels/{key}/promote            {"version": n}
/// POST   /amql/micromodels/{key}/rollback           {"version": n}: the live model takes version n's weights
/// POST   /amql/micromodels/{key}/checkpoint         write the live weights to the container now
/// POST   /amql/micromodels/{key}/train              {"ticks": n}: train the live model n ticks' steps (default 1)
/// GET    /amql/micromodels/{key}/versions/{n}/artifact   the artifact (X-Artifact-Sha256)
/// POST   /amql/micromodels/{key}/predict            JSON convenience: {"features": [[…]], "schema_hash": "…", "version": "live"|"promoted"|n}
/// POST   /amql/micromodels/{key}/observe            JSON convenience: {"features": [[…]], "targets": [[…]], "weights"|"rewards": […], "schema_hash": "…"}
/// </code>
/// </summary>
public static class MicroModelRoutes
{
    private const string Root = "/amql/micromodels";

    /// <summary>The routes over a catalog made on first use (a server that never sees a micromodel request allocates nothing).</summary>
    public static void Map(IEndpointRouteBuilder app, Func<IMicroModelCatalog> catalogOf, MicroModelRouteOptions? options = null)
    {
        var o = options ?? new MicroModelRouteOptions();
        void Manage(HttpContext ctx) => o.Manager?.Invoke(ctx);
        async Task<IMicroModelCatalog> Open(string key, CancellationToken cancel)
        {
            var catalog = catalogOf();
            await catalog.EnsureOpenAsync(key, cancel);
            return catalog;
        }

        app.MapPost(Root, (Delegate)(async (HttpContext ctx) => await Guard(ctx, async () =>
        {
            Manage(ctx);
            var spec = MicroModelSpec.Parse(await Body(ctx));
            var catalog = catalogOf();
            await catalog.CreateAsync(spec, ctx.RequestAborted);
            ctx.Response.StatusCode = 201;
            ctx.Response.Headers.Location = $"{Root}/{spec.Key}";
            await Json(ctx, catalog.Host.Describe(spec.Key));
        })));
        app.MapGet(Root, (Delegate)(async (HttpContext ctx) => await Guard(ctx, () =>
        {
            var catalog = catalogOf();
            var data = new JsonArray();
            foreach (var key in catalog.Keys)
            {
                data.Add(Safe(() => Describe(catalog, key)) ?? Unloaded(key));
            }
            return Json(ctx, new JsonObject { ["object"] = "list", ["data"] = data });
        })));
        app.MapGet(Root + "/manifest", (Delegate)(async (HttpContext ctx) => await Guard(ctx, async () =>
        {
            // from the open models and the containers of the others: reading the manifest loads nothing
            var catalog = catalogOf();
            var keys = catalog.Keys;
            var open = keys.Any(catalog.IsOpen) ? catalog.Host.Manifest() : null;
            var entries = ((JsonArray?)open?["models"])?.Select(m => (JsonObject)m!.DeepClone()).ToList() ?? [];
            var have = entries.Select(m => m["model_key"]!.GetValue<string>()).ToHashSet(StringComparer.Ordinal);
            foreach (var key in keys.Where(k => !have.Contains(k)))
            {
                if (Safe(() => MicroModelHost.ManifestEntry(key, catalog.DirOf(key))) is { } entry)
                {
                    entries.Add(entry);
                }
            }
            await Json(ctx, new JsonObject
            {
                ["generated"] = DateTime.UtcNow.ToString("O"),
                ["models"] = new JsonArray(entries.OrderBy(m => m["model_key"]!.GetValue<string>(), StringComparer.Ordinal).Select(m => (JsonNode?)m).ToArray()),
            });
        })));
        var streams = new StreamCount();
        app.MapGet(Root + "/stream", (Delegate)(async (HttpContext ctx) => await Stream(ctx, catalogOf(), o, streams)));
        app.MapGet(Root + "/{key}", (Delegate)(async (HttpContext ctx, string key) => await Guard(ctx, async () =>
            await Json(ctx, Describe(catalogOf(), key)))));
        app.MapDelete(Root + "/{key}", (Delegate)(async (HttpContext ctx, string key) => await Guard(ctx, async () =>
        {
            Manage(ctx);
            await catalogOf().DeleteAsync(key, ctx.RequestAborted);
            await Json(ctx, new JsonObject { ["id"] = key, ["object"] = "micromodel", ["deleted"] = true });
        })));
        app.MapGet(Root + "/{key}/versions", (Delegate)(async (HttpContext ctx, string key) => await Guard(ctx, async () =>
        {
            var catalog = catalogOf();
            var (versions, promoted) = catalog.IsOpen(key)
                ? (catalog.Host.Versions(key), catalog.Host.PromotedVersion(key))
                : MicroModelHost.VersionsClosed(catalog.DirOf(key));
            await Json(ctx, new JsonObject
            {
                ["object"] = "list",
                ["promoted"] = promoted != 0 ? promoted : null,
                ["data"] = new JsonArray(versions.Select(v => (JsonNode?)MicroModelHost.VersionJson(key, v)).ToArray()),
            });
        })));
        app.MapPost(Root + "/{key}/snapshot", (Delegate)(async (HttpContext ctx, string key) => await Guard(ctx, async () =>
        {
            Manage(ctx);
            var body = await Body(ctx, optional: true);
            bool promote = body?["promote"]?.GetValue<bool>() ?? false;
            var v = (await Open(key, ctx.RequestAborted)).Host.Snapshot(key, promote);
            ctx.Response.StatusCode = 201;
            await Json(ctx, MicroModelHost.VersionJson(key, v));
        })));
        app.MapPost(Root + "/{key}/promote", (Delegate)(async (HttpContext ctx, string key) => await Guard(ctx, async () =>
        {
            Manage(ctx);
            var host = (await Open(key, ctx.RequestAborted)).Host;
            host.Promote(key, VersionField(await Body(ctx)));
            await Json(ctx, host.Describe(key));
        })));
        app.MapPost(Root + "/{key}/rollback", (Delegate)(async (HttpContext ctx, string key) => await Guard(ctx, async () =>
        {
            Manage(ctx);
            var host = (await Open(key, ctx.RequestAborted)).Host;
            host.Rollback(key, VersionField(await Body(ctx)));
            await Json(ctx, host.Describe(key));
        })));
        app.MapPost(Root + "/{key}/checkpoint", (Delegate)(async (HttpContext ctx, string key) => await Guard(ctx, async () =>
        {
            Manage(ctx);
            var catalog = catalogOf();
            if (catalog.IsOpen(key))
            {
                catalog.Host.Checkpoint(key);   // a model that is not open is as its container holds it already
            }
            await Json(ctx, Describe(catalog, key));
        })));
        app.MapPost(Root + "/{key}/train", (Delegate)(async (HttpContext ctx, string key) => await Guard(ctx, async () =>
        {
            Manage(ctx);
            var host = (await Open(key, ctx.RequestAborted)).Host;
            var body = await Body(ctx, optional: true);
            int ticks = body?["ticks"]?.GetValue<int>() ?? 1;
            if (ticks is < 1 or > 10_000)
            {
                throw Bad("'ticks' is 1 to 10000");
            }
            var b = host.Bind(key, host.Spec(key).Schema.Hash, MicroWire.Live);
            for (int i = 0; i < ticks; i++)
            {
                var tick = new MicroTick();
                tick.Train(b.Slot);
                await host.RunAsync(tick);
            }
            host.Engine.Quiesce();
            await Json(ctx, host.Describe(key));
        })));
        app.MapGet(Root + "/{key}/versions/{version:int}/artifact", (Delegate)(async (HttpContext ctx, string key, int version) => await Guard(ctx, async () =>
        {
            var catalog = catalogOf();
            string sha;
            var bytes = catalog.IsOpen(key)
                ? catalog.Host.ReadArtifact(key, version, out sha)
                : MicroModelHost.ReadArtifactClosed(key, catalog.DirOf(key), version, out sha);
            ctx.Response.ContentType = "application/octet-stream";
            ctx.Response.Headers["X-Artifact-Sha256"] = sha;
            ctx.Response.Headers.ETag = $"\"{sha}\"";
            ctx.Response.ContentLength = bytes.Length;
            await ctx.Response.Body.WriteAsync(bytes, ctx.RequestAborted);
        })));
        app.MapPost(Root + "/{key}/predict", (Delegate)(async (HttpContext ctx, string key) => await Guard(ctx, async () =>
        {
            var body = DataBody.Parse(await ReadCapped(ctx));
            int selector = Selector(body.Version);
            if (selector == MicroWire.Live)
            {
                Manage(ctx);
            }
            var host = (await Open(key, ctx.RequestAborted)).Host;
            var b = host.Bind(key, body.SchemaHash, selector);
            var (x, rows) = Matrix(body.Features, b.Inputs, "features");
            if (4L * rows * b.Outputs > MicroWire.MaxFrameBytes)
            {
                throw Bad($"one request predicts at most {MicroWire.MaxFrameBytes >> 20} MB of outputs: send fewer rows");
            }
            var y = new float[rows * b.Outputs];
            var tick = new MicroTick();
            tick.Predict(b.Slot, x, rows, y);
            await host.RunAsync(tick);
            await Json(ctx, new JsonObject
            {
                ["model"] = key,
                ["version"] = b.Version == MicroWire.Live ? "live" : b.Version,
                ["outputs"] = Rows(y, rows, b.Outputs),
            });
        })));
        app.MapPost(Root + "/{key}/observe", (Delegate)(async (HttpContext ctx, string key) => await Guard(ctx, async () =>
        {
            Manage(ctx);
            var body = DataBody.Parse(await ReadCapped(ctx));
            var host = (await Open(key, ctx.RequestAborted)).Host;
            var b = host.Bind(key, body.SchemaHash, MicroWire.Live);
            var (x, rows) = Matrix(body.Features, b.Inputs, "features");
            var (t, trows) = Matrix(body.Targets, b.Outputs, "targets");
            if (trows != rows)
            {
                throw Bad("one target row per feature row");
            }
            bool rewards = body.Rewards is not null;
            float[]? w = (body.Rewards ?? body.Weights)?.Values;
            if (w is not null && w.Length != rows)
            {
                throw Bad("one weight or reward per row");
            }
            var tick = new MicroTick();
            tick.Observe(b.Slot, x, t, rows, w, rewards);
            await host.RunAsync(tick);
            await Json(ctx, new JsonObject { ["model"] = key, ["observed"] = rows, ["total"] = b.Slot.Observations });
        })));
    }

    /// <summary>A model as it is: its live state when open, else from its container (nothing is loaded to describe it).</summary>
    private static JsonObject Describe(IMicroModelCatalog catalog, string key) =>
        catalog.IsOpen(key) ? catalog.Host.Describe(key) : MicroModelHost.DescribeClosed(key, catalog.DirOf(key));

    private static JsonObject Unloaded(string key) => new() { ["key"] = key, ["object"] = "micromodel", ["state"] = "unloaded" };

    // ── the data plane ─────────────────────────────────────────────────────────────────────────

    /// <summary>The stream connections open, all together and by client address.</summary>
    private sealed class StreamCount
    {
        private readonly object _gate = new();
        private readonly Dictionary<string, int> _byClient = new(StringComparer.Ordinal);
        private int _all;

        public string? TryTake(string client, MicroModelRouteOptions o)
        {
            lock (_gate)
            {
                if (_all >= o.MaxStreams)
                {
                    return $"the server has {o.MaxStreams} micromodel streams open, its limit";
                }
                int mine = _byClient.GetValueOrDefault(client);
                if (mine >= o.MaxStreamsPerClient)
                {
                    return $"this client has {o.MaxStreamsPerClient} micromodel streams open, the limit for one client: share a stream between channels";
                }
                _byClient[client] = mine + 1;
                _all++;
                return null;
            }
        }

        public void Give(string client)
        {
            lock (_gate)
            {
                _all--;
                if (--_byClient[client] == 0)
                {
                    _byClient.Remove(client);
                }
            }
        }
    }

    private static async Task Stream(HttpContext ctx, IMicroModelCatalog catalog, MicroModelRouteOptions o, StreamCount streams)
    {
        if (!ctx.WebSockets.IsWebSocketRequest)
        {
            await Error(ctx, 400, "websocket_required", "GET /amql/micromodels/stream is a WebSocket (binary frames, docs/micromodels.md)");
            return;
        }
        string client = ctx.Connection.RemoteIpAddress?.ToString() ?? "";
        if (streams.TryTake(client, o) is { } refused)
        {
            await Error(ctx, 429, "too_many_streams", refused);
            return;
        }
        try
        {
            await StreamTaken(ctx, catalog, o);
        }
        finally
        {
            streams.Give(client);
        }
    }

    private static async Task StreamTaken(HttpContext ctx, IMicroModelCatalog catalog, MicroModelRouteOptions o)
    {
        bool mayLearn = true;
        try
        {
            o.Manager?.Invoke(ctx);
        }
        catch (Exception)
        {
            mayLearn = false;   // frozen versions only
        }
        using var ws = await ctx.WebSockets.AcceptWebSocketAsync();
        var session = new MicroStreamSession(catalog, mayLearn);
        var frame = new FloatBuffer(64 << 10);
        var reply = new MicroFrameWriter(64 << 10);
        using var both = CancellationTokenSource.CreateLinkedTokenSource(ctx.RequestAborted, o.Stopping);
        var ct = both.Token;
        long windowStart = Environment.TickCount64;
        int framesInWindow = 0;
        try
        {
            while (ws.State == WebSocketState.Open)
            {
                int length = 0;
                ValueWebSocketReceiveResult r;
                do
                {
                    if (length == frame.Capacity)
                    {
                        if (length >= MicroWire.MaxFrameBytes)
                        {
                            await ws.CloseAsync(WebSocketCloseStatus.MessageTooBig, $"a frame is at most {MicroWire.MaxFrameBytes >> 20} MB", ct);
                            return;
                        }
                        frame.Grow(Math.Min(length * 2, MicroWire.MaxFrameBytes), length);
                    }
                    r = await ws.ReceiveAsync(frame.AsMemory(frame.Capacity)[length..], ct);
                    length += r.Count;
                }
                while (!r.EndOfMessage);
                if (r.MessageType == WebSocketMessageType.Close)
                {
                    await ws.CloseOutputAsync(WebSocketCloseStatus.NormalClosure, null, ct);
                    return;
                }
                if (r.MessageType != WebSocketMessageType.Binary)
                {
                    await ws.CloseAsync(WebSocketCloseStatus.InvalidMessageType, "binary frames only", ct);
                    return;
                }
                // a connection past its frame rate waits for the next second (backpressure, not a disconnect)
                if (++framesInWindow > o.MaxFramesPerSecond)
                {
                    long wait = 1000 - (Environment.TickCount64 - windowStart);
                    if (wait > 0)
                    {
                        await Task.Delay((int)wait, ct);
                    }
                }
                if (Environment.TickCount64 - windowStart >= 1000)
                {
                    windowStart = Environment.TickCount64;
                    framesInWindow = 0;
                }
                if (await session.HandleAsync(frame, length, reply))
                {
                    await ws.SendAsync(reply.AsMemory(), WebSocketMessageType.Binary, true, ct);
                }
            }
        }
        catch (Exception e) when (e is OperationCanceledException or WebSocketException)
        {
            if (o.Stopping.IsCancellationRequested && ws.State == WebSocketState.Open)
            {
                try
                {
                    using var bye = new CancellationTokenSource(TimeSpan.FromSeconds(1));
                    await ws.CloseOutputAsync(WebSocketCloseStatus.EndpointUnavailable, "the server is stopping", bye.Token);
                }
                catch (Exception)
                {
                    // it is going anyway
                }
            }
        }
    }

    // ── helpers ────────────────────────────────────────────────────────────────────────────────

    private static async Task Guard(HttpContext ctx, Func<Task> f)
    {
        try
        {
            await f();
        }
        catch (MicroModelException e) when (!ctx.Response.HasStarted)
        {
            await Error(ctx, e.Status, e.Code, e.Message);
        }
        catch (JsonException e) when (!ctx.Response.HasStarted)
        {
            await Error(ctx, 400, "invalid_json", $"the request body is not valid JSON: {e.Message}");
        }
        catch (InvalidOperationException e) when (!ctx.Response.HasStarted && e.Source == "System.Text.Json")
        {
            await Error(ctx, 400, "invalid_json", e.Message);
        }
        catch (ArgumentException e) when (!ctx.Response.HasStarted)
        {
            // the work cannot run (values not finite, a tick too large): nothing of it ran
            await Error(ctx, 400, "invalid_request", e.Message);
        }
    }

    private static JsonObject? Safe(Func<JsonObject?> f)
    {
        try
        {
            return f();
        }
        catch (Exception e) when (e is MicroModelException or IOException or InvalidDataException or System.Text.Json.JsonException or UnauthorizedAccessException)
        {
            return null;   // closed while listing, or a container that cannot be read
        }
    }

    private static MicroModelException Bad(string m) => new(400, "invalid_request", m);

    private static int VersionField(JsonNode? body) =>
        body?["version"]?.GetValue<int>() ?? throw Bad("'version' (a number) is required");

    private static int Selector(JsonNode? v) => v switch
    {
        null => MicroWire.Live,
        JsonValue s when s.TryGetValue<string>(out var str) => str switch
        {
            "live" => MicroWire.Live,
            "promoted" => MicroWire.Promoted,
            _ => throw Bad("'version' is \"live\", \"promoted\" or a number"),
        },
        JsonValue n when n.TryGetValue<int>(out var i) && i > 0 => i,
        _ => throw Bad("'version' is \"live\", \"promoted\" or a number"),
    };

    /// <summary>Rows of floats: an array of arrays, or one flat array of a single row.</summary>
    private static (float[] Values, int Rows) Matrix(Numbers? n, int width, string name)
    {
        if (n is null || n.Values.Length == 0 && n.Rows == 0)
        {
            throw Bad($"'{name}' is an array of rows of {width} numbers");
        }
        if (n.Nested)
        {
            return n.RowWidth == width ? (n.Values, n.Rows) : throw Bad($"each row of '{name}' has {width} numbers");
        }
        return n.Values.Length == width ? (n.Values, 1) : throw Bad($"'{name}' has {width} numbers per row");
    }

    /// <summary>A JSON array of numbers, or of rows of numbers (<see cref="RowWidth"/> -1 when the rows differ).</summary>
    private sealed record Numbers(float[] Values, int Rows, bool Nested, int RowWidth);

    /// <summary>
    /// A predict or observe body, read straight from its bytes into float arrays: no node per number (a request of
    /// many rows would otherwise build millions of objects). Fields it does not know are skipped.
    /// </summary>
    private sealed class DataBody
    {
        public JsonNode? Version;
        public string? SchemaHash;
        public Numbers? Features, Targets, Weights, Rewards;

        public static DataBody Parse(byte[] bytes)
        {
            var r = new Utf8JsonReader(bytes, new JsonReaderOptions { MaxDepth = 8 });
            var body = new DataBody();
            try
            {
                if (!r.Read() || r.TokenType != JsonTokenType.StartObject)
                {
                    throw Bad("the body is a JSON object");
                }
                while (r.Read() && r.TokenType == JsonTokenType.PropertyName)
                {
                    string name = r.GetString()!;
                    r.Read();
                    switch (name)
                    {
                        case "version":
                            body.Version = r.TokenType switch
                            {
                                JsonTokenType.String => JsonValue.Create(r.GetString()),
                                JsonTokenType.Number when r.TryGetInt32(out int v) => JsonValue.Create(v),
                                JsonTokenType.Null => null,
                                _ => throw Bad("'version' is \"live\", \"promoted\" or a number"),
                            };
                            break;
                        case "schema_hash":
                            body.SchemaHash = r.TokenType == JsonTokenType.String ? r.GetString()
                                : r.TokenType == JsonTokenType.Null ? null : throw Bad("'schema_hash' is a string");
                            break;
                        case "features": body.Features = Read(ref r, name); break;
                        case "targets": body.Targets = Read(ref r, name); break;
                        case "weights": body.Weights = Read(ref r, name); break;
                        case "rewards": body.Rewards = Read(ref r, name); break;
                        default: r.Skip(); break;
                    }
                }
            }
            catch (JsonException e)
            {
                throw Bad($"the body is not valid JSON: {e.Message}");
            }
            return body;
        }

        private static Numbers? Read(ref Utf8JsonReader r, string name)
        {
            if (r.TokenType == JsonTokenType.Null)
            {
                return null;
            }
            if (r.TokenType != JsonTokenType.StartArray)
            {
                throw Bad($"'{name}' is an array of numbers, or of rows of numbers");
            }
            var values = new List<float>();
            int rows = 0, width = -2;
            bool nested = false;
            while (r.Read() && r.TokenType != JsonTokenType.EndArray)
            {
                if (r.TokenType == JsonTokenType.StartArray)
                {
                    nested = true;
                    int n = 0;
                    while (r.Read() && r.TokenType != JsonTokenType.EndArray)
                    {
                        values.Add(Number(ref r, name));
                        n++;
                    }
                    width = width == -2 || width == n ? n : -1;
                    rows++;
                }
                else if (nested)
                {
                    throw Bad($"'{name}' mixes rows and numbers");
                }
                else
                {
                    values.Add(Number(ref r, name));
                }
            }
            if (nested && values.Count > 0 && rows == 0)
            {
                throw Bad($"'{name}' mixes rows and numbers");
            }
            return new Numbers(values.ToArray(), nested ? rows : values.Count > 0 ? 1 : 0, nested, nested ? width : values.Count);
        }

        private static float Number(ref Utf8JsonReader r, string name) =>
            r.TokenType == JsonTokenType.Number && r.TryGetSingle(out float v) ? v : throw Bad($"'{name}' holds numbers only");
    }

    /// <summary>The request body, at most <see cref="MicroWire.MaxFrameBytes"/> (a frame's worth, as the stream
    /// allows): more is refused with 413 before it is read.</summary>
    private static async Task<byte[]> ReadCapped(HttpContext ctx)
    {
        int max = MicroWire.MaxFrameBytes;
        if (ctx.Request.ContentLength > max)
        {
            throw new MicroModelException(413, "request_too_large", $"a micromodel request body is at most {max >> 20} MB: send fewer rows, or use the stream");
        }
        using var ms = new MemoryStream();
        var buffer = new byte[81920];
        int read;
        while ((read = await ctx.Request.Body.ReadAsync(buffer, ctx.RequestAborted)) > 0)
        {
            if (ms.Length + read > max)
            {
                throw new MicroModelException(413, "request_too_large", $"a micromodel request body is at most {max >> 20} MB: send fewer rows, or use the stream");
            }
            ms.Write(buffer, 0, read);
        }
        return ms.ToArray();
    }

    private static JsonArray Rows(float[] y, int rows, int width)
    {
        var a = new JsonArray();
        for (int r = 0; r < rows; r++)
        {
            a.Add(new JsonArray(y.AsSpan(r * width, width).ToArray().Select(v => (JsonNode?)(float.IsFinite(v) ? v : 0)).ToArray()));
        }
        return a;
    }

    private static async Task<JsonNode?> Body(HttpContext ctx, bool optional = false)
    {
        if (optional && ctx.Request.ContentLength is null or 0 && !ctx.Request.Headers.TransferEncoding.Any())
        {
            return null;
        }
        var bytes = await ReadCapped(ctx);
        try
        {
            return JsonNode.Parse(bytes);
        }
        catch (JsonException e)
        {
            throw Bad($"the body is not valid JSON: {e.Message}");
        }
    }

    private static async Task Json(HttpContext ctx, JsonNode node)
    {
        ctx.Response.ContentType = "application/json";
        await using var w = new Utf8JsonWriter(ctx.Response.Body);
        node.WriteTo(w);
        await w.FlushAsync(ctx.RequestAborted);
    }

    private static Task Error(HttpContext ctx, int status, string code, string message)
    {
        ctx.Response.StatusCode = status;
        return Json(ctx, new JsonObject
        {
            ["error"] = new JsonObject
            {
                ["message"] = message,
                ["type"] = status >= 500 ? "server_error" : "invalid_request_error",
                ["code"] = code,
            },
        });
    }
}
