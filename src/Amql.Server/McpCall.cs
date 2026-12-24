using System.Globalization;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Http.Features;
using Microsoft.AspNetCore.Routing;
using Microsoft.Extensions.DependencyInjection;
using ModelContextProtocol.Protocol;

namespace Amql.Server;

/// <summary>
/// A tool call as a request of the server to itself: the route's path, query and body from the arguments, run through
/// the application's pipeline in the process, and its answer as MCP content. The caller's address, host and key are the
/// MCP request's own, so the route decides as it would for that caller.
/// </summary>
internal static class McpCall
{
    /// <summary>The most a tool answers with (the largest image, as base64, fits). More than this is read in pieces.</summary>
    internal const int MaxAnswer = 48 << 20;

    // What of the MCP request's headers says who is asking and in which conversation.
    private static readonly string[] Carried = ["Authorization", "X-Session-Affinity", "X-Session-Id", "X-Conversation-Id"];

    // Headers of an answer a caller goes on from.
    private static readonly string[] Told = ["X-Log-Length", "Content-Range", "X-Artifact-Sha256", "Retry-After"];

    private static readonly JsonSerializerOptions Json = new() { Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

    private sealed class ArgumentError(string message) : Exception(message);

    private sealed class AnswerTooLarge() : IOException($"the answer is over {MaxAnswer >> 20} MiB");

    public static async Task<CallToolResult> RunAsync(IServiceProvider services, RequestDelegate pipeline, HttpContext caller, McpRoutes.McpTool tool,
        IDictionary<string, JsonElement>? arguments, CancellationToken cancel)
    {
        await using var scope = services.CreateAsyncScope();
        var ctx = new DefaultHttpContext { RequestServices = scope.ServiceProvider, RequestAborted = cancel };
        var response = new Response();
        ctx.Features.Set<IHttpResponseFeature>(response);
        using var answer = new Answer(response);
        ctx.Response.Body = answer;
        try
        {
            await Fill(ctx, tool, arguments ?? new Dictionary<string, JsonElement>(), cancel);
        }
        catch (ArgumentError e)
        {
            return Error(e.Message);
        }
        ctx.Request.Scheme = caller.Request.Scheme;
        ctx.Request.Host = caller.Request.Host;
        ctx.Request.Protocol = caller.Request.Protocol;
        ctx.Connection.RemoteIpAddress = caller.Connection.RemoteIpAddress;
        ctx.Connection.RemotePort = caller.Connection.RemotePort;
        ctx.Connection.LocalIpAddress = caller.Connection.LocalIpAddress;
        ctx.Connection.LocalPort = caller.Connection.LocalPort;
        foreach (string name in Carried)
        {
            if (caller.Request.Headers.TryGetValue(name, out var value))
            {
                ctx.Request.Headers[name] = value;
            }
        }
        // Chosen already: routing sits before the point the call enters at.
        ctx.SetEndpoint(tool.Endpoint);
        try
        {
            await pipeline(ctx);
            await ctx.Response.CompleteAsync();
        }
        catch (AnswerTooLarge e)
        {
            return Error(e.Message + (tool.Operation.Ranged ? ": read it in pieces, with offset and length" : ""));
        }
        catch (Exception e) when (e is not OperationCanceledException || !cancel.IsCancellationRequested)
        {
            // It failed with part of its answer written: off the wire the connection would break here.
            return Error($"the answer broke off: {e.Message}");
        }
        finally
        {
            // What the request holds (its model, above all) is let go here.
            await response.Completed();
        }
        return Content(ctx, tool.Operation, answer.Written);
    }

    // ── the request ─────────────────────────────────────────────────────

    private static async Task Fill(HttpContext ctx, McpRoutes.McpTool tool, IDictionary<string, JsonElement> given, CancellationToken cancel)
    {
        var op = tool.Operation;
        var left = given.Where(a => a.Value.ValueKind is not (JsonValueKind.Null or JsonValueKind.Undefined)).ToDictionary(a => a.Key, a => a.Value);
        JsonElement? Take(string name) => left.Remove(name, out var v) ? v : null;

        var request = ctx.Request;
        request.Method = op.Method;

        var values = new Dictionary<string, string>();
        foreach (var a in McpCatalog.PathArguments(op))
        {
            string? value = Take(a.Name) is { } v ? Scalar(a.Name, v) : null;
            if (string.IsNullOrEmpty(value) && a.Required)
            {
                throw new ArgumentError($"'{a.Name}' is required: {a.About}");
            }
            value ??= "";
            bool rest = op.Route.Contains($"{{**{a.Name}}}", StringComparison.Ordinal);
            // What a URL could not say either: a slash inside one segment, or a step out of the path.
            if (!rest && value.Contains('/') || value.Split('/').Any(s => s is "." or ".."))
            {
                throw new ArgumentError($"'{a.Name}' cannot be '{value}'");
            }
            if (a.Type == "int" && !int.TryParse(value, NumberStyles.None, CultureInfo.InvariantCulture, out _))
            {
                throw new ArgumentError($"'{a.Name}' is a whole number");
            }
            request.RouteValues[a.Name] = rest && value.Length == 0 ? null : value;
            values[a.Name] = value;
        }
        request.Path = McpCatalog.RouteValue().Replace(op.Route, m => values[m.Groups["name"].Value]);

        var query = new List<KeyValuePair<string, string?>>();
        foreach (var a in op.Query.Select(McpCatalog.Argument.Parse))
        {
            if (Take(a.Name) is { } v)
            {
                query.Add(new(a.Wire, Scalar(a.Name, v)));
            }
            else if (a.Required)
            {
                throw new ArgumentError($"'{a.Name}' is required: {a.About}");
            }
        }
        if (op.Undescribed && Take("query") is { } asked)
        {
            if (asked.ValueKind != JsonValueKind.Object)
            {
                throw new ArgumentError("'query' is an object");
            }
            query.AddRange(asked.EnumerateObject().Select(p => new KeyValuePair<string, string?>(p.Name, Scalar(p.Name, p.Value))));
        }
        request.QueryString = QueryString.Create(query);

        if (op.Ranged)
        {
            long? offset = Whole("offset", 0), length = Whole("length", 1);
            if (offset is not null || length is not null)
            {
                long from = offset ?? 0;
                request.Headers.Range = length is { } n ? $"bytes={from}-{from + Math.Min(n, MaxAnswer) - 1}" : $"bytes={from}-";
            }
            long? Whole(string name, long least) => Take(name) is not { } v ? null
                : v.ValueKind == JsonValueKind.Number && v.TryGetInt64(out long x) && x >= least && x < 1L << 53 ? x
                : throw new ArgumentError($"'{name}' is a whole number, {least} or more");
        }

        JsonElement? body = op.Body is null ? null : Take("body");
        JsonElement? text = op.Raw is null ? null : Take("content"), bytes = op.Raw is null ? null : Take("content_base64");
        if ((body is null ? 0 : 1) + (text is null ? 0 : 1) + (bytes is null ? 0 : 1) > 1)
        {
            throw new ArgumentError("give one of 'body', 'content' and 'content_base64'");
        }
        if (body is { } b)
        {
            Send(Encoding.UTF8.GetBytes(BodyText(op, b)), "application/json");
        }
        else if (op.BodyRequired)
        {
            throw new ArgumentError("'body' is required");
        }
        else if (text is { } t)
        {
            Send(Encoding.UTF8.GetBytes(t.ValueKind == JsonValueKind.String ? t.GetString()! : t.GetRawText()), op.Raw!);
        }
        else if (bytes is { } data)
        {
            Send(Base64("content_base64", data), op.Raw!);
        }
        else if (op.Form is not null)
        {
            using var form = Form(op, Take("form"), Take("files"));
            Send(await form.ReadAsByteArrayAsync(cancel), form.Headers.ContentType!.ToString());
        }
        else if (op.Raw is not null && op.Body is null)
        {
            throw new ArgumentError("give 'content' or 'content_base64'");
        }
        if (left.Count > 0)
        {
            throw new ArgumentError($"{op.Name} takes no '{left.Keys.First()}'" +
                (op.Body is { } fields && fields.Any(f => McpCatalog.Argument.Parse(f).Name == left.Keys.First()) ? ": it goes inside 'body'" : ""));
        }

        void Send(byte[] content, string type)
        {
            request.Body = new MemoryStream(content, writable: false);
            request.ContentLength = content.Length;
            request.ContentType = type;
        }
    }

    // One answer to a call, so nothing is streamed.
    private static readonly string[] StreamFields = ["stream", "stream_options", "stream_format"];

    private static string BodyText(McpOperation op, JsonElement body)
    {
        // Some clients send an object argument as its text.
        if (body.ValueKind == JsonValueKind.String)
        {
            try
            {
                using var doc = JsonDocument.Parse(body.GetString()!);
                body = doc.RootElement.Clone();
            }
            catch (JsonException)
            {
            }
        }
        if (body.ValueKind != JsonValueKind.Object)
        {
            throw new ArgumentError("'body' is a JSON object");
        }
        if (!op.Streams || !StreamFields.Any(f => body.TryGetProperty(f, out _)))
        {
            return body.GetRawText();
        }
        var o = JsonObject.Create(body)!;
        foreach (string f in StreamFields)
        {
            o.Remove(f);
        }
        return o.ToJsonString();
    }

    private static MultipartFormDataContent Form(McpOperation op, JsonElement? fields, JsonElement? files)
    {
        if (fields is { ValueKind: not JsonValueKind.Object } || files is not { ValueKind: JsonValueKind.Array } list || list.GetArrayLength() == 0)
        {
            throw new ArgumentError("give 'files', a list of {\"filename\", \"content_base64\"}, and 'form', an object");
        }
        var form = new MultipartFormDataContent();
        foreach (var p in fields?.EnumerateObject().Where(p => p.Value.ValueKind != JsonValueKind.Null) ?? [])
        {
            if (!(op.Streams && StreamFields.Contains(p.Name)))
            {
                form.Add(new StringContent(Scalar(p.Name, p.Value)), Quoted(p.Name));
            }
        }
        foreach (var f in list.EnumerateArray())
        {
            string? Text(string name) => f.ValueKind == JsonValueKind.Object && f.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;
            var content = new ByteArrayContent(f.ValueKind == JsonValueKind.Object && f.TryGetProperty("content_base64", out var data)
                ? Base64("content_base64", data) : throw new ArgumentError("each of 'files' has its bytes in 'content_base64'"));
            content.Headers.ContentType = new MediaTypeHeaderValue("application/octet-stream");
            form.Add(content, Quoted(Text("field") ?? "file"), Quoted(Text("filename") ?? "file"));
        }
        return form;
    }

    // A form's names stand between quotes in a header.
    private static string Quoted(string name) => name.AsSpan().IndexOfAny("\"\r\n\0") < 0 && name.Length > 0 ? $"\"{name}\""
        : throw new ArgumentError($"'{name}' cannot name a form's field or file");

    private static byte[] Base64(string name, JsonElement v) =>
        v.ValueKind == JsonValueKind.String && v.TryGetBytesFromBase64(out var bytes) ? bytes : throw new ArgumentError($"'{name}' is not base64");

    private static string Scalar(string name, JsonElement v) => v.ValueKind switch
    {
        JsonValueKind.String => v.GetString()!,
        JsonValueKind.Number or JsonValueKind.True or JsonValueKind.False => v.GetRawText(),
        _ => throw new ArgumentError($"'{name}' is a single value"),
    };

    // ── the answer ──────────────────────────────────────────────────────

    private static CallToolResult Error(string message) => new() { IsError = true, Content = [new TextContentBlock { Text = message }] };

    private static CallToolResult Content(HttpContext ctx, McpOperation op, ReadOnlyMemory<byte> bytes)
    {
        int status = ctx.Response.StatusCode;
        string type = (ctx.Response.ContentType ?? "").Split(';')[0].Trim().ToLowerInvariant();
        if (status >= 400)
        {
            return Error($"HTTP {status}{(bytes.Length > 0 ? ": " + Encoding.UTF8.GetString(bytes.Span) : "")}");
        }
        var content = new List<ContentBlock>();
        if (bytes.Length == 0)
        {
            content.Add(new TextContentBlock { Text = $"HTTP {status}, with no content" });
        }
        else if (type.StartsWith("audio/", StringComparison.Ordinal))
        {
            content.Add(AudioContentBlock.FromBytes(bytes, type));
        }
        else if (type.StartsWith("image/", StringComparison.Ordinal))
        {
            content.Add(ImageContentBlock.FromBytes(bytes, type));
        }
        else if (op.Route == "/v1/images/generations" && Images(bytes) is { } images)
        {
            content.AddRange(images);
        }
        else if (Words(bytes.Span) is { } text)
        {
            content.Add(new TextContentBlock { Text = text });
        }
        else
        {
            content.Add(new EmbeddedResourceBlock { Resource = BlobResourceContents.FromBytes(bytes, "amql://server" + ctx.Request.Path.ToUriComponent(), "application/octet-stream") });
        }
        var told = Told.Where(h => ctx.Response.Headers.ContainsKey(h)).Select(h => $"{h}: {ctx.Response.Headers[h]}").ToList();
        if (told.Count > 0)
        {
            content.Add(new TextContentBlock { Text = string.Join("\n", told) });
        }
        return new CallToolResult { Content = content };
    }

    // The pictures of an OpenAI images answer as pictures, and what else it says as text.
    private static List<ContentBlock>? Images(ReadOnlyMemory<byte> bytes)
    {
        if (JsonNode.Parse(bytes.Span) is not JsonObject o || o["data"] is not JsonArray data)
        {
            return null;
        }
        var blocks = new List<ContentBlock>();
        foreach (var item in data.OfType<JsonObject>())
        {
            if ((string?)item["b64_json"] is { } picture)
            {
                blocks.Add(ImageContentBlock.FromBytes(Convert.FromBase64String(picture), "image/png"));
                item.Remove("b64_json");
            }
        }
        blocks.Add(new TextContentBlock { Text = o.ToJsonString(Json) });
        return blocks;
    }

    // The bytes as text, when they are.
    private static string? Words(ReadOnlySpan<byte> bytes)
    {
        if (bytes.Contains((byte)0))
        {
            return null;
        }
        try
        {
            return new UTF8Encoding(false, throwOnInvalidBytes: true).GetString(bytes);
        }
        catch (DecoderFallbackException)
        {
            return null;
        }
    }

    /// <summary>The answer's status and headers, with the two things the default one leaves out: that an answer has
    /// started, which the error handling asks, and what is to be let go when it is done.</summary>
    private sealed class Response : HttpResponseFeature
    {
        private readonly Stack<(Func<object, Task> Callback, object State)> _starting = new(), _completed = new();
        private bool _started;

        public override bool HasStarted => _started;

        public override void OnStarting(Func<object, Task> callback, object state) => _starting.Push((callback, state));

        public override void OnCompleted(Func<object, Task> callback, object state) => _completed.Push((callback, state));

        public async Task Start()
        {
            if (!_started)
            {
                while (_starting.TryPop(out var c))
                {
                    await c.Callback(c.State);
                }
                _started = true;
            }
        }

        public async Task Completed()
        {
            while (_completed.TryPop(out var c))
            {
                try
                {
                    await c.Callback(c.State);
                }
                catch (Exception e)
                {
                    ServerApp.Log($"mcp: ending a call: {e.Message}");
                }
            }
        }
    }

    /// <summary>The answer's bytes, kept up to <see cref="MaxAnswer"/>.</summary>
    private sealed class Answer(Response response) : Stream
    {
        private readonly MemoryStream _kept = new();

        public ReadOnlyMemory<byte> Written => _kept.GetBuffer().AsMemory(0, (int)_kept.Length);

        public override async ValueTask WriteAsync(ReadOnlyMemory<byte> buffer, CancellationToken cancel = default)
        {
            cancel.ThrowIfCancellationRequested();
            await response.Start();
            if (_kept.Length + buffer.Length > MaxAnswer)
            {
                throw new AnswerTooLarge();
            }
            _kept.Write(buffer.Span);
        }

        public override Task WriteAsync(byte[] buffer, int offset, int count, CancellationToken cancel) => WriteAsync(buffer.AsMemory(offset, count), cancel).AsTask();

        public override void Write(byte[] buffer, int offset, int count) => WriteAsync(buffer.AsMemory(offset, count)).AsTask().GetAwaiter().GetResult();

        public override Task FlushAsync(CancellationToken cancel) => response.Start();

        public override void Flush() => response.Start().GetAwaiter().GetResult();

        public override bool CanRead => false;
        public override bool CanSeek => false;
        public override bool CanWrite => true;
        public override long Length => _kept.Length;
        public override long Position { get => _kept.Length; set => throw new NotSupportedException(); }
        public override int Read(byte[] buffer, int offset, int count) => throw new NotSupportedException();
        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
        public override void SetLength(long value) => throw new NotSupportedException();
    }
}
