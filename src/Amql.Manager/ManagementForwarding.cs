using System.Net.Http.Headers;

namespace Amql.Manager;

/// <summary>
/// The management routes the manager forwards to an instance's own server (docs/manager.md,
/// "Forwarding to an instance"): adapters, the model routes for a served id, the model store's
/// containers and the adapter builds. A manager runs several instances, so every route names the
/// instance it is for. Bodies and answers pass through unchanged: a zip or a container upload is
/// streamed both ways, never read whole into memory. The request's key travels with it, and the
/// answer's status and headers come back as the server gave them. A stopped instance answers as
/// the model routes do for a stopped instance: started on demand, or 503 when it does not start.
/// </summary>
internal static class ManagementForwarding
{
    /// <summary>The instance a forwarded route names, once the request has been authorised.</summary>
    internal const string ForwardedKey = "amql.forward";

    /// <summary>Every method the forwarded routes answer (HEAD is served as its GET).</summary>
    private static readonly string[] Methods = ["GET", "HEAD", "PUT", "POST", "PATCH", "DELETE"];

    public static void Map(WebApplication app, ModelPool pool)
    {
        var forward = new HttpClient(new SocketsHttpHandler { PooledConnectionLifetime = TimeSpan.FromMinutes(5) })
        {
            Timeout = Timeout.InfiniteTimeSpan,
        };
        var manage = app.MapGroup("/v1/manage");
        manage.MapMethods("/models/{id}/adapters", Methods, (HttpContext ctx, string id) =>
            ResolveAsync(ctx, pool, id, () => ServeAsync(ctx, pool, forward, Served(id, pool) + "/adapters")));
        manage.MapMethods("/models/{id}/adapters/{name}", Methods, (HttpContext ctx, string id, string name) =>
            ResolveAsync(ctx, pool, id, () => ServeAsync(ctx, pool, forward, Served(id, pool) + $"/adapters/{Uri.EscapeDataString(name)}")));
        // The server's model routes for a served id: PUT /v1/models/{served}, DELETE …, POST …/load and
        // …/unload, so a second (shadow) model id can be created on an instance's server (S6).
        manage.MapMethods("/models/{id}/served/{served}", Methods, (HttpContext ctx, string id, string served) =>
            ResolveAsync(ctx, pool, id, () => ServeAsync(ctx, pool, forward, $"/v1/models/{Uri.EscapeDataString(served)}")));
        manage.MapMethods("/models/{id}/served/{served}/load", Methods, (HttpContext ctx, string id, string served) =>
            ResolveAsync(ctx, pool, id, () => ServeAsync(ctx, pool, forward, $"/v1/models/{Uri.EscapeDataString(served)}/load")));
        manage.MapMethods("/models/{id}/served/{served}/unload", Methods, (HttpContext ctx, string id, string served) =>
            ResolveAsync(ctx, pool, id, () => ServeAsync(ctx, pool, forward, $"/v1/models/{Uri.EscapeDataString(served)}/unload")));
        manage.MapMethods("/models/{id}/containers/{**rest}", Methods, (HttpContext ctx, string id, string? rest) =>
            ResolveAsync(ctx, pool, id, () => ServeAsync(ctx, pool, forward, "/amql/containers" + (rest is null ? "" : "/" + rest))));
        manage.MapMethods("/models/{id}/adapter-runs/{**rest}", Methods, (HttpContext ctx, string id, string? rest) =>
            ResolveAsync(ctx, pool, id, () => ServeAsync(ctx, pool, forward, "/amql/adapter-runs" + (rest is null ? "" : "/" + rest))));
    }

    /// <summary>The name the instance's server serves its model under (what requests name it).</summary>
    private static string Served(string id, ModelPool pool) =>
        "/v1/models/" + Uri.EscapeDataString((pool.Get(id) ?? throw new ManagementNotFoundException($"no model '{id}' is configured"))
            .Entry.ServedName ?? id);

    private static async Task ServeAsync(HttpContext ctx, ModelPool pool, HttpClient http, string serverPath)
    {
        var instance = ctx.Items[ForwardedKey] as ModelInstance
            ?? throw new InvalidOperationException("the route's instance was not resolved");
        if (instance.State != ModelState.Ready)
        {
            if (!instance.Entry.StartOnDemand)
            {
                await AnswerAsync(ctx, 503,
                    $"model '{instance.Entry.Id}' is {instance.State.ToString().ToLowerInvariant()} and does not start on demand", "model_not_running");
                return;
            }
            if (!await pool.StartAsync(instance.Entry.Id, ctx.RequestAborted))
            {
                await AnswerAsync(ctx, 503, $"model '{instance.Entry.Id}' failed to start: {instance.Error}", "model_failed");
                return;
            }
        }
        using var request = new HttpRequestMessage(new HttpMethod(ctx.Request.Method), $"http://127.0.0.1:{instance.Port}{serverPath}{ctx.Request.QueryString}");
        string auth = ctx.Request.Headers.Authorization.ToString();
        if (auth.Length > 0)
        {
            request.Headers.TryAddWithoutValidation("Authorization", auth);
        }
        request.Content = new StreamContent(ctx.Request.Body);
        if (ctx.Request.ContentType is { } type)
        {
            request.Content.Headers.ContentType = MediaTypeHeaderValue.Parse(type);
        }
        if (ctx.Request.ContentLength is { } length)
        {
            request.Content.Headers.ContentLength = length;
        }
        using var response = await http.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, ctx.RequestAborted);
        ctx.Response.StatusCode = (int)response.StatusCode;
        foreach (var (key, values) in response.Headers.Concat(response.Content.Headers))
        {
            if (key is "Transfer-Encoding" or "Content-Length" or "Connection")
            {
                continue;
            }
            ctx.Response.Headers[key] = values.ToArray();
        }
        await using var body = await response.Content.ReadAsStreamAsync(ctx.RequestAborted);
        var chunk = new byte[16384];
        int n;
        while ((n = await body.ReadAsync(chunk, ctx.RequestAborted)) > 0)
        {
            await ctx.Response.Body.WriteAsync(chunk.AsMemory(0, n), ctx.RequestAborted);
            await ctx.Response.Body.FlushAsync(ctx.RequestAborted);
        }
    }

    /// <summary>Resolves the instance a route names once, before the forward; answers in the manager's
    /// own shape (404, as the model routes answer an unknown id) when it cannot.</summary>
    private static async Task ResolveAsync(HttpContext ctx, ModelPool pool, string id, Func<Task> next)
    {
        var instance = pool.Get(id);
        if (instance is null)
        {
            await AnswerAsync(ctx, 404, $"no model '{id}' is configured", "not_found");
            return;
        }
        ctx.Items[ForwardedKey] = instance;
        await next();
    }

    private static async Task AnswerAsync(HttpContext ctx, int status, string message, string code)
    {
        ctx.Response.StatusCode = status;
        await ctx.Response.WriteAsJsonAsync(ManagerApp.Error(message, code), ManagerApp.Json);
    }
}

/// <summary>Thrown while resolving the instance a forwarded route names; the manager's 404 shape answers.</summary>
internal sealed class ManagementNotFoundException(string message) : Exception(message);