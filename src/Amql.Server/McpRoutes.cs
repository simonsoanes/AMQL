using System.Net;
using System.Text.Json;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using Microsoft.Extensions.DependencyInjection;
using ModelContextProtocol;
using ModelContextProtocol.AspNetCore;
using ModelContextProtocol.Protocol;
using ModelContextProtocol.Server;

namespace Amql.Server;

/// <summary>
/// The Model Context Protocol endpoint, <c>/mcp</c> (Streamable HTTP, stateless): every operation of the HTTP API as
/// a tool. The tools are the server's own routes, read from its endpoint table, each described by
/// <see cref="McpCatalog"/>; a call is a request to that route, made in the process (<see cref="McpCall"/>) through the
/// same middleware as one off the wire. So the API key, what only this machine may do, the drain of an update, the log
/// and the counts apply to a tool as they do to its route, and nothing is reachable here that is not there.
/// <para><c>?groups=inference,models</c> offers only those groups, <c>?read_only=true</c> only what changes nothing:
/// both for the list and for calls.</para>
/// </summary>
internal sealed class McpRoutes
{
    public const string Path = "/mcp";

    private const string Instructions =
        "Each tool is one operation of an AMQL inference server's HTTP API. list_models gives the model ids other tools take; " +
        "get_status says what the server is doing. Long work (training, bakes, updates, backups) starts with one tool and is followed with another. " +
        "A failed call answers 'HTTP <status>' and the server's error.";

    /// <summary>How often a call that is still going says so, when the client asked for progress.</summary>
    internal static TimeSpan ProgressEvery { get; set; } = TimeSpan.FromSeconds(5);

    private readonly WebApplication _app;
    private readonly Lazy<Dictionary<string, McpTool>> _tools;
    private RequestDelegate? _pipeline;

    private McpRoutes(WebApplication app)
    {
        _app = app;
        _tools = new(Read);
    }

    /// <summary>A route and what it is as a tool.</summary>
    internal sealed record McpTool(McpOperation Operation, RouteEndpoint Endpoint, Tool Listed);

    internal IReadOnlyCollection<McpTool> Tools => _tools.Value.Values;

    internal static McpRoutes Of(WebApplication app) => app.Services.GetRequiredService<Holder>().Mcp!;

    /// <summary>Makes a tool's request on behalf of <paramref name="caller"/>.</summary>
    internal Task<CallToolResult> RunAsync(HttpContext caller, McpTool tool, IDictionary<string, JsonElement>? arguments, CancellationToken cancel) =>
        McpCall.RunAsync(_app.Services, _pipeline!, caller, tool, arguments, cancel);

    public static void AddServices(IServiceCollection services) =>
        services.AddMcpServer(o =>
        {
            o.ServerInfo = new Implementation { Name = "amql-server", Title = "AMQL Server", Version = VersionRoutes.Version };
            o.ServerInstructions = Instructions;
        }).WithHttpTransport(o =>
        {
            // No sessions: nothing here is a conversation, and a restart or an update's successor carries on.
            o.SessionMode = HttpServerSessionMode.Stateless;
            // Once for each request in this mode, with the request it is for.
            o.ConfigureSessionOptions = (ctx, options, _) =>
            {
                ctx.RequestServices.GetRequiredService<Holder>().Mcp!.Handle(ctx, options);
                return Task.CompletedTask;
            };
        }).Services.AddSingleton<Holder>();

    // The services are made before the application the tools are read from.
    private sealed class Holder
    {
        public McpRoutes? Mcp { get; set; }
    }

    /// <summary>Marks where a tool call enters the application's pipeline: first, before any other middleware.</summary>
    public static void UseMcp(WebApplication app)
    {
        var mcp = new McpRoutes(app);
        app.Services.GetRequiredService<Holder>().Mcp = mcp;
        ((IApplicationBuilder)app).Use(next => mcp._pipeline = next);
    }

    public static void Map(WebApplication app) => app.MapMcp(Path);

    /// <summary>
    /// A server with no key trusts whoever reaches it, and a web page can reach a private address by a name of its own
    /// that resolves there (DNS rebinding). Browsers say where a page came from: without a key, only pages of this
    /// machine or of a plain address, whose names cannot be moved, may use the endpoint.
    /// </summary>
    public static void CheckOrigin(HttpContext ctx, ServerSettings settings)
    {
        if (settings.ApiKey is null && ctx.Request.Path.StartsWithSegments(Path) && ctx.Request.Headers.Origin.ToString() is { Length: > 0 } origin &&
            !(Uri.TryCreate(origin, UriKind.Absolute, out var from) && (from.IsLoopback || IPAddress.TryParse(from.Host.Trim('[', ']'), out _))))
        {
            throw new ApiException(403, "with no API key set, web pages of other sites may not use the MCP endpoint", "permission_error", "origin_not_allowed");
        }
    }

    // The routes the server has (some depend on its settings), in the catalogue's order, then any it does not know.
    private Dictionary<string, McpTool> Read()
    {
        var routes = new Dictionary<(string Method, string Route), RouteEndpoint>();
        foreach (var endpoint in ((IEndpointRouteBuilder)_app).DataSources.SelectMany(s => s.Endpoints).OfType<RouteEndpoint>())
        {
            string route = "/" + endpoint.RoutePattern.RawText?.Trim('/');
            if (route == Path || route.StartsWith(Path + "/", StringComparison.Ordinal) || McpCatalog.Sockets.Contains(route))
            {
                continue;
            }
            foreach (string method in endpoint.Metadata.GetMetadata<IHttpMethodMetadata>()?.HttpMethods ?? [])
            {
                routes[(method, route)] = endpoint;
            }
        }
        var tools = new Dictionary<string, McpTool>(StringComparer.Ordinal);
        foreach (var op in McpCatalog.All)
        {
            if (routes.Remove((op.Method, op.Route), out var endpoint))
            {
                tools.Add(op.Name, new(op, endpoint, Describe(op)));
            }
        }
        foreach (var ((method, route), endpoint) in routes)
        {
            var op = McpCatalog.Undescribed(method, route);
            for (int n = 2; tools.ContainsKey(op.Name); n++)
            {
                op = op with { Name = $"{op.Name[..Math.Min(op.Name.Length, 60)]}_{n}" };
            }
            tools.Add(op.Name, new(op, endpoint, Describe(op)));
        }
        return tools;
    }

    private static Tool Describe(McpOperation op) => new()
    {
        Name = op.Name,
        Description = op.Undescribed ? op.Description : $"{op.Description} [{op.Method} {op.Route}]",
        InputSchema = McpCatalog.Schema(op),
        Annotations = new ToolAnnotations { ReadOnlyHint = op.ReadOnly, DestructiveHint = op.ReadOnly ? null : op.Destructive || op.Undescribed },
    };

    // The tools a request may use, by its query.
    private Func<McpTool, bool> Offered(HttpContext ctx)
    {
        var groups = ctx.Request.Query["groups"].SelectMany(g => (g ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)).ToHashSet();
        if (groups.FirstOrDefault(g => !McpCatalog.Groups.ContainsKey(g)) is { } unknown)
        {
            throw new McpProtocolException($"there is no group '{unknown}': {string.Join(", ", McpCatalog.Groups.Keys)}", McpErrorCode.InvalidParams);
        }
        bool readOnly = ctx.Request.Query["read_only"].ToString() switch
        {
            "" or "false" or "0" => false,
            "true" or "1" => true,
            _ => throw new McpProtocolException("read_only is true or false", McpErrorCode.InvalidParams),
        };
        return t => (groups.Count == 0 || groups.Contains(t.Operation.Group)) && (!readOnly || t.Operation.ReadOnly);
    }

    private void Handle(HttpContext ctx, McpServerOptions options)
    {
        options.Handlers.ListToolsHandler = (_, _) =>
        {
            var offered = Offered(ctx);
            return ValueTask.FromResult(new ListToolsResult { Tools = Tools.Where(offered).Select(t => t.Listed).ToList() });
        };
        options.Handlers.CallToolHandler = async (request, cancel) =>
        {
            string name = request.Params?.Name ?? "";
            if (!_tools.Value.TryGetValue(name, out var tool) || !Offered(ctx)(tool))
            {
                throw new McpProtocolException($"there is no tool '{name}'", McpErrorCode.InvalidParams);
            }
            // The client's going away ends the call as it ends a request.
            using var ends = CancellationTokenSource.CreateLinkedTokenSource(cancel, ctx.RequestAborted);
            var call = RunAsync(ctx, tool, request.Params!.Arguments, ends.Token);
            try
            {
                var clock = System.Diagnostics.Stopwatch.StartNew();
                while (request.Params.ProgressToken is { } token && !ends.IsCancellationRequested &&
                       await Task.WhenAny(call, Task.Delay(ProgressEvery, ends.Token)) != call && !ends.IsCancellationRequested)
                {
                    double seconds = clock.Elapsed.TotalSeconds;
                    await request.Server.NotifyProgressAsync(token, new ProgressNotificationValue { Progress = (float)seconds, Message = $"{name}: {seconds:F0} s" },
                        cancellationToken: ends.Token);
                }
            }
            catch
            {
                // Nobody is listening: the call ends before what it runs on is let go.
                ends.Cancel();
                await call.ContinueWith(_ => { }, TaskScheduler.Default);
                throw;
            }
            return await call;
        };
    }
}
