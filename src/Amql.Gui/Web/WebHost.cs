using System.Collections.Concurrent;
using System.IO;
using System.Net.Http;
using System.Net;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Gui.Commands;
using Amql.Gui.Model;
using Amql.Gui.Services;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.Logging;

namespace Amql.Gui.Web;

/// <summary>
/// AMQL Studio in a browser: the Home, Server, Playground, Tools and Monitor
/// screens served over HTTP from the same services the desktop window and the
/// text UI use (<see cref="ServerController"/>, <see cref="ModelLibrary"/>,
/// <see cref="CommandCatalog"/>, <see cref="ProjectSession"/>), so the three
/// front ends cannot drift. Off unless asked for: <c>--web</c> runs it alone,
/// and with <c>--tui</c> or the window it runs beside them, sharing the server
/// they control.
/// </summary>
public static partial class WebHost
{
    public sealed record Options(string Bind, int Port, string? Key);

    private static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web);
    private static readonly ProjectSession Project = new();
    private static readonly ConcurrentDictionary<int, WebRun> Runs = new();
    private static List<ModelEntry>? _models;

    /// <summary>Reads <c>--web</c>, <c>--web-port</c>, <c>--web-bind</c> and <c>--web-key</c>
    /// (or AMQL_STUDIO_WEB=port|1). Null when the web UI was not asked for.</summary>
    public static Options? Parse(string[] args)
    {
        string? env = Environment.GetEnvironmentVariable("AMQL_STUDIO_WEB");
        bool on = args.Contains("--web", StringComparer.OrdinalIgnoreCase) || env is { Length: > 0 } and not "0";
        if (!on)
        {
            return null;
        }
        int port = int.TryParse(Option(args, "--web-port"), out var p) ? p
            : int.TryParse(env, out var ep) && ep > 1 ? ep : 8090;
        string bind = Option(args, "--web-bind") ?? "127.0.0.1";
        string? key = Option(args, "--web-key") ?? Environment.GetEnvironmentVariable("AMQL_STUDIO_WEB_KEY");
        if (key is null && !IsLoopback(bind))
        {
            // Reachable from the network: never without a key.
            key = Convert.ToHexString(RandomNumberGenerator.GetBytes(12)).ToLowerInvariant();
        }
        return new Options(bind, port, string.IsNullOrEmpty(key) ? null : key);
    }

    /// <summary>Runs the web UI alone until Ctrl+C. Services' events go to a thread of their own.</summary>
    public static int RunAlone(Options options)
    {
        var loop = new BlockingCollection<Action>();
        var uiThread = new Thread(() =>
        {
            foreach (var a in loop.GetConsumingEnumerable())
            {
                try { a(); } catch (Exception e) { Console.Error.WriteLine("[web] " + e.Message); }
            }
        }) { IsBackground = true, Name = "studio-events" };
        uiThread.Start();
        UiThread.Install(() => Environment.CurrentManagedThreadId == uiThread.ManagedThreadId, loop.Add);

        var app = Build(options);
        _ = ServerController.Instance.DetectExternalAsync(AppSettings.Current.Server);
        Console.WriteLine($"AMQL Studio web UI on {Url(options)}  (Ctrl+C stops it)");
        try
        {
            app.Run();
        }
        finally
        {
            if (AppSettings.Current.Server.StopOnExit)
            {
                ServerController.Instance.StopNow();
            }
        }
        return 0;
    }

    /// <summary>Starts the web UI beside another front end; it stops with the process.</summary>
    public static void StartBeside(Options options)
    {
        var app = Build(options);
        app.StartAsync().GetAwaiter().GetResult();
        Console.Error.WriteLine($"AMQL Studio web UI on {Url(options)}");
    }

    public static string Url(Options o)
    {
        string host = o.Bind is "0.0.0.0" or "*" or "::" or "+" ? Dns.GetHostName() : o.Bind;
        return $"http://{host}:{o.Port}/" + (o.Key is null ? "" : $"?key={o.Key}");
    }

    private static WebApplication Build(Options options)
    {
        Project.OpenLastOrDefault();
        var builder = WebApplication.CreateSlimBuilder();
        builder.Logging.ClearProviders();
        builder.Logging.AddSimpleConsole().SetMinimumLevel(LogLevel.Warning);
        string bind = options.Bind is "0.0.0.0" or "*" ? "*" : options.Bind.Contains(':') ? $"[{options.Bind}]" : options.Bind;
        builder.WebHost.UseUrls($"http://{bind}:{options.Port}");
        var app = builder.Build();

        if (options.Key is { } key)
        {
            app.Use(async (ctx, next) =>
            {
                if (ctx.Request.Query.TryGetValue("key", out var q) && Same(q.ToString(), key))
                {
                    ctx.Response.Cookies.Append("amql-studio", key, new CookieOptions { HttpOnly = true, SameSite = SameSiteMode.Strict });
                    if (ctx.Request.Path == "/")
                    {
                        ctx.Response.Redirect("/");
                        return;
                    }
                }
                else if (!(ctx.Request.Cookies.TryGetValue("amql-studio", out var c) && Same(c, key))
                         && !(ctx.Request.Headers.Authorization.ToString() is { } auth && Same(auth, "Bearer " + key)))
                {
                    ctx.Response.StatusCode = 401;
                    await ctx.Response.WriteAsync("AMQL Studio: open the address with ?key=… as printed when it started.");
                    return;
                }
                await next();
            });
        }
        // Writes only from this page: a form on another site cannot post here.
        app.Use(async (ctx, next) =>
        {
            if (HttpMethods.IsPost(ctx.Request.Method) && ctx.Request.Headers["X-Amql-Studio"] != "1")
            {
                ctx.Response.StatusCode = 403;
                return;
            }
            await next();
        });

        Map(app);
        MapRemote(app);
        MapClusters(app);
        return app;
    }

    private static void Map(WebApplication app)
    {
        app.MapGet("/", () => Results.Content(Page(), "text/html; charset=utf-8"));

        // ── server ──────────────────────────────────────────────────────────
        app.MapGet("/api/state", () => Results.Json(StateDto(), Json));
        app.MapPost("/api/server/start", async () =>
        {
            var c = ServerController.Instance;
            if (!c.CanStart) return Results.BadRequest(new { error = $"the server is {c.State}" });
            if (!AppSettings.Current.Server.Models.Any(m => m.Enabled)) return Results.BadRequest(new { error = "tick a model to serve first" });
            _ = c.StartAsync(AppSettings.Current.Server);
            await Task.Delay(100);
            return Results.Json(StateDto(), Json);
        });
        app.MapPost("/api/server/stop", async () =>
        {
            await ServerController.Instance.StopAsync();
            return Results.Json(StateDto(), Json);
        });
        app.MapGet("/api/server/console", (int? from) =>
        {
            var lines = ServerController.Instance.ConsoleSnapshot();
            return Results.Json(new { lines, commandLine = ServerController.Instance.LastCommandLine }, Json);
        });
        app.MapGet("/api/server/profile", () => Results.Json(ProfileDto(), Json));
        app.MapPost("/api/server/profile", async (HttpRequest req) =>
        {
            var body = await JsonNode.ParseAsync(req.Body) as JsonObject;
            if (body is null) return Results.BadRequest();
            var p = AppSettings.Current.Server;
            if (body["port"]?.GetValue<int>() is { } port) p.Port = port;
            if (body["device"]?.GetValue<string>() is { } dev) p.Device = dev;
            if (body.ContainsKey("maxRamGb")) p.MaxRamGb = body["maxRamGb"]?.GetValue<double?>();
            if (body.ContainsKey("gpuMemoryGb")) p.GpuMemoryGb = body["gpuMemoryGb"]?.GetValue<double?>();
            if (body["gpuFormat"]?.GetValue<string>() is { } gf) p.GpuFormat = gf;
            if (body["kvFormat"]?.GetValue<string>() is { } kf) p.KvFormat = kf;
            if (body["think"]?.GetValue<bool>() is { } think) p.Think = think;
            if (body["listenOnNetwork"]?.GetValue<bool>() is { } net) p.ListenOnNetwork = net;
            if (body["extraArguments"]?.GetValue<string>() is { } extra) p.ExtraArguments = extra;
            if (body["behaviours"] is JsonObject behaviours)
            {
                foreach (var b in ServerOptions.Behaviours)
                {
                    if (behaviours[b.Label]?.GetValue<bool>() is { } on) b.Set(p, on);
                }
            }
            AppSettings.Current.Save();
            return Results.Json(ProfileDto(), Json);
        });

        // ── models ──────────────────────────────────────────────────────────
        app.MapGet("/api/models", async (bool? rescan) =>
        {
            if (_models is null || rescan == true)
            {
                _models = await ModelLibrary.ScanAsync(AppSettings.Current);
            }
            var profile = AppSettings.Current.Server;
            return Results.Json(new
            {
                folders = AppSettings.Current.ModelFolders,
                summary = ServerOptions.SelectionSummary(_models, profile),
                models = _models.Select(m => new
                {
                    m.Path, m.Name, kind = m.KindLabel, size = m.SizeLabel, m.ContextLength, m.Problem, inputs = m.InputsLabel,
                    enabled = ServerOptions.Served(profile, m.Path)?.Enabled == true,
                    id = ServerOptions.Served(profile, m.Path)?.EffectiveId,
                }),
            }, Json);
        });
        app.MapPost("/api/models/enable", async (HttpRequest req) =>
        {
            var body = await JsonNode.ParseAsync(req.Body);
            string? path = body?["path"]?.GetValue<string>();
            bool enabled = body?["enabled"]?.GetValue<bool>() ?? true;
            if (path is null) return Results.BadRequest();
            ServerOptions.SetEnabled(AppSettings.Current.Server, path, enabled);
            AppSettings.Current.Save();
            return Results.Ok();
        });
        app.MapPost("/api/models/folders", async (HttpRequest req) =>
        {
            var body = await JsonNode.ParseAsync(req.Body);
            string? folder = body?["folder"]?.GetValue<string>();
            bool remove = body?["remove"]?.GetValue<bool>() ?? false;
            if (string.IsNullOrWhiteSpace(folder)) return Results.BadRequest();
            var folders = AppSettings.Current.ModelFolders;
            if (remove) folders.RemoveAll(f => ServerOptions.SamePath(f, folder));
            else if (!folders.Any(f => ServerOptions.SamePath(f, folder))) folders.Add(folder.Trim());
            AppSettings.Current.Save();
            _models = null;
            return Results.Ok();
        });

        // ── monitor ─────────────────────────────────────────────────────────
        app.MapGet("/api/status", async (CancellationToken cancel) =>
        {
            var c = ServerController.Instance;
            if (!c.IsRunning) return Results.Json(new { running = false }, Json);
            try
            {
                var status = await new ServerClient(c.BaseUrl, c.ApiKey).GetStatusAsync(cancel);
                return Results.Json(new { running = true, status }, Json);
            }
            catch (Exception e) when (e is HttpRequestException or TaskCanceledException)
            {
                return Results.Json(new { running = true, error = e.Message }, Json);
            }
        });
        app.MapGet("/api/system", async () =>
        {
            var gpu = await SystemInfo.SampleGpuAsync();
            var mem = SystemInfo.ReadMemInfo();
            return Results.Json(new { totalRam = SystemInfo.TotalRamBytes, availableRam = mem?.Available, gpu }, Json);
        });

        // ── playground ──────────────────────────────────────────────────────
        app.MapPost("/api/chat", async (HttpContext ctx) =>
        {
            var c = ServerController.Instance;
            if (!c.IsRunning)
            {
                ctx.Response.StatusCode = 409;
                await ctx.Response.WriteAsJsonAsync(new { error = "the server is not running" });
                return;
            }
            var body = await JsonNode.ParseAsync(ctx.Request.Body) as JsonObject ?? new JsonObject();
            ctx.Response.ContentType = "text/event-stream";
            ctx.Response.Headers.CacheControl = "no-cache";
            var gate = new SemaphoreSlim(1);
            async Task Send(object o)
            {
                await gate.WaitAsync();
                try
                {
                    await ctx.Response.WriteAsync("data: " + JsonSerializer.Serialize(o, Json) + "\n\n");
                    await ctx.Response.Body.FlushAsync();
                }
                catch (Exception) { /* the page went away */ }
                finally { gate.Release(); }
            }
            try
            {
                var pending = new List<Task>();
                var usage = await new ServerClient(c.BaseUrl, c.ApiKey).StreamChatAsync(body,
                    (text, reasoning) => pending.Add(Send(new { text, reasoning })), ctx.RequestAborted);
                await Task.WhenAll(pending);
                await Send(new { done = true, usage });
            }
            catch (Exception e) when (e is not OperationCanceledException)
            {
                await Send(new { error = e.Message });
            }
        });
        app.MapGet("/api/chat/models", async (CancellationToken cancel) =>
        {
            var c = ServerController.Instance;
            if (!c.IsRunning) return Results.Json(Array.Empty<object>(), Json);
            try
            {
                var models = await new ServerClient(c.BaseUrl, c.ApiKey).GetModelsAsync(cancel);
                return Results.Json(models.Select(m => new { id = m.Id, capabilities = m.Capabilities }), Json);
            }
            catch (Exception e) when (e is HttpRequestException or TaskCanceledException)
            {
                return Results.Json(Array.Empty<object>(), Json);
            }
        });
        app.MapGet("/api/playground", () => Results.Json(AppSettings.Current.Playground, Json));

        // ── tools ───────────────────────────────────────────────────────────
        app.MapGet("/api/commands", () => Results.Json(CommandCatalog.ByCategory().Select(g => new
        {
            category = g.Key,
            commands = g.Select(c => new
            {
                c.Name, c.Summary,
                values = Project.Project.Commands.TryGetValue(c.Name, out var s) ? s.Values : new Dictionary<string, string>(),
                @params = c.Params.Select(p => new
                {
                    p.Key, label = CommandForms.Friendly(p), kind = p.Kind.ToString(), editor = p.Editor.ToString(),
                    p.Flag, p.DefaultValue, p.Help, p.Choices, p.Required, basic = CommandForms.IsBasic(p),
                }),
            }),
        }), Json));
        app.MapPost("/api/commands/preview", async (HttpRequest req) =>
        {
            var (cmd, values) = await ReadCommand(req);
            if (cmd is null) return Results.NotFound();
            return Results.Json(new { commandLine = CommandForms.CommandLine(Project.Cli, cmd, values), missing = CommandForms.MissingRequired(cmd, values) }, Json);
        });
        app.MapPost("/api/commands/run", async (HttpRequest req) =>
        {
            var (cmd, values) = await ReadCommand(req);
            if (cmd is null) return Results.NotFound();
            if (CommandForms.MissingRequired(cmd, values) is { Count: > 0 } missing)
            {
                return Results.BadRequest(new { error = "missing: " + string.Join(", ", missing) });
            }
            // Remember the form, as the other front ends do.
            UiThread.Run(() =>
            {
                Project.Project.Commands[cmd.Name] = new CommandState { Values = new(values, StringComparer.OrdinalIgnoreCase) };
            });
            var run = new WebRun(CommandForms.CommandLine(Project.Cli, cmd, values));
            var started = new TaskCompletionSource<int>();
            UiThread.Run(() =>
            {
                _ = Project.RunAsync(cmd, values, null,
                    record => { run.Record = record; Runs[record.Id] = run; started.TrySetResult(record.Id); },
                    run.Add, pct => run.Progress = pct, run.Cancel.Token);
            });
            int id = await started.Task;
            return Results.Json(new { id }, Json);
        });
        app.MapGet("/api/runs", () => Results.Json(Project.History.Take(50).Select(r => new
        {
            r.Id, r.Command, r.Status, r.ExitCode, r.ProgressPercent, started = r.StartedUtc, finished = r.FinishedUtc, live = Runs.ContainsKey(r.Id),
        }), Json));
        app.MapGet("/api/runs/{id:int}", (int id, int? from) =>
        {
            if (Runs.TryGetValue(id, out var run))
            {
                var (lines, next) = run.Since(from ?? 0);
                var r = run.Record!;
                return Results.Json(new { r.Id, r.Command, r.Status, r.ExitCode, r.ProgressPercent, r.Error, run.CommandLine, lines, next }, Json);
            }
            var old = Project.History.FirstOrDefault(r => r.Id == id);
            if (old is null) return Results.NotFound();
            return Results.Json(new { old.Id, old.Command, old.Status, old.ExitCode, old.ProgressPercent, old.Error,
                commandLine = "amql-cli " + old.Command + " " + string.Join(' ', old.Arguments.Select(CommandForms.QuoteIfNeeded)),
                lines = (from ?? 0) == 0 ? old.OutputTail : new List<string>(), next = old.OutputTail.Count }, Json);
        });
        app.MapPost("/api/runs/{id:int}/cancel", (int id) =>
        {
            if (!Runs.TryGetValue(id, out var run)) return Results.NotFound();
            run.Cancel.Cancel();
            return Results.Ok();
        });
    }

    private static async Task<(CommandDef?, Dictionary<string, string>)> ReadCommand(HttpRequest req)
    {
        var body = await JsonNode.ParseAsync(req.Body);
        var cmd = CommandCatalog.Find(body?["command"]?.GetValue<string>() ?? "");
        var values = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        if (body?["values"] is JsonObject o)
        {
            foreach (var (k, v) in o)
            {
                if (v?.ToString() is { } s) values[k] = s;
            }
        }
        return (cmd, values);
    }

    private static object StateDto()
    {
        var c = ServerController.Instance;
        return new
        {
            state = c.State.ToString(), c.Detail, c.LoadingModel, c.ModelsLoaded, c.ModelsTotal,
            c.IsRunning, c.CanStart, c.CanStop, c.BaseUrl, c.ProcessId, c.StartedAt,
            version = Assembly.GetExecutingAssembly().GetName().Version?.ToString(3),
            machine = Environment.MachineName,
            project = Project.DisplayName,
        };
    }

    private static object ProfileDto()
    {
        var p = AppSettings.Current.Server;
        return new
        {
            p.Port, p.Device, p.MaxRamGb, p.GpuMemoryGb, p.GpuFormat, p.KvFormat, p.Think, p.ListenOnNetwork, p.ExtraArguments,
            behaviours = ServerOptions.Behaviours.Select(b => new { label = b.Label, help = b.Help, on = b.Get(p) }),
            gpuFormats = ServerOptions.GpuFormats.Select(f => new { label = f.Label, value = f.Value }),
            kvFormats = ServerOptions.KvFormats.Select(f => new { label = f.Label, value = f.Value }),
            commandLine = ServerOptions.CommandLinePreview(p),
        };
    }

    private static string? _page;

    private static string Page()
    {
        if (_page is null)
        {
            using var s = typeof(WebHost).Assembly.GetManifestResourceStream("Amql.Gui.Web.index.html")!;
            using var r = new StreamReader(s, Encoding.UTF8);
            _page = r.ReadToEnd();
        }
        return _page;
    }

    private static bool Same(string a, string b) =>
        CryptographicOperations.FixedTimeEquals(Encoding.UTF8.GetBytes(a), Encoding.UTF8.GetBytes(b));

    private static bool IsLoopback(string bind) =>
        bind is "localhost" || (IPAddress.TryParse(bind, out var ip) && IPAddress.IsLoopback(ip));

    private static string? Option(string[] args, string name)
    {
        for (int i = 0; i < args.Length - 1; i++)
        {
            if (string.Equals(args[i], name, StringComparison.OrdinalIgnoreCase)) return args[i + 1];
        }
        return null;
    }

    /// <summary>A command started from the web page: its output, kept for the page to poll.</summary>
    private sealed class WebRun(string commandLine)
    {
        private const int Keep = 4000;
        private readonly List<string> _lines = new();
        private int _trimmed;

        public string CommandLine { get; } = commandLine;
        public RunRecord? Record { get; set; }
        public double? Progress { get; set; }
        public CancellationTokenSource Cancel { get; } = new();

        public void Add(string line)
        {
            lock (_lines)
            {
                _lines.Add(line);
                if (_lines.Count > Keep)
                {
                    int drop = _lines.Count - Keep;
                    _lines.RemoveRange(0, drop);
                    _trimmed += drop;
                }
            }
        }

        /// <summary>Lines from absolute index <paramref name="from"/>, and the index to ask for next.</summary>
        public (List<string> Lines, int Next) Since(int from)
        {
            lock (_lines)
            {
                int start = Math.Max(0, from - _trimmed);
                var lines = start >= _lines.Count ? new List<string>() : _lines.GetRange(start, _lines.Count - start);
                return (lines, _lines.Count + _trimmed);
            }
        }
    }
}
