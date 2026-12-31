using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Channels;
using Amql.Cli;
using Amql.Hf;
using Amql.Inference;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;

namespace Amql.Server;

/// <summary>A request the endpoint refuses, with the HTTP status and the
/// OpenAI error <c>type</c>/<c>code</c> to report it under.</summary>
public sealed class ApiException : Exception
{
    public int Status { get; }
    public string Type { get; }
    public string? Code { get; }
    public string? Param { get; }

    /// <summary>Sent as <c>Retry-After</c> (seconds) when set.</summary>
    public int? RetryAfterSeconds { get; init; }

    public ApiException(int status, string message, string type = "invalid_request_error", string? code = null, string? param = null)
        : base(message)
    {
        Status = status;
        Type = type;
        Code = code;
        Param = param;
    }
}

/// <param name="Think">Think before answering when a request does not say.</param>
/// <param name="Temperature">Sampling defaults for requests that leave them out.</param>
public sealed record ServerSettings(string? ApiKey = null, int DefaultMaxTokens = 1024, bool Think = false,
    float? Temperature = null, float? TopP = null, int? TopK = null)
{
    public IImageBackend? Images { get; init; }

    /// <summary>Thinking tokens after which a reply's block is closed, for models and
    /// requests that do not say (<c>--thinking-budget</c>; 0: never).</summary>
    public int ThinkingBudget { get; init; }

    /// <summary>Fork and vote for requests that do not say (<c>--vote K</c>; null: off). See <see cref="AnswerVote"/>.</summary>
    public VoteSettings? Vote { get; init; }

    /// <summary>N-gram packs by name (<c>--ngram-pack</c>), for requests and models to choose from.</summary>
    public IReadOnlyDictionary<string, Amql.Inference.NGram.NGramPack> NGramPacks { get; init; } =
        new Dictionary<string, Amql.Inference.NGram.NGramPack>();

    /// <summary>How a chosen pack is blended (λ and its gates), unless a request says otherwise.</summary>
    public Amql.Inference.NGram.NGramPrior NGramDefaults { get; init; } = new(Array.Empty<Amql.Inference.NGram.NGramPack>());

    /// <summary>Memory packs (<c>--memory-pack</c>) and how they are mixed; off unless a request names them.</summary>
    public ServerMemory Memory { get; init; } = new();

    /// <summary>The model store (<c>--model-store</c>): the folder containers are received into and listed from over
    /// <c>/amql/containers</c>, and where this host, as a cluster node, looks for a coordinator's container by name.
    /// Null: no store (those routes answer 501).</summary>
    public string? ModelStore { get; init; }

    /// <summary>The server's own flags a backup writes into its manifest (<see cref="Provisioning.PortableArgs"/>).</summary>
    public IReadOnlyList<string> BackupArgs { get; init; } = [];

    /// <summary>A backup folder served to provisioning servers at <c>/amql/provision/…</c> (<c>--provision-serve</c>);
    /// null: not served.</summary>
    public string? ProvisionServe { get; init; }

    /// <summary>The voice store (<c>--voice-store</c>): named voices for <c>/v1/audio/speech</c>, listed at
    /// <c>/v1/audio/voices</c> and changed over <c>/amql/voices</c>. Null: a <c>voices</c> folder beside the model store.</summary>
    public string? VoiceStore { get; init; }

    /// <summary>The folder training runs live in (<c>--train-runs</c>), one folder each, launched over
    /// <c>/amql/training</c>. Null: those routes answer 501.</summary>
    public string? TrainRuns { get; init; }

    /// <summary><c>--self-train auto</c>: each loaded model whose Entail adapters have interfaces is self-trained, when idle,
    /// whenever what it would teach changes (docs/entail-self-train.md, "Automatic"). The candidate is gated, never loaded.</summary>
    public bool SelfTrainAuto { get; init; }

    /// <summary><c>--self-train load</c>: as auto, and a candidate that passes the gate goes into the model (as "self-train") when idle.</summary>
    public bool SelfTrainLoad { get; init; }

    /// <summary>How often the automatic self-train looks (<c>--self-train-every</c> seconds, 600 by default).</summary>
    public TimeSpan SelfTrainEvery { get; init; } = TimeSpan.FromMinutes(10);

    /// <summary>The judge (and generator) servers a persona run may reach (<c>--judge-hosts</c>: exact host names,
    /// addresses and CIDR ranges, comma-separated); null: the server itself (<see cref="Amql.Persona.JudgeHosts.Default"/>).
    /// Link-local addresses never; loopback and private ones only when their range is listed.</summary>
    public string? JudgeHosts { get; init; }

    /// <summary>The other servers' base URLs now (<c>--peers</c>, <c>AMQL_PEERS</c>, <c>"peers"</c> at the top of
    /// <c>--config</c>, or the list saved through <c>PUT /amql/peers</c>): an adapter change is repeated on every peer
    /// model of the same container, and they are the default <c>nodes</c> of <c>POST /amql/update</c>. Empty (the
    /// default): off, the server behaves as before. Each read is a snapshot of <see cref="PeerList"/>; setting it
    /// gives a new list whose start list it is.</summary>
    public IReadOnlyList<string> Peers
    {
        get => PeerList.Current;
        init => PeerList = new PeerList(value);
    }

    /// <summary>The one peer list every reader goes through, changed at run time by <c>/amql/peers</c>.</summary>
    public PeerList PeerList { get; init; } = new([]);

    /// <summary>Creates the HTTP handler the peer calls go through; null uses the default. A test seam:
    /// tests stand two in-process servers side by side, or record what a server sends.</summary>
    public Func<HttpMessageHandler>? PeerHandler { get; init; }

    /// <summary>Dynamic adapters (<c>--dynamic-adapters</c> and its companions; off by default). See
    /// <see cref="DynamicAdapterHost"/>.</summary>
    public DynamicAdapterSettings DynamicAdapters { get; init; } = new();

    /// <summary>Serve AMQL Studio at <c>/studio/</c> (<c>--no-studio</c> turns it off). See <see cref="StudioRoutes"/>.</summary>
    public bool Studio { get; init; } = true;

    /// <summary>The other servers (<c>--studio-origins</c>: <c>http://host:port</c>) whose Studio page may call this one,
    /// and which this one's page may call. Empty: none.</summary>
    public IReadOnlyList<string> StudioOrigins { get; init; } = [];
}

/// <summary>Responses kept for <c>previous_response_id</c>: each response's
/// conversation (its instructions excluded), the newest few hundred, in memory.</summary>
public sealed class ResponseStore
{
    private readonly int _capacity;
    private readonly Dictionary<string, IReadOnlyList<ChatMessage>> _kept = new(StringComparer.Ordinal);
    private readonly Queue<string> _order = new();

    public ResponseStore(int capacity = 512) => _capacity = capacity;

    public IReadOnlyList<ChatMessage>? Get(string id)
    {
        lock (_kept)
        {
            return _kept.GetValueOrDefault(id);
        }
    }

    public void Put(string id, IReadOnlyList<ChatMessage> conversation)
    {
        lock (_kept)
        {
            _kept[id] = conversation;
            _order.Enqueue(id);
            while (_order.Count > _capacity)
            {
                _kept.Remove(_order.Dequeue());
            }
        }
    }
}

/// <summary>
/// The HTTP surface of amql-server. Every endpoint is offered only for models
/// whose containers can serve it:
/// <list type="bullet">
/// <item><c>POST /v1/decisions</c>, <c>/v1/systemone</c> — TypeSafe / OpenJEV decisions (Von);
/// <c>POST /api/v1/decisions</c> — the same in jevai.org's <c>{ code, message, data }</c> envelope.</item>
/// <item><c>POST /v1/embeddings</c> — OpenAI embeddings (embedding containers).</item>
/// <item><c>POST /v1/audio/transcriptions</c> — OpenAI speech to text (containers with an audio encoder that say transcripts).</item>
/// <item><c>POST /v1/chat/completions</c>, <c>POST /v1/responses</c> — OpenAI chat and
/// Responses, streaming or not (generative decoders with a chat template).</item>
/// <item><c>GET /v1/models</c>, <c>GET /health</c>.</item>
/// <item><c>POST /mcp</c>: every operation as a Model Context Protocol tool (<see cref="McpRoutes"/>).</item>
/// </list>
/// </summary>
public static partial class ServerApp
{
    private static readonly JsonSerializerOptions Json = new()
    {
        Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
    };

    /// <summary>The server over models already loaded by the caller (which keeps them: an unload through
    /// the API frees one, and disposing it again is harmless). Models added at run time load through
    /// <see cref="LocalModelLoader"/>; there is no cluster engine.</summary>
    public static WebApplication Build(IReadOnlyList<ModelHost> models, ServerSettings settings, string[]? args = null)
    {
        var registry = new ModelRegistry(new LocalModelLoader());
        foreach (var m in models)
        {
            registry.Add(ModelRegistry.SpecOf(m), m);
        }
        return Build(registry, settings, args);
    }

    public static WebApplication Build(ModelRegistry models, ServerSettings settings, string[]? args = null)
    {
        // The state file records the peer list saved at run time: the registry writes the list the server reads.
        models.Peers = settings.PeerList;
        var kvPeers = new KvPeers(() => settings.Peers, settings.ApiKey, settings.PeerHandler);
        models.KvPeers = kvPeers;
        var replyPeers = new ReplyPeers(kvPeers, settings.ApiKey, settings.PeerHandler);
        models.ReplyPeers = replyPeers;
        var builder = WebApplication.CreateSlimBuilder(args ?? Array.Empty<string>());
        builder.Logging.SetMinimumLevel(LogLevel.Warning);
        // Under systemd (Type=notify, scripts/service/install-server-linux.sh): READY=1 once listening,
        // STOPPING=1 on SIGTERM, journal-shaped log lines. Does nothing anywhere else.
        // The host's notifier deletes NOTIFY_SOCKET from the environment when it is first resolved;
        // a self-update hands the socket on to its successor, so keep the path first.
        SelfUpdate.NotifySocket ??= Environment.GetEnvironmentVariable("NOTIFY_SOCKET");
        builder.Services.AddSystemd();
        McpRoutes.AddServices(builder.Services);
        // A conversation carries its images in every request, as text.
        builder.WebHost.ConfigureKestrel(k => k.Limits.MaxRequestBodySize = 256L << 20);
        var app = builder.Build();
        app.Lifetime.ApplicationStopped.Register(kvPeers.Dispose);
        app.Lifetime.ApplicationStopped.Register(replyPeers.Dispose);

        var imageQueue = new ImageQueue();
        var images = settings.Images;
        var nativeImages = images as NativeImageBackend;
        if (nativeImages != null) app.Lifetime.ApplicationStopped.Register(nativeImages.Dispose);
        bool AdvertiseImages() => images != null && models.Find(images.Id) == null;

        // Before everything else, so an MCP tool call passes through all of what follows (docs/server.md, "MCP").
        McpRoutes.UseMcp(app);
        StudioRoutes.Use(app, settings);

        // One line per request, whatever its path: a client calling the wrong URL shows up here.
        app.Use(async (ctx, next) =>
        {
            var clock = System.Diagnostics.Stopwatch.StartNew();
            var trace = ServerStats.Begin(ctx.Request.Method, ctx.Request.Path.Value ?? "", ServerStats.ClientIdOf(ctx.Request.Headers), ctx.RequestAborted);
            try
            {
                await next(ctx);
            }
            finally
            {
                ServerStats.End(trace, ctx.Response.StatusCode);
                Log($"{ctx.Connection.RemoteIpAddress} {ctx.Request.Method} {ctx.Request.Path}{ctx.Request.QueryString} -> {ctx.Response.StatusCode} ({clock.ElapsedMilliseconds} ms)");
            }
        });

        app.Use(async (ctx, next) =>
        {
            try
            {
                if (settings.ApiKey is { } key &&
                    (ctx.Request.Path.StartsWithSegments("/v1") || ctx.Request.Path.StartsWithSegments("/api") ||
                     ctx.Request.Path.StartsWithSegments("/amql") || ctx.Request.Path.StartsWithSegments(McpRoutes.Path)))
                {
                    string auth = ctx.Request.Headers.Authorization.ToString();
                    if (!System.Security.Cryptography.CryptographicOperations.FixedTimeEquals(
                            Encoding.UTF8.GetBytes(auth), Encoding.UTF8.GetBytes($"Bearer {key}")))
                    {
                        throw new ApiException(401, "Incorrect API key provided.", "invalid_request_error", "invalid_api_key");
                    }
                }
                McpRoutes.CheckOrigin(ctx, settings);
                await next(ctx);
            }
            catch (ApiException e) when (!ctx.Response.HasStarted)
            {
                Log($"{ctx.Request.Method} {ctx.Request.Path} -> {e.Status} {e.Code ?? e.Type}: {e.Message}");
                await WriteError(ctx, e);
            }
            catch (JsonException e) when (!ctx.Response.HasStarted)
            {
                Log($"{ctx.Request.Method} {ctx.Request.Path} -> 400 invalid JSON: {e.Message}");
                await WriteError(ctx, new ApiException(400, $"the request body is not valid JSON: {e.Message}"));
            }
            catch (Amql.Inference.Distributed.TpException e) when (!ctx.Response.HasStarted)
            {
                // A request on a cluster that has just ended (a node gone before the coordinator's watch saw it):
                // the model goes back to waiting, and the client may try again.
                Log($"{ctx.Request.Method} {ctx.Request.Path} -> 503 cluster_failed: {e.Message}");
                await WriteError(ctx, new ApiException(503, $"the model's cluster failed: {e.Message}", "server_error", "cluster_failed")
                {
                    RetryAfterSeconds = 1,
                });
            }
            catch (Exception e) when (e is not OperationCanceledException && !ctx.Response.HasStarted)
            {
                // A failure of the server's own: logged whole, and reported to the client in the API's shape.
                Log($"{ctx.Request.Method} {ctx.Request.Path} -> 500{Environment.NewLine}{e}");
                await WriteError(ctx, new ApiException(500, e.Message, "server_error"));
            }
        });

        // A self-update drains the server: new inference requests are refused (503) while the ones
        // in flight finish; management, health and the update endpoint stay open. The drain waits on
        // the count this middleware keeps.
        app.Use(async (ctx, next) =>
        {
            string path = ctx.Request.Path.Value ?? "";
            if (SelfUpdate.Blocks(path))
            {
                throw new ApiException(503, "the server is draining for an update; retry shortly", "server_error", "server_draining")
                {
                    RetryAfterSeconds = 2,
                };
            }
            bool inference = SelfUpdate.IsInferencePath(path);
            using var foreground = images != null && inference && !ctx.Request.Path.StartsWithSegments("/v1/images")
                ? imageQueue.Foreground() : null;
            using var residency = foreground != null ? nativeImages?.SuspendResidency() : null;
            if (inference)
            {
                SelfUpdate.EnterInference();
            }
            try
            {
                await next(ctx);
            }
            finally
            {
                if (inference)
                {
                    SelfUpdate.ExitInference();
                }
            }
        });

        app.MapGet("/health", () => Results.Json(new JsonObject
        {
            ["status"] = "ok",
            ["build"] = SelfUpdate.Build,
            ["started"] = SelfUpdate.Started,
            ["draining"] = SelfUpdate.IsDraining,
            ["models"] = new JsonArray(models.Models.Select(m => (JsonNode?)m.Id).Concat(AdvertiseImages() ? [JsonValue.Create(images!.Id)] : []).ToArray()),
        }, Json));

        // What the server is doing, for a monitor: in-flight and recent requests, per-model totals.
        app.MapGet("/amql/status", (Delegate)((HttpContext ctx) =>
        {
            // ?client_request_id= keeps the lists to the requests a client sent under that id.
            string? asked = ctx.Request.Query["client_request_id"].FirstOrDefault();
            return Results.Json(Status(string.IsNullOrEmpty(asked) ? null : asked), Json);
        }));
        JsonObject Status(string? clientId)
        {
            var status = ServerStats.Snapshot(models.Models, clientId);
            status["kv_peers"] = kvPeers.Describe();
            status["reply_peers"] = replyPeers.Describe();
            return status;
        }
        StudioRoutes.Map(app, models, settings, () => Status(null));

        app.MapGet("/v1/models", () => Results.Json(new JsonObject
        {
            ["object"] = "list",
            ["data"] = new JsonArray(models.Models.Select(m => (JsonNode?)ModelJson(m, settings, models)).Concat(AdvertiseImages() ? [ImageJson(images!)] : []).ToArray()),
        }, Json));
        app.MapGet("/v1/models/{id}", (string id) => models.Find(id) is { } model
            ? Results.Json(ModelJson(model, settings, models), Json)
            : images?.Id == id ? Results.Json(ImageJson(images), Json)
            : throw ModelRegistry.NotFound(id));
        app.MapPost("/v1/images/generations", (Delegate)((HttpContext ctx) =>
            GenerateImage(ctx, AdvertiseImages() ? images : null, imageQueue)));
        ManagementRoutes.Map(app, models, settings, m => ModelJson(m, settings, models));
        ProvisioningRoutes.Map(app, models, settings);
        ModelStoreRoutes.Map(app, models, settings);
        AdapterRoutes.Map(app, models, settings);
        DynamicAdapterRoutes.Map(app, models, settings);
        ExploreRoutes.Map(app, models, settings);
        TraceRoutes.Map(app, models, settings);
        SettingsRoutes.Map(app, models, settings);
        UpdateRoutes.Map(app, models, settings);
        PeerRoutes.Map(app, models, settings);
        KvPeerRoutes.Map(app, models, settings, kvPeers, replyPeers);
        VersionRoutes.Map(app, settings);
        TrainingRoutes.Map(app, models, settings);
        PipelineRoutes.Map(app, settings);
        ExpressionRoutes.Map(app);
        MapMicroModels(app, models, settings);

        // The machine itself, for a monitor on another one: CPU, memory, GPUs, the store's disk.
        app.MapGet("/amql/system", (Delegate)(async (HttpContext ctx) => Results.Json(await HostSampler.SampleAsync(settings, ctx.RequestAborted), Json)));

        // Cast to Delegate: a lambda over HttpContext alone otherwise binds as a
        // RequestDelegate, which discards the returned IResult (an empty 200).
        app.MapPost("/v1/decisions", (Delegate)((HttpContext ctx) => Decisions(ctx, models, envelope: false)));
        app.MapPost("/v1/systemone", (Delegate)((HttpContext ctx) => Decisions(ctx, models, envelope: false)));
        app.MapPost("/api/v1/decisions", (Delegate)((HttpContext ctx) => Decisions(ctx, models, envelope: true)));
        app.MapPost("/v1/embeddings", (Delegate)((HttpContext ctx) => Embeddings(ctx, models)));
        app.MapPost("/v1/classify", (Delegate)((HttpContext ctx) => Classify(ctx, models)));
        app.MapPost("/v1/audio/transcriptions", (Delegate)((HttpContext ctx) => Transcriptions(ctx, models)));
        MapSpeech(app, models, settings);
        MapRealtime(app, models, settings);
        app.MapPost("/v1/chat/completions", (HttpContext ctx) => ChatCompletions(ctx, models, settings));
        var responses = new ResponseStore();
        app.MapPost("/v1/responses", (HttpContext ctx) => Responses(ctx, models, settings, responses));
        McpRoutes.Map(app);
        return app;
    }

    /// <summary>A model as <c>/v1/models</c> lists it: OpenAI's fields, then
    /// what it serves and, for a chat model, its context, whether it takes
    /// tools and thinks, its adapters, and the defaults it applies.
    /// <para>Then where it is in its life: <c>state</c> (unloaded, loading, loaded, unloading, failed),
    /// <c>error</c> when failed, <c>in_flight</c>, and <c>cluster</c> when it has a distribution (never
    /// its key). An unloaded model reports what it served when last loaded.</para></summary>
    private static JsonObject ModelJson(ServedModel served, ServerSettings settings, ModelRegistry registry)
    {
        ModelState state;
        ModelHost? host;
        Capability? capabilities;
        string? error;
        int inFlight;
        IDistributedModel? cluster;
        ConfiguredModel spec;
        lock (served.Sync)
        {
            (state, host, capabilities, error, inFlight, cluster, spec) =
                (served.State, served.Host, served.Capabilities, served.Error, served.InFlight, served.Cluster, served.Spec);
        }
        if (state != ModelState.Loaded)
        {
            host = null;   // unloading: its engines are about to go
        }
        var o = new JsonObject
        {
            ["id"] = served.Id,
            ["object"] = "model",
            ["created"] = host?.Created ?? (Directory.Exists(spec.Path) ? new DateTimeOffset(Directory.GetCreationTimeUtc(spec.Path)).ToUnixTimeSeconds() : 0),
            ["owned_by"] = "amql",
            ["capabilities"] = new JsonArray(CapabilityNames(capabilities ?? Capability.None).Select(c => (JsonNode?)c).ToArray()),
            ["state"] = StateName(state),
            ["in_flight"] = inFlight,
        };
        if (error is not null)
        {
            o["error"] = error;
        }
        if (spec.Distribution is { } distribution)
        {
            o["cluster"] = ClusterSummary(served, distribution, cluster);
        }
        if (Amql.MicroModel.Hosting.MicroModelContainer.Is(spec.Path))
        {
            // a micromodel: listed like any model, with its kind, and its live summary while loaded
            o["kind"] = "micromodel";
            o["capabilities"] = new JsonArray("micromodel");
            o["micromodel"] = MicroSummary(served.Id, spec.Path, state == ModelState.Loaded ? registry.MicroHost : null);
            return o;
        }
        // The container identity the fingerprint rests on: two models serve the same container exactly when
        // these are equal and not "none/none". An unloaded one is read from its path; null when that cannot be read.
        o["container"] = host?.ContainerIdentity ?? AdapterPeers.ContainerOf(spec.Path);
        if (host is null)
        {
            return o;
        }
        var m = host;
        o["fingerprint"] = m.Fingerprint;
        if (m.Generator is { } g)
        {
            o["context_length"] = g.ContextLength == int.MaxValue ? null : g.ContextLength;
            o["tools"] = g.RendersTools;
            o["images"] = g.Vision is not null;
            o["thinking"] = g.Thinks;
            o["adapters"] = new JsonArray(m.AdapterNames.Select(a => (JsonNode?)a).ToArray());
            o["concurrency"] = g.Concurrency;
            o["ngram_packs"] = new JsonArray(AvailablePacks(m, settings).Keys.Order(StringComparer.Ordinal).Select(n => (JsonNode?)n).ToArray());
            if (g.BatchRefusal is { } why)
            {
                o["batching"] = why;
            }
            if (g.Batch is { } batch)
            {
                // Speculative steps since the model loaded: verifies, the drafts they checked and kept,
                // those from the context, and branched steps with the extra rows and the tokens they won.
                var (steps, drafted, kept) = batch.SpeculationCounts;
                var (copySteps, copyDrafted, copyKept) = batch.CopyCounts;
                var (branched, rows, gained, _) = batch.BranchCounts;
                o["speculative_steps"] = new JsonObject
                {
                    ["steps"] = steps, ["drafted"] = drafted, ["kept"] = kept,
                    ["copy_steps"] = copySteps, ["copy_drafted"] = copyDrafted, ["copy_kept"] = copyKept,
                    ["branched_steps"] = branched, ["branch_rows"] = rows, ["branch_gained"] = gained,
                };
            }
            if (g.Batch is { Engine: { } engine } && engine.ExpertPlacementCounts is var placed && placed.DeviceStacks + placed.HostStacks + engine.ExpertDiskCounts.Stacks > 0)
            {
                // Where the expert stacks are, and how much of them is in mapped blocks, which a new generation
                // of the weights shares. "mapping" on with nothing mapped means the driver refused it.
                var (mappedAllocations, mappedBytes) = engine.ExpertMappedCounts;
                o["expert_memory"] = new JsonObject
                {
                    ["device_stacks"] = placed.DeviceStacks, ["device_bytes"] = placed.DeviceBytes,
                    ["host_stacks"] = placed.HostStacks, ["host_bytes"] = placed.HostBytes,
                    ["disk_stacks"] = engine.ExpertDiskCounts.Stacks, ["disk_bytes"] = engine.ExpertDiskCounts.Bytes,
                    ["mapping"] = engine.MapsExperts,
                    ["mapped_allocations"] = mappedAllocations, ["mapped_bytes"] = mappedBytes,
                };
            }
            if (m.Distributed)
            {
                // What a model across a cluster does not do (docs/server.md, "What a distributed model does not do").
                o["speculation"] = g.Batch?.Speculates ?? false;   // the drafter runs on the coordinator
                // Each node pages its own part of a kept prompt to its own disk (docs/tensor-parallel.md).
                o["kv_disk"] = g.Batch?.Store is not null;
                o["distributed"] = new JsonObject
                {
                    ["nodes"] = cluster?.Nodes.Count,
                    ["not_supported"] = new JsonArray(ModelHost.DistributedLimits.Select(l => (JsonNode?)l).ToArray()),
                };
            }
            o["defaults"] = new JsonObject
            {
                ["think"] = g.Thinks && Think(m, settings),
                ["max_tokens"] = MaxTokens(m, settings),
                ["temperature"] = m.Defaults.Temperature ?? settings.Temperature ?? 1f,
                ["top_p"] = m.Defaults.TopP ?? settings.TopP ?? 1f,
                ["top_k"] = m.Defaults.TopK ?? settings.TopK ?? 0,
                ["thinking_budget"] = m.Defaults.ThinkingBudget ?? settings.ThinkingBudget,
                ["dynamic_adapters"] = DynamicAdapterHost.ModeName(DynamicAdapterHost.ModeOf(m.Defaults.DynamicAdapters) ?? settings.DynamicAdapters.Mode),
                ["vote"] = settings.Vote?.Answers ?? 0,
            };
        }
        return o;
    }

    public static string StateName(ModelState state) => state switch
    {
        ModelState.Unloaded => "unloaded",
        ModelState.Loading => "loading",
        ModelState.Loaded => "loaded",
        ModelState.Unloading => "unloading",
        ModelState.Waiting => "waiting",
        _ => "failed",
    };

    /// <summary>A model's distribution and, while formed, its nodes: never the key. Then where its cluster is
    /// (docs/server.md, "A model's cluster state"): <c>state</c> (<c>forming</c>, <c>ready</c>, <c>waiting</c>;
    /// <c>unloaded</c>, <c>unloading</c> or <c>failed</c> when it is not wanted), <c>attempts</c>,
    /// <c>next_attempt_in_s</c>, <c>last_error</c>, <c>since</c>, <c>refused</c>, and in <c>nodes</c> each
    /// node's <c>address</c>, <c>capacity</c>, <c>state</c>, <c>error</c> and <c>bytes</c>.</summary>
    internal static JsonObject ClusterSummary(ServedModel m, ClusterSpec distribution, IDistributedModel? cluster)
    {
        ModelState state;
        bool attempting;
        int attempts;
        DateTime? next;
        string? lastError;
        DateTime since;
        bool refused;
        IReadOnlyDictionary<string, ClusterNodeReport> reports;
        lock (m.Sync)
        {
            (state, attempting, attempts, next, lastError, since, refused, reports) = (m.State, m.Attempting, m.ClusterAttempts, m.NextAttemptUtc,
                m.ClusterLastError, m.ClusterSinceUtc, m.ClusterRefused, m.ClusterNodes);
        }
        var o = distribution.ToJson();
        var nodes = o["nodes"]!.AsArray();
        int index = 0;
        foreach (var n in nodes)
        {
            var node = n!.AsObject();
            node["node"] = ++index;   // the coordinator is node 0
            string address = node["address"]!.GetValue<string>();
            var report = reports.GetValueOrDefault(address);
            node["capacity"] ??= report?.Capacity;
            node["state"] = report?.State;
            node["error"] = report?.Error;
            node["bytes"] = state == ModelState.Loaded ? report?.Bytes : null;
        }
        o["state"] = state switch
        {
            ModelState.Loading => "forming",
            ModelState.Waiting => attempting ? "forming" : "waiting",
            ModelState.Loaded => "ready",
            _ => StateName(state),
        };
        o["attempts"] = attempts;
        o["next_attempt_in_s"] = state == ModelState.Waiting && !attempting && next is { } due
            ? Math.Max(0, Math.Round((due - DateTime.UtcNow).TotalSeconds, 1))
            : null;
        o["last_error"] = lastError;
        o["since"] = new DateTimeOffset(since, TimeSpan.Zero).ToString("O");
        o["refused"] = refused;
        o["formed"] = cluster is not null;
        if (cluster is not null)
        {
            o["node_states"] = new JsonArray(cluster.Nodes.Select(n => (JsonNode?)new JsonObject
            {
                ["address"] = n.Address,
                ["state"] = n.State,
                ["bytes_held"] = n.BytesHeld,
                ["capacity"] = n.Capacity,
            }).ToArray());
        }
        return o;
    }

    private static bool Think(ModelHost m, ServerSettings settings) => m.Defaults.Think ?? settings.Think;

    /// <summary>A model that thinks by default gets room to think: 4096 unless it or the server says otherwise.</summary>
    private static int MaxTokens(ModelHost m, ServerSettings settings) =>
        m.Defaults.MaxTokens ?? (m.Defaults.Think == true && !settings.Think && settings.DefaultMaxTokens < 4096 ? 4096 : settings.DefaultMaxTokens);

    public static IEnumerable<string> CapabilityNames(Capability c)
    {
        if (c.HasFlag(Capability.Decisions))
        {
            yield return "decisions";
        }
        if (c.HasFlag(Capability.Embeddings))
        {
            yield return "embeddings";
        }
        if (c.HasFlag(Capability.Chat))
        {
            yield return "chat.completions";
            yield return "responses";
        }
        if (c.HasFlag(Capability.Classification))
        {
            yield return "classification";
        }
        if (c.HasFlag(Capability.Transcription))
        {
            yield return "transcription";
        }
        if (c.HasFlag(Capability.ImageGeneration)) yield return "images.generations";
        if (c.HasFlag(Capability.Micromodel)) yield return "micromodel";
        if (c.HasFlag(Capability.Speech))
        {
            yield return "speech";
        }
        if (c.HasFlag(Capability.SpokenReplies))
        {
            yield return "spoken_replies";
        }
        if (c.HasFlag(Capability.Hearing))
        {
            yield return "audio_input";
        }
    }

    // ── routing ──────────────────────────────────────────────────────────

    /// <summary>The model a request names, which must serve the endpoint. An
    /// omitted model is allowed only when exactly one loaded model serves it.
    /// For decisions the TypeSafe <c>model</c> field names the hosted Jev, not
    /// a local id, so an unknown name falls back to the sole decisions model.
    /// A model that is not loaded is loaded first (the request waits for it);
    /// one never loaded yet is only chosen by name, as what it serves is not
    /// known before. The request holds the model until its response ends, so
    /// an unload waits for it and its engines are never freed under it.</summary>
    private static async Task<ModelHost> Route(HttpContext ctx, ModelRegistry models, JsonElement body, Capability need, bool lenientName = false)
    {
        var listed = models.Models;
        var capable = listed.Where(m => m.Capabilities is { } c && c.HasFlag(need)).ToList();
        string? name = body.TryGetProperty("model", out var m) && m.ValueKind == JsonValueKind.String ? m.GetString() : null;
        var chosen = Choose(listed, capable, name, need, lenientName);
        if (ServerStats.Current is { } trace)
        {
            trace.Model = chosen.Id;
        }
        var lease = await models.AcquireAsync(chosen, ctx.RequestAborted);
        ctx.Response.RegisterForDispose(lease);
        return lease.Host.Capabilities.HasFlag(need)
            ? lease.Host
            : throw new ApiException(400, $"model '{chosen.Id}' does not serve {CapabilityNames(need).First()}", code: "model_not_supported", param: "model");
    }

    private static ServedModel Choose(IReadOnlyList<ServedModel> models, List<ServedModel> capable, string? name, Capability need, bool lenientName)
    {
        if (name is not null && models.FirstOrDefault(x => x.Id == name) is { } named)
        {
            return named.Capabilities is not { } c || c.HasFlag(need)
                ? named
                : throw new ApiException(400, $"model '{name}' does not serve {CapabilityNames(need).First()}", code: "model_not_supported", param: "model");
        }
        if ((name is null || lenientName) && capable.Count == 1)
        {
            return capable[0];
        }
        if (name is null)
        {
            throw new ApiException(400, capable.Count == 0
                ? $"no loaded model serves {CapabilityNames(need).First()}"
                : $"several models serve {CapabilityNames(need).First()} — name one ({string.Join(", ", capable.Select(c => c.Id))})",
                param: "model");
        }
        throw new ApiException(404, $"The model '{name}' does not exist", code: "model_not_found", param: "model");
    }

    /// <summary>A line on the server's error stream, timestamped.</summary>
    internal static void Log(string line) => Console.Error.WriteLine($"{DateTime.Now:HH:mm:ss.fff} {line}");

    // AMQL_SERVER_DUMP=<dir>: every request body is written there, to replay a client's request exactly.
    private static readonly string? DumpDir = Environment.GetEnvironmentVariable("AMQL_SERVER_DUMP");
    private static int _dumped;

    private static async Task<JsonDocument> ReadBody(HttpContext ctx)
    {
        if (DumpDir is not null)
        {
            using var copy = new MemoryStream();
            await ctx.Request.Body.CopyToAsync(copy, ctx.RequestAborted);
            Directory.CreateDirectory(DumpDir);
            // A sequence number too: requests arriving in the same millisecond must not share a file.
            string file = Path.Combine(DumpDir,
                $"{DateTime.Now:HHmmss-fff}-{Interlocked.Increment(ref _dumped):D5}-{ctx.Request.Path.Value?.Trim('/').Replace('/', '-')}.json");
            await File.WriteAllBytesAsync(file, copy.ToArray());
            Log($"{ctx.Request.Method} {ctx.Request.Path}: request saved to {file}");
            copy.Position = 0;
            var dumped = await JsonDocument.ParseAsync(copy, cancellationToken: ctx.RequestAborted);
            if (dumped.RootElement.ValueKind != JsonValueKind.Object)
            {
                dumped.Dispose();
                throw new ApiException(400, "the request body must be a JSON object");
            }
            return dumped;
        }
        var doc = await JsonDocument.ParseAsync(ctx.Request.Body, cancellationToken: ctx.RequestAborted);
        if (doc.RootElement.ValueKind != JsonValueKind.Object)
        {
            doc.Dispose();
            throw new ApiException(400, "the request body must be a JSON object");
        }
        return doc;
    }

    private static async Task<T> Locked<T>(ModelHost model, CancellationToken cancel, Func<T> work)
    {
        await model.EnterAsync(cancel);
        try
        {
            return await Task.Run(work, cancel);
        }
        finally
        {
            model.Exit();
        }
    }

    // ── decisions ────────────────────────────────────────────────────────

    /// <summary>One request's answer. Its prompts are written before its turn, so all that waits when the turn
    /// comes is read in shared passes (<see cref="SharedTurns{T}"/>).</summary>
    private static async Task<JsonObject> Decide(ModelHost model, JsonElement request, HttpContext ctx)
    {
        var cancel = ctx.RequestAborted;
        if (model.DecisionTurns is not { } turns)
        {
            return await Locked(model, cancel, () => model.Decisions!.Decide(request));
        }
        var clock = System.Diagnostics.Stopwatch.StartNew();
        var trace = ServerStats.Current;
        var engine = (ISharedDecisionEngine)model.Decisions!;
        var prepared = engine.Prepare(request);
        double prepare = clock.Elapsed.TotalMilliseconds, queue = 0;
        int tokens = prepared.Tokens;
        if (trace is not null) trace.PromptTokens += tokens;
        await prepared.ReadInTurns(GpuEngine.MaxBatch, async part =>
        {
            double queued = clock.Elapsed.TotalMilliseconds;
            part.Reading = () =>
            {
                queue += clock.Elapsed.TotalMilliseconds - queued;
                trace?.ReadStarted(tokens);
            };
            await turns.Run(part, cancel);
            trace?.Cached(part.CachedTokens);
            trace?.Read(part.Tokens - part.CachedTokens);
        });
        double before = clock.Elapsed.TotalMilliseconds;
        var answer = prepared.Answer();
        double scoring = clock.Elapsed.TotalMilliseconds - before;
        string device = engine.OnDevice ? "gpu" : "cpu";
        double cache = prepared.CacheTime.TotalMilliseconds, forward = prepared.ForwardTime.TotalMilliseconds;
        trace?.DecisionTiming(prepare, queue, cache, forward, scoring, device, engine.Independent);
        ctx.Response.Headers["Server-Timing"] = FormattableString.Invariant(
            $"prepare;dur={prepare:F3}, queue;dur={queue:F3}, cache;dur={cache:F3};desc=\"{prepared.CachedTokens} cached tokens\", {device};dur={forward:F3}, answer;dur={scoring:F3}");
        return answer;
    }

    private static async Task<IResult> Decisions(HttpContext ctx, ModelRegistry models, bool envelope)
    {
        JsonDocument doc;
        try
        {
            doc = await ReadBody(ctx);
        }
        catch (Exception e) when (envelope && e is JsonException or ApiException)
        {
            return Results.Json(new JsonObject { ["code"] = 422, ["message"] = e.Message, ["data"] = null }, Json, statusCode: 422);
        }
        using (doc)
        {
            var model = await Route(ctx, models, doc.RootElement, Capability.Decisions, lenientName: true);
            try
            {
                var response = await Decide(model, doc.RootElement, ctx);
                return Results.Json(envelope ? new JsonObject { ["code"] = 0, ["message"] = "ok", ["data"] = response } : response, Json);
            }
            catch (DecisionRequestException e)
            {
                return envelope
                    ? Results.Json(new JsonObject { ["code"] = 422, ["message"] = e.Message, ["data"] = null }, Json, statusCode: 422)
                    : throw new ApiException(422, e.Message);
            }
        }
    }

    // ── embeddings ───────────────────────────────────────────────────────

    private static async Task<IResult> Embeddings(HttpContext ctx, ModelRegistry models)
    {
        using var doc = await ReadBody(ctx);
        var body = doc.RootElement;
        var model = await Route(ctx, models, body, Capability.Embeddings);
        var embedder = model.Embedder!;

        if (!body.TryGetProperty("input", out var input))
        {
            throw new ApiException(400, "'input' is required", param: "input");
        }
        string format = body.TryGetProperty("encoding_format", out var f) && f.ValueKind == JsonValueKind.String ? f.GetString()! : "float";
        if (format is not ("float" or "base64"))
        {
            throw new ApiException(400, "'encoding_format' must be 'float' or 'base64'", param: "encoding_format");
        }
        if (body.TryGetProperty("dimensions", out var dims) && dims.ValueKind == JsonValueKind.Number && dims.GetInt32() != embedder.Dimensions)
        {
            throw new ApiException(400,
                $"this model embeds into {embedder.Dimensions} dimensions and records no Matryoshka truncation", param: "dimensions");
        }

        var timer = System.Diagnostics.Stopwatch.StartNew();
        var inputs = EmbeddingInputs(input, embedder);
        double preparation = timer.Elapsed.TotalMilliseconds;
        int tokens = inputs.Sum(x => x.Length);
        var trace = ServerStats.Current;
        if (trace is not null)
        {
            trace.PromptTokens += tokens;
        }
        var vectors = new List<float[]>(inputs.Count);
        double elapsed = 0;
        void Encode(int[] ids)
        {
            if (vectors.Count == 0) trace?.ReadStarted(tokens);
            long start = System.Diagnostics.Stopwatch.GetTimestamp();
            vectors.Add(embedder.Embed(ids));
            elapsed += System.Diagnostics.Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            if (model.IndependentEmbedding) ModelHost.NoteEmbedding(start);
            trace?.Read(ids.Length);
        }
        if (model.IndependentEmbedding)
        {
            // Admit each input separately. A large array must not monopolise
            // the encoder or bypass generation pacing.
            foreach (int[] ids in inputs)
            {
                await model.EnterAsync(ctx.RequestAborted);
                try
                {
                    await ModelHost.PaceEmbedding(ctx.RequestAborted);
                    await Task.Run(() => Encode(ids), ctx.RequestAborted);
                }
                finally { model.Exit(); }
            }
        }
        else
        {
            await Locked(model, ctx.RequestAborted, () =>
            {
                foreach (int[] ids in inputs) Encode(ids);
                return true;
            });
        }
        double queue = timer.Elapsed.TotalMilliseconds - preparation - elapsed;
        ctx.Response.Headers["Server-Timing"] = FormattableString.Invariant(
            $"prepare;dur={preparation:F3}, queue;dur={queue:F3}, embed;dur={elapsed:F3}");

        var data = new JsonArray();
        for (int i = 0; i < vectors.Count; i++)
        {
            JsonNode embedding = format == "base64"
                ? JsonValue.Create(Convert.ToBase64String(System.Runtime.InteropServices.MemoryMarshal.AsBytes(vectors[i].AsSpan())))
                : new JsonArray(vectors[i].Select(v => (JsonNode?)v).ToArray());
            data.Add(new JsonObject { ["object"] = "embedding", ["index"] = i, ["embedding"] = embedding });
        }
        return Results.Json(new JsonObject
        {
            ["object"] = "list",
            ["data"] = data,
            ["model"] = model.Id,
            ["usage"] = new JsonObject { ["prompt_tokens"] = tokens, ["total_tokens"] = tokens },
        }, Json);
    }

    /// <summary>OpenAI's four input shapes: a string, an array of strings, an
    /// array of token ids, an array of token-id arrays.</summary>
    private static List<int[]> EmbeddingInputs(JsonElement input, Embedder embedder)
    {
        int[] Text(JsonElement s)
        {
            string text = s.GetString()!;
            if (text.Length == 0)
            {
                throw new ApiException(400, "'input' cannot contain an empty string", param: "input");
            }
            return embedder.Encode(text);
        }
        int[] Ids(JsonElement a)
        {
            var ids = a.EnumerateArray().Select(e => e.ValueKind == JsonValueKind.Number ? e.GetInt32()
                : throw new ApiException(400, "token arrays must hold integers", param: "input")).ToArray();
            if (ids.Length == 0)
            {
                throw new ApiException(400, "'input' cannot contain an empty token array", param: "input");
            }
            return ids;
        }

        switch (input.ValueKind)
        {
            case JsonValueKind.String:
                return new List<int[]> { Text(input) };
            case JsonValueKind.Array when input.GetArrayLength() == 0:
                throw new ApiException(400, "'input' cannot be empty", param: "input");
            case JsonValueKind.Array:
            {
                var first = input[0];
                return first.ValueKind switch
                {
                    JsonValueKind.Number => new List<int[]> { Ids(input) },
                    JsonValueKind.String => input.EnumerateArray().Select(e => e.ValueKind == JsonValueKind.String ? Text(e)
                        : throw new ApiException(400, "'input' mixes strings and other values", param: "input")).ToList(),
                    JsonValueKind.Array => input.EnumerateArray().Select(Ids).ToList(),
                    _ => throw new ApiException(400, "'input' must be a string, an array of strings, or token arrays", param: "input"),
                };
            }
            default:
                throw new ApiException(400, "'input' must be a string, an array of strings, or token arrays", param: "input");
        }
    }

    // ── classify ─────────────────────────────────────────────────────────

    private static async Task<IResult> Classify(HttpContext ctx, ModelRegistry models)
    {
        using var doc = await ReadBody(ctx);
        var body = doc.RootElement;
        var model = await Route(ctx, models, body, Capability.Classification);

        if (!body.TryGetProperty("input", out var input))
        {
            throw new ApiException(400, "'input' is required", param: "input");
        }
        string format = body.TryGetProperty("format", out var f) && f.ValueKind == JsonValueKind.String ? f.GetString()! : "json";

        bool isBatch = input.ValueKind == JsonValueKind.Array &&
                       input.GetArrayLength() > 0 && input[0].ValueKind == JsonValueKind.Object;
        var inputs = isBatch
            ? input.EnumerateArray().Select(ParseClassificationInput).ToList()
            : new List<ClassificationInput> { ParseClassificationInput(input) };

        var results = await Locked(model, ctx.RequestAborted, () => inputs.Select(model.Classifier!.Classify).ToList());

        if (format == "labels")
        {
            return Results.Json(results.Select(r => (JsonNode?)JsonValue.Create(model.Classifier!.LabelLine(r))!).ToArray(), Json);
        }
        if (format == "csv")
        {
            var sb = new StringBuilder();
            sb.AppendLine(string.Join(",", model.Classifier!.Labels));
            foreach (var r in results)
            {
                sb.AppendLine(string.Join(",", r["scores"]!.AsObject().Select(kv => kv.Value!.GetValue<double>().ToString("R"))));
            }
            return Results.Text(sb.ToString(), "text/csv");
        }
        if (format == "jsonl")
        {
            var sb = new StringBuilder();
            foreach (var r in results)
            {
                sb.AppendLine(r.ToJsonString(Json));
            }
            return Results.Text(sb.ToString(), "application/x-jsonlines");
        }
        // Default: json — a single object for one input, an array for many.
        if (results.Count == 1)
        {
            return Results.Json(results[0], Json);
        }
        return Results.Json(results, Json);
    }

    private static ClassificationInput ParseClassificationInput(JsonElement e)
    {
        if (e.ValueKind == JsonValueKind.String)
        {
            return ClassificationInput.Single(e.GetString()!);
        }
        if (e.ValueKind != JsonValueKind.Object)
        {
            throw new ApiException(400, "'input' must be a string, an object with premise/hypothesis, or an array of them", param: "input");
        }
        if (e.TryGetProperty("premise", out var p) && p.ValueKind == JsonValueKind.String &&
            e.TryGetProperty("hypothesis", out var h) && h.ValueKind == JsonValueKind.String)
        {
            return ClassificationInput.Pair(p.GetString()!, h.GetString()!);
        }
        if (e.TryGetProperty("text", out var t) && t.ValueKind == JsonValueKind.String)
        {
            return ClassificationInput.Single(t.GetString()!);
        }
        throw new ApiException(400, "an input object needs 'text' or both 'premise' and 'hypothesis'", param: "input");
    }

    // ── chat completions ─────────────────────────────────────────────────

    private static async Task ChatCompletions(HttpContext ctx, ModelRegistry models, ServerSettings settings)
    {
        using var doc = await ReadBody(ctx);
        var body = doc.RootElement;
        var model = await Route(ctx, models, body, Capability.Chat);
        using var seat = models.ReplyPeers?.Sit(ctx.Request.Headers);
        RefuseUnsupported(body, "functions", "audio", "prediction");
        if (body.TryGetProperty("n", out var n) && n.ValueKind == JsonValueKind.Number && n.GetInt32() != 1)
        {
            throw new ApiException(400, "only n=1 is supported", param: "n");
        }
        var format = OutputFormat(body.TryGetProperty("response_format", out var rf) ? rf : default, chat: true);
        if (!body.TryGetProperty("messages", out var msgs) || msgs.ValueKind != JsonValueKind.Array || msgs.GetArrayLength() == 0)
        {
            throw new ApiException(400, "'messages' must be a non-empty array", param: "messages");
        }
        var messages = msgs.EnumerateArray().Select((m, i) => ChatMessageFrom(m, $"messages[{i}]")).ToList();
        int maxTokens = IntField(body, "max_completion_tokens") ?? IntField(body, "max_tokens") ?? MaxTokens(model, settings);
        bool ahead = ReadsAhead(body, maxTokens, format);   // ServerApp.Prepared.cs

        // logprobs: accepts both { "logprobs": true } and { "logprobs": true, "top_logprobs": K }.
        int? logprobsTopK = null;
        if (body.TryGetProperty("logprobs", out var lp))
        {
            if (lp.ValueKind is JsonValueKind.True)
            {
                logprobsTopK = body.TryGetProperty("top_logprobs", out var tlp) &&
                               tlp.ValueKind == JsonValueKind.Number
                    ? Math.Clamp(tlp.GetInt32(), 1, 20)
                    : 5;
            }
            else if (lp.ValueKind == JsonValueKind.Number)
            {
                logprobsTopK = Math.Clamp(lp.GetInt32(), 1, 20);
            }
        }

        var tools = ChatTools(body, model);
        var turn = Turn(model, body, settings, messages, tools, ahead ? 1 : maxTokens, ChatEffort(body), format, ctx.Request.Headers["X-Session-Affinity"].ToString(), KvSession.Of(ctx.Request.Headers),
            SelfUrl(ctx));
        if (turn.Route is { } routed)
        {
            ctx.Response.Headers["X-Amql-Entail-Route"] = routed;
        }
        using var adapterUse = turn.Adapters;   // the adapters it named (RequestAdapters.cs), held until it ends
        if (turn.Adapters is { } heldAdapters)
        {
            ctx.Response.Headers["X-Amql-Adapters"] = heldAdapters.Header();
        }
        using var dynamicUse = turn.Dynamic;   // the version it runs is freed once no request runs it
        if (ahead)
        {
            await PreparedChat(ctx, model, body, turn);
            return;
        }
        var (done, opened) = await HandedOver(ctx, models, model, body, turn, seat);
        if (done)
        {
            return;
        }

        string id = opened?.Id ?? "chatcmpl-" + Guid.NewGuid().ToString("N");
        long created = opened?.Created ?? DateTimeOffset.UtcNow.ToUnixTimeSeconds();
        bool stream = body.TryGetProperty("stream", out var s) && s.ValueKind == JsonValueKind.True;
        var callIds = new List<string>();
        string CallId(int index)
        {
            while (callIds.Count <= index)
            {
                callIds.Add("call_" + Guid.NewGuid().ToString("N")[..24]);
            }
            return callIds[index];
        }

        if (!stream)
        {
            // A reply that may be escalated is read with top-1 logprobs, which is where its mean
            // entropy comes from; the client sees them only if it asked.
            var escalation = Escalation.Parse(body);
            var (result, reply) = await Locked(model, ctx.RequestAborted, () => Run(model, turn, null, ctx.RequestAborted, logprobsTopK ?? (escalation is null ? null : 1)));
            var first = result;
            (string? From, string Because)? escalated = null;
            if (escalation is { } esc && reply.ToolCalls.Count == 0 && turn.Effort != esc.To && esc.Reason(result) is { } because)
            {
                // Again, at the effort the request named, from the same messages and tools.
                var higher = Turn(model, body, settings, messages, tools, maxTokens, esc.To, format, ctx.Request.Headers["X-Session-Affinity"].ToString(), KvSession.Of(ctx.Request.Headers),
                    SelfUrl(ctx));
                using var higherUse = higher.Adapters;
                if (higher.Adapters is { } higherAdapters)
                {
                    ctx.Response.Headers["X-Amql-Adapters"] = higherAdapters.Header();
                }
                (result, reply) = await Locked(model, ctx.RequestAborted, () => Run(model, higher, null, ctx.RequestAborted, logprobsTopK));
                escalated = (turn.Effort, because);
            }
            var message = new JsonObject
            {
                ["role"] = "assistant",
                ["content"] = reply.Content.Length == 0 && reply.ToolCalls.Count > 0 ? null : reply.Content,
                ["refusal"] = null,
            };
            if (reply.Thought && reply.Reasoning.Length > 0)
            {
                message["reasoning_content"] = reply.Reasoning;
            }
            if (reply.ToolCalls.Count > 0)
            {
                message["tool_calls"] = new JsonArray(reply.ToolCalls.Select((c, i) => (JsonNode?)ToolCallJson(c, CallId(i), null)).ToArray());
            }
            var completion = new JsonObject
            {
                ["id"] = id,
                ["object"] = "chat.completion",
                ["created"] = created,
                ["model"] = model.Id,
                ["system_fingerprint"] = model.Fingerprint,
                ["choices"] = new JsonArray(new JsonObject
                {
                    ["index"] = 0,
                    ["message"] = message,
                    ["logprobs"] = ChatLogprobsJson(result, model.Generator!.Tokenizer,
                        body.TryGetProperty("return_tokens_as_token_ids", out var ids) && ids.ValueKind == JsonValueKind.True),
                    ["finish_reason"] = FinishReason(result, reply),
                }),
                ["usage"] = ChatUsage(Metered(first, result, escalated), turn.Dynamic),
            };
            if (turn.Dynamic?.ResponseNote() is { } dynamicNote)
            {
                completion["dynamic_adapter"] = dynamicNote;   // the dynamic adapter that served it (an extension)
            }
            if (escalated is { } es)
            {
                var note = Escalation.Note(es.From, escalation!, es.Because);
                if (completion["amql"] is JsonObject metrics)
                {
                    metrics["escalated"] = note["escalated"];
                }
                else
                {
                    completion["amql"] = note;   // an extension: the reply was generated again at a higher effort
                }
            }
            UsageHeaders(ctx.Response.Headers, Metered(first, result, escalated), turn.Dynamic);
            await ctx.Response.WriteAsJsonAsync(completion, Json);
            return;
        }

        bool includeUsage = body.TryGetProperty("stream_options", out var so) && so.ValueKind == JsonValueKind.Object &&
                            so.TryGetProperty("include_usage", out var iu) && iu.ValueKind == JsonValueKind.True;
        JsonObject Chunk(JsonObject delta, string? finish) => new()
        {
            ["id"] = id,
            ["object"] = "chat.completion.chunk",
            ["created"] = created,
            ["model"] = model.Id,
            ["system_fingerprint"] = model.Fingerprint,   // read fresh per chunk: a mid-reply change shows here
            ["choices"] = new JsonArray(new JsonObject
            {
                ["index"] = 0, ["delta"] = delta, ["logprobs"] = null, ["finish_reason"] = finish,
            }),
        };
        await StreamSse(ctx, model, write =>
        {
            if (opened is null)
            {
                write(null, Chunk(new JsonObject { ["role"] = "assistant", ["content"] = "" }, null));
            }
            void Event(ReplyEvent e)
            {
                switch (e)
                {
                    case ReplyEvent.Reasoning r:
                        write(null, Chunk(new JsonObject { ["reasoning_content"] = r.Delta }, null));
                        break;
                    case ReplyEvent.Content c:
                        write(null, Chunk(new JsonObject { ["content"] = c.Delta }, null));
                        break;
                    case ReplyEvent.ToolCall t:
                        write(null, Chunk(new JsonObject
                        {
                            ["tool_calls"] = new JsonArray(ToolCallJson(t.Call, CallId(t.Index), t.Index)),
                        }, null));
                        break;
                }
            }
            // A reply that may be escalated streams as it comes; when a signal fires at its end,
            // the reply at the higher effort streams after it, in the same choice, behind a marker
            // chunk. A client that knows the extension takes what follows the marker as the
            // replacement of what came before it; one that does not sees the first reply and then
            // its correction, as a reader would.
            var escalation = Escalation.Parse(body);
            var (result, reply) = Run(model, turn, Event, ctx.RequestAborted, logprobsTopK ?? (escalation is null ? null : 1));
            var first = result;
            (string? From, string Because)? escalated = null;
            if (escalation is { } esc && reply.ToolCalls.Count == 0 && turn.Effort != esc.To && esc.Reason(result) is { } because)
            {
                escalated = (turn.Effort, because);
                var marker = Chunk(new JsonObject(), null);
                marker["amql"] = Escalation.Note(turn.Effort, esc, because);
                write(null, marker);
                if (esc.Say.Length > 0)
                {
                    // The correction's opening line, as content: a reader of the stream sees the
                    // reply turn back and reason again.
                    write(null, Chunk(new JsonObject { ["content"] = esc.Say }, null));
                }
                var higher = Turn(model, body, settings, messages, tools, maxTokens, esc.To, format, ctx.Request.Headers["X-Session-Affinity"].ToString(), KvSession.Of(ctx.Request.Headers),
                    SelfUrl(ctx));
                using var higherUse = higher.Adapters;
                if (higher.Adapters is { } higherAdapters)
                {
                    ctx.Response.Headers["X-Amql-Adapters"] = higherAdapters.Header();
                }
                (result, reply) = Run(model, higher, Event, ctx.RequestAborted, logprobsTopK);
            }
            var last = Chunk(new JsonObject(), FinishReason(result, reply));
            if (escalated is { } es)
            {
                last["amql"] = Escalation.Note(es.From, escalation!, es.Because);
            }
            write(null, last);
            if (includeUsage)
            {
                var usage = Chunk(new JsonObject(), null);
                usage["choices"] = new JsonArray();
                // Both replies' tokens, and only when there were two: a reply that stood is counted once.
                usage["usage"] = ChatUsage(Metered(first, result, escalated), turn.Dynamic);
                if (turn.Dynamic?.ResponseNote() is { } note)
                {
                    usage["dynamic_adapter"] = note;
                }
                if (escalated is { } es2)
                {
                    usage["amql"] = Escalation.Note(es2.From, escalation!, es2.Because);
                }
                write(null, usage);
            }
            return true;
        });
    }

    private static JsonObject ToolCallJson(ParsedToolCall call, string callId, int? index)
    {
        var o = new JsonObject();
        if (index is { } i)
        {
            o["index"] = i;
        }
        o["id"] = callId;
        o["type"] = "function";
        o["function"] = new JsonObject { ["name"] = call.Name, ["arguments"] = call.Arguments };
        return o;
    }

    private static string FinishReason(GenerationResult result, ReplyParser reply) =>
        reply.ToolCalls.Count > 0 ? "tool_calls" : result.FinishReason;

    /// <summary>The result to meter: the reply's own, or both replies' tokens when the second
    /// replaced the first at a higher effort (<see cref="Escalation"/>). A reply that stood is
    /// never counted twice.</summary>
    internal static GenerationResult Metered(GenerationResult first, GenerationResult result, (string? From, string Because)? escalated) =>
        escalated is null ? result : result with
        {
            PromptTokens = first.PromptTokens + result.PromptTokens,
            CompletionTokens = first.CompletionTokens + result.CompletionTokens,
            CachedTokens = first.CachedTokens + result.CachedTokens,
        };

    private static JsonObject InputDetails(GenerationResult r, DynamicTurn? dynamic)
    {
        var details = new JsonObject { ["cached_tokens"] = r.CachedTokens };
        if (dynamic is { Adapted: true })
        {
            details["dynamic_saved_tokens"] = dynamic.SavedTokens;   // what the baked tools' schemas would have added
        }
        return details;
    }

    private static JsonObject ChatUsage(GenerationResult r, DynamicTurn? dynamic)
    {
        var details = InputDetails(r, dynamic);
        return WithVote(new()
        {
            ["prompt_tokens"] = r.PromptTokens,
            ["completion_tokens"] = r.CompletionTokens,
            ["total_tokens"] = r.PromptTokens + r.CompletionTokens,
            ["prompt_tokens_details"] = details,
            ["amql"] = InferenceMetrics(r, dynamic),
        }, r);
    }

    /// <summary>Usage with the vote's report, an extension, when one was asked for (see <see cref="AnswerVote"/>).</summary>
    private static JsonObject WithVote(JsonObject usage, GenerationResult r)
    {
        if (r.Vote is { } vote)
        {
            usage["vote"] = vote.ToJson();
        }
        return usage;
    }

    /// <summary>A chat request's tools, as the template renders them: each
    /// <c>{"type":"function","function":{…}}</c> exactly as the client sent it.</summary>
    private static List<JsonElement>? ChatTools(JsonElement body, ModelHost model)
    {
        if (!body.TryGetProperty("tools", out var tools) || tools.ValueKind == JsonValueKind.Null)
        {
            return null;
        }
        if (tools.ValueKind != JsonValueKind.Array)
        {
            throw new ApiException(400, "'tools' must be an array", param: "tools");
        }
        var list = new List<JsonElement>();
        int i = 0;
        foreach (var t in tools.EnumerateArray())
        {
            if (t.ValueKind != JsonValueKind.Object || !t.TryGetProperty("type", out var type) || type.GetString() != "function"
                || !t.TryGetProperty("function", out var f) || f.ValueKind != JsonValueKind.Object
                || !f.TryGetProperty("name", out var name) || name.ValueKind != JsonValueKind.String)
            {
                throw new ApiException(400, $"tools[{i}] must be {{\"type\":\"function\",\"function\":{{\"name\":…}}}}", param: $"tools[{i}]");
            }
            list.Add(t.Clone());
            i++;
        }
        return list.Count == 0 ? null : list;
    }

    // ── responses ────────────────────────────────────────────────────────

    private static async Task Responses(HttpContext ctx, ModelRegistry models, ServerSettings settings, ResponseStore store)
    {
        using var doc = await ReadBody(ctx);
        var body = doc.RootElement;
        var model = await Route(ctx, models, body, Capability.Chat);
        using var seat = models.ReplyPeers?.Sit(ctx.Request.Headers);
        RefuseUnsupported(body, "conversation", "prompt");
        var format = OutputFormat(body.TryGetProperty("text", out var textOpt) && textOpt.ValueKind == JsonValueKind.Object &&
            textOpt.TryGetProperty("format", out var fmt) ? fmt : default, chat: false);

        // An earlier response's conversation continues, without its instructions.
        var messages = new List<ChatMessage>();
        string? previous = body.TryGetProperty("previous_response_id", out var prev) && prev.ValueKind == JsonValueKind.String ? prev.GetString() : null;
        if (previous is not null)
        {
            messages.AddRange(store.Get(previous)
                ?? throw new ApiException(404, $"Previous response with id '{previous}' not found.", code: "previous_response_not_found",
                    param: "previous_response_id"));
        }
        if (!body.TryGetProperty("input", out var input))
        {
            throw new ApiException(400, "'input' is required", param: "input");
        }
        messages.AddRange(ResponseInput(input));
        string? instructions = body.TryGetProperty("instructions", out var ins) && ins.ValueKind == JsonValueKind.String ? ins.GetString() : null;
        var history = messages.Where(m => m.Role != "system").ToList();
        var systems = messages.Where(m => m.Role == "system").Select(m => m.Content).ToList();
        if (instructions is not null)
        {
            systems.Insert(0, instructions);
        }
        var conversation = systems.Count == 0 ? history
            : history.Prepend(new ChatMessage("system", string.Join("\n\n", systems))).ToList();

        int maxTokens = IntField(body, "max_output_tokens") ?? MaxTokens(model, settings);
        bool ahead = ReadsAhead(body, maxTokens, format);   // ServerApp.Prepared.cs
        var tools = ResponseTools(body);
        string? effort = body.TryGetProperty("reasoning", out var reasoningOpt) && reasoningOpt.ValueKind == JsonValueKind.Object
            && reasoningOpt.TryGetProperty("effort", out var eff) && eff.ValueKind == JsonValueKind.String ? eff.GetString() : null;
        var turn = Turn(model, body, settings, conversation, tools, ahead ? 1 : maxTokens, effort, format, ctx.Request.Headers["X-Session-Affinity"].ToString(), KvSession.Of(ctx.Request.Headers),
            SelfUrl(ctx));
        if (turn.Route is { } routed)
        {
            ctx.Response.Headers["X-Amql-Entail-Route"] = routed;
        }
        using var adapterUse = turn.Adapters;   // the adapters it named (RequestAdapters.cs), held until it ends
        if (turn.Adapters is { } heldAdapters)
        {
            ctx.Response.Headers["X-Amql-Adapters"] = heldAdapters.Header();
        }
        using var dynamicUse = turn.Dynamic;   // the version it runs is freed once no request runs it
        if (ahead)
        {
            await PreparedResponse(ctx, model, body, turn);
            return;
        }
        bool keep = !(body.TryGetProperty("store", out var st) && st.ValueKind == JsonValueKind.False);
        // Not one that goes on from a response kept here, which a peer does not know. What a peer writes is kept here too.
        var (done, opened) = previous is not null ? default : await HandedOver(ctx, models, model, body, turn, seat, !keep ? null : r =>
                store.Put(r.GetProperty("id").GetString()!, [.. history, .. ResponseInput(r.GetProperty("output"))]));
        if (done)
        {
            return;
        }

        string id = opened?.Id ?? "resp_" + Guid.NewGuid().ToString("N");
        long created = opened?.Created ?? DateTimeOffset.UtcNow.ToUnixTimeSeconds();
        bool stream = body.TryGetProperty("stream", out var s) && s.ValueKind == JsonValueKind.True;
        var output = new ResponseOutput();

        JsonObject Response(string status, GenerationResult? result) => new()
        {
            ["id"] = id,
            ["object"] = "response",
            ["created_at"] = created,
            ["status"] = status,
            ["model"] = model.Id,
            ["system_fingerprint"] = model.Fingerprint,
            ["output"] = result is null ? new JsonArray() : output.Items(),
            ["incomplete_details"] = status == "incomplete" ? new JsonObject { ["reason"] = "max_output_tokens" } : null,
            ["instructions"] = instructions,
            ["max_output_tokens"] = IntField(body, "max_output_tokens"),
            ["previous_response_id"] = previous,
            ["temperature"] = turn.Params.Temperature,
            ["top_p"] = turn.Params.TopP,
            ["parallel_tool_calls"] = turn.Parallel,
            ["tool_choice"] = body.TryGetProperty("tool_choice", out var tc) ? JsonNode.Parse(tc.GetRawText()) : "auto",
            ["tools"] = body.TryGetProperty("tools", out var tl) && tl.ValueKind == JsonValueKind.Array ? JsonNode.Parse(tl.GetRawText()) : new JsonArray(),
            ["store"] = keep,
            ["error"] = null,
            ["usage"] = result is null ? null : WithVote(new JsonObject
            {
                ["input_tokens"] = result.PromptTokens,
                ["output_tokens"] = result.CompletionTokens,
                ["total_tokens"] = result.PromptTokens + result.CompletionTokens,
                ["input_tokens_details"] = InputDetails(result, turn.Dynamic),
                ["amql"] = InferenceMetrics(result, turn.Dynamic),
            }, result),
        };
        string StatusOf(GenerationResult r, ReplyParser reply) =>
            reply.ToolCalls.Count == 0 && r.FinishReason == "length" ? "incomplete" : "completed";
        void Remember(ReplyParser reply)
        {
            if (keep)
            {
                store.Put(id, history.Append(new ChatMessage("assistant", reply.Content)
                {
                    Reasoning = reply.Thought ? reply.Reasoning : null,
                    ToolCalls = reply.ToolCalls.Select(c => new ChatToolCall(c.Name, JsonDocument.Parse(c.Arguments).RootElement.Clone())).ToList(),
                }).ToList());
            }
        }

        if (!stream)
        {
            // Escalation as for chat completions: an unreliable reply is generated again at the
            // effort the request names, and the response is the second reply's with a note of why.
            var escalation = Escalation.Parse(body);
            var (result, reply) = await Locked(model, ctx.RequestAborted, () => Run(model, turn, null, ctx.RequestAborted, escalation is null ? null : 1));
            var first = result;
            (string? From, string Because)? escalated = null;
            if (escalation is { } esc && reply.ToolCalls.Count == 0 && turn.Effort != esc.To && esc.Reason(result) is { } because)
            {
                var higher = Turn(model, body, settings, conversation, tools, maxTokens, esc.To, format, ctx.Request.Headers["X-Session-Affinity"].ToString(), KvSession.Of(ctx.Request.Headers),
                    SelfUrl(ctx));
                using var higherUse = higher.Adapters;
                if (higher.Adapters is { } higherAdapters)
                {
                    ctx.Response.Headers["X-Amql-Adapters"] = higherAdapters.Header();
                }
                (result, reply) = await Locked(model, ctx.RequestAborted, () => Run(model, higher, null, ctx.RequestAborted, null));
                escalated = (turn.Effort, because);
            }
            output.Complete(reply, StatusOf(result, reply));
            Remember(reply);
            var metered = Metered(first, result, escalated);
            UsageHeaders(ctx.Response.Headers, metered, turn.Dynamic);
            var response = Response(StatusOf(result, reply), metered);
            if (escalated is { } es)
            {
                if (response["amql"] is JsonObject metrics)
                {
                    metrics["escalated"] = Escalation.Note(es.From, escalation!, es.Because)["escalated"];
                }
                else
                {
                    response["amql"] = Escalation.Note(es.From, escalation!, es.Because);
                }
            }
            await ctx.Response.WriteAsJsonAsync(response, Json);
            return;
        }

        int sequence = opened?.Events ?? 0;
        await StreamSse(ctx, model, write =>
        {
            void Event(string type, JsonObject fields)
            {
                fields["type"] = type;
                fields["sequence_number"] = sequence++;
                fields["system_fingerprint"] = model.Fingerprint;   // every chunk, read fresh: a mid-reply change shows here
                write(type, fields);
            }
            if (sequence < 1)
            {
                Event("response.created", new JsonObject { ["response"] = Response("in_progress", null) });
            }
            if (sequence < 2)
            {
                Event("response.in_progress", new JsonObject { ["response"] = Response("in_progress", null) });
            }
            var escalation = Escalation.Parse(body);
            var (result, reply) = Run(model, turn, e => output.Stream(e, Event), ctx.RequestAborted, escalation is null ? null : 1);
            var first = result;
            (string? From, string Because)? escalated = null;
            if (escalation is { } esc && reply.ToolCalls.Count == 0 && turn.Effort != esc.To && esc.Reason(result) is { } because)
            {
                // The first reply's items close as they would have; a marker event follows; the
                // correction is streamed as new items, and the completed response holds them alone.
                output.Finish(reply, StatusOf(result, reply), Event);
                escalated = (turn.Effort, because);
                Event("response.escalated", Escalation.Note(turn.Effort, esc, because));
                output = new ResponseOutput();
                if (esc.Say.Length > 0)
                {
                    output.Stream(new ReplyEvent.Content(esc.Say), Event);
                }
                var higher = Turn(model, body, settings, conversation, tools, maxTokens, esc.To, format, ctx.Request.Headers["X-Session-Affinity"].ToString(), KvSession.Of(ctx.Request.Headers),
                    SelfUrl(ctx));
                using var higherUse = higher.Adapters;
                if (higher.Adapters is { } higherAdapters)
                {
                    ctx.Response.Headers["X-Amql-Adapters"] = higherAdapters.Header();
                }
                (result, reply) = Run(model, higher, e => output.Stream(e, Event), ctx.RequestAborted, null);
            }
            string status = StatusOf(result, reply);
            output.Finish(reply, status, Event);
            Remember(reply);
            string type = status == "incomplete" ? "response.incomplete" : "response.completed";
            var done = new JsonObject { ["response"] = Response(status, Metered(first, result, escalated)) };
            if (escalated is { } es)
            {
                done["amql"] = Escalation.Note(es.From, escalation!, es.Because);
            }
            Event(type, done);
            return false;
        });
    }

    /// <summary>The Responses API's input: a string, or items — messages,
    /// <c>function_call</c>, <c>function_call_output</c> and <c>reasoning</c>
    /// — folded into chat turns: calls join the assistant turn before them,
    /// reasoning the assistant turn after it.</summary>
    private static List<ChatMessage> ResponseInput(JsonElement input)
    {
        if (input.ValueKind == JsonValueKind.String)
        {
            return new List<ChatMessage> { new("user", input.GetString()!) };
        }
        if (input.ValueKind != JsonValueKind.Array)
        {
            throw new ApiException(400, "'input' must be a string or an array of items", param: "input");
        }
        var messages = new List<ChatMessage>();
        string? reasoning = null;
        int i = 0;
        foreach (var item in input.EnumerateArray())
        {
            string where = $"input[{i++}]";
            string type = item.TryGetProperty("type", out var t) && t.ValueKind == JsonValueKind.String ? t.GetString()! : "message";
            switch (type)
            {
                case "message":
                {
                    var m = ChatMessageFrom(item, where);
                    if (m.Role == "assistant" && reasoning is not null)
                    {
                        m = m with { Reasoning = reasoning };
                        reasoning = null;
                    }
                    messages.Add(m);
                    break;
                }
                case "function_call":
                {
                    string name = item.TryGetProperty("name", out var nm) && nm.ValueKind == JsonValueKind.String ? nm.GetString()!
                        : throw new ApiException(400, $"{where}: a function_call needs a 'name'", param: where);
                    var call = new ChatToolCall(name, Arguments(item.TryGetProperty("arguments", out var a) ? a : default, where))
                    {
                        Id = item.TryGetProperty("call_id", out var cid) && cid.ValueKind == JsonValueKind.String ? cid.GetString() : null,
                    };
                    if (messages.Count > 0 && messages[^1].Role == "assistant")
                    {
                        var last = messages[^1];
                        messages[^1] = last with { ToolCalls = (last.ToolCalls ?? Array.Empty<ChatToolCall>()).Append(call).ToList() };
                    }
                    else
                    {
                        messages.Add(new ChatMessage("assistant", "") { ToolCalls = new[] { call }, Reasoning = reasoning });
                        reasoning = null;
                    }
                    break;
                }
                case "function_call_output":
                {
                    var o = item.TryGetProperty("output", out var ov) ? ov : default;
                    var output = o.ValueKind switch
                    {
                        JsonValueKind.String => new List<ChatPart> { new(o.GetString()!) },
                        JsonValueKind.Array => Parts(o, where),
                        _ => throw new ApiException(400, $"{where}: 'output' must be a string or parts", param: where),
                    };
                    messages.Add(new ChatMessage("tool", string.Concat(output.Select(p => p.Text)))
                    {
                        Parts = output.All(p => p.Text is not null) ? null : output,
                        CallId = item.TryGetProperty("call_id", out var answers) && answers.ValueKind == JsonValueKind.String ? answers.GetString() : null,
                    });
                    break;
                }
                case "reasoning":
                {
                    var sb = new StringBuilder();
                    foreach (string field in new[] { "content", "summary" })
                    {
                        if (sb.Length == 0 && item.TryGetProperty(field, out var parts) && parts.ValueKind == JsonValueKind.Array)
                        {
                            foreach (var part in parts.EnumerateArray())
                            {
                                if (part.TryGetProperty("text", out var tx) && tx.ValueKind == JsonValueKind.String)
                                {
                                    sb.Append(tx.GetString());
                                }
                            }
                        }
                    }
                    reasoning = sb.ToString();
                    break;
                }
                default:
                    throw new ApiException(400, $"input item type '{type}' is not supported (message, function_call, function_call_output, reasoning)", param: where);
            }
        }
        return messages;
    }

    /// <summary>The Responses API's function tools, in the chat form the
    /// template renders.</summary>
    private static List<JsonElement>? ResponseTools(JsonElement body)
    {
        if (!body.TryGetProperty("tools", out var tools) || tools.ValueKind == JsonValueKind.Null)
        {
            return null;
        }
        if (tools.ValueKind != JsonValueKind.Array)
        {
            throw new ApiException(400, "'tools' must be an array", param: "tools");
        }
        var list = new List<JsonElement>();
        int i = 0;
        foreach (var t in tools.EnumerateArray())
        {
            string type = t.TryGetProperty("type", out var ty) && ty.ValueKind == JsonValueKind.String ? ty.GetString()! : "";
            if (type != "function")
            {
                throw new ApiException(400, $"tools[{i}]: tool type '{type}' is not supported (function only)", param: $"tools[{i}]");
            }
            if (!t.TryGetProperty("name", out var name) || name.ValueKind != JsonValueKind.String)
            {
                throw new ApiException(400, $"tools[{i}] needs a 'name'", param: $"tools[{i}]");
            }
            var function = new JsonObject { ["name"] = name.GetString() };
            if (t.TryGetProperty("description", out var d) && d.ValueKind == JsonValueKind.String)
            {
                function["description"] = d.GetString();
            }
            if (t.TryGetProperty("parameters", out var p) && p.ValueKind == JsonValueKind.Object)
            {
                function["parameters"] = JsonNode.Parse(p.GetRawText());
            }
            list.Add(JsonDocument.Parse(new JsonObject { ["type"] = "function", ["function"] = function }.ToJsonString(Json)).RootElement.Clone());
            i++;
        }
        return list.Count == 0 ? null : list;
    }

    /// <summary>The output items of one response as they are generated —
    /// reasoning, then the message, then each call — and the stream events
    /// that open, fill and close them.</summary>
    private sealed class ResponseOutput
    {
        private readonly List<JsonObject> _items = new();
        private readonly StringBuilder _reasoning = new();
        private readonly StringBuilder _text = new();
        private int _reasoningAt = -1, _messageAt = -1;
        private bool _reasoningOpen, _messageOpen;

        public JsonArray Items() => new(_items.Select(i => (JsonNode?)i.DeepClone()).ToArray());

        private static JsonObject Reasoning(string id, string text, string status) => new()
        {
            ["type"] = "reasoning", ["id"] = id, ["status"] = status, ["summary"] = new JsonArray(),
            ["content"] = new JsonArray(new JsonObject { ["type"] = "reasoning_text", ["text"] = text }),
        };

        private static JsonObject Message(string id, string text, string status) => new()
        {
            ["type"] = "message", ["id"] = id, ["status"] = status, ["role"] = "assistant",
            ["content"] = new JsonArray(new JsonObject { ["type"] = "output_text", ["text"] = text, ["annotations"] = new JsonArray() }),
        };

        private static JsonObject Call(ParsedToolCall c, string status) => new()
        {
            ["type"] = "function_call", ["id"] = "fc_" + Guid.NewGuid().ToString("N"), ["status"] = status,
            ["call_id"] = "call_" + Guid.NewGuid().ToString("N")[..24], ["name"] = c.Name, ["arguments"] = c.Arguments,
        };

        private static string Id(string prefix) => prefix + Guid.NewGuid().ToString("N");

        /// <summary>The whole output at once, for a response that is not streamed.</summary>
        public void Complete(ReplyParser reply, string status)
        {
            if (reply.Thought && reply.Reasoning.Length > 0)
            {
                _items.Add(Reasoning(Id("rs_"), reply.Reasoning, "completed"));
            }
            if (reply.Content.Length > 0 || reply.ToolCalls.Count == 0)
            {
                _items.Add(Message(Id("msg_"), reply.Content, status == "incomplete" ? "incomplete" : "completed"));
            }
            foreach (var c in reply.ToolCalls)
            {
                _items.Add(Call(c, "completed"));
            }
        }

        public void Stream(ReplyEvent e, Action<string, JsonObject> emit)
        {
            switch (e)
            {
                case ReplyEvent.Reasoning r:
                    if (!_reasoningOpen)
                    {
                        _reasoningOpen = true;
                        _reasoningAt = _items.Count;
                        _items.Add(Reasoning(Id("rs_"), "", "in_progress"));
                        emit("response.output_item.added", new JsonObject { ["output_index"] = _reasoningAt, ["item"] = _items[_reasoningAt].DeepClone() });
                        emit("response.content_part.added", Part(_reasoningAt, new JsonObject { ["type"] = "reasoning_text", ["text"] = "" }));
                    }
                    _reasoning.Append(r.Delta);
                    emit("response.reasoning_text.delta", Delta(_reasoningAt, r.Delta));
                    break;
                case ReplyEvent.Content c:
                    CloseReasoning(emit);
                    if (!_messageOpen)
                    {
                        OpenMessage(emit);
                    }
                    _text.Append(c.Delta);
                    emit("response.output_text.delta", Delta(_messageAt, c.Delta));
                    break;
                case ReplyEvent.ToolCall t:
                    CloseReasoning(emit);
                    CloseMessage(emit, "completed");
                    var call = Call(t.Call, "in_progress");
                    int at = _items.Count;
                    _items.Add(call);
                    var added = call.DeepClone().AsObject();
                    added["arguments"] = "";
                    emit("response.output_item.added", new JsonObject { ["output_index"] = at, ["item"] = added });
                    emit("response.function_call_arguments.delta", new JsonObject
                    {
                        ["item_id"] = call["id"]!.GetValue<string>(), ["output_index"] = at, ["delta"] = t.Call.Arguments,
                    });
                    emit("response.function_call_arguments.done", new JsonObject
                    {
                        ["item_id"] = call["id"]!.GetValue<string>(), ["output_index"] = at, ["name"] = t.Call.Name, ["arguments"] = t.Call.Arguments,
                    });
                    call["status"] = "completed";
                    emit("response.output_item.done", new JsonObject { ["output_index"] = at, ["item"] = call.DeepClone() });
                    break;
            }
        }

        /// <summary>Closes what is still open; a reply that said nothing still gets its (empty) message.</summary>
        public void Finish(ReplyParser reply, string status, Action<string, JsonObject> emit)
        {
            CloseReasoning(emit);
            if (_messageAt < 0 && reply.ToolCalls.Count == 0)
            {
                OpenMessage(emit);
            }
            CloseMessage(emit, status == "incomplete" ? "incomplete" : "completed");
        }

        private void OpenMessage(Action<string, JsonObject> emit)
        {
            _messageOpen = true;
            _messageAt = _items.Count;
            _items.Add(Message(Id("msg_"), "", "in_progress"));
            emit("response.output_item.added", new JsonObject { ["output_index"] = _messageAt, ["item"] = _items[_messageAt].DeepClone() });
            emit("response.content_part.added", Part(_messageAt, new JsonObject { ["type"] = "output_text", ["text"] = "", ["annotations"] = new JsonArray() }));
        }

        private void CloseReasoning(Action<string, JsonObject> emit)
        {
            if (!_reasoningOpen)
            {
                return;
            }
            _reasoningOpen = false;
            string text = _reasoning.ToString();
            var done = Part(_reasoningAt, null);
            done["text"] = text;
            emit("response.reasoning_text.done", done);
            emit("response.content_part.done", Part(_reasoningAt, new JsonObject { ["type"] = "reasoning_text", ["text"] = text }));
            _items[_reasoningAt] = Reasoning(_items[_reasoningAt]["id"]!.GetValue<string>(), text, "completed");
            emit("response.output_item.done", new JsonObject { ["output_index"] = _reasoningAt, ["item"] = _items[_reasoningAt].DeepClone() });
        }

        private void CloseMessage(Action<string, JsonObject> emit, string status)
        {
            if (!_messageOpen)
            {
                return;
            }
            _messageOpen = false;
            string text = _text.ToString();
            var done = Part(_messageAt, null);
            done["text"] = text;
            emit("response.output_text.done", done);
            emit("response.content_part.done", Part(_messageAt, new JsonObject { ["type"] = "output_text", ["text"] = text, ["annotations"] = new JsonArray() }));
            _items[_messageAt] = Message(_items[_messageAt]["id"]!.GetValue<string>(), text, status);
            emit("response.output_item.done", new JsonObject { ["output_index"] = _messageAt, ["item"] = _items[_messageAt].DeepClone() });
        }

        private JsonObject Part(int at, JsonObject? part)
        {
            var o = new JsonObject { ["item_id"] = _items[at]["id"]!.GetValue<string>(), ["output_index"] = at, ["content_index"] = 0 };
            if (part is not null)
            {
                o["part"] = part;
            }
            return o;
        }

        private JsonObject Delta(int at, string delta)
        {
            var o = Part(at, null);
            o["delta"] = delta;
            return o;
        }
    }

    // ── shared generation plumbing ───────────────────────────────────────

    /// <summary>One turn to generate: the prompt, how to sample it, and how to
    /// read the reply.</summary>
    private sealed record ChatTurn(int[] Prompt, GenerationParams Params, IReadOnlyList<JsonElement>? Tools, bool Parallel,
        LineDecoration? Decoration = null, IReadOnlySet<string>? Stale = null, StallVerdict? Stall = null, CheckRelation? Check = null,
        DynamicTurn? Dynamic = null, string? Route = null, RequestAdapters? Adapters = null, string? Effort = null);

    /// <summary>The stall rule's streak (<c>--stall-rule K</c>): once K calls in a row have brought
    /// nothing new, the tools they used are withheld; at 2K, calls close. 0 (the default) is off.</summary>
    internal static int StallCalls;

    /// <summary>The check-before-finish relations (<c>--check-before-finish</c>) for requests that do not
    /// give their own <c>check_before_finish</c>. Empty (the default) is off.</summary>
    internal static List<CheckRelation> CheckRelations = new();

    /// <summary>A reply regenerated by one of the agent rules gets at least this many tokens, or the
    /// rule lets it stand: a call cut off by the limit would come back as text.</summary>
    private const int RedoFloor = 128;

    /// <summary>Set (<c>--refuse-repeated-calls</c>) to generate a reply again when it makes a call that has already
    /// returned the same result twice with nothing new tried in between. For a very small model; off by default.</summary>
    internal static bool RefuseStaleCalls;

    /// <summary>Set true (<c>--hide-line-marks</c>) to show the model tool results without the line
    /// decoration they came with (line numbers, hashes). Off by default: an edit tool may take the
    /// marks back as anchors, and a model that was not shown them invents them.</summary>
    internal static bool PlainToolResults = false;

    /// <summary>Set (<c>--copy-prior</c>) to blend the request's own text, as an n-gram pack, into a tool
    /// call's value while it is one unbroken word: a small model garbles a path or an anchor that is in
    /// view (Kaja-Ink asked for src/Recur-Ink.cs with RecurrenceRule.cs listed). Code and prose, which
    /// have spaces, are left to the model, so an edit is not pulled back to the line it replaces.</summary>
    internal static bool CopyPrior;

    /// <summary>Set (<c>--seen-values tool:argument,…</c>) to hold those tool arguments to values seen in the
    /// conversation for every request that does not say otherwise with <c>"seen_values"</c> (see <see cref="SeenValues"/>).</summary>
    internal static SeenValueRule? SeenValueDefault;

    /// <summary>The arguments a request holds to values seen in its user messages and tool results (as the
    /// model is shown them), or null.</summary>
    private static SeenArguments? SeenFor(JsonElement body, IReadOnlyList<ChatMessage> messages)
    {
        try
        {
            return SeenValueRule.For(body, SeenValueDefault, messages.Where(m => m.Role is "user" or "tool").Select(m => m.Content));
        }
        catch (ArgumentException e)
        {
            throw new ApiException(400, e.Message, param: "seen_values");
        }
    }

    /// <summary>The prompt as a pack: every context of up to seven tokens, seen once or more, speaks
    /// for how it went on, strongly (λ 0.9, half at a quarter of a sighting), unless the model is
    /// already sure (95%).</summary>
    private static Amql.Inference.NGram.NGramPrior CopyPriorOf(int[] prompt) =>
        new([Amql.Inference.NGram.NGramPack.Build("conversation", [prompt], 8, "", minCount: 1, topK: 4)])
        {
            Lambda = 0.9, HalfCount = 0.25, MinContext = 3, MinTotal = 1, ModelConfident = 0.95, Scope = "code",
        };

    /// <summary>Renders a request into a turn: thinking from
    /// <c>chat_template_kwargs.enable_thinking</c>, then the reasoning effort
    /// (<c>none</c>/<c>minimal</c> turn it off), then the server's default;
    /// tools unless <c>tool_choice</c> is <c>none</c>, with <c>required</c> or a
    /// named function enforced by writing the start of the call for the model.</summary>
    /// <summary>Structured output asked for: the schema to hold the reply to, and the instruction
    /// that tells the model about it.</summary>
    private sealed record JsonFormat(JsonSchemaNode Schema, string Instruction);

    /// <summary>
    /// A request's output format: chat's <c>response_format</c>
    /// (<c>{"type":"json_schema","json_schema":{name, schema}}</c>) or the Responses API's
    /// <c>text.format</c> (<c>{"type":"json_schema", name, schema}</c>), either also
    /// <c>{"type":"json_object"}</c>; null for plain text.
    /// </summary>
    private static JsonFormat? OutputFormat(JsonElement format, bool chat)
    {
        string param = chat ? "response_format" : "text.format";
        if (format.ValueKind != JsonValueKind.Object)
        {
            return null;
        }
        string type = format.TryGetProperty("type", out var t) && t.ValueKind == JsonValueKind.String ? t.GetString()! : "text";
        switch (type)
        {
            case "text":
                return null;
            case "json_object":
                return new JsonFormat(JsonSchemaNode.AnyObject(), "Respond with a single JSON object and nothing else.");
            case "json_schema":
            {
                var holder = chat && format.TryGetProperty("json_schema", out var js) ? js : format;
                if (!holder.TryGetProperty("schema", out var schema) || schema.ValueKind is not (JsonValueKind.Object or JsonValueKind.True))
                {
                    throw new ApiException(400, $"'{param}' needs a JSON schema", param: param);
                }
                try
                {
                    var node = JsonSchemaNode.Compile(schema);
                    string name = holder.TryGetProperty("name", out var nm) && nm.ValueKind == JsonValueKind.String ? $" ({nm.GetString()})" : "";
                    return new JsonFormat(node,
                        $"Respond with a single JSON value{name} that follows this JSON Schema, and nothing else:\n{JsonSerializer.Serialize(schema)}");
                }
                catch (ArgumentException e)
                {
                    throw new ApiException(400, $"'{param}': {e.Message}", param: param);
                }
            }
            default:
                throw new ApiException(400, $"unknown '{param}' type '{type}' (text, json_object, json_schema)", param: param);
        }
    }

    /// <summary>
    /// Where the user's current turn begins: the first of the latest run of user messages that
    /// follows a finished reply (or the start), or -1. A user message that comes after a tool result
    /// is a note inside the turn (a harness's "[System] same action 3 times"), and the user messages
    /// right after the user's own (a harness's retrieved notes and hints) belong to it, so neither
    /// hides the task the user gave.
    /// </summary>
    public static int TurnStart(IReadOnlyList<ChatMessage> messages)
    {
        for (int i = messages.Count - 1; i >= 0; i--)
        {
            if (messages[i].Role != "user")
            {
                continue;
            }
            int before = i - 1;
            while (before >= 0 && messages[before].Role == "user")
            {
                before--;
            }
            if (before < 0 || messages[before].Role != "tool")
            {
                return before + 1;
            }
            i = before + 1;   // a note after a tool result: keep looking further back
        }
        return -1;
    }

    private static ChatTurn Turn(ModelHost model, JsonElement body, ServerSettings settings, List<ChatMessage> messages,
        List<JsonElement>? tools, int maxTokens, string? effort, JsonFormat? format, string? affinity, string? session = null, string? self = null)
    {
        var generator = model.Generator!;
        long preparationStart = System.Diagnostics.Stopwatch.GetTimestamp();
        // What the reply is contrasted against, marked on the request's own messages before anything moves them.
        ContrastRequest? contrast;
        try
        {
            contrast = ContrastPrompt.Parse(body, ContrastPrompt.Defaults);
            if (contrast is not null)
            {
                messages = ContrastPrompt.Mark(messages, ContrastPrompt.Select(messages, contrast.Messages));
            }
        }
        catch (ArgumentException e)
        {
            throw new ApiException(400, $"'context_contrast': {e.Message}", param: "context_contrast");
        }
        bool thinking = Think(model, settings);
        if (effort is not null)
        {
            thinking = effort is not ("none" or "minimal");
        }
        if (body.TryGetProperty("chat_template_kwargs", out var kw) && kw.ValueKind == JsonValueKind.Object &&
            kw.TryGetProperty("enable_thinking", out var et) && et.ValueKind is JsonValueKind.True or JsonValueKind.False)
        {
            thinking = et.ValueKind == JsonValueKind.True;
        }
        thinking &= generator.Thinks;
        var variables = new Dictionary<string, JsonElement>(StringComparer.Ordinal);
        if (effort is not null && body.TryGetProperty("reasoning_effort", out var asked) && asked.ValueKind == JsonValueKind.String)
        {
            variables["reasoning_effort"] = asked;
        }
        if (kw.ValueKind == JsonValueKind.Object)
        {
            foreach (var v in kw.EnumerateObject().Where(v => v.Name is not ("enable_thinking" or "thinking_budget")))
            {
                variables[v.Name] = v.Value;
            }
        }

        string? forced = null;
        if (body.TryGetProperty("tool_choice", out var choice) && choice.ValueKind != JsonValueKind.Null)
        {
            string? named = choice.ValueKind == JsonValueKind.Object
                ? (choice.TryGetProperty("function", out var cf) && cf.TryGetProperty("name", out var cn) ? cn.GetString()
                    : choice.TryGetProperty("name", out var rn) ? rn.GetString() : null)
                  ?? throw new ApiException(400, "'tool_choice' names no function", param: "tool_choice")
                : null;
            string mode = choice.ValueKind == JsonValueKind.String ? choice.GetString()! : "function";
            switch (mode)
            {
                case "none":
                    tools = null;
                    break;
                case "auto":
                    break;
                case "required" when tools is not null:
                    forced = generator.Calls?.Start(null);
                    break;
                case "function" when tools is not null:
                    if (!tools.Any(t => ToolName(t) == named))
                    {
                        throw new ApiException(400, $"'tool_choice' names '{named}', which is not among the tools", param: "tool_choice");
                    }
                    forced = generator.Calls?.Start(named);
                    break;
                case "required" or "function":
                    throw new ApiException(400, "'tool_choice' asks for a call but the request has no tools", param: "tool_choice");
                default:
                    throw new ApiException(400, $"unknown 'tool_choice' '{mode}' (none, auto, required, or a function)", param: "tool_choice");
            }
        }
        if (tools is not null && !generator.RendersTools)
        {
            throw new ApiException(400, $"model '{model.Id}' has no chat template for tools" +
                (generator.Dialect.CallsRefusal is { } why ? $": {why}" : ""), param: "tools");
        }
        bool parallel = !(body.TryGetProperty("parallel_tool_calls", out var pc) && pc.ValueKind == JsonValueKind.False);

        // Structured output: the reply is the JSON value, so no thinking block, no calls, and
        // the schema in the system turn, where a small model can see what it is asked to write.
        if (format is not null)
        {
            thinking = false;
            tools = null;
            forced = null;
            messages = messages.Count > 0 && messages[0].Role == "system"
                ? messages.Skip(1).Prepend(messages[0] with { Content = messages[0].Content.TrimEnd() + "\n\n" + format.Instruction }).ToList()
                : messages.Prepend(new ChatMessage("system", format.Instruction)).ToList();
        }

        // continue_final_message (vLLM's name): the last assistant message is the start of the reply,
        // which the model carries on from instead of starting a new turn. Its text is not repeated
        // in the reply, and the reply is read (calls, thinking) from the continuation alone.
        string? prefill = null;
        if (body.TryGetProperty("continue_final_message", out var cfm) && cfm.ValueKind == JsonValueKind.True)
        {
            if (messages.Count == 0 || messages[^1].Role != "assistant" || messages[^1].ToolCalls is { Count: > 0 })
            {
                throw new ApiException(400, "'continue_final_message' needs the last message to be an assistant message with text", param: "messages");
            }
            prefill = messages[^1].Content;
            messages = messages.Take(messages.Count - 1).ToList();
        }

        // The line decoration of the tool results (line numbers, hashes), so a value that copies
        // a file as it was shown is written as the file; and, with --hide-line-marks, the model is
        // shown the results without it. Not once a call has named a line by its mark: the harness
        // takes marks back (an edit's anchors), and one the model cannot see it can only guess.
        var decoration = tools is { Count: > 0 } ? LineDecoration.Learn(messages.Where(m => m.Role == "tool").Select(m => m.Content)) : null;
        var stale = tools is { Count: > 0 } && (model.Settings.Flag("refuse_repeated_calls") ?? RefuseStaleCalls) ? RepeatedCalls.Stale(messages) : null;
        // The agent rules, over the user's current turn: a stall (calls that bring nothing new), and a
        // change the turn must check before it ends. Not where the client chose the call itself, nor
        // where a call opens only at the start of a reply (no lead-in could come before it).
        var relations = CheckRelations;
        if (body.TryGetProperty("check_before_finish", out var cbf))
        {
            try
            {
                relations = CheckRelation.FromJson(cbf);
            }
            catch (ArgumentException e)
            {
                throw new ApiException(400, e.Message, param: "check_before_finish");
            }
        }
        StallVerdict? stall = null;
        CheckRelation? check = null;
        if (tools is { Count: > 0 } && forced is null && generator.Calls is { AtStartOnly: false })
        {
            var offered = tools.Select(ToolName).OfType<string>().ToList();
            var current = messages.Skip(Math.Max(TurnStart(messages), 0)).ToList();
            stall = StallRule.Decide(current, offered, model.Settings.Whole("stall_calls") ?? StallCalls);
            check = FinishCheck.Owed(current, relations, offered);
        }
        if (decoration is not null && (model.Settings.Flag("hide_line_marks") ?? PlainToolResults) && !decoration.NamedIn(messages))
        {
            messages = messages.Select(m => m.Role == "tool" ? m with { Content = decoration.Plain(m.Content, out _) } : m).ToList();
        }

        // Dynamic adapters (DynamicAdapterHost): a plain tool request is recorded, and on a prefix with an active
        // version it may run that version with the baked tools' schemas left out of its prompt. Everything but the
        // prompt's render keeps the full tools: the call grammar, the reply's reading and the agent rules.
        int passes = LoopRequest.Read(body, model);   // LoopRequest.cs: a loop adapter's, for this request
        // Adapters the request names ("amql": {"lora", "entail", "keep_defaults"}; RequestAdapters.cs). A LoRA it runs beside
        // the weights takes the place of the dynamic adapter: a sequence runs one.
        var namedAdapters = RequestAdapterChoice.Read(body) is { } adapterChoice ? model.RequestAdapters.Plan(adapterChoice, model.Served) : null;
        if (namedAdapters?.Lora is not null && passes > 1)
        {
            namedAdapters.Dispose();
            throw new ApiException(400, "a LoRA beside the weights does not run with a loop adapter's further passes: name no LoRA, or ask for one pass",
                code: "adapter_unavailable", param: "amql.lora");
        }
        DynamicTurn? dynamic = null;
        try
        {
            if (namedAdapters?.Lora is null && tools is { Count: > 0 } && format is null && forced is null && prefill is null && contrast is null &&
                passes == 1 && AnswerVote.Read(body, settings.Vote) is null && !messages.Any(m => m.Parts?.Any(x => x.Text is null) == true) &&
                model.DynamicAdapters(settings) is { } dynamicHost)
            {
                dynamic = dynamicHost.Plan(messages, tools, thinking, variables, Sampling(body, maxTokens, settings, model.Defaults).Stop.Count, affinity, self,
                    body.TryGetProperty(DynamicAdapterHost.SampleField, out var sample) && sample.ValueKind == JsonValueKind.String ? sample.GetString() : null);
            }
        }
        catch
        {
            namedAdapters?.Dispose();
            throw;
        }
        // A request planned to run a version counts as running it until it ends (ChatTurn.Dynamic is disposed then);
        // one that fails before it is sent releases it here.
        try
        {
            var (renderMessages, renderTools) = dynamic?.Render(messages, tools) ?? (messages, tools);

            int[] prompt;
            IReadOnlyList<PromptImage>? images;
            IReadOnlyList<PromptAudio>? clips;
            bool thinkOpened;
            bool rendersThinking = thinking;
            try
            {
                RefuseAudio(model, messages);
                string rendered = generator.Template.Apply(renderMessages, thinking, renderTools, variables);
                thinkOpened = format is null && generator.Dialect.OpensThinking(rendered);
                // Where there is no switch, the prompt or the model may open a block all the same.
                thinking |= thinkOpened || (format is null && forced is null && !generator.Thinks && generator.Dialect.ThinkOpen is not null);
                var pictures = messages.SelectMany(m => m.Parts ?? []).Where(x => x.Text is null).ToList();
                if (pictures.Any(x => x.Audio is null) && generator.Vision is null)
                {
                    throw new ApiException(400, $"model '{model.Id}' does not read images", param: "messages");
                }
                (prompt, images, clips) = generator.EncodeWithMedia(rendered + prefill, pictures);
                dynamic?.Measured(prompt.Length, () => generator.EncodeWithImages(generator.Template.Apply(messages, rendersThinking, tools, variables), []).Item1.Length);
            }
            catch (Exception e) when (e is ChatTemplateException or ImageException or ArgumentException or Amql.Inference.Audio.AudioException)
            {
                throw new ApiException(400, e.Message, param: "messages");
            }
            // The current task, for the mentioned-parameter rule: the user's latest message and every
            // tool result since (a harness's hint such as "pass overwrite: true" may be a few calls back).
            int lastUser = TurnStart(messages);
            var since = messages.Skip(Math.Max(lastUser, 0)).ToList();
            string recent = string.Join("\n", since.Where(m => m.Role is "user" or "tool").Select(m => m.Content));
            // Self-train routing: the model says, through its router, which Entail program this request needs; only that one
            // runs (none for clarify, all for normal). "entail_route": false in the body turns it off for the request.
            string? route = null;
            IReadOnlySet<string>? entailOnly = null;
            bool namesEntail = namedAdapters?.EntailLive is not null, keepDefaults = namedAdapters?.Choice.KeepDefaults == true;
            if ((!namesEntail || keepDefaults) && lastUser >= 0 && !(body.TryGetProperty("entail_route", out var er) && er.ValueKind == JsonValueKind.False) &&
                model.Router is { } router && model.AdapterNames.Count > 0)
            {
                route = router.Route(generator, messages[lastUser].Content ?? "", CancellationToken.None) ?? "unknown";
                entailOnly = router.AdaptersFor(route == "unknown" ? null : route, model.AdapterNames);
            }
            if (namedAdapters?.EntailLive is { } namedLive)
            {
                // Only those named run; with keep_defaults, those the request runs anyway (all, or the router's) as well.
                entailOnly = !keepDefaults ? namedLive
                    : entailOnly is null ? null
                    : new HashSet<string>(entailOnly.Concat(namedLive), StringComparer.Ordinal);
            }
            var p = Sampling(body, maxTokens, settings, model.Defaults) with
            {
                EntailOnly = entailOnly, EntailExtra = namedAdapters?.EntailExtra,
                Forced = forced, Thinking = thinking, ThinkOpened = thinkOpened, Images = images, Audio = clips, Json = format?.Schema, Tools = tools,
                Recent = string.Join("\n", since.Where(m => m.Role == "user").Select(m => m.Content)),
                RecentResults = string.Join("\n", since.Where(m => m.Role == "tool").Select(m => m.Content)),
                Task = lastUser >= 0 ? messages[lastUser].Content : null,
                CalledSince = since.SelectMany(m => m.ToolCalls ?? []).Select(c => c.Name).ToHashSet(StringComparer.Ordinal),
                NGram = Packs(body, model, settings, recent), Prefill = prefill, Vote = AnswerVote.Read(body, settings.Vote),
                Copy = (model.Settings.Flag("copy_prior") ?? CopyPrior) && tools is { Count: > 0 } ? CopyPriorOf(prompt) : null,
                Memory = settings.Memory.For(body, model),
                Contrast = ContrastPrompt.Plan(contrast, messages, prompt, images is { Count: > 0 },
                    without => generator.Tokenizer.EncodeToIds(generator.Template.Apply(without, rendersThinking, renderTools, variables) + prefill).ToArray()),
                Seen = tools is { Count: > 0 } ? SeenFor(body, messages) : null,
                Lora = namedAdapters?.Lora ?? dynamic?.Lora, Session = session, Passes = passes,
            };
            if (ServerStats.Current is { } trace)
            {
                trace.PreparationMs = Math.Round(System.Diagnostics.Stopwatch.GetElapsedTime(preparationStart).TotalMilliseconds, 3);
            }
            return new ChatTurn(prompt, p, tools, parallel, decoration, stale, stall, check, dynamic, route, namedAdapters, effort);
        }
        catch
        {
            dynamic?.Dispose();
            namedAdapters?.Dispose();
            throw;
        }
    }

    /// <summary>
    /// The n-gram packs a request is blended with: the request's <c>ngram_packs</c> (names, or
    /// <c>[]</c> for none) when it gives them; else the model's own (<c>--config</c>); else every
    /// loaded pack one of whose keywords the current task mentions. <c>ngram_lambda</c> overrides λ.
    /// </summary>
    private static Amql.Inference.NGram.NGramPrior? Packs(JsonElement body, ModelHost model, ServerSettings settings, string recent)
    {
        // The server's packs (--ngram-pack) and the model's container's (ngram/, as they are now);
        // a container pack of the same name wins.
        var available = AvailablePacks(model, settings);
        if (available.Count == 0)
        {
            return null;
        }
        List<Amql.Inference.NGram.NGramPack> chosen;
        if (body.TryGetProperty("ngram_packs", out var named) && named.ValueKind == JsonValueKind.Array)
        {
            chosen = named.EnumerateArray().Select(n => n.GetString() is { } id && available.TryGetValue(id, out var pack)
                ? pack
                : throw new ApiException(400, $"no n-gram pack named '{n}' is loaded for this model ({string.Join(", ", available.Keys)})", param: "ngram_packs")).ToList();
        }
        else if (model.Defaults.NGramPacks is { } own)
        {
            chosen = own.Where(available.ContainsKey).Select(id => available[id]).ToList();
        }
        else
        {
            chosen = available.Values.Where(p => p.Keywords.Any(k => recent.Contains(k, StringComparison.OrdinalIgnoreCase))).ToList();
        }
        if (chosen.Count == 0)
        {
            return null;
        }
        var d = settings.NGramDefaults;
        double lambda = body.TryGetProperty("ngram_lambda", out var l) && l.ValueKind == JsonValueKind.Number ? l.GetDouble() : d.Lambda;
        // ngram_scope: "code" (the default: fenced code and tool-call values), "members" (member
        // names within code), or "all".
        string scope = body.TryGetProperty("ngram_scope", out var sc) && sc.GetString() is { } given ? given : d.Scope;
        if (scope is not ("code" or "members" or "all"))
        {
            throw new ApiException(400, $"'ngram_scope' is code, members or all, not '{scope}'", param: "ngram_scope");
        }
        bool members = scope == "members" || d.MembersOnly is not null;
        var generator = model.Generator!;
        return new Amql.Inference.NGram.NGramPrior(chosen)
        {
            Lambda = lambda, HalfCount = d.HalfCount, MinContext = d.MinContext, ModelConfident = d.ModelConfident, PackConfident = d.PackConfident,
            MembersOnly = members ? generator.TokenPiece : null,
            Scope = scope == "all" ? "all" : "code",
        };
    }

    private static Dictionary<string, Amql.Inference.NGram.NGramPack> AvailablePacks(ModelHost model, ServerSettings settings)
    {
        var all = new Dictionary<string, Amql.Inference.NGram.NGramPack>(settings.NGramPacks, StringComparer.Ordinal);
        foreach (var (name, pack) in model.NGram?.Packs ?? new Dictionary<string, Amql.Inference.NGram.NGramPack>())
        {
            all[name] = pack;
        }
        return all;
    }

    private static string? ToolName(JsonElement tool) =>
        tool.TryGetProperty("function", out var f) && f.TryGetProperty("name", out var n) ? n.GetString() : null;

    /// <summary>Why a reply is generated again, and how: what the log says, the lead-in the reply goes
    /// on from, the tools left open (none: calls close), and the start of a call written for it.</summary>
    private sealed record Redo(string Why, string Lead, IReadOnlyList<JsonElement>? Tools, string? Forced = null, bool AtCall = true);

    /// <summary>The tools left when <paramref name="withheld"/> are taken away.</summary>
    private static List<JsonElement>? Without(IReadOnlyList<JsonElement>? tools, IReadOnlySet<string> withheld) =>
        tools?.Where(t => ToolName(t) is not { } name || !withheld.Contains(name)).ToList();

    /// <summary>A refused repeated call: every tool but its own and those with a stale call of their
    /// own stays open, since an agent loop moves on only through its next call, and one refused re-run
    /// otherwise turns into another (it ran the tests again instead of the terminal command).</summary>
    private static Redo RepeatRedo(ChatTurn turn, string refused)
    {
        var staleTools = (turn.Stale ?? new HashSet<string>()).Select(k => k.Split(' ', 2)[0]).Append(refused).ToHashSet(StringComparer.Ordinal);
        var others = Without(turn.Tools, staleTools);
        bool keepOpen = others is { Count: > 0 };
        return new Redo($"refused a repeated {refused} call (the same result twice already); " +
                        (keepOpen ? $"going on with the other {others!.Count} tools" : "answering without calls"),
            keepOpen
                ? $"That {refused} call has already returned the same result twice, so I will not make it again: its result is above. Next step:"
                : $"That {refused} call has already returned the same result twice, so instead of making it again, here is where things stand:",
            keepOpen ? others : null);
    }

    /// <summary>A call refused by the stall rule: the tools of the streak (and any with a stale call)
    /// are withheld and the others stay open; past twice the streak, or with nothing left, calls close.</summary>
    private static Redo StallRedo(ChatTurn turn, StallVerdict stall, string refused)
    {
        var withheld = stall.Withheld.Concat((turn.Stale ?? new HashSet<string>()).Select(k => k.Split(' ', 2)[0])).ToHashSet(StringComparer.Ordinal);
        var others = stall.CloseCalls ? null : Without(turn.Tools, withheld);
        bool keepOpen = others is { Count: > 0 };
        return new Redo($"stall: {stall.Streak} calls in a row brought nothing new; refused a {refused} call and " +
                        (keepOpen ? $"withheld [{string.Join(", ", withheld.Order(StringComparer.Ordinal))}], going on with the other {others!.Count} tools" : "answering without calls"),
            keepOpen
                ? $"My last {stall.Streak} calls have brought nothing new, so I will not make another {refused} call: I will act on what I have found. Next step:"
                : $"My last {stall.Streak} calls have brought nothing new, so instead of making another, here is where things stand:",
            keepOpen ? others : null);
    }

    /// <summary>A turn that would end with a change unchecked: the reply goes on to a call to a check
    /// tool, written for it, with only the check tools open.</summary>
    private static Redo? CheckRedo(ModelHost model, ChatTurn turn, CheckRelation check, string ending, bool atCall)
    {
        var checks = turn.Tools?.Where(t => ToolName(t) is { } name && FinishCheck.Matches(check.Check, name)).ToList();
        if (checks is not { Count: > 0 } || model.Generator!.Calls is not { } calls)
        {
            return null;
        }
        string? only = checks.Count == 1 ? ToolName(checks[0]) : null;
        return new Redo($"check before finish: {ending} after a change ({check.After}) with no check since; " +
                        $"making a {only ?? check.Check} call first", FinishCheck.Lead, checks, "\n" + calls.Start(only), atCall);
    }

    /// <summary>
    /// The reply again, after a rule refused how it went on: a call that has already returned the same
    /// result twice, a call in a stall, or an end before a change was checked. What it said before the
    /// call (or all it said, for an end) stands, and it goes on from there after a lead-in that says
    /// why, with the tools <paramref name="redo"/> leaves open: an agent goes on to its next step (it
    /// re-read a file it meant to edit: the edit is still there to make). Without them calls are closed
    /// and it answers from the results it has. What was sent of the first reply is not sent again.
    /// </summary>
    private static (GenerationResult Result, ReplyParser Reply) Answer(ModelHost model, ChatTurn turn,
        GenerationResult first, Redo redo, Action<ReplyEvent>? onEvent, CancellationToken cancel)
    {
        var generator = model.Generator!;
        int open = redo.AtCall && generator.Calls is { } calls ? first.Text.IndexOf(calls.Open, StringComparison.Ordinal) : -1;
        string before = (open >= 0 ? first.Text[..open] : first.Text).TrimEnd();
        bool keepOpen = redo.Tools is { Count: > 0 };
        Log($"{model.Id}: {redo.Why}");
        var reply = new ReplyParser(turn.Params.ThinkOpened, keepOpen ? redo.Tools : null, turn.Decoration, generator.Calls);
        reply.Feed(before);   // sent already, or part of the reply that is returned whole
        // Closing calls alone leaves a small model in the middle of writing one (it writes the markup
        // out as text); a lead-in that says why puts it on to the answer, or to its next call. It is
        // part of the reply.
        string lead = (before.Length > 0 && !before.EndsWith("</think>") ? "\n\n" : "") + redo.Lead;
        before += lead;
        foreach (var e in reply.Feed(lead))
        {
            onEvent?.Invoke(e);
        }
        int[] prompt = turn.Prompt.Concat(generator.Tokenizer.EncodeToIds(generator.AsWritten(before))).ToArray();
        var p = turn.Params with
        {
            Tools = keepOpen ? redo.Tools : null, NoCalls = !keepOpen, Thinking = false, ThinkOpened = false, Forced = keepOpen ? redo.Forced : null,
            Prefill = (turn.Params.Prefill ?? "") + before,
            MaxTokens = Math.Max(1, turn.Params.MaxTokens - first.CompletionTokens),
        };
        GenerationResult more;
        using var enough = CancellationTokenSource.CreateLinkedTokenSource(cancel);
        try
        {
            more = generator.Generate(prompt, p, d =>
            {
                foreach (var e in reply.Feed(d))
                {
                    onEvent?.Invoke(e);
                    if (e is ReplyEvent.ToolCall && !turn.Parallel)
                    {
                        enough.Cancel();   // as Run does: one call, and the turn is over
                    }
                }
            }, enough.Token, null);
        }
        catch (ArgumentException e)
        {
            throw new ApiException(400, e.Message, code: "context_length_exceeded");
        }
        foreach (var e in reply.Finish())
        {
            onEvent?.Invoke(e);
        }
        return (more with
        {
            Text = before + more.Text,
            Looped = more.Looped is { } once ? before + once : null,
            PromptTokens = first.PromptTokens,
            CompletionTokens = first.CompletionTokens + more.CompletionTokens,
        }, reply);
    }

    /// <summary>Generates a turn and reads the reply as it comes. Without
    /// parallel calls, generation stops once the first call closes.</summary>
    private static (GenerationResult Result, ReplyParser Reply) Run(ModelHost model, ChatTurn turn,
        Action<ReplyEvent>? onEvent, CancellationToken cancel, int? logprobsTopK)
    {
        var reply = new ReplyParser(turn.Params.ThinkOpened, turn.Tools, turn.Decoration, model.Generator!.Calls);
        using var enough = CancellationTokenSource.CreateLinkedTokenSource(cancel);
        string? refused = null;
        Redo? redo = null;
        bool room = turn.Params.MaxTokens >= 2 * RedoFloor;
        void Read(IReadOnlyList<ReplyEvent> events)
        {
            foreach (var e in events)
            {
                if (refused is not null || (e is ReplyEvent.ToolCall && !turn.Parallel && reply.ToolCalls.Count > 1))
                {
                    continue;
                }
                if (e is ReplyEvent.ToolCall stale && turn.Stale is { Count: > 0 } s && s.Contains(RepeatedCalls.Key(stale.Call.Name, stale.Call.Arguments)))
                {
                    refused = stale.Call.Name;   // nothing more of this reply is sent: it is generated again
                    redo = RepeatRedo(turn, refused);
                    enough.Cancel();
                    continue;
                }
                // The agent rules refuse a reply's first call only: one sent before it cannot be taken back.
                if (e is ReplyEvent.ToolCall { Index: 0 } first && room)
                {
                    if (turn.Stall is { } stall && (stall.CloseCalls || stall.Withheld.Contains(first.Call.Name)))
                    {
                        refused = first.Call.Name;
                        redo = StallRedo(turn, stall, refused);
                    }
                    else if (turn.Check is { Finish: { } finish } check && FinishCheck.Matches(finish, first.Call.Name) &&
                             CheckRedo(model, turn, check, $"a {first.Call.Name} call", atCall: true) is { } checkRedo)
                    {
                        refused = first.Call.Name;
                        redo = checkRedo;
                    }
                    if (refused is not null)
                    {
                        enough.Cancel();
                        continue;
                    }
                }
                onEvent?.Invoke(e);
                if (e is ReplyEvent.ToolCall && !turn.Parallel)
                {
                    enough.Cancel();
                }
            }
        }
        GenerationResult result;
        try
        {
            var trace = ServerStats.Current;
            trace?.GenerateStarted();
            result = model.Generator!.Generate(turn.Prompt, turn.Params, d =>
            {
                trace?.Delta();
                Read(reply.Feed(d));
            }, enough.Token, logprobsTopK);
            trace?.GenerateFinished(result.PromptTokens, result.CompletionTokens, result.FinishReason);
        }
        catch (ArgumentException e)
        {
            throw new ApiException(400, e.Message, code: "context_length_exceeded");
        }
        Read(reply.Finish());
        // A reply that ends the turn, of its own accord, with a change unchecked: it goes on to the check.
        // Not past a client's stop string, a loop or the token limit, nor from inside its thinking.
        if (refused is null && turn.Check is { } owed && reply.ToolCalls.Count == 0 && result.FinishReason == "stop" &&
            result.Looped is null && turn.Params.Stop.Count == 0 && !cancel.IsCancellationRequested &&
            turn.Params.MaxTokens - result.CompletionTokens >= RedoFloor &&
            !(turn.Params.Thinking && reply.Content.Trim().Length == 0) &&
            CheckRedo(model, turn, owed, "the reply ended the turn", atCall: false) is { } endRedo)
        {
            refused = "";
            redo = endRedo;
        }
        if (redo is not null && !cancel.IsCancellationRequested)
        {
            (result, reply) = Answer(model, turn, result, redo, onEvent, cancel);
        }
        // A reply the loop guard stopped said what it had to say in its first round; returned whole,
        // it is returned as that, finished, so a client does not take it for a reply cut short and
        // ask for more. (A streamed reply has been sent as it came.)
        if (result.Looped is { } once && onEvent is null)
        {
            reply = ReplyParser.Parse(once, turn.Params.ThinkOpened, redo is null ? turn.Tools : redo.Tools, turn.Decoration, model.Generator!.Calls);
            result = result with { Text = once, FinishReason = "stop" };
        }
        if (result.FinishReason == "cancelled" && !cancel.IsCancellationRequested)
        {
            result = result with { FinishReason = "stop" };
        }
        if (!turn.Parallel && reply.ToolCalls.Count > 1)
        {
            reply.KeepFirstCall();
        }
        // What was answered, beside the access line: enough to see a promise without a call.
        string tail = reply.Content.Length > 60 ? "…" + reply.Content[^60..] : reply.Content;
        if (reply.Undecorated > 0)
        {
            Log($"{model.Id}: removed the tool results' line decoration /{turn.Decoration!.Pattern}/ from {reply.Undecorated} copied value(s)");
        }
        if (turn.Dynamic is { } dynamicTurn)
        {
            dynamicTurn.Finished(result, reply, redone: redo is not null, cancelled: cancel.IsCancellationRequested);
        }
        Log($"{model.Id}: {result.CompletionTokens} tokens, {result.FinishReason}, " +
            (result.Vote is { } vote ? (vote.Answers > 1 ? $"vote {vote.Agreed}/{vote.Answers}, " : "vote not run, ") : "") +
            $"calls [{string.Join(", ", reply.ToolCalls.Select(c => c.Name))}], says {System.Text.Json.JsonSerializer.Serialize(tail)}");
        return (result, reply);
    }

    /// <summary>
    /// Runs a generation under the model's lock and streams it as server-sent
    /// events. Generation is CPU-bound and synchronous; it pushes events into
    /// a channel that this request drains to the socket, and a client that
    /// disconnects cancels the generation at its next token. The work returns
    /// whether the stream ends with <c>data: [DONE]</c>.
    /// </summary>
    private static async Task StreamSse(HttpContext ctx, ModelHost model, Func<Action<string?, JsonObject>, bool> work)
    {
        var channel = Channel.CreateUnbounded<string>(new UnboundedChannelOptions { SingleReader = true });
        void Write(string? eventName, JsonObject data) =>
            channel.Writer.TryWrite((eventName is null ? "" : $"event: {eventName}\n") + $"data: {data.ToJsonString(Json)}\n\n");

        await model.EnterAsync(ctx.RequestAborted);
        var running = Task.Run(() =>
        {
            try
            {
                if (work(Write))
                {
                    channel.Writer.TryWrite("data: [DONE]\n\n");
                }
                channel.Writer.TryComplete();
            }
            catch (Exception e)
            {
                channel.Writer.TryComplete(e);
            }
            finally
            {
                model.Exit();
            }
        });

        if (!ctx.Response.HasStarted)   // a peer that opened the stream may have failed to write it
        {
            ctx.Response.ContentType = "text/event-stream";
            ctx.Response.Headers.CacheControl = "no-cache";
        }
        try
        {
            await foreach (var chunk in channel.Reader.ReadAllAsync(ctx.RequestAborted))
            {
                await ctx.Response.WriteAsync(chunk, ctx.RequestAborted);
                await ctx.Response.Body.FlushAsync(ctx.RequestAborted);
            }
        }
        catch (Exception e) when (e is not OperationCanceledException)
        {
            // The status line is already sent; report the failure in-band.
            Log($"{ctx.Request.Method} {ctx.Request.Path} -> failed while streaming{Environment.NewLine}{e}");
            var error = new JsonObject { ["error"] = new JsonObject { ["message"] = e.Message, ["type"] = "server_error" } };
            await ctx.Response.WriteAsync($"data: {error.ToJsonString(Json)}\n\n");
        }
        await running;
    }

    private static GenerationParams Sampling(JsonElement body, int maxTokens, ServerSettings settings, ModelDefaults defaults)
    {
        if (maxTokens < 1)
        {
            throw new ApiException(400, "the token limit must be at least 1", param: "max_tokens");
        }
        float temperature = FloatField(body, "temperature") ?? defaults.Temperature ?? settings.Temperature ?? 1f;
        float topP = FloatField(body, "top_p") ?? defaults.TopP ?? settings.TopP ?? 1f;
        int topK = IntField(body, "top_k") ?? defaults.TopK ?? settings.TopK ?? 0;
        if (temperature is < 0 or > 2)
        {
            throw new ApiException(400, "'temperature' must be between 0 and 2", param: "temperature");
        }
        if (topP is <= 0 or > 1)
        {
            throw new ApiException(400, "'top_p' must be in (0, 1]", param: "top_p");
        }
        if (topK < 0)
        {
            throw new ApiException(400, "'top_k' must be 0 (off) or more", param: "top_k");
        }
        int seed = IntField(body, "seed") ?? Random.Shared.Next();
        var stop = new List<string>();
        if (body.TryGetProperty("stop", out var st))
        {
            if (st.ValueKind == JsonValueKind.String)
            {
                stop.Add(st.GetString()!);
            }
            else if (st.ValueKind == JsonValueKind.Array)
            {
                stop.AddRange(st.EnumerateArray().Select(e => e.GetString() ?? throw new ApiException(400, "'stop' must hold strings", param: "stop")));
            }
            if (stop.Count > 4 || stop.Any(x => x.Length == 0))
            {
                throw new ApiException(400, "'stop' takes up to 4 non-empty strings", param: "stop");
            }
        }
        int thinkingBudget = IntField(body, "thinking_budget")
            ?? (body.TryGetProperty("chat_template_kwargs", out var kw) && kw.ValueKind == JsonValueKind.Object ? IntField(kw, "thinking_budget") : null)
            ?? defaults.ThinkingBudget ?? settings.ThinkingBudget;
        if (thinkingBudget < 0)
        {
            throw new ApiException(400, "'thinking_budget' must be 0 (no limit) or more", param: "thinking_budget");
        }
        return new GenerationParams(maxTokens, temperature, topP, seed, stop) { TopK = topK, ThinkingBudget = thinkingBudget };
    }

    /// <summary>A chat message's role and its content flattened to text: a
    /// string, or an array of text parts (<c>text</c>, <c>input_text</c>,
    /// <c>output_text</c>) and images (<c>image_url</c>, <c>input_image</c>, as
    /// <c>data:</c> URLs), which it then keeps in its parts. An assistant turn keeps its
    /// <c>tool_calls</c> and its <c>reasoning_content</c>; a <c>tool</c> turn is a call's
    /// result. Anything else is refused, not dropped.</summary>
    internal static ChatMessage ChatMessageFrom(JsonElement m, string where)
    {
        if (m.ValueKind != JsonValueKind.Object || !m.TryGetProperty("role", out var role) || role.ValueKind != JsonValueKind.String)
        {
            throw new ApiException(400, $"{where} must be an object with a 'role'", param: where);
        }
        string r = role.GetString()! switch
        {
            "developer" => "system",
            "system" or "user" or "assistant" or "tool" => role.GetString()!,
            var other => throw new ApiException(400, $"{where}: role '{other}' is not supported (system, developer, user, assistant, tool)", param: where),
        };
        string text;
        List<ChatPart>? parts = null;
        if (!m.TryGetProperty("content", out var content) || content.ValueKind == JsonValueKind.Null)
        {
            text = "";
        }
        else if (content.ValueKind == JsonValueKind.String)
        {
            text = content.GetString()!;
        }
        else if (content.ValueKind == JsonValueKind.Array)
        {
            parts = Parts(content, where);
            text = string.Concat(parts.Select(p => p.Text));
            if (parts.All(p => p.Text is not null))
            {
                parts = null;
            }
            else if (r is not ("user" or "tool"))
            {
                throw new ApiException(400, $"{where}: only a user's message or a tool's result holds images", param: where);
            }
        }
        else
        {
            throw new ApiException(400, $"{where}.content must be a string or an array of parts", param: where);
        }

        var message = new ChatMessage(r, text) { Parts = parts };
        if (r == "tool")
        {
            message = message with
            {
                CallId = m.TryGetProperty("tool_call_id", out var answers) && answers.ValueKind == JsonValueKind.String ? answers.GetString() : null,
                Name = m.TryGetProperty("name", out var named) && named.ValueKind == JsonValueKind.String ? named.GetString() : null,
            };
        }
        if (r == "assistant")
        {
            foreach (string field in new[] { "reasoning_content", "reasoning" })
            {
                if (m.TryGetProperty(field, out var rc) && rc.ValueKind == JsonValueKind.String)
                {
                    message = message with { Reasoning = rc.GetString() };
                    break;
                }
            }
        }
        if (m.TryGetProperty("tool_calls", out var calls) && calls.ValueKind == JsonValueKind.Array && calls.GetArrayLength() > 0)
        {
            if (r != "assistant")
            {
                throw new ApiException(400, $"{where}: only an assistant message carries tool_calls", param: where);
            }
            var list = new List<ChatToolCall>();
            int i = 0;
            foreach (var call in calls.EnumerateArray())
            {
                string at = $"{where}.tool_calls[{i++}]";
                var f = call.TryGetProperty("function", out var fn) && fn.ValueKind == JsonValueKind.Object ? fn
                    : throw new ApiException(400, $"{at} needs a 'function'", param: at);
                string name = f.TryGetProperty("name", out var nm) && nm.ValueKind == JsonValueKind.String ? nm.GetString()!
                    : throw new ApiException(400, $"{at}.function needs a 'name'", param: at);
                list.Add(new ChatToolCall(name, Arguments(f.TryGetProperty("arguments", out var a) ? a : default, at))
                {
                    Id = call.TryGetProperty("id", out var cid) && cid.ValueKind == JsonValueKind.String ? cid.GetString() : null,
                });
            }
            message = message with { ToolCalls = list };
        }
        return message;
    }

    /// <summary>A call's arguments as a JSON object: the API sends them as a
    /// JSON string, some clients as the object itself.</summary>
    private static JsonElement Arguments(JsonElement arguments, string where)
    {
        switch (arguments.ValueKind)
        {
            case JsonValueKind.Undefined or JsonValueKind.Null:
                return JsonDocument.Parse("{}").RootElement.Clone();
            case JsonValueKind.Object:
                return arguments.Clone();
            case JsonValueKind.String:
                string s = arguments.GetString()!;
                if (s.Trim().Length == 0)
                {
                    return JsonDocument.Parse("{}").RootElement.Clone();
                }
                try
                {
                    using var parsed = JsonDocument.Parse(s);
                    if (parsed.RootElement.ValueKind == JsonValueKind.Object)
                    {
                        return parsed.RootElement.Clone();
                    }
                }
                catch (JsonException)
                {
                }
                throw new ApiException(400, $"{where}: 'arguments' must be a JSON object", param: where);
            default:
                throw new ApiException(400, $"{where}: 'arguments' must be a JSON object", param: where);
        }
    }

    private static List<ChatPart> Parts(JsonElement parts, string where)
    {
        var list = new List<ChatPart>();
        foreach (var part in parts.EnumerateArray())
        {
            if (part.ValueKind == JsonValueKind.String)
            {
                list.Add(new ChatPart(part.GetString()!));
                continue;
            }
            string type = part.TryGetProperty("type", out var t) ? t.GetString() ?? "" : "";
            if (type == "input_audio") { list.Add(InputAudio(part, where)); continue; }
            if (type is "image_url" or "input_image" && part.TryGetProperty("image_url", out var image))
            {
                // {"image_url": {"url", "detail"}} in chat, {"image_url": url, "detail"} in Responses.
                var holder = image.ValueKind == JsonValueKind.Object ? image : part;
                string url = (image.ValueKind == JsonValueKind.Object ? image.TryGetProperty("url", out var u) ? u : default : image) is { ValueKind: JsonValueKind.String } s
                    ? s.GetString()! : "";
                string? detail = holder.TryGetProperty("detail", out var d) && d.ValueKind == JsonValueKind.String ? d.GetString() : null;
                list.Add(new ChatPart(null) { Image = DataUrl(url, where), ImageDetail = Detail(detail, where) });
                continue;
            }
            if (type is not ("text" or "input_text" or "output_text") || !part.TryGetProperty("text", out var text))
            {
                throw new ApiException(400, $"{where}: content part type '{type}' is not supported (text and images)", param: where);
            }
            list.Add(new ChatPart(text.GetString() ?? ""));
        }
        return list;
    }

    /// <summary>An image's bytes from its <c>data:</c> URL. The server fetches nothing on a client's behalf.</summary>
    private static byte[] DataUrl(string url, string where)
    {
        int comma = url.IndexOf(',');
        if (!url.StartsWith("data:", StringComparison.OrdinalIgnoreCase) || comma < 0 || !url[..comma].EndsWith(";base64", StringComparison.OrdinalIgnoreCase))
        {
            throw new ApiException(400, $"{where}: an image is sent as a base64 'data:' URL; the server fetches none", param: where);
        }
        try
        {
            return Convert.FromBase64String(url[(comma + 1)..]);
        }
        catch (FormatException)
        {
            throw new ApiException(400, $"{where}: the image's 'data:' URL is not base64", param: where);
        }
    }

    /// <summary>How finely an image is read: <c>low</c>, <c>high</c> (the least and most tokens the model
    /// reads it at), or <c>auto</c> (null), which leaves it to the model.</summary>
    private static string? Detail(string? detail, string where) => detail switch
    {
        null or "auto" => null,
        "low" or "high" => detail,
        _ => throw new ApiException(400, $"{where}: an image's 'detail' is low, high or auto, not '{detail}'", param: where),
    };

    /// <summary>Where this server answers its own requests: the address and port the request came in on (the
    /// loopback address for a wildcard or loopback one), for the sample requests of a bake from samples.</summary>
    private static string? SelfUrl(HttpContext ctx)
    {
        if (ctx.Connection.LocalPort <= 0 || ctx.Connection.LocalIpAddress is not { } ip)
        {
            return null;
        }
        if (ip.IsIPv4MappedToIPv6)
        {
            ip = ip.MapToIPv4();
        }
        if (System.Net.IPAddress.IsLoopback(ip) || ip.Equals(System.Net.IPAddress.Any) || ip.Equals(System.Net.IPAddress.IPv6Any))
        {
            ip = System.Net.IPAddress.Loopback;
        }
        return new UriBuilder(ctx.Request.Scheme, ip.ToString(), ctx.Connection.LocalPort).Uri.GetLeftPart(UriPartial.Authority);
    }

    /// <summary>Effort for chat completions: <c>reasoning_effort</c>, or <c>reasoning.effort</c>.</summary>
    private static string? ChatEffort(JsonElement body) =>
        body.TryGetProperty("reasoning_effort", out var e) && e.ValueKind == JsonValueKind.String ? e.GetString()
        : body.TryGetProperty("reasoning", out var r) && r.ValueKind == JsonValueKind.Object && r.TryGetProperty("effort", out var re)
          && re.ValueKind == JsonValueKind.String ? re.GetString() : null;

    /// <summary>Builds the OpenAI-format <c>logprobs</c> object from the
    /// generation result's per-token statistics. Returns null (JSON null)
    /// when no logprobs were requested. With <paramref name="asIds"/> (the request's
    /// <c>return_tokens_as_token_ids</c>, as vLLM has it) each <c>token</c> is <c>token_id:N</c>, so a
    /// reply can be compared token by token where the text cannot (a byte-level piece decodes to U+FFFD).</summary>
    private static JsonNode? ChatLogprobsJson(GenerationResult result, HfTokenizer tokenizer, bool asIds = false)
    {
        string? Text(int token) => asIds ? $"token_id:{token}" : tokenizer.TokenInfo(token).DecodedText;
        if (result.Logprobs is not { Count: > 0 })
        {
            return null;
        }
        var content = new JsonArray();
        foreach (var lp in result.Logprobs)
        {
            var topArray = new JsonArray();
            foreach (var tlp in lp.TopLogprobs)
            {
                string? tokenText = Text(tlp.Token);
                var bytesArray = new JsonArray();
                if (tokenText is not null)
                {
                    foreach (byte b in Encoding.UTF8.GetBytes(tokenText))
                        bytesArray.Add(b);
                }
                topArray.Add(new JsonObject
                {
                    ["token"] = tokenText ?? $"<{tlp.Token}>",
                    ["logprob"] = float.IsNegativeInfinity(tlp.Logprob) ? -9999.0f : tlp.Logprob,
                    ["bytes"] = bytesArray,
                });
            }
            // The selected token is always TopLogprobs[0] since it has the
            // highest probability among the sampled distribution.
            var first = lp.TopLogprobs[0];
            string? firstText = Text(first.Token);
            var firstBytes = new JsonArray();
            if (firstText is not null)
            {
                foreach (byte b in Encoding.UTF8.GetBytes(firstText))
                    firstBytes.Add(b);
            }
            content.Add(new JsonObject
            {
                ["token"] = firstText ?? $"<{first.Token}>",
                ["logprob"] = float.IsNegativeInfinity(lp.TokenLogprob) ? -9999.0f : lp.TokenLogprob,
                ["bytes"] = firstBytes,
                ["top_logprobs"] = topArray,
            });
        }
        return new JsonObject { ["content"] = content };
    }

    private static void RefuseUnsupported(JsonElement body, params string[] fields)
    {
        foreach (var f in fields)
        {
            if (body.TryGetProperty(f, out var v) && v.ValueKind is not (JsonValueKind.Null or JsonValueKind.False) &&
                !(v.ValueKind == JsonValueKind.Array && v.GetArrayLength() == 0))
            {
                throw new ApiException(400, $"'{f}' is not supported by this server", param: f);
            }
        }
    }

    private static int? IntField(JsonElement body, string name) =>
        body.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32() : null;

    private static float? FloatField(JsonElement body, string name) =>
        body.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetSingle() : null;

    private static Task WriteError(HttpContext ctx, ApiException e)
    {
        ctx.Response.StatusCode = e.Status;
        if (e.RetryAfterSeconds is { } after)
        {
            ctx.Response.Headers.RetryAfter = after.ToString(System.Globalization.CultureInfo.InvariantCulture);
        }
        return ctx.Response.WriteAsJsonAsync(new JsonObject
        {
            ["error"] = new JsonObject
            {
                ["message"] = e.Message,
                ["type"] = e.Type,
                ["param"] = e.Param,
                ["code"] = e.Code,
            },
        }, Json);
    }
}
