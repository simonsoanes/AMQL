using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;

namespace Amql.Server;

/// <summary>
/// A prompt run through a container with every operator watched, for Studio's inference visualiser (docs/server.md,
/// "Tracing a prompt"): <c>POST /amql/models/{id}/trace</c>, and <c>/amql/containers/{name}/trace</c> for a container of
/// the model store.
/// <para>The run is a child <c>amql-cli --cpu generate</c>, never the served model: requests go on as they were, no device
/// memory is taken, and stopping it is ending it. It reads the stored container, so the model's adapters are not in it.
/// The answer is the trace as it is made, a JSON object a line (<see cref="Amql.Inference.Tracing.TraceStream"/>: header,
/// node, step, end), with <c>output</c> for the child's own lines and one <c>exit</c> at the end; with
/// <c>"stream": false</c>, one object with them all. The prompt goes in by the standard input and the trace comes out by the
/// standard output: neither is written to this host's disk, logged, or on a command line.</para>
/// <para>One at a time (409 <c>trace_busy</c>), managed as the explore routes are; a caller that goes away ends its run.</para>
/// </summary>
internal static class TraceRoutes
{
    private const double DefaultRamGb = 10;
    private const int MaxSteps = 4096;

    private static readonly SemaphoreSlim One = new(1, 1);

    public static void Map(WebApplication app, ModelRegistry registry, ServerSettings settings)
    {
        app.MapPost("/amql/models/{id}/trace", (HttpContext ctx, string id) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            return RunAsync(ctx, (registry.Find(id) ?? throw ModelRegistry.NotFound(id)).Spec.Path.NotMicromodel(id));
        });
        app.MapPost("/amql/containers/{name}/trace", (HttpContext ctx, string name) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            return RunAsync(ctx, ExploreRoutes.StoreDir(settings, name));
        });
    }

    private static async Task RunAsync(HttpContext ctx, string container)
    {
        using var doc = await ManagementRoutes.Body(ctx, required: true);
        var body = doc!.RootElement;
        string prompt = body.TryGetProperty("prompt", out var p) && p.ValueKind == JsonValueKind.String && p.GetString() is { Length: > 0 } text ? text
            : throw new ApiException(400, "'prompt' is the text to run", param: "prompt");
        double steps = Number(body, "steps", 8);
        if (steps != Math.Floor(steps) || steps is not (-1 or (>= 1 and <= MaxSteps)))
        {
            throw new ApiException(400, $"'steps' is 1 to {MaxSteps}, or -1 to run until an end token", param: "steps");
        }
        double temperature = Number(body, "temperature", 0);
        if (temperature < 0)
        {
            throw new ApiException(400, "'temperature' is 0 or more", param: "temperature");
        }
        double ram = Number(body, "max_ram_gb", DefaultRamGb);
        if (ram < 1)
        {
            throw new ApiException(400, "'max_ram_gb' is 1 or more", param: "max_ram_gb");
        }
        bool stream = !body.TryGetProperty("stream", out _) || ManagementRoutes.Flag(body, "stream");
        string cli = TrainingRoutes.FindCli()
            ?? throw new ApiException(501, "amql-cli was not found beside the server, in AMQL_CLI or on PATH", "not_implemented", "no_cli");

        var start = new ProcessStartInfo(cli)
        {
            RedirectStandardInput = true, RedirectStandardOutput = true, RedirectStandardError = true, UseShellExecute = false, CreateNoWindow = true,
            StandardInputEncoding = new UTF8Encoding(false), StandardOutputEncoding = Encoding.UTF8, StandardErrorEncoding = Encoding.UTF8,
        };
        string Text(double v) => v.ToString(CultureInfo.InvariantCulture);
        foreach (string arg in new[] { "--cpu", "--max-ram", Text(ram), "generate", container, "--prompt-stdin", "--steps", Text(steps),
                     "--temperature", Text(temperature), "--trace-stream", "-" })
        {
            start.ArgumentList.Add(arg);
        }
        foreach (var (field, option) in new[] { ("chat", "--chat"), ("logit_lens", "--logit-lens"), ("attention", "--trace-attention") })
        {
            if (ManagementRoutes.Flag(body, field))
            {
                start.ArgumentList.Add(option);
            }
        }

        if (!One.Wait(0))
        {
            throw new ApiException(409, "another trace is running on this server; one runs at a time", code: "trace_busy");
        }
        try
        {
            // What it may hold, with room left: on a host whose models share this memory, running out ends them too.
            if (HostSampler.Memory().Available is { } free && free < (ram + 2) * (1L << 30))
            {
                throw new ApiException(507, $"a trace may hold {Text(ram)} GiB and this host has {free / (double)(1L << 30):0.0} GiB free; send a smaller 'max_ram_gb'",
                    code: "insufficient_memory");
            }
            await FollowAsync(ctx, start, prompt, stream);
        }
        finally
        {
            One.Release();
        }
    }

    private static async Task FollowAsync(HttpContext ctx, ProcessStartInfo start, string prompt, bool stream)
    {
        var cancel = ctx.RequestAborted;
        using var process = Process.Start(start) ?? throw new ApiException(500, "amql-cli did not start", code: "trace_failed");
        try
        {
            try
            {
                process.PriorityClass = ProcessPriorityClass.BelowNormal;   // requests come first
            }
            catch (Exception e) when (e is InvalidOperationException or System.ComponentModel.Win32Exception)
            {
            }
            // Read from the start: a full pipe would stop the child.
            var errors = Task.Run(async () =>
            {
                string? last = null;
                while (await process.StandardError.ReadLineAsync(cancel) is { } line)
                {
                    last = line.Trim().Length > 0 ? line.Trim() : last;
                }
                return last;
            }, cancel);
            try
            {
                await process.StandardInput.WriteAsync(prompt.AsMemory(), cancel);
                process.StandardInput.Close();
            }
            catch (IOException)
            {
                // It ended before it read the prompt: its own message says why.
            }

            var kept = stream ? null : new JsonArray();
            async Task Send(string line)
            {
                if (kept is not null)
                {
                    kept.Add(JsonNode.Parse(line));
                    return;
                }
                await ctx.Response.WriteAsync(line + "\n", cancel);
                await ctx.Response.Body.FlushAsync(cancel);
            }
            if (stream)
            {
                ctx.Response.ContentType = "application/x-ndjson";
                ctx.Response.Headers.CacheControl = "no-store";
                await ctx.Response.StartAsync(cancel);
            }
            while (await process.StandardOutput.ReadLineAsync(cancel) is { } line)
            {
                if (line.StartsWith("{\"kind\":\"", StringComparison.Ordinal))
                {
                    await Send(line);
                }
                else if (line.Trim().Length > 0)
                {
                    await Send(new JsonObject { ["kind"] = "output", ["text"] = line }.ToJsonString());
                }
            }
            string? error = await errors;
            await process.WaitForExitAsync(cancel);
            var exit = new JsonObject { ["kind"] = "exit", ["code"] = process.ExitCode, ["error"] = process.ExitCode == 0 ? null : error ?? "amql-cli said nothing" };
            await Send(exit.ToJsonString());
            if (kept is not null)
            {
                await ctx.Response.WriteAsJsonAsync(new JsonObject { ["object"] = "trace", ["records"] = kept }, cancel);
            }
        }
        catch (OperationCanceledException) when (cancel.IsCancellationRequested)
        {
            // The caller went away or stopped it.
        }
        finally
        {
            if (!process.HasExited)
            {
                try
                {
                    process.Kill(entireProcessTree: true);
                    process.WaitForExit(5000);
                }
                catch (Exception e) when (e is InvalidOperationException or System.ComponentModel.Win32Exception)
                {
                }
            }
        }
    }

    private static double Number(JsonElement body, string name, double otherwise) =>
        !body.TryGetProperty(name, out var v) || v.ValueKind == JsonValueKind.Null ? otherwise
        : v.ValueKind == JsonValueKind.Number ? v.GetDouble()
        : throw new ApiException(400, $"'{name}' is a number", param: name);
}
