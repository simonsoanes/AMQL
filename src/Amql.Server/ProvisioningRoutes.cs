using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;

namespace Amql.Server;

/// <summary>
/// Backups and provisioning over HTTP (docs/provisioning.md):
/// <list type="bullet">
/// <item><c>POST /amql/backup {"to": "DIR"}</c> starts a backup of the models served now (their settings and files)
/// into DIR, in the background, one at a time; <c>GET /amql/backup</c> reports the last one.</item>
/// <item><c>GET /amql/provision/{path}</c> serves the backup folder given by <c>--provision-serve</c>, so that another
/// server can start with <c>--provision http://this-host:8000/amql/provision --provision-key &lt;this host's API key&gt;</c>.</item>
/// </list>
/// Both are management routes: the API key when one is set, else this machine only.
/// </summary>
internal static class ProvisioningRoutes
{
    private static readonly object Gate = new();
    private static Task? _running;
    private static JsonObject _status = new() { ["state"] = "none" };

    public static void Map(WebApplication app, ModelRegistry registry, ServerSettings settings)
    {
        app.MapPost("/amql/backup", async (HttpContext ctx) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            using var doc = await JsonDocument.ParseAsync(ctx.Request.Body, cancellationToken: ctx.RequestAborted);
            string to = doc.RootElement.TryGetProperty("to", out var t) && t.ValueKind == JsonValueKind.String && t.GetString() is { Length: > 0 } s
                ? Path.GetFullPath(s)
                : throw new ApiException(400, "the body names the backup folder: {\"to\": \"/path/to/folder\"}");
            // A micromodel's live weights reach its container at a tick boundary: write them now, so the copy holds them
            // as of this backup (its immutable versions are copied as they are).
            registry.CheckpointMicromodels();
            var models = registry.Models.Select(m =>
            {
                lock (m.Sync)
                {
                    return (m.Spec, m.Wanted);
                }
            }).ToList();
            lock (Gate)
            {
                if (_running is { IsCompleted: false })
                {
                    throw new ApiException(409, "a backup is already running (GET /amql/backup)", "conflict", "backup_running");
                }
                var started = DateTime.UtcNow;
                _status = new JsonObject { ["state"] = "running", ["to"] = to, ["started"] = started.ToString("O"), ["models"] = models.Count };
                _running = Task.Run(() =>
                {
                    try
                    {
                        var r = Provisioning.Backup(models, settings.BackupArgs, to, line => Console.WriteLine($"{DateTime.Now:HH:mm:ss.fff} {line}"),
                            hold: registry.HoldMicromodel);
                        Set(new JsonObject
                        {
                            ["state"] = "done", ["to"] = to, ["started"] = started.ToString("O"), ["finished"] = DateTime.UtcNow.ToString("O"),
                            ["models"] = r.Models, ["files"] = r.Files, ["copied"] = r.Copied, ["bytes_copied"] = r.BytesCopied, ["manifest"] = r.Manifest,
                        });
                        Console.WriteLine($"{DateTime.Now:HH:mm:ss.fff} backup: {r.Models} models, {r.Files} files, {r.Copied} copied " +
                                          $"({r.BytesCopied >> 20} MiB) into {to}");
                    }
                    catch (Exception e)
                    {
                        Set(new JsonObject { ["state"] = "failed", ["to"] = to, ["started"] = started.ToString("O"), ["error"] = e.Message });
                        Console.Error.WriteLine($"{DateTime.Now:HH:mm:ss.fff} backup into {to} failed: {e.Message}");
                    }
                });
                return Results.Json(_status.DeepClone(), statusCode: 202);
            }
        });

        app.MapGet("/amql/backup", (HttpContext ctx) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            lock (Gate)
            {
                return Results.Json(_status.DeepClone());
            }
        });

        app.MapGet("/amql/provision/{**path}", (HttpContext ctx, string? path) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            if (settings.ProvisionServe is not { } root)
            {
                throw new ApiException(501, "this server serves no backup folder (--provision-serve)", "not_implemented", "provision_not_served");
            }
            path = string.IsNullOrEmpty(path) ? Provisioning.ManifestName : path;
            string full = Path.GetFullPath(Path.Combine(root, path.Replace('/', Path.DirectorySeparatorChar)));
            if (!full.StartsWith(root.TrimEnd(Path.DirectorySeparatorChar) + Path.DirectorySeparatorChar, StringComparison.Ordinal) || !File.Exists(full))
            {
                throw new ApiException(404, $"no file '{path}' in the backup folder", "invalid_request_error", "not_found");
            }
            return Results.File(full, "application/octet-stream", enableRangeProcessing: true,
                                lastModified: new DateTimeOffset(File.GetLastWriteTimeUtc(full)));
        });
    }

    private static void Set(JsonObject status)
    {
        lock (Gate)
        {
            _status = status;
        }
    }
}
