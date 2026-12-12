using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;

namespace Amql.Server;

/// <summary>
/// The self-update API (docs/cluster-update.md). <c>POST /amql/update</c> preps a new build and
/// replaces this server safely (drain → spawn successor → release the port); with a <c>nodes</c>
/// list it coordinates those servers first and itself last. <c>GET /amql/update</c> reports the
/// current or last run. Both need the API key (as every management route); with none set, only a
/// caller on this machine.
/// </summary>
internal static class UpdateRoutes
{
    private static readonly JsonSerializerOptions Json = new()
    {
        Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
    };

    public static void Map(WebApplication app, ModelRegistry registry, ServerSettings settings)
    {
        app.MapGet("/amql/update", () =>
            Results.Json(SelfUpdate.Status() ?? new JsonObject { ["phase"] = "idle", ["build"] = SelfUpdate.Build }, Json));

        app.MapPost("/amql/update", (Delegate)(async (HttpContext ctx) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            using var doc = await ManagementRoutes.Body(ctx, required: false) ?? JsonDocument.Parse("{}");
            var request = UpdateRequest.Parse(doc.RootElement, settings.ApiKey, settings.Peers);
            var status = SelfUpdate.Start(registry, app, request);
            return Results.Json(status, Json, statusCode: 202);
        }));
    }
}
