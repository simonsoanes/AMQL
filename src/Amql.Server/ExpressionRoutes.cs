using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Entail.Expressions;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;

namespace Amql.Server;

/// <summary>
/// Checked expressions (docs/server.md, "Checked expressions"): exact integer and Boolean computation for a model that calls the
/// server as a tool. The model writes an expression; the server parses it in a small fixed grammar, types it, and
/// evaluates it or tests it against cases and small whole domains. No model is asked and none need be loaded; nothing
/// is kept between calls. A misshapen request is 400; an expression that is wrong is a 200 that says how, since the
/// model that wrote it is the reader.
/// </summary>
internal static class ExpressionRoutes
{
    private static readonly JsonSerializerOptions Json = new()
    {
        Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,   // "a <= b", not "a \u003C= b"
    };

    public static void Map(WebApplication app)
    {
        app.MapPost("/amql/expressions/evaluate", (Delegate)((HttpContext ctx) => Run(ctx, ExprService.Evaluate)));
        app.MapPost("/amql/expressions/check", (Delegate)((HttpContext ctx) => Run(ctx, ExprService.Check)));
    }

    private static async Task<IResult> Run(HttpContext ctx, Func<JsonElement, ExprLimits?, CancellationToken, JsonObject> operation)
    {
        using var doc = await ManagementRoutes.Body(ctx, required: true);
        try
        {
            return Results.Json(operation(doc!.RootElement, null, ctx.RequestAborted), Json);
        }
        catch (ExprRequestException e)
        {
            throw new ApiException(400, e.Message, code: "invalid_argument", param: e.Param);
        }
    }
}
