using System.Text.Json;
using Amql.Inference;

namespace Amql.Server;

/// <summary>
/// A request's <c>"loop"</c> field: how many passes its reply makes of the layers the model's loop adapter covers
/// (docs/loop-adapters.md). A number, <c>true</c> (the adapter's own count), <c>{"adapter": name, "passes": n}</c>, or
/// <c>false</c>, 0 or 1 for the model alone, which is also what a request without the field gets.
/// </summary>
internal static class LoopRequest
{
    public const string Field = "loop";

    public static int Read(JsonElement body, ModelHost model)
    {
        ApiException Bad(string message) => new(400, message, param: Field);
        if (!body.TryGetProperty(Field, out var v) || v.ValueKind is JsonValueKind.Null or JsonValueKind.False)
        {
            return 1;
        }
        int? passes = null;
        string? name = null;
        switch (v.ValueKind)
        {
            case JsonValueKind.True:
                break;
            case JsonValueKind.Number when v.TryGetInt32(out int n):
                passes = n;
                break;
            case JsonValueKind.Object:
                foreach (var part in v.EnumerateObject())
                {
                    if (part.NameEquals("passes") && part.Value.ValueKind == JsonValueKind.Number && part.Value.TryGetInt32(out int count))
                    {
                        passes = count;
                    }
                    else if (part.NameEquals("adapter") && part.Value.ValueKind == JsonValueKind.String)
                    {
                        name = part.Value.GetString();
                    }
                    else
                    {
                        throw Bad($"'loop.{part.Name}' is not understood: 'passes' takes a whole number and 'adapter' a name");
                    }
                }
                break;
            default:
                throw Bad("'loop' must be a number of passes, true, false or an object {\"adapter\", \"passes\"}");
        }
        if (name is null && passes is 0 or 1)
        {
            return 1;
        }
        if (model.Loop is not { } loop)
        {
            throw Bad($"model '{model.Id}' has no loop adapter to run: " + (model.LoopNote ??
                (LoopAdapter.AttachedTo(model.Path).Count > 0 ? $"it is not served in batches on the device engine ({model.Generator?.BatchRefusal})" : "none is attached to its container")));
        }
        if (name is not null && !name.Equals(loop.Name, StringComparison.OrdinalIgnoreCase))
        {
            throw Bad($"model '{model.Id}' has the loop adapter '{loop.Name}', not '{name}'");
        }
        int asked = passes ?? loop.DefaultPasses;
        return asked == 0 ? 1 : LoopAdapter.PassesRefusal(asked) is { } why ? throw Bad(why) : asked;
    }
}
