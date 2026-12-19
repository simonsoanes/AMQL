using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Amql.Inference.DynamicAdapters;

/// <summary>
/// The label a recorded call is judged by: whether its arguments are a JSON object that its tool's parameter
/// schema allows. It reads the commonly used part of JSON Schema: <c>type</c> (one, or an array of them),
/// <c>properties</c>, <c>required</c>, <c>additionalProperties: false</c> (or a schema the others must meet),
/// <c>enum</c>, <c>const</c>, <c>items</c>, <c>anyOf</c> (any branch), <c>oneOf</c> (exactly one branch),
/// <c>allOf</c>, <c>minimum</c>/<c>maximum</c>, <c>exclusiveMinimum</c>/<c>exclusiveMaximum</c> (as numbers),
/// <c>minLength</c>/<c>maxLength</c> and <c>minItems</c>/<c>maxItems</c>; other keywords are ignored. It is
/// written apart from the server's decode-time grammar on purpose, so a call that grammar let through is
/// judged again by other code. The server records with it and the offline bake checks with it.
/// </summary>
public static class ToolCallCheck
{
    /// <summary>
    /// Why the call's arguments do not meet <paramref name="parametersSchema"/> (a tool's <c>parameters</c>),
    /// or null when they do. With no schema the arguments need only be a JSON object.
    /// </summary>
    public static string? Problem(JsonElement? parametersSchema, string argumentsJson)
    {
        JsonDocument doc;
        try
        {
            doc = JsonDocument.Parse(string.IsNullOrWhiteSpace(argumentsJson) ? "{}" : argumentsJson);
        }
        catch (JsonException e)
        {
            return $"the arguments are not JSON: {e.Message}";
        }
        using (doc)
        {
            var value = doc.RootElement;
            if (value.ValueKind != JsonValueKind.Object)
            {
                return $"the arguments are a JSON {Kind(value)}, not an object";
            }
            return parametersSchema is { } schema && schema.ValueKind is not (JsonValueKind.Undefined or JsonValueKind.Null)
                ? Check(schema, value, "arguments")
                : null;
        }
    }

    /// <summary>
    /// Why a call to <paramref name="toolName"/> with these arguments is not one the tools offer, or null when it
    /// is. The tools are in OpenAI form (<c>{"type":"function","function":{"name","parameters"}}</c>, or a bare
    /// <c>{"name","parameters"}</c>); a tool that is not offered is a problem.
    /// </summary>
    public static string? Problem(JsonArray tools, string toolName, string argumentsJson)
    {
        foreach (var tool in tools)
        {
            if (ScenarioHash.ToolName(tool) != toolName)
            {
                continue;
            }
            var function = tool!["function"] as JsonObject ?? tool as JsonObject;
            if (function?["parameters"] is not { } parameters)
            {
                return Problem(null, argumentsJson);
            }
            using var schema = JsonDocument.Parse(parameters.ToJsonString());
            return Problem(schema.RootElement, argumentsJson);
        }
        return $"'{toolName}' is not one of the tools offered";
    }

    private static string? Check(JsonElement schema, JsonElement value, string at)
    {
        if (schema.ValueKind == JsonValueKind.True)
        {
            return null;
        }
        if (schema.ValueKind == JsonValueKind.False)
        {
            return $"{at}: nothing is allowed here";
        }
        if (schema.ValueKind != JsonValueKind.Object)
        {
            return null;   // not a schema this reads: nothing to hold the value to
        }
        if (schema.TryGetProperty("type", out var type) && !TypeAllows(type, value))
        {
            return $"{at}: a {Kind(value)}, not {Describe(type)}";
        }
        if (schema.TryGetProperty("const", out var constant) && !Same(constant, value))
        {
            return $"{at}: not the constant {constant.GetRawText()}";
        }
        if (schema.TryGetProperty("enum", out var choices) && choices.ValueKind == JsonValueKind.Array &&
            !choices.EnumerateArray().Any(c => Same(c, value)))
        {
            return $"{at}: {Short(value)} is not one of {choices.GetRawText()}";
        }
        if (schema.TryGetProperty("anyOf", out var anyOf) && anyOf.ValueKind == JsonValueKind.Array &&
            !anyOf.EnumerateArray().Any(b => Check(b, value, at) is null))
        {
            return $"{at}: matches none of anyOf's {anyOf.GetArrayLength()} branches";
        }
        if (schema.TryGetProperty("oneOf", out var oneOf) && oneOf.ValueKind == JsonValueKind.Array)
        {
            int matched = oneOf.EnumerateArray().Count(b => Check(b, value, at) is null);
            if (matched != 1)
            {
                return $"{at}: matches {matched} of oneOf's branches, not exactly one";
            }
        }
        if (schema.TryGetProperty("allOf", out var allOf) && allOf.ValueKind == JsonValueKind.Array)
        {
            foreach (var branch in allOf.EnumerateArray())
            {
                if (Check(branch, value, at) is { } why)
                {
                    return why;
                }
            }
        }
        switch (value.ValueKind)
        {
            case JsonValueKind.Object:
                return CheckObject(schema, value, at);
            case JsonValueKind.Array:
                return CheckArray(schema, value, at);
            case JsonValueKind.String:
            {
                int length = CodePoints(value.GetString()!);
                if (Int(schema, "minLength") is { } min && length < min)
                {
                    return $"{at}: {length} characters, fewer than {min}";
                }
                if (Int(schema, "maxLength") is { } max && length > max)
                {
                    return $"{at}: {length} characters, more than {max}";
                }
                return null;
            }
            case JsonValueKind.Number:
            {
                double n = value.GetDouble();
                if (Number(schema, "minimum") is { } min && n < min)
                {
                    return $"{at}: {Short(value)} is below the minimum {min.ToString(CultureInfo.InvariantCulture)}";
                }
                if (Number(schema, "maximum") is { } max && n > max)
                {
                    return $"{at}: {Short(value)} is above the maximum {max.ToString(CultureInfo.InvariantCulture)}";
                }
                if (Number(schema, "exclusiveMinimum") is { } xmin && n <= xmin)
                {
                    return $"{at}: {Short(value)} is not above {xmin.ToString(CultureInfo.InvariantCulture)}";
                }
                if (Number(schema, "exclusiveMaximum") is { } xmax && n >= xmax)
                {
                    return $"{at}: {Short(value)} is not below {xmax.ToString(CultureInfo.InvariantCulture)}";
                }
                return null;
            }
            default:
                return null;
        }
    }

    private static string? CheckObject(JsonElement schema, JsonElement value, string at)
    {
        var properties = schema.TryGetProperty("properties", out var p) && p.ValueKind == JsonValueKind.Object ? p : default;
        if (schema.TryGetProperty("required", out var required) && required.ValueKind == JsonValueKind.Array)
        {
            foreach (var name in required.EnumerateArray())
            {
                if (name.ValueKind == JsonValueKind.String && !value.TryGetProperty(name.GetString()!, out _))
                {
                    return $"{at}: the required '{name.GetString()}' is missing";
                }
            }
        }
        schema.TryGetProperty("additionalProperties", out var additional);
        foreach (var member in value.EnumerateObject())
        {
            string inner = $"{at}.{member.Name}";
            if (properties.ValueKind == JsonValueKind.Object && properties.TryGetProperty(member.Name, out var own))
            {
                if (Check(own, member.Value, inner) is { } why)
                {
                    return why;
                }
            }
            else if (additional.ValueKind == JsonValueKind.False)
            {
                return $"{at}: '{member.Name}' is not a parameter";
            }
            else if (additional.ValueKind == JsonValueKind.Object && Check(additional, member.Value, inner) is { } why)
            {
                return why;
            }
        }
        return null;
    }

    private static string? CheckArray(JsonElement schema, JsonElement value, string at)
    {
        int count = value.GetArrayLength();
        if (Int(schema, "minItems") is { } min && count < min)
        {
            return $"{at}: {count} items, fewer than {min}";
        }
        if (Int(schema, "maxItems") is { } max && count > max)
        {
            return $"{at}: {count} items, more than {max}";
        }
        if (schema.TryGetProperty("items", out var items) && items.ValueKind is JsonValueKind.Object or JsonValueKind.False or JsonValueKind.True)
        {
            int i = 0;
            foreach (var item in value.EnumerateArray())
            {
                if (Check(items, item, $"{at}[{i++}]") is { } why)
                {
                    return why;
                }
            }
        }
        return null;
    }

    private static bool TypeAllows(JsonElement type, JsonElement value) => type.ValueKind switch
    {
        JsonValueKind.String => IsType(type.GetString()!, value),
        JsonValueKind.Array => type.EnumerateArray().Any(t => t.ValueKind == JsonValueKind.String && IsType(t.GetString()!, value)),
        _ => true,
    };

    private static bool IsType(string type, JsonElement value) => type switch
    {
        "object" => value.ValueKind == JsonValueKind.Object,
        "array" => value.ValueKind == JsonValueKind.Array,
        "string" => value.ValueKind == JsonValueKind.String,
        "number" => value.ValueKind == JsonValueKind.Number,
        "integer" => value.ValueKind == JsonValueKind.Number && IsInteger(value),
        "boolean" => value.ValueKind is JsonValueKind.True or JsonValueKind.False,
        "null" => value.ValueKind == JsonValueKind.Null,
        _ => true,   // a type this does not know is not held against the value
    };

    private static bool IsInteger(JsonElement value) =>
        value.TryGetInt64(out _) || (value.TryGetDouble(out double d) && double.IsFinite(d) && Math.Floor(d) == d);

    private static bool Same(JsonElement a, JsonElement b)
    {
        if (a.ValueKind == JsonValueKind.Number && b.ValueKind == JsonValueKind.Number)
        {
            return a.GetDouble() == b.GetDouble();
        }
        return a.ValueKind == b.ValueKind && JsonNode.DeepEquals(JsonNode.Parse(a.GetRawText()), JsonNode.Parse(b.GetRawText()));
    }

    private static int? Int(JsonElement schema, string name) =>
        schema.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.Number && v.TryGetDouble(out double d) ? (int)Math.Min(int.MaxValue, d) : null;

    private static double? Number(JsonElement schema, string name) =>
        schema.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetDouble() : null;

    private static string Kind(JsonElement value) => value.ValueKind switch
    {
        JsonValueKind.Object => "object",
        JsonValueKind.Array => "array",
        JsonValueKind.String => "string",
        JsonValueKind.Number => IsInteger(value) ? "integer" : "number",
        JsonValueKind.True or JsonValueKind.False => "boolean",
        _ => "null",
    };

    private static string Describe(JsonElement type) =>
        type.ValueKind == JsonValueKind.Array ? string.Join(" or ", type.EnumerateArray().Select(t => t.ToString())) : type.ToString();

    private static string Short(JsonElement value)
    {
        string raw = value.GetRawText();
        return raw.Length <= 40 ? raw : raw[..40] + "…";
    }

    // A string's length as JSON Schema counts it: in code points, so a character outside the BMP is one.
    private static int CodePoints(string s) => s.Length - s.Count(char.IsLowSurrogate);
}
