using System.Text.Json;
using System.Text.Json.Nodes;

namespace Amql.Entail.Expressions;

/// <summary>A request that is not shaped as the operation needs (as opposed to an expression that is wrong).</summary>
public sealed class ExprRequestException(string message, string? param = null) : Exception(message)
{
    public string? Param { get; } = param;
}

/// <summary>
/// The two operations on checked expressions, JSON in and JSON out, for a route, a tool call or a command line alike.
/// A request that is misshapen throws <see cref="ExprRequestException"/>; an expression that cannot be read, typed or
/// evaluated is an answer (<c>"ok": false</c> with an <c>error</c>), since the model that wrote it reads that answer.
/// Stateless: nothing is kept between calls.
/// </summary>
public static class ExprService
{
    /// <summary><c>{"expression", "inputs": {name: value}, "definitions": […]}</c> to its value.</summary>
    public static JsonObject Evaluate(JsonElement body, ExprLimits? limits = null, CancellationToken cancel = default)
    {
        limits ??= ExprLimits.Default;
        Fields(body, "", "expression", "inputs", "definitions");
        string text = Text(body, "expression", "expression");
        var inputs = new List<ExprParameter>();
        var values = new List<ExprValue>();
        if (body.TryGetProperty("inputs", out var given))
        {
            if (given.ValueKind != JsonValueKind.Object)
                throw new ExprRequestException("'inputs' is an object of names and values, for example {\"a\": 7, \"flag\": true}", "inputs");
            foreach (var p in given.EnumerateObject())
            {
                CheckName(p.Name, "inputs." + p.Name);
                var value = Value(p.Value, null, "inputs." + p.Name);
                inputs.Add(new ExprParameter(p.Name, value.Type));
                values.Add(value);
            }
        }
        var result = new JsonObject { ["object"] = "expression_value" };
        string where = "expression";
        try
        {
            var library = Definitions(body, limits, out _, ref where);
            where = "expression";
            var expression = CheckedExpression.Parse(text, inputs, library, limits);
            var value = expression.Evaluate(values, limits, cancel);
            result["ok"] = true;
            result["type"] = ExprNames.Of(value.Type);
            result["value"] = Json(value);
            result["expression"] = expression.Canonical;
        }
        catch (ExprException e)
        {
            result["ok"] = false;
            result["error"] = Error(e, where);
        }
        return result;
    }

    /// <summary>
    /// <c>{"expression", "inputs": [{name, type, min, max}], "output", "cases": [{inputs, expected}], "exhaustive",
    /// "equals", "table", "definitions"}</c> to whether it passed, with the first counterexamples when it did not.
    /// </summary>
    public static JsonObject Check(JsonElement body, ExprLimits? limits = null, CancellationToken cancel = default)
    {
        limits ??= ExprLimits.Default;
        Fields(body, "", "expression", "inputs", "output", "cases", "exhaustive", "equals", "table", "definitions");
        string text = Text(body, "expression", "expression");
        var inputs = body.TryGetProperty("inputs", out var declared) ? Parameters(declared, "inputs", limits) : [];
        ExprType? output = body.TryGetProperty("output", out var o) ? TypeOf(o, "output", out _) : null;
        string? equalsText = body.TryGetProperty("equals", out _) ? Text(body, "equals", "equals") : null;
        bool hasTable = body.TryGetProperty("table", out var tableJson);
        if (hasTable && tableJson.ValueKind != JsonValueKind.Array)
            throw new ExprRequestException("'table' is an array with one expected value per input tuple", "table");
        if (hasTable && equalsText is not null)
            throw new ExprRequestException("give 'equals' or 'table', not both", "table");
        bool exhaustive = hasTable || equalsText is not null;
        if (body.TryGetProperty("exhaustive", out var ex))
        {
            if (ex.ValueKind is not (JsonValueKind.True or JsonValueKind.False))
                throw new ExprRequestException("'exhaustive' is true or false", "exhaustive");
            if (ex.ValueKind == JsonValueKind.False && exhaustive)
                throw new ExprRequestException("'equals' and 'table' are checked on every tuple: leave 'exhaustive' out, or make it true", "exhaustive");
            exhaustive = ex.ValueKind == JsonValueKind.True;
        }
        bool hasCases = body.TryGetProperty("cases", out var casesJson);
        if (!exhaustive && !(hasCases && casesJson.ValueKind == JsonValueKind.Array && casesJson.GetArrayLength() > 0))
            throw new ExprRequestException("there is nothing to check against: give 'cases' ([{\"inputs\": {…}, \"expected\": …}]), or 'equals', 'table' or \"exhaustive\": true", "cases");
        long size = 0;
        if (exhaustive)
        {
            if (inputs.FirstOrDefault(p => !p.Bounded) is { } open)
                throw new ExprRequestException($"every tuple can only be walked when each int has a range: give 'min' and 'max' for input '{open.Name}'", "inputs");
            size = ExprChecker.DomainSize(inputs, limits.MaxTuples);
            if (size < 0)
                throw new ExprRequestException(
                    $"the inputs' ranges hold more than {ExprChecker.Number(limits.MaxTuples)} tuples ({string.Join(" x ", inputs.Select(p => ExprChecker.Number(p.Count)))}): " +
                    "narrow the ranges, or give 'cases' instead", "inputs");
        }

        var result = new JsonObject { ["object"] = "expression_check" };
        string where = "expression";
        try
        {
            var library = Definitions(body, limits, out var tested, ref where);
            // A definition that fails its own cases is the answer: what is built on it is not looked at.
            foreach (var (function, json, param) in tested)
            {
                where = "definition " + function.Name;
                var own = ExprChecker.Check(function.Body, Cases(json, function.Body, param, limits), limits: limits, cancel: cancel);
                if (!own.Passed)
                {
                    result["ok"] = true;
                    result["passed"] = false;
                    result["failed_definition"] = function.Name;
                    Report(result, own, function.Body);
                    return result;
                }
            }
            where = "expression";
            var expression = CheckedExpression.Parse(text, inputs, library, limits);

            // What the caller expects says which type the expression must have.
            var wanted = output;
            string because = "'output' says";
            if (wanted is null && hasCases && casesJson.ValueKind == JsonValueKind.Array && casesJson.GetArrayLength() > 0
                && casesJson[0].ValueKind == JsonValueKind.Object && casesJson[0].TryGetProperty("expected", out var first))
            {
                wanted = Value(first, null, "cases[0].expected").Type;
                because = "the cases expect";
            }
            if (wanted is null && hasTable && tableJson.GetArrayLength() > 0)
            {
                wanted = Value(tableJson[0], null, "table[0]").Type;
                because = "the table holds";
            }
            if (wanted is { } w && w != expression.Type)
                throw new ExprException(ExprFault.Type,
                    $"the expression gives {ExprNames.A(expression.Type)}, and {because} {ExprNames.A(w)}" +
                    (w == ExprType.Bool ? "; compare the result, for example `… != 0`" : "; wrap it as int(…) if 1 and 0 are meant"));

            CheckedExpression? equals = null;
            if (equalsText is not null)
            {
                where = "equals";
                equals = CheckedExpression.Parse(equalsText, inputs, library, limits);
                if (equals.Type != expression.Type)
                    throw new ExprException(ExprFault.Type, $"'equals' gives {ExprNames.A(equals.Type)} and the expression gives {ExprNames.A(expression.Type)}: they can never be equal");
                where = "expression";
            }
            List<ExprValue>? table = null;
            if (hasTable)
            {
                if (tableJson.GetArrayLength() != size)
                    throw new ExprRequestException(
                        $"'table' holds {tableJson.GetArrayLength()} value(s) and the inputs take {ExprChecker.Number(size)} tuple(s): give one value per tuple, the last input changing fastest", "table");
                table = tableJson.EnumerateArray().Select((v, i) => Value(v, expression.Type, $"table[{i}]")).ToList();
            }
            var cases = hasCases ? Cases(casesJson, expression, "cases", limits) : [];
            var report = ExprChecker.Check(expression, cases, exhaustive, equals, table, limits, cancel);
            result["ok"] = true;
            result["passed"] = report.Passed;
            Report(result, report, expression);
        }
        catch (ExprException e)
        {
            result["ok"] = false;
            result["passed"] = false;
            result["error"] = Error(e, where);
        }
        return result;
    }

    private static void Report(JsonObject result, ExprCheckReport report, CheckedExpression expression)
    {
        var names = expression.Inputs;
        result["type"] = ExprNames.Of(expression.Type);
        result["expression"] = expression.Canonical;
        if (report.Cases > 0)
            result["cases"] = new JsonObject { ["total"] = report.Cases, ["failed"] = report.CasesFailed };
        if (report.Exhaustive)
        {
            var all = new JsonObject { ["tuples"] = report.Tuples, ["failed"] = report.TuplesFailed, ["errors"] = report.Errors };
            if (!report.Complete)
                all["complete"] = false;
            // What the expression gives over the domain: an expression that is never true, or never leaves 0, shows here.
            if (expression.Type == ExprType.Bool)
            {
                all["true"] = report.TrueCount;
                all["false"] = report.Tuples - report.Errors - report.TrueCount;
            }
            else if (report.Min is { } min && report.Max is { } max)
            {
                all["min"] = min;
                all["max"] = max;
            }
            result["exhaustive"] = all;
        }
        var list = new JsonArray();
        foreach (var c in report.Counterexamples)
        {
            var one = new JsonObject { ["from"] = c.From, ["index"] = c.Index };
            one["inputs"] = new JsonObject(c.Inputs.Select((v, i) => KeyValuePair.Create(names[i].Name, (JsonNode?)Json(v))));
            if (c.Expected is { } expected)
                one["expected"] = Json(expected);
            if (c.ExpectedError is { } expectedError)
                one["expected_error"] = Error(expectedError, "equals");
            if (c.Got is { } got)
                one["got"] = Json(got);
            if (c.Error is { } error)
                one["error"] = Error(error, null);
            list.Add(one);
        }
        result["counterexamples"] = list;
    }

    // ── reading a request ──

    private static void Fields(JsonElement o, string at, params string[] known)
    {
        foreach (var p in o.EnumerateObject())
            if (!known.Contains(p.Name))
                throw new ExprRequestException($"unknown field '{at}{p.Name}' (the fields are {string.Join(", ", known)})", at + p.Name);
    }

    private static string Text(JsonElement o, string name, string param)
    {
        if (!o.TryGetProperty(name, out var v) || v.ValueKind != JsonValueKind.String || string.IsNullOrWhiteSpace(v.GetString()))
            throw new ExprRequestException($"'{param}' is the expression, as text: for example \"(a + b) * 3\"", param);
        return v.GetString()!;
    }

    private static void CheckName(string name, string param)
    {
        if (ExprNames.Problem(name) is { } problem)
            throw new ExprRequestException($"'{name}' cannot name an input: {problem}", param);
    }

    private static ExprType TypeOf(JsonElement v, string param, out bool digit)
    {
        string? name = v.ValueKind == JsonValueKind.String ? v.GetString() : null;
        digit = name == "digit";
        return name switch
        {
            "int" or "digit" => ExprType.Int,
            "bool" or "bit" => ExprType.Bool,
            _ => throw new ExprRequestException($"'{param}' is \"int\" or \"bool\"", param),
        };
    }

    /// <summary>A JSON value as an int or a bool: of the type wanted, or whichever it is.</summary>
    private static ExprValue Value(JsonElement v, ExprType? want, string param)
    {
        switch (v.ValueKind)
        {
            case JsonValueKind.True or JsonValueKind.False when want != ExprType.Int:
                return ExprValue.Bool(v.ValueKind == JsonValueKind.True);
            case JsonValueKind.Number when want != ExprType.Bool:
                if (!v.TryGetInt64(out long n))
                    throw new ExprRequestException($"'{param}' is {v.GetRawText()}: only whole numbers within 64 bits are supported (scale fractions up: pence, not pounds)", param);
                return ExprValue.Int(n);
            default:
                throw new ExprRequestException(want switch
                {
                    ExprType.Int => $"'{param}' must be a whole number, since it is an int; it is {Shown(v)}",
                    ExprType.Bool => $"'{param}' must be true or false, since it is a bool; it is {Shown(v)} (there is no conversion from 0 and 1)",
                    _ => $"'{param}' must be a whole number, true or false; it is {Shown(v)}",
                }, param);
        }
    }

    private static string Shown(JsonElement v)
    {
        string raw = v.GetRawText();
        return raw.Length <= 40 ? raw : raw[..37] + "…";
    }

    /// <summary><c>[{"name", "type": "int"|"bool", "min", "max"}]</c>; "bit" is a bool and "digit" an int from 0 to 9, as in an authoring contract.</summary>
    private static List<ExprParameter> Parameters(JsonElement array, string param, ExprLimits limits)
    {
        if (array.ValueKind != JsonValueKind.Array)
            throw new ExprRequestException($"'{param}' is an array of inputs, for example [{{\"name\": \"a\", \"type\": \"int\", \"min\": 0, \"max\": 9}}]", param);
        if (array.GetArrayLength() > limits.MaxInputs)
            throw new ExprRequestException($"'{param}' has more than {limits.MaxInputs} inputs", param);
        var list = new List<ExprParameter>();
        int i = 0;
        foreach (var e in array.EnumerateArray())
        {
            string at = $"{param}[{i++}]";
            if (e.ValueKind != JsonValueKind.Object)
                throw new ExprRequestException($"'{at}' is an object: {{\"name\", \"type\", \"min\", \"max\"}}", at);
            Fields(e, at + ".", "name", "type", "min", "max");
            string name = e.TryGetProperty("name", out var n) && n.ValueKind == JsonValueKind.String ? n.GetString()! : throw new ExprRequestException($"'{at}.name' is missing", at + ".name");
            CheckName(name, at + ".name");
            if (list.Any(p => p.Name == name))
                throw new ExprRequestException($"input '{name}' is declared twice", at + ".name");
            var type = e.TryGetProperty("type", out var t) ? TypeOf(t, at + ".type", out bool digit) : throw new ExprRequestException($"'{at}.type' is missing: \"int\" or \"bool\"", at + ".type");
            long? min = e.TryGetProperty("min", out var lo) ? Value(lo, ExprType.Int, at + ".min").Raw : digit ? 0 : null;
            long? max = e.TryGetProperty("max", out var hi) ? Value(hi, ExprType.Int, at + ".max").Raw : digit ? 9 : null;
            if (type == ExprType.Bool && (min is not null || max is not null))
                throw new ExprRequestException($"input '{name}' is a bool: it has no 'min' or 'max'", at);
            if (min > max)
                throw new ExprRequestException($"input '{name}' has min {min} above max {max}", at);
            list.Add(new ExprParameter(name, type, min, max));
        }
        return list;
    }

    private static List<ExprCase> Cases(JsonElement array, CheckedExpression expression, string param, ExprLimits limits)
    {
        if (array.ValueKind != JsonValueKind.Array)
            throw new ExprRequestException($"'{param}' is an array: [{{\"inputs\": {{…}}, \"expected\": …}}]", param);
        if (array.GetArrayLength() > limits.MaxCases)
            throw new ExprRequestException($"'{param}' has more than {limits.MaxCases} cases", param);
        var inputs = expression.Inputs;
        var list = new List<ExprCase>();
        int i = 0;
        foreach (var e in array.EnumerateArray())
        {
            string at = $"{param}[{i++}]";
            if (e.ValueKind != JsonValueKind.Object)
                throw new ExprRequestException($"'{at}' is an object: {{\"inputs\": {{…}}, \"expected\": …}}", at);
            Fields(e, at + ".", "inputs", "expected");
            if (!e.TryGetProperty("expected", out var expected))
                throw new ExprRequestException($"'{at}.expected' is missing: the value the expression should give", at + ".expected");
            JsonElement given = default;
            if (inputs.Count > 0 && (!e.TryGetProperty("inputs", out given) || given.ValueKind != JsonValueKind.Object))
                throw new ExprRequestException($"'{at}.inputs' is an object with a value for each of {string.Join(", ", inputs.Select(p => p.Name))}", at + ".inputs");
            if (given.ValueKind == JsonValueKind.Object)
            {
                foreach (var p in given.EnumerateObject())
                    if (inputs.All(d => d.Name != p.Name))
                        throw new ExprRequestException(
                            $"'{at}.inputs.{p.Name}' is not a declared input ({(inputs.Count == 0 ? "none are declared" : string.Join(", ", inputs.Select(d => d.Name)))})", $"{at}.inputs.{p.Name}");
            }
            var values = new ExprValue[inputs.Count];
            for (int k = 0; k < values.Length; k++)
            {
                string name = $"{at}.inputs.{inputs[k].Name}";
                if (!given.TryGetProperty(inputs[k].Name, out var v))
                    throw new ExprRequestException($"'{name}' is missing", name);
                values[k] = Value(v, inputs[k].Type, name);
                if (inputs[k].Outside(values[k].Raw) is { } outside)
                    throw new ExprRequestException($"'{at}': {outside}, the range the input declares", name);
            }
            list.Add(new ExprCase(values, Value(expected, expression.Type, at + ".expected")));
        }
        return list;
    }

    /// <summary><c>[{"name", "inputs": [...], "expression", "cases"}]</c>, each able to call those before it.</summary>
    private static ExprLibrary? Definitions(JsonElement body, ExprLimits limits, out List<(ExprFunction Function, JsonElement Cases, string Param)> tested, ref string where)
    {
        tested = [];
        if (!body.TryGetProperty("definitions", out var array))
            return null;
        if (array.ValueKind != JsonValueKind.Array)
            throw new ExprRequestException("'definitions' is an array: [{\"name\", \"inputs\": [{\"name\", \"type\"}], \"expression\"}]", "definitions");
        if (array.GetArrayLength() > limits.MaxDefinitions)
            throw new ExprRequestException($"'definitions' has more than {limits.MaxDefinitions} entries", "definitions");
        var library = new ExprLibrary();
        int i = 0;
        foreach (var e in array.EnumerateArray())
        {
            string at = $"definitions[{i++}]";
            if (e.ValueKind != JsonValueKind.Object)
                throw new ExprRequestException($"'{at}' is an object: {{\"name\", \"inputs\", \"expression\"}}", at);
            Fields(e, at + ".", "name", "inputs", "expression", "cases");
            string name = e.TryGetProperty("name", out var n) && n.ValueKind == JsonValueKind.String ? n.GetString()! : throw new ExprRequestException($"'{at}.name' is missing", at + ".name");
            var parameters = e.TryGetProperty("inputs", out var p) ? Parameters(p, at + ".inputs", limits) : [];
            string text = Text(e, "expression", at + ".expression");
            where = "definition " + name;
            var function = library.Define(name, parameters, text, limits);
            if (e.TryGetProperty("cases", out var cases))
                tested.Add((function, cases, at + ".cases"));
        }
        return library;
    }

    private static JsonNode Json(ExprValue v) => v.Type == ExprType.Bool ? JsonValue.Create(v.IsTrue) : JsonValue.Create(v.Raw);

    private static JsonObject Error(ExprException e, string? where)
    {
        var error = new JsonObject { ["kind"] = e.Kind, ["message"] = e.Message };
        if (e.Position >= 0)
            error["position"] = e.Position;
        if (where is not null)
            error["in"] = where;
        return error;
    }
}
