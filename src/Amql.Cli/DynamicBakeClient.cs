using System.Globalization;
using System.Net;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Amql.Cli;

/// <summary>
/// <c>amql-cli dynamic-adapters bake|status --server &lt;url&gt;</c>: the bake run by a server on the model it serves
/// (<c>POST /v1/models/{id}/dynamic-adapters/bake</c>), followed until it ends, its lines printed as the offline bake
/// prints them; and the server's state of a model's dynamic adapters.
/// </summary>
public static class DynamicBakeClient
{
    private static readonly JsonSerializerOptions Indented = new() { WriteIndented = true };

    /// <summary>How often a running bake is asked how it goes.</summary>
    public static TimeSpan PollEvery { get; set; } = TimeSpan.FromSeconds(1);

    /// <summary>A client for <paramref name="server"/>, with <paramref name="apiKey"/> as its bearer token when given.</summary>
    public static HttpClient Http(string server, string? apiKey)
    {
        var http = new HttpClient { BaseAddress = new Uri(server.TrimEnd('/') + "/"), Timeout = Timeout.InfiniteTimeSpan };
        if (apiKey is { Length: > 0 })
        {
            http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", apiKey);
        }
        return http;
    }

    /// <summary>
    /// Starts a bake on the server with <paramref name="body"/> (its options and scope) and follows it, printing its
    /// lines as they come. Returns 0 when it activated a version or had nothing to do, 2 when it rejected one, 1 when
    /// it failed or was cancelled. Cancelling <paramref name="cancel"/> (Ctrl+C) cancels the bake on the server.
    /// </summary>
    public static int Bake(HttpClient http, string model, JsonObject body, TextWriter o, CancellationToken cancel = default)
    {
        string route = $"v1/models/{Uri.EscapeDataString(model)}/dynamic-adapters/bake";
        var started = Send(http, HttpMethod.Post, route, body);
        o.WriteLine($"bake {started["id"]} started on the server for {model}: prefix{((started["prefixes"] as JsonArray)?.Count == 1 ? "" : "es")} " +
                    string.Join(", ", (started["prefixes"] as JsonArray ?? []).Select(p => (string?)p)));
        var job = Follow(http, route, o, cancel);
        return Code(job);
    }

    /// <summary>Follows the server's running or last bake of <paramref name="model"/>, from its first line, until it ends.</summary>
    public static JsonObject Follow(HttpClient http, string route, TextWriter o, CancellationToken cancel = default)
    {
        int next = 0;
        while (true)
        {
            JsonObject job;
            try
            {
                job = Send(http, HttpMethod.Get, $"{route}?since={next.ToString(CultureInfo.InvariantCulture)}", null, cancel);
            }
            catch (OperationCanceledException) when (cancel.IsCancellationRequested)
            {
                o.WriteLine("cancelling the bake on the server");
                return Send(http, HttpMethod.Delete, route, null);
            }
            foreach (var line in job["log"] as JsonArray ?? [])
            {
                o.WriteLine((string?)line);
            }
            next = (int?)job["log_next"] ?? next;
            string state = (string?)job["state"] ?? "";
            if (state is not ("queued" or "running"))
            {
                var seconds = job["seconds"] as JsonObject;
                o.WriteLine($"bake {job["id"]}: {state}" + (job["error"] is { } error ? $": {error}" : "") +
                    (seconds is null ? "" : "   seconds: " + string.Join(", ", seconds.Select(p => $"{p.Key} {p.Value}"))));
                return job;
            }
            try
            {
                Task.Delay(PollEvery, cancel).Wait(cancel);
            }
            catch (OperationCanceledException) when (cancel.IsCancellationRequested)
            {
                o.WriteLine("cancelling the bake on the server");
                return Send(http, HttpMethod.Delete, route, null);
            }
        }
    }

    /// <summary>The exit code for a bake that has ended in <paramref name="job"/>'s state.</summary>
    public static int Code(JsonObject job) => (string?)job["state"] switch
    {
        "activated" or "ready" or "nothing_to_bake" or "dry_run" => 0,
        "rejected" => 2,
        _ => 1,
    };

    /// <summary>Puts a ready version (by default the prefix's newest) into service on the server.</summary>
    public static int Activate(HttpClient http, string model, string prefix, string? version, TextWriter o)
    {
        var body = new JsonObject();
        if (version is not null)
        {
            body["version"] = version;
        }
        var status = Send(http, HttpMethod.Post, $"v1/models/{Uri.EscapeDataString(model)}/dynamic-adapters/{Uri.EscapeDataString(prefix)}/activate", body);
        var changed = status["changed"];
        o.WriteLine($"prefix {prefix}: {changed?["version"]} activated{(changed?["loaded"]?.GetValue<bool>() == true ? " and serving" : $", not serving ({status["serving_refusal"] ?? changed?["error"]})")}");
        return 0;
    }

    /// <summary>
    /// Leaves a prefix unserved on the server (<c>DELETE …/dynamic-adapters/{prefix}</c>), with <paramref name="candidates"/>
    /// its candidates deleted too; with <paramref name="purge"/> everything of it removed (<c>?purge=true</c>). The server
    /// repeats it on its peers unless <paramref name="local"/>. A purge of a prefix nothing holds is not an error.
    /// </summary>
    public static int Delete(HttpClient http, string model, string prefix, bool purge, bool candidates, bool local, TextWriter o)
    {
        var query = new List<string>();
        if (purge)
        {
            query.Add("purge=true");
        }
        else if (candidates)
        {
            query.Add("candidates=true");
        }
        if (local)
        {
            query.Add("peers=none");
        }
        string route = $"v1/models/{Uri.EscapeDataString(model)}/dynamic-adapters/{Uri.EscapeDataString(prefix)}" + (query.Count > 0 ? "?" + string.Join("&", query) : "");
        var status = Send(http, HttpMethod.Delete, route, null, notFound: purge);
        if (status is null)
        {
            o.WriteLine($"prefix {prefix}: nothing of it was held{(local ? "" : " here or on the peers")}; it is marked purged");
            return 0;
        }
        var changed = status["changed"];
        if (purge)
        {
            int unloading = (int?)changed?["unloading"] ?? 0;
            o.WriteLine($"prefix {prefix}: purged ({changed?["versions_removed"]} version(s) removed" +
                        (changed?["was_active"]?.GetValue<bool>() == true ? ", the active one included" : "") +
                        (changed?["candidates_deleted"]?.GetValue<bool>() == true ? ", candidates and counts deleted" : "") +
                        (changed?["bake_cancelled"] is { } bake ? $", bake {bake} cancelled" : "") +
                        (unloading > 0 ? $"; its LoRA leaves the device when {unloading} request(s) in flight end" : "") + ")");
        }
        else
        {
            o.WriteLine($"prefix {prefix}: " + (changed?["deactivated"]?.GetValue<bool>() == true ? "no longer served" : "had no active version") +
                        (changed?["candidates_deleted"]?.GetValue<bool>() == true ? ", its candidates deleted" : ""));
        }
        foreach (var peer in (status["peers"] as JsonArray ?? []).OfType<JsonObject>())
        {
            o.WriteLine($"  peer {peer["address"]} {peer["model"]}: {peer["state"]}{(peer["detail"] is { } d ? $" ({d})" : "")}");
        }
        o.WriteLine($"loaded LoRAs on the device: {status["stats"]?["loaded_loras"]}");
        return 0;
    }

    /// <summary>The server's state of a model's dynamic adapters, as JSON or as the offline status prints it.</summary>
    public static int Status(HttpClient http, string model, bool asJson, TextWriter o)
    {
        var status = Send(http, HttpMethod.Get, $"v1/models/{Uri.EscapeDataString(model)}/dynamic-adapters", null);
        if (asJson)
        {
            o.WriteLine(status.ToJsonString(Indented));
            return 0;
        }
        o.WriteLine($"model: {status["model"]}   mode: {status["mode"]}   serving: {(status["serving"]?.GetValue<bool>() == true ? "yes" : $"no ({status["serving_refusal"]})")}");
        if (status["root"] is { } root)
        {
            o.WriteLine($"root: {root}   candidates: {((long?)status["candidate_bytes"] ?? 0) / 1024.0:F1} KiB");
        }
        if (status["bake"]?["job"] is JsonObject job)
        {
            o.WriteLine($"bake {job["id"]} ({job["trigger"]}): {job["state"]}, phase {job["phase"]}, step {job["step"]} of {job["steps"]}" +
                        (job["version"] is { } v ? $", version {v}" : ""));
        }
        if (status["bake"]?["refusal"] is { } refusal)
        {
            o.WriteLine($"no bake can run on the server: {refusal}");
        }
        var prefixes = status["prefixes"] as JsonArray ?? [];
        if (prefixes.Count == 0)
        {
            o.WriteLine("no prefixes have candidates");
        }
        foreach (var p in prefixes)
        {
            o.WriteLine();
            o.WriteLine($"prefix {p!["hash"]}   system: {p["system_chars"]} chars   tools: {string.Join(", ", (p["tools"] as JsonArray ?? []).Select(t => (string?)t))}");
            if (p["active"] is JsonObject a)
            {
                o.WriteLine($"  active {a["version"]}: bakes {string.Join(", ", (a["baked_tools"] as JsonArray ?? []).Select(t => (string?)t))}" +
                            $"{(a["loaded"]?.GetValue<bool>() == true ? ", loaded" : ", not loaded")}{(a["error"] is { } e ? $" ({e})" : "")}");
            }
            else
            {
                o.WriteLine("  no active version");
            }
            foreach (var v in (p["versions"] as JsonArray ?? []).Where(v => (string?)v?["state"] == "ready"))
            {
                o.WriteLine($"  ready {v!["version"]}: bakes {string.Join(", ", (v["tools"] as JsonArray ?? []).Select(t => (string?)t))} (not served until activated)");
            }
            o.WriteLine("    seen  stored  scenario");
            foreach (var x in p["scenarios"] as JsonArray ?? [])
            {
                o.WriteLine($"  {(long)x!["seen"]!,6}  {(int)x["stored"]!,6}  {x["hash"]}  {x["label"]}");
            }
        }
        return 0;
    }

    private static JsonObject Send(HttpClient http, HttpMethod method, string route, JsonObject? body, CancellationToken cancel = default) =>
        Send(http, method, route, body, notFound: false, cancel)!;

    // With notFound, a 404 answers null.
    private static JsonObject? Send(HttpClient http, HttpMethod method, string route, JsonObject? body, bool notFound, CancellationToken cancel = default)
    {
        using var request = new HttpRequestMessage(method, route);
        if (body is not null)
        {
            request.Content = new StringContent(body.ToJsonString(), Encoding.UTF8, "application/json");
        }
        HttpResponseMessage response;
        try
        {
            response = http.Send(request, cancel);
        }
        catch (HttpRequestException e)
        {
            throw new CliException($"the server at {http.BaseAddress} did not answer: {e.Message}");
        }
        using (response)
        {
            string text = response.Content.ReadAsStringAsync(cancel).GetAwaiter().GetResult();
            JsonNode? json = null;
            try
            {
                json = JsonNode.Parse(text);
            }
            catch (JsonException)
            {
            }
            if (notFound && response.StatusCode == HttpStatusCode.NotFound && (string?)json?["error"]?["code"] == "dynamic_adapter_not_found")
            {
                return null;
            }
            if (!response.IsSuccessStatusCode)
            {
                string message = json?["error"]?["message"]?.GetValue<string>() ?? text;
                throw new CliException($"{method} /{route}: {(int)response.StatusCode} {(response.StatusCode == HttpStatusCode.Unauthorized ? "(give --api-key) " : "")}{message}");
            }
            return json as JsonObject ?? throw new CliException($"{method} /{route}: the server's answer is not a JSON object");
        }
    }
}
