using System.Net.Http;
using Amql.Classify;
using Amql.Gui.Classify;

namespace Amql.Gui.Training;

/// <summary>
/// The Train page's classification card, without UI, for both front ends: which server and models a classifier can
/// be chosen from. The run itself is amql-cli's (<c>train --classify</c>); this only fills the choices.
/// </summary>
public static class TrainingClassify
{
    private static readonly HttpClient Http = new() { Timeout = TimeSpan.FromSeconds(15) };

    /// <summary>The models listed for the card, and a sentence on what was found (or why nothing was).</summary>
    public sealed record ModelList(IReadOnlyList<ServerModel> Models, string Info, bool Reached);

    /// <summary>The address and key of the server chosen: a <see cref="ClassifierServers"/> id, or <c>url</c> with
    /// the address typed. Null when there is none to ask.</summary>
    public static (string Url, string? ApiKey)? Resolve(string? serverId, string? typedUrl)
    {
        if (string.IsNullOrWhiteSpace(serverId) && !ClassifyTrainingSettings.IsAddress(typedUrl))
        {
            return null;
        }
        var resolved = ClassifyTrainingSettings.IsAddress(serverId) ? ClassifierServers.Resolve(serverId!.Trim())
            : ClassifierServers.Resolve(serverId, typedUrl);
        if (resolved is not { } r)
        {
            return null;
        }
        return (r.Url, r.ApiKey is { Length: > 0 } ? r.ApiKey : ClassifierServers.KeyFor(r.Url));
    }

    /// <summary>
    /// Asks the server for its models and keeps those that classify (<c>/v1/classify</c>) or decide
    /// (<c>/v1/decisions</c>). Never throws: a server that cannot be reached gives an empty list and says so.
    /// </summary>
    public static async Task<ModelList> ListModelsAsync(string? serverId, string? typedUrl, CancellationToken ct = default)
    {
        if (Resolve(serverId, typedUrl) is not { } server)
        {
            return new ModelList([], serverId == ClassifierServers.UrlId
                ? "Type the server's address (http://host:port) to list its models."
                : "Choose the server to list its models.", false);
        }
        try
        {
            var all = await ClassifierClient.ListModelsAsync(Http, server.Url, server.ApiKey, ct).ConfigureAwait(false);
            var usable = all.Where(m => m.CanClassify || m.CanDecide).ToList();
            string info = usable.Count == 0
                ? all.Count == 0
                    ? $"{server.Url} serves no models. Load a classifier or a decision model there, then refresh."
                    : $"None of the {all.Count} model{(all.Count == 1 ? "" : "s")} on {server.Url} classifies or decides. Load one there, then refresh."
                : $"On {server.Url}: " + string.Join(", ", usable.Select(Describe)) + ".";
            return new ModelList(usable, info, true);
        }
        catch (Exception e) when (e is HttpRequestException or TaskCanceledException or OperationCanceledException or
                                       InvalidOperationException or UriFormatException or System.Text.Json.JsonException)
        {
            string why = e is TaskCanceledException or OperationCanceledException ? "it did not answer in 15 s" : e.Message;
            return new ModelList([], $"{server.Url} could not be reached ({why}). Type the model's name, or check the server and refresh.", false);
        }
    }

    /// <summary>"jev-1 (classifies, loaded)".</summary>
    public static string Describe(ServerModel m)
    {
        string what = m.CanClassify && m.CanDecide ? "classifies and decides" : m.CanClassify ? "classifies" : "decides";
        return $"{m.Id} ({what}{(m.State is { Length: > 0 } state ? ", " + state : "")})";
    }
}
