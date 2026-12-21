using System.Globalization;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.MicroModel.Learning;

namespace Amql.MicroModel.Client;

/// <summary>
/// A larger model as a micromodel's teacher: asks any OpenAI-compatible <c>/v1/chat/completions</c>
/// (an AMQL server's own, for one) for the outputs of a feature vector, and reads the first JSON array of
/// numbers in its reply. Use it through a <see cref="TeacherQueue"/>, which rate-limits and never blocks
/// the loop: the micromodel answers at frame rate, the teacher labels some of what it saw, slowly.
/// </summary>
public sealed class ChatCompletionsTeacher : IMicroModelTeacher, IDisposable
{
    private readonly HttpClient _http;
    private readonly bool _owns;
    private readonly string _model;
    private readonly IReadOnlyList<string> _features;
    private readonly IReadOnlyList<string> _outputs;
    private readonly string _task;

    /// <param name="server">The chat server's base address.</param>
    /// <param name="model">The model id to ask.</param>
    /// <param name="task">What the outputs mean, in a sentence (the instruction the larger model follows).</param>
    public ChatCompletionsTeacher(Uri server, string model, string task, IReadOnlyList<string> featureNames, IReadOnlyList<string> outputNames,
        string? apiKey = null, HttpClient? http = null)
    {
        _owns = http is null;
        _http = http ?? new HttpClient();
        _http.BaseAddress ??= MicroModelClient.WithSlash(server);
        if (apiKey is not null)
        {
            _http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", apiKey);
        }
        _model = model;
        _task = task;
        _features = featureNames;
        _outputs = outputNames;
    }

    /// <summary>Most tokens the reply may use (default 256; a reasoning model may need more).</summary>
    public int MaxTokens { get; init; } = 256;

    public float Temperature { get; init; }

    /// <summary>Requests and replies that could not be read as labels.</summary>
    public long Unreadable => Interlocked.Read(ref _unreadable);
    private long _unreadable;

    /// <summary>The prompt for one feature vector.</summary>
    public string Prompt(ReadOnlySpan<float> x)
    {
        var sb = new StringBuilder();
        sb.Append(_task).Append("\n\nInputs:\n");
        for (int i = 0; i < _features.Count; i++)
        {
            sb.Append("- ").Append(_features[i]).Append(" = ").Append(x[i].ToString("G6", CultureInfo.InvariantCulture)).Append('\n');
        }
        sb.Append("\nReply with only a JSON array of ").Append(_outputs.Count).Append(" number").Append(_outputs.Count == 1 ? "" : "s")
          .Append(", in this order: ").Append(string.Join(", ", _outputs)).Append('.');
        return sb.ToString();
    }

    public async ValueTask<float[]?> LabelAsync(ReadOnlyMemory<float> features, CancellationToken ct)
    {
        var body = new JsonObject
        {
            ["model"] = _model,
            ["messages"] = new JsonArray(new JsonObject { ["role"] = "user", ["content"] = Prompt(features.Span) }),
            ["max_tokens"] = MaxTokens,
            ["temperature"] = Temperature,
        };
        using var req = new HttpRequestMessage(HttpMethod.Post, "v1/chat/completions")
        {
            Content = new StringContent(body.ToJsonString(), Encoding.UTF8, "application/json"),
        };
        using var resp = await _http.SendAsync(req, ct);
        resp.EnsureSuccessStatusCode();
        var reply = JsonNode.Parse(await resp.Content.ReadAsStringAsync(ct));
        string? content = reply?["choices"]?[0]?["message"]?["content"]?.GetValue<string>();
        var label = content is null ? null : ParseLabel(content, _outputs.Count);
        if (label is null)
        {
            Interlocked.Increment(ref _unreadable);
        }
        return label;
    }

    /// <summary>The first JSON array of exactly <paramref name="count"/> finite numbers in <paramref name="text"/>, or null.</summary>
    public static float[]? ParseLabel(string text, int count)
    {
        for (int start = text.IndexOf('['); start >= 0; start = text.IndexOf('[', start + 1))
        {
            int end = text.IndexOf(']', start);
            if (end < 0)
            {
                return null;
            }
            try
            {
                if (JsonNode.Parse(text.AsSpan(start, end - start + 1).ToString()) is JsonArray a && a.Count == count)
                {
                    var y = new float[count];
                    bool ok = true;
                    for (int i = 0; i < count && ok; i++)
                    {
                        // finite as a double and as a float (1e300 is a double, not a float)
                        ok = a[i] is JsonValue v && v.TryGetValue<double>(out var d) && double.IsFinite(d) && float.IsFinite((float)d);
                        if (ok)
                        {
                            y[i] = (float)a[i]!.GetValue<double>();
                        }
                    }
                    if (ok)
                    {
                        return y;
                    }
                }
            }
            catch (JsonException)
            {
            }
        }
        return null;
    }

    public void Dispose()
    {
        if (_owns)
        {
            _http.Dispose();
        }
    }
}
