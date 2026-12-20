using System.Globalization;
using System.Net.Http;
using System.Text.Json.Nodes;

namespace Amql.Cli;

// ── train voice: a voice cloned from recordings, on a server ─────────────

internal static partial class Program
{
    private static readonly string[] VoiceAudio = [".wav", ".flac", ".mp3", ".ogg", ".opus", ".zip"];

    /// <summary>
    /// amql-cli train voice &lt;recordings…&gt; --name N [--server URL] … : sends the recordings (files, folders of them,
    /// or zips) to a server's <c>POST /amql/voices/train</c>, which takes the voice from them with its speech model,
    /// sets its pace and measures it with its transcription model, and stores it in its voice store. Prints the run's
    /// progress and report.
    /// </summary>
    private static int TrainVoice(string[] args)
    {
        string name = OptionValue(args, "--name") ?? throw new CliException("train voice needs --name");
        string server = OptionValue(args, "--server") ?? Environment.GetEnvironmentVariable("AMQL_SERVER") ?? "http://127.0.0.1:8000";
        var recordings = VoiceFiles(Positionals(args, "--name", "--server", "--api-key", "--alias", "--attribution", "--license", "--source", "--language",
            "--pace", "--pace-recordings", "--model", "--transcriber", "--reference-seconds", "--held-out", "--sentences", "--report"), "recordings");
        if (recordings.Count == 0)
        {
            throw new CliException("train voice needs the speaker's recordings: audio files, folders of them, or zips");
        }
        var pace = VoiceFiles(OptionValues(args, "--pace-recordings"), "--pace-recordings");
        var form = new MultipartFormDataContent();
        void Field(string option, string field)
        {
            if (OptionValue(args, option) is { } value)
            {
                form.Add(new StringContent(value), field);
            }
        }
        form.Add(new StringContent(name), "name");
        Field("--alias", "aliases");
        Field("--attribution", "attribution");
        Field("--license", "license");
        Field("--source", "source");
        Field("--language", "language");
        Field("--pace", "pace");
        Field("--model", "model");
        Field("--transcriber", "transcriber");
        Field("--reference-seconds", "reference_seconds");
        Field("--held-out", "held_out");
        if (OptionValue(args, "--sentences") is { } sentences)
        {
            form.Add(new StringContent(File.ReadAllText(sentences)), "sentences");
        }
        long bytes = 0;
        foreach (string file in recordings)
        {
            form.Add(new ByteArrayContent(File.ReadAllBytes(file)), "file", Path.GetFileName(file));
            bytes += new FileInfo(file).Length;
        }
        foreach (string file in pace)
        {
            form.Add(new ByteArrayContent(File.ReadAllBytes(file)), "pace_file", Path.GetFileName(file));
        }
        Console.WriteLine($"voice '{name}': sending {recordings.Count} recording{(recordings.Count == 1 ? "" : "s")} ({bytes / 1048576.0:F1} MB){(pace.Count > 0 ? $" and {pace.Count} to match for pace" : "")} to {server}");

        using var http = DynamicBakeClient.Http(server, OptionValue(args, "--api-key") ?? Environment.GetEnvironmentVariable("AMQL_API_KEY"));
        using var request = new HttpRequestMessage(HttpMethod.Post, "amql/voices/train") { Content = form };
        using var response = http.Send(request, HttpCompletionOption.ResponseHeadersRead);
        if (!response.IsSuccessStatusCode)
        {
            string body = response.Content.ReadAsStringAsync().Result;
            string message = (JsonNode.Parse(body) as JsonObject)?["error"]?["message"]?.GetValue<string>() ?? body;
            throw new CliException($"POST /amql/voices/train: {(int)response.StatusCode} {message}");
        }
        using var reader = new StreamReader(response.Content.ReadAsStream());
        JsonObject? done = null;
        while (reader.ReadLine() is { } line)
        {
            if (!line.StartsWith("data: ", StringComparison.Ordinal) || JsonNode.Parse(line[6..]) is not JsonObject e)
            {
                continue;
            }
            switch ((string?)e["type"])
            {
                case "progress":
                    Console.WriteLine($"  {e["message"]}");
                    break;
                case "error":
                    throw new CliException($"voice training failed: {e["message"]}");
                case "done":
                    done = e;
                    break;
            }
        }
        if (done is null)
        {
            throw new CliException("the server ended the reply before the run was done");
        }
        var report = done["report"]!.AsObject();
        var voice = done["voice"]!.AsObject();
        Console.WriteLine($"voice '{voice["name"]}' stored{(voice["aliases"] is JsonArray { Count: > 0 } a ? $" (also {string.Join(", ", a)})" : "")}: speed {((double?)report["speed"] ?? 1).ToString("F2", CultureInfo.InvariantCulture)}");
        Console.WriteLine(report.ToJsonString(new System.Text.Json.JsonSerializerOptions { WriteIndented = true }));
        if (OptionValue(args, "--report") is { } path)
        {
            File.WriteAllText(path, done.ToJsonString(new System.Text.Json.JsonSerializerOptions { WriteIndented = true }));
        }
        return ExitOk;
    }

    /// <summary>The audio files (and zips) among paths, a folder giving its own in name order.</summary>
    private static List<string> VoiceFiles(IEnumerable<string> paths, string what)
    {
        var files = new List<string>();
        foreach (string path in paths)
        {
            if (Directory.Exists(path))
            {
                files.AddRange(Directory.EnumerateFiles(path).Where(f => VoiceAudio.Contains(Path.GetExtension(f).ToLowerInvariant()))
                    .OrderBy(f => f, StringComparer.Ordinal));
            }
            else
            {
                files.Add(File.Exists(path) ? path : throw new CliException($"{what}: {path} does not exist"));
            }
        }
        return files;
    }
}
