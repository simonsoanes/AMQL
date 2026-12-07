using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Net.Http;

namespace Amql.Gui.Services;

/// <summary>
/// Starts the Ariadne coding agent (Ariadne.Desktop) in local mode against a model on this machine's server.
/// Ariadne.Desktop is not open source and is never shipped with AMQL Studio: it is downloaded on demand, with the
/// person's consent, from the Ariadne downloads, or an install the Ariadne Launcher already made is used as it is.
/// </summary>
public static class AriadneAgent
{
    public const string DefaultDownloadUrl = "https://ariadne.nullify.net/downloads/ariadne-win-x64.zip";
    private const string Executable = "Ariadne.Desktop.exe";

    /// <summary>Where Studio keeps its own downloaded copy.</summary>
    public static string StudioInstallFolder => Path.Combine(AppSettings.Folder, "Ariadne");

    /// <summary>Where the Ariadne Launcher installs it.</summary>
    private static string LauncherInstallFolder => Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Ariadne", "app");

    /// <summary>The installed Ariadne.Desktop.exe, or null when there is none yet.</summary>
    public static string? FindInstalled()
    {
        foreach (var folder in new[] { LauncherInstallFolder, StudioInstallFolder })
        {
            var exe = Path.Combine(folder, Executable);
            if (File.Exists(exe))
            {
                return exe;
            }
        }
        return null;
    }

    /// <summary>Downloads the Windows bundle and extracts it into <see cref="StudioInstallFolder"/>; returns the exe.</summary>
    public static async Task<string> DownloadAsync(string url, IProgress<(long Done, long? Total)> progress, CancellationToken cancel)
    {
        Directory.CreateDirectory(AppSettings.Folder);
        string zip = Path.Combine(AppSettings.Folder, "ariadne-win-x64.zip.part");
        string staging = StudioInstallFolder + ".incoming";
        try
        {
            using (var http = new HttpClient { Timeout = Timeout.InfiniteTimeSpan })
            using (var response = await http.GetAsync(url, HttpCompletionOption.ResponseHeadersRead, cancel))
            {
                response.EnsureSuccessStatusCode();
                long? total = response.Content.Headers.ContentLength;
                await using var source = await response.Content.ReadAsStreamAsync(cancel);
                await using var target = File.Create(zip);
                var buffer = new byte[1 << 20];
                long done = 0;
                int read;
                while ((read = await source.ReadAsync(buffer, cancel)) > 0)
                {
                    await target.WriteAsync(buffer.AsMemory(0, read), cancel);
                    done += read;
                    progress.Report((done, total));
                }
            }

            await Task.Run(() =>
            {
                if (Directory.Exists(staging))
                {
                    Directory.Delete(staging, recursive: true);
                }
                ZipFile.ExtractToDirectory(zip, staging);
                if (!File.Exists(Path.Combine(staging, Executable)))
                {
                    throw new InvalidDataException($"The download has no {Executable} in it.");
                }
                if (Directory.Exists(StudioInstallFolder))
                {
                    Directory.Delete(StudioInstallFolder, recursive: true);
                }
                Directory.Move(staging, StudioInstallFolder);
            }, cancel);
            return Path.Combine(StudioInstallFolder, Executable);
        }
        finally
        {
            try
            {
                File.Delete(zip);
                if (Directory.Exists(staging))
                {
                    Directory.Delete(staging, recursive: true);
                }
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
                // leftovers are overwritten next time
            }
        }
    }

    /// <summary>
    /// Starts Ariadne.Desktop in local coding-agent mode against <paramref name="model"/> on the OpenAI-compatible
    /// server at <paramref name="baseUrl"/>. The key goes through the environment so it is not in the process list.
    /// </summary>
    public static void Launch(string exe, string baseUrl, string apiKey, string model, string? folder)
    {
        var start = new ProcessStartInfo(exe)
        {
            UseShellExecute = false,
            WorkingDirectory = Path.GetDirectoryName(exe)!,
        };
        start.ArgumentList.Add("--local");
        start.ArgumentList.Add("--inference-api");
        start.ArgumentList.Add("completions");
        start.ArgumentList.Add("--inference-url");
        start.ArgumentList.Add(baseUrl.TrimEnd('/') + "/v1");
        start.ArgumentList.Add("--model");
        start.ArgumentList.Add(model);
        if (!string.IsNullOrWhiteSpace(folder))
        {
            start.ArgumentList.Add("--folder");
            start.ArgumentList.Add(folder);
        }
        if (!string.IsNullOrEmpty(apiKey))
        {
            start.Environment["ARIADNE_INFERENCE_KEY"] = apiKey;
        }
        Process.Start(start)?.Dispose();
    }
}
