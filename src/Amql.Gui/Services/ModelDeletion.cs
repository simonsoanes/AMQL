using System.IO;
using System.Runtime.InteropServices;

namespace Amql.Gui.Services;

/// <summary>
/// Deleting a model's container from disk, for both the window and the text UI.
/// <see cref="Prepare"/> says what would go and why it might be unwise; the
/// caller shows that and asks; <see cref="Delete"/> does it. On Windows a local
/// folder goes to the Recycle Bin; a folder on a network share (or any folder on
/// Linux) cannot, so it is deleted for good and the caller asks for the model's
/// name to be typed first.
/// </summary>
public static class ModelDeletion
{
    public sealed record Plan(
        string Path,
        string Name,
        long Bytes,
        int Files,
        bool Permanent,
        /// <summary>Why it must not be deleted now; null when it may.</summary>
        string? Blocker,
        IReadOnlyList<string> Warnings);

    public static Plan Prepare(string path, AppSettings settings)
    {
        string full = System.IO.Path.GetFullPath(path).TrimEnd('\\', '/');
        string name = System.IO.Path.GetFileName(full);
        long bytes = 0;
        int files = 0;
        // Only a container is counted: a folder that will be refused anyway may be huge.
        if (File.Exists(System.IO.Path.Combine(full, "index.json")))
        {
            try
            {
                foreach (var f in new DirectoryInfo(full).EnumerateFiles("*", SearchOption.AllDirectories))
                {
                    bytes += f.Length;
                    files++;
                }
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
            }
        }

        string? blocker = null;
        if (!Directory.Exists(full))
        {
            blocker = "The folder no longer exists.";
        }
        else if (!File.Exists(System.IO.Path.Combine(full, "index.json")))
        {
            blocker = "That folder is not a container (it has no index.json), so AMQL Studio will not delete it.";
        }
        else if (System.IO.Path.GetPathRoot(full) is { } root && string.Equals(root.TrimEnd('\\', '/'), full, StringComparison.OrdinalIgnoreCase))
        {
            blocker = "That is the root of a drive.";
        }
        else if (settings.ModelFolders.Any(f => Same(f, full)))
        {
            blocker = "That folder is one of the folders AMQL Studio searches. Remove it from the list instead.";
        }
        else if (LoadedByServer(full, settings))
        {
            blocker = "The server is running with this model loaded. Stop the server first.";
        }

        bool permanent = !OperatingSystem.IsWindows() || IsNetworkPath(full);
        var warnings = new List<string>
        {
            $"This deletes the folder {full} and all {files:N0} files in it ({Format(bytes)}).",
            permanent
                ? OperatingSystem.IsWindows()
                    ? "It is on a network share, so it cannot go to the Recycle Bin: it is deleted for good and cannot be undone. Other machines that load models from this share will lose it too."
                    : "There is no Recycle Bin here: it is deleted for good and cannot be undone."
                : "It goes to the Recycle Bin. If it is too large for the Recycle Bin, Windows asks before deleting it for good.",
        };
        if (settings.Server.Models.Any(m => Same(m.Path, full)))
        {
            warnings.Add("It is in the server's list of models, with its settings; it will be taken off the list.");
        }
        if (ServerController.Instance.State == ServerState.External)
        {
            warnings.Add("A server AMQL Studio did not start is running; make sure it is not using this model.");
        }
        if (Directory.Exists(full) && Directory.EnumerateFiles(full, "*.originals.bin", SearchOption.TopDirectoryOnly).Any())
        {
            warnings.Add("It holds the original bytes of a baked weight patch; without them the bake cannot be undone.");
        }
        return new Plan(full, name, bytes, files, permanent, blocker, warnings);
    }

    /// <summary>Deletes the container, then forgets it in the settings.</summary>
    public static void Delete(Plan plan, AppSettings settings)
    {
        if (plan.Blocker is not null)
        {
            throw new InvalidOperationException(plan.Blocker);
        }
        if (plan.Permanent)
        {
            Directory.Delete(plan.Path, recursive: true);
        }
        else
        {
            Recycle(plan.Path);
        }
        Forget(plan.Path, settings);
    }

    /// <summary>Takes a model off the added-models list and the server's list.</summary>
    public static void Forget(string path, AppSettings settings)
    {
        settings.ExtraModels.RemoveAll(p => Same(p, path));
        settings.Server.Models.RemoveAll(m => Same(m.Path, path));
        settings.Save();
    }

    /// <summary>True while the server AMQL Studio started may have this model open: it was started with it, or it is ticked to load.</summary>
    internal static bool LoadedByServer(string full, AppSettings settings)
    {
        var server = ServerController.Instance;
        if (server.State is not (ServerState.Running or ServerState.Starting or ServerState.Stopping))
        {
            return false;
        }
        string Norm(string s) => s.Replace('/', '\\');
        return Norm(server.LastCommandLine).Contains(Norm(full), StringComparison.OrdinalIgnoreCase)
               || settings.Server.Models.Any(m => m.Enabled && Same(m.Path, full));
    }

    public static bool IsNetworkPath(string full)
    {
        if (full.StartsWith(@"\\", StringComparison.Ordinal) || full.StartsWith("//", StringComparison.Ordinal))
        {
            return true;
        }
        try
        {
            return System.IO.Path.GetPathRoot(full) is { Length: > 0 } root && new DriveInfo(root).DriveType == DriveType.Network;
        }
        catch (Exception e) when (e is ArgumentException or IOException)
        {
            return false;
        }
    }

    internal static bool Same(string a, string b)
    {
        try
        {
            return string.Equals(System.IO.Path.GetFullPath(a).TrimEnd('\\', '/'), System.IO.Path.GetFullPath(b).TrimEnd('\\', '/'),
                StringComparison.OrdinalIgnoreCase);
        }
        catch (Exception e) when (e is ArgumentException or NotSupportedException or PathTooLongException)
        {
            return false;
        }
    }

    public static string Format(long bytes) => bytes switch
    {
        >= 1L << 30 => $"{bytes / (double)(1L << 30):F1} GB",
        >= 1L << 20 => $"{bytes / (double)(1L << 20):F1} MB",
        _ => $"{bytes / 1024.0:F0} KB",
    };

    // ── the Recycle Bin (Windows) ───────────────────────────────────────────

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    private struct ShFileOpStruct
    {
        public IntPtr Hwnd;
        public uint Func;
        public string From;
        public string? To;
        public ushort Flags;
        public int AnyOperationsAborted;
        public IntPtr NameMappings;
        public string? ProgressTitle;
    }

    [DllImport("shell32.dll", CharSet = CharSet.Unicode)]
    private static extern int SHFileOperation(ref ShFileOpStruct op);

    private const uint FoDelete = 0x0003;
    private const ushort FofNoConfirmation = 0x0010, FofAllowUndo = 0x0040, FofWantNukeWarning = 0x4000;

    private static void Recycle(string path)
    {
        var op = new ShFileOpStruct
        {
            Func = FoDelete,
            From = path + "\0\0",
            Flags = (ushort)(FofAllowUndo | FofNoConfirmation | FofWantNukeWarning),
        };
        int result = SHFileOperation(ref op);
        if (op.AnyOperationsAborted != 0)
        {
            throw new OperationCanceledException("The delete was cancelled.");
        }
        if (result != 0)
        {
            throw new IOException($"Windows could not move {path} to the Recycle Bin (error {result}).");
        }
    }
}
