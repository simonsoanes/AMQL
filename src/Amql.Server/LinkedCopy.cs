using System.Runtime.InteropServices;

namespace Amql.Server;

/// <summary>
/// A container copied without copying its weights: every file under <c>segments/</c> becomes a hard link to the same
/// data, every other file a real copy. Safe for what changes a copy afterwards, since a block drafter's attach and its
/// trained weights replace a segment, the index and the graph by writing a new file and moving it over the old name,
/// never by writing into one in place; the linked data is never opened for writing. Links need one filesystem: a
/// copy across two is refused, not made by copying tens of gigabytes.
/// </summary>
internal static class LinkedCopy
{
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true, EntryPoint = "CreateHardLinkW")]
    private static extern bool CreateHardLinkWindows(string newFile, string existing, IntPtr security);

    [DllImport("libc", SetLastError = true, EntryPoint = "link")]
    private static extern int LinkUnix(string existing, string newFile);

    /// <summary>Links <paramref name="file"/> as <paramref name="link"/>; false when this filesystem cannot.</summary>
    internal static bool TryLink(string file, string link)
    {
        try
        {
            return OperatingSystem.IsWindows() ? CreateHardLinkWindows(link, file, IntPtr.Zero) : LinkUnix(file, link) == 0;
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException)
        {
            return false;
        }
    }

    /// <summary>Copies <paramref name="from"/> to <paramref name="to"/> (which must not exist), linking its segments.
    /// Answers the bytes linked and copied. Throws <see cref="ApiException"/> 409 when a segment cannot be linked.</summary>
    internal static (long Linked, long Copied) Copy(string from, string to)
    {
        if (Directory.Exists(to))
        {
            throw new InvalidOperationException($"{to} exists already");
        }
        string partial = to + ".partial";
        if (Directory.Exists(partial))
        {
            Directory.Delete(partial, recursive: true);
        }
        long linked = 0, copied = 0;
        try
        {
            foreach (var file in Directory.EnumerateFiles(from, "*", SearchOption.AllDirectories))
            {
                string relative = Path.GetRelativePath(from, file);
                string target = Path.Combine(partial, relative);
                Directory.CreateDirectory(Path.GetDirectoryName(target)!);
                bool segment = relative.Replace('\\', '/').StartsWith("segments/", StringComparison.Ordinal) && !relative.EndsWith(".new", StringComparison.Ordinal);
                long bytes = new FileInfo(file).Length;
                if (segment)
                {
                    if (!TryLink(file, target))
                    {
                        throw new ApiException(409, $"'{relative}' of the served container cannot be linked into the run's folder (the training folder " +
                            "and the model store must be on one filesystem): a drafter run never copies the model's weights", code: "link_refused");
                    }
                    linked += bytes;
                }
                else
                {
                    File.Copy(file, target);
                    copied += bytes;
                }
            }
            Directory.Move(partial, to);
        }
        catch
        {
            if (Directory.Exists(partial))
            {
                Directory.Delete(partial, recursive: true);
            }
            throw;
        }
        return (linked, copied);
    }
}
