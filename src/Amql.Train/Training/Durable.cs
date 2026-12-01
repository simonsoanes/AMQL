namespace Amql.Train;

/// <summary>
/// Renames and deletes of checkpoint files that ride out the brief locks Windows
/// puts on files just written (a virus scanner or the indexer reading a fresh
/// multi-GiB file is the usual holder). Each is retried for about half a minute
/// before the error is let through.
/// </summary>
internal static class Durable
{
    private static void Retry(Action action)
    {
        int delay = 100;
        for (int attempt = 0; ; attempt++)
        {
            try
            {
                action();
                return;
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException && attempt < 12)
            {
                Thread.Sleep(delay);
                delay = Math.Min(delay * 2, 5000);
            }
        }
    }

    public static void MoveDirectory(string from, string to) => Retry(() => Directory.Move(from, to));

    public static void MoveFile(string from, string to) => Retry(() => File.Move(from, to, overwrite: true));

    public static void DeleteDirectory(string path) => Retry(() =>
    {
        if (Directory.Exists(path))
        {
            Directory.Delete(path, recursive: true);
        }
    });
}
