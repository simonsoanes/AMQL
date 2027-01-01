namespace Amql.Cli;

/// <summary>
/// A lock on the GPU shared by the jobs that ask for it: a directory made for a job's life, holding <c>owner.txt</c>
/// (what holds it, the process and when). Making it fails when it exists, so only one job holds it; it is removed
/// when the job ends. Null path: no lock.
/// </summary>
internal sealed class GpuLockDirectory : IDisposable
{
    private readonly string _dir;

    private GpuLockDirectory(string dir) => _dir = dir;

    public static GpuLockDirectory? Take(string? dir, string owner)
    {
        if (dir is null)
        {
            return null;
        }
        dir = Path.GetFullPath(dir);
        Directory.CreateDirectory(Path.GetDirectoryName(dir)!);
        if (Directory.Exists(dir))
        {
            string holder = File.Exists(Path.Combine(dir, "owner.txt")) ? File.ReadAllText(Path.Combine(dir, "owner.txt")).Trim() : "no owner.txt";
            throw new CliException($"the GPU lock {dir} is held: {holder}");
        }
        // Made under a name of its own, then moved to the lock's: the move fails when another job made it first.
        string mine = $"{dir}.{Environment.ProcessId}.new";
        Directory.CreateDirectory(mine);
        File.WriteAllText(Path.Combine(mine, "owner.txt"), $"{owner} (process {Environment.ProcessId}, {DateTime.Now:yyyy-MM-dd HH:mm:ss})");
        try
        {
            Directory.Move(mine, dir);
        }
        catch (IOException)
        {
            Directory.Delete(mine, recursive: true);
            throw new CliException($"the GPU lock {dir} was taken by another job just now");
        }
        return new GpuLockDirectory(dir);
    }

    public void Dispose()
    {
        try
        {
            Directory.Delete(_dir, recursive: true);
        }
        catch (IOException)
        {
        }
    }
}
