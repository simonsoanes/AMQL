using System.Collections.Concurrent;

namespace Amql.Server;

/// <summary>
/// One gate a run: the uploads into its input and its start take it, so a file cannot be replaced while a run is
/// started from it (or after: a started run is going, and an upload to a going run is refused). An upload holds an
/// upload count while it streams (not the lock); a start is refused while any upload is in flight, and an upload is
/// refused while a start holds the gate or the run is going.
/// </summary>
internal static class RunGates
{
    internal sealed class Gate
    {
        public int Uploads;
        public bool Starting;
    }

    private static readonly ConcurrentDictionary<string, Gate> Gates = new(StringComparer.Ordinal);

    private static Gate Of(string key) => Gates.GetOrAdd(key, _ => new Gate());

    /// <summary>An upload into run <paramref name="key"/>: refused (409) when it is going or starting; disposing ends it.</summary>
    public static IDisposable Upload(string key, Func<bool> going, string name)
    {
        var gate = Of(key);
        lock (gate)
        {
            if (gate.Starting || going())
            {
                throw new ApiException(409, $"run '{name}' is going or starting; its files cannot change", code: "training_busy");
            }
            gate.Uploads++;
        }
        return new Release(() =>
        {
            lock (gate)
            {
                gate.Uploads--;
            }
        });
    }

    /// <summary>Runs <paramref name="start"/> holding run <paramref name="key"/>'s gate: refused (409) while an upload
    /// into it is in flight. What <paramref name="start"/> checks of the inputs holds when it launches.</summary>
    public static T Start<T>(string key, string name, Func<T> start)
    {
        var gate = Of(key);
        lock (gate)
        {
            if (gate.Uploads > 0)
            {
                throw new ApiException(409, $"run '{name}' is still receiving a file: start it when the upload is done", code: "upload_in_progress");
            }
            gate.Starting = true;
            try
            {
                return start();
            }
            finally
            {
                gate.Starting = false;
            }
        }
    }

    private sealed class Release(Action release) : IDisposable
    {
        private int _done;

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _done, 1) == 0)
            {
                release();
            }
        }
    }
}
