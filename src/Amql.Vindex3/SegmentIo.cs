using Amql.Cluster.Storage;

namespace Amql.Vindex3;

/// <summary>
/// Whether a read is a one-shot load or may be repeated during generation;
/// the caller says which, and that decides the route.
/// </summary>
public enum SegmentRead
{
    /// <summary>The bytes may be read again (lean and disk working sets, row
    /// gathers, streamed products, anything evicted and re-read): through the
    /// memory map, so the page cache serves the re-reads.</summary>
    Repeated,

    /// <summary>Read once and then held (the device engine's upload, a resident
    /// matrix, a training parameter): through the storage engine, unbuffered,
    /// when <see cref="SegmentIo.Direct"/> is on.</summary>
    Once,
}

/// <summary>
/// How tensor payloads leave the disk. One-shot loads (<see cref="SegmentRead.Once"/>,
/// and every read into native or GPU memory) go through Amql.Cluster's storage
/// engine: unbuffered, many requests in flight on the kernel queue (Windows
/// IoRing, io_uring), the drive writing into the destination itself where
/// alignment allows and through pinned slots where it does not; a destination
/// in GPU memory is filled without the bytes passing through a managed array.
/// Repeated reads (<see cref="SegmentRead.Repeated"/>, <see cref="SegmentFile.ReadInto"/>)
/// copy from the memory map, which is made on first use only: on Windows an
/// open map or cached handle slows every unbuffered read of the file, so a
/// plain device-engine load never makes one. <c>AMQL_SEGMENT_IO=mmap</c> maps
/// every segment on open and copies every read out of the map, as before.
/// </summary>
public static class SegmentIo
{
    private static int _mapsOpened;

    /// <summary>Segments this process has memory-mapped (for checks and logs).</summary>
    public static int MapsOpened => Volatile.Read(ref _mapsOpened);

    internal static void CountMap() => Interlocked.Increment(ref _mapsOpened);

    private static int _directOpened;

    /// <summary>Segments this process has opened unbuffered (for checks and logs).</summary>
    public static int DirectOpened => Volatile.Read(ref _directOpened);

    internal static void CountDirect() => Interlocked.Increment(ref _directOpened);

    /// <summary>False when <c>AMQL_SEGMENT_IO=mmap</c>: every read copies from the memory map.</summary>
    public static bool Direct { get; set; } =
        Environment.GetEnvironmentVariable("AMQL_SEGMENT_IO")?.Trim().ToLowerInvariant() is not ("mmap" or "0" or "off");

    /// <summary>Bytes a widening read (BF16/F16/F32 to f32 on the host) takes
    /// from the drive per request before widening them on every core.</summary>
    public static long WidenBlockBytes { get; set; } = 64L << 20;

    // 16 slots of 8 MiB: enough requests in flight for a model of ~1 MB
    // expert matrices (each read holds a slot) without losing large reads' rate.
    private static readonly Lazy<StorageEngine> Shared = new(() =>
        new StorageEngine(new StorageOptions { QueueDepth = 32, ChunkBytes = 4 << 20, StagingBytes = 8 << 20, StagingSlots = 16 }));

    internal static StorageEngine Engine => Shared.Value;

    /// <summary>The path reads take, for logs: the kernel queue's name, or "mmap".</summary>
    public static string Describe() => Direct ? $"unbuffered via {Engine.HostPath}" : "mmap";
}
