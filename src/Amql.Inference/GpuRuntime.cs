using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Amql.Inference;

/// <summary>A GPU maker AMQL has a native library for.</summary>
public enum GpuVendor
{
    /// <summary>CUDA: <c>amql_cuda.dll</c> / <c>libamql_cuda.so</c>.</summary>
    Nvidia,
    /// <summary>HIP (ROCm): <c>amql_hip.dll</c> / <c>libamql_hip.so</c>.</summary>
    Amd,
}

/// <summary>One GPU, as its vendor's runtime numbers it.</summary>
/// <param name="Vendor">Whose runtime sees it.</param>
/// <param name="Ordinal">Its number in that runtime (CUDA's or HIP's device index).</param>
/// <param name="Name">The device's name, e.g. "AMD Radeon RX 6800S".</param>
/// <param name="Arch">sm_XY or gfxNNNN; empty from a library that predates the query.</param>
/// <param name="TotalBytes">Its memory; for an integrated GPU, what the runtime reports it may use.</param>
/// <param name="Integrated">True for a GPU that shares the CPU's memory (an APU, GB10).</param>
/// <param name="PciBusId">Its PCI address, where the runtime reports one.</param>
public sealed record GpuDeviceInfo(GpuVendor Vendor, int Ordinal, string Name, string Arch, long TotalBytes,
    bool Integrated, string PciBusId)
{
    /// <summary>The name <c>--gpu-device</c> and <c>AMQL_GPU_DEVICE</c> take: "nvidia:0", "amd:1".</summary>
    public string Id => $"{GpuRuntime.VendorName(Vendor)}:{Ordinal}";

    /// <summary>One line for a list: id, name, architecture, memory, kind.</summary>
    public string Describe()
    {
        var facts = new List<string>();
        if (Arch.Length > 0) facts.Add(Arch);
        if (TotalBytes > 0) facts.Add($"{TotalBytes / (double)(1L << 30):0.#} GiB");
        facts.Add(Integrated ? "integrated" : "dedicated");
        return $"{Id}  {Name} ({string.Join(", ", facts)})";
    }
}

/// <summary>
/// Which GPU this process computes on, and the native library that drives it.
///
/// AMQL has one native library per GPU maker with the same exports:
/// <c>amql_cuda</c> (NVIDIA, CUDA) and <c>amql_hip</c> (AMD, HIP). Every
/// P/Invoke names <c>amql_cuda</c>; a resolver registered for each assembly
/// that imports it hands back whichever library drives the chosen GPU, loaded
/// on first use, so nothing is loaded for a process that never touches a GPU.
///
/// The GPU is the one asked for with <c>--gpu-device</c> (or
/// <c>AMQL_GPU_DEVICE</c>): <c>nvidia</c>, <c>amd</c>, or one device such as
/// <c>amd:1</c> (<c>amql-cli gpus</c> lists them). Otherwise the default:
/// an NVIDIA GPU if there is one, else an AMD GPU, else the CPU; and of a
/// maker's GPUs, a dedicated one before an integrated one, then the one with
/// the most memory. The chosen device is made current on every thread that
/// calls into the library (<c>amql_gpu_set_device</c>).
/// </summary>
public static class GpuRuntime
{
    /// <summary>The import name every P/Invoke into a GPU library uses.</summary>
    public const string ImportName = "amql_cuda";

    private static readonly object Lock = new();
    private static string? _requested;
    private static bool _requestSet;
    private static bool _resolved;
    private static IntPtr _handle;
    private static GpuDeviceInfo? _selected;
    private static string? _failure;
    private static readonly Dictionary<GpuVendor, LoadedLibrary?> Libraries = new();
    private static readonly HashSet<Assembly> Registered = new();

    private sealed record LoadedLibrary(IntPtr Handle, IReadOnlyList<GpuDeviceInfo> Devices, string? Failure);

    // A library on purpose: its P/Invokes must resolve before any of them runs, whoever calls first.
#pragma warning disable CA2255
    [ModuleInitializer]
    internal static void RegisterThisAssembly() => Register(typeof(GpuRuntime).Assembly);
#pragma warning restore CA2255

    /// <summary>Routes <paramref name="assembly"/>'s <c>amql_cuda</c> imports to
    /// the chosen GPU's library. Each assembly that imports it calls this once,
    /// from a module initializer, before its first native call.</summary>
    public static void Register(Assembly assembly)
    {
        lock (Lock)
        {
            if (!Registered.Add(assembly))
            {
                return;
            }
        }
        NativeLibrary.SetDllImportResolver(assembly, (name, _, _) =>
        {
            if (name != ImportName)
            {
                return IntPtr.Zero;
            }
            // No GPU chosen: fail the import with the reason, rather than let the
            // default probing load amql_cuda for a GPU that was not chosen.
            IntPtr handle = Resolve();
            return handle != IntPtr.Zero ? handle : throw new DllNotFoundException(Failure ?? "no GPU");
        });
    }

    /// <summary>
    /// The GPU asked for: "nvidia", "amd", a device ("amd:1", "nvidia:0"), or
    /// null for the default. Set it before the first native call (the CLI does
    /// for <c>--gpu-device</c>); unset, it is <c>AMQL_GPU_DEVICE</c>.
    /// </summary>
    public static string? Requested
    {
        get
        {
            lock (Lock)
            {
                return _requestSet ? _requested : Environment.GetEnvironmentVariable("AMQL_GPU_DEVICE") is { Length: > 0 } env ? env.Trim() : null;
            }
        }
        set
        {
            lock (Lock)
            {
                if (_resolved)
                {
                    throw new InvalidOperationException("the GPU is already chosen: --gpu-device must come before any GPU work");
                }
                _requested = string.IsNullOrWhiteSpace(value) ? null : value.Trim();
                _requestSet = true;
            }
        }
    }

    /// <summary>The GPU this process uses, once a native call has chosen it; null for none (or before).</summary>
    public static GpuDeviceInfo? Selected
    {
        get
        {
            lock (Lock)
            {
                return _selected;
            }
        }
    }

    /// <summary>The GPU this process uses, choosing it now if no native call has yet; null for the CPU.</summary>
    public static GpuDeviceInfo? Choose()
    {
        Resolve();
        return Selected;
    }

    /// <summary>Why no GPU was chosen, in words for the user; null when one was (or before).</summary>
    public static string? Failure
    {
        get
        {
            lock (Lock)
            {
                return _failure;
            }
        }
    }

    /// <summary>Every GPU either library can see, NVIDIA's first. Loads both
    /// libraries where present (each initialises its maker's runtime), so call
    /// it to list devices, not on every start.</summary>
    public static IReadOnlyList<GpuDeviceInfo> Discover()
    {
        lock (Lock)
        {
            var all = new List<GpuDeviceInfo>();
            foreach (var vendor in new[] { GpuVendor.Nvidia, GpuVendor.Amd })
            {
                if (Load(vendor) is { } lib)
                {
                    all.AddRange(lib.Devices);
                }
            }
            return all;
        }
    }

    /// <summary>Why a maker's library could not be used (absent, or its runtime
    /// would not start), after <see cref="Discover"/>; null when it loaded.</summary>
    public static string? LibraryProblem(GpuVendor vendor)
    {
        lock (Lock)
        {
            return Libraries.TryGetValue(vendor, out var lib) ? lib?.Failure : null;
        }
    }

    /// <summary>The device the default would choose from <paramref name="devices"/>:
    /// NVIDIA before AMD, dedicated before integrated, then the most memory.</summary>
    public static GpuDeviceInfo? DefaultOf(IEnumerable<GpuDeviceInfo> devices) =>
        devices.OrderBy(d => d.Vendor)
               .ThenBy(d => d.Integrated)
               .ThenByDescending(d => d.TotalBytes)
               .ThenBy(d => d.Ordinal)
               .FirstOrDefault();

    /// <summary>"nvidia" or "amd".</summary>
    public static string VendorName(GpuVendor vendor) => vendor == GpuVendor.Nvidia ? "nvidia" : "amd";

    /// <summary>The device <paramref name="request"/> names in <paramref name="devices"/>, or an error.</summary>
    public static GpuDeviceInfo? Match(string request, IReadOnlyList<GpuDeviceInfo> devices, out string? error)
    {
        error = null;
        string r = request.Trim().ToLowerInvariant();
        string vendorPart = r, ordinalPart = "";
        int colon = r.IndexOf(':');
        if (colon >= 0)
        {
            vendorPart = r[..colon];
            ordinalPart = r[(colon + 1)..];
        }
        GpuVendor? vendor = vendorPart switch
        {
            "nvidia" or "cuda" => GpuVendor.Nvidia,
            "amd" or "hip" or "rocm" => GpuVendor.Amd,
            _ => null,
        };
        if (vendor is null)
        {
            error = $"--gpu-device '{request}' is not a GPU: give nvidia, amd, or one of {ListIds(devices)}";
            return null;
        }
        var ofVendor = devices.Where(d => d.Vendor == vendor).ToList();
        if (ordinalPart.Length == 0)
        {
            var best = DefaultOf(ofVendor);
            if (best is null) error = $"--gpu-device {request}: no {VendorName(vendor.Value).ToUpperInvariant()} GPU found ({ListIds(devices)})";
            return best;
        }
        if (!int.TryParse(ordinalPart, out int ordinal) || ofVendor.FirstOrDefault(d => d.Ordinal == ordinal) is not { } device)
        {
            error = $"--gpu-device {request}: no such GPU ({ListIds(devices)})";
            return null;
        }
        return device;
    }

    private static string ListIds(IReadOnlyList<GpuDeviceInfo> devices) =>
        devices.Count == 0 ? "none found" : "found: " + string.Join(", ", devices.Select(d => d.Id));

    /// <summary>Chooses the GPU (once) and returns its library's handle, for the resolver.</summary>
    private static IntPtr Resolve()
    {
        lock (Lock)
        {
            if (_resolved)
            {
                return _handle;
            }
            _resolved = true;
            string? request = _requestSet ? _requested
                : Environment.GetEnvironmentVariable("AMQL_GPU_DEVICE") is { Length: > 0 } env ? env.Trim() : null;
            GpuDeviceInfo? choice;
            if (request is null)
            {
                // The default, loading AMD's library only when NVIDIA's has no GPU.
                choice = DefaultOf(Load(GpuVendor.Nvidia)?.Devices ?? []) ?? DefaultOf(Load(GpuVendor.Amd)?.Devices ?? []);
                if (choice is null)
                {
                    _failure = "no GPU found: " + string.Join("; ", new[] { GpuVendor.Nvidia, GpuVendor.Amd }
                        .Select(v => $"{VendorName(v)}: {Libraries.GetValueOrDefault(v)?.Failure ?? "no device"}"));
                }
            }
            else
            {
                var devices = new List<GpuDeviceInfo>();
                foreach (var vendor in new[] { GpuVendor.Nvidia, GpuVendor.Amd })
                {
                    devices.AddRange(Load(vendor)?.Devices ?? []);
                }
                choice = Match(request, devices, out _failure);
            }
            if (choice is null)
            {
                return IntPtr.Zero;
            }
            var lib = Libraries[choice.Vendor]!;
            if (NativeLibrary.TryGetExport(lib.Handle, "amql_gpu_set_device", out var setDevice))
            {
                int rc;
                unsafe
                {
                    rc = ((delegate* unmanaged<int, int>)setDevice)(choice.Ordinal);
                }
                if (rc != 0)
                {
                    _failure = $"{choice.Id} could not be selected (code {rc})";
                    return IntPtr.Zero;
                }
            }
            else if (choice.Ordinal != 0)
            {
                _failure = $"{choice.Id}: this {LibraryFile(choice.Vendor)} predates device selection; rebuild it";
                return IntPtr.Zero;
            }
            _selected = choice;
            _handle = lib.Handle;
            return _handle;
        }
    }

    /// <summary>The library's file name on this OS.</summary>
    public static string LibraryFile(GpuVendor vendor)
    {
        string stem = vendor == GpuVendor.Nvidia ? "amql_cuda" : "amql_hip";
        return OperatingSystem.IsWindows() ? stem + ".dll" : OperatingSystem.IsMacOS() ? "lib" + stem + ".dylib" : "lib" + stem + ".so";
    }

    /// <summary>Loads a maker's library (once) and lists its devices; null when absent.</summary>
    private static LoadedLibrary? Load(GpuVendor vendor)
    {
        if (Libraries.TryGetValue(vendor, out var known))
        {
            return known;
        }
        LoadedLibrary? result;
        string file = LibraryFile(vendor);
        string? path = new[] { AppContext.BaseDirectory, Path.GetDirectoryName(typeof(GpuRuntime).Assembly.Location) }
            .Where(d => !string.IsNullOrEmpty(d))
            .Select(d => Path.Combine(d!, file))
            .FirstOrDefault(File.Exists);
        if (path is null)
        {
            result = new LoadedLibrary(IntPtr.Zero, [], $"{file} not installed");
        }
        else
        {
            if (vendor == GpuVendor.Amd)
            {
                PrepareHipRuntime();
            }
            if (!NativeLibrary.TryLoad(path, out var handle))
            {
                result = new LoadedLibrary(IntPtr.Zero, [], vendor == GpuVendor.Amd
                    ? $"{file} would not load: install the AMD HIP SDK (Windows) or ROCm (Linux), which provide hipBLAS and hipSOLVER"
                    : $"{file} would not load: install the NVIDIA driver and the CUDA runtime it was built against");
            }
            else if (BackendOf(handle) is { } backend && backend != (vendor == GpuVendor.Nvidia ? "cuda" : "hip"))
            {
                // An AMD build left under NVIDIA's name (or the other way round) by an older build script.
                NativeLibrary.Free(handle);
                result = new LoadedLibrary(IntPtr.Zero, [], $"{file} is a {backend} build: delete it and rebuild with "
                    + (vendor == GpuVendor.Nvidia ? "native/amql_cuda/build-cuda" : "native/amql_cuda/build-hip"));
            }
            else
            {
                var devices = Enumerate(vendor, handle);
                result = new LoadedLibrary(handle, devices, devices.Count == 0 ? "no device (or no driver)" : null);
            }
        }
        Libraries[vendor] = result;
        return result.Handle == IntPtr.Zero ? null : result;
    }

    /// <summary>"cuda" or "hip", from the library's own <c>amql_gpu_backend</c>; null when it predates it.</summary>
    private static unsafe string? BackendOf(IntPtr handle) =>
        NativeLibrary.TryGetExport(handle, "amql_gpu_backend", out var fn)
            ? Marshal.PtrToStringUTF8((IntPtr)((delegate* unmanaged<byte*>)fn)())
            : null;

    private static unsafe List<GpuDeviceInfo> Enumerate(GpuVendor vendor, IntPtr handle)
    {
        var devices = new List<GpuDeviceInfo>();
        try
        {
            if (!NativeLibrary.TryGetExport(handle, "amql_gpu_device_count", out var countFn) ||
                !NativeLibrary.TryGetExport(handle, "amql_gpu_device_info", out var infoFn))
            {
                // A library from before device listing: one device, the runtime's default.
                if (NativeLibrary.TryGetExport(handle, "amql_cuda_available", out var available) &&
                    ((delegate* unmanaged<int>)available)() == 1)
                {
                    devices.Add(new GpuDeviceInfo(vendor, 0, vendor == GpuVendor.Nvidia ? "NVIDIA GPU" : "AMD GPU", "", 0, false, ""));
                }
                return devices;
            }
            int count = ((delegate* unmanaged<int>)countFn)();
            var info = (delegate* unmanaged<int, byte*, int, byte*, int, long*, int*, byte*, int, int>)infoFn;
            byte* name = stackalloc byte[256];
            byte* arch = stackalloc byte[64];
            byte* pci = stackalloc byte[64];
            for (int i = 0; i < count; i++)
            {
                long total = 0;
                int integrated = 0;
                if (info(i, name, 256, arch, 64, &total, &integrated, pci, 64) != 0)
                {
                    continue;
                }
                devices.Add(new GpuDeviceInfo(vendor, i,
                    Marshal.PtrToStringUTF8((IntPtr)name)?.Trim() ?? "",
                    Marshal.PtrToStringUTF8((IntPtr)arch) ?? "",
                    total, integrated != 0,
                    Marshal.PtrToStringUTF8((IntPtr)pci) ?? ""));
            }
        }
        catch (Exception e) when (e is not OutOfMemoryException)
        {
            // A runtime that cannot start lists nothing.
        }
        return devices;
    }

    /// <summary>
    /// On Windows the HIP SDK's libraries (hipBLAS, hipSOLVER, rocBLAS and its
    /// kernel files) stay in the SDK: its bin folder goes on this process's
    /// search path before amql_hip.dll loads, and its two direct imports are
    /// loaded from there. On Linux the library carries ROCm's path itself.
    /// </summary>
    private static void PrepareHipRuntime()
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }
        string? root = Environment.GetEnvironmentVariable("HIP_PATH");
        if (string.IsNullOrEmpty(root) || !Directory.Exists(root))
        {
            string rocm = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles), "AMD", "ROCm");
            root = Directory.Exists(rocm)
                ? Directory.GetDirectories(rocm).OrderByDescending(d => Version.TryParse(Path.GetFileName(d), out var v) ? v : new Version()).FirstOrDefault()
                : null;
        }
        if (root is null)
        {
            return;
        }
        string bin = Path.Combine(root, "bin");
        if (!Directory.Exists(bin))
        {
            return;
        }
        string pathVar = Environment.GetEnvironmentVariable("PATH") ?? "";
        if (!pathVar.Split(Path.PathSeparator).Any(p => string.Equals(p.TrimEnd('\\'), bin.TrimEnd('\\'), StringComparison.OrdinalIgnoreCase)))
        {
            Environment.SetEnvironmentVariable("PATH", bin + Path.PathSeparator + pathVar);
        }
        foreach (string dll in new[] { "hipblas.dll", "hipsolver.dll" })
        {
            string full = Path.Combine(bin, dll);
            if (File.Exists(full))
            {
                NativeLibrary.TryLoad(full, out _);
            }
        }
    }

    /// <summary>The test seam: forget the choice so the next native call chooses again.
    /// Loaded libraries stay loaded (a runtime cannot be unloaded safely).</summary>
    internal static void ResetChoice()
    {
        lock (Lock)
        {
            _resolved = false;
            _handle = IntPtr.Zero;
            _selected = null;
            _failure = null;
            _requested = null;
            _requestSet = false;
        }
    }
}
