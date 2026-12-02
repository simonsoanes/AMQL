using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Inference;

namespace Amql.Cli;

// ── gpus: the GPUs AMQL can run on ────────────────────────────────────────

internal static partial class Program
{
    /// <summary>
    /// <c>gpus [--json]</c>: every GPU the NVIDIA and AMD libraries see, the one
    /// AMQL uses by default (or the one <c>--gpu-device</c> / <c>AMQL_GPU_DEVICE</c>
    /// names), and why a library is not usable. AMQL Studio reads <c>--json</c>
    /// to offer the GPUs in its device choice.
    /// </summary>
    private static int Gpus(string[] args)
    {
        bool json = args.Contains("--json");
        if (args.FirstOrDefault(a => a != "--json") is { } unknown)
        {
            Console.Error.WriteLine($"error: gpus takes only --json (got {unknown})");
            return ExitUsage;
        }
        var devices = GpuRuntime.Discover();
        var byDefault = GpuRuntime.DefaultOf(devices);
        string? request = GpuRuntime.Requested;
        string? requestError = null;
        var chosen = request is null ? byDefault : GpuRuntime.Match(request, devices, out requestError);

        if (json)
        {
            var list = new JsonArray();
            foreach (var d in devices)
            {
                list.Add(new JsonObject
                {
                    ["id"] = d.Id,
                    ["vendor"] = GpuRuntime.VendorName(d.Vendor),
                    ["ordinal"] = d.Ordinal,
                    ["name"] = d.Name,
                    ["arch"] = d.Arch,
                    ["memory_bytes"] = d.TotalBytes,
                    ["integrated"] = d.Integrated,
                    ["pci_bus_id"] = d.PciBusId,
                    ["default"] = d == byDefault,
                    ["selected"] = d == chosen,
                });
            }
            var problems = new JsonObject();
            foreach (var vendor in new[] { GpuVendor.Nvidia, GpuVendor.Amd })
            {
                if (GpuRuntime.LibraryProblem(vendor) is { } problem)
                {
                    problems[GpuRuntime.VendorName(vendor)] = problem;
                }
            }
            var result = new JsonObject
            {
                ["gpus"] = list,
                ["default"] = byDefault?.Id,
                ["requested"] = request,
                ["selected"] = chosen?.Id,
                ["libraries"] = problems,
            };
            if (requestError is not null)
            {
                result["error"] = requestError;
            }
            Console.WriteLine(result.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
            return requestError is null ? ExitOk : ExitNegativeResult;
        }

        if (devices.Count == 0)
        {
            Console.WriteLine("No GPU found: AMQL runs on the CPU.");
        }
        foreach (var d in devices)
        {
            string mark = d == chosen ? (request is null ? "  (default)" : "  (selected)") : "";
            Console.WriteLine(d.Describe() + mark);
        }
        foreach (var vendor in new[] { GpuVendor.Nvidia, GpuVendor.Amd })
        {
            if (GpuRuntime.LibraryProblem(vendor) is { } problem && devices.All(d => d.Vendor != vendor))
            {
                Console.WriteLine($"{GpuRuntime.VendorName(vendor)}: {problem}");
            }
        }
        if (requestError is not null)
        {
            Console.Error.WriteLine(requestError);
            return ExitNegativeResult;
        }
        if (devices.Count > 1)
        {
            Console.WriteLine();
            Console.WriteLine("Choose another with --gpu-device <id> (or AMQL_GPU_DEVICE=<id>); --cpu runs without one.");
        }
        return ExitOk;
    }
}
