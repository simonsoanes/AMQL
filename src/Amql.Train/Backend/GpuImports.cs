using System.Runtime.CompilerServices;
using Amql.Inference;

namespace Amql.Train;

/// <summary>Routes this assembly's <c>amql_cuda</c> imports to the chosen GPU's
/// library (NVIDIA's or AMD's), as <see cref="GpuRuntime"/> does for its own.</summary>
internal static class GpuImports
{
    // A library on purpose: its P/Invokes must resolve before any of them runs, whoever calls first.
#pragma warning disable CA2255
    [ModuleInitializer]
    internal static void Register() => GpuRuntime.Register(typeof(GpuImports).Assembly);
#pragma warning restore CA2255
}
