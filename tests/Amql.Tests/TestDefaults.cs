using System.Runtime.CompilerServices;
using Amql.Inference;

namespace Amql.Tests;

/// <summary>Defaults for the whole test run. Many tests hold the GPU engine's logits to the
/// managed path's at f32 rounding, which reads the head as stored, so the engine keeps a
/// stored BF16 head here; the int8-head tests turn it on themselves.</summary>
internal static class TestDefaults
{
    [ModuleInitializer]
    internal static void Apply() => GpuEngine.Int8UntiedHead = false;
}
