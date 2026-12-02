using Amql.Inference;

namespace Amql.Tests;

/// <summary>Which GPU AMQL picks by default, and what <c>--gpu-device</c> names.</summary>
public sealed class GpuRuntimeTests
{
    private static GpuDeviceInfo Gpu(GpuVendor vendor, int ordinal, long gib, bool integrated = false) =>
        new(vendor, ordinal, $"{vendor} {ordinal}", vendor == GpuVendor.Amd ? "gfx1032" : "sm_120", gib << 30, integrated, "");

    // An AMD laptop: an APU listed first, then the Radeon.
    private static readonly GpuDeviceInfo AmdApu = Gpu(GpuVendor.Amd, 0, 4, integrated: true);
    private static readonly GpuDeviceInfo AmdRadeon = Gpu(GpuVendor.Amd, 1, 8);
    private static readonly GpuDeviceInfo NvidiaSmall = Gpu(GpuVendor.Nvidia, 0, 8);
    private static readonly GpuDeviceInfo NvidiaBig = Gpu(GpuVendor.Nvidia, 1, 32);

    [Fact]
    public void Nvidia_Comes_Before_Amd()
    {
        Assert.Equal(NvidiaSmall, GpuRuntime.DefaultOf([AmdRadeon, AmdApu, NvidiaSmall]));
    }

    [Fact]
    public void A_Dedicated_Gpu_Comes_Before_An_Integrated_One_Whatever_The_Order()
    {
        Assert.Equal(AmdRadeon, GpuRuntime.DefaultOf([AmdApu, AmdRadeon]));
        var bigApu = Gpu(GpuVendor.Amd, 0, 64, integrated: true);
        Assert.Equal(AmdRadeon, GpuRuntime.DefaultOf([bigApu, AmdRadeon]));
    }

    [Fact]
    public void Then_The_Most_Memory()
    {
        Assert.Equal(NvidiaBig, GpuRuntime.DefaultOf([NvidiaSmall, NvidiaBig]));
    }

    [Fact]
    public void No_Gpu_Means_None()
    {
        Assert.Null(GpuRuntime.DefaultOf([]));
    }

    [Theory]
    [InlineData("amd:0", 0)]
    [InlineData("AMD:1", 1)]
    [InlineData(" hip:1 ", 1)]
    [InlineData("rocm:0", 0)]
    public void An_Id_Names_One_Device(string request, int ordinal)
    {
        var all = new[] { NvidiaSmall, AmdApu, AmdRadeon };
        var got = GpuRuntime.Match(request, all, out string? error);
        Assert.Null(error);
        Assert.Equal(GpuVendor.Amd, got!.Vendor);
        Assert.Equal(ordinal, got.Ordinal);
    }

    [Fact]
    public void A_Maker_Alone_Means_Its_Preferred_Gpu()
    {
        var all = new[] { NvidiaSmall, NvidiaBig, AmdApu, AmdRadeon };
        Assert.Equal(AmdRadeon, GpuRuntime.Match("amd", all, out _));
        Assert.Equal(NvidiaBig, GpuRuntime.Match("nvidia", all, out _));
        Assert.Equal(NvidiaBig, GpuRuntime.Match("cuda", all, out _));
    }

    [Theory]
    [InlineData("amd:2")]
    [InlineData("amd:x")]
    [InlineData("nvidia")]
    [InlineData("intel")]
    public void A_Gpu_That_Is_Not_There_Is_An_Error_That_Lists_What_Is(string request)
    {
        var got = GpuRuntime.Match(request, [AmdApu, AmdRadeon], out string? error);
        Assert.Null(got);
        Assert.NotNull(error);
        Assert.Contains("amd:0, amd:1", error);
    }

    [Fact]
    public void Ids_And_Descriptions()
    {
        Assert.Equal("amd:1", AmdRadeon.Id);
        Assert.Equal("nvidia:0", NvidiaSmall.Id);
        Assert.Equal("amd:0  Amd 0 (gfx1032, 4 GiB, integrated)", AmdApu.Describe());
    }

    [Fact]
    public void Each_Maker_Has_Its_Own_Library()
    {
        string nvidia = GpuRuntime.LibraryFile(GpuVendor.Nvidia);
        string amd = GpuRuntime.LibraryFile(GpuVendor.Amd);
        Assert.Contains("amql_cuda", nvidia);
        Assert.Contains("amql_hip", amd);
    }
}
