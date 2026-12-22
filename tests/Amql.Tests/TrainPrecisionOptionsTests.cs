using System.Reflection;
using System.Text.Json;
using Amql.Train;

namespace Amql.Tests;

public class TrainPrecisionOptionsTests
{
    private static TrainOptions Parse(TrainOptions? saved, params string[] args)
    {
        var program = typeof(Amql.Cli.CliHelp).Assembly.GetType("Amql.Cli.Program")!;
        var method = program.GetMethod("TrainOptionsFrom", BindingFlags.NonPublic | BindingFlags.Static)!;
        return (TrainOptions)method.Invoke(null, [(string[])["container", .. args], saved])!;
    }

    [Fact]
    public void Precision_Is_Fixed_And_Old_Checkpoints_Are_F32()
    {
        var old = JsonSerializer.Deserialize<TrainState>("{}")!.Options;
        Assert.Equal("f32", Parse(old).Precision);
        Assert.Equal("f32", Parse(null, "--precision", "f32", "--tf32").Precision);
        var options = Parse(null, "--precision", "bf16");
        var state = JsonSerializer.Deserialize<TrainState>(JsonSerializer.Serialize(new TrainState { Options = options }))!;
        Assert.Equal("bf16", Parse(state.Options).Precision);
        Assert.Equal("bf16", Parse(state.Options, "--precision", "bf16").Precision);
        foreach (var o in new[] { old, state.Options })
        {
            string other = o.Precision == "f32" ? "bf16" : "f32";
            var error = Assert.Throws<TargetInvocationException>(() => Parse(o, "--precision", other));
            Assert.Contains("--precision", error.InnerException!.Message);
        }
    }

    [Theory]
    [InlineData("--precision fp16", "--precision")]
    [InlineData("--precision f32 --precision bf16", "--precision")]
    [InlineData("--precision", "--precision")]
    [InlineData("--precision bf16 --device cpu", "--device cpu")]
    [InlineData("--precision bf16 --tf32", "--tf32")]
    [InlineData("--precision bf16 --dpo", "--dpo")]
    [InlineData("--precision bf16 --reward expect", "--reward")]
    [InlineData("--precision bf16 --nvfp4 native", "--nvfp4 native")]
    [InlineData("--precision bf16 --stream", "--stream")]
    [InlineData("--precision bf16 --tp-local 0,cpu", "--tp")]
    [InlineData("--precision bf16 --dp-local 0,cpu", "--dp")]
    [InlineData("--precision bf16 --optimizer rowan", "--optimizer")]
    [InlineData("--precision bf16 --optimizer-state bf16", "--optimizer-state")]
    [InlineData("--precision bf16 --train-rows new", "--train-rows")]
    [InlineData("--precision bf16 --classify rules.json", "--classify")]
    public void Refuses_By_Name(string args, string option)
    {
        var error = Assert.Throws<TargetInvocationException>(() => Parse(null, args.Split(' ')));
        Assert.Contains(option, error.InnerException!.Message);
        Assert.Contains("--precision", error.InnerException.Message);
    }
}
