using Amql.Server;
using Xunit;

namespace Amql.Tests;

public class CallValueScannerTests
{
    private static CallValueScanner After(string text)
    {
        var s = new CallValueScanner();
        s.Feed(text);
        return s;
    }

    [Fact]
    public void A_Value_Being_Written_Is_Seen_A_Key_Is_Not()
    {
        Assert.False(After("""{"na""").InValue);
        var s = After("""{"name":"read_file","args":{"path":"src/Rec""");
        Assert.True(s.InValue);
        Assert.Equal("src/Rec", s.Value);
        Assert.False(After("""{"name":"read_file","args":{"path":"src/Recurrence.cs","for""").InValue);
        Assert.False(After("""{"path":"x"}""").InValue);
    }

    [Fact]
    public void Arrays_Hold_Values_And_Escapes_Do_Not_End_A_String()
    {
        var s = After("""{"edits":[{"op":"replace","anchor":"L5:9""");
        Assert.Equal("L5:9", s.Value);
        s = After("""{"lines":["a","b \"c""");
        Assert.True(s.InValue);
        Assert.Equal("b \\\"c", s.Value);
        Assert.False(After("""{"lines":["a","b"],""").InValue);
    }

    [Fact]
    public void Text_Outside_An_Object_Is_Ignored()
    {
        Assert.False(After("""run_build "quoted""").InValue);
        Assert.True(After("""run_build<|x|>{"target":".""").InValue);
    }
}
