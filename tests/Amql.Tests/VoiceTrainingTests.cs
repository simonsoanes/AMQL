using Amql.Server;

namespace Amql.Tests;

public class VoiceTrainingTests
{
    private const int Rate = 24000;

    /// <summary>A tone for <paramref name="seconds"/>.</summary>
    private static float[] Tone(double seconds, float level = 0.3f) =>
        Enumerable.Range(0, (int)(seconds * Rate)).Select(i => level * MathF.Sin(i * 2 * MathF.PI * 200 / Rate)).ToArray();

    private static float[] Silence(double seconds) => new float[(int)(seconds * Rate)];

    [Fact]
    public void Trim_Keeps_A_Tenth_Of_A_Second_Around_The_Speech()
    {
        var cut = VoiceTraining.Trim([.. Silence(1), .. Tone(2), .. Silence(1)], Rate);
        Assert.InRange(cut.Length / (double)Rate, 2.18, 2.22);
        Assert.Equal(0, cut[0]);
        Assert.Empty(VoiceTraining.Trim(Silence(1), Rate));
    }

    [Fact]
    public void A_Long_Recording_Is_Cut_At_Its_Pauses_And_A_Short_One_Is_Not()
    {
        var parts = new List<float>();
        for (int i = 0; i < 6; i++)
        {
            parts.AddRange(Tone(5));
            parts.AddRange(Silence(0.5));
        }
        var pieces = VoiceTraining.Pieces([.. parts], Rate);
        Assert.Equal(3, pieces.Count);   // two five-second runs fit in twelve seconds, three do not
        Assert.All(pieces, p => Assert.InRange(p.Length / (double)Rate, 10, 12));
        Assert.Single(VoiceTraining.Pieces([.. Tone(4), .. Silence(1), .. Tone(4)], Rate));
        Assert.Empty(VoiceTraining.Pieces(Tone(0.5), Rate));
    }

    [Fact]
    public void The_Reference_Takes_Pieces_Until_It_Is_Long_Enough_At_A_Set_Level()
    {
        var pieces = Enumerable.Range(0, 5).Select(_ => Tone(5, 0.05f)).ToList();
        var (reference, used) = VoiceTraining.Reference(pieces, Rate, 12);
        Assert.Equal(3, used);
        Assert.InRange(reference.Length / (double)Rate, 15.5, 15.7);
        double rms = Math.Sqrt(reference.Average(s => s * (double)s));
        Assert.InRange(rms, 0.099, 0.101);
    }

    [Fact]
    public void Pace_Counts_Words_And_Characters_Per_Minute_Of_Speech()
    {
        Assert.Equal(["it's", "a", "test", "über"], VoiceTraining.Units("It’s a test, Über!"));
        Assert.Equal(6, VoiceTraining.Units("您好，我在这里").Count);
        Assert.Equal(5, VoiceTraining.Units("こんにちは").Count);
        float[] speech = [.. Silence(0.5), .. Tone(3), .. Silence(0.5)];
        Assert.InRange(VoiceTraining.Pace([(speech, "one two three four five six seven eight nine ten")], Rate), 199, 201);
    }

    [Fact]
    public void Errors_Count_Edits_Over_Units()
    {
        Assert.Equal((0, 4), VoiceTraining.Errors("Guten Tag, Herr Müller.", "guten tag herr müller"));
        Assert.Equal((2, 5), VoiceTraining.Errors("the cat sat on mats", "the cat sat mat"));
        Assert.Equal((1, 4), VoiceTraining.Errors("大阪行き", "大学行き"));
    }

    [Fact]
    public void Likeness_Leaves_A_Recording_Out_Of_Its_Own_Comparison()
    {
        float[] a = [1, 0], b = [0, 1], c = [1, 1];
        Assert.Equal(0, VoiceTraining.Likeness(a, [a, b], skip: 0), 6);
        Assert.Equal(Math.Sqrt(0.5), VoiceTraining.Likeness(c, [a, b]), 6);
    }

    [Fact]
    public void The_Pace_Target_Defaults_To_Matching_When_There_Are_Recordings_To_Match()
    {
        Assert.IsType<VoiceTraining.PaceTarget.Match>(VoiceTraining.PaceTarget.Parse(null, true));
        Assert.IsType<VoiceTraining.PaceTarget.Own>(VoiceTraining.PaceTarget.Parse(null, false));
        Assert.Equal(180, Assert.IsType<VoiceTraining.PaceTarget.Fixed>(VoiceTraining.PaceTarget.Parse("180", false)).PerMinute);
        Assert.Throws<ApiException>(() => VoiceTraining.PaceTarget.Parse("fast", false));
    }
}
