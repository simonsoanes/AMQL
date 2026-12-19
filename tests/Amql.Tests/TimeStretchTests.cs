using Amql.Inference.Audio;

namespace Amql.Tests;

public class TimeStretchTests
{
    private static float[] Tone(int rate, double seconds, double hz) =>
        Enumerable.Range(0, (int)(rate * seconds)).Select(i => (float)(0.5 * Math.Sin(2 * Math.PI * hz * i / rate))).ToArray();

    /// <summary>The frequency by zero crossings over the middle of a clip.</summary>
    private static double Pitch(float[] x, int rate)
    {
        int from = x.Length / 4, to = 3 * x.Length / 4, crossings = 0;
        for (int i = from + 1; i < to; i++)
        {
            if (x[i - 1] < 0 && x[i] >= 0)
            {
                crossings++;
            }
        }
        return crossings / ((to - from) / (double)rate);
    }

    [Theory]
    [InlineData(1.1)]
    [InlineData(1.25)]
    [InlineData(0.8)]
    public void Changes_The_Length_And_Keeps_The_Pitch(double speed)
    {
        const int rate = 24000;
        var tone = Tone(rate, 2, 220);
        var stretch = new TimeStretch(rate, speed);
        var output = stretch.Add(tone).Concat(stretch.Flush()).ToArray();
        Assert.InRange(output.Length, tone.Length / speed - rate * 0.02, tone.Length / speed + rate * 0.02);
        Assert.InRange(Pitch(output, rate), 215, 225);
        // No gaps or doubling: the level stays near the tone's in the middle.
        double rms = Math.Sqrt(output.Skip(output.Length / 4).Take(output.Length / 2).Average(v => (double)v * v));
        Assert.InRange(rms, 0.5 / Math.Sqrt(2) * 0.9, 0.5 / Math.Sqrt(2) * 1.1);
    }

    [Fact]
    public void Streamed_In_Pieces_It_Gives_What_One_Call_Gives()
    {
        const int rate = 24000;
        var x = Tone(rate, 1.5, 180).Select((v, i) => v * (float)(0.6 + 0.4 * Math.Sin(i / 900.0))).ToArray();
        var whole = new TimeStretch(rate, 1.15);
        var once = whole.Add(x).Concat(whole.Flush()).ToArray();
        var parts = new TimeStretch(rate, 1.15);
        var pieces = new List<float>();
        var random = new Random(3);
        for (int at = 0; at < x.Length;)
        {
            int n = Math.Min(random.Next(1, 5000), x.Length - at);
            pieces.AddRange(parts.Add(x.AsSpan(at, n)));
            at += n;
        }
        pieces.AddRange(parts.Flush());
        Assert.Equal(once.Length, pieces.Count);
        for (int i = 0; i < once.Length; i++)
        {
            Assert.Equal(once[i], pieces[i], 5);
        }
    }
}
