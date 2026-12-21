using Amql.Persona;
using Xunit;

namespace Amql.Tests;

/// <summary>The persona point (section 3): the Gram solve against Gaussian elimination in double, the identity for
/// orthogonal traits, collinear traits refused by name, projectOut, composition, and the vectors file.</summary>
public sealed class PersonaMathTests
{
    internal static double[] Gaussian(Random rng, int n, double scale = 1) =>
        Enumerable.Range(0, n).Select(_ => scale * Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble())) * Math.Cos(2 * Math.PI * rng.NextDouble())).ToArray();

    /// <summary>A vectors file of one tap past the embeddings, each trait given by its raw vector at that tap and its
    /// gap (positive mean = base + gap, negative mean = base = 0). The embeddings tap holds the same.</summary>
    internal static PersonaVectors Vectors(int hidden, params (string Name, double[] Raw, double Gap)[] traits)
    {
        var v = new PersonaVectors(hidden, 2);
        foreach (var (name, raw, gap) in traits)
        {
            var f = raw.Select(x => (float)x).ToArray();
            double[] stats = [gap, 0, 0, 1, 1, 1];
            v.Set(name, new TraitVectors([f, (float[])f.Clone()], [stats, (double[])stats.Clone()], 1));
        }
        return v;
    }

    /// <summary>Plain Gaussian elimination with partial pivoting: the reference the Cholesky solve is checked against.</summary>
    private static double[] Eliminate(double[,] a0, double[] b0)
    {
        int n = b0.Length;
        var a = (double[,])a0.Clone();
        var b = (double[])b0.Clone();
        for (int c = 0; c < n; c++)
        {
            int p = c;
            for (int r = c + 1; r < n; r++)
            {
                if (Math.Abs(a[r, c]) > Math.Abs(a[p, c])) p = r;
            }
            for (int k = 0; k < n; k++)
            {
                (a[c, k], a[p, k]) = (a[p, k], a[c, k]);
            }
            (b[c], b[p]) = (b[p], b[c]);
            for (int r = c + 1; r < n; r++)
            {
                double f = a[r, c] / a[c, c];
                for (int k = c; k < n; k++)
                {
                    a[r, k] -= f * a[c, k];
                }
                b[r] -= f * b[c];
            }
        }
        var x = new double[n];
        for (int r = n - 1; r >= 0; r--)
        {
            double s = b[r];
            for (int k = r + 1; k < n; k++)
            {
                s -= a[r, k] * x[k];
            }
            x[r] = s / a[r, r];
        }
        return x;
    }

    [Fact]
    public void The_solve_matches_elimination_and_meets_every_target()
    {
        var rng = new Random(7);
        const int hidden = 24;
        string[] names = ["a", "b", "c", "d", "e"];
        double[] gaps = [1.5, 0.7, 2.2, 1.0, 3.1];
        double[] targets = [1, -0.5, 0, 0.25, 0];
        // Correlated directions: a shared component plus each one's own.
        var shared = Gaussian(rng, hidden);
        var traits = names.Select((n, i) => (n, Gaussian(rng, hidden).Zip(shared, (x, s) => x + 0.8 * s).Select(x => x * gaps[i]).ToArray(), gaps[i])).ToArray();
        var vectors = Vectors(hidden, traits);
        var shift = PersonaMath.Solve(names.Select((n, i) => (n, targets[i])).ToList(), vectors, 1);

        var dirs = names.Select(n => vectors[n].Direction(1)).ToList();
        var reference = Eliminate(PersonaMath.Gram(dirs), names.Select((_, i) => vectors[names[i]].Gap(1) * targets[i]).ToArray());
        for (int i = 0; i < names.Length; i++)
        {
            Assert.Equal(reference[i], shift.Coefficients[i], 10);
            // Every trait's projection moves by exactly its target in gap units: the held ones (0) by nothing.
            Assert.Equal(targets[i], PersonaMath.Dot(dirs[i], shift.Shift) / vectors[names[i]].Gap(1), 10);
        }
        Assert.True(shift.Condition > 1);
    }

    [Fact]
    public void Orthogonal_traits_give_the_identity()
    {
        const int hidden = 6;
        var e = Enumerable.Range(0, 3).Select(i => Enumerable.Range(0, hidden).Select(j => j == i ? 2.0 : 0).ToArray()).ToArray();
        var vectors = Vectors(hidden, ("x", e[0], 2), ("y", e[1], 3), ("z", e[2], 0.5));
        var g = PersonaMath.Gram(new[] { "x", "y", "z" }.Select(n => vectors[n].Direction(1)).ToList());
        for (int i = 0; i < 3; i++)
        {
            for (int j = 0; j < 3; j++)
            {
                Assert.Equal(i == j ? 1 : 0, g[i, j], 12);
            }
        }
        var shift = PersonaMath.Solve([("x", 1.0), ("y", -0.5), ("z", 0.0)], vectors, 1);
        Assert.Equal(1, shift.Condition, 12);
        // With G = I the coefficients are the gaps times the targets, and Δ is Σ c·g·v̂.
        Assert.Equal([2, -1.5, 0], shift.Coefficients.Select(c => Math.Round(c, 12)).ToArray());
        Assert.Equal([2, -1.5, 0, 0, 0, 0], shift.Shift.Select(c => Math.Round(c, 12)).ToArray());
    }

    [Fact]
    public void Collinear_traits_are_refused_by_name()
    {
        const int hidden = 8;
        var rng = new Random(3);
        var a = Gaussian(rng, hidden);
        var b = a.Zip(Gaussian(rng, hidden, 1e-6), (x, n) => 2 * x + n).ToArray();
        var vectors = Vectors(hidden, ("warm", a, 1), ("kind", b, 1), ("formal", Gaussian(rng, hidden), 1));
        var e = Assert.Throws<PersonaSpecException>(() => PersonaMath.Solve([("warm", 1.0), ("kind", 0.0), ("formal", 0.0)], vectors, 1));
        Assert.Contains("\"warm\" and \"kind\"", e.Message);
        Assert.Contains("cannot be told apart", e.Message);
    }

    [Fact]
    public void A_high_cosine_is_noted_before_it_is_refused()
    {
        const int hidden = 4;
        double[] a = [1, 0, 0, 0], b = [0.95, Math.Sqrt(1 - 0.95 * 0.95), 0, 0];
        var shift = PersonaMath.Solve([("p", 1.0), ("q", 0.0)], Vectors(hidden, ("p", a, 1), ("q", b, 1)), 1);
        Assert.Contains(shift.Warnings, w => w.Contains("\"p\" and \"q\""));
    }

    [Fact]
    public void ProjectOut_leaves_a_zero_dot_product()
    {
        var rng = new Random(11);
        const int hidden = 16;
        var v = Gaussian(rng, hidden);
        var r1 = Gaussian(rng, hidden);
        var r2 = r1.Zip(Gaussian(rng, hidden), (x, y) => x + 0.5 * y).ToArray();   // not orthogonal to r1
        var w = PersonaMath.ProjectOut(v, [r1, r2]);
        Assert.Equal(0, PersonaMath.Dot(w, r1), 10);
        Assert.Equal(0, PersonaMath.Dot(w, r2), 10);
        // What is left is v less its part in the span: removing it again changes nothing.
        var again = PersonaMath.ProjectOut(w, [r1, r2]);
        for (int i = 0; i < hidden; i++)
        {
            Assert.Equal(w[i], again[i], 10);
        }
        Assert.True(PersonaMath.Norm(w) > 0.1, "something is left");
    }

    [Fact]
    public void Compose_sums_scaled_terms_then_projects_out()
    {
        float[] warm = [1, 1, 0], syc = [0, 1, 0], opt = [0, 0, 2];
        var m = PersonaMath.Compose([(warm, 1.0), (opt, 0.5)], [syc]);
        Assert.Equal([1, 0, 1], m.Select(x => Math.Round(x, 12)).ToArray());
    }

    [Fact]
    public void The_vectors_file_round_trips()
    {
        string path = Path.Combine(Path.GetTempPath(), "amql-persona-vectors-" + Guid.NewGuid().ToString("N") + ".safetensors");
        try
        {
            var rng = new Random(5);
            var v = new PersonaVectors(5, 3);
            v.Set("good", new TraitVectors(
                Enumerable.Range(0, 3).Select(_ => Gaussian(rng, 5).Select(x => (float)x).ToArray()).ToArray(),
                Enumerable.Range(0, 3).Select(_ => Gaussian(rng, 6)).ToArray(), 2));
            v.Set("warm", new TraitVectors(
                Enumerable.Range(0, 3).Select(_ => Gaussian(rng, 5).Select(x => (float)x).ToArray()).ToArray(),
                Enumerable.Range(0, 3).Select(_ => Gaussian(rng, 6)).ToArray()));
            v.Save(path);
            var back = PersonaVectors.Load(path);
            Assert.Equal(5, back.Hidden);
            Assert.Equal(3, back.TapCount);
            Assert.Equal(["good", "warm"], back.Traits.Keys);
            foreach (var name in new[] { "good", "warm" })
            {
                for (int t = 0; t < 3; t++)
                {
                    Assert.Equal(v[name].Raw[t], back[name].Raw[t]);
                    Assert.Equal(v[name].Stats[t], back[name].Stats[t]);
                }
            }
            Assert.Equal(2, back["good"].Best);
            Assert.Null(back["warm"].Best);
            Assert.Equal(64, PersonaVectors.FileHash(path).Length);
        }
        finally
        {
            File.Delete(path);
        }
    }
}
