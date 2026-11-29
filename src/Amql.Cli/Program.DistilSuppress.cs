using System.Globalization;
using System.Text.Json;
using Amql.Hf;
using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Cli;

// ── distil trace / suppression: back from the output to the layers that say a word ──
//
// A word the model should stop saying is a row of the output projection: a
// direction in the hidden state that raises its logit. At a row of a teacher
// case, the model should predict the teacher's token t there, so what pushes
// the unwanted word b is the part of a layer's attention output along
//
//     d = g ⊙ (U[b] − U[t])          (g the final norm's weight, U the output rows)
//
// which is zero wherever the teacher itself says b. trace reports, per visit,
// how hard each layer's attention output pushes along d over the captured
// student rows; fit --suppress adds to those rows' targets a step that takes
// the push away (−β·max(0, out·d̂)·d̂), so the closed-form update learns both to
// match the teacher and to stop favouring the word.

internal static partial class Program
{
    /// <summary>The output directions of words, and of any token, scaled by the final norm's weight.</summary>
    private sealed class OutputDirections
    {
        private readonly WeightLoader _weights;
        private readonly OperandRef _projection;
        private readonly float[] _norm;
        private readonly int _hidden;
        private readonly Dictionary<int, float[]> _rows = new();

        public OutputDirections(ComponentOpPlan plan, OperandStore store)
        {
            var output = plan.Output ?? throw new CliException("the plan has no output projection");
            _projection = output.Projection;
            _hidden = output.HiddenSize;
            _weights = new WeightLoader(store);
            var final = plan.FinalNorm;
            _norm = final is null ? Enumerable.Repeat(1f, _hidden).ToArray()
                : _weights.Vector(final.Weight, final.Width).Select(w => w + final.WeightOffset).ToArray();
        }

        public int Hidden => _hidden;

        public float[] Row(int token)
        {
            if (!_rows.TryGetValue(token, out var row))
            {
                row = new float[_hidden];
                _weights.ReadRows(_projection, [token], row);
                for (int i = 0; i < _hidden; i++) row[i] *= _norm[i];
                _rows[token] = row;
            }
            return row;
        }

        /// <summary>The unit direction that favours <paramref name="bad"/> over <paramref name="good"/>, or null when they are one token.</summary>
        public float[]? Push(int bad, int good)
        {
            if (bad == good) return null;
            var a = Row(bad);
            var b = Row(good);
            var d = new float[_hidden];
            double n = 0;
            for (int i = 0; i < _hidden; i++)
            {
                d[i] = a[i] - b[i];
                n += (double)d[i] * d[i];
            }
            if (n == 0) return null;
            float inv = (float)(1 / Math.Sqrt(n));
            for (int i = 0; i < _hidden; i++) d[i] *= inv;
            return d;
        }
    }

    /// <summary>The first token of each word, written with and without a leading space.</summary>
    private static Dictionary<int, string> WordTokens(HfTokenizer tokenizer, string words)
    {
        var tokens = new Dictionary<int, string>();
        foreach (string word in words.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries))
        {
            foreach (string form in new[] { word, " " + word })
            {
                var ids = tokenizer.EncodeToIds(form);
                if (ids.Count > 0) tokens.TryAdd(ids[0], word);
            }
        }
        if (tokens.Count == 0) throw new CliException($"no tokens for '{words}'");
        return tokens;
    }

    /// <summary>The completion ids of each case in a cases file, by index.</summary>
    private static List<(int[] Ids, bool Keep)> CaseIds(string casesPath) =>
        File.ReadAllLines(casesPath).Where(l => l.Trim().Length > 0).Select(l =>
        {
            var e = JsonDocument.Parse(l).RootElement;
            return (e.GetProperty("ids").EnumerateArray().Select(i => i.GetInt32()).ToArray(),
                e.TryGetProperty("keep", out var k) && k.GetBoolean());
        }).ToList();

    /// <summary>How far an attention output row pushes the unwanted words over the token due there; the largest push and its direction.</summary>
    private static (double Push, float[]? Direction) LargestPush(ReadOnlySpan<float> output, int due, IEnumerable<int> bad, OutputDirections directions)
    {
        double best = 0;
        float[]? direction = null;
        foreach (int b in bad)
        {
            var d = directions.Push(b, due);
            if (d is null) continue;
            double p = 0;
            for (int i = 0; i < d.Length; i++) p += output[i] * d[i];
            if (p > best)
            {
                best = p;
                direction = d;
            }
        }
        return (best, direction);
    }

    // distil trace <container> --cache <dir> --cases <cases.jsonl> --word Inkling[,Thinking] [--at Kaja,Fizl] [--top 12]
    //   --at: only the rows where the teacher's next token starts one of these words.
    //   per visit, how hard the captured student's attention output pushes the words over the teacher's tokens.
    private static int DistilTrace(string[] args)
    {
        string dir = Arg(args, 0) ?? throw new CliException("distil trace requires a container directory");
        string cache = OptionValue(args, "--cache") ?? throw new CliException("--cache <dir> is required (from distil capture)");
        string casesPath = OptionValue(args, "--cases") ?? throw new CliException("--cases <cases.jsonl> is required");
        string words = OptionValue(args, "--word") ?? throw new CliException("--word <word[,word]> is required");
        var tokenizer = Tokenizer(dir);
        var bad = WordTokens(tokenizer, words);
        var at = OptionValue(args, "--at") is { } atWords ? WordTokens(tokenizer, atWords).Keys.ToHashSet() : null;
        using var container = Vindex3Container.Open(dir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, OptionValue(args, "--component") ?? "target", store);
        var directions = new OutputDirections(plan, store);
        var cases = CaseIds(casesPath);
        var meta = JsonDocument.Parse(File.ReadAllText(Path.Combine(cache, "visits.json"))).RootElement;
        var visits = meta.GetProperty("visits").EnumerateArray().Select(v => v.GetInt32()).ToArray();
        Console.WriteLine($"tracing {string.Join(", ", bad.Select(b => $"{b.Value} (token {b.Key})"))} over {visits.Length} visits");
        Console.WriteLine("visit  layer  pass   rows pushing   mean push   max push   share of all push");
        var totals = new List<(int Visit, int Rows, double Sum, double Max)>();
        foreach (int v in visits)
        {
            int rows = 0;
            double sum = 0, max = 0;
            for (int c = 0; c < cases.Count; c++)
            {
                if (cases[c].Keep) continue;
                string file = Path.Combine(cache, $"c{c}.v{v}.sout");
                if (!File.Exists(file)) continue;
                var (sout, n, hd) = ReadRows(file);
                for (int r = 0; r < n; r++)
                {
                    if (at is not null && !at.Contains(cases[c].Ids[r])) continue;
                    var (push, _) = LargestPush(sout.AsSpan(r * hd, hd), cases[c].Ids[r], bad.Keys, directions);
                    if (push <= 0) continue;
                    rows++;
                    sum += push;
                    max = Math.Max(max, push);
                }
            }
            totals.Add((v, rows, sum, max));
        }
        double all = Math.Max(1e-12, totals.Sum(t => t.Sum));
        foreach (var t in totals.OrderByDescending(t => t.Sum).Take(IntOption(args, "--top", visits.Length)))
        {
            var visit = plan.Schedule[t.Visit];
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"{t.Visit,5}  {visit.Layer,5}  {visit.Pass,4}   {t.Rows,12}   {(t.Rows == 0 ? 0 : t.Sum / t.Rows),9:F4}   {t.Max,8:F4}   {t.Sum / all,17:P1}"));
        }
        return ExitOk;
    }

    /// <summary>
    /// fit --suppress: the step that takes a row's push towards the unwanted
    /// words away, added to its target. Null when the option is not given.
    /// </summary>
    private sealed class Suppression
    {
        private readonly Dictionary<int, string> _bad;
        private readonly OutputDirections _directions;
        private readonly List<(int[] Ids, bool Keep)> _cases;
        private readonly float _weight;
        private readonly HashSet<int>? _at;

        private Suppression(Dictionary<int, string> bad, OutputDirections directions, List<(int[] Ids, bool Keep)> cases, float weight, HashSet<int>? at)
        {
            (_bad, _directions, _cases, _weight, _at) = (bad, directions, cases, weight, at);
        }

        public int Rows { get; private set; }

        public static Suppression? From(string[] args, string dir, ComponentOpPlan plan, OperandStore store)
        {
            if (OptionValue(args, "--suppress") is not { } words) return null;
            string cases = OptionValue(args, "--cases") ?? throw new CliException("--suppress needs --cases <cases.jsonl> (the cache's cases)");
            var tokenizer = Tokenizer(dir);
            return new Suppression(WordTokens(tokenizer, words), new OutputDirections(plan, store), CaseIds(cases),
                (float)DoubleOption(args, "--suppress-weight", 1),
                OptionValue(args, "--suppress-at") is { } at ? WordTokens(tokenizer, at).Keys.ToHashSet() : null);
        }

        /// <summary>Adds the suppression step to a row's target; true when the row pushed the words.</summary>
        public bool Apply(int caseIndex, int row, ReadOnlySpan<float> studentOutput, Span<float> target)
        {
            var (ids, _) = _cases[caseIndex];
            if (row >= ids.Length || (_at is not null && !_at.Contains(ids[row]))) return false;
            var (push, d) = LargestPush(studentOutput, ids[row], _bad.Keys, _directions);
            if (d is null || push <= 0) return false;
            float step = -_weight * (float)push;
            for (int i = 0; i < target.Length; i++) target[i] += step * d[i];
            Rows++;
            return true;
        }
    }
}
