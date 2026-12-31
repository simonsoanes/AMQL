using System.Text;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

namespace Amql.Oracle;

/// <summary>
/// C# writing cases: a specification, a reference program, and tests whose expected values a
/// second implementation produced; the reference is compiled and run against them at generation.
/// A candidate (the model's program) is scored by building it into a file-based app with a test
/// harness and running that in a process of its own, which can be killed on a timeout; the
/// report names the failure: the compiler's diagnostic (CS0103 for a name never declared, CS0165
/// for a local read before assignment), an exception, or the tests that gave another result.
/// </summary>
public static class CSharpWriteOracle
{
    public static readonly string[] Families = ["cs.write"];

    public sealed record Case(string Prompt, string Method, string Reference, string Solution, JsonArray Tests);

    private static int Int(Random r, int lo, int hi) => r.Next(lo, hi + 1);
    private static int[] List(Random r, int n, int lo, int hi) => Enumerable.Range(0, n).Select(_ => Int(r, lo, hi)).ToArray();

    public const string Usings = "using System; using System.Collections.Generic; using System.Linq; using System.Globalization; using System.Text;\n";

    private const string Header = "Write the C# method described below as a `public static` method of a class named `Solution`. Return only the method (with its class) in a single ```csharp code block, with the common namespaces (System, System.Collections.Generic, System.Linq, System.Globalization, System.Text) assumed to be imported. No explanation, no tests, no example calls.\n\n";

    private static string Spec(string signature, string text) => Header + $"Implement `{signature}`.\n\n{text}\n";

    public static Case Draft(Random r) => r.Next(8) switch
    {
        0 => LongestRun(r), 1 => FirstMissing(r), 2 => ApplyDiscount(r), 3 => Compress(r), 4 => RunningTotal(r), 5 => TopKSum(r), 6 => RotateRight(r), _ => WordLengths(r),
    };

    private static JsonArray Tests(params (JsonArray Args, JsonNode? Expect)[] cases)
    {
        var all = new JsonArray();
        foreach (var (args, expect) in cases)
        {
            all.Add(new JsonObject { ["args"] = args, ["expect"] = expect });
        }
        return all;
    }

    private static JsonArray Ints(int[] xs) => new(xs.Select(x => (JsonNode)JsonValue.Create(x)).ToArray());
    private static JsonArray Strs(string[] xs) => new(xs.Select(x => (JsonNode)JsonValue.Create(x)).ToArray());
    private static JsonObject Words(IEnumerable<(string Word, int Length)> xs) => new(xs.Select(kv => new KeyValuePair<string, JsonNode?>(kv.Word, JsonValue.Create(kv.Length))));

    // The C# literal the harness passes for a test's arguments.
    public static string Literal(JsonNode n) => n switch
    {
        JsonArray a when a.All(x => x is JsonValue v && v.TryGetValue<int>(out _)) => "new int[] { " + string.Join(", ", a.Select(x => x!.GetValue<int>())) + " }",
        JsonArray a when a.All(x => x is JsonValue v && v.TryGetValue<string>(out _)) => "new string[] { " + string.Join(", ", a.Select(x => "\"" + x!.GetValue<string>() + "\"")) + " }",
        JsonValue v when v.TryGetValue<int>(out int i) => i.ToString(),
        JsonValue v when v.TryGetValue<string>(out string s) => "\"" + s.Replace("\\", "\\\\").Replace("\"", "\\\"") + "\"",
        JsonValue v when v.TryGetValue<double>(out double d) => d.ToString("R", System.Globalization.CultureInfo.InvariantCulture) + "d",
        _ => throw new InvalidOperationException("no literal for " + n.ToJsonString()),
    };

    // ── templates ────────────────────────────────────────────────────────────────────────────────

    private static Case LongestRun(Random r)
    {
        int[] values = List(r, Int(r, 6, 12), 1, 5); int restart = Int(r, 1, 5);
        string spec = Spec("public static int LongestRun(int[] values, int restartAt)",
            "`values` holds integers. Return the length of the longest consecutive run of equal values, where a run is broken by a change of value or by any element equal to `restartAt` (which belongs to no run); 0 if there is no run.\n\nExample: LongestRun(new[] { 2, 2, 7, 3, 3, 3 }, 7) -> 3.");
        string reference = "public static int LongestRun(int[] values, int restartAt)\n{\n    int best = 0, current = 0, previous = -1;\n    bool havePrevious = false;\n    foreach (int v in values)\n    {\n        if (v == restartAt)\n        {\n            current = 0;\n            havePrevious = false;\n        }\n        else if (havePrevious && v == previous)\n        {\n            current++;\n        }\n        else\n        {\n            current = 1;\n        }\n        if (current > best) best = current;\n        if (v != restartAt)\n        {\n            previous = v;\n            havePrevious = true;\n        }\n    }\n    return best;\n}\n";
        int Run(int[] vs, int re) { int best = 0, i = 0; while (i < vs.Length) { if (vs[i] == re) { i++; continue; } int j = i; while (j + 1 < vs.Length && vs[j + 1] == vs[i]) j++; best = Math.Max(best, j - i + 1); i = j + 1; } return best; }
        var tests = Tests((new JsonArray(Ints(values), restart), Run(values, restart)), (new JsonArray(Ints(new[] { 1, 1, 1 }), 1), 0), (new JsonArray(Ints(Array.Empty<int>()), 1), 0));
        return new Case(spec, "LongestRun", Reference(reference), "Keep the current run length and the best so far; an element equal to restartAt resets the current run and forgets the previous value. A 'have previous' flag is needed because -1 is a legitimate value.", tests);
    }

    private static Case FirstMissing(Random r)
    {
        int n = Int(r, 6, 12); int[] items = List(r, Int(r, 3, 7), 1, n);
        int missing = Enumerable.Range(1, n).First(x => !items.Contains(x));
        string spec = Spec("public static int FirstMissing(int[] items, int n)",
            "Return the smallest positive integer up to and including `n` that does not occur in `items`. Every case has such an integer.\n\nExample: FirstMissing(new[] { 3, 1, 3 }, 4) -> 2.");
        string reference = "public static int FirstMissing(int[] items, int n)\n{\n    var present = new HashSet<int>(items);\n    for (int candidate = 1; candidate <= n; candidate++)\n    {\n        if (!present.Contains(candidate)) return candidate;\n    }\n    return n + 1;\n}\n";
        var tests = Tests((new JsonArray(Ints(items), n), missing), (new JsonArray(Ints(Enumerable.Range(1, n - 1).ToArray()), n), n), (new JsonArray(Ints(new[] { 2 }), 3), 1));
        return new Case(spec, "FirstMissing", Reference(reference), "Build a HashSet once, then walk candidates from 1 upward and return the first not present.", tests);
    }

    private static Case ApplyDiscount(Random r)
    {
        int[] prices = List(r, Int(r, 4, 8), 5, 200); int threshold = Int(r, 20, 120), percent = Int(r, 1, 4) * 5;
        double Total(int[] ps, int th, int pc) => Math.Round(ps.Sum(p => p > th ? p * (100 - pc) / 100.0 : p), 2);
        string spec = Spec("public static double ApplyDiscount(int[] prices, int threshold, int percent)",
            "Every price strictly greater than `threshold` is reduced by `percent` percent; the others are unchanged. Return the sum of the resulting prices, rounded to two decimal places.\n\nExample: ApplyDiscount(new[] { 100, 10 }, 50, 10) -> 100.0.");
        string reference = "public static double ApplyDiscount(int[] prices, int threshold, int percent)\n{\n    double total = 0;\n    foreach (int price in prices)\n    {\n        total += price > threshold ? price * (100 - percent) / 100.0 : price;\n    }\n    return Math.Round(total, 2);\n}\n";
        var tests = Tests((new JsonArray(Ints(prices), threshold, percent), Total(prices, threshold, percent)), (new JsonArray(Ints(Array.Empty<int>()), 50, 10), 0), (new JsonArray(Ints(new[] { 50 }), 50, 50), 50));
        return new Case(spec, "ApplyDiscount", Reference(reference), "Walk the prices once; a price equal to the threshold is unchanged. Divide by 100.0, not 100, or integer division loses the fraction. Round only the final total.", tests);
    }

    private static Case Compress(Random r)
    {
        string text = new string(Enumerable.Range(0, Int(r, 6, 14)).Select(_ => "abcde"[r.Next(5)]).ToArray());
        string Rle(string s) { var sb = new StringBuilder(); int i = 0; while (i < s.Length) { int j = i; while (j + 1 < s.Length && s[j + 1] == s[i]) j++; sb.Append(s[i]).Append(j - i + 1); i = j + 1; } return sb.ToString(); }
        string spec = Spec("public static string Compress(string text)",
            "Run-length encode a non-empty string of lowercase letters: every maximal run of one letter becomes the letter followed by the count of repeats.\n\nExample: Compress(\"aaabbc\") -> \"a3b2c1\".");
        string reference = "public static string Compress(string text)\n{\n    var result = new StringBuilder();\n    int count = 1;\n    for (int i = 1; i < text.Length; i++)\n    {\n        if (text[i] == text[i - 1])\n        {\n            count++;\n        }\n        else\n        {\n            result.Append(text[i - 1]).Append(count);\n            count = 1;\n        }\n    }\n    result.Append(text[^1]).Append(count);\n    return result.ToString();\n}\n";
        var tests = Tests((new JsonArray(text), Rle(text)), (new JsonArray("z"), "z1"));
        return new Case(spec, "Compress", Reference(reference), "Count repeats from the second character, appending the previous letter and its count when the letter changes; append the final run after the loop.", tests);
    }

    private static Case RunningTotal(Random r)
    {
        int[] values = List(r, Int(r, 4, 9), -9, 9);
        string spec = Spec("public static int[] RunningTotal(int[] values)",
            "Return the cumulative sums: the k-th element is the sum of the first k+1 elements.\n\nExample: RunningTotal(new[] { 1, 2, 3 }) -> [1, 3, 6].");
        string reference = "public static int[] RunningTotal(int[] values)\n{\n    var totals = new int[values.Length];\n    int current = 0;\n    for (int i = 0; i < values.Length; i++)\n    {\n        current += values[i];\n        totals[i] = current;\n    }\n    return totals;\n}\n";
        int[] Cum(int[] vs) { var t = new int[vs.Length]; int s = 0; for (int i = 0; i < vs.Length; i++) { s += vs[i]; t[i] = s; } return t; }
        var tests = Tests((new JsonArray(Ints(values)), Ints(Cum(values))), (new JsonArray(Ints(Array.Empty<int>())), Ints(Array.Empty<int>())));
        return new Case(spec, "RunningTotal", Reference(reference), "One accumulator written into the result array; the empty array needs no special case.", tests);
    }

    private static Case TopKSum(Random r)
    {
        int n = Int(r, 4, 9), k = Int(r, 1, n); int[] values = List(r, n, 1, 20);
        string spec = Spec("public static int TopKSum(int[] values, int k)",
            "Return the sum of the `k` largest values, with repeats counted as often as they occur. `k` is positive and no greater than the length.\n\nExample: TopKSum(new[] { 5, 1, 5, 2 }, 2) -> 10.");
        string reference = "public static int TopKSum(int[] values, int k)\n{\n    var largest = values.OrderByDescending(v => v).Take(k);\n    int sum = 0;\n    foreach (int v in largest) sum += v;\n    return sum;\n}\n";
        var tests = Tests((new JsonArray(Ints(values), k), values.OrderByDescending(x => x).Take(k).Sum()), (new JsonArray(Ints(values), n), values.Sum()));
        return new Case(spec, "TopKSum", Reference(reference), "Order descending, take k, sum; no deduplication.", tests);
    }

    private static Case RotateRight(Random r)
    {
        int n = Int(r, 4, 9), k = Int(r, 1, 2 * n); int[] items = List(r, n, 1, 9);
        int[] Rot(int[] xs, int kk) { var o = new int[xs.Length]; for (int i = 0; i < xs.Length; i++) o[(i + kk) % xs.Length] = xs[i]; return o; }
        string spec = Spec("public static int[] RotateRight(int[] items, int k)",
            "Return a new array with the elements rotated right by `k` positions (the last `k` come first). `k` is non-negative and may exceed the length, in which case it wraps around.\n\nExample: RotateRight(new[] { 1, 2, 3, 4 }, 2) -> [3, 4, 1, 2].");
        string reference = "public static int[] RotateRight(int[] items, int k)\n{\n    if (items.Length == 0) return new int[0];\n    int shift = k % items.Length;\n    var result = new int[items.Length];\n    for (int i = 0; i < items.Length; i++)\n    {\n        result[(i + shift) % items.Length] = items[i];\n    }\n    return result;\n}\n";
        var tests = Tests((new JsonArray(Ints(items), k), Ints(Rot(items, k))), (new JsonArray(Ints(items), 0), Ints(items)), (new JsonArray(Ints(Array.Empty<int>()), 3), Ints(Array.Empty<int>())));
        return new Case(spec, "RotateRight", Reference(reference), "Reduce k modulo the length (an empty array must be handled before the modulo), then place each element at its shifted index.", tests);
    }

    private static Case WordLengths(Random r)
    {
        string[] words = { "pear", "fig", "apple", "date", "plum", "kiwi", "mango", "lime", "grape" };
        string[] take = words.Take(Int(r, 4, words.Length)).Concat(new[] { "fig", "pear" }).ToArray();
        int minimum = Int(r, 3, 5);
        var Len = take.Where(w => w.Length >= minimum).Distinct().Select(w => (w, w.Length)).ToList();
        string spec = Spec("public static Dictionary<string, int> WordLengths(string text, int minimum)",
            "`text` holds lowercase words separated by single spaces. Return a dictionary mapping each word of length at least `minimum` to its length, in the order the words first appear (a repeated word appears once).\n\nExample: WordLengths(\"a bb ccc\", 2) -> { \"bb\": 2, \"ccc\": 3 }.");
        string reference = "public static Dictionary<string, int> WordLengths(string text, int minimum)\n{\n    var lengths = new Dictionary<string, int>();\n    foreach (string word in text.Split(' '))\n    {\n        if (word.Length >= minimum && !lengths.ContainsKey(word))\n        {\n            lengths[word] = word.Length;\n        }\n    }\n    return lengths;\n}\n";
        var tests = Tests((new JsonArray(string.Join(" ", take), minimum), Words(Len)), (new JsonArray("", 1), new JsonObject()));
        return new Case(spec, "WordLengths", Reference(reference), "Split, filter by length, add in first-seen order; a Dictionary keeps insertion order.", tests);
    }

    private static string Reference(string method) => "public static class Solution\n{\n" + string.Join("\n", method.TrimEnd().Split('\n').Select(l => "    " + l)) + "\n}\n";
}
