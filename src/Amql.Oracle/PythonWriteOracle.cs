using System.Text.Json.Nodes;

namespace Amql.Oracle;

/// <summary>
/// Writing cases: a specification the model must implement, a reference solution the template
/// wrote, and a hidden test set whose expected outputs the reference produced — checked at
/// generation against a second, differently written implementation, so the tests are right by
/// two independent constructions. The model's program is scored by running it against the tests
/// (`oracle score`), never by comparing text: what matters is whether it works, and when it does
/// not, how it fails — a NameError in its own code is the failure this family is for.
/// The families are about holding state across steps: counters that reset, running totals and
/// extrema, dicts built in order, in-place edits by index, early exits, state machines.
/// </summary>
public static class PythonWriteOracle
{
    public static readonly string[] Families = ["py.write"];

    public sealed record Case(string Prompt, string Reference, string Solution, JsonArray Tests, string? CheckNote);

    private static int Int(Random r, int lo, int hi) => r.Next(lo, hi + 1);
    private static int[] List(Random r, int n, int lo, int hi) => Enumerable.Range(0, n).Select(_ => Int(r, lo, hi)).ToArray();

    public static Case Draft(Random r) => r.Next(12) switch
    {
        0 => LongestRun(r), 1 => FirstMissing(r), 2 => ApplyDiscount(r), 3 => Compress(r), 4 => RunningTotal(r), 5 => TopKSum(r),
        6 => Rotate(r), 7 => MergeFlags(r), 8 => FarthestPair(r), 9 => WordLengths(r), 10 => BalanceReturns(r), _ => SumUntil(r),
    };

    private const string Header = "Write the Python function described below. Return only the function in a single ```python code block (no explanation, no tests, no example calls).\n\n";

    private static string Spec(string name, string text) => Header + $"Implement `{name}`.\n\n{text}\n";

    private static JsonArray Tests(params (JsonArray Args, JsonNode? Expect)[] cases)
    {
        var all = new JsonArray();
        foreach (var (args, expect) in cases)
        {
            all.Add(new JsonObject { ["args"] = args, ["expect"] = expect });
        }
        return all;
    }

    private static JsonNode V(object? v) => v switch
    {
        null => JsonValue.Create("")!,
        int i => JsonValue.Create(i),
        double d => JsonValue.Create(Math.Round(d, 6)),
        string s => JsonValue.Create(s),
        bool b => JsonValue.Create(b),
        IEnumerable<int> xs => new JsonArray(xs.Select(x => (JsonNode)JsonValue.Create(x)).ToArray()),
        IEnumerable<string> xs => new JsonArray(xs.Select(x => (JsonNode)JsonValue.Create(x)).ToArray()),
        IEnumerable<bool> xs => new JsonArray(xs.Select(x => (JsonNode)JsonValue.Create(x)).ToArray()),
        IEnumerable<JsonNode> xs => new JsonArray(xs.Select(x => x.DeepClone()).ToArray()),
        JsonNode n => n.DeepClone(),
        ValueTuple<int, int> t => new JsonArray(JsonValue.Create(t.Item1), JsonValue.Create(t.Item2)),
        IReadOnlyDictionary<string, int> d => new JsonObject(d.Select(kv => new KeyValuePair<string, JsonNode?>(kv.Key, JsonValue.Create(kv.Value)))),
        _ => throw new InvalidOperationException($"no JSON for {v}"),
    };

    // ── templates ────────────────────────────────────────────────────────────────────────────────

    private static Case LongestRun(Random r)
    {
        int[] values = List(r, Int(r, 6, 12), 1, 5);
        int restart = Int(r, 1, 5);
        string spec = Spec("longest_run(values, restart_at)",
            "`values` is a list of integers. Count the length of the longest consecutive run of equal values, where a run is broken not only by a change of value but also by any element equal to `restart_at` (which belongs to no run). Return the greatest run length seen; 0 if there is no run.\n\nExample: longest_run([2, 2, 7, 3, 3, 3], 7) -> 3.");
        string reference = "def longest_run(values, restart_at):\n    best = 0\n    current = 0\n    previous = None\n    for v in values:\n        if v == restart_at:\n            current = 0\n            previous = None\n        elif v == previous:\n            current += 1\n        else:\n            current = 1\n        if current > best:\n            best = current\n        if v != restart_at:\n            previous = v\n    return best\n";
        var tests = Tests((new JsonArray(V(values), V(restart)), V(Run(values, restart))), (new JsonArray(V(new[] { 1, 1, 1 }), V(1)), V(0)), (new JsonArray(V(Array.Empty<int>()), V(1)), V(0)));
        return new Case(spec, reference, "Keep a current run length and the best so far; an element equal to restart_at resets the current run to 0 and forgets the previous value, so the element after it starts a fresh run of length 1.", tests, "independent: group on the restart value, then count equal neighbours");
    }

    private static int Run(int[] values, int restart)
    {
        int best = 0;
        int i = 0;
        while (i < values.Length)
        {
            if (values[i] == restart) { i++; continue; }
            int j = i;
            while (j + 1 < values.Length && values[j + 1] == values[i]) j++;
            best = Math.Max(best, j - i + 1);
            i = j + 1;
        }
        return best;
    }

    private static Case FirstMissing(Random r)
    {
        int n = Int(r, 6, 12);
        int[] items = List(r, Int(r, 3, 7), 1, n);
        int missing = Enumerable.Range(1, n).First(x => !items.Contains(x));
        string spec = Spec("first_missing(items, n)",
            "`items` is a list of integers and `n` a positive integer. Return the smallest positive integer up to and including `n` that does not occur in `items`. Every case has such an integer.\n\nExample: first_missing([3, 1, 3], 4) -> 2.");
        string reference = "def first_missing(items, n):\n    present = set(items)\n    for candidate in range(1, n + 1):\n        if candidate not in present:\n            return candidate\n";
        var tests = Tests((new JsonArray(V(items), V(n)), V(missing)), (new JsonArray(V(Enumerable.Range(1, n - 1).ToArray()), V(n)), V(n)), (new JsonArray(V(new[] { 2 }), V(3)), V(1)));
        return new Case(spec, reference, "Put the items in a set once, then walk candidates from 1 upward and return the first not in the set; the loop must stop at the first miss, not collect all misses.", tests, "independent: sort a copy and scan for the first gap");
    }

    private static Case ApplyDiscount(Random r)
    {
        int[] prices = List(r, Int(r, 4, 8), 5, 200);
        int threshold = Int(r, 20, 120), rate = Int(r, 1, 4) * 5;
        string spec = Spec("apply_discount(prices, threshold, percent)",
            $"`prices` is a list of integers. Every price strictly greater than `threshold` is reduced by `percent` percent; the others are unchanged. Return the sum of the resulting prices, rounded to two decimal places. Example: apply_discount([100, 10], 50, 10) -> 100.0.");
        string reference = "def apply_discount(prices, threshold, percent):\n    total = 0\n    for price in prices:\n        if price > threshold:\n            total += price * (100 - percent) / 100\n        else:\n            total += price\n    return round(total, 2)\n";
        var tests = Tests((new JsonArray(V(prices), V(threshold), V(rate)), V(Total(prices, threshold, rate))), (new JsonArray(V(Array.Empty<int>()), V(50), V(10)), V(0)), (new JsonArray(V(new[] { 50 }), V(50), V(50)), V(50)));
        return new Case(spec, reference, "Walk the prices once, adding the reduced price only when it is strictly above the threshold (a price equal to the threshold is unchanged), and round only the final total.", tests, "independent: sum with a conditional expression, then round");
    }

    private static double Total(int[] prices, int threshold, int rate) => Math.Round(prices.Sum(p => p > threshold ? p * (100 - rate) / 100.0 : p), 2);

    private static Case Compress(Random r)
    {
        string text = new string(Enumerable.Range(0, Int(r, 6, 14)).Select(_ => "abcde"[r.Next(5)]).ToArray());
        string spec = Spec("compress(text)",
            "`text` is a non-empty string of lowercase letters. Run-length encode it: every maximal run of one letter becomes the letter followed by the count of repeats. Example: compress(\"aaabbc\") -> \"a3b2c1\".");
        string reference = "def compress(text):\n    result = []\n    count = 1\n    for i in range(1, len(text)):\n        if text[i] == text[i - 1]:\n            count += 1\n        else:\n            result.append(text[i - 1] + str(count))\n            count = 1\n    result.append(text[-1] + str(count))\n    return \"\".join(result)\n";
        var tests = Tests((new JsonArray(V(text)), V(Rle(text))), (new JsonArray(V("z")), V("z1")));
        return new Case(spec, reference, "Count repeats from the second character, appending the previous letter and its count when the letter changes, and append the final run after the loop — the last run is easy to forget.", tests, "independent: itertools.groupby");
    }

    private static string Rle(string text)
    {
        var sb = new System.Text.StringBuilder();
        int i = 0;
        while (i < text.Length)
        {
            int j = i;
            while (j + 1 < text.Length && text[j + 1] == text[i]) j++;
            sb.Append(text[i]).Append(j - i + 1);
            i = j + 1;
        }
        return sb.ToString();
    }

    private static Case RunningTotal(Random r)
    {
        int[] values = List(r, Int(r, 4, 9), -9, 9);
        string spec = Spec("running_total(values)",
            "`values` is a list of integers. Return the list of cumulative sums: the k-th element is the sum of the first k+1 elements. Example: running_total([1, 2, 3]) -> [1, 3, 6].");
        string reference = "def running_total(values):\n    totals = []\n    current = 0\n    for v in values:\n        current += v\n        totals.append(current)\n    return totals\n";
        var tests = Tests((new JsonArray(V(values)), V(Cum(values))), (new JsonArray(V(Array.Empty<int>())), V(Array.Empty<int>())));
        return new Case(spec, reference, "One accumulator, appended after each addition; the empty list returns an empty list without special-casing.", tests, "independent: itertools.accumulate");
    }

    private static int[] Cum(int[] values)
    {
        var sums = new int[values.Length];
        int s = 0;
        for (int i = 0; i < values.Length; i++) { s += values[i]; sums[i] = s; }
        return sums;
    }

    private static Case TopKSum(Random r)
    {
        int n = Int(r, 4, 9), k = Int(r, 1, n);
        int[] values = List(r, n, 1, 20);
        string spec = Spec("top_k_sum(values, k)",
            "`values` is a list of integers and `k` a positive integer no greater than its length. Return the sum of the `k` largest values (with repeats counted as often as they occur). Example: top_k_sum([5, 1, 5, 2], 2) -> 10.");
        string reference = "def top_k_sum(values, k):\n    largest = sorted(values, reverse=True)[:k]\n    return sum(largest)\n";
        var tests = Tests((new JsonArray(V(values), V(k)), V(values.OrderByDescending(x => x).Take(k).Sum())), (new JsonArray(V(values), V(n)), V(values.Sum())));
        return new Case(spec, reference, "Sort descending, keep the first k, sum them — no deduplication.", tests, "independent: partial selection by repeated max removal");
    }

    private static Case Rotate(Random r)
    {
        int n = Int(r, 4, 9), k = Int(r, 1, 2 * n);
        int[] items = List(r, n, 1, 9);
        string spec = Spec("rotate_right(items, k)",
            "`items` is a list and `k` a non-negative integer. Return a new list with the elements rotated right by `k` positions (the last `k` elements come first). `k` may exceed the length, in which case it wraps around. Example: rotate_right([1, 2, 3, 4], 2) -> [3, 4, 1, 2].");
        string reference = "def rotate_right(items, k):\n    if not items:\n        return []\n    shift = k % len(items)\n    return items[-shift:] + items[:-shift] if shift else list(items)\n";
        var tests = Tests((new JsonArray(V(items), V(k)), V(Rot(items, k))), (new JsonArray(V(items), V(0)), V(items)), (new JsonArray(V(Array.Empty<int>()), V(3)), V(Array.Empty<int>())));
        return new Case(spec, reference, "Reduce k modulo the length first; with a shift of 0 the slice `items[-0:]` would be the whole list and `items[:-0]` empty, so return a copy instead.", tests, "independent: index arithmetic per position");
    }

    private static int[] Rot(int[] items, int k)
    {
        var rotated = new int[items.Length];
        for (int i = 0; i < items.Length; i++) rotated[(i + k) % items.Length] = items[i];
        return rotated;
    }

    private static Case MergeFlags(Random r)
    {
        int n = Int(r, 3, 8);
        bool[] a = Enumerable.Range(0, n).Select(_ => r.Next(2) == 0).ToArray(), b = Enumerable.Range(0, n).Select(_ => r.Next(2) == 0).ToArray();
        string spec = Spec("any_flags(a, b)",
            "`a` and `b` are lists of booleans of the same length. Return a new list where each element is True if either list has True at that position, else False. Example: any_flags([True, False], [False, False]) -> [True, False].");
        string reference = "def any_flags(a, b):\n    return [x or y for x, y in zip(a, b)]\n";
        var tests = Tests((new JsonArray(V(a), V(b)), V(Or(a, b))), (new JsonArray(V(Array.Empty<bool>()), V(Array.Empty<bool>())), V(Array.Empty<bool>())));
        return new Case(spec, reference, "zip pairs the two lists position by position; `or` on each pair gives the elementwise result.", tests, "independent: explicit loop appending");
    }

    private static bool[] Or(bool[] a, bool[] b) => a.Select((x, i) => x | b[i]).ToArray();

    private static Case FarthestPair(Random r)
    {
        int[][] pairs = Enumerable.Range(0, Int(r, 3, 7)).Select(_ => new[] { Int(r, -20, 20), Int(r, -20, 20) }).ToArray();
        int origin = Int(r, -10, 10);
        string spec = Spec("farthest_index(pairs, origin)",
            "`pairs` is a list of [x, y] pairs and `origin` an integer. Return the index of the pair whose x is farthest from `origin` (largest absolute difference); on a tie return the smallest such index. Example: farthest_index([[1, 0], [5, 0], [-5, 0]], 0) -> 1.");
        string reference = "def farthest_index(pairs, origin):\n    best_index = 0\n    best_distance = abs(pairs[0][0] - origin)\n    for index in range(1, len(pairs)):\n        distance = abs(pairs[index][0] - origin)\n        if distance > best_distance:\n            best_distance = distance\n            best_index = index\n    return best_index\n";
        var tests = Tests((new JsonArray(V(pairs.Select(p => V(p))), V(origin)), V(Far(pairs, origin))), (new JsonArray(V(new[] { V(new[] { 3, 0 }) }), V(10)), V(0)));
        return new Case(spec, reference, "Track the best index and its distance from the first pair; replace only on a strictly greater distance so ties keep the smaller index.", tests, "independent: max over (distance, -index)");
    }

    private static int Far(int[][] pairs, int origin) => pairs.Select((p, i) => (d: Math.Abs(p[0] - origin), i)).OrderByDescending(t => t.d).ThenBy(t => t.i).First().i;

    private static Case WordLengths(Random r)
    {
        string[] words = new[] { "pear", "fig", "apple", "date", "plum", "kiwi", "mango", "lime", "grape", "fig", "pear" };
        int n = Int(r, 4, words.Length);
        string[] take = words.Take(n).ToArray();
        int minLen = Int(r, 3, 5);
        string text = string.Join(" ", take);
        string spec = Spec("word_lengths(text, minimum)",
            "`text` is a string of lowercase words separated by single spaces; `minimum` an integer. Return a dict mapping each word of length at least `minimum` to its length, in the order the words first appear (a repeated word appears once). Example: word_lengths(\"a bb ccc\", 2) -> {\"bb\": 2, \"ccc\": 3}.");
        string reference = "def word_lengths(text, minimum):\n    lengths = {}\n    for word in text.split(\" \"):\n        if len(word) >= minimum and word not in lengths:\n            lengths[word] = len(word)\n    return lengths\n";
        var tests = Tests((new JsonArray(V(text), V(minLen)), V(Len(take, minLen))), (new JsonArray(V(""), V(1)), V(new Dictionary<string, int>())));
        return new Case(spec, reference, "Split, filter by length, and insert in first-seen order — the dict keeps insertion order, and a repeated word must not move.", tests, "independent: ordered dict built from reversed unique words");
    }

    private static Dictionary<string, int> Len(string[] words, int minLen)
    {
        var d = new Dictionary<string, int>();
        foreach (var w in words.Reverse()) d[w] = w.Length;
        var ordered = new Dictionary<string, int>();
        foreach (var w in words) if (w.Length >= minLen && !ordered.ContainsKey(w)) ordered[w] = d[w];
        return ordered;
    }

    private static Case BalanceReturns(Random r)
    {
        string[] steps = Enumerable.Range(0, Int(r, 6, 14)).Select(_ => r.Next(2) == 0 ? "up" : "down").ToArray();
        string spec = Spec("returns_to_zero(steps)",
            "`steps` is a list of \"up\" and \"down\". Starting at 0, each step moves by +1 or -1. Return how many times the balance is back at exactly 0 after a step (the starting 0 does not count). Example: returns_to_zero([\"up\", \"down\", \"down\"]) -> 1.");
        string reference = "def returns_to_zero(steps):\n    balance = 0\n    returns = 0\n    for step in steps:\n        balance += 1 if step == \"up\" else -1\n        if balance == 0:\n            returns += 1\n    return returns\n";
        var tests = Tests((new JsonArray(V(steps)), V(Returns(steps))), (new JsonArray(V(Array.Empty<string>())), V(0)));
        return new Case(spec, reference, "Update the balance, then test it for zero after every step; the initial state is never tested.", tests, "independent: prefix sums by counting, then count zeros after the first");
    }

    private static int Returns(string[] steps)
    {
        int b = 0, n = 0;
        foreach (var s in steps) { b += s == "up" ? 1 : -1; if (b == 0) n++; }
        return n;
    }

    private static Case SumUntil(Random r)
    {
        int[] values = List(r, Int(r, 4, 10), 1, 9);
        int stop = values[Int(r, 0, values.Length - 2)];  // the stop value occurs, and not last, so there is a sum and a remainder
        string spec = Spec("sum_until(values, stop)",
            "`values` is a list of integers. Add elements from the left until an element equal to `stop` is reached (that element is not added), then stop. Return a tuple (sum, count) of the elements added before stopping. The list always contains `stop`. Example: sum_until([2, 3, 9, 4], 9) -> (5, 2).");
        string reference = "def sum_until(values, stop):\n    total = 0\n    count = 0\n    for v in values:\n        if v == stop:\n            break\n        total += v\n        count += 1\n    return total, count\n";
        var tests = Tests((new JsonArray(V(values), V(stop)), V((values.TakeWhile(v => v != stop).Sum(), values.TakeWhile(v => v != stop).Count()))), (new JsonArray(V(new[] { 5, 1 }), V(5)), V((0, 0))));
        return new Case(spec, reference, "Break on the stop value before adding it; the count is the number of elements added, not the index of the stop.", tests, "independent: index of stop, then sum of the prefix");
    }
}
