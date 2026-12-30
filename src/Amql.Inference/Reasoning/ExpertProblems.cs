namespace Amql.Inference.Reasoning;

/// <summary>
/// The third suite, for a model that saturates the hard one: the same idea of relating things
/// under a rule, at a size where a 35B-class model without reasoning misses a third of the
/// cases. Every answer is a non-negative whole number computed by brute force or direct
/// evaluation. The families:
/// <list type="bullet">
/// <item><c>registers</c>: twenty-two to thirty updates on six registers, a third of them conditional.</item>
/// <item><c>chain</c>: people's ages through shuffled relations, three to five hops from the one given.</item>
/// <item><c>seating</c>: seven people through five to ten clues that admit one arrangement.</item>
/// <item><c>routes</c>: the cheapest one-way route between nine towns, at least four roads long.</item>
/// <item><c>schedule</c>: tasks through durations and precedence; the critical path.</item>
/// <item><c>logic</c>: how many assignments of six variables satisfy eight to ten disjunctions.</item>
/// <item><c>swaps</c>: nine items through fourteen to eighteen rearrangements.</item>
/// <item><c>counting</c>: a count under divisibility and digit constraints.</item>
/// </list>
/// Each family has a second solver in the tests that reads the prompt text back with its own
/// parser, so a rule mis-stated in the text cannot pass as a right answer.
/// </summary>
internal static class ExpertProblems
{
    private static readonly string[] Names = ["Ava", "Ben", "Cleo", "Dev", "Eli", "Fay", "Gus", "Hana", "Ivo", "Jun", "Kai", "Lena", "Mira", "Ned", "Ora", "Pim"];

    public static readonly IReadOnlyDictionary<string, Func<Random, Problem>> Families =
        new Dictionary<string, Func<Random, Problem>>(StringComparer.Ordinal)
        {
            ["registers"] = Registers,
            ["chain"] = Chain,
            ["seating"] = Seating,
            ["routes"] = Routes,
            ["schedule"] = Schedule,
            ["logic"] = Logic,
            ["swaps"] = Swaps,
            ["counting"] = Counting,
        };

    private static T Pick<T>(Random r, IReadOnlyList<T> items) => items[r.Next(items.Count)];

    private static T[] Shuffled<T>(Random r, IEnumerable<T> items)
    {
        var a = items.ToArray();
        for (int i = a.Length - 1; i > 0; i--)
        {
            int j = r.Next(i + 1);
            (a[i], a[j]) = (a[j], a[i]);
        }
        return a;
    }

    private static IEnumerable<(T A, T B)> Pairs<T>(IReadOnlyList<T> items)
    {
        for (int i = 0; i < items.Count; i++)
        {
            for (int j = i + 1; j < items.Count; j++)
            {
                yield return (items[i], items[j]);
            }
        }
    }

    private static string JoinNames(string[] names) => names.Length == 1 ? names[0] : string.Join(" and ", names);

    private static Problem Registers(Random r)
    {
        string[] keys = ["p", "q", "r", "s", "t", "u"];
        while (true)
        {
            var v = keys.ToDictionary(k => k, _ => (long)r.Next(2, 10));
            var lines = new List<string> { string.Join(", ", keys.Select(k => $"{k} = {v[k]}")) + "." };
            for (int i = 0, steps = r.Next(22, 31); i < steps; i++)
            {
                string a = Pick(r, keys);
                string b = Pick(r, keys.Where(k => k != a).ToArray());
                switch (r.Next(8))
                {
                    case 0: lines.Add($"{a} = {a} + {b}."); v[a] += v[b]; break;
                    case 1: lines.Add($"{a} = {a} - {b}."); v[a] -= v[b]; break;
                    case 2: lines.Add($"Swap {a} and {b}."); (v[a], v[b]) = (v[b], v[a]); break;
                    case 3:
                        string c = Pick(r, keys.Where(k => k != a && k != b).ToArray());
                        lines.Add($"{a} = {a} + {b} + {c}."); v[a] += v[b] + v[c]; break;
                    case 4: lines.Add($"{a} = 2 * {a} - {b}."); v[a] = 2 * v[a] - v[b]; break;
                    case 5:
                        lines.Add($"If {a} is greater than {b}, then {a} = {a} - {b}; otherwise {b} = {b} + {a}.");
                        if (v[a] > v[b]) v[a] -= v[b]; else v[b] += v[a]; break;
                    case 6:
                        lines.Add($"If {a} is even, then {a} = {a} + 2; otherwise {a} = {a} - 1.");
                        v[a] = v[a] % 2 == 0 ? v[a] + 2 : v[a] - 1; break;
                    default: lines.Add($"{a} = {b}."); v[a] = v[b]; break;
                }
            }
            var askable = keys.Where(k => v[k] >= 0 && v[k] < 1_000_000).ToArray();
            if (askable.Length == 0)
            {
                continue;
            }
            string ask = Pick(r, askable);
            return new("registers", $"Run these steps in order. {string.Join(" ", lines)} What is the final value of {ask}?", v[ask]);
        }
    }

    private static Problem Chain(Random r)
    {
        string[] names = Shuffled(r, Names).Take(r.Next(7, 10)).ToArray();
        string root = names[0];
        for (int attempt = 0; attempt < 40; attempt++)
        {
            var age = new Dictionary<string, long> { [root] = 2L * r.Next(2, 13) };
            var depth = new Dictionary<string, int> { [root] = 0 };
            var stmts = new List<string> { $"{root} is {age[root]} years old." };
            bool ok = true;
            for (int i = 1; i < names.Length && ok; i++)
            {
                string name = names[i];
                bool found = false;
                for (int tries = 0; tries < 30 && !found; tries++)
                {
                    string parent = names[r.Next(i)];
                    int n = r.Next(1, 7), kind = r.Next(5);
                    long a;
                    string text;
                    switch (kind)
                    {
                        case 0: a = age[parent] + n; text = $"{name} is {n} years older than {parent}."; break;
                        case 1: a = age[parent] - n; text = $"{name} is {n} years younger than {parent}."; break;
                        case 2: a = 2 * age[parent]; text = $"{name} is twice as old as {parent}."; break;
                        case 3: a = age[parent] / 2; text = $"{name} is half as old as {parent}."; break;
                        default: a = age[parent] + 2L * n; text = $"{name} is {2 * n} years older than {parent}."; break;
                    }
                    if (a > 0 && a < 400 && (kind != 3 || age[parent] % 2 == 0))
                    {
                        age[name] = a; depth[name] = depth[parent] + 1; stmts.Add(text); found = true;
                    }
                }
                if (!found)
                {
                    ok = false;
                }
            }
            if (!ok)
            {
                continue;
            }
            var askable = names.Where(n => depth[n] >= 3).ToArray();
            if (askable.Length == 0)
            {
                continue;
            }
            string ask = Pick(r, askable);
            return new("chain", $"Here are facts about the ages of several people: {string.Join(" ", Shuffled(r, stmts))} How old is {ask}?", age[ask]);
        }
        throw new InvalidOperationException("chain: no problem after 40 attempts");
    }

    // Every arrangement of seven people in seven seats that passes the tests (at most 5,040).
    private static int CountSeatings(IReadOnlyList<string> people, IReadOnlyList<Func<Dictionary<string, int>, bool>> tests)
    {
        int count = 0;
        var at = new List<int>();
        var remaining = new List<int> { 1, 2, 3, 4, 5, 6, 7 };
        void Place()
        {
            if (at.Count == people.Count)
            {
                var arr = people.Select((p, i) => (p, at[i])).ToDictionary(x => x.p, x => x.Item2);
                if (tests.All(t => t(arr)))
                {
                    count++;
                }
                return;
            }
            for (int i = 0; i < remaining.Count; i++)
            {
                int seat = remaining[i];
                remaining.RemoveAt(i); at.Add(seat);
                Place();
                at.RemoveAt(at.Count - 1); remaining.Insert(i, seat);
            }
        }
        Place();
        return count;
    }

    private static Problem Seating(Random r)
    {
        for (int attempt = 0; attempt < 40; attempt++)
        {
            string[] people = Shuffled(r, Names).Take(7).ToArray();
            int[] seats = Shuffled(r, Enumerable.Range(1, 7)).ToArray();
            var at = people.Select((p, i) => (p, s: seats[i])).ToDictionary(x => x.p, x => x.s);
            var candidates = new List<(string Text, string[] Who, Func<Dictionary<string, int>, bool> Test)>();
            foreach (string p in people)
            {
                if (r.NextDouble() < 0.35)
                {
                    int seat = at[p];
                    candidates.Add(($"{p} is in seat {seat}.", [p], a => a[p] == seat));
                }
                if (r.NextDouble() < 0.25)
                {
                    int seat = Pick(r, Enumerable.Range(1, 7).Where(s => s != at[p]).ToArray());
                    candidates.Add(($"{p} is not in seat {seat}.", [p], a => a[p] != seat));
                }
            }
            foreach (var (x, y) in Pairs(people))
            {
                (string l, string rr) = at[x] < at[y] ? (x, y) : (y, x);
                if (r.NextDouble() < 0.5)
                {
                    candidates.Add(($"{l} sits somewhere to the left of {rr}.", [l, rr], a => a[l] < a[rr]));
                }
                if (Math.Abs(at[x] - at[y]) == 1 && r.NextDouble() < 0.5)
                {
                    candidates.Add(($"{x} and {y} sit next to each other.", [x, y], a => Math.Abs(a[x] - a[y]) == 1));
                }
                if (Math.Abs(at[x] - at[y]) == 2 && r.NextDouble() < 0.5)
                {
                    candidates.Add(($"There is exactly one seat between {x} and {y}.", [x, y], a => Math.Abs(a[x] - a[y]) == 2));
                }
                if (at[x] == at[y] + 1 && r.NextDouble() < 0.5)
                {
                    candidates.Add(($"{x} sits immediately to the right of {y}.", [x, y], a => a[x] == a[y] + 1));
                }
            }
            var chosen = new List<(string Text, Func<Dictionary<string, int>, bool> Test)>();
            int count = CountSeatings(people, []);
            foreach (var c in Shuffled(r, candidates))
            {
                if (count == 1)
                {
                    break;
                }
                int n = CountSeatings(people, chosen.Select(x => x.Test).Append(c.Test).ToArray());
                if (n < count)
                {
                    chosen.Add((c.Text, c.Test)); count = n;
                }
            }
            if (count != 1 || chosen.Count < 5 || chosen.Count > 10)
            {
                continue;
            }
            var (qx, qy) = Pick(r, Pairs(people).ToArray());
            bool bySeat = r.NextDouble() < 0.5;
            return new("seating", $"Seven people, {string.Join(", ", people)}, sit in a row of seven seats numbered 1 to 7 from left to right. " +
                $"{string.Join(" ", chosen.Select(c => c.Text))} " +
                (bySeat ? $"How many seats are between {qx} and {qy}?" : $"In which seat, counting from the left (seat 1 is the leftmost), does {qx} sit?"),
                bySeat ? Math.Abs(at[qx] - at[qy]) - 1 : at[qx]);
        }
        throw new InvalidOperationException("seating: no problem after 40 attempts");
    }

    private static Problem Routes(Random r)
    {
        const int n = 9;
        string[] towns = ["A", "B", "C", "D", "E", "F", "G", "H", "I"];
        // A cheapest route of four roads or more is the point of the family, and at this density
        // it comes up in about one attempt in forty: enough attempts make a seed never fail.
        for (int attempt = 0; attempt < 1000; attempt++)
        {
            var cost = new int[n, n];
            var roads = new List<string>();
            for (int i = 0; i < n; i++)
            {
                for (int j = 0; j < n; j++)
                {
                    if (i != j && !(i == 0 && j == n - 1) && r.NextDouble() < 0.42)
                    {
                        cost[i, j] = r.Next(2, 21);
                        roads.Add($"{towns[i]} to {towns[j]} costs {cost[i, j]}");
                    }
                }
            }
            // Bellman-Ford: relax every road n times; with positive costs the result is exact.
            var dist = Enumerable.Repeat(long.MaxValue / 4, n).ToArray();
            dist[0] = 0;
            for (int pass = 0; pass < n; pass++)
            {
                for (int i = 0; i < n; i++)
                {
                    for (int j = 0; j < n; j++)
                    {
                        if (cost[i, j] > 0 && dist[i] + cost[i, j] < dist[j])
                        {
                            dist[j] = dist[i] + cost[i, j];
                        }
                    }
                }
            }
            int hops = 0;
            if (dist[n - 1] < long.MaxValue / 4)
            {
                int j = n - 1;
                while (j != 0 && hops <= n)
                {
                    for (int i = 0; i < n; i++)
                    {
                        if (cost[i, j] > 0 && dist[i] + cost[i, j] == dist[j])
                        {
                            j = i;
                            break;
                        }
                    }
                    hops++;
                }
            }
            if (dist[n - 1] < long.MaxValue / 4 && hops is >= 4 and <= n)
            {
                return new("routes", $"One-way roads between nine towns have these costs: {string.Join("; ", Shuffled(r, roads))}. " +
                    $"What is the lowest total cost of travelling from A to I?", dist[n - 1]);
            }
        }
        throw new InvalidOperationException("routes: no problem after 1000 attempts");
    }

    private static Problem Schedule(Random r)
    {
        string[] all = ["A", "B", "C", "D", "E", "F", "G", "H"];
        string[] tasks = all[..r.Next(7, 9)];
        var dur = tasks.ToDictionary(t => t, _ => (long)r.Next(2, 10));
        var preds = new Dictionary<string, string[]> { [tasks[0]] = [] };
        for (int i = 1; i < tasks.Length; i++)
        {
            preds[tasks[i]] = Shuffled(r, tasks[..i]).Take(r.Next(1, Math.Min(2, i) + 1)).ToArray();
        }
        // With unlimited workers the fewest hours is the longest chain of durations.
        var finish = new Dictionary<string, long>();
        long Longest(string t)
        {
            if (finish.TryGetValue(t, out long f)) return f;
            long before = preds[t].Length == 0 ? 0 : preds[t].Max(Longest);
            return finish[t] = dur[t] + before;
        }
        long makespan = tasks.Max(Longest);
        var stmts = tasks.Select(t => $"{t} takes {dur[t]} hours.").ToList();
        for (int i = 1; i < tasks.Length; i++)
        {
            stmts.Add($"{tasks[i]} cannot start until {JoinNames(preds[tasks[i]])} {(preds[tasks[i]].Length == 1 ? "is" : "are")} finished.");
        }
        return new("schedule", $"A project has these tasks: {string.Join(" ", Shuffled(r, stmts))} " +
            $"With as many workers as needed, what is the fewest hours in which every task can be finished?", makespan);
    }

    private static Problem Logic(Random r)
    {
        string[] vars = ["p", "q", "r", "s", "t", "u"];
        long Count(IReadOnlyList<string[]> clauses)
        {
            long total = 0;
            for (int mask = 0; mask < 64; mask++)
            {
                bool all = true;
                foreach (var clause in clauses)
                {
                    bool any = false;
                    foreach (string lit in clause)
                    {
                        bool neg = lit.StartsWith("not ", StringComparison.Ordinal);
                        string v = neg ? lit[4..] : lit;
                        bool value = (mask >> Array.IndexOf(vars, v) & 1) == 1;
                        if (neg ? !value : value)
                        {
                            any = true;
                            break;
                        }
                    }
                    if (!any)
                    {
                        all = false;
                        break;
                    }
                }
                if (all)
                {
                    total++;
                }
            }
            return total;
        }
        for (int attempt = 0; attempt < 60; attempt++)
        {
            var clauses = new List<string[]>();
            for (int i = 0, k = r.Next(8, 11); i < k; i++)
            {
                clauses.Add(Shuffled(r, vars).Take(r.Next(2, 4)).Select(v => (r.NextDouble() < 0.4 ? "not " : "") + v).ToArray());
            }
            long total = Count(clauses);
            if (total is < 2 or > 40)
            {
                continue;
            }
            string statements = string.Join("; ", clauses.Select(c => $"at least one of {string.Join(", ", c)} is true"));
            return new("logic", $"Each of {string.Join(", ", vars)} is either true or false. The following statements must all be true: " +
                $"{char.ToUpperInvariant(statements[0])}{statements[1..]}. " +
                $"How many different assignments of true and false to the six variables make every statement true?", total);
        }
        throw new InvalidOperationException("logic: no problem after 60 attempts");
    }

    private static Problem Swaps(Random r)
    {
        for (int attempt = 0; attempt < 40; attempt++)
        {
            var row = Enumerable.Range(1, 10).Take(9).ToList();
            var ops = new List<string>();
            for (int i = 0, n = r.Next(14, 19); i < n; i++)
            {
                int a = r.Next(1, 10);
                int b = Pick(r, Enumerable.Range(1, 9).Where(p => p != a).ToArray());
                switch (r.Next(5))
                {
                    case 0:
                        ops.Add($"Swap the items in positions {a} and {b}.");
                        (row[a - 1], row[b - 1]) = (row[b - 1], row[a - 1]); break;
                    case 1:
                        ops.Add($"Move the item in position {a} to position {b}.");
                        int x = row[a - 1]; row.RemoveAt(a - 1); row.Insert(b - 1, x); break;
                    case 2:
                        int lo = r.Next(1, 8), hi = r.Next(lo + 2, 10);
                        ops.Add($"Reverse the order of the items in positions {lo} through {hi}.");
                        row = row.Take(lo - 1).Concat(row.Skip(lo - 1).Take(hi - lo + 1).Reverse()).Concat(row.Skip(hi)).ToList(); break;
                    case 3:
                        int k = r.Next(1, 9);
                        ops.Add($"Rotate the row to the left by {k} places.");
                        row = row.Skip(k).Concat(row.Take(k)).ToList(); break;
                    default:
                        ops.Add($"Swap the items numbered {a} and {b}.");
                        int ia = row.IndexOf(a), ib = row.IndexOf(b);
                        (row[ia], row[ib]) = (row[ib], row[ia]); break;
                }
            }
            bool byPosition = r.NextDouble() < 0.5;
            int p = r.Next(1, 10);
            return new("swaps", "Nine items numbered 1 to 9 sit in a row, in order from left to right. Apply these operations one at a time: " +
                $"{string.Join(" ", ops)} " +
                (byPosition ? $"Which number is in position {p} (counting from the left) afterwards?" : $"In which position (counting from the left) is the number {row[p - 1]} afterwards?"),
                byPosition ? row[p - 1] : p);
        }
        throw new InvalidOperationException("swaps: no problem after 40 attempts");
    }

    private static Problem Counting(Random r)
    {
        int n = r.Next(150, 401);
        int a = r.Next(3, 10);
        int b = Pick(r, new[] { 4, 5, 6, 7, 8, 9, 10, 11, 12 }.Where(x => x != a).ToArray());
        int c = Pick(r, new[] { 5, 6, 7, 8, 9, 10, 11, 12, 13 }.Where(x => x != a && x != b).ToArray());
        int d = Pick(r, new[] { 1, 2, 3, 5, 7, 8 });
        long answer = 0;
        for (int k = 1; k <= n; k++)
        {
            if ((k % a == 0 || k % b == 0) && k % c != 0 && !k.ToString().Contains((char)('0' + d)))
            {
                answer++;
            }
        }
        return new("counting", $"How many whole numbers from 1 to {n} are divisible by {a} or by {b}, are not divisible by {c}, " +
            $"and do not contain the digit {d}?", answer);
    }
}
