using System.Text.RegularExpressions;
using Amql.Inference.Reasoning;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// The expert suite without a model: fixed by its seed, and — for every family — right by a
/// second solver that reads the prompt text back with its own parser and its own representation.
/// A rule mis-stated in the text, or an answer computed from a layout the text does not
/// describe, fails here rather than as a wrong score later.
/// </summary>
public class ExpertProblemsTests
{
    private const int Seeds = 12;

    private static IEnumerable<Problem> Of(string family, int seeds = Seeds, int level = 1) =>
        Enumerable.Range(1, seeds).Select(s => ProblemSuite.Generate(s * 7919 + family.Length + level * 104729, 1, [family], "expert", level)[0]);

    // Every solver at the harder level too, where the sizes differ: eight seats, ten towns, twelve items.
    private static IEnumerable<Problem> Both(string family) => Of(family).Concat(Of(family, 6, 2));

    private static string[] Sentences(string body) =>
        Regex.Split(body, @"(?<=\.)\s+").Where(s => s.Length > 0).ToArray();

    [Fact]
    public void The_Suite_Is_Fixed_By_Its_Seed()
    {
        var a = ProblemSuite.Generate(101, 10, suite: "expert");
        Assert.Equal(a, ProblemSuite.Generate(101, 10, suite: "expert"));
        Assert.Equal(10 * ProblemSuite.ExpertFamilies.Count, a.Count);
        Assert.NotEqual(a, ProblemSuite.Generate(102, 10, suite: "expert"));
        Assert.Throws<ArgumentException>(() => ProblemSuite.Generate(1, 1, suite: "impossible"));
        Assert.Throws<ArgumentException>(() => ProblemSuite.Generate(1, 1, ["plan"], "expert"));
        var harder = ProblemSuite.Generate(101, 10, suite: "expert", level: 2);
        Assert.Equal(harder, ProblemSuite.Generate(101, 10, suite: "expert", level: 2));
        Assert.NotEqual(a, harder);
        Assert.Throws<ArgumentException>(() => ProblemSuite.Generate(1, 1, suite: "expert", level: 3));
        Assert.Throws<ArgumentException>(() => ProblemSuite.Generate(1, 1, suite: "hard", level: 2));
    }

    [Fact]
    public void Every_Answer_Is_A_Non_Negative_Whole_Number()
    {
        foreach (var p in ProblemSuite.Generate(9, 6, suite: "expert").Concat(ProblemSuite.Generate(9, 6, suite: "expert", level: 2)))
        {
            Assert.True(p.Answer >= 0, $"{p.Family}: {p.Answer}\n{p.Prompt}");
        }
    }

    [Fact]
    public void Registers_Replay_From_The_Text()
    {
        foreach (var p in Both("registers"))
        {
            var m = Regex.Match(p.Prompt, @"^Run these steps in order\. (.+) What is the final value of (\w)\?$");
            Assert.True(m.Success, p.Prompt);
            var lines = Sentences(m.Groups[1].Value);
            var v = new Dictionary<string, long>();
            foreach (var part in lines[0][..^1].Split(", "))
            {
                var kv = part.Split(" = ");
                v[kv[0]] = long.Parse(kv[1]);
            }
            long Val(string t) => char.IsDigit(t[0]) ? long.Parse(t) : v[t];
            void Assign(string s)
            {
                var copy = Regex.Match(s, @"^(\w) = (\w)$");
                if (copy.Success)
                {
                    v[copy.Groups[1].Value] = v[copy.Groups[2].Value];
                    return;
                }
                var sum = Regex.Match(s, @"^(\w) = (\S+) ([+-]) (\S+)$");
                Assert.True(sum.Success, s);
                v[sum.Groups[1].Value] = Val(sum.Groups[2].Value) + (sum.Groups[3].Value == "+" ? 1 : -1) * Val(sum.Groups[4].Value);
            }
            foreach (var line in lines.Skip(1))
            {
                Match x;
                if ((x = Regex.Match(line, @"^(\w) = (\w) \+ (\w) \+ (\w)\.$")).Success) v[x.Groups[1].Value] = v[x.Groups[2].Value] + v[x.Groups[3].Value] + v[x.Groups[4].Value];
                else if ((x = Regex.Match(line, @"^(\w) = 2 \* (\w) - (\w)\.$")).Success) v[x.Groups[1].Value] = 2 * v[x.Groups[2].Value] - v[x.Groups[3].Value];
                else if ((x = Regex.Match(line, @"^Swap (\w) and (\w)\.$")).Success) (v[x.Groups[1].Value], v[x.Groups[2].Value]) = (v[x.Groups[2].Value], v[x.Groups[1].Value]);
                else if ((x = Regex.Match(line, @"^If (\w) is greater than (\w), then (.+); otherwise (.+)\.$")).Success) Assign(v[x.Groups[1].Value] > v[x.Groups[2].Value] ? x.Groups[3].Value : x.Groups[4].Value);
                else if ((x = Regex.Match(line, @"^If (\w) is even, then (.+); otherwise (.+)\.$")).Success) Assign(v[x.Groups[1].Value] % 2 == 0 ? x.Groups[2].Value : x.Groups[3].Value);
                else if ((x = Regex.Match(line, @"^(\w) = (\w) ([+-]) (\w+)\.$")).Success) v[x.Groups[1].Value] = Val(x.Groups[2].Value) + (x.Groups[3].Value == "+" ? 1 : -1) * Val(x.Groups[4].Value);
                else if ((x = Regex.Match(line, @"^(\w) = (\w)\.$")).Success) v[x.Groups[1].Value] = v[x.Groups[2].Value];
                else Assert.Fail("step not understood: " + line);
            }
            Assert.True(v[m.Groups[2].Value] >= 0, p.Prompt);
            Assert.Equal(v[m.Groups[2].Value], p.Answer);
        }
    }

    [Fact]
    public void Chain_Solves_By_Fixpoint_Over_The_Facts()
    {
        foreach (var p in Both("chain"))
        {
            var m = Regex.Match(p.Prompt, @"^Here are facts about the ages of several people: (.+) How old is (\w+)\?$");
            Assert.True(m.Success, p.Prompt);
            var known = new Dictionary<string, long>();
            var facts = new List<(string Who, string Of, Func<long, long> F)>();
            foreach (var s in Sentences(m.Groups[1].Value))
            {
                Match x;
                if ((x = Regex.Match(s, @"^(\w+) is (\d+) years old\.$")).Success) known[x.Groups[1].Value] = long.Parse(x.Groups[2].Value);
                else if ((x = Regex.Match(s, @"^(\w+) is (\d+) years older than (\w+)\.$")).Success) facts.Add((x.Groups[1].Value, x.Groups[3].Value, v => v + long.Parse(x.Groups[2].Value)));
                else if ((x = Regex.Match(s, @"^(\w+) is (\d+) years younger than (\w+)\.$")).Success) facts.Add((x.Groups[1].Value, x.Groups[3].Value, v => v - long.Parse(x.Groups[2].Value)));
                else if ((x = Regex.Match(s, @"^(\w+) is twice as old as (\w+)\.$")).Success) facts.Add((x.Groups[1].Value, x.Groups[2].Value, v => 2 * v));
                else if ((x = Regex.Match(s, @"^(\w+) is half as old as (\w+)\.$")).Success) facts.Add((x.Groups[1].Value, x.Groups[2].Value, v => v / 2));
                else Assert.Fail("fact not understood: " + s);
            }
            for (bool changed = true; changed;)
            {
                changed = false;
                foreach (var (who, of, f) in facts)
                {
                    if (!known.ContainsKey(who) && known.TryGetValue(of, out long base_))
                    {
                        known[who] = f(base_);
                        changed = true;
                    }
                }
            }
            Assert.Equal(known[m.Groups[2].Value], p.Answer);
        }
    }

    [Fact]
    public void Seating_Is_Unique_Under_A_Backtracking_Search()
    {
        foreach (var p in Both("seating"))
        {
            var m = Regex.Match(p.Prompt, @"^\w+ people, (.+?), sit in a row of \w+ seats numbered 1 to (\d+) from left to right\. (.+?) (?:How many seats|In which seat)");
            Assert.True(m.Success, p.Prompt);
            string[] people = m.Groups[1].Value.Split(", ");
            int seats = int.Parse(m.Groups[2].Value);
            var tests = new List<(string[] Who, Func<Dictionary<string, int>, bool> Test)>();
            foreach (var s in Sentences(m.Groups[3].Value))
            {
                Match x;
                if ((x = Regex.Match(s, @"^(\w+) is in seat (\d+)\.$")).Success) { string n = x.Groups[1].Value; int seat = int.Parse(x.Groups[2].Value); tests.Add(([n], a => a[n] == seat)); }
                else if ((x = Regex.Match(s, @"^(\w+) is not in seat (\d+)\.$")).Success) { string n = x.Groups[1].Value; int seat = int.Parse(x.Groups[2].Value); tests.Add(([n], a => a[n] != seat)); }
                else if ((x = Regex.Match(s, @"^(\w+) sits somewhere to the left of (\w+)\.$")).Success) { string l = x.Groups[1].Value, r = x.Groups[2].Value; tests.Add(([l, r], a => a[l] < a[r])); }
                else if ((x = Regex.Match(s, @"^(\w+) sits immediately to the right of (\w+)\.$")).Success) { string r = x.Groups[1].Value, l = x.Groups[2].Value; tests.Add(([r, l], a => a[r] == a[l] + 1)); }
                else if ((x = Regex.Match(s, @"^(\w+) and (\w+) sit next to each other\.$")).Success) { string a_ = x.Groups[1].Value, b_ = x.Groups[2].Value; tests.Add(([a_, b_], a => Math.Abs(a[a_] - a[b_]) == 1)); }
                else if ((x = Regex.Match(s, @"^There is exactly one seat between (\w+) and (\w+)\.$")).Success) { string a_ = x.Groups[1].Value, b_ = x.Groups[2].Value; tests.Add(([a_, b_], a => Math.Abs(a[a_] - a[b_]) == 2)); }
                else Assert.Fail("clue not understood: " + s + "\n" + p.Prompt);
            }
            var solutions = new List<Dictionary<string, int>>();
            var at = new Dictionary<string, int>();
            var used = new HashSet<int>();
            void Place(int i)
            {
                if (tests.Any(t => t.Who.All(w => at.ContainsKey(w)) && !t.Test(at)))
                {
                    return;
                }
                if (i == people.Length)
                {
                    solutions.Add(new Dictionary<string, int>(at));
                    return;
                }
                for (int seat = 1; seat <= seats && solutions.Count < 2; seat++)
                {
                    if (used.Add(seat))
                    {
                        at[people[i]] = seat;
                        Place(i + 1);
                        at.Remove(people[i]);
                        used.Remove(seat);
                    }
                }
            }
            Place(0);
            Assert.True(solutions.Count == 1, $"the clues admit {solutions.Count} arrangements\n{p.Prompt}");
            var q = Regex.Match(p.Prompt, @"How many seats are between (\w+) and (\w+)\?");
            long expected = q.Success ? Math.Abs(solutions[0][q.Groups[1].Value] - solutions[0][q.Groups[2].Value]) - 1 : solutions[0][Regex.Match(p.Prompt, @"does (\w+) sit\?").Groups[1].Value];
            Assert.Equal(expected, p.Answer);
        }
    }

    [Fact]
    public void Routes_Are_Cheapest_By_Dijkstra()
    {
        foreach (var p in Both("routes"))
        {
            var list = Regex.Match(p.Prompt, @"have these costs: (.+)\. What is the lowest total cost").Groups[1].Value;
            var edges = new Dictionary<string, Dictionary<string, long>>();
            foreach (var road in list.Split("; "))
            {
                var x = Regex.Match(road, @"^([A-L]) to ([A-L]) costs (\d+)$");
                Assert.True(x.Success, road);
                (edges.TryGetValue(x.Groups[1].Value, out var to) ? to : edges[x.Groups[1].Value] = new()) [x.Groups[2].Value] = long.Parse(x.Groups[3].Value);
            }
            var done = new HashSet<string>();
            var dist = new Dictionary<string, long> { ["A"] = 0 };
            while (true)
            {
                string? best = dist.Keys.Where(t => !done.Contains(t)).OrderBy(t => dist[t]).FirstOrDefault();
                if (best is null)
                {
                    break;
                }
                done.Add(best);
                if (edges.TryGetValue(best, out var to))
                {
                    foreach (var (town, c) in to)
                    {
                        if (dist[best] + c < dist.GetValueOrDefault(town, long.MaxValue / 2))
                        {
                            dist[town] = dist[best] + c;
                        }
                    }
                }
            }
            var asked = Regex.Match(p.Prompt, @"travelling from ([A-L]) to ([A-L])\?");
            Assert.True(asked.Success, p.Prompt);
            Assert.True(dist.ContainsKey(asked.Groups[2].Value), p.Prompt);
            Assert.Equal(dist[asked.Groups[2].Value], p.Answer);
        }
    }

    [Fact]
    public void Schedule_Is_The_Longest_Path_By_Depth_First_Search()
    {
        foreach (var p in Both("schedule"))
        {
            var body = Regex.Match(p.Prompt, @"^A project has these tasks: (.+) With as many workers").Groups[1].Value;
            var dur = new Dictionary<string, long>();
            var needs = new Dictionary<string, string[]>();
            foreach (var s in Sentences(body))
            {
                Match x;
                if ((x = Regex.Match(s, @"^(\w) takes (\d+) hours\.$")).Success) dur[x.Groups[1].Value] = long.Parse(x.Groups[2].Value);
                else if ((x = Regex.Match(s, @"^(\w) cannot start until (.+?) (?:is|are) finished\.$")).Success) needs[x.Groups[1].Value] = x.Groups[2].Value.Split(" and ");
                else Assert.Fail("statement not understood: " + s);
            }
            var memo = new Dictionary<string, long>();
            long Longest(string t)
            {
                if (memo.TryGetValue(t, out long v))
                {
                    return v;
                }
                var before = needs.GetValueOrDefault(t) ?? Array.Empty<string>();
                return memo[t] = dur[t] + (before.Length == 0 ? 0 : before.Max(Longest));
            }
            Assert.Equal(dur.Keys.Max(Longest), p.Answer);
        }
    }

    [Fact]
    public void Logic_Counts_By_Shannon_Expansion()
    {
        foreach (var p in Both("logic"))
        {
            string[] vars = Regex.Match(p.Prompt, @"^Each of (.+?) is either true or false\.").Groups[1].Value.Split(", ");
            var body = Regex.Match(p.Prompt, @"must all be true: (.+?)\. How many different assignments").Groups[1].Value;
            var clauses = body.Split("; ").Select(text =>
            {
                var x = Regex.Match(text, @"^[Aa]t least one of (.+?) is true$");
                Assert.True(x.Success, text);
                return x.Groups[1].Value.Split(", ").Select(lit => (Neg: lit.StartsWith("not "), V: lit.StartsWith("not ") ? lit[4..] : lit)).ToArray();
            }).ToArray();
            bool Satisfied(Dictionary<string, bool> a) => clauses.All(c => c.Any(l => a.TryGetValue(l.V, out bool v) && (l.Neg ? !v : v)));
            bool Falsified(Dictionary<string, bool> a) => clauses.Any(c => c.All(l => a.TryGetValue(l.V, out bool v) && (l.Neg ? v : !v)));
            long Expand(int depth, Dictionary<string, bool> a)
            {
                if (Falsified(a))
                {
                    return 0;
                }
                if (depth == vars.Length)
                {
                    return Satisfied(a) ? 1 : 0;
                }
                var t = new Dictionary<string, bool>(a) { [vars[depth]] = true };
                var f = new Dictionary<string, bool>(a) { [vars[depth]] = false };
                return Expand(depth + 1, t) + Expand(depth + 1, f);
            }
            Assert.Equal(Expand(0, new()), p.Answer);
        }
    }

    [Fact]
    public void Swaps_Track_Each_Item_s_Position()
    {
        foreach (var p in Both("swaps"))
        {
            var body = Regex.Match(p.Prompt, @"Apply these operations one at a time: (.+?) (?:Which number|In which position)").Groups[1].Value;
            int items = int.Parse(Regex.Match(p.Prompt, @"items numbered 1 to (\d+) sit in a row").Groups[1].Value);
            var pos = Enumerable.Range(1, items + 1).ToDictionary(item => (long)item, item => (long)item);
            long At(int position) => pos.First(kv => kv.Value == position).Key;
            long[] Between(long lo, long hi) => pos.Keys.Where(item => pos[item] >= lo && pos[item] <= hi).ToArray();
            foreach (var op in Sentences(body))
            {
                Match x;
                if ((x = Regex.Match(op, @"^Swap the items in positions (\d+) and (\d+)\.$")).Success)
                {
                    long a_ = At(int.Parse(x.Groups[1].Value)), b_ = At(int.Parse(x.Groups[2].Value));
                    pos[a_] = int.Parse(x.Groups[2].Value); pos[b_] = int.Parse(x.Groups[1].Value);
                }
                else if ((x = Regex.Match(op, @"^Move the item in position (\d+) to position (\d+)\.$")).Success)
                {
                    long from = int.Parse(x.Groups[1].Value), to = int.Parse(x.Groups[2].Value), moved = At((int)from);
                    foreach (long item in Between(Math.Min(from, to), Math.Max(from, to)))
                    {
                        if (item != moved)
                        {
                            pos[item] += from < to ? -1 : 1;
                        }
                    }
                    pos[moved] = to;
                }
                else if ((x = Regex.Match(op, @"^Reverse the order of the items in positions (\d+) through (\d+)\.$")).Success)
                {
                    long lo = int.Parse(x.Groups[1].Value), hi = int.Parse(x.Groups[2].Value);
                    foreach (long item in Between(lo, hi))
                    {
                        pos[item] = lo + hi - pos[item];
                    }
                }
                else if ((x = Regex.Match(op, @"^Rotate the row to the left by (\d+) places\.$")).Success)
                {
                    long k = int.Parse(x.Groups[1].Value);
                    foreach (long item in pos.Keys.ToArray())
                    {
                        pos[item] = (pos[item] - 1 - k + 2 * items) % items + 1;
                    }
                }
                else if ((x = Regex.Match(op, @"^Swap the items numbered (\d+) and (\d+)\.$")).Success)
                {
                    long a_ = int.Parse(x.Groups[1].Value), b_ = int.Parse(x.Groups[2].Value);
                    (pos[a_], pos[b_]) = (pos[b_], pos[a_]);
                }
                else Assert.Fail("operation not understood: " + op + "\n" + p.Prompt);
            }
            var q = Regex.Match(p.Prompt, @"Which number is in position (\d+)");
            long expected = q.Success ? At(int.Parse(q.Groups[1].Value)) : pos[int.Parse(Regex.Match(p.Prompt, @"is the number (\d+)").Groups[1].Value)];
            Assert.True(expected == p.Answer, $"{p.Prompt}\nthe text says {expected}, the generator says {p.Answer}");
        }
    }

    [Fact]
    public void Counting_Enumerates_Multiples_And_Filters_The_Union()
    {
        foreach (var p in Both("counting"))
        {
            var m = Regex.Match(p.Prompt, @"^How many whole numbers from 1 to (\d+) are divisible by (\d+) or by (\d+), are not divisible by (\d+), and do not contain the digit (\d)\?");
            Assert.True(m.Success, p.Prompt);
            long n = long.Parse(m.Groups[1].Value), a = long.Parse(m.Groups[2].Value), b = long.Parse(m.Groups[3].Value), c = long.Parse(m.Groups[4].Value);
            string d = m.Groups[5].Value;
            var set = new HashSet<long>();
            for (long k = a; k <= n; k += a) set.Add(k);
            for (long k = b; k <= n; k += b) set.Add(k);
            Assert.Equal(set.Count(k => k % c != 0 && !k.ToString().Contains(d)), p.Answer);
        }
    }
}
