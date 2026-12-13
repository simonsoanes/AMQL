using System.Text;
using Xunit;

namespace Crdt.Acceptance;

/// <summary>
/// Documents and histories large enough that an operation must not walk the document (SPEC 7).
/// The expected text of each follows from SPEC 3.2 and is built here directly.
/// </summary>
public class ScaleTests
{
    private static string Letters(int count, int seed)
    {
        var text = new StringBuilder(count);
        var rng = new Lcg((ulong)seed);
        for (int i = 0; i < count; i++)
        {
            text.Append((char)('a' + rng.Next(26)));
        }
        return text.ToString();
    }

    /// <summary>
    /// One replica types a long run after '['. Another, which has not seen the run and whose ids are all
    /// smaller, inserts thousands of single characters after '[' as well. Each of them belongs after the whole
    /// run and right before the previous one.
    /// </summary>
    [Fact]
    public void ManyInsertsBehindALongConcurrentRun()
    {
        const int Singles = 5000;
        const int RunLength = 12000;
        var b = new Replica(2);
        var c = new Replica(3);
        var brackets = b.InsertText(0, "[]");
        Net.Send(c, brackets);
        // Padding after ']' so that every id of the run is greater than every id C will use.
        string padding = Letters(Singles + 1, 1);
        b.InsertText(2, padding);
        string run = Letters(RunLength, 2);
        b.InsertText(1, run);

        string singles = Letters(Singles, 3);
        var fromC = new List<Op>(Singles);
        for (int i = 0; i < Singles; i++)
        {
            fromC.Add(c.Insert(1, singles[i]));
        }
        Assert.Equal(new OpId(Singles + 2, 3), fromC[^1].Id);

        var reversed = singles.ToCharArray();
        Array.Reverse(reversed);
        string tail = new string(reversed);
        Assert.Equal("[" + tail + "]", c.Text);

        Net.Send(b, fromC);
        string expected = "[" + run + tail + "]" + padding;
        Assert.Equal(expected, b.Text);
        Assert.Equal(expected.Length, b.Length);
        c.Merge(b);
        Assert.Equal(expected, c.Snapshot());
    }

    /// <summary>
    /// Two replicas take turns: A appends a character after its previous one, B (who has seen it, and whose
    /// id wins ties) puts one right after it. A never sees B's characters, so each of A's is the smallest
    /// child of the one before, at the end of an ever deeper chain, behind B's character.
    /// </summary>
    [Fact]
    public void DeepChainWithAConcurrentChildAtEveryLevel()
    {
        const int Levels = 11000;
        var a = new Replica(1);
        var b = new Replica(2);
        string lower = Letters(Levels, 4);
        var expected = new StringBuilder(2 * Levels);
        var fromB = new List<Op>(Levels);
        for (int i = 0; i < Levels; i++)
        {
            Op typed = a.Insert(i, lower[i]);
            b.Receive(typed);
            char upper = (char)(lower[i] - 'a' + 'A');
            Op reply = b.Insert(2 * i + 1, upper);
            Assert.Equal(typed.Id, reply.Ref);
            fromB.Add(reply);
            expected.Append(lower[i]).Append(upper);
        }
        Assert.Equal(new OpId(Levels, 1), a.Insert(Levels, '.').Ref);
        Assert.Equal(lower + ".", a.Text);
        Assert.Equal(expected.ToString(), b.Text);
        // B's characters reach A latest first: each waits for the one before it, then all apply at once.
        for (int i = Levels - 1; i >= 1; i--)
        {
            a.Receive(fromB[i]);
        }
        Assert.Equal(Levels - 1, a.PendingCount);
        Assert.Equal(Levels + 1, a.AppliedCount);
        a.Receive(fromB[0]);
        Assert.Equal(0, a.PendingCount);
        // '.' has the counter of B's last character and the smaller replica id: it sorts behind it.
        expected.Append('.');
        Assert.Equal(expected.ToString(), a.Text);
        b.Merge(a);
        Assert.Equal(expected.ToString(), b.Text);
        Assert.Equal(0, b.PendingCount);
    }

    /// <summary>
    /// A types a chain. C sees each character as it is typed and at once puts one of its own after it, with
    /// the smaller id. Back at A, which holds the whole chain, each of C's characters is the smallest child of
    /// its origin and belongs behind everything A typed after that origin.
    /// </summary>
    [Fact]
    public void ConcurrentCharactersBehindTheRestOfAChain()
    {
        const int Levels = 11000;
        var a = new Replica(2);
        var c = new Replica(1);
        string lower = Letters(Levels, 8);
        var fromC = new List<Op>(Levels);
        var tail = new StringBuilder(Levels);
        for (int i = 0; i < Levels; i++)
        {
            Op typed = a.Insert(i, lower[i]);
            c.Receive(typed);
            char upper = (char)(lower[i] - 'a' + 'A');
            Op reply = c.Insert(i + 1, upper);
            Assert.Equal(typed.Id, reply.Ref);
            fromC.Add(reply);
            tail.Insert(0, upper);
        }
        string expected = lower + tail;
        Assert.Equal(expected, c.Text);
        Net.Send(a, fromC);
        Assert.Equal(expected, a.Text);
        Assert.Equal(2 * Levels, a.Length);
    }

    /// <summary>Editing all over a long document by index, with many deleted elements in it, then replaying it elsewhere.</summary>
    [Fact]
    public void EditingALongDocumentByIndex()
    {
        const int Start = 10000;
        const int Edits = 12000;
        var a = new Replica(1);
        var ops = new List<Op>(Start + Edits);
        string start = Letters(Start, 5);
        ops.AddRange(a.InsertText(0, start));
        var model = new StringBuilder(start);
        var rng = new Lcg(6);
        for (int i = 0; i < Edits; i++)
        {
            int kind = rng.Next(100);
            if (kind < 50)
            {
                int index = rng.Next(model.Length + 1);
                char ch = (char)('A' + rng.Next(26));
                ops.Add(a.Insert(index, ch));
                model.Insert(index, ch);
            }
            else if (kind < 90)
            {
                int index = rng.Next(model.Length);
                ops.Add(a.Delete(index));
                model.Remove(index, 1);
            }
            else if (kind < 95)
            {
                int index = rng.Next(model.Length - 40);
                ops.Add(a.Format(index, 1 + rng.Next(40), "bold", rng.Next(3) != 0, rng.Next(2) == 0));
            }
            else
            {
                // Delete a character and take that back at once.
                int index = rng.Next(model.Length);
                ops.Add(a.Delete(index));
                ops.Add(a.Undo()!);
            }
            Assert.Equal(model.Length, a.Length);
        }
        Assert.Equal(model.ToString(), a.Text);
        var b = new Replica(2);
        Net.Send(b, ops);
        Assert.Equal(model.ToString(), b.Text);
        Assert.Equal(a.Snapshot(), b.Snapshot());
        Assert.Equal(model.Length, b.Length);
        Assert.Equal(ops.Count, b.AppliedCount);
    }
}
