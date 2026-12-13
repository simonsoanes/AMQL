using Xunit;

namespace Crdt.Acceptance;

public class ScenarioTests
{
    private static OpId Id(int counter, int replica) => new(counter, replica);

    [Fact]
    public void ConcurrentInsertsAtOnePlaceAreOrderedById()
    {
        var a = new Replica(1);
        var b = new Replica(2);
        var c = new Replica(3);
        var d = new Replica(4);
        var typed = a.InsertText(0, "ab");
        Net.Send(b, typed);
        Net.Send(c, typed);
        Op x = a.Insert(1, 'x');
        Op y = b.Insert(1, 'y');
        Op z = c.Insert(1, 'z');
        Assert.Equal(Id(3, 1), x.Id);
        Assert.Equal(Id(3, 2), y.Id);
        Assert.Equal(Id(3, 3), z.Id);
        Net.Send(a, z, y);
        Net.Send(b, x, z);
        Net.Send(c, y, x);
        Net.Send(d, z, y, x, typed[1], typed[0]);
        Assert.Equal("azyxb", a.Text);
        Assert.Equal("azyxb", b.Text);
        Assert.Equal("azyxb", c.Text);
        Assert.Equal("azyxb", d.Text);
        Assert.Equal(0, d.PendingCount);

        // The counter comes before the replica id.
        var p = new Replica(1);
        var q = new Replica(2);
        var r = new Replica(3);
        typed = p.InsertText(0, "ab");
        Net.Send(q, typed);
        Net.Send(r, typed);
        Op q1 = q.Insert(2, 'q');
        Op q2 = q.Delete(2);
        Op q3 = q.Insert(1, 'y');
        Op r1 = r.Insert(1, 'z');
        Op p1 = p.Insert(1, 'x');
        Assert.Equal(Id(5, 2), q3.Id);
        Net.Send(p, r1, q3, q2, q1);
        Net.Send(q, p1, r1);
        Net.Send(r, q1, p1, q3, q2);
        Assert.Equal("ayzxb", p.Text);
        Assert.Equal("ayzxb", q.Text);
        Assert.Equal("ayzxb", r.Text);
    }

    [Fact]
    public void ConcurrentRunsAreNotInterleaved()
    {
        var a = new Replica(1);
        var b = new Replica(2);
        var c = new Replica(3);
        var d = new Replica(4);
        var brackets = a.InsertText(0, "()");
        Net.Send(b, brackets);
        Net.Send(c, brackets);
        var abc = a.InsertText(1, "abc");
        var xyz = b.InsertText(1, "xyz");
        var digits = c.InsertText(1, "12");
        Net.Send(a, xyz[0], digits[0], xyz[1], digits[1], xyz[2]);
        Net.Send(b, digits[0], abc[0], abc[1], digits[1], abc[2]);
        Net.Send(c, abc[0], xyz[0], abc[1], xyz[1], abc[2], xyz[2]);
        Net.Send(d, abc[0], xyz[0], digits[0], abc[1], xyz[1], digits[1], abc[2], xyz[2], brackets[1]);
        Assert.Equal("", d.Text);
        Assert.Equal(9, d.PendingCount);
        d.Receive(brackets[0]);
        Assert.Equal(0, d.PendingCount);
        Assert.Equal("(12xyzabc)", a.Text);
        Assert.Equal("(12xyzabc)", b.Text);
        Assert.Equal("(12xyzabc)", c.Text);
        Assert.Equal("(12xyzabc)", d.Text);

        // Typing backwards (always at index 0) against typing forwards.
        var p = new Replica(1);
        var q = new Replica(2);
        var forwards = p.InsertText(0, "xy");
        var backwards = new List<Op> { q.Insert(0, 'c'), q.Insert(0, 'b'), q.Insert(0, 'a') };
        Assert.Equal("abc", q.Text);
        Net.Send(p, backwards[0], backwards[1], backwards[2]);
        Net.Send(q, forwards[1], forwards[0]);
        Assert.Equal("abcxy", p.Text);
        Assert.Equal("abcxy", q.Text);
    }

    [Fact]
    public void InsertAfterAnElementDeletedConcurrently()
    {
        var a = new Replica(1);
        var b = new Replica(2);
        var c = new Replica(3);
        var all = new List<Op>(a.InsertText(0, "abc"));
        Net.Send(b, all);
        Op deleteB = b.Delete(1);
        Op insertX = a.Insert(2, 'X');
        all.Add(deleteB);
        all.Add(insertX);
        Assert.Equal(Id(2, 1), insertX.Ref);
        b.Receive(insertX);
        a.Receive(deleteB);
        Assert.Equal("aXc", a.Text);
        Assert.Equal("aXc", b.Text);

        Op insertY = b.Insert(1, 'Y');
        Assert.Equal("aYXc", b.Text);
        Op deleteA1 = a.Delete(0);
        Op deleteA2 = b.Delete(0);
        Assert.Equal(Id(1, 1), deleteA1.Ref);
        Assert.Equal(Id(1, 1), deleteA2.Ref);
        all.AddRange(new[] { insertY, deleteA1, deleteA2 });
        Net.Send(a, insertY, deleteA2);
        Net.Send(b, deleteA1);
        Assert.Equal("YXc", a.Text);
        Assert.Equal("YXc", b.Text);

        // Taking back one of two deletes of the same element does not bring it back.
        Op undo = a.Undo()!;
        Assert.Equal(deleteA1.Id, undo.Ref);
        Assert.Equal("YXc", a.Text);
        Op insertZ = a.Insert(0, 'Z');
        Op insertW = a.Insert(1, 'W');
        Assert.Equal(OpId.None, insertZ.Ref);
        all.AddRange(new[] { undo, insertZ, insertW });
        Assert.Equal("ZWYXc", a.Text);
        Net.Send(b, insertW, insertZ, undo);
        Assert.Equal("ZWYXc", b.Text);
        all.Reverse();
        Net.Send(c, all);
        Assert.Equal("ZWYXc", c.Text);
        Assert.Equal(0, c.PendingCount);
        Assert.Equal(11, c.AppliedCount);
    }

    [Fact]
    public void LocalOperationsGetLamportIdsAndAnchors()
    {
        var a = new Replica(1);
        var b = new Replica(2);
        var ab = a.InsertText(0, "ab");
        b.Receive(ab[1]);
        Assert.Equal(1, b.PendingCount);
        Op bx = b.Insert(0, 'x');
        // A buffered operation does not move the counter.
        Assert.Equal(Id(1, 2), bx.Id);
        Assert.Equal(OpId.None, bx.Prev);
        Assert.Equal(OpId.None, bx.Ref);
        b.Receive(ab[0]);
        Assert.Equal(3, b.AppliedCount);
        Assert.Equal(0, b.PendingCount);
        Assert.Equal("xab", b.Text);
        Op bd = b.Delete(2);
        Assert.Equal(Id(3, 2), bd.Id);
        Assert.Equal(Id(1, 2), bd.Prev);
        Assert.Equal(Id(2, 1), bd.Ref);

        a.Receive(bd);
        Assert.Equal(1, a.PendingCount);
        Op ac = a.Insert(2, 'c');
        Assert.Equal(Id(3, 1), ac.Id);
        Assert.Equal(Id(2, 1), ac.Prev);
        Assert.Equal(Id(2, 1), ac.Ref);
        a.Receive(bx);
        Assert.Equal(5, a.AppliedCount);
        Assert.Equal(0, a.PendingCount);
        Assert.Equal("xac", a.Text);

        Op f1 = a.Format(0, 1, "bold", true, true);
        Assert.Equal(Id(4, 1), f1.Id);
        Assert.Equal(Id(3, 1), f1.Prev);
        Assert.Equal(Id(1, 2), f1.Ref);
        Assert.Equal(Id(1, 1), f1.End);
        Assert.False(f1.EndInclusive);

        Op f2 = a.Format(1, 2, "em", true, true);
        Assert.Equal(Id(5, 1), f2.Id);
        Assert.Equal(Id(1, 1), f2.Ref);
        Assert.Equal(OpId.None, f2.End);
        Assert.False(f2.EndInclusive);

        // The element after 'a' is the deleted 'b': an expanding range ends before it.
        Op f3 = a.Format(1, 1, "em", false, true);
        Assert.Equal(Id(6, 1), f3.Id);
        Assert.Equal(Id(1, 1), f3.Ref);
        Assert.Equal(Id(2, 1), f3.End);
        Assert.False(f3.EndInclusive);
        Assert.Equal("{bold:x}a{em:c}", a.Snapshot());

        Op undo = a.Undo()!;
        Assert.Equal(OpKind.Undo, undo.Kind);
        Assert.Equal(Id(7, 1), undo.Id);
        Assert.Equal(Id(6, 1), undo.Prev);
        Assert.Equal(Id(6, 1), undo.Ref);
        Assert.Equal("{bold:x}{em:ac}", a.Snapshot());

        Op f4 = a.Format(1, 2, "bold", true, false);
        Assert.Equal(Id(8, 1), f4.Id);
        Assert.Equal(Id(1, 1), f4.Ref);
        Assert.Equal(Id(3, 1), f4.End);
        Assert.True(f4.EndInclusive);
        Assert.Equal("{bold:x}{bold,em:ac}", a.Snapshot());

        Net.Send(b, f4, undo, f3, f2, f1, ac);
        Assert.Equal(0, b.PendingCount);
        Assert.Equal("{bold:x}{bold,em:ac}", b.Snapshot());
        Assert.Equal(Id(9, 2), b.Insert(0, '!').Id);
    }

    [Fact]
    public void OperationsWaitForTheirDependencies()
    {
        var a = new Replica(1);
        var b = new Replica(2);
        var o = a.InsertText(0, "abcd");
        Op delete = a.Delete(1);
        Op mark = a.Format(0, 2, "bold", true, false);
        Op undo = a.Undo()!;
        Assert.Equal("acd", a.Snapshot());

        b.Receive(undo);
        b.Receive(mark);
        b.Receive(o[2]);
        Assert.Equal(3, b.PendingCount);
        Assert.Equal(0, b.AppliedCount);
        Assert.Equal("", b.Snapshot());
        b.Receive(o[0]);
        Assert.Equal(3, b.PendingCount);
        Assert.Equal(1, b.AppliedCount);
        Assert.Equal("a", b.Snapshot());
        b.Receive(delete);
        Assert.Equal(4, b.PendingCount);
        Assert.Equal("a", b.Snapshot());
        b.Receive(o[1]);
        Assert.Equal(3, b.PendingCount);
        Assert.Equal(3, b.AppliedCount);
        Assert.Equal("abc", b.Snapshot());
        Assert.Equal(3, b.Length);
        b.Receive(o[3]);
        Assert.Equal(0, b.PendingCount);
        Assert.Equal(7, b.AppliedCount);
        Assert.Equal("acd", b.Snapshot());
        b.Receive(a.Redo()!);
        Assert.Equal("{bold:ac}d", b.Snapshot());
        Assert.Equal("{bold:ac}d", a.Snapshot());

        // An operation whose dependency never comes just waits; the replica goes on working.
        var c = new Replica(3);
        c.Receive(o[2]);
        Op z = c.Insert(0, 'z');
        Assert.Equal(new OpId(1, 3), z.Id);
        Assert.Equal("z", c.Text);
        Assert.Equal(1, c.PendingCount);
        Assert.Equal(1, c.AppliedCount);
    }

    [Fact]
    public void RedeliveryChangesNothing()
    {
        var a = new Replica(1);
        var ops = new List<Op>(a.InsertText(0, "aab"));
        ops.Add(a.Delete(0));
        ops.Add(a.Undo()!);
        ops.Add(a.Redo()!);
        Assert.Equal("ab", a.Text);
        ops.Add(a.Undo()!);
        Assert.Equal("aab", a.Text);
        ops.Add(a.Format(0, 2, "bold", true, false));
        Assert.Equal("{bold:aa}b", a.Snapshot());

        var b = new Replica(2);
        foreach (Op op in ops)
        {
            b.Receive(op);
            b.Receive(op);
        }
        for (int i = ops.Count - 1; i >= 0; i--)
        {
            b.Receive(ops[i]);
        }
        Assert.Equal("{bold:aa}b", b.Snapshot());
        Assert.Equal(8, b.AppliedCount);
        Assert.Equal(0, b.PendingCount);

        var c = new Replica(3);
        for (int i = ops.Count - 1; i >= 1; i--)
        {
            c.Receive(ops[i]);
            c.Receive(ops[i]);
            c.Receive(ops[ops.Count - 1]);
        }
        Assert.Equal(7, c.PendingCount);
        Assert.Equal(0, c.AppliedCount);
        Net.Send(c, ops);
        Net.Send(c, ops);
        Assert.Equal("{bold:aa}b", c.Snapshot());
        Assert.Equal(8, c.AppliedCount);
        Assert.Equal(0, c.PendingCount);

        // A replica's own operations coming back from the network.
        Net.Send(a, ops);
        Assert.Equal("{bold:aa}b", a.Snapshot());
        Assert.Equal(8, a.AppliedCount);
        Assert.Equal(new OpId(9, 1), a.Insert(3, '!').Id);
    }

    [Fact]
    public void MarksAreLastWriterWinsPerCharacter()
    {
        var a = new Replica(1);
        var b = new Replica(2);
        var c = new Replica(3);
        var typed = a.InsertText(0, "abcdef");
        Net.Send(b, typed);
        Net.Send(c, typed);
        Op ma = a.Format(0, 4, "bold", true, false);
        Op mb = b.Format(2, 4, "bold", false, false);
        Op mc1 = c.Format(1, 2, "bold", true, false);
        Op mc2 = c.Format(3, 3, "italic", true, false);
        Assert.Equal(Id(7, 1), ma.Id);
        Assert.Equal(Id(7, 2), mb.Id);
        Assert.Equal(Id(7, 3), mc1.Id);
        Assert.Equal("{bold:abcd}ef", a.Snapshot());
        Assert.Equal("abcdef", b.Snapshot());
        Assert.Equal("a{bold:bc}{italic:def}", c.Snapshot());
        Net.Send(a, mc2, mb, mc1);
        Net.Send(b, mc1, ma, mc2);
        Net.Send(c, mb, ma);
        foreach (Replica r in new[] { a, b, c })
        {
            Assert.Equal("{bold:abc}{italic:def}", r.Snapshot());
        }

        Op off = b.Format(0, 6, "bold", false, false);
        Assert.Equal(Id(9, 2), off.Id);
        Assert.Equal("abc{italic:def}", b.Snapshot());
        Op undo = b.Undo()!;
        Assert.Equal("{bold:abc}{italic:def}", b.Snapshot());
        Op on = a.Format(3, 1, "bold", true, false);
        Assert.Equal(Id(9, 1), on.Id);
        Net.Send(a, undo, off);
        Net.Send(b, on);
        Net.Send(c, undo, on, off);
        foreach (Replica r in new[] { a, b, c })
        {
            Assert.Equal("{bold:abc}{bold,italic:d}{italic:ef}", r.Snapshot());
        }

        // Redone, the wider "off" (9@2) is again the last writer everywhere, also over 9@1.
        Op redo = b.Redo()!;
        Net.Send(a, redo);
        Net.Send(c, redo);
        foreach (Replica r in new[] { a, b, c })
        {
            Assert.Equal("abc{italic:def}", r.Snapshot());
        }
    }

    [Fact]
    public void ExpandingMarkTakesInTextInsertedAtItsEnd()
    {
        var a = new Replica(1);
        var b = new Replica(2);
        Net.Send(b, a.InsertText(0, "abc"));
        Op mark = a.Format(0, 2, "bold", true, true);
        Assert.Equal("{bold:ab}c", a.Snapshot());
        Op x = a.Insert(2, 'x');
        Assert.Equal("{bold:abx}c", a.Snapshot());
        Op y = b.Insert(2, 'y');
        Op z = b.Insert(0, 'z');
        Assert.Equal("zabyc", b.Snapshot());
        Net.Send(a, z, y);
        Net.Send(b, x, mark);
        Assert.Equal("z{bold:abxy}c", a.Snapshot());
        Assert.Equal("z{bold:abxy}c", b.Snapshot());

        Op w = a.Insert(6, 'w');
        b.Receive(w);
        Assert.Equal("z{bold:abxy}cw", b.Snapshot());

        // A range open to the end of the document takes in whatever is appended.
        Op italic = b.Format(6, 1, "italic", true, true);
        Assert.Equal(OpId.None, italic.End);
        Op q = b.Insert(7, 'q');
        Op bang = a.Insert(7, '!');
        Net.Send(a, q, italic);
        Net.Send(b, bang);
        Assert.Equal("z{bold:abxy}c{italic:wq!}", a.Snapshot());
        Assert.Equal("z{bold:abxy}c{italic:wq!}", b.Snapshot());

        // Turning the mark off again, not expanding: only what is there now.
        Op off = a.Format(6, 3, "italic", false, false);
        Op late = a.Insert(9, '?');
        Net.Send(b, late, off);
        Assert.Equal("z{bold:abxy}cwq!{italic:?}", a.Snapshot());
        Assert.Equal("z{bold:abxy}cwq!{italic:?}", b.Snapshot());
    }

    [Fact]
    public void NonExpandingMarkStopsAtItsLastElement()
    {
        var a = new Replica(1);
        var b = new Replica(2);
        var c = new Replica(3);
        var typed = a.InsertText(0, "abc");
        Net.Send(b, typed);
        Net.Send(c, typed);
        Op mark = a.Format(0, 2, "bold", true, false);
        Op x = a.Insert(2, 'x');
        Assert.Equal("{bold:ab}xc", a.Snapshot());
        Op y = a.Insert(1, 'y');
        Assert.Equal("{bold:ayb}xc", a.Snapshot());
        Op delete = b.Delete(1);
        Op k = c.Insert(2, 'k');
        Net.Send(a, k, delete);
        Net.Send(b, y, k, x, mark);
        Net.Send(c, delete, y, x, mark);
        foreach (Replica r in new[] { a, b, c })
        {
            Assert.Equal("{bold:ay}xkc", r.Snapshot());
        }

        // The deleted 'b' still ends the range: what goes in before it is inside.
        Op n = b.Insert(2, 'n');
        Assert.Equal(y.Id, n.Ref);
        Net.Send(a, n);
        Net.Send(c, n);
        foreach (Replica r in new[] { a, b, c })
        {
            Assert.Equal("{bold:ayn}xkc", r.Snapshot());
        }
    }

    [Fact]
    public void CoverageGoesByPositionNotByOrigin()
    {
        var typist = new Replica(2);
        var other = new Replica(1);
        Net.Send(other, typist.InsertText(0, "ab"));
        Op c = typist.Insert(2, 'c');
        Op mark = typist.Format(0, 2, "bold", true, true);
        Assert.Equal(c.Id, mark.End);
        // Inserted after 'b' like 'c', but with the smaller id: it sorts after 'c', outside the range.
        Op y = other.Insert(2, 'y');
        Assert.Equal(Id(3, 1), y.Id);
        Net.Send(other, mark, c);
        Net.Send(typist, y);
        Assert.Equal("{bold:ab}cy", typist.Snapshot());
        Assert.Equal("{bold:ab}cy", other.Snapshot());
        Op k = other.Insert(2, 'k');
        typist.Receive(k);
        Assert.Equal("{bold:abk}cy", typist.Snapshot());
        Assert.Equal("{bold:abk}cy", other.Snapshot());
    }

    [Fact]
    public void ConcurrentDeleteAndFormat()
    {
        var a = new Replica(1);
        var b = new Replica(2);
        Net.Send(b, a.InsertText(0, "abcdef"));
        Op mark = a.Format(1, 4, "bold", true, false);
        Assert.Equal("a{bold:bcde}f", a.Snapshot());
        var deletes = new[] { b.Delete(1), b.Delete(3), b.Delete(1) };
        Assert.Equal("adf", b.Snapshot());
        Net.Send(a, deletes[2], deletes[1], deletes[0]);
        b.Receive(mark);
        Assert.Equal("a{bold:d}f", a.Snapshot());
        Assert.Equal("a{bold:d}f", b.Snapshot());

        // Both ends of the range are deleted elements now; they still bound it.
        Op x = b.Insert(1, 'x');
        Op y = b.Insert(3, 'y');
        Assert.Equal("ax{bold:dy}f", b.Snapshot());
        Net.Send(a, y, x);
        Assert.Equal("ax{bold:dy}f", a.Snapshot());

        Op undoMark = a.Undo()!;
        Assert.Equal(mark.Id, undoMark.Ref);
        Assert.Equal("axdyf", a.Snapshot());
        Op undoY = b.Undo()!;
        Op undoX = b.Undo()!;
        Op undoDelete = b.Undo()!;
        Assert.Equal(deletes[2].Id, undoDelete.Ref);
        Net.Send(a, undoDelete, undoX, undoY);
        Net.Send(b, undoMark);
        Assert.Equal("acdf", a.Snapshot());
        Assert.Equal("acdf", b.Snapshot());
        Op redoMark = a.Redo()!;
        b.Receive(redoMark);
        Assert.Equal("a{bold:cd}f", a.Snapshot());
        Assert.Equal("a{bold:cd}f", b.Snapshot());
    }

    [Fact]
    public void UndoAndRedoFollowTheStacks()
    {
        var a = new Replica(1);
        var ops = new List<Op?>();
        ops.AddRange(a.InsertText(0, "abc"));
        Assert.Null(a.Redo());
        Op u1 = a.Undo()!;
        Assert.Equal(OpKind.Undo, u1.Kind);
        Assert.Equal(Id(4, 1), u1.Id);
        Assert.Equal(Id(3, 1), u1.Ref);
        Assert.Equal("ab", a.Text);
        Op u2 = a.Undo()!;
        Assert.Equal(Id(2, 1), u2.Ref);
        Assert.Equal("a", a.Text);
        Op r1 = a.Redo()!;
        Assert.Equal(OpKind.Undo, r1.Kind);
        Assert.Equal(Id(6, 1), r1.Id);
        Assert.Equal(Id(5, 1), r1.Ref);
        Assert.Equal("ab", a.Text);
        Op x = a.Insert(2, 'x');
        Assert.Equal(Id(2, 1), x.Ref);
        Assert.Equal("abx", a.Text);
        // A new edit empties the redo stack.
        Assert.Null(a.Redo());
        Assert.Equal(7, a.AppliedCount);
        ops.AddRange(new[] { u1, u2, r1, x });

        Op u3 = a.Undo()!;
        Assert.Equal(Id(7, 1), u3.Ref);
        Assert.Equal("ab", a.Text);
        Op u4 = a.Undo()!;
        Assert.Equal(Id(6, 1), u4.Ref);
        Assert.Equal("a", a.Text);
        Op u5 = a.Undo()!;
        Assert.Equal(Id(1, 1), u5.Ref);
        Assert.Equal("", a.Text);
        Assert.Equal(0, a.Length);
        Assert.Null(a.Undo());
        Op r2 = a.Redo()!;
        Assert.Equal(Id(10, 1), r2.Ref);
        Assert.Equal("a", a.Text);
        Op r3 = a.Redo()!;
        Assert.Equal(Id(9, 1), r3.Ref);
        Assert.Equal("ab", a.Text);
        Op r4 = a.Redo()!;
        Assert.Equal(Id(8, 1), r4.Ref);
        Assert.Equal(Id(13, 1), r4.Id);
        Assert.Equal("abx", a.Text);
        Assert.Null(a.Redo());
        ops.AddRange(new[] { u3, u4, u5, r2, r3, r4 });

        ops.Add(a.Delete(0));
        ops.Add(a.Format(0, 2, "bold", true, false));
        Assert.Equal("{bold:bx}", a.Snapshot());
        ops.Add(a.Undo());
        Assert.Equal("bx", a.Snapshot());
        ops.Add(a.Undo());
        Assert.Equal("abx", a.Snapshot());
        ops.Add(a.Redo());
        Assert.Equal("bx", a.Snapshot());
        ops.Add(a.Redo());
        Assert.Equal("{bold:bx}", a.Snapshot());
        Assert.Equal(19, a.AppliedCount);

        var mirror = new Replica(2);
        for (int i = ops.Count - 1; i >= 0; i--)
        {
            mirror.Receive(ops[i]!);
        }
        Assert.Equal("{bold:bx}", mirror.Snapshot());
        Assert.Equal(19, mirror.AppliedCount);
        // Received operations are not on the receiver's stacks.
        Assert.Null(mirror.Undo());
        Assert.Null(mirror.Redo());
    }

    [Fact]
    public void UndoneInsertKeepsItsPlace()
    {
        var a = new Replica(1);
        var b = new Replica(2);
        Net.Send(b, a.InsertText(0, "ab"));
        Op x = a.Insert(1, 'X');
        b.Receive(x);
        var yz = b.InsertText(2, "yz");
        Assert.Equal(x.Id, yz[0].Ref);
        Op undo = a.Undo()!;
        Assert.Equal("ab", a.Text);
        Net.Send(a, yz[1], yz[0]);
        b.Receive(undo);
        Assert.Equal("ayzb", a.Text);
        Assert.Equal("ayzb", b.Text);

        Op redo = a.Redo()!;
        Assert.Equal(Id(6, 1), redo.Id);
        b.Receive(redo);
        Assert.Equal("aXyzb", a.Text);
        Assert.Equal("aXyzb", b.Text);

        // Undone on one side, deleted on the other: redoing the insert does not undo the delete.
        Op undoAgain = a.Undo()!;
        Op delete = b.Delete(1);
        Assert.Equal(x.Id, delete.Ref);
        a.Receive(delete);
        b.Receive(undoAgain);
        Assert.Equal("ayzb", a.Text);
        Assert.Equal("ayzb", b.Text);
        Op redoAgain = a.Redo()!;
        b.Receive(redoAgain);
        Assert.Equal("ayzb", a.Text);
        Assert.Equal("ayzb", b.Text);
        Op undoDelete = b.Undo()!;
        Assert.Equal(delete.Id, undoDelete.Ref);
        a.Receive(undoDelete);
        Assert.Equal("aXyzb", a.Text);
        Assert.Equal("aXyzb", b.Text);
    }

    [Fact]
    public void UndoneDeleteWaitsForTheOtherDelete()
    {
        var a = new Replica(1);
        var b = new Replica(2);
        Net.Send(b, a.InsertText(0, "abc"));
        Op da = a.Delete(1);
        Op db = b.Delete(1);
        a.Receive(db);
        b.Receive(da);
        Assert.Equal("ac", a.Text);
        Op ua = a.Undo()!;
        b.Receive(ua);
        Assert.Equal("ac", a.Text);
        Assert.Equal("ac", b.Text);
        Op ub = b.Undo()!;
        Assert.Equal(db.Id, ub.Ref);
        a.Receive(ub);
        Assert.Equal("abc", a.Text);
        Assert.Equal("abc", b.Text);
        Op ra = a.Redo()!;
        b.Receive(ra);
        Assert.Equal("ac", a.Text);
        Assert.Equal("ac", b.Text);
        Op rb = b.Redo()!;
        a.Receive(rb);
        Assert.Equal("ac", a.Text);
        // Undoing the redo: A's delete is off again, B's still stands.
        Op ua2 = a.Undo()!;
        Assert.Equal(ra.Id, ua2.Ref);
        b.Receive(ua2);
        Assert.Equal("ac", a.Text);
        Assert.Equal("ac", b.Text);
        Op ub2 = b.Undo()!;
        a.Receive(ub2);
        Assert.Equal("abc", a.Text);
        Assert.Equal("abc", b.Text);
        Assert.Equal(11, a.AppliedCount);
        Assert.Equal(11, b.AppliedCount);
    }

    [Fact]
    public void LongUndoRedoChains()
    {
        var a = new Replica(1);
        var ops = new List<Op>(a.InsertText(0, "ab"));
        ops.Add(a.Delete(0));
        for (int i = 0; i < 400; i++)
        {
            ops.Add(a.Undo()!);
            ops.Add(a.Redo()!);
        }
        Assert.Equal("b", a.Text);
        ops.Add(a.Undo()!);
        Assert.Equal("ab", a.Text);
        Assert.Equal(new OpId(804, 1), ops[^1].Id);

        var b = new Replica(2);
        for (int i = ops.Count - 1; i >= 0; i--)
        {
            b.Receive(ops[i]);
            if (i > 0)
            {
                Assert.Equal(0, b.AppliedCount);
            }
        }
        Assert.Equal("ab", b.Text);
        Assert.Equal(804, b.AppliedCount);

        var c = new Replica(3);
        var rng = new Lcg(7);
        Net.Send(c, rng.Shuffle(ops));
        Assert.Equal("ab", c.Text);
        Assert.Equal(0, c.PendingCount);

        Op redo = a.Redo()!;
        b.Receive(redo);
        c.Receive(redo);
        Assert.Equal("b", a.Text);
        Assert.Equal("b", b.Text);
        Assert.Equal("b", c.Text);
    }

    [Fact]
    public void MergeAgreesWithDelivery()
    {
        var a = new Replica(1);
        var b = new Replica(2);
        var c = new Replica(3);
        var fromA = new List<Op>(a.InsertText(0, "abc"));
        fromA.Add(a.Delete(1));
        fromA.Add(a.Undo()!);
        var fromB = new List<Op>(b.InsertText(0, "xy"));
        fromB.Add(b.Delete(0));
        var fromC = new List<Op> { c.Insert(0, 'q') };
        fromC.Add(c.Format(0, 1, "bold", true, true));
        Assert.Equal("{bold:q}", c.Snapshot());

        var delivered = new Replica(4);
        Net.Send(delivered, fromC[1], fromB[2], fromA[4], fromA[3], fromB[1], fromA[2], fromC[0], fromA[1], fromB[0], fromA[0]);
        Assert.Equal("{bold:qyabc}", delivered.Snapshot());

        var merged = new Replica(5);
        merged.Merge(a);
        merged.Merge(b);
        merged.Merge(c);
        Assert.Equal("{bold:qyabc}", merged.Snapshot());
        Assert.Equal(10, merged.AppliedCount);
        var mergedBackwards = new Replica(7);
        mergedBackwards.Merge(c);
        mergedBackwards.Merge(b);
        mergedBackwards.Merge(a);
        mergedBackwards.Merge(a);
        mergedBackwards.Merge(mergedBackwards);
        Assert.Equal("{bold:qyabc}", mergedBackwards.Snapshot());
        Assert.Equal(10, mergedBackwards.AppliedCount);
        // Merging did not change its argument.
        Assert.Equal("abc", a.Snapshot());
        Assert.Equal(5, a.AppliedCount);
        Assert.Equal("y", b.Snapshot());

        // Buffered operations are merged too, and stay buffered until their dependencies come.
        var e = new Replica(8);
        Net.Send(e, fromA[2], fromA[3], fromA[4]);
        Assert.Equal(3, e.PendingCount);
        var f = new Replica(6);
        f.Merge(e);
        Assert.Equal(3, f.PendingCount);
        Assert.Equal(0, f.AppliedCount);
        Assert.Equal(3, e.PendingCount);
        Assert.Equal(0, e.AppliedCount);
        f.Merge(b);
        Assert.Equal(3, f.PendingCount);
        Assert.Equal(3, f.AppliedCount);
        Assert.Equal("y", f.Text);
        Op k = f.Insert(0, 'k');
        Assert.Equal(new OpId(4, 6), k.Id);
        Assert.Equal("ky", f.Text);
        f.Merge(a);
        Assert.Equal(0, f.PendingCount);
        Assert.Equal(9, f.AppliedCount);
        Assert.Equal("kyabc", f.Snapshot());
        f.Merge(c);
        Assert.Equal("k{bold:qyabc}", f.Snapshot());
        Assert.Equal(11, f.AppliedCount);

        // Merging leaves the undo stack alone: A still undoes its own typing.
        a.Merge(f);
        Assert.Equal("k{bold:qyabc}", a.Snapshot());
        Op undo = a.Undo()!;
        Assert.Equal(new OpId(6, 1), undo.Id);
        Assert.Equal(new OpId(3, 1), undo.Ref);
        Assert.Equal(new OpId(5, 1), undo.Prev);
        Assert.Equal("k{bold:qyab}", a.Snapshot());
        b.Merge(a);
        a.Merge(b);
        Assert.Equal("k{bold:qyab}", b.Snapshot());
        Assert.Equal(12, b.AppliedCount);
        Assert.Equal(12, a.AppliedCount);
    }
}
