using Xunit;

namespace Crdt.Tests;

public class ReplicaTests
{
    [Fact]
    public void TypingBuildsTheText()
    {
        var a = new Replica(1);
        a.InsertText(0, "helo");
        a.Insert(3, 'l');
        a.Insert(0, '>');
        Assert.Equal(">hello", a.Text);
        Assert.Equal(6, a.Length);
        Assert.Equal(">hello", a.Snapshot());
    }

    [Fact]
    public void DeleteRemovesACharacter()
    {
        var a = new Replica(1);
        a.InsertText(0, "abcd");
        a.Delete(1);
        a.Delete(2);
        Assert.Equal("ac", a.Text);
        a.Insert(1, 'x');
        Assert.Equal("axc", a.Text);
    }

    [Fact]
    public void OperationsCarryIdsAndReferences()
    {
        var a = new Replica(7);
        Op first = a.Insert(0, 'a');
        Op second = a.Insert(1, 'b');
        Op third = a.Delete(0);
        Assert.Equal(new OpId(1, 7), first.Id);
        Assert.Equal(OpId.None, first.Prev);
        Assert.Equal(OpId.None, first.Ref);
        Assert.Equal(OpKind.Insert, first.Kind);
        Assert.Equal('a', first.Ch);
        Assert.Equal(new OpId(2, 7), second.Id);
        Assert.Equal(first.Id, second.Prev);
        Assert.Equal(first.Id, second.Ref);
        Assert.Equal(new OpId(3, 7), third.Id);
        Assert.Equal(OpKind.Delete, third.Kind);
        Assert.Equal(first.Id, third.Ref);
        Assert.Equal(3, a.AppliedCount);
        Assert.Equal("2@7 insert 'b' after 1@7", second.ToString());
    }

    [Fact]
    public void InOrderDeliveryConverges()
    {
        var a = new Replica(1);
        var b = new Replica(2);
        foreach (Op op in a.InsertText(0, "shared"))
        {
            b.Receive(op);
        }
        Assert.Equal("shared", b.Text);
        a.Receive(b.Insert(6, '!'));
        a.Receive(b.Delete(0));
        b.Receive(a.Insert(0, 'S'));
        Assert.Equal("Shared!", a.Text);
        Assert.Equal(a.Snapshot(), b.Snapshot());
        Assert.Equal(0, b.PendingCount);
    }

    [Fact]
    public void SnapshotShowsMarks()
    {
        var a = new Replica(1);
        a.InsertText(0, "Hello world!");
        a.Format(6, 3, "bold", true, false);
        a.Format(8, 3, "italic", true, false);
        Assert.Equal("Hello {bold:wo}{bold,italic:r}{italic:ld}!", a.Snapshot());
        Assert.Equal("Hello world!", a.Text);
        a.Format(6, 5, "bold", false, false);
        Assert.Equal("Hello wo{italic:rld}!", a.Snapshot());
    }

    [Fact]
    public void SnapshotEscapesBracesAndBackslashes()
    {
        var a = new Replica(1);
        a.InsertText(0, "a{b}c\\d");
        a.Format(1, 3, "code", true, false);
        Assert.Equal("a{code:\\{b\\}}c\\\\d", a.Snapshot());
        Assert.Equal("a{b}c\\d", a.Text);
    }

    [Fact]
    public void FormatAnchorsItsRange()
    {
        var a = new Replica(1);
        var typed = a.InsertText(0, "abcd");
        Op closed = a.Format(1, 2, "bold", true, false);
        Assert.Equal(OpKind.Mark, closed.Kind);
        Assert.Equal(typed[1].Id, closed.Ref);
        Assert.Equal(typed[2].Id, closed.End);
        Assert.True(closed.EndInclusive);
        Assert.Equal("bold", closed.Name);
        Assert.True(closed.On);

        Op open = a.Format(1, 2, "italic", true, true);
        Assert.Equal(typed[1].Id, open.Ref);
        Assert.Equal(typed[3].Id, open.End);
        Assert.False(open.EndInclusive);

        Op toTheEnd = a.Format(2, 2, "code", false, true);
        Assert.Equal(OpId.None, toTheEnd.End);
        Assert.False(toTheEnd.EndInclusive);
        Assert.False(toTheEnd.On);
    }

    [Fact]
    public void MergeBringsInTheOtherReplicasEdits()
    {
        var a = new Replica(1);
        var b = new Replica(2);
        a.InsertText(0, "abc");
        a.Format(0, 2, "bold", true, false);
        b.Merge(a);
        Assert.Equal("{bold:ab}c", b.Snapshot());
        b.Insert(3, 'd');
        a.Merge(b);
        a.Merge(b);
        Assert.Equal("{bold:ab}cd", a.Snapshot());
        Assert.Equal(5, a.AppliedCount);
    }

    [Fact]
    public void IndexesOutOfRangeThrow()
    {
        var a = new Replica(1);
        a.InsertText(0, "ab");
        Assert.Throws<ArgumentOutOfRangeException>(() => a.Insert(3, 'x'));
        Assert.Throws<ArgumentOutOfRangeException>(() => a.Insert(-1, 'x'));
        Assert.Throws<ArgumentOutOfRangeException>(() => a.Delete(2));
        Assert.Throws<ArgumentOutOfRangeException>(() => a.Format(1, 2, "bold", true, false));
        Assert.Throws<ArgumentOutOfRangeException>(() => a.Format(0, 0, "bold", true, false));
        Assert.Equal(2, a.AppliedCount);
        Assert.Equal("ab", a.Text);
    }
}
