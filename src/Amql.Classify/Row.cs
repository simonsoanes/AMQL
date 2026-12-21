namespace Amql.Classify;

/// <summary>
/// The names of a row's columns and where each one is. Rows of a delimited file share one; JSON rows
/// with the same keys in the same order share one too.
/// </summary>
public sealed class ColumnIndex
{
    private readonly Dictionary<string, int> _byName;

    public ColumnIndex(IReadOnlyList<string> names)
    {
        Names = names;
        _byName = new Dictionary<string, int>(names.Count, StringComparer.Ordinal);
        for (int i = 0; i < names.Count; i++)
        {
            _byName.TryAdd(names[i], i);    // a repeated name: the first one is the one looked up
        }
    }

    public IReadOnlyList<string> Names { get; }

    /// <summary>Where the column is, or -1 when the row has no such column.</summary>
    public int IndexOf(string name) => _byName.TryGetValue(name, out int i) ? i : -1;

    internal bool SameNames(List<string> names)
    {
        if (names.Count != Names.Count)
        {
            return false;
        }
        for (int i = 0; i < names.Count; i++)
        {
            if (!string.Equals(names[i], Names[i], StringComparison.Ordinal))
            {
                return false;
            }
        }
        return true;
    }
}

/// <summary>
/// One row of plain data: its column names and values as text, which row of its input it is
/// (<see cref="Ordinal"/>, from 0, a header not counted) and the byte offset in the input just after it,
/// from which a reader can carry on. A JSON value that is not a string keeps its JSON text; a JSON null
/// is a null value. A row that could not be read (a JSONL line that is not JSON) has <see cref="Error"/>
/// set and its raw text in the column <c>line</c>.
/// </summary>
public sealed class Row
{
    private readonly ColumnIndex _index;
    private readonly string?[] _values;

    public Row(IReadOnlyList<string> columns, IReadOnlyList<string?> values, long ordinal = 0, long offset = 0, string? error = null)
        : this(new ColumnIndex(columns.ToArray()), values.ToArray(), ordinal, offset, error)
    {
    }

    internal Row(ColumnIndex index, string?[] values, long ordinal, long offset, string? error = null)
    {
        _index = index;
        _values = values;
        Ordinal = ordinal;
        Offset = offset;
        Error = error;
    }

    public IReadOnlyList<string> Columns => _index.Names;
    public IReadOnlyList<string?> Values => _values;

    /// <summary>Which row of its input this is, from 0; a header line is not counted.</summary>
    public long Ordinal { get; }

    /// <summary>The byte offset in the input just after this row (in the decompressed bytes of a .gz input).</summary>
    public long Offset { get; }

    /// <summary>Why the row could not be read, or null.</summary>
    public string? Error { get; }

    /// <summary>The value of a column, or null when the row has no such column (or the value is a JSON null).</summary>
    public string? this[string column]
    {
        get
        {
            int i = _index.IndexOf(column);
            return i >= 0 && i < _values.Length ? _values[i] : null;
        }
    }

    public bool Has(string column) => _index.IndexOf(column) is var i && i >= 0 && i < _values.Length;

    public IEnumerable<KeyValuePair<string, string?>> Pairs()
    {
        for (int i = 0; i < _values.Length && i < _index.Names.Count; i++)
        {
            yield return new KeyValuePair<string, string?>(_index.Names[i], _values[i]);
        }
    }

    public override string ToString() => string.Join(", ", Pairs().Select(p => $"{p.Key}={p.Value}"));
}

/// <summary>Where a reader carries on from: the next row's ordinal and the byte offset just after the row before it.</summary>
public readonly record struct RowPosition(long Ordinal, long Offset);
