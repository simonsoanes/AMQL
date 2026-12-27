using System.Text;
using Amql.Hf.Parquet;

namespace Amql.Hf.Datasets;

/// <summary>
/// Records drawn in a random order from data files, local or a Hugging Face dataset's (see <see cref="DataFiles"/>),
/// without reading them all: a Parquet file is read one whole row group at a time, a random group of a random file
/// (weighed by rows), into a pool that records are drawn from at random; a JSONL file is read whole once. Datasets are
/// often stored sorted by origin, so drawing from a few row groups at once mixes them. Each record is drawn at most
/// once, and the draw ends when every row group has been read and the pool is empty.
/// </summary>
public sealed class RecordSampler
{
    private readonly Random _rng;
    private readonly int _pool;
    private readonly List<(string File, int Group, long Rows)> _groups = [];
    private readonly List<string> _drawn = [];

    /// <param name="files">Files as <see cref="DataFiles.Expand"/> gives them.</param>
    /// <param name="pool">Records held to draw from; row groups are read while fewer than half this many are held.</param>
    public RecordSampler(IReadOnlyList<string> files, Random rng, int pool = 8192)
    {
        _rng = rng;
        _pool = pool;
        foreach (string f in files)
        {
            if (DataFiles.IsParquet(f))
            {
                using var stream = DataFiles.OpenRead(f, 1 << 16, FileOptions.RandomAccess);
                using var reader = ParquetReader.Open(stream, DataFiles.Name(f));
                for (int g = 0; g < reader.RowGroups; g++)
                {
                    _groups.Add((f, g, reader.RowGroupRows(g)));
                }
            }
            else
            {
                // A JSONL file is one "group", read when drawn.
                _groups.Add((f, -1, 1));
            }
        }
        RowsKnown = _groups.Where(g => g.Group >= 0).Sum(g => g.Rows);
    }

    /// <summary>Rows in the Parquet files (JSONL files are not counted until read).</summary>
    public long RowsKnown { get; }

    /// <summary>Row groups read so far.</summary>
    public int GroupsRead { get; private set; }

    /// <summary>The next record as JSON text, or null when every record has been drawn.</summary>
    public string? Next()
    {
        while (_drawn.Count < _pool / 2 && _groups.Count > 0)
        {
            ReadGroup();
        }
        if (_drawn.Count == 0)
        {
            return null;
        }
        int i = _rng.Next(_drawn.Count);
        string record = _drawn[i];
        _drawn[i] = _drawn[^1];
        _drawn.RemoveAt(_drawn.Count - 1);
        return record;
    }

    private void ReadGroup()
    {
        // A group at random, weighed by its rows.
        long total = _groups.Sum(g => g.Rows), pick = _rng.NextInt64(Math.Max(1, total));
        int at = 0;
        for (; at < _groups.Count - 1 && pick >= _groups[at].Rows; at++)
        {
            pick -= _groups[at].Rows;
        }
        var (file, group, _) = _groups[at];
        _groups[at] = _groups[^1];
        _groups.RemoveAt(_groups.Count - 1);
        GroupsRead++;
        if (group < 0)
        {
            _drawn.AddRange(DataFiles.Records(file).Where(l => !string.IsNullOrWhiteSpace(l)));
            return;
        }
        using var stream = DataFiles.OpenRead(file, 1 << 16, FileOptions.RandomAccess);
        using var reader = ParquetReader.Open(stream, DataFiles.Name(file));
        long start = 0;
        for (int g = 0; g < group; g++)
        {
            start += reader.RowGroupRows(g);
        }
        long end = start + reader.RowGroupRows(group);
        foreach (var (json, ordinal) in reader.Records(start))
        {
            if (ordinal >= end)
            {
                break;
            }
            _drawn.Add(Encoding.UTF8.GetString(json.Span));
        }
    }
}
