using System.IO.Compression;
using System.Text;
using Amql.Classify;

namespace Amql.Tests;

/// <summary>Reading plain data for classification: CSV and TSV, JSON lines, JSON documents, .gz, detection and
/// carrying on from a saved position (docs/classify.md, "A. Core library").</summary>
public sealed class ClassifyReaderTests
{
    private static string Write(TempDir dir, string name, string text, bool bom = false)
    {
        string path = Path.Combine(dir.Path, name);
        File.WriteAllText(path, text, new UTF8Encoding(bom));
        return path;
    }

    private static List<Row> Read(string path, InputOptions? options = null, RowPosition? at = null)
    {
        using var reader = RowReader.Open(path, options, at);
        return reader.ToList();
    }

    [Fact]
    public void Csv_QuotesDoubledQuotesLineBreaksAndBom()
    {
        using var dir = new TempDir();
        string path = Write(dir, "a.csv",
            "id,text,note\r\n" +
            "1,\"a \"\"quoted\"\" word\",plain\r\n" +
            "2,\"line one\nline two\",\"with, comma\"\r\n" +
            "\r\n" +
            "3,,\"\"\n" +
            "4,é ünïcode,last", bom: true);
        var rows = Read(path, new InputOptions { Format = "csv", Header = true });

        Assert.Equal(4, rows.Count);
        Assert.Equal(["id", "text", "note"], rows[0].Columns);     // the BOM is not part of the first name
        Assert.Equal("a \"quoted\" word", rows[0]["text"]);
        Assert.Equal("line one\nline two", rows[1]["text"]);
        Assert.Equal("with, comma", rows[1]["note"]);
        Assert.Equal("", rows[2]["text"]);
        Assert.Equal("", rows[2]["note"]);
        Assert.Equal("é ünïcode", rows[3]["text"]);
        Assert.Equal([0L, 1, 2, 3], rows.Select(r => r.Ordinal));
        Assert.Equal(new FileInfo(path).Length, rows[^1].Offset);
    }

    [Fact]
    public void Csv_ShortAndLongRows()
    {
        using var dir = new TempDir();
        string path = Write(dir, "b.csv", "a,b\n1\n1,2,3\n");
        var rows = Read(path, new InputOptions { Format = "csv", Header = true });
        Assert.Null(rows[0]["b"]);
        Assert.Equal("3", rows[1]["column3"]);
    }

    [Theory]
    [InlineData(';')]
    [InlineData('|')]
    [InlineData('\t')]
    [InlineData(',')]
    public void Detect_FindsTheDelimiter(char d)
    {
        using var dir = new TempDir();
        var sb = new StringBuilder($"name{d}age{d}city\n");
        for (int i = 0; i < 30; i++)
        {
            sb.Append($"person {i}{d}{20 + i}{d}town {i}\n");
        }
        string path = Write(dir, "people.txt", sb.ToString());
        var found = DataFormat.Detect(path, 5);
        Assert.Equal(d, found.Delimiter);
        Assert.Equal(d == '\t' ? "tsv" : "csv", found.Format);
        Assert.True(found.Header);
        Assert.Equal(["name", "age", "city"], found.Columns.Select(c => c.Name));
        Assert.Equal("number", found.Columns[1].Kind);
        Assert.Equal("text", found.Columns[0].Kind);
        Assert.Equal(5, found.Sample.Count);
        Assert.Equal(1.0, found.Columns[2].FillRate);
        Assert.False(found.Truncated);
    }

    [Fact]
    public void Detect_HeaderBothWays()
    {
        using var dir = new TempDir();
        // Text under names: the cells are much longer than the names.
        string text = Write(dir, "t.csv", "question,answer\n" + string.Concat(Enumerable.Range(0, 10).Select(i =>
            $"What is the colour of thing number {i}?,It is a fairly ordinary shade of blue {i}\n")));
        Assert.True(DataFormat.Detect(text).Header);

        // Numbers only: no header.
        string numbers = Write(dir, "n.csv", "1,2,3\n4,5,6\n7,8,9\n");
        var n = DataFormat.Detect(numbers);
        Assert.False(n.Header);
        Assert.Equal(["column1", "column2", "column3"], n.Columns.Select(c => c.Name));
        Assert.Equal(3, n.Sample.Count);

        // Short words throughout: the first row is no different from the rest.
        string words = Write(dir, "w.csv", "cat,dog\nfox,owl\nant,bee\nelk,yak\n");
        Assert.False(DataFormat.Detect(words).Header);

        // Booleans and blanks under names.
        string flags = Write(dir, "f.csv", "name,ok,spare\nann,true,\nbob,false,\n");
        var f = DataFormat.Detect(flags);
        Assert.True(f.Header);
        Assert.Equal("boolean", f.Columns[1].Kind);
        Assert.Equal("empty", f.Columns[2].Kind);
        Assert.Equal(0.0, f.Columns[2].FillRate);

        // The header can be pinned either way.
        Assert.True(DataFormat.Detect(words, overrides: new InputOptions { Header = true }).Header);
        Assert.Equal(4, Read(words, new InputOptions { Format = "csv", Header = false }).Count);
    }

    [Fact]
    public void JsonLines_FlattenOneLevel_KeepJsonText_AndReportBadLines()
    {
        using var dir = new TempDir();
        string path = Write(dir, "d.jsonl",
            "{\"q\":\"hi\",\"n\":3,\"ok\":true,\"meta\":{\"src\":\"web\",\"deep\":{\"x\":1}},\"tags\":[1,2],\"none\":null}\r\n" +
            "\n" +
            "not json\n" +
            "\"just a string\"\n");
        Assert.Equal("jsonl", DataFormat.Detect(path).Format);
        var rows = Read(path);
        Assert.Equal(3, rows.Count);
        Assert.Equal("hi", rows[0]["q"]);
        Assert.Equal("3", rows[0]["n"]);
        Assert.Equal("true", rows[0]["ok"]);
        Assert.Equal("web", rows[0]["meta.src"]);
        Assert.Equal("{\"x\":1}", rows[0]["meta.deep"]);
        Assert.Equal("[1,2]", rows[0]["tags"]);
        Assert.Null(rows[0]["none"]);
        Assert.True(rows[0].Has("none"));
        Assert.NotNull(rows[1].Error);
        Assert.Equal("not json", rows[1]["line"]);
        Assert.Equal("just a string", rows[2]["value"]);
        Assert.Equal(2, rows[2].Ordinal);
    }

    [Fact]
    public void JsonArray_LargerThanTheBuffer_StreamsEveryRecord()
    {
        using var dir = new TempDir();
        string path = Path.Combine(dir.Path, "big.json");
        string huge = new('x', 200_000);     // one record larger than the 64 KB read buffer
        using (var w = new StreamWriter(path, false, new UTF8Encoding(false)))
        {
            w.Write("  [\n");
            for (int i = 0; i < 20_000; i++)
            {
                w.Write(i == 0 ? "" : ",\n");
                w.Write(i == 777
                    ? $"{{\"id\":{i},\"text\":\"{huge}\",\"a\":{{\"b\":\"c\"}}}}"
                    : $"{{\"id\":{i},\"text\":\"row \\\"{i}\\\" ]\",\"a\":{{\"b\":\"c{i}\"}},\"f\":{i}.5}}");
            }
            w.Write("\n]\n");
        }
        Assert.True(new FileInfo(path).Length > 1 << 20);
        var found = DataFormat.Detect(path, 3);
        Assert.Equal("json", found.Format);
        Assert.Null(found.RecordPath);
        Assert.True(found.Truncated);

        int n = 0;
        using (var reader = RowReader.Open(path))
        {
            foreach (var row in reader)
            {
                Assert.Equal(n.ToString(), row["id"]);
                if (n == 777)
                {
                    Assert.Equal(huge, row["text"]);
                }
                else
                {
                    Assert.Equal($"row \"{n}\" ]", row["text"]);
                    Assert.Equal($"c{n}", row["a.b"]);
                    Assert.Equal($"{n}.5", row["f"]);
                }
                n++;
            }
        }
        Assert.Equal(20_000, n);
    }

    [Fact]
    public void JsonDocument_RecordPath_FoundAndGiven()
    {
        using var dir = new TempDir();
        string path = Write(dir, "doc.json",
            "{\"meta\":{\"count\":2,\"list\":null},\"data\":{\"items\":[{\"q\":\"a\"},{\"q\":\"b\"}]},\"other\":[{\"q\":\"z\"}]}");
        var found = DataFormat.Detect(path);
        Assert.Equal("json", found.Format);
        Assert.Equal("data.items", found.RecordPath);
        Assert.Equal(["a", "b"], Read(path).Select(r => r["q"]));
        Assert.Equal(["z"], Read(path, new InputOptions { Format = "json", RecordPath = "other" }).Select(r => r["q"]));
        Assert.Throws<FormatException>(() => Read(path, new InputOptions { Format = "json", RecordPath = "nothing.here" }));
    }

    [Fact]
    public void Gzip_IsReadThrough_AndResumesByOrdinal()
    {
        using var dir = new TempDir();
        string path = Path.Combine(dir.Path, "rows.csv.gz");
        using (var gz = new GZipStream(File.Create(path), CompressionLevel.Fastest))
        {
            gz.Write(Encoding.UTF8.GetBytes("id,text\n" + string.Concat(Enumerable.Range(0, 500).Select(i => $"{i},row number {i} with some words\n"))));
        }
        var found = DataFormat.Detect(path);
        Assert.True(found.Compressed);
        Assert.Equal("csv", found.Format);
        Assert.True(found.Header);
        var all = Read(path);
        Assert.Equal(500, all.Count);
        var rest = Read(path, null, new RowPosition(all[199].Ordinal + 1, all[199].Offset));
        Assert.Equal(300, rest.Count);
        Assert.Equal("200", rest[0]["id"]);
    }

    [Theory]
    [InlineData("csv")]
    [InlineData("jsonl")]
    [InlineData("json")]
    public void Resume_AtASavedPosition_CarriesOnWithTheNextRow(string format)
    {
        using var dir = new TempDir();
        var ids = Enumerable.Range(0, 300).ToList();
        string text = format switch
        {
            "csv" => "id,text\n" + string.Concat(ids.Select(i => $"{i},\"text\n{i}\"\n")),
            "jsonl" => string.Concat(ids.Select(i => $"{{\"id\":{i},\"text\":\"t{i}\"}}\n")),
            _ => "[" + string.Join(",\n", ids.Select(i => $"{{\"id\":{i},\"text\":\"t{i}\"}}")) + "]",
        };
        string path = Write(dir, "r." + format, text, bom: true);
        var all = Read(path);
        Assert.Equal(300, all.Count);
        var cut = all[149];
        var rest = Read(path, null, new RowPosition(cut.Ordinal + 1, cut.Offset));
        Assert.Equal(Enumerable.Range(150, 150).Select(i => i.ToString()), rest.Select(r => r["id"]));
        Assert.Equal(150, rest[0].Ordinal);
        Assert.Equal(all[^1].Offset, rest[^1].Offset);
    }
}
