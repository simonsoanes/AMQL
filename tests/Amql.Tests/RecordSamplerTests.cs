using Amql.Hf.Datasets;

namespace Amql.Tests;

public class RecordSamplerTests
{
    [Fact]
    public void Every_Record_Of_Every_File_Is_Drawn_Once_In_A_Mixed_Order()
    {
        string dir = Path.Combine(Path.GetTempPath(), "amql-sampler-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            var files = new List<string>();
            for (int f = 0; f < 3; f++)
            {
                string path = Path.Combine(dir, $"part{f}.jsonl");
                File.WriteAllLines(path, Enumerable.Range(0, 50).Select(i => $"{{\"id\":\"{f}-{i}\"}}").Append(""));
                files.Add(path);
            }
            var sampler = new RecordSampler(files, new Random(4), pool: 40);
            var drawn = new List<string>();
            while (sampler.Next() is { } r)
            {
                drawn.Add(r);
            }
            Assert.Equal(150, drawn.Count);
            Assert.Equal(150, drawn.Distinct().Count());
            Assert.Equal(3, sampler.GroupsRead);
            Assert.NotEqual(drawn.Order(StringComparer.Ordinal), drawn);
        }
        finally
        {
            Directory.Delete(dir, true);
        }
    }
}
