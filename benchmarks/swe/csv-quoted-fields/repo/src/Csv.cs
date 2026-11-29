namespace Data;

public static class Csv
{
    /// <summary>The fields of one line.</summary>
    public static List<string> ParseLine(string line, char delimiter = ',') => line.Split(delimiter).ToList();

    /// <summary>The records of a whole file; empty lines are skipped.</summary>
    public static List<List<string>> Parse(string text, char delimiter = ',') =>
        text.Split('\n')
            .Select(l => l.TrimEnd('\r'))
            .Where(l => l.Length > 0)
            .Select(l => ParseLine(l, delimiter))
            .ToList();
}
