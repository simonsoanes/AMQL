namespace Data;

public static class Csv
{
    /// <summary>The fields of one line.</summary>
    public static List<string> ParseLine(string line, char delimiter = ',')
    {
        var records = Parse(line, delimiter);
        return records.Count == 0 ? [""] : records[0];
    }

    /// <summary>The records of a whole file; empty lines are skipped.</summary>
    public static List<List<string>> Parse(string text, char delimiter = ',')
    {
        var records = new List<List<string>>();
        var record = new List<string>();
        var field = new StringBuilder();
        bool quoted = false, any = false;
        for (int i = 0; i < text.Length; i++)
        {
            char c = text[i];
            if (quoted)
            {
                if (c == '"' && i + 1 < text.Length && text[i + 1] == '"') { field.Append('"'); i++; }
                else if (c == '"') quoted = false;
                else field.Append(c);
                continue;
            }
            if (c == '"') { quoted = true; any = true; }
            else if (c == delimiter) { record.Add(field.ToString()); field.Clear(); any = true; }
            else if (c == '\r') { }
            else if (c == '\n')
            {
                if (any || field.Length > 0) { record.Add(field.ToString()); records.Add(record); }
                record = new List<string>();
                field.Clear();
                any = false;
            }
            else { field.Append(c); any = true; }
        }
        if (quoted) throw new FormatException("A quoted field is not closed.");
        if (any || field.Length > 0) { record.Add(field.ToString()); records.Add(record); }
        return records;
    }
}
