using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Classify;
using Amql.Persona;

namespace Amql.Cli;

// ── persona flag: rows of a data file scored by projection (docs/persona-vectors.md, section 4 E) ──────────────────
//
// For each row {prompt, completion} and each trait, the persona vectors paper's projection difference (its §6): the
// mean projection on v̂ of the completion's rows (teacher-forced) minus that of the base model's own reply to the same
// prompt, at the trait's tap, in gap units (or raw, as the spec's units say). A positive value says the row pulls
// the model towards the trait. With --proxy, the cheaper form that needs no reply: the projection of the last
// prompt row, as a coefficient (minus the base mean, over the gap). The values go in columns persona:<trait>, so a
// classify rules file with "kind": "none" sorts or filters on them as on any column (docs/classify.md, part G).
// This selects; it does not change any model.

/// <summary>One trait as flag reads it: its tap, unit direction, unit (gap, or 1 in raw units) and base mean there.</summary>
public sealed record FlagTrait(string Name, int TapIndex, double[] Direction, double Unit, double Base)
{
    public string Column => PersonaFlag.ColumnPrefix + Name;
}

/// <summary>What a flag pass did: rows read and written, rows scored, rows left unscored (no prompt, or no rows).</summary>
public sealed record FlagCounts(long Read, long Scored, long Unscored);

public static class PersonaFlag
{
    public const string ColumnPrefix = "persona:";

    /// <summary>The traits to score: each at <paramref name="tapIndex"/> when given, else at its own chosen tap.</summary>
    public static List<FlagTrait> Traits(PersonaVectors vectors, IEnumerable<string> names, int? tapIndex, bool raw)
    {
        var list = new List<FlagTrait>();
        foreach (string n in names)
        {
            var v = vectors[n];
            int t = tapIndex ?? v.Best ?? throw new PersonaSpecException($"trait \"{n}\" has no chosen tap in the vectors file; give --tap");
            if (t <= 0 || t >= vectors.TapCount)
            {
                throw new PersonaSpecException($"tap {PersonaVectors.TapId(t)} is not a tap past the embeddings of this model ({vectors.TapCount - 1} visits)");
            }
            double unit = raw ? 1 : v.Gap(t);
            if (!(Math.Abs(unit) > 0))
            {
                throw new PersonaSpecException($"trait \"{n}\" has no gap at tap {PersonaVectors.TapId(t)}");
            }
            list.Add(new FlagTrait(n, t, v.Direction(t), unit, v.Base(t)));
        }
        return list;
    }

    /// <summary>
    /// One exchange's values, a trait each (NaN where there were no rows): the projection difference of its reply against
    /// the model's own reply over <paramref name="rows"/>, or with <paramref name="proxy"/> the last prompt row's
    /// coefficient.
    /// </summary>
    public static double[] Score(IPersonaModel model, PersonaExchange exchange, IReadOnlyList<FlagTrait> traits, string rows, bool proxy)
    {
        var values = new double[traits.Count];
        if (proxy)
        {
            var c = model.Capture(exchange with { Reply = null }, "last-prompt");
            for (int i = 0; i < traits.Count; i++)
            {
                var t = traits[i];
                values[i] = c.Rows == 0 ? double.NaN : (PersonaMath.Dot(c.Mean[t.TapIndex], t.Direction) - t.Base) / t.Unit;
            }
            return values;
        }
        if (exchange.Reply is null)
        {
            throw new PersonaSpecException("a row without a reply has nothing to compare with the model's own; give --proxy to score prompts alone");
        }
        var data = model.Capture(exchange, rows);
        var own = model.Capture(exchange with { Reply = null }, rows);
        for (int i = 0; i < traits.Count; i++)
        {
            var t = traits[i];
            values[i] = data.Rows == 0 || own.Rows == 0
                ? double.NaN
                : (PersonaMath.Dot(data.Mean[t.TapIndex], t.Direction) - PersonaMath.Dot(own.Mean[t.TapIndex], t.Direction)) / t.Unit;
        }
        return values;
    }

    /// <summary>
    /// Reads <paramref name="dataPath"/> (any format classify reads) and writes JSON lines to <paramref name="outPath"/>:
    /// every input column, then a <c>persona:&lt;trait&gt;</c> number for each trait (null where the row could not be
    /// scored). Both paths are refused when they lie in a folder marked extraction-only (rule 6).
    /// </summary>
    public static FlagCounts FlagFile(IPersonaModel model, string dataPath, string outPath, IReadOnlyList<FlagTrait> traits, string rows, bool proxy,
        string promptColumn = "prompt", string replyColumn = "completion", string? systemColumn = null, Action<long>? progress = null) =>
        FlagFiles(model, [dataPath], outPath, traits, rows, proxy, promptColumn, replyColumn, systemColumn, progress);

    /// <summary>
    /// <see cref="FlagFile"/> over several inputs in order, into one output: local files, or files of a Hugging Face
    /// dataset, read by range as the rows go (nothing of them is written but the output). The first input's format and
    /// columns are checked, and each is read in its own detected format.
    /// </summary>
    public static FlagCounts FlagFiles(IPersonaModel model, IReadOnlyList<string> dataPaths, string outPath, IReadOnlyList<FlagTrait> traits, string rows, bool proxy,
        string promptColumn = "prompt", string replyColumn = "completion", string? systemColumn = null, Action<long>? progress = null)
    {
        foreach (string p in dataPaths.Where(p => !Amql.Hf.Datasets.DataFiles.IsRemote(p)))
        {
            ExtractionOnly.RefuseAsTrainingData(p);
        }
        ExtractionOnly.RefuseAsTrainingData(outPath);
        string dataPath = dataPaths[0];
        var detected = DataFormat.Detect(dataPath);
        var columns = detected.Columns.Select(c => c.Name).ToHashSet(StringComparer.Ordinal);
        if (!columns.Contains(promptColumn))
        {
            throw new PersonaSpecException($"{dataPath} has no column \"{promptColumn}\" (columns: {string.Join(", ", columns)}); name it with --prompt");
        }
        if (!proxy && !columns.Contains(replyColumn))
        {
            throw new PersonaSpecException($"{dataPath} has no column \"{replyColumn}\"; name it with --reply, or give --proxy to score prompts alone");
        }
        var clash = columns.Where(c => traits.Any(t => t.Column == c)).ToList();
        if (clash.Count > 0)
        {
            throw new PersonaSpecException($"{dataPath} already has {string.Join(", ", clash)}: flag a file that has not been flagged, or its source");
        }
        long read = 0, scored = 0, unscored = 0;
        string? dir = Path.GetDirectoryName(Path.GetFullPath(outPath));
        if (dir is not null) Directory.CreateDirectory(dir);
        string tmp = outPath + ".tmp";
        var json = new JsonSerializerOptions { Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping };
        using (var writer = new StreamWriter(tmp, false, new UTF8Encoding(false)))
        foreach (string path in dataPaths)
        {
            using var reader = RowReader.Open(path, path == dataPath ? detected.Options : null);
            foreach (var row in reader)
            {
                read++;
                var o = new JsonObject();
                foreach (var (name, value) in row.Pairs())
                {
                    o[name] = value;
                }
                double[]? values = null;
                string? prompt = row.Error is null ? row[promptColumn] : null;
                string? reply = proxy ? null : row[replyColumn];
                if (!string.IsNullOrWhiteSpace(prompt) && (proxy || !string.IsNullOrEmpty(reply)))
                {
                    var ex = new PersonaExchange(systemColumn is null ? null : row[systemColumn], prompt, reply);
                    values = Score(model, ex, traits, rows, proxy);
                }
                bool any = false;
                for (int i = 0; i < traits.Count; i++)
                {
                    double v = values?[i] ?? double.NaN;
                    any |= double.IsFinite(v);
                    o[traits[i].Column] = double.IsFinite(v) ? JsonValue.Create(v) : null;
                }
                if (any) scored++;
                else unscored++;
                writer.Write(o.ToJsonString(json));
                writer.Write('\n');
                progress?.Invoke(read);
            }
        }
        File.Move(tmp, outPath, overwrite: true);
        return new FlagCounts(read, scored, unscored);
    }
}
