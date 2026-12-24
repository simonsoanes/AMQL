namespace Amql.Train;

/// <summary>
/// Validation inside a training run (<c>train --validate</c>): the frozen set in <c>&lt;run&gt;/validation</c>, scored
/// before the first step, every <see cref="Every"/> steps and at the last, each time as <c>step-NNNNNNN.json</c> and
/// <c>.rows.jsonl</c> there and a <c>validate</c> line in the run's log. Changes are against step 0.
/// </summary>
public sealed class ValidationRun
{
    public const string Folder = "validation";
    public bool GuardPromotion { get; set; }

    public required ValidationSet Set { get; init; }

    /// <summary>The run's <c>validation</c> folder.</summary>
    public required string Directory { get; init; }

    /// <summary>Steps between validations; 0 validates only at step 0 and the last step.</summary>
    public int Every { get; init; }

    public int Batch { get; init; } = 4;
    public int SeqLen { get; init; } = 512;
    public double? FailAbove { get; init; }
    public int? Limit { get; init; }

    public static string ReportPath(string folder, int step) => Path.Combine(folder, $"step-{step:D7}.json");

    public bool Due(int step, int lastStep) => step == 0 || step == lastStep || (Every > 0 && step % Every == 0);

    /// <summary>Due in a round of steps <paramref name="first"/> to <paramref name="last"/> (local SGD across replicas): at
    /// its end when the round holds a multiple of <see cref="Every"/>, or the last step.</summary>
    public bool DueIn(int first, int last, int lastStep) =>
        last == lastStep || (Every > 0 && last / Every > (first - 1) / Every);

    /// <summary>Scores the set with the model's current weights and records it; returns the report.</summary>
    public ValidationReport Run(TrainableModel model, int step, Action<string, object> log) =>
        Run(b => Negate(model.TargetLogprobs(b)), step, log);

    public ValidationReport Run(CorpusValidator.TargetNll nll, int step, Action<string, object> log)
    {
        // Step 0's report is the baseline; on a resume it is read back from its file.
        string basePath = ReportPath(Directory, 0);
        var baseline = step > 0 && File.Exists(basePath) ? ValidationReport.Load(basePath) : null;
        var report = CorpusValidator.Score(nll, Set, new ValidationScoreOptions
        {
            Batch = Batch,
            SeqLen = SeqLen,
            FailAbove = FailAbove,
            Limit = Limit,
            Baseline = baseline,
            BaselineName = baseline is null ? null : "step 0",
        }, step);
        if (step == 0)
        {
            // Its own baseline: every change 0, so a table reads "since step 0" from the start.
            CorpusValidator.Compare(report, report);
        }
        report.Save(ReportPath(Directory, step));
        report.SaveRows(Path.Combine(Directory, $"step-{step:D7}.rows.jsonl"), Set.Files);
        log("validate", report.ToJson());
        return report;
    }

    private static float[] Negate(float[] logprobs)
    {
        var nll = new float[logprobs.Length];
        for (int i = 0; i < nll.Length; i++) nll[i] = -logprobs[i];
        return nll;
    }
}
