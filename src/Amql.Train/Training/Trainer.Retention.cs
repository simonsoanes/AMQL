namespace Amql.Train;

public sealed record RetentionGroup(string Name, int Rows, long Tokens, double Loss);
public sealed record RetentionScore(int Step, string Corpus, RetentionGroup[] Groups);

public sealed partial class Trainer
{
    private string? _corpusHash;
    private int _validatedStep = -1;
    private void ValidateAt(ValidationRun validation, int step)
    {
        if (_validatedStep == step) return;
        var report = validation.Run(_model, step, _log);
        _validatedStep = step;
        if (!validation.GuardPromotion) return;
        var groups = new List<RetentionGroup>();
        void Add(string name, ValidationGroup group) =>
            groups.Add(new(name, group.Rows, group.Tokens, group.Loss));
        Add("overall", report.All);
        foreach (var g in report.Classes) Add("class " + g.Name, g);
        foreach (var g in report.Files) Add("file " + g.Name, g);
        _corpusHash ??= Digest(Path.Combine(validation.Directory, ValidationSet.RowsFile));
        State.Retention = report.Complete && groups.All(g => g.Tokens > 0 && double.IsFinite(g.Loss))
            ? new RetentionScore(step, _corpusHash, groups.OrderBy(g => g.Name, StringComparer.Ordinal).ToArray())
            : null;
        if (step == 0) State.InitialRetention = State.Retention;
    }
}
