namespace Amql.Train;

// Preference training (--dpo, DpoTrainer) and reward training (--reward, GrpoTrainer): objectives whose micro-batches
// and evaluation come through Batches and Evaluation, as on-policy distillation's do (docs/training.md).
public sealed partial class Trainer
{
    /// <summary>The evaluation's score is better when higher (reward training: the mean reward).</summary>
    public bool EvalHigherIsBetter { get; init; }

    /// <summary>Told of each step that was applied, before its <c>step</c> line: the objective logs what it measured.</summary>
    public Action<int>? StepDone { get; init; }

    /// <summary>The evaluation, or null when it could not be measured (a pause was asked for).</summary>
    private double? Measure() => Evaluation is { } score ? score() : Evaluate();

    /// <summary>
    /// Why a run with <c>--dpo</c> or <c>--reward</c> cannot go with something else asked of it, by name; null when it
    /// can, or has neither. The command line and <see cref="Run"/> both refuse by this.
    /// </summary>
    public static string? ObjectiveRefusal(TrainOptions o, bool tensorParallel, bool dataParallel, bool stream, bool classify, bool persona, bool trainRows)
    {
        if (o.Dpo is null && o.Grpo is null)
        {
            return null;
        }
        string name = o.Dpo is not null ? "--dpo" : "--reward";
        string? why =
            o.Dpo is not null && o.Grpo is not null ? "--reward: one objective a run"
            : o.Teacher is not null ? "--teacher: one objective a run"
            : tensorParallel ? "--tp / --tp-local: not built across nodes"
            : dataParallel ? "--dp / --dp-local: not built across replicas (they are sent sequences, not an objective)"
            : stream ? "--stream: not built with streamed weights"
            : o.Nvfp4Native ? "--nvfp4 native: not built (NVFP4-aware, the default for NVFP4 containers, takes the same path as on-policy distillation)"
            : o.Optimizer == Optimizer.Sven ? "--optimizer sven: Sven solves for a non-negative residual a micro-batch, which this loss is not"
            : persona ? "--persona: one objective a run"
            : classify ? "--classify: its rows are sequences to imitate, not pairs or prompts"
            : trainRows ? "--train-rows: not built"
            : null;
        return why is null ? null : $"{name} does not run with {why}";
    }

    /// <summary>Refuses a run whose objective meets something it is not built with, or was not given its maker of
    /// batches (its data would otherwise be trained on with cross-entropy).</summary>
    private void CheckObjective()
    {
        if (O.Dpo is null && O.Grpo is null)
        {
            return;
        }
        if (ObjectiveRefusal(O, _model.Cluster is not null, DataParallel is not null || O.DataParallel is not null, _model.Stream is not null,
                _stream is not null, Persona is not null || O.Persona is not null, RowMask is not null || O.TrainRows is not null) is { } why)
        {
            throw new NotSupportedException(why);
        }
        if (Batches is null || (_eval.Count > 0 && Evaluation is null))
        {
            throw new InvalidOperationException($"{(O.Dpo is not null ? "--dpo" : "--reward")}: the run was not given its objective (Batches, Evaluation)");
        }
    }
}
