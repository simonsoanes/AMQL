namespace Amql.Train;

/// <summary>A tokenised training sequence and which of its tokens are learned.</summary>
public sealed record TrainSequence(int[] Tokens, bool[] Learn)
{
    /// <summary>A chat exchange (a prompt and its reply), not plain text: a persona's offsets act on these only
    /// (docs/persona-vectors.md, section 9: plain pre-training text is never trained under the offset).</summary>
    public bool Chat { get; init; }

    /// <summary>Positions predicted (every token after the first that is learned).</summary>
    public int TargetCount
    {
        get
        {
            int n = 0;
            for (int i = 1; i < Tokens.Length; i++)
            {
                if (Learn[i]) n++;
            }
            return n;
        }
    }
}

public enum LrSchedule
{
    Cosine,
    Linear,
    Constant,
}

/// <summary>
/// Everything a run is configured with. Saved into every checkpoint; a resumed
/// run takes the saved values unless the command line names new ones (only the
/// ones that cannot change the meaning of the saved state may change).
/// </summary>
public sealed class TrainOptions
{
    public int Steps { get; set; }
    public double LearningRate { get; set; } = 1e-5;
    public double MinLearningRate { get; set; } = 1e-6;
    public int WarmupSteps { get; set; } = 10;
    public LrSchedule Schedule { get; set; } = LrSchedule.Cosine;
    public double WeightDecay { get; set; } = 0.0;
    public double Beta1 { get; set; } = 0.9;
    public double Beta2 { get; set; } = 0.95;
    public double Epsilon { get; set; } = 1e-8;
    public double ClipNorm { get; set; } = 1.0;

    /// <summary>The optimiser: AdamW (the default, and what a run saved before this existed used), Sven, with one
    /// condition a micro-batch (docs/training.md, "Sven"), SOAP-Muon (docs/training.md, "SOAP-Muon"), or Rowan
    /// (docs/rowan.md). Fixed when a run starts.</summary>
    public Optimizer Optimizer { get; set; } = Optimizer.AdamW;

    /// <summary>Sven: the most singular directions kept (k); 0 keeps all of them (k = the conditions of the step).</summary>
    public int SvenRank { get; set; }

    /// <summary>Sven: a singular value is kept only above this fraction of the largest (rtol, in [0, 1)).</summary>
    public double SvenRtol { get; set; } = 1e-3;

    /// <summary>Sven: the residual exponent κ (Eq. 8), R = ℓ^(κ/2); 2 makes the residual the loss itself.</summary>
    public double SvenKappa { get; set; } = 2;

    /// <summary>SOAP-Muon: the bases are refreshed (one power step and a QR) every this many of its updates.</summary>
    public int SoapFrequency { get; set; } = 10;

    /// <summary>SOAP-Muon: the quintic Newton-Schulz iterations (two cubic ones follow).</summary>
    public int SoapNewtonSchulzSteps { get; set; } = 5;

    /// <summary>SOAP-Muon: sign(x)·√|x| after Newton-Schulz (the paper's stabilising heuristic, §2.1). Fixed when a
    /// run starts.</summary>
    public bool SoapSqrt { get; set; } = true;

    /// <summary>SOAP-Muon: a two-dimensional weight with a side longer than this is stepped with AdamW. Fixed when a
    /// run starts.</summary>
    public int SoapMaxDim { get; set; } = 10000;

    /// <summary>SOAP-Muon: ε of X = project(M) / (√V + ε) (the published 1e-15; AdamW's weights keep <see cref="Epsilon"/>).</summary>
    public double SoapEpsilon { get; set; } = 1e-15;

    /// <summary>Rowan: the most a matrix weight's row may change in one step, relative to its own norm (plus the
    /// algorithm's RMS floor); 0 lifts the cap. Inactive at the default rate; may change on resume (docs/rowan.md).</summary>
    public double RowanTrust { get; set; } = 0.01;

    /// <summary>Rowan: divide the look-ahead numerator by 1 − β₁^(t+1) instead of 1 − β₁ᵗ, so a constant gradient
    /// has unit gain at every step (the standard form overweights it by up to 1 + β₁ early). Fixed when a run
    /// starts (docs/rowan.md).</summary>
    public bool RowanUnitGain { get; set; }

    /// <summary>Rowan: log how concentrated each matrix weight's gradients are within rows (the largest |G| in a
    /// row over the row's RMS), every <see cref="RowanDiagEvery"/> steps — the evidence for or against a factored
    /// column moment (docs/rowan.md, "Within-row outliers"). Off by default; changes no saved state, so it may
    /// change on resume (docs/rowan.md, "Trainer integration").</summary>
    public bool RowanDiag { get; set; }

    /// <summary>Rowan: how often <see cref="RowanDiag"/> logs (steps; 0 or 1 is every step). Fixed when a run
    /// starts (docs/rowan.md).</summary>
    public int RowanDiagEvery { get; set; } = 100;

    /// <summary>Sequences in one forward pass.</summary>
    public int Batch { get; set; } = 1;

    /// <summary>Forward passes whose gradients make one optimiser step.</summary>
    public int Accumulate { get; set; } = 1;

    /// <summary>Longest sequence, in tokens (longer examples are cut, text is windowed to it).</summary>
    public int SeqLen { get; set; } = 512;

    public int Seed { get; set; } = 1234;

    /// <summary>Save a checkpoint every this many steps (0: only at pauses and the end).</summary>
    public int SaveEvery { get; set; } = 100;

    /// <summary>And at least this often in wall time (0: no time trigger).</summary>
    public double SaveMinutes { get; set; } = 30;

    /// <summary>Checkpoints kept besides the best.</summary>
    public int Keep { get; set; } = 2;

    public int EvalEvery { get; set; } = 50;

    /// <summary>A pause asked for mid-step finishes the step when that takes at most this long; otherwise the
    /// partial step is dropped (nothing of it was applied) and the run stops at the last finished step.</summary>
    public double PauseGraceSeconds { get; set; } = 30;

    /// <summary>Stop (and save) after this much wall time in this session; 0 is no limit.</summary>
    public double MaxMinutes { get; set; }

    public bool Recompute { get; set; } = true;

    /// <summary>Train each weight the container stores as NVFP4 against its own FP4 codes: the forward pass reads
    /// an f32 master rounded under the container's fixed block scales, the gradient moves the master (straight
    /// through), and the weights written back are the codes trained (see Parameter.Master). Fixed when a run starts;
    /// a run saved before this existed was trained without it.</summary>
    public bool Nvfp4Aware { get; set; }

    /// <summary>Native NVFP4 training (<c>--nvfp4 native</c>): each weight the container stores as NVFP4 is held as its
    /// codes, decoded on the fly by the products that read it, and updated by rounding into its codes
    /// (<see cref="Nvfp4Native"/>); no f32 copy of it exists. Overrides <see cref="Nvfp4Aware"/>. Fixed when a run starts.</summary>
    public bool Nvfp4Native { get; set; }

    /// <summary>Native NVFP4: what the rounding drops is kept for the next step (none, E4M3 or BF16). Fixed when a run starts.</summary>
    public Nvfp4Residual Nvfp4Residual { get; set; } = Nvfp4Residual.None;

    /// <summary>Native NVFP4: stochastic (the default) or nearest rounding into the codes. Fixed when a run starts.</summary>
    public Nvfp4Rounding Nvfp4Rounding { get; set; } = Nvfp4Rounding.Stochastic;

    /// <summary>How AdamW's moments are held (<c>--optimizer-state</c>): f32 (the default), BF16 or 8-bit blockwise.
    /// Fixed when a run starts.</summary>
    public StateFormat OptimizerState { get; set; } = StateFormat.F32;
    public bool Tf32 { get; set; }
    public string Precision { get; set; } = "f32";
    public List<string> TrainPatterns { get; set; } = new();
    public List<string> FreezePatterns { get; set; } = new();

    /// <summary><c>--train-rows</c>: only these rows (token ids) of the embedding and untied head are updated
    /// (<see cref="RowUpdateMask"/>); null updates every row. Fixed when a run starts.</summary>
    public List<int>? TrainRows { get; set; }

    /// <summary><c>--train-experts</c>: the routed experts the run trains, as <c>layer:expert</c> (<see cref="ExpertSelection"/>),
    /// resolved when the run starts; <see cref="TrainPatterns"/> holds their weights. Null when the run names none. Fixed for the run.</summary>
    public List<string>? TrainExperts { get; set; }

    /// <summary><c>--train-expert-routes</c>: with <see cref="TrainExperts"/>, each chosen expert's row of its layer's router
    /// learns too (<see cref="RowUpdateMask"/>), every other row fixed. Fixed for the run.</summary>
    public bool TrainExpertRoutes { get; set; }

    /// <summary>The update is limited to listed rows of some weights (<see cref="TrainRows"/> or <see cref="TrainExpertRoutes"/>).</summary>
    [System.Text.Json.Serialization.JsonIgnore]
    public bool RowMasked => TrainRows is not null || TrainExpertRoutes;

    /// <summary>On-policy distillation (<see cref="OnPolicyDistiller"/>): the teacher's container, whose
    /// log-probabilities grade the student's own samples of the training prompts. Null trains on the data as it is.
    /// Fixed when a run starts.</summary>
    public string? Teacher { get; set; }

    /// <summary>How on-policy distillation samples (with <see cref="Teacher"/>).</summary>
    public OnPolicyOptions? OnPolicy { get; set; }

    /// <summary>Preference training (<c>--dpo</c>, <see cref="DpoTrainer"/>). Null (and not written) without it. Fixed
    /// when a run starts.</summary>
    [System.Text.Json.Serialization.JsonIgnore(Condition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull)]
    public DpoOptions? Dpo { get; set; }

    /// <summary>Reward training (<c>--reward</c>, <see cref="GrpoTrainer"/>). Null (and not written) without it. Fixed
    /// when a run starts, but for the sync interval and the scorer's time-out.</summary>
    [System.Text.Json.Serialization.JsonIgnore(Condition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull)]
    public GrpoOptions? Grpo { get; set; }

    /// <summary>Data-parallel training (<c>--dp</c>, <c>--dp-local</c>; docs/training.md, "Data-parallel"): how the
    /// replicas share the steps and how the head collates them. Null: one node (or tensor-parallel).</summary>
    [System.Text.Json.Serialization.JsonIgnore(Condition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull)]
    public DataParallelSettings? DataParallel { get; set; }

    /// <summary><c>train --persona</c> (docs/persona-vectors.md, section 5): the spec's hash, the mode, the taps and the
    /// weights. Null (and not written) without it.</summary>
    [System.Text.Json.Serialization.JsonIgnore(Condition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull)]
    public PersonaOptions? Persona { get; set; }
}

/// <summary>How a data-parallel run collates its replicas (docs/training.md, "Data-parallel"). Saved with the run.</summary>
public sealed class DataParallelSettings
{
    /// <summary>0: every step's gradients summed on the head (<c>--dp-sync step</c>). K above 0: each replica takes K
    /// local steps, and the head averages their deltas into the base with the outer optimiser (<c>--dp-sync every:K</c>).
    /// Fixed when a run starts.</summary>
    public int LocalSteps { get; set; }

    /// <summary>Local SGD's outer optimiser: <c>avg</c> (the base moved by the averaged delta times
    /// <see cref="OuterLearningRate"/>) or <c>nesterov</c> (DiLoCo's SGD with Nesterov momentum). Fixed when a run starts.</summary>
    public string Outer { get; set; } = "avg";

    public double OuterLearningRate { get; set; } = 1.0;
    public double OuterMomentum { get; set; } = 0.9;

    /// <summary>The gradients and deltas the workers send the head: <c>f32</c> or <c>bf16</c>. Weights the head sends
    /// back are always f32 (the replicas stay equal to the base).</summary>
    public string Wire { get; set; } = "f32";

    /// <summary>Each worker reads its own data file (<c>--dp-data local</c>) instead of being sent its sequences.</summary>
    public bool LocalData { get; set; }

    /// <summary>With <see cref="LocalData"/>: each worker's file, on its own machine, in node order.</summary>
    public List<string> Shards { get; set; } = [];

    /// <summary>Each replica's share of a step, relative (the head first; <c>--dp-capacity</c>); empty: equal.</summary>
    public List<double> Capacities { get; set; } = [];
}

/// <summary>Where a worker that reads its own data (<c>--dp-data local</c>) stands in it.</summary>
public sealed record DataParallelCursor(int Epoch, int Cursor);

/// <summary>Where a run stands: everything needed to continue it exactly.</summary>
public sealed class TrainState
{
    public int Version { get; set; } = 1;
    public string? Model { get; set; }
    public string? Container { get; set; }
    public string? DataHash { get; set; }
    // Shared by every checkpoint of this run. Null for older checkpoints.
    public TrainingOrigin? Origin { get; set; }
    public int Step { get; set; }
    public int Epoch { get; set; }
    public int Cursor { get; set; }
    public long TokensSeen { get; set; }
    public double Seconds { get; set; }
    public double? LastLoss { get; set; }
    /// <summary>Step-zero held-out score, retained across pauses for promotion decisions.</summary>
    public double? InitialEval { get; set; }
    public RetentionScore? InitialRetention { get; set; }
    public RetentionScore? Retention { get; set; }
    public double? BestEval { get; set; }
    public int? BestStep { get; set; }
    public bool Finished { get; set; }
    public string? StoppedBecause { get; set; }

    /// <summary>SOAP-Muon: the updates applied to its matrix weights (t, of the bias correction and the refresh
    /// period); the step that only made the bases is not one. 0 for every other optimiser.</summary>
    public int SoapSteps { get; set; }

    /// <summary>Data-parallel runs whose workers read their own data (<c>--dp-data local</c>): each worker's position,
    /// in node order, as of <see cref="Step"/>. Null otherwise.</summary>
    [System.Text.Json.Serialization.JsonIgnore(Condition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull)]
    public List<DataParallelCursor>? DataParallelCursors { get; set; }

    /// <summary><c>train --persona</c>: each held trait's offset, the drift record, the bands last used. Null (and
    /// not written) without it.</summary>
    [System.Text.Json.Serialization.JsonIgnore(Condition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull)]
    public PersonaState? Persona { get; set; }

    public TrainOptions Options { get; set; } = new();
    public List<StepRecord> History { get; set; } = new();
}

public sealed record StepRecord(int Step, double Loss, double Lr, double GradNorm, double Seconds, int Tokens, double? Eval = null);
