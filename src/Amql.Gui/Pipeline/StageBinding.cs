namespace Amql.Gui.Pipeline;

/// <summary>
/// A page opened for a pipeline stage: the stage whose settings the page shows and edits in place of its own
/// (<c>AppSettings.Current</c>), how to save them (into pipeline.json), and the folder its runs go in. A page given
/// none is the page on its own, as before.
/// </summary>
public sealed class StageBinding
{
    public required PipelineDocument Pipeline { get; init; }

    public required PipelineStage Stage { get; init; }

    /// <summary>Saves the pipeline (the stage's settings are part of it).</summary>
    public required Action Save { get; init; }

    /// <summary>The stage's folder: the page's runs folder while it shows the stage.</summary>
    public string RunsFolder => PipelineStore.StageFolder(Pipeline, Stage);

    /// <summary>The page was replaced or let go by the Pipeline page: it no longer writes its controls into the stage
    /// (it would put back values the runner has since changed, as the app closes).</summary>
    public bool Retired { get; set; }
}
