using Amql.Gui.Model;
using Amql.Gui.Run;
using Amql.Gui.Services;
using Amql.Gui.Training;

namespace Amql.Gui.Tokenizing;

/// <summary>The app's way of running <c>amql-cli tokenizer</c>: the CLI <see cref="ToolLocator"/> finds, back on the front end's UI thread.</summary>
public sealed class CliTokenizerHost : ITokenizerHost
{
    public Task<int> RunAsync(IReadOnlyList<string> arguments, Action<string> onLine, CancellationToken cancel)
    {
        ToolLocator.Refresh();      // pick up a build made since the app started
        // The project's global settings (memory limits, GPU format) are for inference and are not passed:
        // the command line shown is the whole of what runs.
        return CliRunner.RunAsync(new CliSettings(), TokenizerArguments.Command, arguments, onLine, null, cancel, machineProgress: false);
    }

    public void Run(Action action) => UiThread.Run(action);
}

/// <summary>The Tokenizer page's shared pieces: the one session both front ends show, and where runs go.</summary>
public static class TokenizerTools
{
    public static ITokenizerHost Host { get; } = new CliTokenizerHost();

    /// <summary>The one tokenizer run the app shows.</summary>
    public static TokenizerSession Session { get; } = new(Host);

    /// <summary>Tokenizer runs share the Train page's runs folder (each kind lists only its own).</summary>
    public static string RunsFolder => TrainingTools.RunsFolder;

    public static TokenizerPageSettings Saved => AppSettings.Current.Tokenizer;
}
