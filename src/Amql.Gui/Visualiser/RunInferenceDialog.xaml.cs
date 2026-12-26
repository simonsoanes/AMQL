using System.Globalization;
using System.Text.Json.Nodes;
using System.Windows;
using Amql.Gui.Explorer;
using Microsoft.Win32;

namespace Amql.Gui.Visualiser;

/// <summary>
/// Collects the parameters for a live run. The visualiser drives the CLI as a
/// child process rather than hosting inference here, so the model never loads
/// into the GUI: a 27B run needs its memory in the child, cancellation kills a
/// process instead of unwinding a thread inside the UI, and a crash in the
/// runtime cannot take the window with it.
/// </summary>
public sealed partial class RunInferenceDialog : Window
{
    public RunInferenceDialog(string containerPath, string prompt)
    {
        InitializeComponent();
        ContainerBox.Text = containerPath;
        PromptBox.Text = prompt;
    }

    /// <summary>For a container on a server: the run is that server's.</summary>
    public RunInferenceDialog(ExplorerSource source, string prompt) : this(source.LocalPath ?? source.Title, prompt)
    {
        if (!source.Traces)
        {
            return;
        }
        Source = source;
        ContainerLabel.Text = "Run on the server";
        ContainerBox.IsReadOnly = true;
        BrowseButton.Visibility = Visibility.Collapsed;
        WhereText.Text = "The server runs it in a process of its own on its CPU, so the model it serves goes on answering and no GPU memory is taken. "
            + "It runs the container's own weights: adapters are not in it, and a large model is slow. Stop, or closing the window, ends the run on the server.";
    }

    /// <summary>The server that runs it; null to run amql-cli here.</summary>
    public ExplorerSource? Source { get; }

    /// <summary>The run as a server's trace route takes it.</summary>
    public JsonObject Request => new()
    {
        ["prompt"] = Prompt, ["steps"] = Steps, ["temperature"] = Temperature, ["chat"] = UseChat, ["logit_lens"] = LogitLens, ["attention"] = TraceAttention,
    };

    public string ContainerPath => ContainerBox.Text.Trim();
    public string Prompt => PromptBox.Text;
    public int Steps { get; private set; } = 8;
    public float Temperature { get; private set; }
    public bool LogitLens => LensCheck.IsChecked == true;
    public bool TraceAttention => AttentionCheck.IsChecked == true;
    public bool UseChat => ChatCheck.IsChecked == true;
    public bool AutoFit => AutoFitCheck.IsChecked == true;

    private void OnBrowse(object sender, RoutedEventArgs e)
    {
        var dialog = new OpenFolderDialog { Title = "Open VINDEX3 Container" };
        if (dialog.ShowDialog(this) == true)
        {
            ContainerBox.Text = dialog.FolderName;
        }
    }

    private void OnRun(object sender, RoutedEventArgs e)
    {
        if (ContainerPath.Length == 0)
        {
            Reject("A container directory is required.");
            return;
        }
        if (Prompt.Length == 0)
        {
            Reject("A prompt is required — there is nothing to trace without one.");
            return;
        }
        if (!int.TryParse(StepsBox.Text.Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out int steps)
            || steps < -1 || steps == 0)
        {
            Reject("Steps must be a positive whole number, or -1 to run until a stop token.");
            return;
        }
        if (!float.TryParse(TempBox.Text.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out float temp)
            || temp < 0f)
        {
            Reject("Temperature must be a number, 0 or greater. Use 0 for greedy decoding.");
            return;
        }

        Steps = steps;
        Temperature = temp;
        DialogResult = true;
    }

    private void Reject(string message)
        => MessageBox.Show(this, message, "Run Inference", MessageBoxButton.OK, MessageBoxImage.Warning);
}
