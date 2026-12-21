using System.Text.Json.Nodes;
using System.Windows;
using System.Windows.Controls;
using Amql.Gui.Services;

namespace Amql.Gui.Dialogs;

/// <summary>
/// "New micromodel": the spec of an empty micromodel (docs/micromodels.md) from a few fields, checked with the
/// server's own rules (<see cref="MicroModelForm"/>). On OK, <see cref="Spec"/> holds the create body; the caller makes
/// it on a server (<c>POST /amql/micromodels</c>) or as a container in a local folder.
/// </summary>
public sealed class NewMicroModelDialog : Window
{
    private readonly MicroModelForm _form = new();
    private readonly TextBlock _error;
    private readonly ComboBox? _folder;

    public JsonObject? Spec { get; private set; }

    /// <summary>The folder chosen for a local container, when folders were offered.</summary>
    public string? Folder => _folder?.SelectedItem as string;

    /// <param name="where">Where it will be made, for the title line ("on dgx-01", "in a folder of this computer").</param>
    /// <param name="folders">Local folders to choose from (a container made on this computer); null for a server.</param>
    public NewMicroModelDialog(string where, IReadOnlyList<string>? folders = null)
    {
        Title = "New micromodel";
        Width = 600;
        SizeToContent = SizeToContent.Height;
        ResizeMode = ResizeMode.NoResize;
        WindowStartupLocation = WindowStartupLocation.CenterOwner;

        var grid = new Grid { Margin = new Thickness(16) };
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(140) });
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        int row = 0;

        void Line(UIElement e)
        {
            grid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
            Grid.SetRow(e, row++);
            Grid.SetColumnSpan(e, 2);
            grid.Children.Add(e);
        }

        T Field<T>(string label, T control, string tip) where T : FrameworkElement
        {
            grid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
            var l = new TextBlock { Text = label, Style = (Style)FindResource("FieldLabel"), Margin = new Thickness(0, 6, 12, 6) };
            Grid.SetRow(l, row);
            grid.Children.Add(l);
            control.Margin = new Thickness(0, 3, 0, 3);
            control.ToolTip = tip;
            Grid.SetRow(control, row++);
            Grid.SetColumn(control, 1);
            grid.Children.Add(control);
            return control;
        }

        TextBox Box(string label, string text, string tip, bool mono = false)
        {
            var b = Field(label, new TextBox { Text = text }, tip);
            if (mono)
            {
                b.FontFamily = (System.Windows.Media.FontFamily)FindResource("MonoFont");
            }
            return b;
        }

        ComboBox Pick(string label, string[] items, string selected, string tip)
        {
            var c = Field(label, new ComboBox { ItemsSource = items, SelectedItem = selected }, tip);
            return c;
        }

        Line(new TextBlock
        {
            Text = $"An empty micromodel {where}: a small network that learns from what it is shown while it serves. " +
                   "Send it features and targets (observe) and it trains; ask it (predict) and it answers in microseconds.",
            TextWrapping = TextWrapping.Wrap,
            Style = (Style)FindResource("Caption"),
            Margin = new Thickness(0, 0, 0, 10),
        });
        if (folders is not null)
        {
            _folder = Field("Folder", new ComboBox { ItemsSource = folders, SelectedIndex = folders.Count > 0 ? 0 : -1 },
                "The model folder to make its container in");
        }
        var key = Box("Name", "", "Its model id and folder name: letters, digits, '.', '_' and '-' (e.g. game.npc.dodge)", mono: true);
        var features = Box("Features", "", "The inputs' names, separated by commas (e.g. dx, dy, speed)", mono: true);
        var outputs = Box("Outputs", "", "The outputs' names, separated by commas; empty for one output", mono: true);
        var kind = Pick("Kind", MicroModelForm.Kinds, _form.Kind,
            "continuous: any numbers; binary_gate: one output in 0..1 (a yes/no decision); scores: one score per output");
        var hidden = Box("Hidden layers", _form.Hidden, "The hidden layers' widths, e.g. 32, 32 (it adds layers itself when its error stays high)", mono: true);
        var device = Pick("Device", MicroModelForm.Devices, _form.Device, "auto: the GPU when the server has one and the model fits, else the CPU");
        var rate = Box("Learning rate", _form.LearningRate, "Adam's step size", mono: true);
        var batch = Box("Batch size", _form.BatchSize, "Rows drawn from the replay buffer per training step", mono: true);
        var replay = Box("Replay buffer", _form.ReplayCapacity, "How many recent observations it keeps to learn from", mono: true);
        var steps = Box("Steps per tick", _form.StepsPerTick, "Training steps after each tick that brought observations", mono: true);
        var seed = Box("Seed", _form.Seed, "Its weights and sampling follow from this seed and the observations", mono: true);

        _error = new TextBlock { TextWrapping = TextWrapping.Wrap, Foreground = (System.Windows.Media.Brush)FindResource("BadBrush"), Margin = new Thickness(0, 8, 0, 0) };
        Line(_error);

        var buttons = new StackPanel { Orientation = Orientation.Horizontal, HorizontalAlignment = HorizontalAlignment.Right, Margin = new Thickness(0, 14, 0, 0) };
        var ok = new Button { Content = "Create", IsDefault = true, Padding = new Thickness(18, 4, 18, 4), Style = (Style)FindResource("AccentButtonStyle") };
        var cancel = new Button { Content = "Cancel", IsCancel = true, Padding = new Thickness(18, 4, 18, 4), Margin = new Thickness(8, 0, 0, 0) };
        buttons.Children.Add(ok);
        buttons.Children.Add(cancel);
        Line(buttons);
        Content = grid;

        ok.Click += (_, _) =>
        {
            _form.Key = key.Text;
            _form.Features = features.Text;
            _form.Outputs = outputs.Text;
            _form.Kind = kind.SelectedItem as string ?? "continuous";
            _form.Hidden = hidden.Text;
            _form.Device = device.SelectedItem as string ?? "auto";
            _form.LearningRate = rate.Text;
            _form.BatchSize = batch.Text;
            _form.ReplayCapacity = replay.Text;
            _form.StepsPerTick = steps.Text;
            _form.Seed = seed.Text;
            if (_folder is not null && Folder is null)
            {
                _error.Text = "Choose a folder (add one on the Server page first).";
                return;
            }
            Spec = _form.Build(out var error);
            if (Spec is null)
            {
                _error.Text = error;
                return;
            }
            DialogResult = true;
        };
        Loaded += (_, _) => key.Focus();
    }
}
