using System.Globalization;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using Amql.Inference;
using Microsoft.Win32;

namespace Amql.Gui.Explorer;

/// <summary>Asks for an adapter to add: its folder, the name it goes by, its kind and (a LoRA's) weight.</summary>
public sealed class AddAdapterDialog : Window
{
    private readonly TextBox _folder = new() { MinWidth = 360 };
    private readonly TextBox _name = new();
    private readonly ComboBox _kind = new();
    private readonly TextBox _weight = new() { Text = "1", Width = 80, HorizontalAlignment = HorizontalAlignment.Left };
    private readonly TextBlock _error = new() { Foreground = System.Windows.Media.Brushes.IndianRed, TextWrapping = TextWrapping.Wrap };
    private readonly StackPanel _weightRow;

    public string Folder => _folder.Text.Trim();
    public string AdapterName => _name.Text.Trim();
    public string? Kind => (_kind.SelectedItem as ComboBoxItem)?.Tag as string;
    public double Weight { get; private set; } = 1;

    public AddAdapterDialog(ExplorerSource source, string? kind)
    {
        Title = "Add an adapter";
        Width = 560;
        SizeToContent = SizeToContent.Height;
        WindowStartupLocation = WindowStartupLocation.CenterOwner;
        ResizeMode = ResizeMode.NoResize;
        SetResourceReference(BackgroundProperty, "SolidBackgroundFillColorBaseBrush");

        _kind.Items.Add(new ComboBoxItem { Content = "Tell from the files", Tag = null });
        _kind.Items.Add(new ComboBoxItem { Content = "Entail (a program run beside the model)", Tag = "entail" });
        if (source.TakesLora)
        {
            _kind.Items.Add(new ComboBoxItem { Content = "LoRA (an update to the model's weights)", Tag = "lora" });
        }
        _kind.SelectedIndex = kind switch { "entail" => 1, "lora" when source.TakesLora => 2, _ => 0 };

        var panel = new StackPanel { Margin = new Thickness(16) };
        panel.Children.Add(new TextBlock
        {
            Text = source.TakesLora
                ? $"Added to {source.Title} while it serves, and kept in its settings so a restart runs it too."
                : $"Copied into the container ({source.Title}) under adapters/, so every server that runs it runs the adapter.",
            TextWrapping = TextWrapping.Wrap,
            Margin = new Thickness(0, 0, 0, 12),
        });

        var browse = new Button { Content = "Browse…", Margin = new Thickness(6, 0, 0, 0), Padding = new Thickness(8, 2, 8, 2) };
        browse.Click += (_, _) =>
        {
            var dlg = new OpenFolderDialog { Title = "Adapter folder" };
            if (dlg.ShowDialog(this) == true)
            {
                _folder.Text = dlg.FolderName;
            }
        };
        _folder.TextChanged += (_, _) => OnFolderChanged();
        var folderRow = new DockPanel();
        DockPanel.SetDock(browse, Dock.Right);
        folderRow.Children.Add(browse);
        folderRow.Children.Add(_folder);
        panel.Children.Add(Row("Folder", folderRow));
        panel.Children.Add(Row("Name", _name));
        panel.Children.Add(Row("Kind", _kind));
        _weightRow = Row("Weight (LoRA)", _weight);
        panel.Children.Add(_weightRow);
        _kind.SelectionChanged += (_, _) => ShowWeight();
        panel.Children.Add(_error);

        var buttons = new StackPanel { Orientation = Orientation.Horizontal, HorizontalAlignment = HorizontalAlignment.Right, Margin = new Thickness(0, 12, 0, 0) };
        var add = new Button { Content = "Add", IsDefault = true, MinWidth = 80, Padding = new Thickness(8, 4, 8, 4), Margin = new Thickness(0, 0, 8, 0) };
        add.Click += (_, _) => Accept();
        var cancel = new Button { Content = "Cancel", IsCancel = true, MinWidth = 80, Padding = new Thickness(8, 4, 8, 4) };
        buttons.Children.Add(add);
        buttons.Children.Add(cancel);
        panel.Children.Add(buttons);
        Content = panel;
        ShowWeight();
    }

    private static StackPanel Row(string label, UIElement field)
    {
        var row = new StackPanel { Margin = new Thickness(0, 0, 0, 8) };
        row.Children.Add(new TextBlock { Text = label, FontWeight = FontWeights.SemiBold, Margin = new Thickness(0, 0, 0, 2) });
        row.Children.Add(field);
        return row;
    }

    private bool IsLora => Kind == "lora" || (Kind is null && Directory.Exists(Folder) && LoraAdapter.IsLora(Folder));

    // The weight is a LoRA's: shown when one is chosen, or when the folder holds one and the kind is left to the files.
    private void ShowWeight() => _weightRow.Visibility = _kind.Items.Count > 2 && IsLora ? Visibility.Visible : Visibility.Collapsed;

    private void OnFolderChanged()
    {
        if (Directory.Exists(Folder))
        {
            // A server knows an adapter by a plain name: letters, digits and . _ - +.
            string name = string.Concat(Path.GetFileName(Path.TrimEndingDirectorySeparator(Folder))
                .Select(c => char.IsAsciiLetterOrDigit(c) || c is '.' or '_' or '-' or '+' ? c : '-')).TrimStart('.');
            _name.Text = name;
        }
        ShowWeight();
    }

    private void Accept()
    {
        if (!Directory.Exists(Folder))
        {
            _error.Text = "Choose the adapter's folder.";
            return;
        }
        if (AdapterName.Length == 0 || AdapterName[0] == '.' ||
            !AdapterName.All(c => char.IsAsciiLetterOrDigit(c) || c is '.' or '_' or '-' or '+'))
        {
            _error.Text = "The name is letters, digits, '.', '_', '-' and '+', not starting with '.'.";
            return;
        }
        if (IsLora)
        {
            if (!double.TryParse(_weight.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out double w) || !double.IsFinite(w))
            {
                _error.Text = "The weight is a number (1 applies the LoRA as trained).";
                return;
            }
            Weight = w;
        }
        DialogResult = true;
    }
}
