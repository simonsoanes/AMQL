using System.Windows;
using System.Windows.Controls;
using Amql.Gui.Services;

namespace Amql.Gui.Dialogs;

/// <summary>
/// Asks for a model's new folder name, checking it as it is typed: what the
/// folder becomes and what else the move touches. A rename that cannot happen
/// (the name is taken, the server has the model loaded) cannot be confirmed.
/// </summary>
public partial class RenameModelDialog : Window
{
    private readonly string _path;
    private readonly AppSettings _settings;

    /// <summary>The checked rename, once confirmed.</summary>
    public ModelRename.Plan Plan { get; private set; }

    public RenameModelDialog(string path, AppSettings settings)
    {
        InitializeComponent();
        _path = path;
        _settings = settings;
        Plan = ModelRename.Prepare(path, "", settings);
        TitleText.Text = $"Rename {Plan.Name}";
        NameBox.Text = Plan.Name;
        Loaded += (_, _) =>
        {
            NameBox.Focus();
            NameBox.SelectAll();
        };
    }

    private void OnNameChanged(object sender, TextChangedEventArgs e)
    {
        Plan = ModelRename.Prepare(_path, NameBox.Text, _settings);
        bool unchanged = string.Equals(NameBox.Text.Trim(), Plan.Name, StringComparison.Ordinal);
        BlockerText.Text = Plan.Blocker ?? "";
        BlockerText.Visibility = Plan.Blocker is null || unchanged ? Visibility.Collapsed : Visibility.Visible;
        WarningList.ItemsSource = Plan.Blocker is null ? Plan.Warnings : null;
        RenameButton.IsEnabled = Plan.Blocker is null;
    }

    private void OnRename(object sender, RoutedEventArgs e)
    {
        if (Plan.Blocker is null)
        {
            DialogResult = true;
        }
    }
}
