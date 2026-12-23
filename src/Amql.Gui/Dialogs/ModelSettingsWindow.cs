using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using Amql.Gui.Explorer;
using Amql.Gui.Services;

namespace Amql.Gui.Dialogs;

/// <summary>
/// The settings a model carries in its container: which drafter helps in which situation, how it replies, what memory it
/// takes, and its rules for tool calls. Drawn from the catalogue that comes with them (<see cref="ModelSettingsForm"/>),
/// for a container on this machine or a model on a server.
/// </summary>
public sealed class ModelSettingsWindow : Window
{
    private readonly ExplorerSource _source;
    private readonly StackPanel _groups = new() { Margin = new Thickness(16, 12, 16, 12) };
    private readonly TextBlock _status = new() { TextWrapping = TextWrapping.Wrap, VerticalAlignment = VerticalAlignment.Center };
    private readonly Button _save = new() { Content = "Save", MinWidth = 90, Padding = new Thickness(8, 4, 8, 4), Margin = new Thickness(8, 0, 0, 0) };
    private readonly Button _reload = new()
    {
        Content = "Save and load again", Padding = new Thickness(8, 4, 8, 4), Margin = new Thickness(8, 0, 0, 0),
        ToolTip = "Loads the model again, once the replies it is writing are done, so that every change is used",
    };
    private ModelSettingsForm? _form;

    public ModelSettingsWindow(ExplorerSource source)
    {
        _source = source;
        Title = $"Model settings: {source.Title}";
        Width = 720;
        Height = 760;
        WindowStartupLocation = WindowStartupLocation.CenterOwner;
        SetResourceReference(BackgroundProperty, "SolidBackgroundFillColorBaseBrush");

        var close = new Button { Content = "Close", IsCancel = true, MinWidth = 90, Padding = new Thickness(8, 4, 8, 4), Margin = new Thickness(8, 0, 0, 0) };
        close.Click += (_, _) => Close();
        _save.Click += async (_, _) => await SaveAsync(reload: false);
        _reload.Click += async (_, _) => await SaveAsync(reload: true);
        var bottom = new DockPanel { Margin = new Thickness(16, 8, 16, 12) };
        foreach (var button in new[] { close, _reload, _save })
        {
            DockPanel.SetDock(button, Dock.Right);
            bottom.Children.Add(button);
        }
        bottom.Children.Add(_status);

        var root = new DockPanel();
        DockPanel.SetDock(bottom, Dock.Bottom);
        root.Children.Add(bottom);
        root.Children.Add(new ScrollViewer { VerticalScrollBarVisibility = ScrollBarVisibility.Auto, Content = _groups });
        Content = root;
        ShowButtons();
        Loaded += async (_, _) => await ReadAsync();
    }

    private void Say(string text, bool bad = false)
    {
        _status.Text = text;
        _status.Foreground = bad ? Brushes.IndianRed : (Brush)FindResource("TextFillColorSecondaryBrush");
    }

    private async Task ReadAsync()
    {
        Say("Reading the settings…");
        try
        {
            Draw(ModelSettingsForm.Read(await _source.SettingsAsync()));
            Say(_form!.Problems.Count > 0 ? string.Join(" ", _form.Problems)
                : _form.WaitingForReload.Count > 0 ? $"Used when the model next loads: {string.Join(", ", _form.WaitingForReload)}." : "", _form.Problems.Count > 0);
        }
        catch (Exception e)
        {
            Say(e.Message, bad: true);
        }
    }

    private async Task SaveAsync(bool reload)
    {
        if (_form is not { } form)
        {
            return;
        }
        _save.IsEnabled = _reload.IsEnabled = false;
        Say(reload ? "Saving, and loading the model again…" : "Saving…");
        try
        {
            var described = await _source.ChangeSettingsAsync(form.Changes(), reload);
            Draw(ModelSettingsForm.Read(described));
            Say(ModelSettingsForm.Said(described));
        }
        catch (Exception e)
        {
            Say(e.Message, bad: true);   // what was typed stays, to be put right
            ShowButtons();
        }
    }

    private void ShowButtons()
    {
        _save.IsEnabled = _form?.Changed == true;
        _reload.Visibility = _form?.Loaded == true ? Visibility.Visible : Visibility.Collapsed;
        _reload.IsEnabled = _form is { } f && (f.Changed || f.WaitingForReload.Count > 0);
    }

    private void Draw(ModelSettingsForm form)
    {
        _form = form;
        _groups.Children.Clear();
        foreach (var (title, rows) in form.Groups)
        {
            _groups.Children.Add(new TextBlock { Text = title, FontSize = 16, FontWeight = FontWeights.SemiBold, Margin = new Thickness(0, 8, 0, 8) });
            foreach (var row in rows)
            {
                _groups.Children.Add(Line(row));
            }
        }
        ShowButtons();
    }

    private Grid Line(ModelSettingsForm.Row row)
    {
        var line = new Grid { Margin = new Thickness(0, 0, 0, 14) };
        line.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        line.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(250) });

        var words = new StackPanel { Margin = new Thickness(0, 0, 16, 0) };
        words.Children.Add(new TextBlock { Text = row.Title, FontWeight = FontWeights.SemiBold });
        words.Children.Add(Small(row.FullHelp, "TextFillColorSecondaryBrush"));
        if (row.Note is { } note)
        {
            words.Children.Add(Small(note, "SystemFillColorCautionBrush"));
        }
        line.Children.Add(words);

        var editor = Editor(row);
        editor.VerticalAlignment = VerticalAlignment.Top;
        Grid.SetColumn(editor, 1);
        line.Children.Add(editor);
        return line;
    }

    private static TextBlock Small(string text, string brush)
    {
        var block = new TextBlock { Text = text, FontSize = 12, TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 2, 0, 0) };
        block.SetResourceReference(TextBlock.ForegroundProperty, brush);
        return block;
    }

    private FrameworkElement Editor(ModelSettingsForm.Row row)
    {
        var panel = new StackPanel();
        if (row.Choices.Count > 0)
        {
            var box = new ComboBox { HorizontalAlignment = HorizontalAlignment.Stretch };
            foreach (var (label, value) in row.Choices)
            {
                box.Items.Add(new ComboBoxItem { Content = value.Length == 0 ? "Not set" : label, Tag = value, ToolTip = label, IsSelected = value == row.Text });
            }
            box.SelectionChanged += (_, _) =>
            {
                row.Text = (box.SelectedItem as ComboBoxItem)?.Tag as string ?? "";
                ShowButtons();
            };
            panel.Children.Add(box);
            panel.Children.Add(Small($"Not set: {row.Unset}", "TextFillColorTertiaryBrush"));
            System.Windows.Automation.AutomationProperties.SetName(box, row.Title);
            return panel;
        }
        var text = new TextBox { Text = row.Text };
        System.Windows.Automation.AutomationProperties.SetName(text, row.Title);
        var empty = Small($"Empty: {row.Unset}", "TextFillColorTertiaryBrush");
        text.TextChanged += (_, _) =>
        {
            row.Text = text.Text;
            ShowButtons();
        };
        panel.Children.Add(text);
        panel.Children.Add(empty);
        return panel;
    }
}
