#if AMQL_DESKTOP
using System.Globalization;
using System.Windows;
using System.Windows.Controls;
using Amql.Classify;

namespace Amql.Gui.Classify;

/// <summary>
/// The rules editor in a window of its own, for the Train page's classification card: OK returns the rules as
/// edited, Cancel returns nothing and changes nothing. OK is offered while the rules have problems (they may be
/// saved unfinished), and the problems stay listed at the top.
/// </summary>
public sealed class RulesEditorDialog : Window
{
    private readonly RulesEditor _editor = new();

    private RulesEditorDialog(ClassifyRules rules, IReadOnlyList<string> columns)
    {
        Title = string.IsNullOrWhiteSpace(rules.Name) ? "Classification rules" : $"Classification rules: {rules.Name}";
        Width = 980;
        Height = 760;
        MinWidth = 700;
        MinHeight = 400;
        WindowStartupLocation = WindowStartupLocation.CenterOwner;
        _editor.Load(rules, columns);

        var ok = new Button { Content = "OK", IsDefault = true, MinWidth = 90, Margin = new Thickness(0, 0, 8, 0), Padding = new Thickness(14, 5, 14, 5) };
        ok.SetResourceReference(StyleProperty, "AccentButtonStyle");
        ok.Click += (_, _) => DialogResult = true;
        var cancel = new Button { Content = "Cancel", IsCancel = true, MinWidth = 90, Padding = new Thickness(14, 5, 14, 5) };
        var buttons = new StackPanel { Orientation = Orientation.Horizontal, HorizontalAlignment = HorizontalAlignment.Right, Margin = new Thickness(20, 10, 20, 14) };
        buttons.Children.Add(ok);
        buttons.Children.Add(cancel);

        var scroll = new ScrollViewer { VerticalScrollBarVisibility = ScrollBarVisibility.Auto, Content = new Border { Padding = new Thickness(20, 16, 20, 8), Child = _editor } };
        var root = new DockPanel();
        DockPanel.SetDock(buttons, Dock.Bottom);
        root.Children.Add(buttons);
        root.Children.Add(scroll);
        Content = root;
    }

    /// <summary>
    /// Edits a copy of <paramref name="rules"/>, offering <paramref name="columns"/> in templates and checking the
    /// rules against them. Returns the edited copy, or null when cancelled.
    /// </summary>
    public static ClassifyRules? Show(Window owner, ClassifyRules rules, IReadOnlyList<string> columns)
    {
        var dialog = new RulesEditorDialog(rules, columns) { Owner = owner };
        return dialog.ShowDialog() == true ? dialog._editor.Rules.Clone() : null;
    }

    /// <summary>
    /// Asks how new rules start: empty, "Sort by label" (one output per label typed) or "Keep or drop" (one output to
    /// train on, for rows the classifier is sure enough of). Null when cancelled.
    /// </summary>
    public static ClassifyRules? ChooseStart(Window owner, IReadOnlyList<string> columns, string server, string? model)
    {
        var choice = new ListBox { Margin = new Thickness(0, 0, 0, 10) };
        choice.Items.Add(new ListBoxItem { Content = "Sort by label: one output for each label you name, and the rest into \"other\"", Tag = "sort" });
        choice.Items.Add(new ListBoxItem { Content = "Keep or drop: rows the classifier is sure enough of go to an output to train on; the rest are dropped", Tag = "keep" });
        choice.Items.Add(new ListBoxItem { Content = "Empty: the classifier's input only; add the rules and outputs yourself", Tag = "empty" });
        choice.SelectedIndex = 0;

        var labels = new TextBox { ToolTip = "The labels, separated by commas, as the classifier names them" };
        var keepLabel = new TextBox { ToolTip = "Empty: whatever the label, the confidence decides" };
        var threshold = new TextBox { Text = "0.8", Width = 80, HorizontalAlignment = HorizontalAlignment.Left };
        var sortPanel = Labelled("Labels (comma-separated)", labels, "For example: refusal, answer. Each gets a rule (label equals it) and an output of its own; output names are the labels in lower case.");
        var keepPanel = new StackPanel();
        keepPanel.Children.Add(Labelled("Keep at confidence", threshold, "From 0 to 1: rows whose decision is at least this sure are kept."));
        keepPanel.Children.Add(Labelled("Only with the label (optional)", keepLabel, "Keeps only rows with this label as well, such as good."));

        var problem = new TextBlock { TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 6, 0, 0) };
        problem.SetResourceReference(TextBlock.ForegroundProperty, "WarnBrush");
        var ok = new Button { Content = "Start from this", IsDefault = true, MinWidth = 110, Margin = new Thickness(0, 0, 8, 0), Padding = new Thickness(14, 5, 14, 5) };
        ok.SetResourceReference(StyleProperty, "AccentButtonStyle");
        var cancel = new Button { Content = "Cancel", IsCancel = true, MinWidth = 90, Padding = new Thickness(14, 5, 14, 5) };
        var buttons = new StackPanel { Orientation = Orientation.Horizontal, HorizontalAlignment = HorizontalAlignment.Right, Margin = new Thickness(0, 12, 0, 0) };
        buttons.Children.Add(ok);
        buttons.Children.Add(cancel);

        var stack = new StackPanel { Margin = new Thickness(20, 16, 20, 14) };
        var title = new TextBlock { Text = "New rules" };
        title.SetResourceReference(StyleProperty, "SectionTitle");
        stack.Children.Add(title);
        stack.Children.Add(choice);
        stack.Children.Add(sortPanel);
        stack.Children.Add(keepPanel);
        stack.Children.Add(problem);
        stack.Children.Add(buttons);
        var window = new Window
        {
            Title = "New rules", Owner = owner, Width = 640, SizeToContent = SizeToContent.Height, ResizeMode = ResizeMode.NoResize,
            WindowStartupLocation = WindowStartupLocation.CenterOwner, Content = stack,
        };
        void ShowChoice()
        {
            string tag = (choice.SelectedItem as ListBoxItem)?.Tag as string ?? "empty";
            sortPanel.Visibility = tag == "sort" ? Visibility.Visible : Visibility.Collapsed;
            keepPanel.Visibility = tag == "keep" ? Visibility.Visible : Visibility.Collapsed;
            problem.Text = "";
        }
        choice.SelectionChanged += (_, _) => ShowChoice();
        ShowChoice();
        ClassifyRules? made = null;
        ok.Click += (_, _) =>
        {
            string tag = (choice.SelectedItem as ListBoxItem)?.Tag as string ?? "empty";
            switch (tag)
            {
                case "sort":
                    var names = labels.Text.Split(',').Select(l => l.Trim()).Where(l => l.Length > 0).ToList();
                    if (names.Count == 0)
                    {
                        problem.Text = "Name at least one label.";
                        return;
                    }
                    made = ClassifyStarters.SortByLabel(columns, names, server, model);
                    break;
                case "keep":
                    if (!double.TryParse(threshold.Text.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out double t) || t < 0 || t > 1)
                    {
                        problem.Text = "The confidence is a number from 0 to 1, such as 0.8.";
                        return;
                    }
                    made = ClassifyStarters.KeepOrDrop(columns, server, model, t, keepLabel.Text);
                    break;
                default:
                    made = new ClassifyRules
                    {
                        Input = new InputSpec { Columns = columns.ToList() },
                        Classifier = new ClassifierSpec { Server = server, Model = string.IsNullOrWhiteSpace(model) ? null : model, Text = ClassifyStarters.TextTemplate(columns) },
                    };
                    break;
            }
            window.DialogResult = true;
        };
        return window.ShowDialog() == true ? made : null;
    }

    private static FrameworkElement Labelled(string label, FrameworkElement field, string help)
    {
        var stack = new StackPanel { Margin = new Thickness(0, 2, 0, 6) };
        var row = new DockPanel();
        var text = new TextBlock { Text = label, Width = 200, VerticalAlignment = VerticalAlignment.Center };
        text.SetResourceReference(StyleProperty, "FieldLabel");
        DockPanel.SetDock(text, Dock.Left);
        row.Children.Add(text);
        row.Children.Add(field);
        stack.Children.Add(row);
        var h = new TextBlock { Text = help, TextWrapping = TextWrapping.Wrap, Margin = new Thickness(200, 2, 0, 0) };
        h.SetResourceReference(StyleProperty, "HelpText");
        stack.Children.Add(h);
        return stack;
    }
}
#endif
