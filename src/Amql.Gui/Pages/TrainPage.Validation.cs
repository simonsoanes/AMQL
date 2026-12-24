using System.Globalization;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Shapes;
using Amql.Gui.Classify;
using Amql.Gui.Training;
using Amql.Gui.Windows;
using Microsoft.Win32;

namespace Amql.Gui.Pages;

/// <summary>A row of a validation table, as the grid shows it.</summary>
public sealed record ValidationGridRow(string Name, long Rows, string First, string Latest, string Change, string BitsPerByte, string Failing)
{
    public static ValidationGridRow From(ValidationTableRow r) => new(
        r.Name, r.Rows, ValidationTableRow.Loss3(r.FirstLoss), ValidationTableRow.Loss3(r.Loss), ValidationTableRow.Signed(r.Change),
        r.BitsPerByte is { } b ? b.ToString("0.000", CultureInfo.InvariantCulture) : "–",
        r.Failing is { } f ? f.ToString("N0", CultureInfo.CurrentCulture) : "–");
}

// The Train page's Validation card (train --validate, docs/corpus-validation.md) and the validation section of the
// run panel, which reads the validate lines of train.log.jsonl.
public partial class TrainPage
{
    private string _validationShown = "";

    private void LoadValidation()
    {
        var v = Form.Validation;
        FillValidateList(v.FileList);
        ValidateClassBox.Text = v.ClassField;
        ValidateRulesBox.Text = v.ClassifyRules;
        FillValidateClassifyServers();
        ValidateClassifyModelBox.Text = v.ClassifyModel;
        ValidateEveryBox.Text = v.Every is { } every ? Num(every) : "";
        ValidateFailBox.Text = v.FailAbove is { } limit ? Num(limit) : "";
        ValidateLimitBox.Text = v.Limit is { } rows ? Num(rows) : "";
    }

    /// <summary>The card into the settings; a box that holds no number keeps the last good value and says so in <paramref name="problems"/>.</summary>
    private void ReadValidation(List<string>? problems)
    {
        var v = Form.Validation;
        v.Files = ValidateList.Items.Cast<ListBoxItem>().Select(i => (string)i.Tag).ToList();
        v.ClassField = ValidateClassBox.Text.Trim();
        v.ClassifyRules = ValidateRulesBox.Text.Trim();
        string server = TagOf(ValidateClassifyServerBox, "");
        v.ClassifyServer = server == ClassifierServers.UrlId ? ValidateClassifyUrlBox.Text.Trim() : server;
        v.ClassifyModel = ValidateClassifyModelBox.Text.Trim();
        int? Whole(TextBox box, string label, int? current)
        {
            string t = box.Text.Trim();
            if (t.Length == 0) return null;
            if (int.TryParse(t, NumberStyles.Integer, CultureInfo.InvariantCulture, out int n)) return n;
            if (v.Enabled) problems?.Add($"{label}: '{t}' is not a whole number.");
            return current;
        }
        v.Every = Whole(ValidateEveryBox, "Validate every", v.Every);
        v.Limit = Whole(ValidateLimitBox, "Rows at most", v.Limit);
        string fail = ValidateFailBox.Text.Trim();
        if (fail.Length == 0)
        {
            v.FailAbove = null;
        }
        else if (double.TryParse(fail, NumberStyles.Float, CultureInfo.InvariantCulture, out double d) && double.IsFinite(d))
        {
            v.FailAbove = d;
        }
        else if (v.Enabled)
        {
            problems?.Add($"Fail above: '{fail}' is not a number (write it like 3 or 2.5).");
        }
    }

    /// <summary>The card for a run here or on a server: on a server a note says what is sent.</summary>
    private void ShowValidationCard()
    {
        ValidateRemoteNote.Visibility = Form.IsLocal ? Visibility.Collapsed : Visibility.Visible;
        ValidateClassifyUrlPanel.Visibility = TagOf(ValidateClassifyServerBox, "") == ClassifierServers.UrlId ? Visibility.Visible : Visibility.Collapsed;
    }

    /// <summary>The rules file's own server first, then the servers Studio knows, then an address typed in.</summary>
    private void FillValidateClassifyServers()
    {
        bool was = _loading;
        _loading = true;
        string server = Form.Validation.ClassifyServer.Trim();
        ValidateClassifyServerBox.Items.Clear();
        ValidateClassifyServerBox.Items.Add(new ComboBoxItem { Content = "The rules file's own", Tag = "" });
        foreach (var (id, label) in ClassifierServers.Choices(server))
        {
            ValidateClassifyServerBox.Items.Add(new ComboBoxItem { Content = label, Tag = id });
        }
        string select = ValidateClassifyServerBox.Items.Cast<ComboBoxItem>().Any(i => (string)i.Tag == server && server.Length > 0) ? server
            : ClassifyTrainingSettings.IsAddress(server) ? ClassifierServers.UrlId
            : "";
        if (select == ClassifierServers.UrlId)
        {
            ValidateClassifyUrlBox.Text = server;
        }
        ValidateClassifyServerBox.SelectedItem = ValidateClassifyServerBox.Items.Cast<ComboBoxItem>().FirstOrDefault(i => (string)i.Tag == select);
        _loading = was;
    }

    private void OnValidateClassifyServerChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_loading)
        {
            return;
        }
        OnSettingChanged(sender, e);
    }

    /// <summary>"Dataset…": a Hugging Face dataset at the end of the files to validate.</summary>
    private void OnAddValidateDataset(object sender, RoutedEventArgs e)
    {
        var dlg = new Dialogs.HfDatasetDialog("to validate on") { Owner = Window.GetWindow(this) };
        if (dlg.ShowDialog() == true && dlg.Spec is { } spec)
        {
            var files = ValidateList.Items.Cast<ListBoxItem>().Select(i => (string)i.Tag).ToList();
            if (!files.Contains(spec, StringComparer.Ordinal))
            {
                files.Add(spec);
            }
            FillValidateList(files);
            OnSettingChanged(sender, e);
        }
    }

    private void FillValidateList(IReadOnlyList<string> files)
    {
        ValidateList.Items.Clear();
        foreach (var file in files)
        {
            ValidateList.Items.Add(new ListBoxItem { Content = Amql.Hf.Datasets.DataFiles.Display(file), Tag = file, ToolTip = file });
        }
    }

    private const string ValidateFilter =
        "Text to validate (*.jsonl;*.json;*.parquet;*.csv;*.tsv;*.gz;*.txt;*.md)|*.jsonl;*.json;*.parquet;*.csv;*.tsv;*.gz;*.txt;*.md|All files (*.*)|*.*";

    private void OnAddValidate(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFileDialog { Title = "Files to validate", Filter = ValidateFilter, Multiselect = true };
        if (dlg.ShowDialog(Window.GetWindow(this)) != true)
        {
            return;
        }
        var files = ValidateList.Items.Cast<ListBoxItem>().Select(i => (string)i.Tag).ToList();
        files.AddRange(dlg.FileNames.Where(f => !files.Contains(f, StringComparer.OrdinalIgnoreCase)));
        FillValidateList(files);
        OnSettingChanged(sender, e);
    }

    private void OnRemoveValidate(object sender, RoutedEventArgs e)
    {
        int i = ValidateList.SelectedIndex;
        if (i < 0)
        {
            return;
        }
        ValidateList.Items.RemoveAt(i);
        if (ValidateList.Items.Count > 0)
        {
            ValidateList.SelectedIndex = Math.Min(i, ValidateList.Items.Count - 1);
        }
        OnSettingChanged(sender, e);
    }

    private void OnBrowseValidateRules(object sender, RoutedEventArgs e) =>
        Browse(ValidateRulesBox, "Rules that classify the files to validate", RulesFilter);

    private void OnValidateByChanged(object sender, RoutedEventArgs e)
    {
        if (ValidationGrid is null)
        {
            return;     // still being built
        }
        _validationShown = "";
        ShowValidationResults(Session.Progress);
    }

    /// <summary>The validation section of the run panel: a table per class (or file) and each one's loss over the steps.</summary>
    private void ShowValidationResults(TrainingProgress p)
    {
        var reports = p.Validations;
        ValidationSection.Visibility = reports.Count > 0 ? Visibility.Visible : Visibility.Collapsed;
        if (reports.Count == 0)
        {
            _validationShown = "";
            return;
        }
        bool files = ValidateByFile.IsChecked == true;
        var latest = reports[^1];
        string key = $"{Session.RunDirectory}|{files}|{reports.Count}|{latest.Step}|{p.TotalSteps}";
        if (key == _validationShown)
        {
            return;     // the log said nothing new about validation
        }
        _validationShown = key;
        ValidationNameColumn.Header = files ? "File" : "Class";
        ValidationFirstColumn.Header = reports.Count > 1 ? $"Loss at step {reports[0].Step ?? 0:N0}" : "Loss at step 0";
        ValidationGrid.ItemsSource = ValidationTable.Rows(reports, files).Select(ValidationGridRow.From).ToList();
        var facts = new List<string> { $"At step {latest.Step ?? 0:N0}: {latest.Rows:N0} rows scored in {TrainingRuns.Duration(TimeSpan.FromSeconds(latest.Seconds))}" };
        if (latest.Unusable > 0) facts.Add($"{latest.Unusable:N0} unusable (a completion longer than a sequence)");
        if (latest.Unclassified > 0) facts.Add($"{latest.Unclassified:N0} unclassified");
        if (latest.FailAbove is { } limit) facts.Add($"failing is a mean loss above {TrainingArguments.Number(limit)} nats");
        if (!files && latest.Classes.Count == 0) facts.Add("the rows have no classes: only All is shown (Files shows each file)");
        ValidationSummary.Text = string.Join(" · ", facts);

        var series = ValidationTable.Series(reports, files);
        ValidationChart.EmptyText = "Each class's loss appears here after the first validation.";
        ValidationChart.ShowSeries(series.Select(x => (x.Name, (IReadOnlyList<(int Step, double Loss)>)x.Points)).ToList(), p.TotalSteps);
        ValidationLegend.Children.Clear();
        for (int i = 0; i < series.Count; i++)
        {
            var row = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 0, 16, 2) };
            row.Children.Add(new Ellipse { Width = 8, Height = 8, Fill = LossChart.SeriesBrush(i), VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(0, 0, 6, 0) });
            row.Children.Add(new TextBlock { Text = series[i].Name, Style = (Style)FindResource("Caption") });
            ValidationLegend.Children.Add(row);
        }
    }
}
