using System.IO;
using System.Net.Http;
using System.Windows;
using System.Windows.Controls;
using Amql.Gui.Services;
using Amql.Hf.Datasets;

namespace Amql.Gui.Dialogs;

/// <summary>
/// "Add a Hugging Face dataset…" on the data lists (Classify, Tokenizer, Train): a dataset on the Hub in place of a
/// file on disk, with an optional revision, config, split and file pattern (<see cref="HfDatasetForm"/>). Look up shows
/// what it offers and what will be read. On OK, <see cref="Spec"/> holds the <c>hf://datasets/…</c> entry for the list;
/// its files are streamed as the tool reads them and never saved on this computer.
/// </summary>
public sealed class HfDatasetDialog : Window
{
    private readonly HfDatasetForm _form;
    private readonly TextBox _dataset, _revision, _config, _split, _files;
    private readonly TextBlock _details, _error;
    private readonly Button _lookUp;
    private CancellationTokenSource? _looking;

    public string? Spec { get; private set; }

    /// <param name="purpose">What the data is for, for the caption ("to classify", "to train on").</param>
    /// <param name="initial">An entry of the list to change, or null for a new one.</param>
    public HfDatasetDialog(string purpose, string? initial = null)
    {
        _form = initial is null ? new HfDatasetForm() : HfDatasetForm.From(initial);
        Title = "Hugging Face dataset";
        Width = 680;
        SizeToContent = SizeToContent.Height;
        ResizeMode = ResizeMode.NoResize;
        WindowStartupLocation = WindowStartupLocation.CenterOwner;

        var grid = new Grid { Margin = new Thickness(16) };
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(120) });
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        int row = 0;

        void Line(UIElement e)
        {
            grid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
            Grid.SetRow(e, row++);
            Grid.SetColumnSpan(e, 2);
            grid.Children.Add(e);
        }

        TextBox Box(string label, string text, string tip, string placeholder)
        {
            grid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
            var l = new TextBlock { Text = label, Style = (Style)FindResource("FieldLabel"), Margin = new Thickness(0, 6, 12, 6) };
            Grid.SetRow(l, row);
            grid.Children.Add(l);
            var b = new TextBox
            {
                Text = text,
                ToolTip = tip + (placeholder.Length > 0 ? $" (empty: {placeholder})" : ""),
                Margin = new Thickness(0, 3, 0, 3),
                FontFamily = (System.Windows.Media.FontFamily)FindResource("MonoFont"),
            };
            Grid.SetRow(b, row++);
            Grid.SetColumn(b, 1);
            grid.Children.Add(b);
            return b;
        }

        Line(new TextBlock
        {
            Text = $"Data {purpose} from a dataset on the Hugging Face Hub, in place of a file on disk. Its files are read " +
                   "from the Hub as the run goes, never saved on this computer. A gated or private dataset needs a token " +
                   "(HF_TOKEN, or huggingface-cli login).",
            TextWrapping = TextWrapping.Wrap,
            Style = (Style)FindResource("Caption"),
            Margin = new Thickness(0, 0, 0, 10),
        });
        _dataset = Box("Dataset", _form.Dataset, "owner/name as on its Hugging Face page, or the page's address", "");
        _revision = Box("Revision", _form.Revision, "A branch, tag or commit", "main");
        _config = Box("Config", _form.Config, "The subset (config) to read", "the default");
        _split = Box("Split", _form.Split, "train, test, validation…", "train when there is one, else every split");
        _files = Box("Files", _form.Files, "A file or glob in the repository, e.g. data/*.parquet; chooses files in place of config and split", "the config and split's files");

        var lookRow = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 8, 0, 0) };
        _lookUp = new Button { Content = "Look up", Padding = new Thickness(14, 3, 14, 3), ToolTip = "Ask the Hub what the dataset offers and which files these settings read" };
        lookRow.Children.Add(_lookUp);
        Line(lookRow);
        _details = new TextBlock
        {
            TextWrapping = TextWrapping.Wrap,
            FontFamily = (System.Windows.Media.FontFamily)FindResource("MonoFont"),
            Margin = new Thickness(0, 8, 0, 0),
            MaxHeight = 260,
        };
        Line(new ScrollViewer { Content = _details, VerticalScrollBarVisibility = ScrollBarVisibility.Auto, MaxHeight = 260 });
        _error = new TextBlock { TextWrapping = TextWrapping.Wrap, Foreground = (System.Windows.Media.Brush)FindResource("BadBrush"), Margin = new Thickness(0, 8, 0, 0) };
        Line(_error);

        var buttons = new StackPanel { Orientation = Orientation.Horizontal, HorizontalAlignment = HorizontalAlignment.Right, Margin = new Thickness(0, 14, 0, 0) };
        var ok = new Button { Content = initial is null ? "Add" : "OK", IsDefault = true, Padding = new Thickness(18, 4, 18, 4), Style = (Style)FindResource("AccentButtonStyle") };
        var cancel = new Button { Content = "Cancel", IsCancel = true, Padding = new Thickness(18, 4, 18, 4), Margin = new Thickness(8, 0, 0, 0) };
        buttons.Children.Add(ok);
        buttons.Children.Add(cancel);
        Line(buttons);
        Content = grid;

        _lookUp.Click += async (_, _) => await LookUpAsync();
        ok.Click += (_, _) =>
        {
            if (Read() is { } r)
            {
                Spec = r.Spec;
                DialogResult = true;
            }
        };
        Closed += (_, _) => _looking?.Cancel();
        Loaded += (_, _) => _dataset.Focus();
    }

    private HfDatasetRef? Read()
    {
        _form.Dataset = _dataset.Text;
        _form.Revision = _revision.Text;
        _form.Config = _config.Text;
        _form.Split = _split.Text;
        _form.Files = _files.Text;
        var r = _form.Build(out var error);
        _error.Text = error ?? "";
        return r;
    }

    private async Task LookUpAsync()
    {
        if (Read() is not { } r)
        {
            return;
        }
        _looking?.Cancel();
        var cts = _looking = new CancellationTokenSource();
        _lookUp.IsEnabled = false;
        _details.Text = "Asking the Hub…";
        try
        {
            string text = await Task.Run(() => HfDatasetForm.LookUp(r, cts.Token), cts.Token);
            if (!cts.IsCancellationRequested)
            {
                _details.Text = text;
            }
        }
        catch (OperationCanceledException)
        {
        }
        catch (Exception e) when (e is IOException or HttpRequestException)
        {
            _details.Text = "";
            _error.Text = e.Message;
        }
        finally
        {
            _lookUp.IsEnabled = true;
        }
    }
}
