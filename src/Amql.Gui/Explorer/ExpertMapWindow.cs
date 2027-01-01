using System.Globalization;
using System.Text.Json.Nodes;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;
using System.Windows.Data;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Imaging;

namespace Amql.Gui.Explorer;

/// <summary>
/// A container's expert map drawn: every expert a cell, a layer a row. For a concept, how much more or less than usual its
/// text uses each expert; for none, how far the concept each expert is most for is ahead of its next. Clicking a cell (or asking
/// for one by number) lists what that expert is for.
/// </summary>
public sealed class ExpertMapWindow : Window
{
    private sealed record Choice(string Label, string? Concept);

    private sealed record Row(string What, string Detail, string Value);

    private readonly ExplorerSource _source;
    private readonly int _layers, _experts;
    private readonly List<string> _concepts;
    private readonly ComboBox _choice = new() { MinWidth = 260, DisplayMemberPath = nameof(Choice.Label) };
    private readonly TextBox _layer = new() { Width = 56 }, _expert = new() { Width = 56 };
    private readonly Image _image = new() { Stretch = Stretch.Fill, Cursor = Cursors.Cross };
    private readonly TextBlock _hover = new() { Margin = new Thickness(0, 8, 0, 0), TextWrapping = TextWrapping.Wrap };
    private readonly TextBlock _more = new() { VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(6, 0, 0, 0) };
    private readonly TextBlock _less = new() { VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(0, 0, 6, 0) };
    private readonly Border _scale = new() { Width = 160, Height = 10 };
    private readonly TextBlock _listTitle = new() { FontWeight = FontWeights.SemiBold, TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 0, 0, 6) };
    private readonly ListView _list = new();
    private readonly GridView _columns = new();
    private double[] _values = [], _ahead = [];
    private int?[]? _of;
    private int _asked;

    public ExpertMapWindow(ExplorerSource source, JsonObject summary, string? concept = null)
    {
        _source = source;
        _layers = summary["layers"]!.GetValue<int>();
        _experts = summary["experts"]!.GetValue<int>();
        var concepts = summary["concepts"]!.AsArray().OfType<JsonObject>().ToList();
        _concepts = concepts.Select(c => c["name"]!.ToString()).ToList();

        Title = $"Experts of {source.Title}";
        Width = 1180;
        Height = 640;
        MinWidth = 760;
        MinHeight = 420;
        WindowStartupLocation = WindowStartupLocation.CenterOwner;
        SetResourceReference(BackgroundProperty, "SolidBackgroundFillColorBaseBrush");
        SetResourceReference(ForegroundProperty, "TextFillColorPrimaryBrush");

        var choices = new List<Choice> { new("What each expert is most for", null) };
        choices.AddRange(concepts.Select(c => new Choice($"{c["name"]} ({c["kind"]})", c["name"]!.ToString())));
        choices.AddRange((summary["groups"] as JsonObject ?? []).Where(g => !_concepts.Contains(g.Key, StringComparer.OrdinalIgnoreCase))
            .Select(g => new Choice($"{g.Key} (group)", g.Key)));
        _choice.ItemsSource = choices;
        _choice.SelectedItem = choices.FirstOrDefault(c => c.Concept == concept) ?? choices[0];
        _choice.SelectionChanged += async (_, _) => await ShowMapAsync();
        AutomationProperties.SetName(_choice, "Concept");
        AutomationProperties.SetName(_layer, "Layer");
        AutomationProperties.SetName(_expert, "Expert");
        AutomationProperties.SetName(_image, "Expert map: a row for each layer, a column for each expert");

        var root = new DockPanel { Margin = new Thickness(16) };
        var top = new WrapPanel { Margin = new Thickness(0, 0, 0, 10) };
        top.Children.Add(_choice);
        top.Children.Add(Label("Layer", 20));
        top.Children.Add(_layer);
        top.Children.Add(Label("Expert", 10));
        top.Children.Add(_expert);
        var show = new Button { Content = "What is it for?", Margin = new Thickness(8, 0, 0, 0), IsDefault = true };
        show.Click += async (_, _) => await ShowTypedAsync();
        top.Children.Add(show);
        DockPanel.SetDock(top, Dock.Top);
        root.Children.Add(top);

        var side = new DockPanel { Width = 420, Margin = new Thickness(16, 0, 0, 0) };
        DockPanel.SetDock(_listTitle, Dock.Top);
        side.Children.Add(_listTitle);
        _list.View = _columns;
        side.Children.Add(_list);
        DockPanel.SetDock(side, Dock.Right);
        root.Children.Add(side);

        var foot = new StackPanel();
        var legend = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 8, 0, 0) };
        legend.Children.Add(_less);
        legend.Children.Add(_scale);
        legend.Children.Add(_more);
        foot.Children.Add(legend);
        foot.Children.Add(_hover);
        DockPanel.SetDock(foot, Dock.Bottom);
        root.Children.Add(foot);

        // The map with its two axes: layers down, experts across.
        var map = new Grid();
        map.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        map.ColumnDefinitions.Add(new ColumnDefinition());
        map.RowDefinitions.Add(new RowDefinition());
        map.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        RenderOptions.SetBitmapScalingMode(_image, BitmapScalingMode.NearestNeighbor);
        Grid.SetColumn(_image, 1);
        map.Children.Add(_image);
        var down = Axis("Layer 0", $"Layer {_layers - 1}", Dock.Top, Dock.Bottom);
        down.Margin = new Thickness(0, 0, 6, 0);
        map.Children.Add(down);
        var across = Axis("Expert 0", $"Expert {_experts - 1}", Dock.Left, Dock.Right);
        Grid.SetColumn(across, 1);
        Grid.SetRow(across, 1);
        map.Children.Add(across);
        root.Children.Add(map);
        Content = root;

        _image.MouseMove += (_, e) => Hover(At(e.GetPosition(_image)));
        _image.MouseLeave += (_, _) => Hover(null);
        _image.MouseLeftButtonUp += async (_, e) =>
        {
            if (At(e.GetPosition(_image)) is { } cell)
            {
                (_layer.Text, _expert.Text) = ($"{cell.Layer}", $"{cell.Expert}");
                await ShowExpertAsync(cell.Layer, cell.Expert);
            }
        };
        Loaded += async (_, _) => await ShowMapAsync();
        Hover(null);
    }

    private static TextBlock Label(string text, double left) => new() { Text = text, VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(left, 0, 6, 0) };

    private static DockPanel Axis(string from, string to, Dock start, Dock end)
    {
        var axis = new DockPanel { LastChildFill = false };
        foreach (var (text, dock) in new[] { (from, start), (to, end) })
        {
            var label = new TextBlock { Text = text, FontSize = 11 };
            label.SetResourceReference(TextBlock.ForegroundProperty, "TextFillColorSecondaryBrush");
            DockPanel.SetDock(label, dock);
            axis.Children.Add(label);
        }
        return axis;
    }

    private (int Layer, int Expert)? At(Point p)
    {
        if (_image.ActualWidth <= 0 || _image.ActualHeight <= 0)
        {
            return null;
        }
        return (Math.Clamp((int)(p.Y / _image.ActualHeight * _layers), 0, _layers - 1), Math.Clamp((int)(p.X / _image.ActualWidth * _experts), 0, _experts - 1));
    }

    private static string Signed(double v) => v.ToString("+0.00;-0.00;0.00", CultureInfo.CurrentCulture);

    private void Hover((int Layer, int Expert)? cell)
    {
        if (cell is not { } c || _values.Length == 0)
        {
            _hover.Text = "Point at a cell to read it; click it to list what the expert is for.";
            return;
        }
        int i = c.Layer * _experts + c.Expert;
        string value = _of is null ? Signed(_values[i]) : _of[i] is { } of ? $"most for {_concepts[of]} ({Signed(_values[i])}), {_ahead[i]:0.00} ahead of its next concept" : "this layer routes over no experts";
        _hover.Text = $"Layer {c.Layer}, expert {c.Expert}: {value}";
    }

    private async Task ShowMapAsync()
    {
        if (_choice.SelectedItem is not Choice choice)
        {
            return;
        }
        await AskAsync(() => _source.ExpertsAsync(choice.Concept), d =>
        {
            double[] Read(string key) => (d[key] as JsonArray ?? []).Select(v => v!.GetValue<double>()).ToArray();
            (_values, _ahead) = (Read("values"), Read("ahead"));
            _of = (d["concept"] as JsonArray)?.Select(v => v?.GetValue<int>()).ToArray();
            (_less.Text, _more.Text) = _of is null ? ("less than usual", "more than usual") : ("serves several alike", "serves one concept alone");
            Draw();
            if (choice.Concept is null)
            {
                List("Concepts by how many experts are most for them", ["Concept", "Experts"],
                    _of!.Where(o => o is not null).GroupBy(o => o!.Value).OrderByDescending(g => g.Count()).Select(g => new Row(_concepts[g.Key], $"{g.Count()}", "")));
            }
            else
            {
                List($"Experts used most, against usual, by text about {choice.Concept}", ["Layer and expert", "Against usual", "Ahead of next"],
                    (d["top"] as JsonArray ?? []).Select(t => new Row($"{t!["layer"]}, {t["expert"]}", Signed(t["value"]!.GetValue<double>()), Signed(t["ahead"]!.GetValue<double>()))));
            }
        });
    }

    private async Task ShowTypedAsync()
    {
        if (!int.TryParse(_layer.Text, out int layer) || !int.TryParse(_expert.Text, out int expert) || layer < 0 || layer >= _layers || expert < 0 || expert >= _experts)
        {
            _hover.Text = $"Give a layer from 0 to {_layers - 1} and an expert from 0 to {_experts - 1}.";
            return;
        }
        await ShowExpertAsync(layer, expert);
    }

    private Task ShowExpertAsync(int layer, int expert) => AskAsync(() => _source.ExpertsAsync(layer: layer, expert: expert), d =>
        List($"What layer {layer}, expert {expert} is for", ["Concept", "Kind", "Against usual"],
            (d["concepts"] as JsonArray ?? []).Select(c => new Row(c!["name"]!.ToString(), c["kind"]!.ToString(), Signed(c["value"]!.GetValue<double>())))));

    // The answer to the last question asked is the one drawn, whichever comes first.
    private async Task AskAsync(Func<Task<JsonObject>> ask, Action<JsonObject> draw)
    {
        int asked = ++_asked;
        try
        {
            var answer = await ask();
            if (asked == _asked)
            {
                draw(answer);
            }
        }
        catch (Exception e)
        {
            if (asked == _asked)
            {
                _hover.Text = e.Message;
            }
        }
    }

    private void List(string title, string[] heads, IEnumerable<Row> rows)
    {
        _listTitle.Text = title;
        _columns.Columns.Clear();
        string[] from = [nameof(Row.What), nameof(Row.Detail), nameof(Row.Value)];
        for (int i = 0; i < heads.Length; i++)
        {
            _columns.Columns.Add(new GridViewColumn { Header = heads[i], DisplayMemberBinding = new Binding(from[i]), Width = i == 0 ? 160 : 118 });
        }
        _list.ItemsSource = rows.ToList();
    }

    // ── colour ──────────────────────────────────────────────────────────────

    private void Draw()
    {
        bool dark = Background is SolidColorBrush { Color: var b } && b.R + b.G + b.B < 384;
        Color none = dark ? Color.FromRgb(0x38, 0x38, 0x38) : Color.FromRgb(0xef, 0xef, 0xef),
            more = dark ? Color.FromRgb(0x33, 0x8c, 0xed) : Color.FromRgb(0x25, 0x7d, 0xe0),
            less = dark ? Color.FromRgb(0xeb, 0x62, 0x63) : Color.FromRgb(0xec, 0x46, 0x47);
        var shown = _of is null ? _values : _ahead;
        var pixels = new byte[shown.Length * 4];
        for (int i = 0; i < shown.Length; i++)
        {
            // The scale is the map's own bound, so that maps of two concepts compare.
            double t = Math.Min(1, Math.Abs(shown[i]) / Amql.Inference.ExpertMap.MostValue);
            var to = shown[i] < 0 ? less : more;
            pixels[i * 4] = Between(none.B, to.B, t);
            pixels[i * 4 + 1] = Between(none.G, to.G, t);
            pixels[i * 4 + 2] = Between(none.R, to.R, t);
            pixels[i * 4 + 3] = 255;
        }
        _image.Source = BitmapSource.Create(_experts, _layers, 96, 96, PixelFormats.Bgra32, null, pixels, _experts * 4);
        _scale.Background = new LinearGradientBrush(_of is null
            ? new GradientStopCollection { new(less, 0), new(none, 0.5), new(more, 1) }
            : new GradientStopCollection { new(none, 0), new(more, 1) }, 0);
    }

    private static byte Between(byte from, byte to, double t) => (byte)Math.Round(from + (to - from) * t);
}
