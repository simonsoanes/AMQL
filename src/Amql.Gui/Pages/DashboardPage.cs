using System.Globalization;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Media;
using System.Windows.Shapes;
using Amql.Gui.Services;
using Amql.Gui.Windows;

namespace Amql.Gui.Pages;

/// <summary>
/// Every server at once, this machine's and the remote ones, from <see cref="NodeStatsHub"/>: totals across them on
/// top, then one row a server with the same columns, now and averaged over the hour, so the nodes compare at a
/// glance. The request bars on every row share one scale.
/// </summary>
public sealed class DashboardPage : UserControl
{
    private static readonly string[] Headers =
    {
        "Server", "Utilisation", "Hour avg", "Generating", "Tokens/s", "Requests, last 60 min", "GPU memory", "Models", "",
    };

    private readonly MainWindow _shell;
    private readonly ScrollViewer _scroll = new() { VerticalScrollBarVisibility = ScrollBarVisibility.Auto };
    private readonly UniformGrid _tiles = new() { Columns = 5, Margin = new Thickness(0, 0, 0, 12) };
    private readonly Grid _table = new();
    private readonly TextBlock _updated;

    public DashboardPage(MainWindow shell)
    {
        _shell = shell;
        var page = new StackPanel { Margin = new Thickness(28, 22, 28, 24) };
        page.Children.Add(new TextBlock { Text = "Dashboard", Style = Res<Style>("PageTitle") });
        _updated = new TextBlock { Style = Res<Style>("PageSubtitle"), TextWrapping = TextWrapping.Wrap };
        page.Children.Add(_updated);
        page.Children.Add(new TextBlock { Text = "All servers", Style = Res<Style>("SectionTitle") });
        page.Children.Add(_tiles);
        page.Children.Add(new TextBlock { Text = "By server", Style = Res<Style>("SectionTitle") });
        page.Children.Add(new Border { Style = Res<Style>("Card"), Child = _table });
        page.Children.Add(new TextBlock
        {
            Style = Res<Style>("Caption"), TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 8, 0, 0),
            Text = "Utilisation is the busiest GPU's use, or CPU use where a machine has no GPU. Averages cover the time Studio has been " +
                   "watching, up to an hour. Requests are counted per minute; every row's bars share one scale.",
        });
        _scroll.Content = page;
        Content = _scroll;
        WheelScrolling.Attach(_scroll);

        for (int i = 0; i < Headers.Length; i++)
        {
            _table.ColumnDefinitions.Add(new ColumnDefinition
            {
                Width = i == 0 ? new GridLength(1, GridUnitType.Star) : GridLength.Auto,
                MinWidth = i == 0 ? 160 : 0,
            });
        }

        NodeStatsHub.Start();
        NodeStatsHub.Updated += () =>
        {
            if (IsVisible)
            {
                Render();
            }
        };
        RemoteServers.Changed += () => _ = NodeStatsHub.PollAsync();
        IsVisibleChanged += (_, _) =>
        {
            if (IsVisible)
            {
                Render();
            }
        };
    }

    private T Res<T>(string key) => (T)FindResource(key);

    private void Render()
    {
        var nodes = NodeStatsHub.Nodes;
        var up = nodes.Where(n => n.Reachable).ToList();
        var minutes = nodes.ToDictionary(n => n.Key, n => n.RequestsPerMinute);
        long scale = Math.Max(1, minutes.Values.SelectMany(m => m).DefaultIfEmpty(0).Max());
        var avgs = nodes.ToDictionary(n => n.Key, n => n.Averages());

        _updated.Text = $"{nodes.Count} server{(nodes.Count == 1 ? "" : "s")} watched, sampled every {NodeStatsHub.Interval.TotalSeconds:0} s · " +
                        $"updated {DateTime.Now:HH:mm:ss}";

        // Totals across every server.
        var utilNow = up.Where(n => n.Utilisation is not null).Select(n => n.Utilisation!.Value).ToList();
        var utilAvg = avgs.Values.Where(a => a.Utilisation is not null).Select(a => a.Utilisation!.Value).ToList();
        long lastMinute = minutes.Values.Sum(m => m[^1]);
        _tiles.Children.Clear();
        Tile("Servers answering", $"{up.Count} of {nodes.Count}",
            nodes.Count == up.Count ? "all up" : string.Join(", ", nodes.Where(n => !n.Reachable).Select(n => $"{n.Label}: {n.Problem}")));
        Tile("Generating now", up.Sum(n => n.Active).ToString(CultureInfo.CurrentCulture),
            $"{avgs.Values.Sum(a => a.Active):0.#} on average");
        Tile("Throughput", $"{up.Sum(n => n.TokensPerSecond):0} tok/s", $"{avgs.Values.Sum(a => a.TokensPerSecond):0.#} tok/s hour average");
        Tile("Requests", minutes.Values.Sum(m => m.Sum()).ToString("N0", CultureInfo.CurrentCulture),
            $"last hour · {lastMinute} this minute");
        Tile("Mean utilisation", utilNow.Count == 0 ? "–" : $"{utilNow.Average():0}%",
            utilAvg.Count == 0 ? "" : $"{utilAvg.Average():0}% hour average");

        // One row a server.
        _table.Children.Clear();
        _table.RowDefinitions.Clear();
        _table.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        for (int c = 0; c < Headers.Length; c++)
        {
            Put(new TextBlock { Text = Headers[c], Style = Res<Style>("Caption"), FontWeight = FontWeights.SemiBold, Margin = Cell }, 0, c);
        }
        int row = 1;
        foreach (var n in nodes)
        {
            _table.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
            var avg = avgs[n.Key];

            var name = new DockPanel { Margin = Cell };
            var dot = new Ellipse
            {
                Width = 10, Height = 10, Margin = new Thickness(0, 4, 10, 0), VerticalAlignment = VerticalAlignment.Top,
                Fill = Res<Brush>(!n.Reachable ? n.IsLocal ? "IdleBrush" : "BadBrush" : n.Active > 0 ? "WarnBrush" : "GoodBrush"),
            };
            DockPanel.SetDock(dot, Dock.Left);
            name.Children.Add(dot);
            var text = new StackPanel();
            text.Children.Add(new TextBlock { Text = n.Label, FontWeight = FontWeights.SemiBold, TextTrimming = TextTrimming.CharacterEllipsis });
            text.Children.Add(new TextBlock
            {
                Text = n.Problem is { } p ? $"{n.Address} · {p}" : n.Address + (n.Host?.Host is { Length: > 0 } h && !n.IsLocal ? $" · {h}" : ""),
                Style = Res<Style>("Caption"), TextTrimming = TextTrimming.CharacterEllipsis,
            });
            name.Children.Add(text);
            Put(name, row, 0);

            var util = new StackPanel { Margin = Cell, VerticalAlignment = VerticalAlignment.Center };
            var meter = new UtilisationMeter { Width = 80, HorizontalAlignment = HorizontalAlignment.Left };
            meter.Set(n.Utilisation);
            util.Children.Add(new TextBlock { Text = n.Utilisation is { } u ? $"{u:0}%" : "–", FontWeight = FontWeights.SemiBold });
            util.Children.Add(meter);
            util.Children.Add(new TextBlock { Text = n.UtilisationSource, Style = Res<Style>("Caption") });
            Put(util, row, 1);

            Put(Value(avg.Utilisation is { } au ? $"{au:0}%" : "–", ""), row, 2);
            Put(Value(n.Active.ToString(CultureInfo.CurrentCulture), $"avg {avg.Active:0.#}"), row, 3);
            Put(Value($"{n.TokensPerSecond:0}", $"avg {avg.TokensPerSecond:0.#}"), row, 4);

            var requests = new StackPanel { Margin = Cell, VerticalAlignment = VerticalAlignment.Center };
            var bars = new RequestBars { Width = 180, Height = 28 };
            bars.Set(minutes[n.Key], scale);
            requests.Children.Add(bars);
            requests.Children.Add(new TextBlock
            {
                Text = $"{minutes[n.Key].Sum():N0} · {minutes[n.Key][^1]} this minute", Style = Res<Style>("Caption"),
            });
            Put(requests, row, 5);

            Put(Value(n.GpuTotalBytes is { } total ? $"{Format.Bytes(n.GpuUsedBytes ?? 0)} / {Format.Bytes(total)}" : "–",
                n.GpuName ?? ""), row, 6);
            Put(Value(n.Status is { } s ? s.Models.Count.ToString(CultureInfo.CurrentCulture) : "–",
                n.Status is { } st ? $"{st.Totals.Requests:N0} served" : ""), row, 7);

            var open = new Button { Content = "Monitor", Padding = new Thickness(10, 2, 10, 2), Margin = Cell, VerticalAlignment = VerticalAlignment.Center };
            var node = n;
            open.Click += (_, _) =>
            {
                if (node.Remote is { } r)
                {
                    _shell.OpenMonitor(r);
                }
                else
                {
                    _shell.OpenMonitor();
                }
            };
            Put(open, row, 8);

            if (row > 1)
            {
                var rule = new Border
                {
                    BorderBrush = Res<Brush>("CardStrokeColorDefaultBrush"), BorderThickness = new Thickness(0, 1, 0, 0),
                    VerticalAlignment = VerticalAlignment.Top, IsHitTestVisible = false,
                };
                Grid.SetColumnSpan(rule, Headers.Length);
                Put(rule, row, 0);
            }
            row++;
        }
    }

    private static readonly Thickness Cell = new(0, 6, 18, 6);

    private void Put(UIElement e, int row, int col)
    {
        Grid.SetRow(e, row);
        Grid.SetColumn(e, col);
        _table.Children.Add(e);
    }

    private StackPanel Value(string value, string sub)
    {
        var panel = new StackPanel { Margin = Cell, VerticalAlignment = VerticalAlignment.Center };
        panel.Children.Add(new TextBlock { Text = value, FontWeight = FontWeights.SemiBold });
        if (sub.Length > 0)
        {
            panel.Children.Add(new TextBlock { Text = sub, Style = Res<Style>("Caption") });
        }
        return panel;
    }

    private void Tile(string title, string value, string sub)
    {
        var panel = new StackPanel();
        panel.Children.Add(new TextBlock { Text = title, Style = Res<Style>("Caption") });
        panel.Children.Add(new TextBlock { Text = value, FontSize = 24, FontWeight = FontWeights.SemiBold, Margin = new Thickness(0, 2, 0, 2) });
        panel.Children.Add(new TextBlock { Text = sub, Style = Res<Style>("Caption"), TextWrapping = TextWrapping.Wrap });
        var last = _tiles.Children.Count == _tiles.Columns - 1;
        _tiles.Children.Add(new Border { Style = Res<Style>("Card"), Child = panel, Margin = new Thickness(0, 0, last ? 0 : 12, 0) });
    }
}
