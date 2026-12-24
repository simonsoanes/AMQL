using System.Globalization;
using System.Windows;
using System.Windows.Input;
using System.Windows.Media;

namespace Amql.Gui.Windows;

/// <summary>
/// Training loss and held-out loss over steps, drawn the way <see cref="Sparkline"/>
/// draws its trend: recessive gridlines, 2px lines, a hover readout. Two series
/// on one axis: the training loss as a plain line, the held-out loss as a line
/// with a dot at each score (it is scored every so many steps, so its points are
/// few), in two colours that read on a light and on a dark background. The
/// vertical axis runs between the smallest and largest loss shown, not from zero:
/// what matters is how the loss moves.
/// </summary>
public sealed class LossChart : FrameworkElement
{
    /// <summary>The colour of the training-loss line (also for the legend beside the chart).</summary>
    public static readonly Brush TrainBrush = Frozen(Color.FromRgb(0x3B, 0x82, 0xF6));

    /// <summary>The colour of the held-out line and dots.</summary>
    public static readonly Brush EvalBrush = Frozen(Color.FromRgb(0xF5, 0x9E, 0x0B));

    private IReadOnlyList<(int Step, double Loss)> _train = Array.Empty<(int, double)>();
    private IReadOnlyList<(int Step, double Loss)> _eval = Array.Empty<(int, double)>();
    private int _totalSteps;
    private Point? _hover;

    /// <summary>Named series in place of the two (<see cref="ShowSeries"/>); null for the training and held-out pair.</summary>
    private IReadOnlyList<(string Name, Brush Brush, IReadOnlyList<(int Step, double Loss)> Points)>? _series;

    /// <summary>The colours of named series, in order: the first (the whole set) is the strongest.</summary>
    public static readonly IReadOnlyList<Brush> SeriesBrushes = new[]
    {
        Color.FromRgb(0x3B, 0x82, 0xF6), Color.FromRgb(0xF5, 0x9E, 0x0B), Color.FromRgb(0x10, 0xB9, 0x81), Color.FromRgb(0xEF, 0x44, 0x44),
        Color.FromRgb(0x8B, 0x5C, 0xF6), Color.FromRgb(0x06, 0xB6, 0xD4), Color.FromRgb(0xEC, 0x48, 0x99), Color.FromRgb(0x84, 0xCC, 0x16),
    }.Select(Frozen).ToList();

    /// <summary>The colour of the <paramref name="index"/>th named series (they repeat after eight).</summary>
    public static Brush SeriesBrush(int index) => SeriesBrushes[index % SeriesBrushes.Count];

    /// <summary>What the chart says while it has no points.</summary>
    public string EmptyText { get; set; } = "The loss appears here after the first step.";

    public LossChart()
    {
        MinHeight = 120;
        MouseMove += (_, e) => { _hover = e.GetPosition(this); InvalidateVisual(); };
        MouseLeave += (_, _) => { _hover = null; InvalidateVisual(); };
        Cursor = Cursors.Cross;
    }

    /// <summary>Shows the two series; the horizontal axis runs from step 0 to <paramref name="totalSteps"/>.</summary>
    public void Show(IReadOnlyList<(int Step, double Loss)> train, IReadOnlyList<(int Step, double Loss)> eval, int totalSteps)
    {
        _train = train.Where(p => double.IsFinite(p.Loss)).ToList();
        _eval = eval.Where(p => double.IsFinite(p.Loss)).ToList();
        _totalSteps = totalSteps;
        _series = null;
        InvalidateVisual();
    }

    /// <summary>
    /// Shows any number of named series on one axis, each a line with a dot at every point, in
    /// <see cref="SeriesBrush"/> order (corpus validation: the whole set, then each class). The hover readout names each.
    /// </summary>
    public void ShowSeries(IReadOnlyList<(string Name, IReadOnlyList<(int Step, double Loss)> Points)> series, int totalSteps)
    {
        _series = series.Select((s, i) => (s.Name, SeriesBrush(i),
            (IReadOnlyList<(int Step, double Loss)>)s.Points.Where(p => double.IsFinite(p.Loss)).ToList())).ToList();
        _train = Array.Empty<(int, double)>();
        _eval = Array.Empty<(int, double)>();
        _totalSteps = totalSteps;
        InvalidateVisual();
    }

    protected override void OnRender(DrawingContext dc)
    {
        double w = ActualWidth, h = ActualHeight;
        if (w < 40 || h < 40)
        {
            return;
        }
        // Hit target: the whole plot, so hovering anywhere reads the nearest step.
        dc.DrawRectangle(Brushes.Transparent, null, new Rect(0, 0, w, h));

        var ink = TryFindResource("TextFillColorSecondaryBrush") as Brush ?? Brushes.Gray;
        var strong = TryFindResource("TextFillColorPrimaryBrush") as Brush ?? Brushes.Black;
        var grid = new Pen(TryFindResource("CardStrokeColorDefaultBrush") as Brush ?? Brushes.LightGray, 1);
        double dpi = VisualTreeHelper.GetDpi(this).PixelsPerDip;
        const double top = 8, bottom = 18, left = 44, right = 8;
        double plotW = w - left - right, plotH = h - top - bottom;

        var all = _series is { } named ? named.SelectMany(s => s.Points).ToList() : _train.Concat(_eval).ToList();
        if (all.Count == 0)
        {
            dc.DrawLine(grid, new Point(left, top + plotH + 0.5), new Point(left + plotW, top + plotH + 0.5));
            var waiting = Text(EmptyText, 11.5, ink, dpi);
            dc.DrawText(waiting, new Point(left + (plotW - waiting.Width) / 2, top + plotH / 2 - 8));
            return;
        }

        double min = all.Min(p => p.Loss), max = all.Max(p => p.Loss);
        if (max - min < 1e-6)
        {
            min -= 0.5;
            max += 0.5;
        }
        double pad = (max - min) * 0.08;
        min -= pad;
        max += pad;
        int lastStep = Math.Max(Math.Max(_totalSteps, all.Max(p => p.Step)), 1);
        Point At((int Step, double Loss) p) => new(left + plotW * p.Step / lastStep, top + plotH * (1 - (p.Loss - min) / (max - min)));

        // Gridlines at the bottom, the middle and the top, each labelled with its loss.
        foreach (double f in new[] { 0.0, 0.5, 1.0 })
        {
            double y = Math.Round(top + plotH * (1 - f)) + 0.5;
            dc.DrawLine(grid, new Point(left, y), new Point(left + plotW, y));
            var label = Text((min + (max - min) * f).ToString("0.00", CultureInfo.CurrentCulture), 10.5, ink, dpi);
            dc.DrawText(label, new Point(left - label.Width - 6, y - label.Height / 2));
        }
        dc.DrawText(Text("step 0", 10.5, ink, dpi), new Point(left, top + plotH + 3));
        var end = Text(lastStep.ToString("N0", CultureInfo.CurrentCulture), 10.5, ink, dpi);
        dc.DrawText(end, new Point(left + plotW - end.Width, top + plotH + 3));

        if (_series is { } lines)
        {
            // The first (the whole set) is drawn last, on top.
            for (int i = lines.Count - 1; i >= 0; i--)
            {
                DrawSeries(dc, lines[i].Points, At, lines[i].Brush, dots: true);
            }
        }
        else
        {
            DrawSeries(dc, _train, At, TrainBrush, dots: _train.Count == 1);
            DrawSeries(dc, _eval, At, EvalBrush, dots: true);
        }

        if (_hover is { } mouse && mouse.X >= left - 4 && mouse.X <= left + plotW + 4)
        {
            var near = all.MinBy(p => Math.Abs(At(p).X - mouse.X));
            double x = At(near).X;
            dc.DrawLine(new Pen(ink, 1) { DashStyle = DashStyles.Dot }, new Point(x, top), new Point(x, top + plotH));
            var surface = TryFindResource("CardBackgroundFillColorDefaultBrush") as Brush ?? Brushes.White;
            string text = $"step {near.Step:N0}";
            if (_series is { } hovered)
            {
                // At most six named in the readout, so it stays one line.
                foreach (var (name, brush, points) in hovered.Take(6))
                {
                    var at = points.Where(p => p.Step == near.Step).ToList();
                    if (at.Count > 0 && at[^1] is var hit)
                    {
                        dc.DrawEllipse(surface, new Pen(brush, 2), At(hit), 4, 4);
                        text += $" · {name} {hit.Loss.ToString("0.000", CultureInfo.CurrentCulture)}";
                    }
                }
            }
            if (Nearest(_train, near.Step) is { } t)
            {
                dc.DrawEllipse(surface, new Pen(TrainBrush, 2), At(t), 4, 4);
                text += $" · training {t.Loss.ToString("0.000", CultureInfo.CurrentCulture)}";
            }
            if (Nearest(_eval, near.Step) is { } e)
            {
                dc.DrawEllipse(surface, new Pen(EvalBrush, 2), At(e), 4, 4);
                text += $" · held-out {e.Loss.ToString("0.000", CultureInfo.CurrentCulture)}" + (e.Step != near.Step ? $" (step {e.Step:N0})" : "");
            }
            var label = Text(text, 11, strong, dpi);
            double lx = Math.Clamp(x + 8, left, Math.Max(left, w - label.Width - 8));
            var bg = TryFindResource("SolidBackgroundFillColorBaseBrush") as Brush ?? Brushes.White;
            dc.DrawRoundedRectangle(bg, grid, new Rect(lx - 4, top, label.Width + 8, label.Height + 2), 3, 3);
            dc.DrawText(label, new Point(lx, top + 1));
        }
    }

    private static void DrawSeries(DrawingContext dc, IReadOnlyList<(int Step, double Loss)> points, Func<(int, double), Point> at, Brush brush, bool dots)
    {
        if (points.Count == 0)
        {
            return;
        }
        if (points.Count > 1)
        {
            var line = new StreamGeometry();
            using (var g = line.Open())
            {
                g.BeginFigure(at(points[0]), false, false);
                g.PolyLineTo(points.Skip(1).Select(p => at(p)).ToList(), true, true);
            }
            dc.DrawGeometry(null, new Pen(brush, 2) { LineJoin = PenLineJoin.Round }, line);
        }
        if (dots)
        {
            foreach (var p in points)
            {
                dc.DrawEllipse(brush, null, at(p), 3.5, 3.5);
            }
        }
    }

    /// <summary>The point at <paramref name="step"/>, or the last one before it.</summary>
    private static (int Step, double Loss)? Nearest(IReadOnlyList<(int Step, double Loss)> points, int step)
    {
        (int Step, double Loss)? found = null;
        foreach (var p in points)
        {
            if (p.Step > step)
            {
                break;
            }
            found = p;
        }
        return found;
    }

    private static Brush Frozen(Color color)
    {
        var brush = new SolidColorBrush(color);
        brush.Freeze();
        return brush;
    }

    private static FormattedText Text(string s, double size, Brush brush, double dpi) =>
        new(s, CultureInfo.CurrentCulture, FlowDirection.LeftToRight, new Typeface("Segoe UI"), size, brush, dpi);
}
