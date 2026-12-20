using System.Globalization;
using System.Windows;
using System.Windows.Input;
using System.Windows.Media;
using Amql.Gui.Tokenizing;

namespace Amql.Gui.Windows;

/// <summary>
/// A tokenizer's curve over its vocabulary size, drawn the way <see cref="LossChart"/> draws
/// a run: recessive gridlines, 2px lines, a hover readout of the point under the pointer.
/// Three series, each named in the legend beside the chart in the colour it is drawn in:
/// bytes per token (left axis), compute per byte relative to the bytes-only tokenizer
/// (right axis, its minimum marked with a dot), and the embedding's share of the model (a
/// faint area along the bottom, 0 to 100% of the height). Vertical markers show the three
/// bounds of the sweet spot (least compute, the rarest learnable token, the embedding-share
/// limit), the best size so far, the target, and a size chosen to roll back to. The
/// horizontal axis is logarithmic once the sizes span more than a factor of eight. A click
/// picks the nearest point (<see cref="PointClicked"/>), for Roll back to….
/// </summary>
public sealed class TokenizerChart : FrameworkElement
{
    public static readonly Brush BytesBrush = Frozen(Color.FromRgb(0x3B, 0x82, 0xF6));
    public static readonly Brush CostBrush = Frozen(Color.FromRgb(0xF5, 0x9E, 0x0B));
    public static readonly Brush ShareBrush = Frozen(Color.FromRgb(0x8B, 0x5C, 0xF6));
    public static readonly Brush BestBrush = Frozen(Color.FromRgb(0x22, 0xC5, 0x5E));
    public static readonly Brush RollbackBrush = Frozen(Color.FromRgb(0xEF, 0x44, 0x44));

    private IReadOnlyList<TokenizerPoint> _points = Array.Empty<TokenizerPoint>();
    private Marks _marks = new();
    private Point? _hover;
    private string _empty = "The curve appears here: press Estimate, or start a run.";

    /// <summary>What the vertical markers stand at (null leaves one out).</summary>
    public sealed record Marks
    {
        public int? CostMinimum { get; init; }
        public int? SupportBound { get; init; }
        public int? ShareBound { get; init; }
        public int? Best { get; init; }
        public int? Target { get; init; }
        public int? Rollback { get; init; }
    }

    /// <summary>A point was clicked: its vocabulary size.</summary>
    public event Action<int>? PointClicked;

    public TokenizerChart()
    {
        MinHeight = 160;
        MouseMove += (_, e) => { _hover = e.GetPosition(this); InvalidateVisual(); };
        MouseLeave += (_, _) => { _hover = null; InvalidateVisual(); };
        MouseLeftButtonUp += (_, e) =>
        {
            if (Nearest(e.GetPosition(this).X) is { } p)
            {
                PointClicked?.Invoke(p.Vocab);
            }
        };
        Cursor = Cursors.Cross;
    }

    public void Show(IReadOnlyList<TokenizerPoint> points, Marks marks, string? emptyText = null)
    {
        _points = points.Where(p => p.Vocab > 0).ToList();
        _marks = marks;
        if (emptyText is not null)
        {
            _empty = emptyText;
        }
        InvalidateVisual();
    }

    private const double Top = 16, Bottom = 18, Left = 44, Right = 44;

    private (double Min, double Max, bool Log) XRange()
    {
        double min = _points.Min(p => p.Vocab), max = _points.Max(p => p.Vocab);
        foreach (var v in new[] { _marks.Target, _marks.Best, _marks.Rollback })
        {
            if (v is > 0 and var x)
            {
                min = Math.Min(min, x);
                max = Math.Max(max, x);
            }
        }
        if (max <= min)
        {
            max = min + 1;
        }
        return (min, max, max / Math.Max(1, min) > 8);
    }

    private double X(double vocab, double w)
    {
        var (min, max, log) = XRange();
        double plotW = w - Left - Right;
        double f = log ? (Math.Log(vocab) - Math.Log(min)) / (Math.Log(max) - Math.Log(min)) : (vocab - min) / (max - min);
        return Left + plotW * Math.Clamp(f, 0, 1);
    }

    private TokenizerPoint? Nearest(double x)
    {
        if (_points.Count == 0 || ActualWidth < 40)
        {
            return null;
        }
        double w = ActualWidth;
        return _points.MinBy(p => Math.Abs(X(p.Vocab, w) - x));
    }

    private static double? CostOf(TokenizerPoint p, double? firstCost) =>
        p.CostRelative ?? (p.Cost is { } c && firstCost is > 0 and var f ? c / f : null);

    protected override void OnRender(DrawingContext dc)
    {
        double w = ActualWidth, h = ActualHeight;
        if (w < 60 || h < 60)
        {
            return;
        }
        dc.DrawRectangle(Brushes.Transparent, null, new Rect(0, 0, w, h));
        var ink = TryFindResource("TextFillColorSecondaryBrush") as Brush ?? Brushes.Gray;
        var strong = TryFindResource("TextFillColorPrimaryBrush") as Brush ?? Brushes.Black;
        var grid = new Pen(TryFindResource("CardStrokeColorDefaultBrush") as Brush ?? Brushes.LightGray, 1);
        double dpi = VisualTreeHelper.GetDpi(this).PixelsPerDip;
        double plotW = w - Left - Right, plotH = h - Top - Bottom;

        if (_points.Count == 0)
        {
            dc.DrawLine(grid, new Point(Left, Top + plotH + 0.5), new Point(Left + plotW, Top + plotH + 0.5));
            var waiting = Text(_empty, 11.5, ink, dpi);
            dc.DrawText(waiting, new Point(Left + Math.Max(0, (plotW - waiting.Width) / 2), Top + plotH / 2 - 8));
            return;
        }

        double? firstCost = _points.FirstOrDefault(p => p.Cost is > 0)?.Cost;
        var bytes = _points.Where(p => p.BytesPerToken is { } b && double.IsFinite(b)).Select(p => (p.Vocab, V: p.BytesPerToken!.Value)).ToList();
        var cost = _points.Select(p => (p.Vocab, V: CostOf(p, firstCost))).Where(p => p.V is { } v && double.IsFinite(v)).Select(p => (p.Vocab, V: p.V!.Value)).ToList();
        var share = _points.Where(p => p.EmbeddingShare is { } s && double.IsFinite(s)).Select(p => (p.Vocab, V: p.EmbeddingShare!.Value)).ToList();

        (double Lo, double Hi) Range(List<(int Vocab, double V)> s, bool fromZero)
        {
            if (s.Count == 0) return (0, 1);
            double lo = fromZero ? 0 : s.Min(p => p.V), hi = s.Max(p => p.V);
            if (hi - lo < 1e-9) { lo -= 0.5; hi += 0.5; }
            double pad = (hi - lo) * 0.08;
            return (fromZero ? lo : lo - pad, hi + pad);
        }
        var bRange = Range(bytes, fromZero: true);
        var cRange = Range(cost, fromZero: false);
        double Y(double v, (double Lo, double Hi) r) => Top + plotH * (1 - (v - r.Lo) / (r.Hi - r.Lo));

        // Gridlines with the bytes-per-token values on the left and the compute on the right.
        foreach (double f in new[] { 0.0, 0.5, 1.0 })
        {
            double y = Math.Round(Top + plotH * (1 - f)) + 0.5;
            dc.DrawLine(grid, new Point(Left, y), new Point(Left + plotW, y));
            if (bytes.Count > 0)
            {
                var label = Text((bRange.Lo + (bRange.Hi - bRange.Lo) * f).ToString("0.0#", CultureInfo.CurrentCulture), 10.5, BytesBrush, dpi);
                dc.DrawText(label, new Point(Left - label.Width - 6, y - label.Height / 2));
            }
            if (cost.Count > 0)
            {
                var label = Text((cRange.Lo + (cRange.Hi - cRange.Lo) * f).ToString("0.00", CultureInfo.CurrentCulture) + "×", 10.5, CostBrush, dpi);
                dc.DrawText(label, new Point(Left + plotW + 6, y - label.Height / 2));
            }
        }
        var (xmin, xmax, log) = XRange();
        dc.DrawText(Text(xmin.ToString("N0", CultureInfo.CurrentCulture), 10.5, ink, dpi), new Point(Left, Top + plotH + 3));
        var xEnd = Text(xmax.ToString("N0", CultureInfo.CurrentCulture) + " tokens" + (log ? " (log scale)" : ""), 10.5, ink, dpi);
        dc.DrawText(xEnd, new Point(Left + plotW - xEnd.Width, Top + plotH + 3));

        // The embedding share: a faint area from the bottom, 0 to 100% of the height.
        if (share.Count > 1)
        {
            var area = new StreamGeometry();
            using (var g = area.Open())
            {
                g.BeginFigure(new Point(X(share[0].Vocab, w), Top + plotH), true, true);
                g.PolyLineTo(share.Select(p => new Point(X(p.Vocab, w), Top + plotH * (1 - Math.Clamp(p.V, 0, 1))))
                    .Append(new Point(X(share[^1].Vocab, w), Top + plotH)).ToList(), true, true);
            }
            var fill = ShareBrush.Clone();
            fill.Opacity = 0.14;
            dc.DrawGeometry(fill, new Pen(ShareBrush, 1), area);
        }

        Line(dc, bytes.Select(p => new Point(X(p.Vocab, w), Y(p.V, bRange))).ToList(), BytesBrush);
        Line(dc, cost.Select(p => new Point(X(p.Vocab, w), Y(p.V, cRange))).ToList(), CostBrush);

        // Markers.
        void Mark(int? vocab, Brush brush, string label, DashStyle dash, int row)
        {
            if (vocab is not { } v)
            {
                return;
            }
            double x = Math.Round(X(v, w)) + 0.5;
            dc.DrawLine(new Pen(brush, 1.5) { DashStyle = dash }, new Point(x, Top), new Point(x, Top + plotH));
            var t = Text(label, 10, brush, dpi);
            double lx = Math.Clamp(x + 3, Left, Math.Max(Left, Left + plotW - t.Width));
            dc.DrawText(t, new Point(lx, Top - 14 + row * 11));
        }
        Mark(_marks.ShareBound, ShareBrush, "share limit", DashStyles.Dash, 0);
        Mark(_marks.SupportBound, ink, "support", DashStyles.Dash, 0);
        Mark(_marks.Target, strong, "target", DashStyles.Dot, 1);
        Mark(_marks.Best, BestBrush, "best", DashStyles.Solid, 1);
        Mark(_marks.Rollback, RollbackBrush, "roll back to", DashStyles.Solid, 0);
        if (_marks.CostMinimum is { } minAt && cost.FirstOrDefault(p => p.Vocab == minAt) is { Vocab: > 0 } min)
        {
            var at = new Point(X(min.Vocab, w), Y(min.V, cRange));
            dc.DrawEllipse(CostBrush, new Pen(TryFindResource("CardBackgroundFillColorDefaultBrush") as Brush ?? Brushes.White, 1.5), at, 5, 5);
            var t = Text("least compute", 10, CostBrush, dpi);
            dc.DrawText(t, new Point(Math.Clamp(at.X - t.Width / 2, Left, Left + plotW - t.Width), Math.Min(at.Y + 7, Top + plotH - t.Height)));
        }

        if (_hover is { } mouse && mouse.X >= Left - 4 && mouse.X <= Left + plotW + 4 && Nearest(mouse.X) is { } near)
        {
            double x = X(near.Vocab, w);
            dc.DrawLine(new Pen(ink, 1) { DashStyle = DashStyles.Dot }, new Point(x, Top), new Point(x, Top + plotH));
            var surface = TryFindResource("CardBackgroundFillColorDefaultBrush") as Brush ?? Brushes.White;
            string text = $"{near.Vocab:N0} tokens";
            if (near.BytesPerToken is { } b)
            {
                dc.DrawEllipse(surface, new Pen(BytesBrush, 2), new Point(x, Y(b, bRange)), 4, 4);
                text += $" · {b:0.00} bytes a token";
            }
            if (CostOf(near, firstCost) is { } c)
            {
                dc.DrawEllipse(surface, new Pen(CostBrush, 2), new Point(x, Y(c, cRange)), 4, 4);
                text += $" · compute {c:0.000}×";
            }
            if (near.EmbeddingShare is { } s) text += $" · embedding {s * 100:0.#}%";
            if (near.Params is { } p) text += $" · {TokenizerFormat.Count(p)} params";
            text += " · click to roll back here";
            var label = Text(text, 11, strong, dpi);
            double lx = Math.Clamp(x + 8, Left, Math.Max(Left, w - label.Width - 8));
            var bg = TryFindResource("SolidBackgroundFillColorBaseBrush") as Brush ?? Brushes.White;
            dc.DrawRoundedRectangle(bg, grid, new Rect(lx - 4, Top + plotH - label.Height - 4, label.Width + 8, label.Height + 2), 3, 3);
            dc.DrawText(label, new Point(lx, Top + plotH - label.Height - 3));
        }
    }

    private static void Line(DrawingContext dc, List<Point> points, Brush brush)
    {
        if (points.Count == 1)
        {
            dc.DrawEllipse(brush, null, points[0], 3, 3);
        }
        if (points.Count < 2)
        {
            return;
        }
        var line = new StreamGeometry();
        using (var g = line.Open())
        {
            g.BeginFigure(points[0], false, false);
            g.PolyLineTo(points.Skip(1).ToList(), true, true);
        }
        dc.DrawGeometry(null, new Pen(brush, 2) { LineJoin = PenLineJoin.Round }, line);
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
