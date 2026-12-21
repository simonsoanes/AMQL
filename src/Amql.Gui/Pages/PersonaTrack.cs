using System.Globalization;
using System.Windows;
using System.Windows.Input;
using System.Windows.Media;
using Amql.Gui.Persona;
using Amql.Persona;

namespace Amql.Gui.Pages;

/// <summary>
/// One trait's slider on the Persona page (docs/persona-vectors.md, section 5): the track on the page's common scale,
/// the hatched stretch no thumb can enter, the band between the lower and upper boundary, the hollow base tick, the
/// target thumb, the "now" dot and whisker (plain inside the band, amber in its outer half, red outside), a diamond for
/// a second position, the poles when a profile places them, and a run's trail. Drags report the value under the mouse;
/// the page puts it through the editor (which applies the rules) and sets the result back, so a thumb never shows a
/// value the validator would refuse. Read-only tracks (Measured, Compare, the Train page's bars) have no thumbs.
/// </summary>
public sealed class PersonaTrack : FrameworkElement
{
    private enum Thumb
    {
        None,
        Target,
        Low,
        High,
    }

    private const double Pad = 10;
    private Thumb _dragging;

    public PersonaTrack()
    {
        Height = 30;
        MinWidth = 160;
        Focusable = true;
        Cursor = Cursors.Arrow;
    }

    public TraitSpec? Trait { get; private set; }

    public TraitLimits? Limits { get; private set; }

    public TrackMarks Marks { get; private set; } = new();

    public TrackScale Scale { get; private set; } = TrackScale.Default;

    /// <summary>No thumbs: a measured or compared position only.</summary>
    public bool ReadOnly { get; set; }

    /// <summary>Compare: the second position is drawn filled and an arrow from the first, solid when the difference is shown.</summary>
    public bool CompareArrow { get; set; }

    public bool DifferenceShown { get; set; }

    /// <summary>The target dragged to a value (the page clamps it through the editor).</summary>
    public event Action<double>? TargetDragged;

    /// <summary>A boundary dragged to a value, or off the end of the track (null: open, where the rules allow).</summary>
    public event Action<double?>? LowDragged;

    public event Action<double?>? HighDragged;

    /// <summary>The mouse let go after a drag (the page records the change then, never while dragging).</summary>
    public event Action? DragEnded;

    public void Show(TraitSpec? trait, TraitLimits? limits, TrackMarks marks, TrackScale scale)
    {
        Trait = trait;
        Limits = limits;
        Marks = marks;
        Scale = scale;
        ToolTip = limits?.Hatched.Count > 0 ? limits.HatchReason : null;
        InvalidateVisual();
    }

    private double X(double v) => Pad + Scale.Fraction(v) * Math.Max(1, ActualWidth - 2 * Pad);

    private double V(double x) => Scale.Value((x - Pad) / Math.Max(1, ActualWidth - 2 * Pad));

    private static Brush Themed(string key, Color fallback) =>
        Application.Current?.TryFindResource(key) as Brush ?? new SolidColorBrush(fallback);

    protected override void OnRender(DrawingContext dc)
    {
        double w = ActualWidth, h = ActualHeight, mid = Math.Round(h / 2) + 0.5;
        var text = Themed("TextFillColorPrimaryBrush", Colors.Black);
        var faint = Themed("TextFillColorTertiaryBrush", Color.FromRgb(0x99, 0x99, 0x99));
        var accent = Themed("AccentFillColorDefaultBrush", Color.FromRgb(0x3B, 0x82, 0xF6));
        var good = Themed("GoodBrush", Color.FromRgb(0x2E, 0x9E, 0x5B));
        var warn = Themed("WarnBrush", Color.FromRgb(0xD9, 0x91, 0x2B));
        var bad = Themed("BadBrush", Color.FromRgb(0xD6, 0x45, 0x45));
        dc.DrawRectangle(Brushes.Transparent, null, new Rect(0, 0, w, h));     // the whole strip takes the mouse

        // The track, lighter beyond the poles where a profile places them.
        var trackPen = new Pen(faint, 2);
        dc.DrawLine(trackPen, new Point(Pad, mid), new Point(w - Pad, mid));
        if (Marks.AbsentPole is { } absent)
        {
            dc.DrawLine(new Pen(text, 1), new Point(X(absent), mid - 7), new Point(X(absent), mid + 7));
        }
        if (Marks.PresentPole is { } present)
        {
            dc.DrawLine(new Pen(text, 1), new Point(X(present), mid - 7), new Point(X(present), mid + 7));
        }

        // The hatched stretch no thumb can enter.
        if (Limits is not null)
        {
            var hatch = new DrawingBrush(new GeometryDrawing(null, new Pen(bad, 1), Geometry.Parse("M0,6 L6,0")))
            {
                TileMode = TileMode.Tile, Viewport = new Rect(0, 0, 6, 6), ViewportUnits = BrushMappingMode.Absolute, Opacity = 0.7,
            };
            foreach (var s in Limits.Hatched)
            {
                double x0 = X(Math.Max(s.From, Scale.Min)), x1 = X(Math.Min(s.To, Scale.Max));
                if (x1 > x0)
                {
                    dc.DrawRectangle(hatch, null, new Rect(x0, mid - 8, x1 - x0, 16));
                }
            }
        }

        // A run's trail: the lowest and highest values reached.
        if (Marks.TrailLow is { } tl && Marks.TrailHigh is { } th)
        {
            dc.DrawRectangle(faint, null, new Rect(X(tl), mid + 5, Math.Max(1, X(th) - X(tl)), 2));
        }

        // The band.
        if (Trait is { } t)
        {
            double x0 = t.Accept.Min is { } lo ? X(lo) : Pad, x1 = t.Accept.Max is { } hi ? X(hi) : w - Pad;
            var bandFill = accent.Clone();
            bandFill.Opacity = 0.28;
            dc.DrawRectangle(bandFill, null, new Rect(x0, mid - 4, Math.Max(1, x1 - x0), 8));
            if (!ReadOnly)
            {
                var boundaryPen = new Pen(accent, 3);
                if (t.Accept.Min is { } l)
                {
                    dc.DrawLine(boundaryPen, new Point(X(l), mid - 9), new Point(X(l), mid + 9));
                }
                if (t.Accept.Max is { } u)
                {
                    dc.DrawLine(boundaryPen, new Point(X(u), mid - 9), new Point(X(u), mid + 9));
                }
            }
        }

        // The base: a hollow tick.
        if (Marks.Base is { } b)
        {
            dc.DrawRectangle(null, new Pen(text, 1.5), new Rect(X(b) - 2.5, mid - 8, 5, 16));
        }

        // A second position: hollow (Compare's A) or the steered diamond.
        if (Marks.Other is { } o)
        {
            double x = X(o);
            var diamond = Geometry.Parse(string.Create(CultureInfo.InvariantCulture, $"M{x},{mid - 6} L{x + 6},{mid} L{x},{mid + 6} L{x - 6},{mid} Z"));
            dc.DrawGeometry(CompareArrow ? null : Themed("SystemFillColorAttentionBrush", Colors.MediumPurple), new Pen(text, 1.2), diamond);
            if (CompareArrow && Marks.Now is { } n && Math.Abs(X(n) - x) > 8)
            {
                var pen = new Pen(text, 1.2) { DashStyle = DifferenceShown ? DashStyles.Solid : DashStyles.Dash };
                double dir = Math.Sign(X(n) - x);
                dc.DrawLine(pen, new Point(x + dir * 7, mid - 11), new Point(X(n) - dir * 7, mid - 11));
                dc.DrawLine(pen, new Point(X(n) - dir * 7, mid - 11), new Point(X(n) - dir * 11, mid - 14));
                dc.DrawLine(pen, new Point(X(n) - dir * 7, mid - 11), new Point(X(n) - dir * 11, mid - 8));
            }
        }

        // Now: a filled dot with its whisker, coloured by where it stands against the band.
        if (Marks.Now is { } now)
        {
            var standing = Trait is null ? BandStanding.Unknown : PersonaText.Standing(Trait, now);
            var fill = standing switch { BandStanding.Outside => bad, BandStanding.OuterHalf => warn, BandStanding.Inside => good, _ => text };
            if (Marks.NowLow is { } nl && Marks.NowHigh is { } nh)
            {
                var whisker = new Pen(fill, 1.5);
                dc.DrawLine(whisker, new Point(X(nl), mid), new Point(X(nh), mid));
                dc.DrawLine(whisker, new Point(X(nl), mid - 4), new Point(X(nl), mid + 4));
                dc.DrawLine(whisker, new Point(X(nh), mid - 4), new Point(X(nh), mid + 4));
            }
            dc.DrawEllipse(fill, null, new Point(X(now), mid), 5, 5);
        }

        // The target thumb.
        if (Trait is { } trait && !ReadOnly)
        {
            var fill = Limits?.Held == true ? faint : accent;
            dc.DrawEllipse(fill, new Pen(Themed("SolidBackgroundFillColorBaseBrush", Colors.White), 2), new Point(X(trait.Target), mid), 8, 8);
        }
    }

    private Thumb Hit(Point p)
    {
        if (ReadOnly || Trait is not { } t)
        {
            return Thumb.None;
        }
        double best = 10;
        var hit = Thumb.None;
        void Try(Thumb thumb, double? v)
        {
            if (v is { } x && Math.Abs(X(x) - p.X) < best)
            {
                best = Math.Abs(X(x) - p.X);
                hit = thumb;
            }
        }
        Try(Thumb.Low, t.Accept.Min);
        Try(Thumb.High, t.Accept.Max);
        if (Limits?.Held != true)
        {
            // The target wins a tie: it is the thumb a person reaches for.
            double d = Math.Abs(X(t.Target) - p.X);
            if (d < 10 && d <= best + 2)
            {
                hit = Thumb.Target;
            }
        }
        return hit;
    }

    protected override void OnMouseLeftButtonDown(MouseButtonEventArgs e)
    {
        base.OnMouseLeftButtonDown(e);
        _dragging = Hit(e.GetPosition(this));
        if (_dragging != Thumb.None)
        {
            Focus();
            CaptureMouse();
            e.Handled = true;
        }
    }

    protected override void OnMouseMove(MouseEventArgs e)
    {
        base.OnMouseMove(e);
        var p = e.GetPosition(this);
        if (_dragging == Thumb.None)
        {
            Cursor = Hit(p) == Thumb.None ? Cursors.Arrow : Cursors.SizeWE;
            return;
        }
        // Off the end of the track: an open side (the editor keeps it closed where the rules say so).
        bool offLeft = p.X < Pad - 6, offRight = p.X > ActualWidth - Pad + 6;
        double v = V(p.X);
        switch (_dragging)
        {
            case Thumb.Target:
                TargetDragged?.Invoke(v);
                break;
            case Thumb.Low:
                LowDragged?.Invoke(offLeft ? null : v);
                break;
            case Thumb.High:
                HighDragged?.Invoke(offRight ? null : v);
                break;
        }
    }

    protected override void OnMouseLeftButtonUp(MouseButtonEventArgs e)
    {
        base.OnMouseLeftButtonUp(e);
        if (_dragging != Thumb.None)
        {
            _dragging = Thumb.None;
            ReleaseMouseCapture();
            DragEnded?.Invoke();
            e.Handled = true;
        }
    }

    protected override void OnKeyDown(KeyEventArgs e)
    {
        base.OnKeyDown(e);
        if (ReadOnly || Trait is not { } t)
        {
            return;
        }
        // Left and Right move the target by 0.05, as the text UI does.
        double step = Keyboard.Modifiers.HasFlag(ModifierKeys.Shift) ? 0.01 : 0.05;
        if (e.Key is Key.Left or Key.Right)
        {
            TargetDragged?.Invoke(t.Target + (e.Key == Key.Right ? step : -step));
            DragEnded?.Invoke();
            e.Handled = true;
        }
    }
}
