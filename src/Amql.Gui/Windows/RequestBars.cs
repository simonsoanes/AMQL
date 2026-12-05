using System.Globalization;
using System.Windows;
using System.Windows.Media;

namespace Amql.Gui.Windows;

/// <summary>
/// Requests per minute as a small bar chart: one bar a minute, oldest on the left, a baseline, no axes. Rows that
/// should compare set the same <see cref="Scale"/>, so a taller bar means more requests on every row. The tooltip
/// gives the total and the peak.
/// </summary>
public sealed class RequestBars : FrameworkElement
{
    private long[] _perMinute = Array.Empty<long>();

    public RequestBars()
    {
        Width = 120;
        Height = 24;
        SnapsToDevicePixels = true;
    }

    /// <summary>The count a full-height bar stands for; 0 scales to this chart's own peak.</summary>
    public long Scale { get; set; }

    public Brush BarBrush { get; set; } = new SolidColorBrush(Color.FromRgb(0x3B, 0x82, 0xF6));

    public void Set(long[] perMinute, long scale = 0)
    {
        _perMinute = perMinute;
        Scale = scale;
        long total = perMinute.Sum();
        ToolTip = $"{total.ToString("N0", CultureInfo.CurrentCulture)} request{(total == 1 ? "" : "s")} in the last {perMinute.Length} minutes" +
                  (total > 0 ? $" (peak {perMinute.Max()}/min)" : "");
        InvalidateVisual();
    }

    protected override void OnRender(DrawingContext dc)
    {
        double w = ActualWidth, h = ActualHeight;
        dc.DrawRectangle(Brushes.Transparent, null, new Rect(0, 0, w, h));
        var baseline = new Pen(TryFindResource("CardStrokeColorDefaultBrush") as Brush ?? Brushes.LightGray, 1);
        dc.DrawLine(baseline, new Point(0, h - 0.5), new Point(w, h - 0.5));
        int n = _perMinute.Length;
        if (n == 0)
        {
            return;
        }
        long scale = Math.Max(1, Scale > 0 ? Scale : _perMinute.Max());
        double bar = w / n;
        for (int i = 0; i < n; i++)
        {
            if (_perMinute[i] <= 0)
            {
                continue;
            }
            double bh = Math.Max(1.5, Math.Min(1, (double)_perMinute[i] / scale) * (h - 2));
            dc.DrawRectangle(BarBrush, null, new Rect(i * bar + 0.25, h - 1 - bh, Math.Max(1, bar - 0.5), bh));
        }
    }
}

/// <summary>A short horizontal meter, 0–100: the track and a fill coloured by how full it is.</summary>
public sealed class UtilisationMeter : FrameworkElement
{
    private double? _value;

    public UtilisationMeter()
    {
        Width = 60;
        Height = 6;
    }

    public void Set(double? percent)
    {
        _value = percent;
        InvalidateVisual();
    }

    protected override void OnRender(DrawingContext dc)
    {
        double w = ActualWidth, h = ActualHeight;
        var track = TryFindResource("CardStrokeColorDefaultBrush") as Brush ?? Brushes.LightGray;
        dc.DrawRoundedRectangle(track, null, new Rect(0, 0, w, h), h / 2, h / 2);
        if (_value is not { } v)
        {
            return;
        }
        string key = v >= 85 ? "BadBrush" : v >= 50 ? "WarnBrush" : "GoodBrush";
        var fill = TryFindResource(key) as Brush ?? Brushes.SteelBlue;
        double fw = Math.Clamp(v / 100, 0, 1) * w;
        if (fw > 0.5)
        {
            dc.DrawRoundedRectangle(fill, null, new Rect(0, 0, Math.Max(h, fw), h), h / 2, h / 2);
        }
    }
}
