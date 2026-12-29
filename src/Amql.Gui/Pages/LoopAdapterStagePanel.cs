using System.Globalization;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using Amql.Gui.Pipeline;
using Amql.Gui.Services;
using Amql.Gui.Training;

namespace Amql.Gui.Pages;

/// <summary>
/// The settings of a pipeline "Train loop adapter" stage: the form of <c>amql-cli train-loop</c>
/// (docs/loop-adapter-training.md, "The command line"), the command line it becomes, and what is wrong with it. There is
/// no page of its own outside a pipeline. The runner starts it through <see cref="LoopAdapterSession"/>; a build whose
/// amql-cli lacks the command sets <see cref="LoopAdapterCommand.Available"/> false and a note here says so.
/// </summary>
public sealed class LoopAdapterStagePanel : UserControl
{
    private readonly StageBinding _stage;
    private bool _loading = true;

    private LoopAdapterSettings Form => _stage.Stage.LoopAdapter!.Form;

    private readonly TextBox _container = Box(420);
    private readonly TextBox _name = Box(220);
    private readonly TextBox _data = new() { MinWidth = 420, MinHeight = 54, AcceptsReturn = true, TextWrapping = TextWrapping.NoWrap, HorizontalAlignment = HorizontalAlignment.Left };
    private readonly TextBox _heldOut = Box(420);
    private readonly TextBox _heldOutRows = Box(100);
    private readonly TextBox _start = Box(100);
    private readonly TextBox _end = Box(100);
    private readonly TextBox _entryRank = Box(100);
    private readonly TextBox _mixerRank = Box(100);
    private readonly TextBox _mixers = Box(220);
    private readonly TextBox _slots = Box(100);
    private readonly TextBox _passes = Box(100);
    private readonly TextBox _steps = Box(100);
    private readonly TextBox _lr = Box(100);
    private readonly TextBox _warmup = Box(100);
    private readonly TextBox _minLr = Box(100);
    private readonly TextBox _seq = Box(100);
    private readonly TextBox _accumulate = Box(100);
    private readonly TextBox _kl = Box(100);
    private readonly TextBox _stop = Box(100);
    private readonly TextBox _topK = Box(100);
    private readonly TextBox _focal = Box(100);
    private readonly TextBox _stopTokens = Box(220);
    private readonly TextBox _evalEvery = Box(100);
    private readonly TextBox _abortStep = Box(100);
    private readonly TextBox _abortGain = Box(100);
    private readonly TextBox _out = Box(420);
    private readonly TextBox _seed = Box(100);
    private readonly TextBox _gpuMemory = Box(100);
    private readonly CheckBox _cpu = new() { Content = "Run on the CPU (small models and tests only)" };
    private readonly CheckBox _check = new()
    {
        Content = "Check the written adapter through the inference runtime (slow on a large model)",
        ToolTip = "--check: the held-out losses at 1, 2 and 3 passes again, from the adapter as written, beside the trainer's",
    };
    private readonly TextBox _command = new() { IsReadOnly = true, TextWrapping = TextWrapping.Wrap, FontFamily = new FontFamily("Consolas"), MinHeight = 44 };
    private readonly TextBlock _problems = new() { TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 8, 0, 0) };

    private static TextBox Box(double width) => new() { MinWidth = width, HorizontalAlignment = HorizontalAlignment.Left };

    public LoopAdapterStagePanel(StageBinding stage)
    {
        _stage = stage;
        _stage.Stage.EnsureSettings();
        var page = new StackPanel { Margin = new Thickness(28, 22, 28, 24), MaxWidth = 1040 };
        page.Children.Add(new TextBlock { Text = "Train a loop adapter", Style = Res<Style>("PageTitle") });
        page.Children.Add(new TextBlock
        {
            Style = Res<Style>("PageSubtitle"),
            Text = "Small bridges that let a range of a frozen model's layers run more than once, trained against the model's own one-pass " +
                   "answers. The adapter is written into the model's adapters folder and chosen per request; the model itself is not changed.",
        });

        var notYet = new Border { Style = Res<Style>("Card") };
        var notYetStack = new StackPanel();
        notYetStack.Children.Add(new TextBlock { Text = "Not available yet", Style = Res<Style>("SectionTitle") });
        notYetStack.Children.Add(new TextBlock { Text = LoopAdapterCommand.NotYet, TextWrapping = TextWrapping.Wrap, Foreground = Res<Brush>("WarnBrush") });
        notYet.Child = notYetStack;
#pragma warning disable CS0162 // Available is a constant until phase B
        if (!LoopAdapterCommand.Available)
        {
            page.Children.Add(notYet);
        }
#pragma warning restore CS0162

        page.Children.Add(Section("Model and data",
            Field("Model container", _container, "The container to train over; an earlier stage's model when the stage takes one"),
            Field("Adapter name", _name, "Letters, digits, '-', '_' and '.'; the adapter is chosen by this name per request"),
            Field("Training data", _data, "One file a line: .jsonl of {\"text\"} or {\"prompt\", \"completion\"} rows, or plain text"),
            Field("Held-out rows file", _heldOut, "Empty: the last rows of the training data are held out"),
            Field("Rows held out", _heldOutRows, "Empty for 64; used when no held-out file is given")));
        page.Children.Add(Section("Bridges",
            Field("First looped layer", _start, "Empty for 30% of the model's depth"),
            Field("End layer", _end, "One past the last looped layer; empty for 70% of the depth"),
            Field("Entry rank", _entryRank, "Empty for 128"),
            Field("Mixer rank", _mixerRank, "Empty for 128"),
            Field("Mixer layers", _mixers, "Comma-separated layers a mixer runs before, or 'none'; empty for the last layer of each quarter of the range"),
            Field("Gate slots", _slots, "Empty for 7"),
            Field("Pass counts", _passes, "Comma-separated pass counts drawn for each micro-batch; empty for 2,3")));
        page.Children.Add(Section("Training",
            Field("Steps", _steps, "Empty for 1000"),
            Field("Learning rate", _lr, "Empty for 1e-4"),
            Field("Warm-up steps", _warmup, "Empty for 15"),
            Field("Cosine floor", _minLr, "Fraction of the rate the schedule ends at; empty for 0.1"),
            Field("Tokens a micro-batch", _seq, "Empty for 2048"),
            Field("Accumulate", _accumulate, "Micro-batches a step; empty for 1"),
            Field("KL weight", _kl, "Empty for 0.2"),
            Field("Stop weight", _stop, "Empty for 0.15; 0 turns the stop loss off"),
            Field("Teacher top-k", _topK, "Empty for 128"),
            Field("Focal γ", _focal, "Empty for 0 (plain cross-entropy)"),
            Field("Stop tokens", _stopTokens, "Comma-separated token ids; empty for the model's end tokens"),
            Field("Seed", _seed, "Empty for 1")));
        page.Children.Add(Section("Held-out reports and the abort rule",
            Field("Report every", _evalEvery, "Steps between held-out losses at 1, 2 and 3 passes; empty for 25"),
            Field("Abort check at step", _abortStep, "Empty for 75; 0 turns the rule off"),
            Field("Abort below gain", _abortGain, "Nats a token the 2-pass loss must gain over 1 pass by then; empty for 0.01")));
        page.Children.Add(Section("Output and device",
            Field("Adapter folder", _out, "Empty for the container's adapters/loops/<name>"),
            Field("GPU memory (GB)", _gpuMemory, "Empty for amql-cli's default cap"),
            Field("", _cpu),
            Field("", _check)));

        var commandCard = new Border { Style = Res<Style>("Card") };
        var commandStack = new StackPanel();
        commandStack.Children.Add(new TextBlock { Text = "Command", Style = Res<Style>("SectionTitle") });
        commandStack.Children.Add(new TextBlock
        {
            Style = Res<Style>("Caption"), TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 0, 0, 6),
            Text = "What the stage runs when it starts; the run folder is a fresh one in the stage's folder each time.",
        });
        commandStack.Children.Add(_command);
        _problems.Foreground = Res<Brush>("WarnBrush");
        commandStack.Children.Add(_problems);
        commandCard.Child = commandStack;
        page.Children.Add(commandCard);

        var scroll = new ScrollViewer { VerticalScrollBarVisibility = ScrollBarVisibility.Auto, Content = page };
        WheelScrolling.Attach(scroll);
        Content = scroll;

        Load();
        _loading = false;
        foreach (var box in Boxes)
        {
            box.TextChanged += (_, _) => Commit();
        }
        _cpu.Checked += (_, _) => Commit();
        _cpu.Unchecked += (_, _) => Commit();
        _check.Checked += (_, _) => Commit();
        _check.Unchecked += (_, _) => Commit();
        Show(new List<string>());
    }

    private IEnumerable<TextBox> Boxes =>
    [
        _container, _name, _data, _heldOut, _heldOutRows, _start, _end, _entryRank, _mixerRank, _mixers, _slots, _passes, _steps, _lr,
        _warmup, _minLr, _seq, _accumulate, _kl, _stop, _topK, _focal, _stopTokens, _evalEvery, _abortStep, _abortGain, _out, _seed, _gpuMemory,
    ];

    private T Res<T>(string key) => (T)FindResource(key);

    private Border Section(string title, params FrameworkElement[] rows)
    {
        var stack = new StackPanel();
        stack.Children.Add(new TextBlock { Text = title, Style = Res<Style>("SectionTitle") });
        foreach (var row in rows)
        {
            stack.Children.Add(row);
        }
        return new Border { Style = Res<Style>("Card"), Child = stack };
    }

    private DockPanel Field(string label, FrameworkElement control, string? tip = null)
    {
        var row = new DockPanel { Margin = new Thickness(0, 2, 0, 2) };
        row.Children.Add(new TextBlock { Text = label, Style = Res<Style>("FieldLabel"), Width = 188, ToolTip = tip });
        control.ToolTip ??= tip;
        row.Children.Add(control);
        return row;
    }

    private static string Text(int? v) => v?.ToString(CultureInfo.InvariantCulture) ?? "";

    private static string Text(double? v) => v is { } d ? TrainingArguments.Number(d) : "";

    private void Load()
    {
        var f = Form;
        _container.Text = f.Container;
        _name.Text = f.Name;
        _data.Text = string.Join(Environment.NewLine, f.DataFiles);
        _heldOut.Text = f.HeldOut;
        _heldOutRows.Text = Text(f.HeldOutRows);
        _start.Text = Text(f.LoopStart);
        _end.Text = Text(f.LoopEnd);
        _entryRank.Text = Text(f.EntryRank);
        _mixerRank.Text = Text(f.MixerRank);
        _mixers.Text = f.Mixers;
        _slots.Text = Text(f.Slots);
        _passes.Text = f.Passes;
        _steps.Text = Text(f.Steps);
        _lr.Text = Text(f.LearningRate);
        _warmup.Text = Text(f.Warmup);
        _minLr.Text = Text(f.MinLearningRate);
        _seq.Text = Text(f.SequenceTokens);
        _accumulate.Text = Text(f.Accumulate);
        _kl.Text = Text(f.KlWeight);
        _stop.Text = Text(f.StopWeight);
        _topK.Text = Text(f.TopK);
        _focal.Text = Text(f.Focal);
        _stopTokens.Text = f.StopTokens;
        _evalEvery.Text = Text(f.EvalEvery);
        _abortStep.Text = Text(f.AbortStep);
        _abortGain.Text = Text(f.AbortGain);
        _out.Text = f.Out;
        _seed.Text = Text(f.Seed);
        _gpuMemory.Text = Text(f.GpuMemory);
        _cpu.IsChecked = f.Cpu;
        _check.IsChecked = f.Check;
    }

    /// <summary>Reads the boxes into the stage's form and saves the pipeline. A box that holds no number keeps the value
    /// before, and says so; an empty box is amql-cli's default.</summary>
    private void Commit()
    {
        if (_loading || _stage.Retired)
        {
            return;
        }
        var f = Form;
        var problems = new List<string>();
        int? Whole(TextBox box, string label, int? current)
        {
            string t = box.Text.Trim();
            if (t.Length == 0)
            {
                return null;
            }
            if (int.TryParse(t, NumberStyles.Integer, CultureInfo.InvariantCulture, out int n))
            {
                return n;
            }
            problems.Add($"{label}: '{t}' is not a whole number.");
            return current;
        }
        double? Real(TextBox box, string label, double? current)
        {
            string t = box.Text.Trim();
            if (t.Length == 0)
            {
                return null;
            }
            if (double.TryParse(t, NumberStyles.Float, CultureInfo.InvariantCulture, out double d) && double.IsFinite(d))
            {
                return d;
            }
            problems.Add($"{label}: '{t}' is not a number.");
            return current;
        }
        f.Container = _container.Text.Trim();
        f.Name = _name.Text.Trim();
        f.DataFiles = _data.Text.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).ToList();
        f.HeldOut = _heldOut.Text.Trim();
        f.HeldOutRows = Whole(_heldOutRows, "Rows held out", f.HeldOutRows);
        f.LoopStart = Whole(_start, "First looped layer", f.LoopStart);
        f.LoopEnd = Whole(_end, "End layer", f.LoopEnd);
        f.EntryRank = Whole(_entryRank, "Entry rank", f.EntryRank);
        f.MixerRank = Whole(_mixerRank, "Mixer rank", f.MixerRank);
        f.Mixers = _mixers.Text.Trim();
        f.Slots = Whole(_slots, "Gate slots", f.Slots);
        f.Passes = _passes.Text.Trim();
        f.Steps = Whole(_steps, "Steps", f.Steps);
        f.LearningRate = Real(_lr, "Learning rate", f.LearningRate);
        f.Warmup = Whole(_warmup, "Warm-up steps", f.Warmup);
        f.MinLearningRate = Real(_minLr, "Cosine floor", f.MinLearningRate);
        f.SequenceTokens = Whole(_seq, "Tokens a micro-batch", f.SequenceTokens);
        f.Accumulate = Whole(_accumulate, "Accumulate", f.Accumulate);
        f.KlWeight = Real(_kl, "KL weight", f.KlWeight);
        f.StopWeight = Real(_stop, "Stop weight", f.StopWeight);
        f.TopK = Whole(_topK, "Teacher top-k", f.TopK);
        f.Focal = Real(_focal, "Focal γ", f.Focal);
        f.StopTokens = _stopTokens.Text.Trim();
        f.EvalEvery = Whole(_evalEvery, "Report every", f.EvalEvery);
        f.AbortStep = Whole(_abortStep, "Abort check at step", f.AbortStep);
        f.AbortGain = Real(_abortGain, "Abort below gain", f.AbortGain);
        f.Out = _out.Text.Trim();
        f.Seed = Whole(_seed, "Seed", f.Seed);
        f.GpuMemory = Real(_gpuMemory, "GPU memory", f.GpuMemory);
        f.Cpu = _cpu.IsChecked == true;
        f.Check = _check.IsChecked == true;
        _stage.Save();
        Show(problems);
    }

    private void Show(List<string> problems)
    {
        _command.Text = LoopAdapterCommand.CommandLine(LoopAdapterCommand.Arguments(Form));
        problems.AddRange(LoopAdapterCommand.Problems(Form));
        _problems.Text = string.Join(Environment.NewLine, problems);
        _problems.Visibility = problems.Count > 0 ? Visibility.Visible : Visibility.Collapsed;
    }
}
