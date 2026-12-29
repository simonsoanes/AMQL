using System.Globalization;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Shapes;
using Amql.Gui.Pipeline;
using Amql.Gui.Services;
using Microsoft.Win32;
using Path = System.IO.Path;

namespace Amql.Gui.Pages;

/// <summary>
/// The training pipeline: a model's stages from data to the trained model as a row of blocks (Stage 1, Stage 2, … each
/// with its icon, name, state and a tick once done), created, saved, opened again and run here, a stage at a time or
/// all of them in turn. A block opens the stage: its page (Tokenizer, Classify, Validate or Train), bound to the stage's
/// own settings, and its results. The pages on their own still work as before; a stage's runs are theirs too.
/// </summary>
public sealed class PipelinePage : UserControl
{
    // The board's look: white cards on alternating pale columns, joined by arrows; purple and navy icons.
    private static readonly Color Purple = Color.FromRgb(0x6C, 0x4B, 0xF0);
    private static readonly SolidColorBrush PurpleBrush = Frozen(new SolidColorBrush(Purple));
    private static readonly SolidColorBrush ColumnBrush = Frozen(new SolidColorBrush(Color.FromArgb(0x1C, 0x6C, 0x4B, 0xF0)));
    private static readonly SolidColorBrush IconBackBrush = Frozen(new SolidColorBrush(Color.FromArgb(0x26, 0x6C, 0x4B, 0xF0)));

    private readonly MainWindow _main;
    private readonly ContentControl _body = new() { Focusable = false };
    private readonly Dictionary<string, (FrameworkElement Page, string Inputs, StageBinding Binding)> _stagePages = new(StringComparer.Ordinal);

    /// <summary>Lets go of a stage's kept page (all of them for null): it writes nothing into the stage after.</summary>
    private void RetirePages(string? stageId = null)
    {
        foreach (var (id, kept) in _stagePages.ToList())
        {
            if (stageId is null || id == stageId)
            {
                kept.Binding.Retired = true;
                _stagePages.Remove(id);
            }
        }
    }
    private PipelineStage? _openStage;
    private bool _resultsTab;
    private bool _building;

    private static PipelineRunner Runner => PipelineRunner.Instance;

    public PipelinePage(MainWindow main)
    {
        _main = main;
        Content = _body;
        Runner.Changed += OnRunnerChanged;
        RemoteServers.Changed += () => Render();
        if (Runner.Pipeline is null && AppSettings.Current.Pipeline.Open is { } open && PipelineStore.IsPipeline(open))
        {
            try
            {
                Runner.Open(open);
            }
            catch (Exception e) when (e is IOException or InvalidDataException or UnauthorizedAccessException)
            {
                // the pipeline left open cannot be read now: the page offers the others
            }
        }
        Render();
    }

    /// <summary>The folder pipelines are kept in: the one chosen, else pipelines/ beside the training runs' folder.</summary>
    public static string PipelinesFolder =>
        AppSettings.Current.Pipeline.Folder is { Length: > 0 } chosen ? chosen
        : Path.Combine(ToolLocator.RepoRoot ?? ToolLocator.Workspace, "pipelines");

    private static SolidColorBrush Frozen(SolidColorBrush brush)
    {
        brush.Freeze();
        return brush;
    }

    private T Res<T>(string key) => (T)FindResource(key);

    private void OnRunnerChanged()
    {
        if (_openStage is not null && Runner.Pipeline?.Stages.Contains(_openStage) != true)
        {
            _openStage = null;
        }
        if (_openStage is null)
        {
            Render();
        }
        else
        {
            RenderStageHeader();
        }
    }

    private void Render()
    {
        if (_building)
        {
            return;
        }
        _building = true;
        try
        {
            if (Runner.Pipeline is null)
            {
                RetirePages();
                _openStage = null;
                _body.Content = Scroll(Empty());
            }
            else if (_openStage is null)
            {
                _body.Content = Scroll(Board(Runner.Pipeline));
            }
            else
            {
                _body.Content = StageView(Runner.Pipeline, _openStage);
            }
        }
        finally
        {
            _building = false;
        }
    }

    private static ScrollViewer Scroll(FrameworkElement content)
    {
        var scroll = new ScrollViewer { VerticalScrollBarVisibility = ScrollBarVisibility.Auto, Content = content };
        WheelScrolling.Attach(scroll);
        return scroll;
    }

    private TextBlock Caption(string text, double top = 0) =>
        new() { Text = text, Style = Res<Style>("Caption"), TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, top, 0, 0) };

    private static Button Button(string text, string? tip, Action click, string? glyph = null, bool accent = false)
    {
        var button = new Button { Padding = new Thickness(12, 6, 12, 6), Margin = new Thickness(0, 0, 8, 0), ToolTip = tip };
        if (glyph is null)
        {
            button.Content = text;
        }
        else
        {
            var row = new StackPanel { Orientation = Orientation.Horizontal };
            row.Children.Add(new TextBlock { Text = glyph, FontFamily = new FontFamily("Segoe Fluent Icons, Segoe MDL2 Assets"), VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(0, 0, 8, 0) });
            row.Children.Add(new TextBlock { Text = text, VerticalAlignment = VerticalAlignment.Center });
            button.Content = row;
        }
        if (accent)
        {
            button.SetResourceReference(StyleProperty, "AccentButtonStyle");
        }
        button.Click += (_, _) => click();
        return button;
    }

    private void Tell(string message, MessageBoxImage image = MessageBoxImage.Information) =>
        MessageBox.Show(Window.GetWindow(this), message, "Training pipeline", MessageBoxButton.OK, image);

    // ── no pipeline open ────────────────────────────────────────────────────

    private FrameworkElement Empty()
    {
        var page = new StackPanel { Margin = new Thickness(28, 22, 28, 24), MaxWidth = 1100 };
        page.Children.Add(new TextBlock { Text = "Training pipeline", Style = Res<Style>("PageTitle") });
        page.Children.Add(new TextBlock
        {
            Style = Res<Style>("PageSubtitle"),
            Text = "A model's way from a corpus to a trained model, stage by stage: a tokenizer, the corpus classified and cleaned, scored, " +
                   "pre-trained, fine-tuned and validated. Each stage keeps the settings of its page and the runs it made; run them one at a " +
                   "time or all in turn, and carry on where it stopped after a pause or a restart.",
        });
        var card = new Border { Style = Res<Style>("Card") };
        var stack = new StackPanel();
        stack.Children.Add(new TextBlock { Text = "Start a pipeline", Style = Res<Style>("SectionTitle") });
        var buttons = new WrapPanel { Margin = new Thickness(0, 4, 0, 0) };
        buttons.Children.Add(Button("New pipeline", "The usual stages, each linked to the one it follows; change any of them", () => NewPipeline(template: true), "\uE710", accent: true));
        buttons.Children.Add(Button("Empty pipeline", "No stages: add the ones you want", () => NewPipeline(template: false)));
        buttons.Children.Add(Button("Open…", "Open a pipeline's folder", OpenPipeline, "\uE8E5"));
        buttons.Children.Add(Button("Change folder…", "Where new pipelines are kept and listed from", ChangeFolder));
        stack.Children.Add(buttons);
        stack.Children.Add(Caption($"Pipelines are kept in {PipelinesFolder}: one folder each, with pipeline.json and every stage's runs.", 8));
        card.Child = stack;
        page.Children.Add(card);

        var known = PipelineStore.List(PipelinesFolder);
        foreach (var recent in AppSettings.Current.Pipeline.Recent.Where(PipelineStore.IsPipeline))
        {
            if (!known.Any(k => PipelinePlan.SameFolder(k.Folder, recent)))
            {
                try
                {
                    known.Add(PipelineStore.Load(recent));
                }
                catch (Exception e) when (e is IOException or InvalidDataException or UnauthorizedAccessException)
                {
                }
            }
        }
        if (known.Count > 0)
        {
            var list = new Border { Style = Res<Style>("Card") };
            var rows = new StackPanel();
            rows.Children.Add(new TextBlock { Text = "Pipelines", Style = Res<Style>("SectionTitle") });
            foreach (var doc in known.OrderByDescending(d => d.Updated))
            {
                var row = new DockPanel { Margin = new Thickness(0, 4, 0, 4) };
                var open = Button("Open", doc.Folder, () => Open(doc.Folder));
                DockPanel.SetDock(open, Dock.Right);
                row.Children.Add(open);
                var text = new StackPanel();
                text.Children.Add(new TextBlock { Text = doc.Name.Length > 0 ? doc.Name : Path.GetFileName(doc.Folder), FontWeight = FontWeights.SemiBold });
                int done = doc.Stages.Count(s => s.Enabled && s.Completed), on = doc.Stages.Count(s => s.Enabled);
                text.Children.Add(Caption($"{done} of {on} stages completed · changed {doc.Updated.ToString("g", CultureInfo.CurrentCulture)} · {doc.Folder}"));
                row.Children.Add(text);
                rows.Children.Add(row);
            }
            list.Child = rows;
            page.Children.Add(list);
        }
        return page;
    }

    private void NewPipeline(bool template)
    {
        string name = "Pipeline " + DateTime.Now.ToString("yyyy-MM-dd HHmm", CultureInfo.InvariantCulture);
        var doc = template ? PipelineDocument.Template(name) : new PipelineDocument { Name = name };
        try
        {
            Directory.CreateDirectory(PipelinesFolder);
            doc.Folder = PipelineStore.NewFolder(PipelinesFolder, name);
            RetirePages();
            _openStage = null;
            Runner.Show(doc);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            Tell($"The pipeline could not be made in {PipelinesFolder}: {e.Message}", MessageBoxImage.Warning);
        }
    }

    private void OpenPipeline()
    {
        var dlg = new OpenFolderDialog { Title = "A pipeline's folder (it holds pipeline.json)", InitialDirectory = Directory.Exists(PipelinesFolder) ? PipelinesFolder : null };
        if (dlg.ShowDialog(Window.GetWindow(this)) == true)
        {
            Open(dlg.FolderName);
        }
    }

    private void Open(string folder)
    {
        if (Runner.Running is not null && Runner.Pipeline is { } current && !PipelinePlan.SameFolder(current.Folder, folder))
        {
            var answer = MessageBox.Show(Window.GetWindow(this),
                $"{Runner.Running.Title} of {current.Name} is running. Open another pipeline anyway?{Environment.NewLine}{Environment.NewLine}" +
                "Its run carries on, and the pipeline takes its state again when you open it; Run all does not start its next stage meanwhile.",
                "Training pipeline", MessageBoxButton.YesNo, MessageBoxImage.Question, MessageBoxResult.No);
            if (answer != MessageBoxResult.Yes)
            {
                return;
            }
        }
        try
        {
            RetirePages();
            _openStage = null;
            Runner.Open(folder);
        }
        catch (Exception e) when (e is IOException or InvalidDataException or UnauthorizedAccessException)
        {
            Tell($"{folder} cannot be opened as a pipeline: {e.Message}", MessageBoxImage.Warning);
        }
    }

    private void ChangeFolder()
    {
        var dlg = new OpenFolderDialog { Title = "The folder pipelines are kept in" };
        if (dlg.ShowDialog(Window.GetWindow(this)) == true)
        {
            AppSettings.Current.Pipeline.Folder = dlg.FolderName;
            AppSettings.Current.Save();
            Render();
        }
    }

    private void CopyPipeline(PipelineDocument doc)
    {
        string name = doc.Name + " (copy)";
        try
        {
            var copy = PipelineStore.CopyWithoutRuns(doc, name, PipelineStore.NewFolder(Path.GetDirectoryName(doc.Folder) ?? PipelinesFolder, name));
            PipelineStore.Save(copy);
            Open(copy.Folder);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            Tell("The copy could not be made: " + e.Message, MessageBoxImage.Warning);
        }
    }

    // ── the board ───────────────────────────────────────────────────────────

    private FrameworkElement Board(PipelineDocument doc)
    {
        var page = new StackPanel { Margin = new Thickness(28, 22, 28, 24) };
        var head = new DockPanel { Margin = new Thickness(0, 0, 0, 12) };
        var tools = new StackPanel { Orientation = Orientation.Horizontal, VerticalAlignment = VerticalAlignment.Top };
        tools.Children.Add(Button("New", "Close this pipeline and start another", () => { Runner.Close(); }, "\uE710"));
        tools.Children.Add(Button("Open…", "Open another pipeline's folder", OpenPipeline, "\uE8E5"));
        tools.Children.Add(Button("Copy", "A new pipeline with these stages and settings, and no runs", () => CopyPipeline(doc), "\uE8C8"));
        tools.Children.Add(Button("Folder", doc.Folder, () => OpenInShell(doc.Folder), "\uE838"));
        DockPanel.SetDock(tools, Dock.Right);
        head.Children.Add(tools);
        var titles = new StackPanel();
        titles.Children.Add(new TextBlock { Text = "Training pipeline", Style = Res<Style>("PageTitle") });
        var name = new TextBox { Text = doc.Name, FontSize = 16, MinWidth = 320, HorizontalAlignment = HorizontalAlignment.Left, ToolTip = "The pipeline's name" };
        name.LostFocus += (_, _) =>
        {
            if (name.Text.Trim() != doc.Name && name.Text.Trim().Length > 0)
            {
                doc.Name = name.Text.Trim();
                Runner.Save();
            }
        };
        titles.Children.Add(name);
        titles.Children.Add(Caption(doc.Folder, 4));
        head.Children.Add(titles);
        page.Children.Add(head);

        page.Children.Add(RunCard(doc));
        page.Children.Add(StagesBoard(doc));
        page.Children.Add(Caption("Click a stage to open its page with the stage's own settings; a completed stage opens on its results. " +
                                  "A stage takes its model and data from the stages it names, as it starts. Runs go in the pipeline's folder, " +
                                  "and the stage's page lists them as its own runs.", 4));
        return page;
    }

    /// <summary>Where it is orchestrated from, Run all, Continue and Pause, and what the runner last said.</summary>
    private FrameworkElement RunCard(PipelineDocument doc)
    {
        var card = new Border { Style = Res<Style>("Card") };
        var stack = new StackPanel();
        var row = new WrapPanel();
        var running = Runner.Running;
        var next = PipelinePlan.Next(doc);
        bool studio = Runner.StudioOrchestrates;
        bool handed = doc.ServerPipeline is not null;
        if (doc.RunAll)
        {
            row.Children.Add(Button("Stop run all", "The stage running carries on; nothing starts after it", () => Runner.StopRunAll(), "\uE71A"));
        }
        else
        {
            row.Children.Add(Button("Run all", "Run each stage that is on, in turn, from the first one not completed", () => _ = RunAllAsync(), "\uE768", accent: true));
        }
        if (handed)
        {
            row.Children.Add(Button("Stop on the server", "Stop the run going on the pipeline's server, without saving it, and start no more stages there", () => _ = StopServerAsync(),
                "\uE71A"));
        }
        if (next is not null && running is null && !handed)
        {
            row.Children.Add(Button($"Continue: {next.Title}", next.Status == PipelineStageStatus.Paused ? "Continue the stage from where it stopped" : "Run this stage only",
                () => _ = ContinueAsync(next), "\uE893"));
        }
        if (running is not null)
        {
            row.Children.Add(Button($"Pause {running.Title}", "Pause the stage running (a validation is stopped and keeps the rows it scored)", () =>
            {
                if (Runner.Pause() is { } problem)
                {
                    Tell(problem);
                }
            }, "\uE769"));
        }
        row.Children.Add(Button("Refresh", "Read every stage's runs again", Runner.Refresh, "\uE72C"));
        stack.Children.Add(row);

        var orchestrate = new DockPanel { Margin = new Thickness(0, 10, 0, 0) };
        orchestrate.Children.Add(new TextBlock { Text = "Orchestrated from", Style = Res<Style>("FieldLabel") });
        var box = new ComboBox { MinWidth = 260, HorizontalAlignment = HorizontalAlignment.Left };
        foreach (var (id, label) in OrchestratorChoices(doc.Orchestrator))
        {
            box.Items.Add(new ComboBoxItem { Content = label, Tag = id });
        }
        box.SelectedItem = box.Items.Cast<ComboBoxItem>().FirstOrDefault(i => (string)i.Tag == doc.Orchestrator) ?? box.Items[0];
        box.SelectionChanged += (_, _) =>
        {
            if (box.SelectedItem is ComboBoxItem { Tag: string id } && id != doc.Orchestrator)
            {
                ChangeOrchestrator(doc, id);
            }
        };
        orchestrate.Children.Add(box);
        stack.Children.Add(orchestrate);
        stack.Children.Add(Caption(OrchestratorHelp(doc), 4));

        int done = doc.Stages.Count(s => s.Enabled && s.Completed), on = doc.Stages.Count(s => s.Enabled);
        string state = running is not null ? $"{running.Title} is running."
            : next is null ? (on == 0 ? "No stage is on: add stages, or switch one on." : "Every stage that is on has completed.")
            : $"Next: {next.Title} ({PipelineText.Status(next.Status).ToLowerInvariant()}).";
        stack.Children.Add(new TextBlock
        {
            Text = $"{done} of {on} stages completed. {state}" + (doc.RunAll ? " Run all is on." : ""),
            Margin = new Thickness(0, 10, 0, 0), FontWeight = FontWeights.SemiBold, TextWrapping = TextWrapping.Wrap,
        });
        if (Runner.ServerState is { Length: > 0 } there)
        {
            stack.Children.Add(new TextBlock { Text = there, TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 6, 0, 0) });
        }
        if (Runner.Message is { Length: > 0 } message)
        {
            stack.Children.Add(new TextBlock { Text = message, Foreground = Res<Brush>("WarnBrush"), TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 6, 0, 0) });
        }
        card.Child = stack;
        return card;
    }

    private static IEnumerable<(string Id, string Label)> OrchestratorChoices(string current)
    {
        yield return (PipelineOrchestrators.Studio, "AMQL Studio (this window)");
        yield return (PipelineOrchestrators.LocalServer, "This computer's server");
        foreach (var server in RemoteServers.All)
        {
            yield return (PipelineOrchestrators.Remote(server.Settings.Id), server.Label);
        }
        if (PipelineOrchestrators.RemoteId(current) is { } id && RemoteServers.Find(id) is null)
        {
            yield return (current, "A remote server no longer in the list");
        }
    }

    private static string OrchestratorHelp(PipelineDocument doc) =>
        PipelineOrchestrators.IsServer(doc.Orchestrator)
            ? $"Training stages that run on a remote server are handed to {PipelineText.Orchestrator(doc.Orchestrator, id => RemoteServers.Find(id)?.Label)} " +
              "together (their data is sent first): it starts each when the one before it completes, and puts its result into the store, with Studio closed. " +
              "Drafter stages are handed over too: that server trains, measures and (when the stage asks) promotes them. " +
              "The other stages (tokenizer, classify, validate, and training on this computer) run from Studio while it is open."
            : "Studio starts each stage when the one before it completes, while it is open; opened again, it follows a stage left running and carries on. " +
              "Each training stage runs where its page's Run on says: this computer or a remote server.";

    private void ChangeOrchestrator(PipelineDocument doc, string id)
    {
        if (Runner.Running is not null || doc.ServerPipeline is not null)
        {
            Tell("A stage is running: change where the pipeline is orchestrated from once it has finished or is paused.");
            Render();
            return;
        }
        doc.Orchestrator = id;
        doc.RunAll = false;
        Runner.Save();
        Render();
    }

    private async Task StopServerAsync()
    {
        if (MessageBox.Show(Window.GetWindow(this)!, "Stop the run going on the pipeline's server? It is stopped without saving, and no more stages start there.",
                "Stop the pipeline", MessageBoxButton.OKCancel, MessageBoxImage.Warning) != MessageBoxResult.OK)
        {
            return;
        }
        if (await Runner.StopServerAsync() is { } problem)
        {
            Tell(problem);
        }
        Render();
    }

    private async Task RunAllAsync()
    {
        await Runner.RunAllAsync();
        Render();
    }

    private async Task ContinueAsync(PipelineStage stage)
    {
        await Runner.ContinueAsync(stage);
        Render();
    }

    /// <summary>The blocks: one column a stage, its "Stage N" over a card, columns alternately tinted, arrows between.</summary>
    private FrameworkElement StagesBoard(PipelineDocument doc)
    {
        var wrap = new WrapPanel { Margin = new Thickness(0, 4, 0, 8) };
        for (int i = 0; i < doc.Stages.Count; i++)
        {
            var stage = doc.Stages[i];
            var column = new Border
            {
                Background = i % 2 == 0 ? ColumnBrush : Brushes.Transparent,
                CornerRadius = new CornerRadius(14),
                Padding = new Thickness(12, 10, 12, 14),
                Margin = new Thickness(0, 0, 0, 12),
            };
            var cell = new StackPanel();
            cell.Children.Add(new TextBlock
            {
                Text = $"Stage {i + 1}", FontWeight = FontWeights.SemiBold, Foreground = PurpleBrush, HorizontalAlignment = HorizontalAlignment.Center,
                Margin = new Thickness(0, 0, 0, 8),
            });
            cell.Children.Add(StageCard(doc, stage));
            column.Child = cell;
            var holder = new StackPanel { Orientation = Orientation.Horizontal };
            holder.Children.Add(column);
            if (i < doc.Stages.Count - 1)
            {
                holder.Children.Add(Arrow());
            }
            wrap.Children.Add(holder);
        }
        wrap.Children.Add(AddStageCard(doc));
        return wrap;
    }

    private static FrameworkElement Arrow()
    {
        var canvas = new Canvas { Width = 34, Height = 20, VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(2, 30, 2, 0) };
        canvas.Children.Add(new Line { X1 = 2, Y1 = 10, X2 = 28, Y2 = 10, Stroke = PurpleBrush, StrokeThickness = 2.5, StrokeEndLineCap = PenLineCap.Round, StrokeStartLineCap = PenLineCap.Round });
        canvas.Children.Add(new Polyline
        {
            Points = new PointCollection { new(21, 3), new(29, 10), new(21, 17) },
            Stroke = PurpleBrush, StrokeThickness = 2.5, StrokeLineJoin = PenLineJoin.Round, StrokeStartLineCap = PenLineCap.Round, StrokeEndLineCap = PenLineCap.Round,
        });
        return canvas;
    }

    private static string Glyph(PipelineStageKind kind) => kind switch
    {
        PipelineStageKind.Tokenizer => "\uE8D2",
        PipelineStageKind.Classify => "\uE71C",
        PipelineStageKind.Validate => "\uE9D9",
        PipelineStageKind.Drafter => "\uE945",
        PipelineStageKind.LoopAdapter => "\uE8EE",
        _ => "\uE7BE",
    };

    /// <summary>The stage's icon: a navy line glyph in a pale purple disc, a purple ring round it.</summary>
    private FrameworkElement StageIcon(PipelineStageKind kind)
    {
        var grid = new Grid { Width = 58, Height = 58, HorizontalAlignment = HorizontalAlignment.Center };
        grid.Children.Add(new Ellipse { Fill = IconBackBrush });
        grid.Children.Add(new Ellipse { Stroke = PurpleBrush, StrokeThickness = 1.5, Margin = new Thickness(3) });
        var glyph = new TextBlock
        {
            Text = Glyph(kind), FontFamily = Res<FontFamily>("IconFont"), FontSize = 24,
            HorizontalAlignment = HorizontalAlignment.Center, VerticalAlignment = VerticalAlignment.Center,
        };
        glyph.SetResourceReference(TextBlock.ForegroundProperty, "TextFillColorPrimaryBrush");
        grid.Children.Add(glyph);
        return grid;
    }

    private Brush StatusBrush(PipelineStageStatus status) => status switch
    {
        PipelineStageStatus.Completed => Res<Brush>("GoodBrush"),
        PipelineStageStatus.Running => PurpleBrush,
        PipelineStageStatus.Paused => Res<Brush>("WarnBrush"),
        PipelineStageStatus.Failed => Res<Brush>("BadBrush"),
        _ => Res<Brush>("IdleBrush"),
    };

    private FrameworkElement StageCard(PipelineDocument doc, PipelineStage stage)
    {
        var card = new Border
        {
            Width = 196, MinHeight = 210, CornerRadius = new CornerRadius(12), BorderThickness = new Thickness(1),
            Padding = new Thickness(14, 12, 14, 12), Cursor = Cursors.Hand, Opacity = stage.Enabled ? 1 : 0.55,
            ToolTip = stage.Enabled ? $"Open {stage.Title}" : $"{stage.Title} is off: Run all passes it by",
        };
        card.SetResourceReference(Border.BackgroundProperty, "CardBackgroundFillColorDefaultBrush");
        card.SetResourceReference(Border.BorderBrushProperty, "CardStrokeColorDefaultBrush");
        if (stage.Status == PipelineStageStatus.Running)
        {
            card.BorderBrush = PurpleBrush;
            card.BorderThickness = new Thickness(2);
        }
        var grid = new Grid();
        var stack = new StackPanel();
        stack.Children.Add(StageIcon(stage.Kind));
        stack.Children.Add(new Rectangle { Height = 1, Fill = IconBackBrush, Margin = new Thickness(6, 12, 6, 10) });
        stack.Children.Add(new TextBlock { Text = stage.Title, FontSize = 15, FontWeight = FontWeights.SemiBold, TextAlignment = TextAlignment.Center, TextWrapping = TextWrapping.Wrap });
        stack.Children.Add(new TextBlock { Text = PipelineText.KindTitle(stage.Kind) + " · " + stage.RunsOn(id => RemoteServers.Find(id)?.Label), Style = Res<Style>("Caption"), TextAlignment = TextAlignment.Center, Margin = new Thickness(0, 2, 0, 8) });
        var pill = new Border { CornerRadius = new CornerRadius(10), Padding = new Thickness(10, 2, 10, 2), HorizontalAlignment = HorizontalAlignment.Center, Background = StatusBrush(stage.Status) };
        pill.Child = new TextBlock { Text = stage.Enabled ? PipelineText.Status(stage.Status) : "Off", Foreground = Brushes.White, FontSize = 12, FontWeight = FontWeights.SemiBold };
        stack.Children.Add(pill);
        if (stage.Latest is { } run)
        {
            if (run.Stats.FirstOrDefault(s => s.Name is "Loss" or "Tokens" or "Rows read") is { } key)
            {
                stack.Children.Add(new TextBlock { Text = $"{key.Name} {key.Value}", Style = Res<Style>("Caption"), TextAlignment = TextAlignment.Center, Margin = new Thickness(0, 6, 0, 0) });
            }
            if (stage.Status == PipelineStageStatus.Running && run.Stats.FirstOrDefault(s => s.Name == "Steps") is { } steps)
            {
                stack.Children.Add(new TextBlock { Text = "Step " + steps.Value, Style = Res<Style>("Caption"), TextAlignment = TextAlignment.Center });
            }
            if (stage.Kind == PipelineStageKind.Drafter && run.Stats.FirstOrDefault(s => s.Name == "Tokens") is { } tokens)
            {
                stack.Children.Add(new TextBlock { Text = "Tokens " + tokens.Value, Style = Res<Style>("Caption"), TextAlignment = TextAlignment.Center, TextWrapping = TextWrapping.Wrap });
            }
            if (stage.Kind == PipelineStageKind.Drafter && stage.Completed && !run.Summary.StartsWith("Promoted", StringComparison.Ordinal))
            {
                // Not promoted: where the drafter is, and that putting it into service is a step of its own.
                stack.Children.Add(new TextBlock
                {
                    Text = $"Not promoted: it stays in .drafter-runs/{PipelineReadings.DrafterRunName(run)} on {run.Server ?? "its server"}. Promoting it is a separate step on the Drafter page.",
                    Style = Res<Style>("Caption"), TextAlignment = TextAlignment.Center, TextWrapping = TextWrapping.Wrap, FontSize = 11, Margin = new Thickness(0, 6, 0, 0),
                });
            }
        }
        var links = new List<string>();
        if (doc.Find(stage.ModelFrom) is { } m)
        {
            links.Add("model from " + m.Title);
        }
        if (doc.Find(stage.DataFrom) is { } d)
        {
            links.Add("data from " + d.Title);
        }
        if (links.Count > 0)
        {
            stack.Children.Add(new TextBlock { Text = string.Join(" · ", links), Style = Res<Style>("Caption"), TextAlignment = TextAlignment.Center, Margin = new Thickness(0, 6, 0, 0), FontSize = 11 });
        }
        grid.Children.Add(stack);
        if (stage.Completed)
        {
            grid.Children.Add(Tick());
        }
        card.Child = grid;
        // A button drawn as the card alone: it opens with a click, Enter or Space, and reads as one to screen readers.
        var open = new Button
        {
            Content = card, Template = CardTemplate, Cursor = Cursors.Hand, ToolTip = card.ToolTip, Focusable = true,
            HorizontalAlignment = HorizontalAlignment.Center, VerticalAlignment = VerticalAlignment.Top,
        };
        card.ToolTip = null;
        System.Windows.Automation.AutomationProperties.SetName(open,
            $"{stage.Title}, {PipelineText.KindTitle(stage.Kind)}, {(stage.Enabled ? PipelineText.Status(stage.Status) : "Off")}");
        open.Click += (_, _) => OpenStage(stage, results: stage.Completed);
        return open;
    }

    /// <summary>A button's template that draws only its content, with a focus ring when it has keyboard focus.</summary>
    private static readonly ControlTemplate CardTemplate = MakeCardTemplate();

    private static ControlTemplate MakeCardTemplate()
    {
        var ring = new FrameworkElementFactory(typeof(Border), "Ring");
        ring.SetValue(Border.CornerRadiusProperty, new CornerRadius(14));
        ring.SetValue(Border.BorderThicknessProperty, new Thickness(2));
        ring.SetValue(Border.BorderBrushProperty, Brushes.Transparent);
        ring.SetValue(Border.PaddingProperty, new Thickness(1));
        ring.AppendChild(new FrameworkElementFactory(typeof(ContentPresenter)));
        var template = new ControlTemplate(typeof(Button)) { VisualTree = ring };
        var focused = new Trigger { Property = UIElement.IsKeyboardFocusedProperty, Value = true };
        focused.Setters.Add(new Setter(Border.BorderBrushProperty, PurpleBrush, "Ring"));
        template.Triggers.Add(focused);
        return template;
    }

    /// <summary>The completed tick: a green disc with a check, in the card's corner.</summary>
    private FrameworkElement Tick()
    {
        var tick = new Grid { Width = 26, Height = 26, HorizontalAlignment = HorizontalAlignment.Right, VerticalAlignment = VerticalAlignment.Top, Margin = new Thickness(0, -4, -6, 0), ToolTip = "Completed: click to see its results" };
        tick.Children.Add(new Ellipse { Fill = Res<Brush>("GoodBrush") });
        tick.Children.Add(new TextBlock { Text = "\uE73E", FontFamily = Res<FontFamily>("IconFont"), Foreground = Brushes.White, FontSize = 13, HorizontalAlignment = HorizontalAlignment.Center, VerticalAlignment = VerticalAlignment.Center });
        return tick;
    }

    private FrameworkElement AddStageCard(PipelineDocument doc)
    {
        var button = new Button
        {
            Width = 150, Height = 120, Margin = new Thickness(14, 34, 0, 12), VerticalAlignment = VerticalAlignment.Top,
            ToolTip = "Add a stage at the end",
        };
        var stack = new StackPanel { HorizontalAlignment = HorizontalAlignment.Center };
        stack.Children.Add(new TextBlock { Text = "\uE710", FontFamily = Res<FontFamily>("IconFont"), FontSize = 22, Foreground = PurpleBrush, HorizontalAlignment = HorizontalAlignment.Center });
        stack.Children.Add(new TextBlock { Text = "Add a stage", Margin = new Thickness(0, 8, 0, 0), HorizontalAlignment = HorizontalAlignment.Center });
        button.Content = stack;
        button.Click += (_, _) =>
        {
            var menu = new ContextMenu { PlacementTarget = button, Placement = PlacementMode.Bottom };
            foreach (var kind in Enum.GetValues<PipelineStageKind>())
            {
                var item = new MenuItem { Header = PipelineText.KindTitle(kind) + " stage" };
                item.Click += (_, _) =>
                {
                    var stage = doc.Add(kind);
                    // A new stage takes the model and data of the latest stages that leave them.
                    if (PipelinePlan.TakesModel(kind) && PipelinePlan.ModelSources(doc, stage).LastOrDefault() is { } model)
                    {
                        stage.ModelFrom = model.Id;
                    }
                    if (PipelinePlan.TakesData(kind) && PipelinePlan.DataSources(doc, stage).LastOrDefault() is { } data)
                    {
                        stage.DataFrom = data.Id;
                    }
                    Runner.Save();
                    OpenStage(stage, results: false);
                };
                menu.Items.Add(item);
            }
            menu.IsOpen = true;
        };
        return button;
    }

    // ── one stage ───────────────────────────────────────────────────────────

    private readonly StackPanel _stageHeader = new();
    private readonly ContentControl _stageContent = new() { Focusable = false };

    /// <summary>Opens a stage: its page with the stage's settings, or (a completed one) its results.</summary>
    public void OpenStage(PipelineStage stage, bool results)
    {
        _openStage = stage;
        _resultsTab = results;
        Render();
    }

    private void BackToBoard()
    {
        _openStage = null;
        Runner.Save();
        Render();
    }

    private FrameworkElement StageView(PipelineDocument doc, PipelineStage stage)
    {
        // The header and content are kept across renders: take them out of the last view before placing them again.
        if (_stageHeader.Parent is Border oldHeader)
        {
            oldHeader.Child = null;
        }
        if (_stageContent.Parent is Panel oldDock)
        {
            oldDock.Children.Remove(_stageContent);
        }
        var dock = new DockPanel();
        var header = new Border { Padding = new Thickness(28, 16, 28, 10), BorderThickness = new Thickness(0, 0, 0, 1) };
        header.SetResourceReference(Border.BorderBrushProperty, "CardStrokeColorDefaultBrush");
        header.SetResourceReference(Border.BackgroundProperty, "LayerFillColorDefaultBrush");
        header.Child = _stageHeader;
        DockPanel.SetDock(header, Dock.Top);
        dock.Children.Add(header);
        dock.Children.Add(_stageContent);
        RenderStageHeader();
        ShowStageContent();
        return dock;
    }

    /// <summary>The bar over a stage: back, its place and state, what it runs on and takes, and its buttons.</summary>
    private void RenderStageHeader()
    {
        if (_openStage is not { } stage || Runner.Pipeline is not { } doc)
        {
            return;
        }
        _stageHeader.Children.Clear();
        int index = doc.Stages.IndexOf(stage);
        var top = new DockPanel();
        var back = Button("All stages", "Back to the pipeline's stages", BackToBoard, "\uE72B");
        top.Children.Add(back);
        var buttons = new StackPanel { Orientation = Orientation.Horizontal };
        DockPanel.SetDock(buttons, Dock.Right);
        var running = Runner.Running;
        if (running == stage)
        {
            buttons.Children.Add(Button("Pause", "Pause this stage's run", () =>
            {
                if (Runner.Pause() is { } p)
                {
                    Tell(p);
                }
            }, "\uE769"));
        }
        else if (running is null)
        {
            if (stage.Status == PipelineStageStatus.Paused)
            {
                buttons.Children.Add(Button("Continue", "Continue from where it stopped", () => _ = StageAction(() => Runner.ContinueAsync(stage)), "\uE768", accent: true));
            }
            buttons.Children.Add(Button(stage.Runs.Count == 0 ? "Run this stage" : "Run again",
                "A new run of this stage with the settings below (what earlier stages left goes in first)",
                () => _ = StageAction(() => Runner.StartAsync(stage)), "\uE768", accent: stage.Status != PipelineStageStatus.Paused));
        }
        buttons.Children.Add(Button("", "Earlier stage", () => Step(-1), "\uE76B"));
        buttons.Children.Add(Button("", "Later stage", () => Step(+1), "\uE76C"));
        top.Children.Add(buttons);
        var title = new StackPanel { Orientation = Orientation.Horizontal, VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(8, 0, 0, 0) };
        title.Children.Add(new TextBlock { Text = $"Stage {index + 1} of {doc.Stages.Count}", Foreground = PurpleBrush, FontWeight = FontWeights.SemiBold, VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(0, 0, 10, 0) });
        title.Children.Add(new TextBlock { Text = stage.Title, FontSize = 18, FontWeight = FontWeights.SemiBold, VerticalAlignment = VerticalAlignment.Center });
        var pill = new Border { CornerRadius = new CornerRadius(10), Padding = new Thickness(10, 2, 10, 2), Margin = new Thickness(10, 0, 0, 0), Background = StatusBrush(stage.Status), VerticalAlignment = VerticalAlignment.Center };
        pill.Child = new TextBlock { Text = (stage.Completed ? "✓ " : "") + PipelineText.Status(stage.Status), Foreground = Brushes.White, FontSize = 12, FontWeight = FontWeights.SemiBold };
        title.Children.Add(pill);
        top.Children.Add(title);
        _stageHeader.Children.Add(top);

        _stageHeader.Children.Add(StageOptions(doc, stage));
        if (stage.Latest?.Message is { Length: > 0 } message)
        {
            _stageHeader.Children.Add(new TextBlock { Text = message, Foreground = Res<Brush>("WarnBrush"), TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 6, 0, 0) });
        }
        if (Runner.Message is { Length: > 0 } said)
        {
            _stageHeader.Children.Add(new TextBlock { Text = said, Foreground = Res<Brush>("WarnBrush"), TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 4, 0, 0) });
        }

        var tabs = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 10, 0, 0) };
        tabs.Children.Add(Tab("Settings", $"The {PipelineText.KindPage(stage.Kind)}, with this stage's settings", !_resultsTab, () => { _resultsTab = false; ShowStageContent(); RenderStageHeader(); }));
        tabs.Children.Add(Tab($"Results ({stage.Runs.Count})", "This stage's runs, their figures and what they left", _resultsTab, () => { _resultsTab = true; ShowStageContent(); RenderStageHeader(); }));
        _stageHeader.Children.Add(tabs);
        if (_resultsTab)
        {
            ShowStageContent();
        }
    }

    private async Task StageAction(Func<Task<string?>> action)
    {
        if (await action() is { } problem)
        {
            Tell(problem, MessageBoxImage.Warning);
        }
        RenderStageHeader();
    }

    private ToggleButton Tab(string text, string tip, bool on, Action click)
    {
        var tab = new ToggleButton { Content = text, IsChecked = on, Padding = new Thickness(16, 5, 16, 5), Margin = new Thickness(0, 0, 6, 0), ToolTip = tip };
        tab.Click += (_, _) => click();
        return tab;
    }

    private void Step(int by)
    {
        if (Runner.Pipeline is not { } doc || _openStage is null)
        {
            return;
        }
        int at = doc.Stages.IndexOf(_openStage) + by;
        if (at >= 0 && at < doc.Stages.Count)
        {
            Runner.Save();
            OpenStage(doc.Stages[at], results: doc.Stages[at].Completed);
        }
    }

    /// <summary>The stage's own choices: its name, on or off, where its model and data come from, its place.</summary>
    private FrameworkElement StageOptions(PipelineDocument doc, PipelineStage stage)
    {
        var wrap = new WrapPanel { Margin = new Thickness(0, 10, 0, 0) };
        void Field(string label, FrameworkElement control)
        {
            var pair = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 0, 18, 4) };
            pair.Children.Add(new TextBlock { Text = label, VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(0, 0, 8, 0) });
            pair.Children.Add(control);
            wrap.Children.Add(pair);
        }
        var name = new TextBox { Text = stage.Title, MinWidth = 170 };
        name.LostFocus += (_, _) =>
        {
            if (name.Text.Trim().Length > 0 && name.Text.Trim() != stage.Title)
            {
                stage.Title = name.Text.Trim();
                Runner.Save();
                RenderStageHeader();
            }
        };
        Field("Name", name);
        var enabled = new CheckBox { Content = "On", IsChecked = stage.Enabled, VerticalAlignment = VerticalAlignment.Center, ToolTip = "Off: Run all passes this stage by" };
        enabled.Click += (_, _) =>
        {
            stage.Enabled = enabled.IsChecked == true;
            Runner.Save();
        };
        wrap.Children.Add(new Border { Child = enabled, Margin = new Thickness(0, 0, 18, 4) });
        if (PipelinePlan.TakesModel(stage.Kind))
        {
            Field("Model from", SourceBox(stage.ModelFrom, PipelinePlan.ModelSources(doc, stage), "Its own (the form's)", id =>
            {
                stage.ModelFrom = id;
                ApplyInputsToPage(stage);
            }));
        }
        if (PipelinePlan.TakesData(stage.Kind))
        {
            Field("Data from", SourceBox(stage.DataFrom, PipelinePlan.DataSources(doc, stage), "Its own (the form's)", id =>
            {
                stage.DataFrom = id;
                ApplyInputsToPage(stage);
            }));
        }
        if (stage.Kind == PipelineStageKind.Drafter)
        {
            var promote = new CheckBox
            {
                Content = "Promote if the gate passes", IsChecked = stage.PromoteDrafter, VerticalAlignment = VerticalAlignment.Center,
                ToolTip = "Off (the default): the stage trains and measures the drafter, and nothing served changes; promoting stays a separate, " +
                          "explicit step on the Drafter page. On: once its measure passes the gate, the drafter is promoted — a new store version " +
                          "of the served container on that node only, and a reload of the model",
            };
            promote.Click += (_, _) =>
            {
                if (promote.IsChecked == true && MessageBox.Show(Window.GetWindow(this),
                        $"Promote {stage.Title}'s drafter into service once its measure passes the gate?{Environment.NewLine}{Environment.NewLine}" +
                        "It makes a new store version of the served container on that node only, and reloads the model there (an outage of a reload). " +
                        "Roll back drafter on the Drafter page undoes it.",
                        "Promote if the gate passes", MessageBoxButton.OKCancel, MessageBoxImage.Warning, MessageBoxResult.Cancel) != MessageBoxResult.OK)
                {
                    promote.IsChecked = false;
                }
                stage.PromoteDrafter = promote.IsChecked == true;
                Runner.Save();
            };
            wrap.Children.Add(new Border { Child = promote, Margin = new Thickness(0, 0, 18, 4) });
        }
        if (stage.Kind == PipelineStageKind.Tokenizer)
        {
            var apply = new CheckBox { Content = "Put it in the model when made", IsChecked = stage.ApplyTokenizer, VerticalAlignment = VerticalAlignment.Center,
                ToolTip = "A new tokenizer for a named model goes into it when the run finishes (the Tokenizer page's Put it in the model); the stage is done once it is there" };
            apply.Click += (_, _) =>
            {
                stage.ApplyTokenizer = apply.IsChecked == true;
                Runner.Save();
            };
            wrap.Children.Add(new Border { Child = apply, Margin = new Thickness(0, 0, 18, 4) });
        }
        var moves = new StackPanel { Orientation = Orientation.Horizontal };
        moves.Children.Add(Button("Move earlier", null, () => Move(doc, stage, -1)));
        moves.Children.Add(Button("Move later", null, () => Move(doc, stage, +1)));
        moves.Children.Add(Button("Remove", "Take the stage out of the pipeline (its runs stay in the pipeline's folder)", () => Remove(doc, stage), "\uE74D"));
        wrap.Children.Add(moves);
        return wrap;
    }

    private static ComboBox SourceBox(string current, IEnumerable<PipelineStage> sources, string none, Action<string> chosen)
    {
        var box = new ComboBox { MinWidth = 170 };
        box.Items.Add(new ComboBoxItem { Content = none, Tag = "" });
        foreach (var s in sources)
        {
            box.Items.Add(new ComboBoxItem { Content = s.Title, Tag = s.Id });
        }
        box.SelectedItem = box.Items.Cast<ComboBoxItem>().FirstOrDefault(i => (string)i.Tag == current) ?? box.Items[0];
        box.SelectionChanged += (_, _) =>
        {
            if (box.SelectedItem is ComboBoxItem { Tag: string id } && id != current)
            {
                current = id;
                chosen(id);
            }
        };
        return box;
    }

    /// <summary>An input changed: what the earlier stage left goes into the form, and the page is shown afresh with it.</summary>
    private void ApplyInputsToPage(PipelineStage stage)
    {
        Runner.Prepare(stage);
        RetirePages(stage.Id);
        ShowStageContent();
    }

    private void Move(PipelineDocument doc, PipelineStage stage, int by)
    {
        if (doc.Move(stage, by))
        {
            Runner.Save();
            RenderStageHeader();
        }
    }

    private void Remove(PipelineDocument doc, PipelineStage stage)
    {
        if (stage.Status == PipelineStageStatus.Running)
        {
            Tell("The stage is running: pause it or let it finish first.");
            return;
        }
        var answer = MessageBox.Show(Window.GetWindow(this),
            $"Take {stage.Title} out of the pipeline?{Environment.NewLine}{Environment.NewLine}Its runs stay in {PipelineStore.StageFolder(doc, stage)}; " +
            "stages that took their model or data from it go back to their own.",
            "Training pipeline", MessageBoxButton.YesNo, MessageBoxImage.Question, MessageBoxResult.No);
        if (answer == MessageBoxResult.Yes)
        {
            doc.Remove(stage);
            RetirePages(stage.Id);
            Runner.Save();
            BackToBoard();
        }
    }

    private void ShowStageContent()
    {
        if (_openStage is not { } stage)
        {
            return;
        }
        _stageContent.Content = _resultsTab ? Scroll(Results(stage)) : StagePage(stage);
    }

    /// <summary>The stage's page, bound to its settings: made once and kept while the pipeline is open, and made again
    /// when what earlier stages give it has changed.</summary>
    private FrameworkElement StagePage(PipelineStage stage)
    {
        bool idle = stage.Status != PipelineStageStatus.Running;
        if (idle && Runner.Pipeline is { } doc)
        {
            PipelinePlan.ApplyInputs(doc, stage);
        }
        string inputs = stage.FormModel + "|" + string.Join(";", Inputs(stage));
        if (_stagePages.TryGetValue(stage.Id, out var kept) && (kept.Inputs == inputs || !idle))
        {
            return kept.Page;
        }
        RetirePages(stage.Id);
        if (idle)
        {
            Runner.Prepare(stage);
        }
        var binding = Runner.Bind(stage);
        FrameworkElement page = stage.Kind switch
        {
            PipelineStageKind.Train => new TrainPage(binding),
            PipelineStageKind.Tokenizer => new TokenizerPage(_main, binding),
            PipelineStageKind.Classify => new ClassifyPage(_main, binding),
            PipelineStageKind.Drafter => new DrafterPage(binding),
            PipelineStageKind.LoopAdapter => new LoopAdapterStagePanel(binding),
            _ => new ValidatePage(_main, binding),
        };
        _stagePages[stage.Id] = (page, inputs, binding);
        return page;
    }

    private static IEnumerable<string> Inputs(PipelineStage stage) => stage.Kind switch
    {
        PipelineStageKind.Train => stage.Train!.Form.DataFiles,
        PipelineStageKind.Tokenizer => stage.Tokenizer!.Form.DataFiles,
        PipelineStageKind.Classify => stage.Classify!.DataFiles,
        PipelineStageKind.Drafter => [],
        PipelineStageKind.LoopAdapter => stage.LoopAdapter!.Form.DataFiles,
        _ => stage.Validate!.Form.DataFiles,
    };

    /// <summary>The stage's results: its latest run's figures and what it left, then every run it made.</summary>
    private FrameworkElement Results(PipelineStage stage)
    {
        var page = new StackPanel { Margin = new Thickness(28, 16, 28, 24), MaxWidth = 1100, HorizontalAlignment = HorizontalAlignment.Left };
        if (stage.Runs.Count == 0)
        {
            page.Children.Add(new Border
            {
                Style = Res<Style>("Card"),
                Child = Caption($"No run yet. Set the stage up under Settings (the {PipelineText.KindPage(stage.Kind)}), then Run this stage, or Run all from the pipeline."),
            });
            return page;
        }
        foreach (var run in Enumerable.Reverse(stage.Runs))
        {
            bool latest = run == stage.Latest;
            var card = new Border { Style = Res<Style>("Card") };
            var stack = new StackPanel();
            var head = new DockPanel();
            var actions = new StackPanel { Orientation = Orientation.Horizontal };
            DockPanel.SetDock(actions, Dock.Right);
            actions.Children.Add(Button("Show on the page", "Show this run on the stage's page: its curve, numbers and what it can do next", () => ShowRun(stage, run)));
            actions.Children.Add(Button("Folder", run.Directory, () => OpenInShell(run.Directory), "\uE838"));
            head.Children.Add(actions);
            var title = new StackPanel { Orientation = Orientation.Horizontal };
            if (run.Status == PipelineStageStatus.Completed)
            {
                title.Children.Add(new TextBlock { Text = "\uE73E", FontFamily = Res<FontFamily>("IconFont"), Foreground = Res<Brush>("GoodBrush"), FontSize = 16, Margin = new Thickness(0, 0, 8, 0), VerticalAlignment = VerticalAlignment.Center });
            }
            title.Children.Add(new TextBlock { Text = (latest ? "Latest run · " : "Earlier run · ") + Path.GetFileName(run.Directory), FontSize = 15, FontWeight = FontWeights.SemiBold, VerticalAlignment = VerticalAlignment.Center });
            var pill = new Border { CornerRadius = new CornerRadius(10), Padding = new Thickness(10, 1, 10, 1), Margin = new Thickness(10, 0, 0, 0), Background = StatusBrush(run.Status), VerticalAlignment = VerticalAlignment.Center };
            pill.Child = new TextBlock { Text = PipelineText.Status(run.Status), Foreground = Brushes.White, FontSize = 12 };
            title.Children.Add(pill);
            head.Children.Add(title);
            stack.Children.Add(head);
            string when = "Started " + run.Started.ToString("g", CultureInfo.CurrentCulture) +
                          (run.Ended is { } ended ? $" · ended {ended.ToString("g", CultureInfo.CurrentCulture)} · took {Took(ended - run.Started)}" : "") +
                          (run.Server is { } server ? $" · on {server}" : " · on this computer");
            stack.Children.Add(Caption(when, 4));
            if (run.Summary.Length > 0)
            {
                stack.Children.Add(new TextBlock { Text = run.Summary, TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 6, 0, 0) });
            }
            if (run.Message is { Length: > 0 } message)
            {
                stack.Children.Add(new TextBlock { Text = message, Foreground = Res<Brush>("WarnBrush"), TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 4, 0, 0) });
            }
            if (run.Stats.Count > 0)
            {
                var tiles = new WrapPanel { Margin = new Thickness(0, 10, 0, 0) };
                foreach (var stat in run.Stats)
                {
                    var tile = new StackPanel { MinWidth = 130, Margin = new Thickness(0, 0, 24, 8) };
                    tile.Children.Add(new TextBlock { Text = stat.Name, Style = Res<Style>("TileLabel") });
                    tile.Children.Add(new TextBlock { Text = stat.Value, FontSize = latest ? 20 : 15, FontWeight = FontWeights.SemiBold, TextWrapping = TextWrapping.Wrap, MaxWidth = 360 });
                    tiles.Children.Add(tile);
                }
                stack.Children.Add(tiles);
            }
            if (run.OutputModel is { Length: > 0 } model)
            {
                stack.Children.Add(Caption("Model it left: " + model, 4));
            }
            if (run.OutputData.Count > 0)
            {
                stack.Children.Add(Caption($"Data it left ({run.OutputData.Count} file{(run.OutputData.Count == 1 ? "" : "s")}): " + string.Join(", ", run.OutputData.Take(6).Select(Path.GetFileName)) + (run.OutputData.Count > 6 ? ", …" : ""), 4));
            }
            card.Child = stack;
            page.Children.Add(card);
        }
        return page;
    }

    private static string Took(TimeSpan span) =>
        span.TotalHours >= 1 ? $"{(int)span.TotalHours} h {span.Minutes} min" : span.TotalMinutes >= 1 ? $"{(int)span.TotalMinutes} min" : $"{Math.Max(0, (int)span.TotalSeconds)} s";

    /// <summary>Shows a run on the stage's page through its session (when that session is free), then the page.</summary>
    private void ShowRun(PipelineStage stage, PipelineStageRun run)
    {
        try
        {
            switch (stage.Kind)
            {
                case PipelineStageKind.Train when !Training.TrainingSession.Instance.IsActive:
                    Training.TrainingSession.Instance.Show(run.Directory);
                    break;
                case PipelineStageKind.Tokenizer when !Tokenizing.TokenizerTools.Session.IsActive:
                    Tokenizing.TokenizerTools.Session.Show(run.Directory, stage.Tokenizer!.Find(run.Directory));
                    break;
                case PipelineStageKind.Classify when !Classify.ClassifySession.Instance.IsActive:
                    Classify.ClassifySession.Instance.Show(run.Directory);
                    break;
                case PipelineStageKind.Validate when !Training.ValidationSession.Instance.IsActive:
                    Training.ValidationSession.Instance.Show(run.Directory);
                    break;
                case PipelineStageKind.Drafter when !Training.DrafterSession.Instance.IsActive:
                    Training.DrafterSession.Instance.Show(run.Directory);
                    break;
                case PipelineStageKind.LoopAdapter:
                    break;      // its settings show the form; the run is read from its folder
                default:
                    Tell($"The {PipelineText.KindPage(stage.Kind)} is showing a run that is going: it can show this one once that has finished or is paused.");
                    return;
            }
        }
        catch (Exception e) when (e is InvalidOperationException or IOException or UnauthorizedAccessException)
        {
            Tell(e.Message, MessageBoxImage.Warning);
            return;
        }
        _resultsTab = false;
        ShowStageContent();
        RenderStageHeader();
    }

    private static void OpenInShell(string path)
    {
        try
        {
            Directory.CreateDirectory(path);
            System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo { FileName = path, UseShellExecute = true });
        }
        catch (Exception e) when (e is System.ComponentModel.Win32Exception or InvalidOperationException or IOException or UnauthorizedAccessException)
        {
        }
    }
}
