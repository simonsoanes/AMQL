// TextView is marked obsolete in favour of a separate editor package; it is still the text area Terminal.Gui ships.
#pragma warning disable CS0618
using System.Collections.ObjectModel;
using System.Globalization;
using System.IO;
using Amql.Gui.Services;
using Amql.Gui.Tokenizing;
using Amql.Gui.Training;
using Terminal.Gui.ViewBase;
using Terminal.Gui.Views;

namespace Amql.Gui.Tui;

/// <summary>
/// The tokenizer generator from the terminal: the desktop Tokenizer page on the
/// same <see cref="TokenizerSession"/>. The run's numbers and its curve over the
/// vocabulary size as sparklines up top; tabs for the settings, the live
/// adjustments (each written to control.json, with the run's answer), what can
/// follow a finished run (into the model and pre-training, or the change report,
/// the re-training stages and Undo), the runs, and amql-cli's output.
/// </summary>
internal sealed class TokenizerPageTui : ITuiPage, IDisposable
{
    private readonly Shell _shell;
    private readonly View _root = new() { CanFocus = true };
    private readonly ColorLabel _dot = new(TuiKit.Idle) { Text = "●", X = 0, Y = 0, Width = 1 };
    private readonly Label _status = new() { X = 2, Y = 0, Width = Dim.Fill(53), Height = 1 };
    private readonly Label _folder = new() { X = 2, Y = 1, Width = Dim.Fill(), Height = 1 };
    private readonly Label _numbers = new() { X = 2, Y = 2, Width = Dim.Fill(), Height = 1 };
    private readonly ColorLabel _bytesChart = new(TuiKit.Accent) { X = 2, Y = 3, Width = Dim.Fill(), Height = 1 };
    private readonly ColorLabel _costChart = new(TuiKit.Warn) { X = 2, Y = 4, Width = Dim.Fill(), Height = 1 };
    private readonly Label _shareChart = new() { X = 2, Y = 5, Width = Dim.Fill(), Height = 1 };
    private readonly Label _tokens = new() { X = 2, Y = 6, Width = Dim.Fill(), Height = 1 };
    private readonly Label _message = new() { X = 2, Y = 7, Width = Dim.Fill(), Height = 2 };
    private readonly Button _start, _estimate, _pause, _kill;
    private readonly Tabs _tabs;
    private readonly View _outputTab, _liveTab, _resultTab;
    private readonly FieldList _fields = new(3);
    private readonly FieldList _live = new(3);
    private readonly FieldList _result = new(3);
    private readonly ListView _runList = new() { X = 0, Y = 1, Width = Dim.Fill(), Height = Dim.Fill(2) };
    private readonly ObservableCollection<string> _runRows = new();
    private readonly Label _runsFolder = new() { X = 0, Y = 0, Width = Dim.Fill() };
    private readonly TextView _output = new() { X = 0, Y = 0, Width = Dim.Fill(), Height = Dim.Fill(), ReadOnly = true };

    private List<ModelEntry> _models = new();
    private List<TokenizerRunInfo> _runs = new();
    private TokenizerEstimate? _estimateResult;
    private string _dataInfo = "";
    private string? _resultKey;
    private bool _scanned, _wasActive, _lookedForLiveRun;
    private TokenizerSessionState _lastState;

    private static TokenizerSession Session => TokenizerTools.Session;
    private static TokenizerPageSettings Saved => TokenizerTools.Saved;
    private static TokenizerSettings Form => Saved.Form;

    public TokenizerPageTui(Shell shell)
    {
        _shell = shell;
        _root.Add(_dot, _status, _folder, _numbers, _bytesChart, _costChart, _shareChart, _tokens, _message);
        _start = TuiKit.Button("Generate", Start, Pos.AnchorEnd(52), 0);
        _estimate = TuiKit.Button("Estimate", () => TuiKit.GuardAsync(EstimateAsync), Pos.AnchorEnd(39), 0);
        _pause = TuiKit.Button("Pause", () => TuiKit.Guard(() => Session.SetPaused(Session.State != TokenizerSessionState.Paused)), Pos.AnchorEnd(26), 0);
        _kill = TuiKit.Button("Stop now", Kill, Pos.AnchorEnd(13), 0);
        _root.Add(_start, _estimate, _pause, _kill);

        _tabs = new Tabs { TabStop = TabBehavior.TabStop, X = 0, Y = 9, Width = Dim.Fill(), Height = Dim.Fill() };

        var settings = new View { Title = "_Settings", Width = Dim.Fill(), Height = Dim.Fill(), CanFocus = true };
        _fields.LabelWidth = 28;
        settings.Add(_fields);
        _fields.Changed += _ => Changed();

        _liveTab = new View { Title = "_Live", Width = Dim.Fill(), Height = Dim.Fill(), CanFocus = true };
        _live.LabelWidth = 28;
        _liveTab.Add(_live);

        _resultTab = new View { Title = "Res_ult", Width = Dim.Fill(), Height = Dim.Fill(), CanFocus = true };
        _result.LabelWidth = 28;
        _resultTab.Add(_result);

        var runs = new View { Title = "_Runs", Width = Dim.Fill(), Height = Dim.Fill(), CanFocus = true };
        _runList.SetSource(_runRows);
        _runList.Accepting += (_, e) =>
        {
            e.Handled = true;
            TuiKit.Guard(ShowSelected);
        };
        var buttons = new View { X = 0, Y = Pos.AnchorEnd(1), Width = Dim.Fill(), Height = 1 };
        var show = TuiKit.Button("Show / follow", ShowSelected, 0, 0);
        var resume = TuiKit.Button("Resume", ResumeSelected, Pos.Right(show) + 1, 0);
        var refresh = TuiKit.Button("Refresh", () => TuiKit.GuardAsync(RefreshRunsAsync), Pos.Right(resume) + 1, 0);
        buttons.Add(show, resume, refresh);
        runs.Add(_runsFolder, _runList, buttons);

        _outputTab = new View { Title = "_Output", Width = Dim.Fill(), Height = Dim.Fill(), CanFocus = true };
        _outputTab.Add(_output);

        _tabs.Add(settings, _liveTab, _resultTab, runs, _outputTab);
        _root.Add(_tabs);

        Rename();
        BuildFields();
        BuildLive();
        BuildResult();
        Session.Changed += OnSessionChanged;
        Session.OutputLine += OnOutputLine;
        _output.Text = string.Join("\n", Session.Output);
        _lastState = Session.State;
        _wasActive = Session.IsActive;
        RefreshRun();
        DescribeData();
    }

    public View View => _root;

    public void Shown()
    {
        if (!_scanned)
        {
            _scanned = true;
            TuiKit.GuardAsync(async () => _models = await ModelLibrary.ScanAsync(AppSettings.Current));
        }
        TuiKit.GuardAsync(RefreshRunsAsync);
    }

    public void Focus() => _fields.FocusList();

    public void Hidden()
    {
    }

    public void Dispose()
    {
        Session.Changed -= OnSessionChanged;
        Session.OutputLine -= OnOutputLine;
    }

    // ── settings ────────────────────────────────────────────────────────────

    private static string Num(double v) => TrainingArguments.Number(v);

    private static string Num(long v) => v.ToString(CultureInfo.InvariantCulture);

    private static int I(string text) => int.Parse(text.Trim().Replace(",", ""), NumberStyles.Integer, CultureInfo.InvariantCulture);

    private static long L(string text) => long.Parse(text.Trim().Replace(",", ""), NumberStyles.Integer, CultureInfo.InvariantCulture);

    private static Func<string, string?> Whole(long min) => s =>
        long.TryParse(s.Trim().Replace(",", ""), NumberStyles.Integer, CultureInfo.InvariantCulture, out long v) && v >= min ? null : $"Enter a whole number, {min} or more.";

    private static string? OptionalWhole(string s) => s.Trim().Length == 0 ? null : Whole(0)(s);

    private static string? Share(string s) =>
        double.TryParse(s.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out double v) && v > 0 && v <= 1 ? null : "Enter a number above 0 and at most 1 (0.3 is 30%).";

    private static string RunName => Form.RunDirectory.Length == 0 ? "" : Path.GetFileName(Form.RunDirectory.TrimEnd('/', '\\'));

    private static bool Idle() => !Session.IsActive;

    private static bool Adjust() => Form.Mode == TokenizerMode.Adjust;

    private static string Lines(List<string> items) => items.Count == 0 ? "" : string.Join(" ⏎ ", items);

    private void BuildFields()
    {
        var f = Form;
        _fields.SetFields(new Field[]
        {
            new HeaderField("What to make"),
            new ChoiceField<TokenizerMode>("Mode", new[]
                {
                    ("New tokenizer (before pre-training)", TokenizerMode.New),
                    ("Adjust a trained model's tokenizer", TokenizerMode.Adjust),
                },
                () => f.Mode, v => { f.Mode = v; _estimateResult = null; },
                "New: a tokenizer from the data for a new, untrained model. Adjust: a trained model's tokenizer is the start; the change is made, " +
                "its embedding and head are re-calculated to match, and Result says what to re-train.") { IsEnabled = Idle },

            new HeaderField("Model and data"),
            new ActionField("Model", ChooseModel,
                "New: optional; with it the estimates are for its real size, and Result can put the tokenizer in it. Adjust: the trained model whose tokenizer changes.",
                () => f.Container.Length == 0 ? (Adjust() ? "(choose)  ▸" : "(none)  ▸") : Path.GetFileName(f.Container.TrimEnd('/', '\\')) + "  ▸") { IsEnabled = Idle },
            new ActionField("New empty model…", () => _shell.OpenCommand("create-model"),
                "Opens create-model on the Tools page: an empty container with random weights, the one this tokenizer is for.") { IsVisible = () => !Adjust() },
            new ActionField("Data", EditDataFiles,
                "What train takes: plain text, JSONL of {\"text\"}, or JSONL of {\"prompt\", \"completion\"}. Use the data the model will be trained on.",
                () => f.DataList.Count switch
                {
                    0 => "(choose)  ▸",
                    1 => Amql.Hf.Datasets.DataFiles.Display(f.DataList[0]) + "  ▸",
                    int n => $"{Amql.Hf.Datasets.DataFiles.Display(f.DataList[0])} and {n - 1} more  ▸",
                }) { IsEnabled = Idle, HelpText = () => _dataInfo },
            new TextValueField("Run name", () => RunName, v =>
            {
                Saved.AutoName = v.Trim().Length == 0;
                f.RunDirectory = v.Trim().Length == 0 ? "" : Path.Combine(TokenizerTools.RunsFolder, v.Trim());
                Rename();
            })
            {
                IsEnabled = Idle,
                HelpText = () => f.RunDirectory.Length == 0 ? "The run's folder holds its log, saved merges and the tokenizer it writes." : "The log, saved merges and tokenizer go in " + f.RunDirectory,
                Validate = s => s.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0 ? "A run name is a folder name: it cannot hold \\ / : * ? \" < > |." : null,
            },

            new HeaderField("What to change", "For a trained model's tokenizer.") { IsVisible = Adjust },
            new ChoiceField<TokenizerChangeKind>("Size", new[]
                {
                    ("Grow by", TokenizerChangeKind.Grow),
                    ("Shrink by", TokenizerChangeKind.Shrink),
                    ("Go to a size of", TokenizerChangeKind.ToSize),
                    ("Find the sweet spot", TokenizerChangeKind.SweetSpot),
                    ("Keep the size: change only the settings", TokenizerChangeKind.Settings),
                },
                () => f.Change, v => f.Change = v,
                "Grow: more merges after the model's own, new ids at the end. Shrink: the latest merges are taken off. The sweet spot is the least compute per byte for this model.")
                { IsEnabled = Idle, IsVisible = Adjust },
            new TextValueField("Tokens", () => Num(f.ChangeBy), v => f.ChangeBy = I(v))
                { IsEnabled = Idle, IsVisible = () => Adjust() && f.Change is TokenizerChangeKind.Grow or TokenizerChangeKind.Shrink or TokenizerChangeKind.ToSize, Validate = Whole(1) },
            new TextValueField("Tokens to add", () => Lines(f.Pin), v => f.Pin = SplitLines(v),
                "--pin: texts made into tokens by forcing the merges that build them. Several separated by ⏎ or a new line.")
                { IsEnabled = Idle, IsVisible = Adjust, Placeholder = "none" },
            new TextValueField("Tokens to remove", () => Lines(f.Ban), v => f.Ban = SplitLines(v),
                "--ban: removed, with every merge built on them, and never made again.")
                { IsEnabled = Idle, IsVisible = Adjust, Placeholder = "none" },
            new ChoiceField<TokenizerOutput>("Result", new[]
                {
                    ("Change this model (Undo puts it back)", TokenizerOutput.InPlace),
                    ("Write a new model", TokenizerOutput.NewModel),
                },
                () => f.Output, v => f.Output = v) { IsEnabled = Idle, IsVisible = Adjust },
            new TextValueField("New model's folder", () => f.NewModel, v => f.NewModel = v.Trim())
                { IsEnabled = Idle, IsVisible = () => Adjust() && f.Output == TokenizerOutput.NewModel, Placeholder = "an empty folder" },
            new ActionField("Check first", () => TuiKit.GuardAsync(CheckAdjustAsync),
                "tokenizer apply --dry-run on the model: whether the change can go into it, and what would no longer match it. Nothing is generated or written.",
                () => "▸") { IsEnabled = Idle, IsVisible = Adjust },

            new HeaderField("Settings"),
            new ChoiceField<TokenizerLevel>("Level", TokenizerLevels.All.Select(l => (TokenizerLevels.Title(l), l)).ToArray(),
                () => f.Level, v => f.Level = v) { IsEnabled = Idle, HelpText = () => TokenizerLevels.Describe(f.Level, f) },
            new ChoiceField<bool>("Size", new[] { ("Find the sweet spot", true), ("A number of tokens", false) },
                () => f.VocabAuto, v => f.VocabAuto = v,
                "The sweet spot: the least work to read or write a byte of text for this model, unless the rarest tokens could not be learned or the embedding would take too much of the model first.")
                { IsEnabled = Idle, IsVisible = () => !Adjust() },
            new TextValueField("Tokens", () => Num(f.Vocab), v => f.Vocab = I(v))
                { IsEnabled = Idle, IsVisible = () => !Adjust() && !f.VocabAuto, Validate = Whole(256) },
            new ChoiceField<TokenizerSplit>("Split", new[]
                {
                    ("Modern", TokenizerSplit.Modern), ("Whitespace", TokenizerSplit.Whitespace), ("None", TokenizerSplit.None), ("Custom regex", TokenizerSplit.Custom),
                },
                () => f.Split, v => f.Split = v,
                "Modern: contractions, letters, digits in groups, punctuation, white space with a leading space joined to the next word. Whitespace: at spaces only. None: only hard splitters.")
                { IsEnabled = Idle },
            new TextValueField("Pattern", () => f.SplitRegex, v => f.SplitRegex = v)
                { IsEnabled = Idle, IsVisible = () => f.Split == TokenizerSplit.Custom, Placeholder = "a regular expression: each match is a piece" },
            new TextValueField("Extra splitters", () => TokenizerText.JoinWords(f.Splitters), v => f.Splitters = TokenizerText.Words(v),
                "--splitter: characters that always stand alone, separated by spaces; \\s a space, \\t a tab, \\n a new line.") { IsEnabled = Idle, Placeholder = "none" },
            new ActionField("System tokens", EditSystemTokens, TokenizerSystemTokens.Guarantee,
                () => SystemTokensSummary(f) + "  ▸") { IsEnabled = Idle, HelpText = () => SystemTokensHelp(f) },
            new TextValueField("User tokens", () => Lines(f.UserTokens), v => f.UserTokens = SplitLines(v),
                "--token: texts that are always one token (a product name, say); the model reads and writes them as text.") { IsEnabled = Idle, Placeholder = "none" },
            new TextValueField("Estimate on (MB)", () => Num(Math.Max(1, f.SampleBytes >> 20)), v => f.SampleBytes = L(v) << 20,
                "Estimate (button at the top) samples this much of the data and draws the curve without writing anything.") { Validate = Whole(1) },

            new HeaderField("Advanced", "Everything here starts at amql-cli's own default; a setting left at its default adds nothing to the command line."),
            new TextValueField("Smallest size", () => f.MinVocab is { } min ? Num(min) : "", v => f.MinVocab = v.Trim().Length == 0 ? null : I(v), "--min-vocab")
                { IsEnabled = Idle, Placeholder = "256 + the system and user tokens", Validate = OptionalWhole },
            new TextValueField("Largest size", () => Num(f.MaxVocab), v => f.MaxVocab = I(v), "--max-vocab") { IsEnabled = Idle, Validate = Whole(256) },
            new TextValueField("Longest subword (bytes)", () => Num(f.MaxTokenBytes), v => f.MaxTokenBytes = I(v), "--max-token-bytes") { IsEnabled = Idle, Validate = Whole(1) },
            new TextValueField("Longest word (bytes)", () => Num(f.MaxWordBytes), v => f.MaxWordBytes = I(v), "--max-word-bytes") { IsEnabled = Idle, Validate = Whole(1) },
            new TextValueField("Pieces a phrase", () => Num(f.MaxWords), v => f.MaxWords = I(v), "--max-words") { IsEnabled = Idle, Validate = Whole(1) },
            new TextValueField("Digit group", () => Num(f.DigitGroup), v => f.DigitGroup = I(v), "--digit-group") { IsEnabled = Idle, Validate = Whole(1) },
            new TextValueField("Hard splitters", () => TokenizerText.JoinWords(f.HardSplitters), v => f.HardSplitters = TokenizerText.Words(v),
                "--hard-splitter: no token crosses these at any level; \\n (the default) a new line. Empty: none (--no-hard-splitters).") { IsEnabled = Idle, Placeholder = "none" },
            new TextValueField("Least count", () => Num(f.MinCount), v => f.MinCount = I(v), "--min-count") { IsEnabled = Idle, Validate = Whole(1) },
            new TextValueField("Support", () => Num(f.Support), v => f.Support = TokenizerText.ParseCount(v) ?? f.Support, "--support: occurrences a token needs to be learnable (0 means the default, 100; 2k, 1.5M allowed).")
                { IsEnabled = Idle, Validate = Whole(0) },
            new TextValueField("Largest embedding share", () => Num(f.MaxEmbeddingShare),
                v => f.MaxEmbeddingShare = double.Parse(v.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture), "--max-embedding-share") { IsEnabled = Idle, Validate = Share },
            new TextValueField("Training tokens", () => f.TrainTokens is { } tt ? Num(tt) : "", v => f.TrainTokens = v.Trim().Length == 0 ? null : L(v), "--train-tokens")
                { IsEnabled = Idle, Placeholder = "the data × epochs", Validate = OptionalWhole },
            new TextValueField("Epochs", () => Num(f.Epochs), v => f.Epochs = double.Parse(v.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture), "--epochs: a fraction is allowed")
                { IsEnabled = Idle, Validate = v => double.TryParse(v.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out double e) && e > 0 ? null : "Enter a number above 0 (1, 2.5)." },
            new TextValueField("Patience (merges)", () => f.Patience is { } p ? Num(p) : "", v => f.Patience = v.Trim().Length == 0 ? null : I(v), "--patience")
                { IsEnabled = Idle, Placeholder = "2% of the size, at least 256", Validate = OptionalWhole },
            new ChoiceField<string>("Normaliser", new[] { ("NFC (text)", "nfc"), ("None (binary, or text kept exactly)", "none") },
                () => f.Normalizer, v => f.Normalizer = v) { IsEnabled = Idle },
            new TextValueField("Reserved slots", () => Num(f.Reserved), v => f.Reserved = I(v), "--reserved") { IsEnabled = Idle, Validate = Whole(0) },
            new TextValueField("Point every (merges)", () => Num(f.ReportEvery), v => f.ReportEvery = I(v), "--report-every") { IsEnabled = Idle, Validate = Whole(1) },
            new ChoiceField<string>("New tokens' rows start as", new[]
                {
                    ("the mean of their pieces' rows", "mean"), ("their first piece's row", "first"), ("their last piece's row", "last"), ("random, as create-model", "random"),
                },
                () => f.Init, v => f.Init = v, "--init: when the tokenizer goes into a trained model") { IsEnabled = Idle },
            new BoolField("Keep removed tokens' rows", () => f.KeepRemoved, v => f.KeepRemoved = v, "--keep-removed: as ids past the new tokenizer's last") { IsEnabled = Idle },
            new BoolField("Detach a dependent drafter", () => f.DropDependents, v => f.DropDependents = v, "--drop-dependents: instead of refusing the change") { IsEnabled = Idle },
            new BoolField("No chat template", () => f.NoChatTemplate, v => f.NoChatTemplate = v, "--no-chat-template") { IsEnabled = Idle },
            new BoolField("Put it in the model at the end", () => f.ApplyAtEnd, v => f.ApplyAtEnd = v, "--apply")
                { IsEnabled = Idle, IsVisible = () => !Adjust() && f.Container.Length > 0 },
            new TextValueField("Hidden size (estimates)", () => f.Hidden is { } h ? Num(h) : "", v => f.Hidden = v.Trim().Length == 0 ? null : I(v),
                "--hidden, without a model chosen") { IsEnabled = Idle, IsVisible = () => f.Container.Length == 0, Placeholder = "none", Validate = OptionalWhole },
            new TextValueField("Other weights (estimates)", () => f.BodyParams is { } b ? Num(b) : "", v => f.BodyParams = v.Trim().Length == 0 ? null : L(v),
                "--body-params: every weight but the embedding and head") { IsEnabled = Idle, IsVisible = () => f.Container.Length == 0, Placeholder = "none", Validate = OptionalWhole },
            new TextValueField("Or layers (estimates)", () => f.Layers is { } ly ? Num(ly) : "", v => f.Layers = v.Trim().Length == 0 ? null : I(v),
                "--layers: without the other weights, they are taken as 12 × layers × hidden²") { IsEnabled = Idle, IsVisible = () => f.Container.Length == 0, Placeholder = "none", Validate = OptionalWhole },
            new TextValueField("Context (estimates)", () => f.Context is { } cx ? Num(cx) : "", v => f.Context = v.Trim().Length == 0 ? null : I(v),
                "--context: the context length in tokens, for how much text it reaches at each size") { IsEnabled = Idle, IsVisible = () => f.Container.Length == 0, Placeholder = "none", Validate = OptionalWhole },
            new BoolField("Untied head (estimates)", () => f.Untied, v => f.Untied = v, "--untied") { IsEnabled = Idle, IsVisible = () => f.Container.Length == 0 },
            new TextValueField("Stages", () => string.Join(" ", f.Stages.Select(s => s.Spec())), v => f.Stages = ParseStages(v),
                "--stage level[:until[:longest bytes]], separated by spaces: characters:1000 subwords:8000:8 words:32000 phrases:auto. Empty: one stage at the level above.")
                { IsEnabled = Idle, Placeholder = "one stage", Validate = v => v.Split(' ', StringSplitOptions.RemoveEmptyEntries).FirstOrDefault(s => TokenizerStage.Parse(s) is null) is { } bad ? $"'{bad}' is not a stage." : null },
            new TextValueField("Extra arguments", () => f.ExtraArguments, v => f.ExtraArguments = v.Trim(), "Passed to amql-cli tokenizer as typed, after everything else.")
                { IsEnabled = Idle, Placeholder = "none" },
            new ActionField("Command line", () => TuiKit.ShowText("Command line", CommandLine(f), wrap: true),
                "What Generate (or Adjust) runs. Enter shows it whole, to read or copy.", () => TuiKit.Shorten(CommandLine(f), 70)),
        });
    }

    private static List<string> SplitLines(string v) =>
        v.Replace(" ⏎ ", "\n").Split('\n').Select(s => s.TrimEnd('\r')).Where(s => s.Length > 0).ToList();

    private static List<TokenizerStage> ParseStages(string v) =>
        v.Split(' ', StringSplitOptions.RemoveEmptyEntries).Select(TokenizerStage.Parse).OfType<TokenizerStage>().ToList();

    private static string CommandLine(TokenizerSettings f)
    {
        var shown = f.Clone();
        if (shown.Container.Length == 0 && shown.Mode == TokenizerMode.Adjust) shown.Container = "<model>";
        if (shown.DataList.Count == 0) shown.DataFiles = new List<string> { "<data>" };
        if (shown.RunDirectory.Length == 0) shown.RunDirectory = "<run folder>";
        return TokenizerArguments.CommandLine(TokenizerArguments.Start(shown));
    }

    private void Changed()
    {
        AppSettings.Current.Save();
        _fields.Refresh();
        _start.Text = Adjust() ? "Adjust" : "Generate";
        RefreshRun();
    }

    private static void Rename()
    {
        if (Saved.AutoName && (Form.Container.Length > 0 || Form.DataList.Count > 0))
        {
            string runs = TokenizerTools.RunsFolder;
            Form.RunDirectory = Path.Combine(runs, TokenizerRuns.SuggestName(runs, Form.Container, Form.DataList.FirstOrDefault() ?? ""));
        }
    }

    private void ChooseModel()
    {
        var names = (Adjust() ? new List<string>() : new List<string> { "(none)" })
            .Concat(_models.Select(m => $"{m.Name}  ({m.Summary})")).Append("Another folder…").ToList();
        int offset = Adjust() ? 0 : 1;
        int selected = Math.Max(0, _models.FindIndex(m => ServerOptions.SamePath(m.Path, Form.Container)) + offset);
        if (TuiKit.Choose("Model", names, selected, "The models AMQL Studio knows (the Server page sets where it looks).") is not { } index)
        {
            return;
        }
        if (index < offset)
        {
            Form.Container = "";
        }
        else if (index - offset < _models.Count)
        {
            Form.Container = _models[index - offset].Path;
        }
        else if (TuiKit.PickPath("A container folder (it holds index.json)", directory: true, Form.Container) is { } path)
        {
            if (!File.Exists(Path.Combine(path, "index.json")))
            {
                TuiKit.Info("Tokenizer", "That folder is not a container (it has no index.json). New empty model… makes one.");
                return;
            }
            Form.Container = path;
        }
        Rename();
    }

    private void EditDataFiles()
    {
        var f = Form;
        int selected = 0;
        while (true)
        {
            var files = f.DataList;
            var items = files.Select((d, i) => $"{i + 1}. {d}").Append("Add a file…").Append("Add a Hugging Face dataset…").ToList();
            if (TuiKit.Choose("Data", items, Math.Min(selected, items.Count - 1), "Choose a file to move or remove it.") is not { } index)
            {
                break;
            }
            if (index == files.Count)
            {
                if (TuiKit.PickPath("A data file", directory: false, files.LastOrDefault() ?? "") is { Length: > 0 } path)
                {
                    if (!File.Exists(path))
                    {
                        TuiKit.Info("Data", $"The file does not exist: {path}");
                        continue;
                    }
                    files.Add(path);
                    selected = files.Count - 1;
                }
            }
            else if (index == files.Count + 1)
            {
                if (HfDatasetTui.Ask("to make the tokenizer from") is { } spec)
                {
                    files.Add(spec);
                    selected = files.Count - 1;
                }
            }
            else if (TuiKit.Choose(Amql.Hf.Datasets.DataFiles.Display(files[index]), new[] { "Move up", "Move down", "Remove" }) is { } action)
            {
                int j = action == 0 ? index - 1 : index + 1;
                if (action == 2)
                {
                    files.RemoveAt(index);
                    selected = index;
                }
                else if (j >= 0 && j < files.Count)
                {
                    (files[index], files[j]) = (files[j], files[index]);
                    selected = j;
                }
            }
            f.DataFiles = files;
        }
        Rename();
        DescribeData();
        Changed();
    }

    // ── system tokens ───────────────────────────────────────────────────────

    private static string SystemTokensSummary(TokenizerSettings f)
    {
        if (f.Mode == TokenizerMode.Adjust)
        {
            var existing = f.Container.Length > 0 ? TokenizerSystemTokens.FromModel(f.Container) : null;
            return (existing is null ? "the model's" : $"{existing.Count} in the model") + (f.AddedSystemTokens.Count > 0 ? $", {f.AddedSystemTokens.Count} to add" : "");
        }
        if (f.SystemTokensFile.Length > 0)
        {
            return "from " + Path.GetFileName(f.SystemTokensFile);
        }
        var args = TokenizerSystemTokens.Arguments(f.SystemTokens);
        return $"{f.SystemTokens.Count}" + (args.Count == 0 ? " (the defaults)" : " (changed)");
    }

    private static string SystemTokensHelp(TokenizerSettings f)
    {
        var problems = TokenizerSystemTokens.Problems(f);
        return problems.Count > 0 ? string.Join(" ", problems) : TokenizerSystemTokens.Guarantee;
    }

    private static string Row(TokenizerSystemToken t) =>
        $"{(t.Purpose ?? "custom"),-20} {TokenizerSystemTokens.Escape(t.Text),-22} {TokenizerSystemTokens.Known(t.Purpose)?.Meaning ?? "your own, no purpose"}";

    private void EditSystemTokens()
    {
        var f = Form;
        if (f.Mode == TokenizerMode.Adjust)
        {
            EditAddedSystemTokens(f);
        }
        else
        {
            EditNewSystemTokens(f);
        }
        Changed();
    }

    private static void EditNewSystemTokens(TokenizerSettings f)
    {
        int selected = 0;
        while (true)
        {
            var items = new List<string>();
            var actions = new List<Action>();
            void Item(string text, Action action)
            {
                items.Add(text);
                actions.Add(action);
            }
            if (f.SystemTokensFile.Length > 0)
            {
                Item("Use the editor again (drop the file)", () => f.SystemTokensFile = "");
                Item("Load from file…  " + f.SystemTokensFile, () => LoadSystemTokensFile(f));
                try
                {
                    foreach (var t in Amql.Hf.TokenizerBuild.SystemTokens.Load(f.SystemTokensFile))
                    {
                        Item("   " + Row(TokenizerSystemToken.From(t)), () => TuiKit.Info("System tokens", "From the file, as it is: the editor does not combine with a file."));
                    }
                }
                catch (Exception e) when (e is IOException or UnauthorizedAccessException or System.Text.Json.JsonException or Amql.Hf.TokenizerException or InvalidOperationException)
                {
                    Item("   the file cannot be read: " + e.Message, () => { });
                }
            }
            else
            {
                foreach (string group in TokenizerSystemTokens.Groups)
                {
                    bool on = TokenizerSystemTokens.IsOn(f.SystemTokens, group);
                    bool core = group == Amql.Hf.TokenizerBuild.SystemTokens.Core;
                    Item($"[{(on ? "x" : " ")}] {group}{(core ? " (always on)" : "")}", () =>
                    {
                        if (!core)
                        {
                            f.SystemTokens = TokenizerSystemTokens.SetGroup(f.SystemTokens, group, !on);
                        }
                    });
                }
                foreach (var token in f.SystemTokens)
                {
                    Item("   " + Row(token), () => EditToken(f.SystemTokens, token));
                }
                Item("Add system token…", () =>
                {
                    if (TuiKit.Ask("Add system token", "Text", "", help: "--system-token <text>: one token, with no purpose. \\n, \\t and \\uXXXX are read as escapes.") is { Length: > 0 } text)
                    {
                        f.SystemTokens.Add(new TokenizerSystemToken { Text = Amql.Hf.TokenizerBuild.TokenizerSpec.Unescape(text) });
                    }
                });
                var missing = TokenizerSystemTokens.Purposes.Where(p => f.SystemTokens.All(t => t.Purpose != p.Name)).ToList();
                if (missing.Count > 0)
                {
                    Item("Add a purpose…", () =>
                    {
                        if (TuiKit.Choose("Add a purpose", missing.Select(p => $"{p.Name} ({p.Group}): {p.Meaning}").ToList()) is { } i)
                        {
                            f.SystemTokens = TokenizerSystemTokens.Set(f.SystemTokens, missing[i].Name, missing[i].DefaultText);
                        }
                    });
                }
                Item("Back to the defaults", () => f.SystemTokens = TokenizerSystemTokens.Defaults());
                Item("Load from file…", () => LoadSystemTokensFile(f));
            }
            var problems = TokenizerSystemTokens.Problems(f);
            string help = TokenizerSystemTokens.Guarantee + (problems.Count > 0 ? "\n" + string.Join("\n", problems) : "");
            if (TuiKit.Choose("System tokens", items, Math.Min(selected, items.Count - 1), help) is not { } index)
            {
                return;
            }
            selected = index;
            actions[index]();
        }
    }

    private static void LoadSystemTokensFile(TokenizerSettings f)
    {
        if (TuiKit.PickPath("System tokens (a JSON list of {purpose, text})", directory: false, f.SystemTokensFile) is { Length: > 0 } path)
        {
            f.SystemTokensFile = path;
        }
    }

    private static void EditToken(List<TokenizerSystemToken> list, TokenizerSystemToken token)
    {
        bool required = token.Purpose == Amql.Hf.TokenizerBuild.SystemTokens.EndOfText;
        var choices = required ? new[] { "Change the text" } : new[] { "Change the text", "Remove" };
        if (TuiKit.Choose(token.Purpose ?? "custom", choices, 0, TokenizerSystemTokens.Known(token.Purpose)?.Meaning) is not { } action)
        {
            return;
        }
        if (action == 1)
        {
            list.Remove(token);
        }
        else if (TuiKit.Ask(token.Purpose ?? "custom", "Text", TokenizerSystemTokens.Escape(token.Text)) is { } text)
        {
            token.Text = Amql.Hf.TokenizerBuild.TokenizerSpec.Unescape(text);
        }
    }

    private static void EditAddedSystemTokens(TokenizerSettings f)
    {
        var existing = f.Container.Length > 0 ? TokenizerSystemTokens.FromModel(f.Container) : null;
        if (existing is null)
        {
            TuiKit.Info("System tokens", f.Container.Length == 0
                ? "Choose the trained model first."
                : "This model's tokenizer was not generated here (it has no tokenizer_spec.json): its system tokens are not known and none can be added.");
            return;
        }
        int selected = 0;
        while (true)
        {
            var items = existing.Select(t => "   " + Row(t)).ToList();
            int firstAdded = items.Count;
            items.AddRange(f.AddedSystemTokens.Select(t => " + " + Row(t)));
            items.Add("Add system token…");
            var slots = TokenizerSystemTokens.SlotsOf(f.Container);
            var problems = TokenizerSystemTokens.Problems(f);
            string help = (slots is { } s ? $"{Math.Max(0, s.Reserved - s.UserTokens)} reserved slot(s) free; each added token takes one. " : "") +
                          "Removing or renaming a system token of a trained model is not offered: the model has learned what each means." +
                          (problems.Count > 0 ? "\n" + string.Join("\n", problems) : "");
            if (TuiKit.Choose("System tokens", items, Math.Min(selected, items.Count - 1), help) is not { } index)
            {
                return;
            }
            selected = index;
            if (index == items.Count - 1)
            {
                var missing = TokenizerSystemTokens.Purposes.Where(p => existing.Concat(f.AddedSystemTokens).All(t => t.Purpose != p.Name)).ToList();
                var kinds = missing.Select(p => $"{p.Name} ({p.Group}): {p.Meaning}").Prepend("Your own (no purpose)").ToList();
                if (TuiKit.Choose("Add system token", kinds) is not { } kind)
                {
                    continue;
                }
                var purpose = kind == 0 ? null : missing[kind - 1];
                if (TuiKit.Ask("Add system token", "Text", purpose?.DefaultText ?? "") is { Length: > 0 } text)
                {
                    f.AddedSystemTokens.Add(new TokenizerSystemToken { Purpose = purpose?.Name, Text = Amql.Hf.TokenizerBuild.TokenizerSpec.Unescape(text) });
                }
            }
            else if (index >= firstAdded)
            {
                EditToken(f.AddedSystemTokens, f.AddedSystemTokens[index - firstAdded]);
            }
        }
    }

    private async void DescribeData()
    {
        string data = Form.DataList.FirstOrDefault() ?? "";
        string info = data.Length == 0 ? "" : await Task.Run(() => TrainingData.Describe(data));
        if (data == (Form.DataList.FirstOrDefault() ?? ""))
        {
            _dataInfo = info;
            _fields.Refresh();
        }
    }

    // ── estimate, start, stop ───────────────────────────────────────────────

    private async Task EstimateAsync()
    {
        var problems = TokenizerArguments.Problems(Form, estimate: true);
        if (problems.Count > 0)
        {
            TuiKit.Info("Estimate", string.Join("\n", problems));
            return;
        }
        TuiKit.Say($"Estimating on {Form.SampleBytes >> 20} MB of the data…");
        var (result, estimate) = await TokenizerCommands.EstimateAsync(TokenizerTools.Host, Form.Clone());
        if (estimate is null)
        {
            TuiKit.ShowText("Estimate", result.Ok
                ? "The estimate printed no curve this page can read:\n\n" + result.StandardOutput
                : $"amql-cli tokenizer estimate ended with exit code {result.ExitCode?.ToString(CultureInfo.InvariantCulture) ?? "?"}:\n\n" + result.Text, wrap: true);
            return;
        }
        _estimateResult = estimate;
        TuiKit.Say(estimate.Summary());
        RefreshRun();
    }

    private async Task CheckAdjustAsync()
    {
        if (Form.Container.Length == 0)
        {
            TuiKit.Info("Check first", "Choose the trained model first.");
            return;
        }
        TuiKit.Say("Checking the model (nothing is generated or written)…");
        var problems = TokenizerArguments.Problems(Form).Where(p => !p.Contains("run a folder", StringComparison.Ordinal)).ToList();
        var (result, report) = await TokenizerCommands.ApplyAsync(TokenizerTools.Host, TokenizerArguments.CheckAdjust(Form), OnOutputLine);
        var lines = new List<string>(problems);
        if (report is not null)
        {
            lines.Add(Form.Output == TokenizerOutput.InPlace ? "The model takes a change in place; Undo will put it back." : $"The change can be written to {Form.NewModel}.");
            lines.AddRange(report.Leftovers());
        }
        else
        {
            lines.Add("amql-cli would refuse the change:");
            lines.Add(TokenizerCommands.Refusal(result));
        }
        TuiKit.ShowText("Check first", string.Join("\n", lines), wrap: true);
    }

    private void Start()
    {
        var problems = TokenizerArguments.Problems(Form);
        if (problems.Count > 0)
        {
            TuiKit.Info("Tokenizer", string.Join("\n", problems));
            return;
        }
        if (Form.Mode == TokenizerMode.Adjust && Form.Output == TokenizerOutput.InPlace &&
            !TuiKit.Confirm("Adjust in place", $"Adjust {Form.Container} in place?\n\nWhen the run finishes, {TokenizerRemapText.Rewritten(Form.Container, fresh: false)}\n\nCheck first says what would be refused or left stale, without writing anything."))
        {
            return;
        }
        _output.Text = "";
        Saved.Remember(Form);
        AppSettings.Current.Save();
        Session.Start(Form.Clone());
        BuildLive();
        _tabs.Value = _liveTab;
    }

    private void Kill()
    {
        if (Session.CanKill && TuiKit.Confirm("Stop the run",
                "End the process now, without writing the tokenizer? The merges so far stay in the run folder to resume from. " +
                "Live ▸ Stop here and Stop at the best so far finish properly.", "_Stop now", "_Keep going"))
        {
            Session.Kill();
        }
    }

    // ── live adjustments ────────────────────────────────────────────────────

    private static void Send(TokenizerControlRequest request) => TuiKit.Guard(() => Session.Send(request));

    private static bool Controllable() => Session.CanControl;

    private void BuildLive()
    {
        _live.SetFields(new Field[]
        {
            new HeaderField("Live adjustments",
                "Each is written to the run's control.json and answered between merges; the answers are below. Lowering a limit does not remove tokens already made: Roll back does."),
            new ActionField("Target size", AskTarget, "A number of tokens, or auto for the sweet spot.", () => "set  ▸") { IsEnabled = Controllable },
            new ActionField("Level", () =>
            {
                if (TuiKit.Choose("Level", TokenizerLevels.All.Select(TokenizerLevels.Title).ToList(), (int)Form.Level) is { } i)
                {
                    Send(new TokenizerControlRequest { Level = TokenizerLevels.All[i] });
                }
            }, "Changes the level from the next merge on.", () => "choose  ▸") { IsEnabled = Controllable },
            LimitField("Longest subword (bytes)", "max_token_bytes", v => new TokenizerControlRequest { MaxTokenBytes = v }),
            LimitField("Longest word (bytes)", "max_word_bytes", v => new TokenizerControlRequest { MaxWordBytes = v }),
            LimitField("Pieces a phrase", "max_words", v => new TokenizerControlRequest { MaxWords = v }),
            LimitField("Support", "support", v => new TokenizerControlRequest { Support = v }),
            new ActionField("Largest embedding share", () =>
            {
                if (TuiKit.Ask("Largest embedding share", "Share (0.3 is 30%)", Num(Form.MaxEmbeddingShare)) is { } text)
                {
                    if (Share(text) is { } problem) TuiKit.Info("Embedding share", problem);
                    else Send(new TokenizerControlRequest { MaxEmbeddingShare = double.Parse(text.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture) });
                }
            }, "max_embedding_share", () => "set  ▸") { IsEnabled = Controllable },
            new ActionField("Pause / continue", () => TuiKit.Guard(() => Session.SetPaused(Session.State != TokenizerSessionState.Paused)),
                "Holds after the current merge; continue carries on from exactly there.",
                () => Session.State == TokenizerSessionState.Paused ? "continue  ▸" : "pause  ▸") { IsEnabled = Controllable },
            new ActionField("Stop here", () => Send(new TokenizerControlRequest { Stop = "here" }), "Finish at the current size and write the tokenizer.", () => "▸")
                { IsEnabled = Controllable },
            new ActionField("Stop at the best so far", () => Send(new TokenizerControlRequest { Stop = "best" }),
                "Finish at the best size so far (the merges past it are rolled back) and write the tokenizer.", () => "▸") { IsEnabled = Controllable },
            new ActionField("Roll back to…", RollBack, "Truncate to an earlier size and continue from there.", () => "choose  ▸") { IsEnabled = Controllable },
            new ActionField("Ban token", () =>
            {
                if (TuiKit.Ask("Ban token", "Token text", "") is { Length: > 0 } text) Send(new TokenizerControlRequest { Ban = { text } });
            }, "Removed if made, with every merge built on it, and never made again.", () => "▸") { IsEnabled = Controllable },
            new ActionField("Pin token", () =>
            {
                if (TuiKit.Ask("Pin token", "Token text", "") is { Length: > 0 } text) Send(new TokenizerControlRequest { Pin = { text } });
            }, "Made into a token now, by forcing the merges that build it.", () => "▸") { IsEnabled = Controllable },
            new ActionField("Snapshot", () => Send(new TokenizerControlRequest { Snapshot = true }), "Write tokenizer.json for the current size now, and carry on.", () => "▸")
                { IsEnabled = Controllable },
            new HeaderField("Answers"),
            new InfoField("", Answers),
        });
    }

    private Field LimitField(string label, string name, Func<int, TokenizerControlRequest> request) =>
        new ActionField(label, () =>
        {
            if (TuiKit.Ask(label, label, "") is { Length: > 0 } text)
            {
                if (Whole(0)(text) is { } problem) TuiKit.Info(label, problem);
                else Send(request(I(text)));
            }
        }, name, () => "set  ▸") { IsEnabled = Controllable };

    private void AskTarget()
    {
        if (TuiKit.Ask("Target size", "Tokens, or auto", Session.Progress.Latest?.Vocab is { } v ? Num(v) : Num(Form.Vocab)) is not { Length: > 0 } text)
        {
            return;
        }
        if (string.Equals(text.Trim(), "auto", StringComparison.OrdinalIgnoreCase))
        {
            Send(new TokenizerControlRequest { Vocab = "auto" });
        }
        else if (Whole(256)(text) is { } problem)
        {
            TuiKit.Info("Target size", problem);
        }
        else
        {
            Send(new TokenizerControlRequest { Vocab = Num(I(text)) });
        }
    }

    private void RollBack()
    {
        var points = Session.Progress.Points;
        if (points.Count == 0)
        {
            TuiKit.Info("Roll back", "No points yet to roll back to.");
            return;
        }
        var shown = points.AsEnumerable().Reverse().Take(200).ToList();
        var rows = shown.Select(p => $"{p.Vocab,9:N0}  {p.BytesPerToken?.ToString("0.00", CultureInfo.CurrentCulture) ?? "–",6} bytes/token" +
                                     (p.CostRelative is { } c ? $"  compute {c:0.000}×" : "")).ToList();
        if (TuiKit.Choose("Roll back to", rows, 0, "The merges past the size chosen are removed, and the run continues from there.") is { } i)
        {
            Send(new TokenizerControlRequest { Rollback = shown[i].Vocab });
        }
    }

    private static string Answers()
    {
        if (Session.Control is not { } control)
        {
            return "(none yet)";
        }
        var lines = control.Entries.TakeLast(6).Select(e => (e.Refused ? "✗ " : e.Answer is null ? "… " : "✓ ") + e.Summary).ToList();
        if (control.QueuedDescription is { } queued)
        {
            lines.Add("… waiting to send: " + queued);
        }
        return lines.Count == 0 ? "(none yet)" : string.Join("  |  ", lines);
    }

    // ── what follows a run ──────────────────────────────────────────────────

    private void BuildResult()
    {
        var s = Session;
        var fields = new List<Field>();
        if (s.State != TokenizerSessionState.Finished || s.RunDirectory is not { } run)
        {
            fields.Add(new HeaderField("Nothing yet", "What can follow a finished run appears here: put the tokenizer in the model and pre-train, or, after an adjustment, what changed, the re-training it calls for, and Undo."));
            _result.SetFields(fields);
            return;
        }
        var record = s.Record ?? Saved.Find(run);
        if (record?.Mode == TokenizerMode.Adjust)
        {
            string container = record.ChangedContainer;
            var report = TokenizerChangeReport.Read(container);
            fields.Add(new HeaderField("What changed"));
            fields.Add(new InfoField("", () => report is null ? $"No {TokenizerChangeReport.FileName} in {container}." : report.Summary() + "."));
            if (report is not null)
            {
                foreach (var line in report.Leftovers())
                {
                    fields.Add(new InfoField("", () => line));
                }
                fields.Add(new HeaderField("Re-training", report.Recommended.Count == 0
                    ? "The report recommends no re-training: no token is new."
                    : "As amql-cli recommended: each opens the Train page with the stage's own arguments, ready to start."));
                foreach (var stage in TokenizerRecommendations.For(report, container, record.DataFiles, TrainingTools.RunsFolder))
                {
                    fields.Add(new ActionField(stage.Title, () => OpenTrain(stage.Settings), stage.Why + ". " + stage.Command, () => "set up  ▸"));
                }
                if (record.Output == TokenizerOutput.InPlace && report.Undo is not null)
                {
                    fields.Add(new ActionField("Undo", () => TuiKit.GuardAsync(() => UndoAsync(record.Container)),
                        $"Puts back the tokenizer, embedding and head the model had before (tokenizer apply --restore {report.Undo}).", () => "▸"));
                }
            }
        }
        else if (File.Exists(Path.Combine(run, TokenizerRuns.TokenizerFile)))
        {
            string target = record?.Container is { Length: > 0 } c ? c : Form.Container;
            var data = record?.DataFiles is { Count: > 0 } files ? files : Form.DataList;
            var applied = target.Length > 0 && TokenizerChangeReport.Read(target) is { } r && SameFolder(r.Tokenizer, run) ? r : null;
            fields.Add(new HeaderField("Use this tokenizer", target.Length == 0 ? "Choose the model under Settings first (New empty model… makes one)." : null));
            if (applied is not null)
            {
                fields.Add(new InfoField("", () => $"In the model: {applied.Summary()}."));
                foreach (var line in applied.Leftovers())
                {
                    fields.Add(new InfoField("", () => line));
                }
            }
            fields.Add(new ActionField("Check first", () => TuiKit.GuardAsync(() => ApplyAsync(target, run, data, dryRun: true)),
                "tokenizer apply --dry-run: what would be written, refused or left stale. Nothing is written.", () => "▸"));
            fields.Add(new ActionField("Put it in the model", () => TuiKit.GuardAsync(() => ApplyAsync(target, run, data, dryRun: false)),
                "Writes the tokenizer into the model and makes its embedding and head the new size, initialised afresh (tokenizer apply --fresh --in-place). Undo puts it back.",
                () => target.Length == 0 ? "(no model)" : Path.GetFileName(target.TrimEnd('/', '\\')) + "  ▸"));
            fields.Add(new ActionField("Start pre-training…", () => OpenTrain(TokenizerRecommendations.PreTraining(target, data, TrainingTools.RunsFolder, applied)),
                applied?.Recommended.FirstOrDefault() is { } pre ? $"Opens the Train page as amql-cli recommended: {pre.Why}. {pre.Command}" : "Opens the Train page with this model and data filled in.",
                () => "▸"));
            if (applied?.Undo is not null)
            {
                fields.Add(new ActionField("Undo", () => TuiKit.GuardAsync(() => UndoAsync(target)),
                    $"Puts back what the model had before the tokenizer went in (tokenizer apply --restore {applied.Undo}).", () => "▸"));
            }
        }
        _result.SetFields(fields);
    }

    private static bool SameFolder(string? a, string b) =>
        a is { Length: > 0 } && string.Equals(Path.GetFullPath(a).TrimEnd('/', '\\'), Path.GetFullPath(b).TrimEnd('/', '\\'),
            OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal);

    private void OpenTrain(TrainingSettings settings)
    {
        if (settings.Container.Length == 0)
        {
            TuiKit.Info("Train", "Choose the model under Settings first.");
            return;
        }
        if (_shell.Navigate("train") is TrainPageTui train)
        {
            train.Prefill(settings);
        }
    }

    private async Task ApplyAsync(string target, string run, IReadOnlyList<string> data, bool dryRun)
    {
        if (target.Length == 0)
        {
            TuiKit.Info("Put it in the model", "Choose the model under Settings first.");
            return;
        }
        if (!dryRun && !TuiKit.Confirm("Put it in the model", $"Put this tokenizer in {target}?\n\n{TokenizerRemapText.Rewritten(target, fresh: true)}"))
        {
            return;
        }
        TuiKit.Say(dryRun ? "Checking (nothing is written)…" : "Writing the tokenizer into the model…");
        var (result, report) = await TokenizerCommands.ApplyFreshAsync(TokenizerTools.Host, target, run, Form, data, dryRun, OnOutputLine);
        string text = report is not null
            ? string.Join("\n", new[] { (dryRun ? "It can go in: " : $"{target} has the tokenizer: ") + report.Summary() + "." }
                .Concat(report.Leftovers())
                .Concat(report.Recommended.Select(r => $"Stage {r.Stage}: {r.Why}.\n  {r.Command}"))
                .Append(dryRun ? "Nothing was written." : "Start pre-training… sets up the Train page as recommended; Undo puts the model back."))
            : (result.Ok ? "The report could not be read:\n\n" + result.Text : "amql-cli refused:\n\n" + TokenizerCommands.Refusal(result));
        TuiKit.ShowText(dryRun ? "Check first" : "Put it in the model", text, wrap: true);
        BuildResult();
    }

    private async Task UndoAsync(string container)
    {
        if (!TuiKit.Confirm("Undo", $"Put back {container}'s tokenizer, embedding and head as they were before this change?"))
        {
            return;
        }
        string? undo = TokenizerChangeReport.Read(container)?.Undo is { } u ? Path.GetFileName(u.TrimEnd('/', '\\')) : null;
        var result = await TokenizerCommands.RestoreAsync(TokenizerTools.Host, container, OnOutputLine, undo);
        if (!result.Ok && TokenizerCommands.RestoreNeedsForce(result) &&
            TuiKit.Confirm("Undo anyway", $"{TokenizerCommands.Refusal(result)}\n\nThe model was written to after the change (a training run on it, say). Put the old tokenizer, embedding and head back anyway? What was learnt since in those files is lost."))
        {
            result = await TokenizerCommands.RestoreAsync(TokenizerTools.Host, container, OnOutputLine, undo, force: true);
        }
        TuiKit.ShowText("Undo", result.Ok
            ? $"{container} is as it was before the change.\n\n{result.Text}"
            : $"amql-cli tokenizer apply --restore refused:\n\n{TokenizerCommands.Refusal(result)}", wrap: true);
        BuildResult();
    }

    // ── the run on screen ───────────────────────────────────────────────────

    private void OnSessionChanged()
    {
        RefreshRun();
        bool active = Session.IsActive;
        if (_wasActive != active)
        {
            if (!active)
            {
                Rename();
            }
            _fields.Refresh();
            TuiKit.GuardAsync(RefreshRunsAsync);
        }
        _wasActive = active;
        _live.Refresh();
        if (Session.State != _lastState)
        {
            var state = _lastState = Session.State;
            if (state == TokenizerSessionState.Failed)
            {
                _tabs.Value = _outputTab;
                TuiKit.ShowText("Tokenizer run failed", Session.Message ?? "amql-cli tokenizer failed.", wrap: true);
            }
            else if (state == TokenizerSessionState.Finished && _resultKey != Session.RunDirectory)
            {
                TuiKit.Say("The tokenizer is written. Result says what can follow.");
            }
        }
        string key = $"{Session.RunDirectory}|{Session.State}";
        if (key != _resultKey)
        {
            _resultKey = key;
            BuildResult();
        }
    }

    private void OnOutputLine(string line)
    {
        if (_output.Lines > 2000)
        {
            _output.Text = string.Join("\n", Session.Output);
        }
        else
        {
            _output.Text += (_output.Text.Length > 0 ? "\n" : "") + line;
        }
        _output.MoveEnd();
    }

    private void RefreshRun()
    {
        var s = Session;
        var p = s.Progress;
        bool fromRun = s.RunDirectory is not null && p.Points.Count > 0;
        IReadOnlyList<TokenizerPoint> points = fromRun ? p.Points : _estimateResult?.Points ?? (IReadOnlyList<TokenizerPoint>)Array.Empty<TokenizerPoint>();

        _status.Text = s.RunDirectory is not null ? s.Describe() : _estimateResult is not null ? "Estimate: " + _estimateResult.Summary() : "No run yet";
        _dot.Color = s.State switch
        {
            TokenizerSessionState.Running or TokenizerSessionState.Finished => TuiKit.Good,
            TokenizerSessionState.Starting or TokenizerSessionState.Paused or TokenizerSessionState.Stopping or TokenizerSessionState.Stopped => TuiKit.Warn,
            TokenizerSessionState.Failed => TuiKit.Bad,
            _ => TuiKit.Idle,
        };
        _dot.SetNeedsDraw();
        _folder.Text = s.RunDirectory ?? "Choose the data under Settings, then Estimate to see the curve, or Generate. Earlier runs are under Runs.";
        _start.Text = Adjust() ? "Adjust" : "Generate";
        _start.Enabled = !s.IsActive;
        _estimate.Enabled = !s.IsActive;
        _pause.Enabled = s.CanControl;
        _pause.Text = s.State == TokenizerSessionState.Paused ? "Continue" : "Pause";
        _kill.Enabled = s.CanKill;

        int width = Math.Max(10, _root.Viewport.Width - 40);
        TokenizerPoint? at = fromRun ? p.Latest : points.LastOrDefault(x => _estimateResult?.SweetSpot is not { } spot || x.Vocab <= spot.Vocab);
        if (at is null)
        {
            _numbers.Text = "";
            _bytesChart.Text = _costChart.Text = _shareChart.Text = _tokens.Text = "";
        }
        else
        {
            var parts = new List<string> { $"{at.Vocab:N0} tokens" };
            if (at.BytesPerToken is { } b) parts.Add($"{b:0.00} bytes/token");
            if (at.Tokens is { } t) parts.Add($"{TokenizerFormat.Count(t)} in the data");
            if (at.Params is { } prm) parts.Add($"model {TokenizerFormat.Count(prm)}" + (at.EmbeddingShare is { } sh ? $" (embedding {sh * 100:0.#}%)" : ""));
            if (at.CostRelative is { } c) parts.Add($"compute {c:0.000}×");
            if (at.TrainBytes is { } tb) parts.Add($"training {TokenizerFormat.Bytes(tb)}");
            var model = fromRun ? p.Model : _estimateResult?.Model;
            if (model?.ContextLength is { } ctx && at.BytesPerToken is { } bpt) parts.Add($"context reach {TokenizerFormat.Bytes(ctx * bpt)}");
            var best = fromRun ? p.SweetSpot ?? p.Best : _estimateResult?.SweetSpot;
            if (best is not null) parts.Add($"best {best.Vocab:N0}");
            _numbers.Text = string.Join(" · ", parts);
            _bytesChart.Text = Curve("Bytes/token", points.Select(x => x.BytesPerToken), width, "0.00");
            double? first = points.FirstOrDefault(x => x.Cost is > 0)?.Cost;
            _costChart.Text = Curve("Compute/byte", points.Select(x => x.CostRelative ?? (x.Cost is { } cc && first is > 0 ? cc / first : null)), width, "0.000") +
                              (TokenizerCurve.CostMinimum(points) is { } least ? $"  least at {least.Vocab:N0}" : "");
            _shareChart.Text = Curve("Embedding %", points.Select(x => x.EmbeddingShare * 100), width, "0.#");
            var newest = fromRun ? p.Newest.Take(10).Select(TokenizerFormat.Visible).ToList() : new List<string>();
            _tokens.Text = newest.Count > 0 ? "Newest  " + string.Join("  ", newest) : "";
        }
        _bytesChart.SetNeedsDraw();
        _costChart.SetNeedsDraw();
        _message.Text = s.Message ?? (s.Control?.Entries.LastOrDefault() is { } last ? (last.Refused ? "✗ " : last.Answer is null ? "… " : "✓ ") + last.Summary
            : p.Notes.Count > 0 ? p.Notes[^1] : "");
    }

    /// <summary>A series over the vocabulary sizes as a sparkline, with its first and last value.</summary>
    internal static string Curve(string title, IEnumerable<double?> series, int width, string format)
    {
        var values = series.Where(v => v is { } x && double.IsFinite(x)).Select(v => v!.Value).ToList();
        if (values.Count == 0)
        {
            return "";
        }
        if (values.Count > width)
        {
            var folded = new List<double>(width);
            for (int i = 0; i < width; i++)
            {
                int from = i * values.Count / width, to = Math.Max(from + 1, (i + 1) * values.Count / width);
                folded.Add(values.Skip(from).Take(to - from).Average());
            }
            values = folded;
        }
        double min = values.Min(), max = values.Max();
        double floor = max > min ? min - (max - min) / 7 : min - 1;
        string spark = TuiKit.Sparkline(values.Select(v => v - floor), values.Count, max - floor);
        return $"{title,-13} {spark}  {values[0].ToString(format, CultureInfo.CurrentCulture)} → {values[^1].ToString(format, CultureInfo.CurrentCulture)}";
    }

    // ── runs on disk ────────────────────────────────────────────────────────

    private async Task RefreshRunsAsync()
    {
        string folder = TokenizerTools.RunsFolder;
        _runs = await Task.Run(() => TokenizerRuns.List(folder));
        if (!_lookedForLiveRun)
        {
            _lookedForLiveRun = true;
            if (Session.RunDirectory is null && _runs.FirstOrDefault(r => r.State is TokenizerRunState.Running or TokenizerRunState.Paused) is { } live)
            {
                TuiKit.Guard(() => Session.Attach(live.Directory, Saved.Find(live.Directory)));
            }
        }
        int? keep = _runList.SelectedItem;
        _runRows.Clear();
        _runsFolder.Text = _runs.Count == 0 ? $"No tokenizer runs yet in {folder}" : $"{_runs.Count} tokenizer run{(_runs.Count == 1 ? "" : "s")} in {folder} · Enter shows or follows one";
        int nameWidth = Math.Clamp(_runs.Select(r => r.Name.Length).DefaultIfEmpty(10).Max() + 2, 12, 40);
        foreach (var run in _runs)
        {
            _runRows.Add("  " + TuiKit.Shorten(run.Name, nameWidth - 1).PadRight(nameWidth) + run.Summary);
        }
        if (_runRows.Count > 0)
        {
            _runList.SelectedItem = Math.Clamp(keep ?? 0, 0, _runRows.Count - 1);
        }
    }

    private TokenizerRunInfo? SelectedRun => _runList.SelectedItem is { } i && i >= 0 && i < _runs.Count ? _runs[i] : null;

    private void ShowSelected()
    {
        if (SelectedRun is not { } run || (Session.IsActive && Session.RunDirectory is { } current && ServerOptions.SamePath(current, run.Directory)))
        {
            return;
        }
        if (Session.IsActive)
        {
            TuiKit.Info("Tokenizer", "A run is going: it stays on screen until it ends.");
            return;
        }
        _output.Text = "";
        var record = Saved.Find(run.Directory);
        if (run.State is TokenizerRunState.Running or TokenizerRunState.Paused)
        {
            Session.Attach(run.Directory, record);
            BuildLive();
            _tabs.Value = _liveTab;
        }
        else
        {
            Session.Show(run.Directory, record);
        }
        TuiKit.GuardAsync(RefreshRunsAsync);
    }

    private void ResumeSelected()
    {
        if (SelectedRun is not { } run)
        {
            return;
        }
        if (!run.CanResume)
        {
            TuiKit.Info("Resume", $"{run.Name}: {run.Summary}. There is nothing to resume.");
            return;
        }
        _output.Text = "";
        Session.Resume(run.Directory, Saved.Find(run.Directory));
    }
}
