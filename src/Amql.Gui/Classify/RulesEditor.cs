#if AMQL_DESKTOP
using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Media;
using Amql.Classify;
using Condition = Amql.Classify.Condition;

namespace Amql.Gui.Classify;

/// <summary>
/// Edits a set of classification rules (<see cref="ClassifyRules"/>, a <c>*.classify.json</c>): the classifier's
/// input, the duplicates it is spared, the rules tried before and after it, what becomes of the rest, the outputs and
/// the block size. The rules
/// are checked as they change (<see cref="ClassifyRules.Validate"/> with the data's columns) and what is wrong is
/// shown in place; <see cref="CanRun"/> is false while anything is. Columns are offered wherever a template is
/// typed. The Classify page shows it inline; the Train page opens it in <see cref="RulesEditorDialog"/>.
/// The server and the model are chosen outside it (they are where the rules are run, not what they say).
/// </summary>
public sealed class RulesEditor : StackPanel
{
    private ClassifyRules _rules = new();
    private IReadOnlyList<string> _columns = [];
    private readonly List<OutputEntry> _outputs = new();
    private readonly Dictionary<object, string> _extra = new();
    private readonly TextBlock _problems = new() { TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 0, 0, 10) };
    private readonly StackPanel _body = new();
    private bool _building;

    private sealed class OutputEntry
    {
        public string Name = "";
        public OutputSpec Spec = new();
    }

    public RulesEditor()
    {
        Children.Add(_problems);
        Children.Add(_body);
        Load(new ClassifyRules(), []);
    }

    /// <summary>A rule, an output or anything else in the rules changed (the rules are already updated).</summary>
    public event Action? Changed;

    /// <summary>The rules as edited. Edits change this object; <see cref="Load"/> replaces it with a copy.</summary>
    public ClassifyRules Rules
    {
        get
        {
            SyncOutputs();
            return _rules;
        }
    }

    /// <summary>The data's columns: offered in every template and field, and what the rules are checked against.</summary>
    public IReadOnlyList<string> Columns
    {
        get => _columns;
        set
        {
            _columns = value.ToList();
            Rebuild();
        }
    }

    /// <summary>What is wrong with the rules, each a sentence; empty when they can run.</summary>
    public List<string> Problems { get; private set; } = new();

    /// <summary>True when nothing is wrong with the rules.</summary>
    public bool CanRun => Problems.Count == 0;

    /// <summary>Checks the rules again after something outside the editor changed them (the server or the model).</summary>
    public void Recheck() => Check();

    /// <summary>Shows a copy of <paramref name="rules"/>, checked against <paramref name="columns"/>.</summary>
    public void Load(ClassifyRules rules, IReadOnlyList<string> columns)
    {
        _rules = rules.Clone();
        _columns = columns.ToList();
        _outputs.Clear();
        foreach (var (name, spec) in _rules.Outputs)
        {
            _outputs.Add(new OutputEntry { Name = name, Spec = spec });
        }
        Rebuild();
    }

    // ── building ────────────────────────────────────────────────────────────

    private void Rebuild()
    {
        _building = true;
        _extra.Clear();     // the boxes that held text the rules could not take are gone with the old form
        try
        {
            _body.Children.Clear();
            _body.Children.Add(ClassifierCard());
            _body.Children.Add(DuplicatesCard());
            _body.Children.Add(RulesCard());
            _body.Children.Add(OutputsCard());
            _body.Children.Add(BlockCard());
        }
        finally
        {
            _building = false;
        }
        Check();
    }

    /// <summary>A structural change: the form is built again, then the rules are checked and Changed is raised.</summary>
    private void Restructure()
    {
        SyncOutputs();
        Rebuild();
        Changed?.Invoke();
    }

    /// <summary>A value changed in place: the rules are checked and Changed is raised.</summary>
    private void Edited()
    {
        if (_building)
        {
            return;
        }
        SyncOutputs();
        Check();
        Changed?.Invoke();
    }

    private void Check()
    {
        SyncOutputs();
        var problems = new List<string>();
        foreach (var group in _outputs.GroupBy(o => o.Name, StringComparer.Ordinal).Where(g => g.Count() > 1))
        {
            problems.Add($"Two outputs are called \"{group.Key}\": give each its own name.");
        }
        problems.AddRange(_extra.Values.Distinct());
        problems.AddRange(_rules.Validate(_columns.Count > 0 ? _columns.ToList() : null));
        Problems = problems.Distinct().ToList();
        if (Problems.Count == 0)
        {
            _problems.Text = "These rules can run.";
            _problems.SetResourceReference(TextBlock.ForegroundProperty, "GoodBrush");
        }
        else
        {
            _problems.Text = "To fix before these rules can run:" + Environment.NewLine + string.Join(Environment.NewLine, Problems.Select(p => "• " + p));
            _problems.SetResourceReference(TextBlock.ForegroundProperty, "WarnBrush");
        }
    }

    /// <summary>The outputs as listed, into the rules (in order; a repeated name keeps its first).</summary>
    private void SyncOutputs()
    {
        var outputs = new OrderedDictionary<string, OutputSpec>(StringComparer.Ordinal);
        foreach (var o in _outputs)
        {
            outputs.TryAdd(o.Name, o.Spec);
        }
        _rules.Outputs = outputs;
    }

    // ── the classifier ──────────────────────────────────────────────────────

    private FrameworkElement ClassifierCard()
    {
        var c = _rules.Classifier;
        var card = Card(out var stack);
        stack.Children.Add(Section("The classifier"));

        var kind = Combo(("Classify each row (a classifier model, /v1/classify)", "classify"),
                         ("Ask a decision model questions about each row (/v1/decisions)", "decisions"),
                         ("No classifier: sort, filter and dedupe on the columns alone", "none"));
        Select(kind, c.IsNone ? "none" : c.IsDecisions ? "decisions" : "classify");
        kind.SelectionChanged += (_, _) =>
        {
            if (_building) return;
            c.Kind = TagOf(kind) ?? "classify";
            Restructure();
        };
        stack.Children.Add(Row("Kind", kind));
        stack.Children.Add(Help(c.IsNone
            ? "No server and no model: no request is made. Duplicates, the before-rules, the rules and otherwise still sort the rows, on their columns only (a rule cannot test label, confidence, score: or answer:), and the outputs' samples, limits and held-out shares still apply."
            : c.IsDecisions
            ? "A decision model answers questions about the row (a choice, true or false, or a score). One request is made for each row; the answer to the question you choose is the row's label."
            : "A classifier model scores the row's text against its labels. The row's label is the highest score's, and its confidence that score."));

        if (c.IsNone)
        {
            return card;
        }
        if (!c.IsDecisions)
        {
            bool pair = c.Premise is not null || c.Hypothesis is not null;
            var form = Combo(("One text", "text"), ("A pair: premise and hypothesis", "pair"));
            Select(form, pair ? "pair" : "text");
            form.SelectionChanged += (_, _) =>
            {
                if (_building) return;
                if (TagOf(form) == "pair")
                {
                    c.Premise ??= c.Text ?? "";
                    c.Hypothesis ??= "";
                    c.Text = null;
                }
                else
                {
                    c.Text = c.Premise ?? ClassifyStarters.TextTemplate(_columns);
                    c.Premise = c.Hypothesis = null;
                }
                Restructure();
            };
            stack.Children.Add(Row("Input", form));
            if (pair)
            {
                stack.Children.Add(Row("Premise", TemplateBox(() => c.Premise ?? "", v => c.Premise = v, columnsOnly: true)));
                stack.Children.Add(Row("Hypothesis", TemplateBox(() => c.Hypothesis ?? "", v => c.Hypothesis = v, columnsOnly: true)));
                stack.Children.Add(Help("Each a template: {column} is the row's value of that column; {{ and }} are braces. The model scores whether the hypothesis follows from the premise."));
            }
            else
            {
                stack.Children.Add(Row("Text", TemplateBox(() => c.Text ?? "", v => c.Text = v, columnsOnly: true, lines: 3)));
                stack.Children.Add(Help("A template: {column} is the row's value of that column; {{ and }} are braces. Insert puts a column in at the cursor."));
            }
        }
        else
        {
            bool columns = c.StateColumns is not null;
            var state = Combo(("A template (the state is text)", "template"), ("Columns (the state is an object of them)", "columns"));
            Select(state, columns ? "columns" : "template");
            state.SelectionChanged += (_, _) =>
            {
                if (_building) return;
                if (TagOf(state) == "columns")
                {
                    c.StateColumns = _columns.ToList();
                    c.State = null;
                }
                else
                {
                    c.State = ClassifyStarters.TextTemplate(_columns);
                    c.StateColumns = null;
                }
                Restructure();
            };
            stack.Children.Add(Row("State", state));
            if (columns)
            {
                var boxes = new WrapPanel();
                var known = _columns.Union(c.StateColumns!).ToList();
                foreach (var col in known)
                {
                    var check = new CheckBox { Content = col, IsChecked = c.StateColumns!.Contains(col), Margin = new Thickness(0, 2, 16, 2) };
                    string name = col;
                    check.Checked += (_, _) => { if (!c.StateColumns!.Contains(name)) c.StateColumns.Add(name); Edited(); };
                    check.Unchecked += (_, _) => { c.StateColumns!.Remove(name); Edited(); };
                    boxes.Children.Add(check);
                }
                if (known.Count == 0)
                {
                    boxes.Children.Add(Caption("Add a data file to choose its columns."));
                }
                stack.Children.Add(Row("State columns", boxes));
            }
            else
            {
                stack.Children.Add(Row("State template", TemplateBox(() => c.State ?? "", v => c.State = v, columnsOnly: true, lines: 3)));
            }

            var questions = new TextBox
            {
                Text = c.Questions?.ToJsonString(new JsonSerializerOptions { WriteIndented = true }) ?? "",
                AcceptsReturn = true, TextWrapping = TextWrapping.NoWrap, MinHeight = 90, MaxHeight = 260,
                VerticalScrollBarVisibility = ScrollBarVisibility.Auto, HorizontalScrollBarVisibility = ScrollBarVisibility.Auto,
            };
            questions.SetResourceReference(Control.FontFamilyProperty, "MonoFont");
            var note = Caption("");
            var answer = new ComboBox { IsEditable = true, MinWidth = 200, HorizontalAlignment = HorizontalAlignment.Left, Text = c.Answer ?? "" };
            void FillAnswers()
            {
                string keep = answer.Text;
                answer.Items.Clear();
                foreach (var id in c.Questions?.Select(q => q.Key) ?? [])
                {
                    answer.Items.Add(id);
                }
                answer.Text = keep;
            }
            void ReadQuestions()
            {
                string text = questions.Text.Trim();
                if (text.Length == 0)
                {
                    c.Questions = null;
                    _extra.Remove(questions);
                    note.Text = "The request's questions, as JSON: an object of question id to question.";
                    return;
                }
                try
                {
                    if (JsonNode.Parse(text, documentOptions: new JsonDocumentOptions { CommentHandling = JsonCommentHandling.Skip, AllowTrailingCommas = true }) is JsonObject o)
                    {
                        c.Questions = o;
                        _extra.Remove(questions);
                        note.Text = $"Valid JSON: {o.Count} question{(o.Count == 1 ? "" : "s")} ({string.Join(", ", o.Select(q => q.Key))}).";
                    }
                    else
                    {
                        _extra[questions] = "The questions must be a JSON object of question id to question.";
                        note.Text = "Not an object: the questions are an object of question id to question.";
                    }
                }
                catch (JsonException e)
                {
                    _extra[questions] = "The questions are not valid JSON yet: " + e.Message;
                    note.Text = "Not valid JSON yet: " + e.Message;
                }
            }
            ReadQuestions();
            FillAnswers();
            questions.TextChanged += (_, _) => { ReadQuestions(); FillAnswers(); Edited(); };
            stack.Children.Add(Row("Questions", questions));
            stack.Children.Add(Help("""
                The request's questions, sent as they are. For example: {"verdict": {"type": "choice", "instructions": "Is the answer a refusal?", "criteria": {"refusal": "It declines", "answer": "It answers"}}}. A choice's label is the option chosen; true or false (noul) is true at 0.5 and over; a score's label is its level's legend.
                """));
            note.Margin = new Thickness(200, -4, 0, 8);
            stack.Children.Add(note);
            answer.AddHandler(TextBoxBase.TextChangedEvent, new TextChangedEventHandler((_, _) =>
            {
                c.Answer = answer.Text.Trim().Length == 0 ? null : answer.Text.Trim();
                Edited();
            }));
            stack.Children.Add(Row("The label is the answer to", answer));
            stack.Children.Add(Help("Which question's answer is the row's label. Every question's answer can also be tested in a rule (answer:<question>). With one question it may be left empty."));
        }

        var numbers = new WrapPanel();
        numbers.Children.Add(Small("Rows a request", c.Batch.ToString(CultureInfo.InvariantCulture), v => c.Batch = v, 1, 1024, "batch",
            enabled: !c.IsDecisions, tip: "batch: rows sent in one request (classify only; a decision model is asked one row at a time)"));
        numbers.Children.Add(Small("Requests at once", c.Concurrency.ToString(CultureInfo.InvariantCulture), v => c.Concurrency = v, 1, 64, "concurrency",
            tip: "concurrency: requests in flight together"));
        numbers.Children.Add(SmallNumber("Timeout (s)", c.TimeoutSeconds, v => c.TimeoutSeconds = v, "timeout",
            tip: "timeoutSeconds: how long one request may take"));
        numbers.Children.Add(Small("Retries", c.Retries.ToString(CultureInfo.InvariantCulture), v => c.Retries = v, 0, 20, "retries",
            tip: "retries: a request that fails for a reason that may pass (no connection, a timeout, 408, 429, a 5xx) is tried again this many times, waiting longer each time"));
        stack.Children.Add(Row("Requests", numbers));
        stack.Children.Add(Help("How the rows are sent. More rows a request and more requests at once are faster, up to what the server can take; the run's own overrides can change these without changing the rules."));
        return card;
    }

    // ── duplicates ──────────────────────────────────────────────────────────

    private FrameworkElement DuplicatesCard()
    {
        var card = Card(out var stack);
        stack.Children.Add(Section("Duplicates"));
        var d = _rules.Dedupe;
        string current = d is null ? "off" : d.Exact && d.Fuzzy.Enabled ? "both" : d.Fuzzy.Enabled ? "fuzzy" : "exact";
        var items = new List<(string, string)>
        {
            ("Classify every row", "off"),
            ("Skip rows that repeat an earlier row exactly", "exact"),
            ("Skip rows that repeat an earlier row exactly or nearly", "both"),
        };
        if (current == "fuzzy")
        {
            items.Add(("Skip rows that nearly repeat an earlier row (exact repeats are not looked for apart)", "fuzzy"));
        }
        var mode = Combo(items.ToArray());
        Select(mode, current);
        mode.SelectionChanged += (_, _) =>
        {
            if (_building) return;
            string tag = TagOf(mode) ?? "off";
            if (tag == "off")
            {
                _rules.Dedupe = null;
            }
            else
            {
                _rules.Dedupe ??= new DedupeSpec();
                _rules.Dedupe.Exact = tag != "fuzzy";
                _rules.Dedupe.Fuzzy.Enabled = tag is "both" or "fuzzy";
            }
            Restructure();
        };
        stack.Children.Add(Row("Duplicates", mode));
        stack.Children.Add(Help(d is null
            ? "Every row is sent to the classifier, however often it appears in the data."
            : "A row that repeats one read before it is not sent to the classifier and no rule is tried on it: it is counted, and dropped or written to the output below. The first of the rows that repeat each other is classified as usual."));
        if (d is null)
        {
            return card;
        }

        var compare = Combo(("Every column", "all"), ("These columns:", "fields"), ("This text:", "template"));
        Select(compare, d.Template is not null ? "template" : d.Fields.Count > 0 ? "fields" : "all");
        compare.SelectionChanged += (_, _) =>
        {
            if (_building) return;
            switch (TagOf(compare))
            {
                case "fields":
                    d.Template = null;
                    if (d.Fields.Count == 0) d.Fields = _columns.ToList();
                    break;
                case "template":
                    d.Fields = [];
                    d.Template ??= string.Join(" ", _columns.Select(c => "{" + c + "}"));
                    break;
                default:
                    d.Fields = [];
                    d.Template = null;
                    break;
            }
            Restructure();
        };
        stack.Children.Add(Row("Compared on", compare));
        if (d.Template is not null)
        {
            stack.Children.Add(Row("", TemplateBox(() => d.Template ?? "", v => d.Template = v, columnsOnly: true)));
        }
        else if (d.Fields.Count > 0)
        {
            var fields = new TextBox { Text = string.Join(", ", d.Fields),
                ToolTip = _columns.Count > 0 ? "Column names separated by commas: " + string.Join(", ", _columns) : "Column names separated by commas" };
            fields.TextChanged += (_, _) =>
            {
                d.Fields = fields.Text.Split(',').Select(f => f.Trim()).Where(f => f.Length > 0).ToList();
                if (d.Fields.Count == 0)
                {
                    _extra[fields] = "Duplicates: name at least one column to compare, or compare every column.";
                }
                else
                {
                    _extra.Remove(fields);
                }
                Edited();
            };
            stack.Children.Add(Row("", fields));
        }
        stack.Children.Add(Help("What two rows must share to be duplicates. Comparing only the columns that matter (a question and its answer, say, and not an id or a date) finds the repeats a copied record leaves."));

        var n = d.Normalise;
        var boxes = new WrapPanel();
        boxes.Children.Add(Box("Case", n.Case, v => n.Case = v, "normalise.case: \"Hello\" and \"hello\" are the same"));
        boxes.Children.Add(Box("Spacing", n.Whitespace, v => n.Whitespace = v, "normalise.whitespace: runs of spaces, tabs and new lines count as one space, and none at the ends"));
        boxes.Children.Add(Box("Punctuation", n.Punctuation, v => n.Punctuation = v, "normalise.punctuation: full stops, commas, quotes and the like are left out"));
        boxes.Children.Add(Box("Unicode forms", n.Unicode, v => n.Unicode = v, "normalise.unicode: characters written in different ways that look the same (a ligature, a full-width letter) are the same"));
        stack.Children.Add(Row("Ignore differences in", boxes));
        stack.Children.Add(Help("The text is tidied this way before it is compared; what is written is the row as read."));

        if (d.Fuzzy.Enabled)
        {
            var f = d.Fuzzy;
            var near = new WrapPanel();
            near.Children.Add(SmallNumber("Similarity", f.Threshold, v => f.Threshold = v, "fuzzy threshold",
                tip: "fuzzy.threshold: from 0.5 to 1. The share of their overlapping pieces two texts must have in common"));
            var shingle = Combo(("Pieces of words", "words"), ("Pieces of characters", "chars"));
            shingle.MinWidth = 170;
            shingle.Margin = new Thickness(0, 0, 18, 4);
            Select(shingle, f.Shingle);
            shingle.SelectionChanged += (_, _) => { if (_building) return; f.Shingle = TagOf(shingle) ?? "words"; Edited(); };
            near.Children.Add(shingle);
            near.Children.Add(Small("Piece length", f.Size.ToString(CultureInfo.InvariantCulture), v => f.Size = v, 1, 16, "shingle size",
                tip: "fuzzy.size: words (or characters) in each overlapping piece"));
            stack.Children.Add(Row("Nearly the same", near));
            stack.Children.Add(Help(
                "Two texts are cut into overlapping pieces (three words long, say) and compared on the pieces they share: 0.9 means nine in ten. " +
                "Pieces of words suit sentences; pieces of characters (about five long) suit short text, names and text with typing errors. " +
                "The similarity is an estimate: pairs a little either side of the threshold can go either way, pairs well above it are found."));
        }

        var output = new ComboBox { MinWidth = 220, HorizontalAlignment = HorizontalAlignment.Left };
        output.Items.Add(new ComboBoxItem { Content = "Drop them (count them only)", Tag = "" });
        foreach (var o in _outputs)
        {
            output.Items.Add(new ComboBoxItem { Content = "Write them to " + o.Name, Tag = o.Name });
        }
        if (d.Output is { Length: > 0 } named && _outputs.All(o => o.Name != named))
        {
            output.Items.Add(new ComboBoxItem { Content = $"Write them to {named} (no such output)", Tag = named });
        }
        Select(output, d.Output ?? "");
        output.SelectionChanged += (_, _) =>
        {
            if (_building) return;
            string tag = TagOf(output) ?? "";
            d.Output = tag.Length == 0 ? null : tag;
            Edited();
        };
        stack.Children.Add(Row("Duplicates are", output));
        stack.Children.Add(Help("An output for duplicates holds each one with what it repeats: duplicateOf (the input and row, from 0), duplicateKind (exact or fuzzy) and similarity. Its record can use these three. It cannot be one the trainer learns from."));

        stack.Children.Add(Row("Memory", Small("Megabytes", d.MemoryMegabytes.ToString(CultureInfo.InvariantCulture), v => d.MemoryMegabytes = v, 1, 1048576, "memory",
            tip: "memoryMegabytes: what the run may hold in memory to find duplicates")));
        stack.Children.Add(Help("What the run keeps in memory to remember the rows it has seen. Past it, the rest is kept in the run's folder (dedupe/) and looked up there: slower, never wrong. A quarter of it is a filter that answers most rows at once; the rest holds about 40 bytes a row for exact repeats, and about 100 more for near ones (whose signatures, 136 bytes a row, are on disk). It can be changed when a run is resumed."));
        return card;
    }

    private CheckBox Box(string text, bool value, Action<bool> set, string tip)
    {
        var box = new CheckBox { Content = text, IsChecked = value, ToolTip = tip, Margin = new Thickness(0, 0, 18, 4) };
        box.Checked += (_, _) => { set(true); Edited(); };
        box.Unchecked += (_, _) => { set(false); Edited(); };
        return box;
    }

    // ── rules ───────────────────────────────────────────────────────────────

    private FrameworkElement RulesCard()
    {
        var card = Card(out var stack);
        stack.Children.Add(Section("Rules"));
        stack.Children.Add(Caption("Each row is decided by the first rule that matches it. A rule's conditions test the row's columns and the classifier's decision; its outcome is the output the row is written to, or dropping it."));

        stack.Children.Add(SubSection("Before the classifier",
            "Tried first, on the columns alone. A row one of these decides is not sent to the classifier (for example, drop rows with an empty answer)."));
        AddRuleList(stack, _rules.Before, before: true);

        bool none = _rules.Classifier.IsNone;
        stack.Children.Add(SubSection(none ? "Then" : "After the classifier", none
            ? "Tried in order on the columns (no classifier is asked): a column's value, or its length as chars:<column>, words:<column> or lines:<column>."
            : "Tried in order on the decision: label, confidence, score:<label> (classify) or answer:<question> (decisions), and the columns, or their length as chars:<column>, words:<column> or lines:<column>."));
        AddRuleList(stack, _rules.Rules, before: false);

        stack.Children.Add(SubSection("Otherwise", "What becomes of a row no rule decides."));
        stack.Children.Add(OutcomeEditor(_rules.Otherwise, decisionFields: !none));
        return card;
    }

    private void AddRuleList(StackPanel stack, List<RuleSpec> list, bool before)
    {
        for (int i = 0; i < list.Count; i++)
        {
            stack.Children.Add(RuleEditor(list, i, before));
        }
        var add = new Button { Content = before ? "Add a before-rule" : "Add a rule", HorizontalAlignment = HorizontalAlignment.Left, Margin = new Thickness(0, 4, 0, 10) };
        add.Click += (_, _) =>
        {
            list.Add(new RuleSpec
            {
                Name = before ? $"before {list.Count + 1}" : $"rule {list.Count + 1}",
                When = new ConditionGroup { Conditions = { new Condition { Field = ColumnsOnly(before) ? _columns.FirstOrDefault() ?? "" : "label", Op = before ? "empty" : "equals" } } },
                Then = new RuleOutcome { Output = before ? null : _outputs.FirstOrDefault()?.Name },
            });
            Restructure();
        };
        stack.Children.Add(add);
    }

    private FrameworkElement RuleEditor(List<RuleSpec> list, int index, bool before)
    {
        var rule = list[index];
        rule.When ??= new ConditionGroup();
        var border = new Border
        {
            BorderThickness = new Thickness(1), CornerRadius = new CornerRadius(4), Padding = new Thickness(10, 8, 10, 8), Margin = new Thickness(0, 4, 0, 4),
        };
        border.SetResourceReference(Border.BorderBrushProperty, "CardStrokeColorDefaultBrush");
        var stack = new StackPanel();
        border.Child = stack;

        var head = new DockPanel { Margin = new Thickness(0, 0, 0, 6) };
        var tools = new StackPanel { Orientation = Orientation.Horizontal };
        DockPanel.SetDock(tools, Dock.Right);
        tools.Children.Add(SmallButton("Up", "Try this rule earlier", index > 0, () => { (list[index - 1], list[index]) = (list[index], list[index - 1]); Restructure(); }));
        tools.Children.Add(SmallButton("Down", "Try this rule later", index < list.Count - 1, () => { (list[index + 1], list[index]) = (list[index], list[index + 1]); Restructure(); }));
        tools.Children.Add(SmallButton("Remove", "Remove this rule", true, () => { list.RemoveAt(index); Restructure(); }));
        head.Children.Add(tools);
        var name = new TextBox { Text = rule.Name ?? "", Width = 220, ToolTip = "The rule's name: shown in the preview and in messages" };
        name.TextChanged += (_, _) => { rule.Name = name.Text.Trim().Length == 0 ? null : name.Text; Edited(); };
        var mode = Combo(("when all of these hold", "all"), ("when any of these holds", "any"));
        mode.MinWidth = 200;
        mode.Margin = new Thickness(8, 0, 0, 0);
        Select(mode, rule.When.Any ? "any" : "all");
        mode.SelectionChanged += (_, _) => { if (_building) return; rule.When!.Any = TagOf(mode) == "any"; Edited(); };
        var headLeft = new StackPanel { Orientation = Orientation.Horizontal };
        headLeft.Children.Add(name);
        headLeft.Children.Add(mode);
        head.Children.Add(headLeft);
        stack.Children.Add(head);

        var conditions = rule.When.Conditions;
        for (int i = 0; i < conditions.Count; i++)
        {
            stack.Children.Add(ConditionEditor(conditions, i, before));
        }
        if (conditions.Count == 0)
        {
            stack.Children.Add(Caption("No conditions: the rule matches every row it is tried on."));
        }
        var addCondition = new Button { Content = "Add a condition", HorizontalAlignment = HorizontalAlignment.Left, Margin = new Thickness(0, 4, 0, 6) };
        addCondition.Click += (_, _) =>
        {
            conditions.Add(new Condition { Field = ColumnsOnly(before) ? _columns.FirstOrDefault() ?? "" : "confidence", Op = ColumnsOnly(before) ? "equals" : ">=" });
            Restructure();
        };
        stack.Children.Add(addCondition);
        var then = new DockPanel();
        var thenLabel = new TextBlock { Text = "Then", Width = 60, VerticalAlignment = VerticalAlignment.Top, Margin = new Thickness(0, 4, 0, 0) };
        DockPanel.SetDock(thenLabel, Dock.Left);
        then.Children.Add(thenLabel);
        then.Children.Add(OutcomeEditor(rule.Then, decisionFields: !ColumnsOnly(before)));
        stack.Children.Add(then);
        return border;
    }

    /// <summary>True when a rule sees the columns only: a before-rule, or any rule when no classifier is asked.</summary>
    private bool ColumnsOnly(bool before) => before || _rules.Classifier.IsNone;

    /// <summary>The fields a condition can test: the columns, their lengths, then the decision's.</summary>
    private List<string> ConditionFields(bool before)
    {
        var fields = new List<string>();
        foreach (var col in _columns)
        {
            fields.Add(col is "label" or "confidence" || RuleEngine.IsDecisionField(col) || RuleEngine.MeasureOf(col) is not null ? "column:" + col : col);
        }
        foreach (var measure in RuleEngine.Measures)
        {
            foreach (var col in _columns)
            {
                fields.Add(measure + ":" + col);
            }
        }
        if (!ColumnsOnly(before))
        {
            fields.Add("label");
            fields.Add("confidence");
            if (_rules.Classifier.IsDecisions)
            {
                fields.AddRange(_rules.Classifier.Questions?.Select(q => "answer:" + q.Key) ?? []);
            }
            else
            {
                fields.Add("score:");
            }
        }
        return fields;
    }

    private FrameworkElement ConditionEditor(List<Condition> list, int index, bool before)
    {
        var cond = list[index];
        var row = new DockPanel { Margin = new Thickness(0, 2, 0, 2) };
        var remove = SmallButton("✕", "Remove this condition", true, () => { list.RemoveAt(index); Restructure(); });
        DockPanel.SetDock(remove, Dock.Right);
        row.Children.Add(remove);

        var field = new ComboBox { IsEditable = true, Width = 200, Text = cond.Field,
            ToolTip = before ? "A column, or chars:, words: or lines: and a column for its length (before-rules see the columns only)"
                : ColumnsOnly(before) ? "A column, or chars:, words: or lines: and a column for its length (no classifier is asked)"
                : "A column, chars:/words:/lines: and a column for its length, label, confidence, score:<label> (classify) or answer:<question> (decisions)" };
        foreach (var f in ConditionFields(before))
        {
            field.Items.Add(f);
        }
        field.Text = cond.Field;
        field.AddHandler(TextBoxBase.TextChangedEvent, new TextChangedEventHandler((_, _) => { cond.Field = field.Text.Trim(); Edited(); }));
        DockPanel.SetDock(field, Dock.Left);
        row.Children.Add(field);

        var op = new ComboBox { Width = 110, Margin = new Thickness(6, 0, 0, 0) };
        foreach (var o in Condition.Operators)
        {
            op.Items.Add(o);
        }
        op.SelectedItem = Condition.Operators.Contains(cond.Op) ? cond.Op : null;
        DockPanel.SetDock(op, Dock.Left);
        row.Children.Add(op);

        var value = new TextBox { Text = ValueText(cond.Value), Margin = new Thickness(6, 0, 0, 0) };
        void ShowValue()
        {
            bool needs = cond.Op is not ("empty" or "not-empty");
            value.Visibility = needs ? Visibility.Visible : Visibility.Hidden;
            value.ToolTip = cond.Op switch
            {
                "in" => "Values separated by commas: the field must equal one of them",
                "matches" => "A regular expression (case is ignored)",
                "not-matches" => "A regular expression (case is ignored): the rule holds when the field does not match it",
                ">" or ">=" or "<" or "<=" => "A number",
                _ => "Text (case is ignored), or a number",
            };
        }
        op.SelectionChanged += (_, _) =>
        {
            if (_building) return;
            cond.Op = op.SelectedItem as string ?? "equals";
            cond.Value = ParseValue(value.Text, cond.Op);
            ShowValue();
            Edited();
        };
        value.TextChanged += (_, _) => { cond.Value = ParseValue(value.Text, cond.Op); Edited(); };
        ShowValue();
        row.Children.Add(value);
        return row;
    }

    private static string ValueText(JsonNode? value) => value switch
    {
        null => "",
        JsonArray a => string.Join(", ", a.Select(v => v is JsonValue jv && jv.TryGetValue(out string? s) ? s : v?.ToJsonString() ?? "")),
        JsonValue v when v.TryGetValue(out string? s) => s,
        _ => value.ToJsonString(),
    };

    /// <summary>The value as the rules file holds it: a list for <c>in</c>, a number for the comparisons when it is one, else text.</summary>
    internal static JsonNode? ParseValue(string text, string op)
    {
        string t = text.Trim();
        switch (op)
        {
            case "empty" or "not-empty":
                return null;
            case "in":
                return new JsonArray(t.Split(',').Select(s => s.Trim()).Where(s => s.Length > 0).Select(s => (JsonNode?)JsonValue.Create(s)).ToArray());
            case ">" or ">=" or "<" or "<=":
                return double.TryParse(t, NumberStyles.Float, CultureInfo.InvariantCulture, out double d) ? JsonValue.Create(d) : t.Length == 0 ? null : JsonValue.Create(t);
            default:
                return t.Length == 0 ? JsonValue.Create("") : JsonValue.Create(text);
        }
    }

    /// <summary>Where the row goes (an output, or nowhere) and the columns the rule sets.</summary>
    private FrameworkElement OutcomeEditor(RuleOutcome outcome, bool decisionFields)
    {
        var stack = new StackPanel();
        var output = new ComboBox { MinWidth = 220, HorizontalAlignment = HorizontalAlignment.Left };
        output.Items.Add(new ComboBoxItem { Content = "Drop the row", Tag = "" });
        foreach (var o in _outputs)
        {
            output.Items.Add(new ComboBoxItem { Content = "Write it to " + o.Name, Tag = o.Name });
        }
        if (outcome.Output is { Length: > 0 } current && _outputs.All(o => o.Name != current))
        {
            output.Items.Add(new ComboBoxItem { Content = $"Write it to {current} (no such output)", Tag = current });
        }
        Select(output, outcome.Output ?? "");
        output.SelectionChanged += (_, _) =>
        {
            if (_building) return;
            string tag = TagOf(output) ?? "";
            outcome.Output = tag.Length == 0 ? null : tag;
            Edited();
        };
        stack.Children.Add(output);

        var set = outcome.Set;
        if (set is { Count: > 0 })
        {
            var keys = set.Keys.ToList();
            foreach (var key in keys)
            {
                stack.Children.Add(PairEditor("Set", key, set[key],
                    (oldName, newName, template) => Rename(outcome.Set!, oldName, newName, template),
                    () => { outcome.Set!.Remove(key); if (outcome.Set.Count == 0) outcome.Set = null; Restructure(); },
                    decisionFields));
            }
        }
        var addSet = new Button { Content = "Set a column", HorizontalAlignment = HorizontalAlignment.Left, Margin = new Thickness(0, 4, 0, 0),
            ToolTip = "Add or replace a column of the row before it is written (a template)" };
        addSet.Click += (_, _) =>
        {
            outcome.Set ??= new OrderedDictionary<string, string>(StringComparer.Ordinal);
            string name = Free(outcome.Set.Keys, "column");
            outcome.Set[name] = "";
            Restructure();
        };
        stack.Children.Add(addSet);
        return stack;
    }

    private static string Free(IEnumerable<string> taken, string stem)
    {
        var set = taken.ToHashSet(StringComparer.Ordinal);
        string name = stem;
        for (int n = 2; set.Contains(name); n++)
        {
            name = $"{stem}{n}";
        }
        return name;
    }

    /// <summary>Changes one entry of an ordered map in place: a new name keeps its place.</summary>
    private static void Rename(OrderedDictionary<string, string> map, string oldName, string newName, string template)
    {
        if (oldName == newName)
        {
            map[oldName] = template;
            return;
        }
        var entries = map.ToList();
        map.Clear();
        foreach (var (k, v) in entries)
        {
            if (k == oldName)
            {
                map.TryAdd(newName, template);
            }
            else
            {
                map.TryAdd(k, v);
            }
        }
    }

    /// <summary>A name and a template on one line, with Insert and remove.</summary>
    private FrameworkElement PairEditor(string label, string name, string template, Action<string, string, string> changed, Action remove, bool decisionFields)
    {
        var row = new DockPanel { Margin = new Thickness(0, 2, 0, 2) };
        var text = new TextBlock { Text = label, Width = 40, VerticalAlignment = VerticalAlignment.Center };
        DockPanel.SetDock(text, Dock.Left);
        row.Children.Add(text);
        var removeButton = SmallButton("✕", "Remove", true, remove);
        DockPanel.SetDock(removeButton, Dock.Right);
        row.Children.Add(removeButton);
        var nameBox = new TextBox { Text = name, Width = 150, ToolTip = "The field's name" };
        DockPanel.SetDock(nameBox, Dock.Left);
        row.Children.Add(nameBox);
        var eq = new TextBlock { Text = "=", Margin = new Thickness(6, 0, 6, 0), VerticalAlignment = VerticalAlignment.Center };
        DockPanel.SetDock(eq, Dock.Left);
        row.Children.Add(eq);
        string current = name;
        var templateBox = new TextBox { Text = template, ToolTip = "A template: {column}, {label}, {confidence}…" };
        templateBox.SetResourceReference(Control.FontFamilyProperty, "MonoFont");
        var insert = InsertButton(templateBox, decisionFields);
        DockPanel.SetDock(insert, Dock.Right);
        row.Children.Add(insert);
        row.Children.Add(templateBox);
        templateBox.TextChanged += (_, _) => { changed(current, current, templateBox.Text); Edited(); };
        nameBox.LostFocus += (_, _) =>
        {
            string next = nameBox.Text.Trim();
            if (next.Length == 0 || next == current)
            {
                nameBox.Text = current;
                return;
            }
            changed(current, next, templateBox.Text);
            current = next;
            Edited();
        };
        return row;
    }

    // ── outputs ─────────────────────────────────────────────────────────────

    private FrameworkElement OutputsCard()
    {
        var card = Card(out var stack);
        stack.Children.Add(Section("Outputs"));
        stack.Children.Add(Caption("Each output is a folder of blocks (part-000000.jsonl, part-000001…) in the run's folder. Rows the classifier could not decide go to failed/, with the reason."));
        for (int i = 0; i < _outputs.Count; i++)
        {
            stack.Children.Add(OutputEditor(i));
        }
        var add = new Button { Content = "Add an output", HorizontalAlignment = HorizontalAlignment.Left, Margin = new Thickness(0, 6, 0, 0) };
        add.Click += (_, _) =>
        {
            _outputs.Add(new OutputEntry { Name = Free(_outputs.Select(o => o.Name), "output"), Spec = new OutputSpec() });
            Restructure();
        };
        stack.Children.Add(add);
        return card;
    }

    private FrameworkElement OutputEditor(int index)
    {
        var entry = _outputs[index];
        var spec = entry.Spec;
        var border = new Border { BorderThickness = new Thickness(1), CornerRadius = new CornerRadius(4), Padding = new Thickness(10, 8, 10, 8), Margin = new Thickness(0, 4, 0, 4) };
        border.SetResourceReference(Border.BorderBrushProperty, "CardStrokeColorDefaultBrush");
        var stack = new StackPanel();
        border.Child = stack;

        var head = new DockPanel { Margin = new Thickness(0, 0, 0, 6) };
        var tools = new StackPanel { Orientation = Orientation.Horizontal };
        DockPanel.SetDock(tools, Dock.Right);
        tools.Children.Add(SmallButton("Up", "List this output earlier", index > 0, () => { (_outputs[index - 1], _outputs[index]) = (_outputs[index], _outputs[index - 1]); Restructure(); }));
        tools.Children.Add(SmallButton("Down", "List this output later", index < _outputs.Count - 1, () => { (_outputs[index + 1], _outputs[index]) = (_outputs[index], _outputs[index + 1]); Restructure(); }));
        tools.Children.Add(SmallButton("Remove", "Remove this output (rules that wrote to it then name an output that is not there)", true, () => { _outputs.RemoveAt(index); Restructure(); }));
        head.Children.Add(tools);
        var left = new StackPanel { Orientation = Orientation.Horizontal };
        var name = new TextBox { Text = entry.Name, Width = 180, ToolTip = "The output's name: its folder in the run's folder" };
        name.LostFocus += (_, _) =>
        {
            string next = name.Text.Trim();
            if (next.Length == 0 || next == entry.Name)
            {
                name.Text = entry.Name;
                return;
            }
            string old = entry.Name;
            entry.Name = next;
            // Rules that wrote to it follow the new name.
            foreach (var rule in _rules.Before.Concat(_rules.Rules))
            {
                if (rule.Then.Output == old) rule.Then.Output = next;
            }
            if (_rules.Otherwise.Output == old) _rules.Otherwise.Output = next;
            if (_rules.Dedupe is { } dedupe && dedupe.Output == old) dedupe.Output = next;
            Restructure();
        };
        left.Children.Add(name);
        var format = Combo(("JSON lines (.jsonl)", "jsonl"), ("CSV (.csv)", "csv"));
        format.MinWidth = 160;
        format.Margin = new Thickness(8, 0, 0, 0);
        Select(format, spec.Format);
        format.SelectionChanged += (_, _) => { if (_building) return; spec.Format = TagOf(format) ?? "jsonl"; Edited(); };
        left.Children.Add(format);
        var train = new CheckBox { Content = "Train on it", IsChecked = spec.Train, Margin = new Thickness(12, 0, 0, 0), VerticalAlignment = VerticalAlignment.Center,
            ToolTip = "Marks the rows a run during training learns from, and offers Train on this for a finished run. Its record must give text, or prompt and completion." };
        train.Checked += (_, _) => { spec.Train = true; Edited(); };
        train.Unchecked += (_, _) => { spec.Train = false; Edited(); };
        left.Children.Add(train);
        head.Children.Add(left);
        stack.Children.Add(head);

        var record = Combo(("Every column, then label and confidence", "all"), ("These fields:", "fields"));
        record.MinWidth = 280;
        record.HorizontalAlignment = HorizontalAlignment.Left;
        Select(record, spec.Record is null ? "all" : "fields");
        record.SelectionChanged += (_, _) =>
        {
            if (_building) return;
            if (TagOf(record) == "fields")
            {
                spec.Record = spec.Train
                    ? new OrderedDictionary<string, string>(StringComparer.Ordinal) { ["text"] = _rules.Classifier.Text ?? ClassifyStarters.TextTemplate(_columns) }
                    : new OrderedDictionary<string, string>(_columns.Select(c => new KeyValuePair<string, string>(c, "{" + c + "}")), StringComparer.Ordinal);
                if (spec.Record.Count == 0) spec.Record["text"] = "";
            }
            else
            {
                spec.Record = null;
            }
            Restructure();
        };
        var recordRow = new DockPanel();
        var recordLabel = new TextBlock { Text = "Each row is written as", VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(0, 0, 8, 0) };
        DockPanel.SetDock(recordLabel, Dock.Left);
        recordRow.Children.Add(recordLabel);
        recordRow.Children.Add(record);
        stack.Children.Add(recordRow);
        if (spec.Record is { } map)
        {
            foreach (var key in map.Keys.ToList())
            {
                stack.Children.Add(PairEditor("", key, map[key],
                    (oldName, newName, template) => Rename(map, oldName, newName, template),
                    () => { map.Remove(key); Restructure(); },
                    decisionFields: !_rules.Classifier.IsNone));
            }
            var addField = new Button { Content = "Add a field", HorizontalAlignment = HorizontalAlignment.Left, Margin = new Thickness(40, 4, 0, 0) };
            addField.Click += (_, _) => { map[Free(map.Keys, "field")] = ""; Restructure(); };
            stack.Children.Add(addField);
            if (spec.Train)
            {
                stack.Children.Add(Caption("To train on it, the record gives text, or prompt and completion: the trainer reads these fields."));
            }
        }

        // Its share, limit and held-out rows (empty: none of these).
        var shares = new WrapPanel { Margin = new Thickness(0, 6, 0, 0) };
        shares.Children.Add(Optional("Keep a share", spec.Sample, v => spec.Sample = v, whole: false,
            "sample: the share of the rows sent here that is kept (0.1 keeps one in ten), chosen by a hash of the row so the same rows are kept every run; empty keeps every row"));
        shares.Children.Add(Optional("At most", spec.Limit, v => spec.Limit = v is { } n ? (long)n : null, whole: true,
            "limit: the most rows this output takes (with its held-out rows); later rows for it are dropped and counted. When every output has a limit and is full, the run finishes without reading the rest"));
        var by = new TextBox { Text = string.Join(", ", spec.HeldOut?.By ?? []), Width = 200, IsEnabled = spec.HeldOut is not null,
            ToolTip = "heldOut.by: the columns that decide the side, separated by commas: rows with the same values in them are held out together. Empty: the columns compared for duplicates, or every column" };
        List<string> ByColumns() => by.Text.Split(',').Select(x => x.Trim()).Where(x => x.Length > 0).ToList();
        shares.Children.Add(Optional("Hold out", spec.HeldOut?.Share, v =>
        {
            if (v is { } share)
            {
                spec.HeldOut ??= new HeldOutSpec { By = ByColumns() };
                spec.HeldOut.Share = share;
            }
            else
            {
                spec.HeldOut = null;
            }
            by.IsEnabled = spec.HeldOut is not null;
        }, whole: false, $"heldOut.share: a share of the rows written to {entry.Name}{OutputSpec.HeldOutSuffix}/ instead, for checking a training run (0.02 is one in fifty); empty holds none out"));
        by.TextChanged += (_, _) =>
        {
            if (spec.HeldOut is { } held)
            {
                held.By = ByColumns();
                Edited();
            }
        };
        var byPanel = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 0, 18, 4) };
        byPanel.Children.Add(new TextBlock { Text = "by", VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(0, 0, 6, 0) });
        byPanel.Children.Add(by);
        shares.Children.Add(byPanel);
        stack.Children.Add(shares);
        stack.Children.Add(Help($"Empty boxes keep every row, with no limit and nothing held out. Held-out rows go to {entry.Name}{OutputSpec.HeldOutSuffix}/, in the same format and record, and are never trained on; rows that share the \"by\" columns' values land on the same side, so near-identical rows cannot sit on both. The share kept is chosen first, then the limit, then the held-out share."));
        return border;
    }

    /// <summary>A box for a number that may be left empty (null).</summary>
    private FrameworkElement Optional(string label, double? value, Action<double?> set, bool whole, string tip)
    {
        var panel = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 0, 18, 4) };
        panel.Children.Add(new TextBlock { Text = label, VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(0, 0, 6, 0) });
        var box = new TextBox { Text = value?.ToString(whole ? "0" : "0.####", CultureInfo.InvariantCulture) ?? "", Width = 80, ToolTip = tip };
        box.TextChanged += (_, _) =>
        {
            string t = box.Text.Trim();
            if (t.Length == 0)
            {
                _extra.Remove(box);
                set(null);
            }
            else if (double.TryParse(t, NumberStyles.Float, CultureInfo.InvariantCulture, out double v) && double.IsFinite(v) && (!whole || v == Math.Floor(v)))
            {
                _extra.Remove(box);
                set(v);
            }
            else
            {
                _extra[box] = $"{label}: '{t}' is not {(whole ? "a whole number" : "a number")}; leave it empty for none.";
            }
            Edited();
        };
        panel.Children.Add(box);
        return panel;
    }

    // ── blocks ──────────────────────────────────────────────────────────────

    private FrameworkElement BlockCard()
    {
        var card = Card(out var stack);
        stack.Children.Add(Section("Blocks"));
        var numbers = new WrapPanel();
        numbers.Children.Add(Small("Rows", _rules.Block.Rows.ToString(CultureInfo.InvariantCulture), v => _rules.Block.Rows = v, 1, int.MaxValue, "block rows",
            tip: "block.rows: a block is closed at this many rows"));
        numbers.Children.Add(SmallNumber("Megabytes", _rules.Block.Megabytes, v => _rules.Block.Megabytes = v, "block megabytes",
            tip: "block.megabytes: or at this size, whichever comes first"));
        stack.Children.Add(Row("Close a block at", numbers));
        stack.Children.Add(Help("Each output is written in blocks, closed at this many rows or this size, whichever comes first. A closed block is never written again, so blocks can be used while a run goes on."));
        return card;
    }

    // ── small parts ─────────────────────────────────────────────────────────

    /// <summary>A template box with Insert (the columns, and for set and record templates the decision's fields).</summary>
    private FrameworkElement TemplateBox(Func<string> get, Action<string> set, bool columnsOnly, int lines = 1)
    {
        var box = new TextBox { Text = get(), AcceptsReturn = lines > 1, TextWrapping = TextWrapping.Wrap, MinHeight = lines > 1 ? 54 : 0 };
        box.SetResourceReference(Control.FontFamilyProperty, "MonoFont");
        box.TextChanged += (_, _) => { set(box.Text); Edited(); };
        var row = new DockPanel();
        var insert = InsertButton(box, !columnsOnly);
        DockPanel.SetDock(insert, Dock.Right);
        row.Children.Add(insert);
        row.Children.Add(box);
        return row;
    }

    private Button InsertButton(TextBox target, bool decisionFields)
    {
        var button = new Button { Content = "Insert ▾", Margin = new Thickness(6, 0, 0, 0), VerticalAlignment = VerticalAlignment.Top,
            ToolTip = "Put a column (or the decision's label or confidence) in at the cursor" };
        button.Click += (_, _) =>
        {
            var menu = new ContextMenu { PlacementTarget = button, Placement = PlacementMode.Bottom };
            var fields = _columns.ToList();
            if (decisionFields)
            {
                fields.Add("label");
                fields.Add("confidence");
                if (_rules.Classifier.IsDecisions)
                {
                    fields.AddRange(_rules.Classifier.Questions?.Select(q => "answer:" + q.Key) ?? []);
                }
            }
            if (fields.Count == 0)
            {
                menu.Items.Add(new MenuItem { Header = "Add a data file to see its columns", IsEnabled = false });
            }
            foreach (var f in fields)
            {
                var item = new MenuItem { Header = "{" + f + "}" };
                string field = f;
                item.Click += (_, _) =>
                {
                    int at = target.CaretIndex;
                    string text = "{" + field + "}";
                    target.Text = target.Text.Insert(Math.Clamp(at, 0, target.Text.Length), text);
                    target.CaretIndex = at + text.Length;
                    target.Focus();
                };
                menu.Items.Add(item);
            }
            menu.IsOpen = true;
        };
        return button;
    }

    private FrameworkElement Small(string label, string value, Action<int> set, int min, int max, string what, bool enabled = true, string? tip = null)
    {
        var panel = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 0, 18, 4) };
        panel.Children.Add(new TextBlock { Text = label, VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(0, 0, 6, 0) });
        var box = new TextBox { Text = value, Width = 80, IsEnabled = enabled, ToolTip = tip };
        box.TextChanged += (_, _) =>
        {
            if (int.TryParse(box.Text.Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out int v) && v >= min && v <= max)
            {
                _extra.Remove(box);
                set(v);
            }
            else
            {
                _extra[box] = $"{label}: '{box.Text.Trim()}' is not a whole number from {min} to {max}.";
            }
            Edited();
        };
        panel.Children.Add(box);
        return panel;
    }

    private FrameworkElement SmallNumber(string label, double value, Action<double> set, string what, string? tip = null)
    {
        var panel = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 0, 18, 4) };
        panel.Children.Add(new TextBlock { Text = label, VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(0, 0, 6, 0) });
        var box = new TextBox { Text = value.ToString("0.###", CultureInfo.InvariantCulture), Width = 80, ToolTip = tip };
        box.TextChanged += (_, _) =>
        {
            if (double.TryParse(box.Text.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out double v) && double.IsFinite(v) && v > 0)
            {
                _extra.Remove(box);
                set(v);
            }
            else
            {
                _extra[box] = $"{label}: '{box.Text.Trim()}' is not a number more than 0.";
            }
            Edited();
        };
        panel.Children.Add(box);
        return panel;
    }

    private static Button SmallButton(string text, string tip, bool enabled, Action click)
    {
        var b = new Button { Content = text, ToolTip = tip, IsEnabled = enabled, Margin = new Thickness(4, 0, 0, 0), Padding = new Thickness(8, 2, 8, 2), VerticalAlignment = VerticalAlignment.Top };
        b.Click += (_, _) => click();
        return b;
    }

    private static ComboBox Combo(params (string Text, string Tag)[] items)
    {
        var box = new ComboBox { MinWidth = 320, HorizontalAlignment = HorizontalAlignment.Left };
        foreach (var (text, tag) in items)
        {
            box.Items.Add(new ComboBoxItem { Content = text, Tag = tag });
        }
        return box;
    }

    private static void Select(ComboBox box, string tag) =>
        box.SelectedItem = box.Items.OfType<ComboBoxItem>().FirstOrDefault(i => (string)i.Tag == tag) ?? (box.Items.Count > 0 ? box.Items[0] : null);

    private static string? TagOf(ComboBox box) => (box.SelectedItem as ComboBoxItem)?.Tag as string;

    private static T Styled<T>(T element, string style) where T : FrameworkElement
    {
        element.SetResourceReference(StyleProperty, style);
        return element;
    }

    private static Border Card(out StackPanel inner)
    {
        inner = new StackPanel();
        return Styled(new Border { Child = inner }, "Card");
    }

    private static TextBlock Section(string text) => Styled(new TextBlock { Text = text }, "SectionTitle");

    private static FrameworkElement SubSection(string title, string help)
    {
        var stack = new StackPanel { Margin = new Thickness(0, 10, 0, 2) };
        stack.Children.Add(new TextBlock { Text = title, FontWeight = FontWeights.SemiBold });
        stack.Children.Add(Caption(help));
        return stack;
    }

    private static TextBlock Caption(string text) => Styled(new TextBlock { Text = text, TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 0, 0, 6) }, "Caption");

    private static TextBlock Help(string text) =>
        Styled(new TextBlock { Text = text.Trim(), Margin = new Thickness(200, 0, 0, 8), TextWrapping = TextWrapping.Wrap }, "HelpText");

    private static DockPanel Row(string label, FrameworkElement field)
    {
        var row = new DockPanel { Margin = new Thickness(0, 2, 0, 6) };
        var text = Styled(new TextBlock { Text = label, Width = 188, VerticalAlignment = VerticalAlignment.Top }, "FieldLabel");
        DockPanel.SetDock(text, Dock.Left);
        row.Children.Add(text);
        row.Children.Add(field);
        return row;
    }
}
#endif
