using System.Text;
using System.Text.Json;
using Amql.Hf;

namespace Amql.Cli;

/// <summary>One question as the model reads it: the whole prompt, and what each option label stands for
/// (<see cref="Tev1DecisionEngine.Option.Key"/>), in the order shown.</summary>
public sealed record DecisionPrompt(string Id, string Type, string Text, List<Tev1DecisionEngine.Option> Options)
{
    // The rendered state and fixed instruction only, before any question or option.
    internal string? StatePrefix { get; init; }
}

/// <summary>
/// How a generative decision model was trained to be asked: what a container's <c>decision.json</c> records.
/// <c>renderer</c> names the shape, and the words come from the file, so a new checkpoint needs no code:
/// <list type="bullet">
/// <item><c>tev1</c>: every question of the request in one schema, then the field asked for (Ollama's
/// <c>/v1/systemone</c>).</item>
/// <item><c>record</c>: one JSON record a question, <c>{"state", "question", "options"}</c>, after the
/// <c>system</c> message.</item>
/// <item><c>options</c>: the state as chat turns, then a user turn with <c>instruction</c>, the question and its
/// lettered options; the reply opens with <c>answer</c> and the label follows it after a space.</item>
/// <item><c>text</c>: the <c>system</c> message, then <c>user</c> with <c>{state}</c>, <c>{question}</c> and
/// <c>{options}</c> filled in, an <c>option</c> line each (<c>{label}</c>, <c>{text}</c>), no before yes with
/// <c>no</c> and <c>yes</c> where a question does not describe them.</item>
/// </list>
/// <c>labels</c> lists the option labels when they are not A, B, … as the tokenizer allows: a readout head scores
/// its row i for label i.
/// Each renders the state first where the model allows it, so the questions of a request share a prefix.
/// </summary>
public sealed class DecisionLayout
{
    /// <summary>Labels a question may use in the <c>options</c> layout.</summary>
    public const int MaxLabels = 255;

    public string Renderer { get; private init; } = "tev1";
    public string System { get; private init; } = Tev1DecisionEngine.SystemPrompt;
    public string Instruction { get; private init; } = "";
    public string Answer { get; private init; } = "";
    public string User { get; private init; } = "";
    public string Option { get; private init; } = "{label}: {text}";
    public string No { get; private init; } = "No";
    public string Yes { get; private init; } = "Yes";
    public IReadOnlyList<string>? Named { get; private init; }

    /// <summary>The layout a container without more to say gets.</summary>
    public static DecisionLayout Default { get; } = new();

    /// <summary>The layout in <paramref name="dir"/>'s <c>decision.json</c>, or null when the container has
    /// none this build renders.</summary>
    public static DecisionLayout? Load(string dir)
    {
        string path = Path.Combine(dir, "decision.json");
        if (!File.Exists(path))
        {
            return null;
        }
        try
        {
            using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
            return Parse(doc.RootElement);
        }
        catch (JsonException)
        {
            return null;
        }
    }

    public static DecisionLayout? Parse(JsonElement json)
    {
        string? Text(string name) => json.ValueKind == JsonValueKind.Object && json.TryGetProperty(name, out var v) &&
            v.ValueKind == JsonValueKind.String ? v.GetString() : null;
        string? renderer = Text("renderer");
        if (renderer is not ("tev1" or "record" or "options" or "text"))
        {
            return null;
        }
        return new DecisionLayout
        {
            Renderer = renderer,
            System = Text("system") ?? Tev1DecisionEngine.SystemPrompt,
            Instruction = Text("instruction") ?? "",
            Answer = Text("answer") ?? "",
            User = Text("user") ?? "",
            Option = Text("option") ?? Default.Option,
            No = Text("no") ?? Default.No,
            Yes = Text("yes") ?? Default.Yes,
            Named = json.TryGetProperty("labels", out var labels) && labels.ValueKind == JsonValueKind.Array
                ? labels.EnumerateArray().Select(l => l.GetString() ?? "").ToArray() : null,
        };
    }

    /// <summary>The most options a question may have.</summary>
    public int MaxOptions => Renderer is "options" or "text" ? MaxLabels : Tev1DecisionEngine.MaxCandidates;

    /// <summary>The labels and the logit each is scored at: the one token the label adds to a prompt's end, or
    /// with a readout head of <paramref name="readout"/> answers its place in the list.</summary>
    public (string[] Labels, int[] Ids) Labels(HfTokenizer tokenizer, int? readout = null)
    {
        if (readout is { } answers)
        {
            return Named is { } named && named.Count == answers
                ? (named.ToArray(), Enumerable.Range(0, answers).ToArray())
                : throw new CliException($"decision.json must list the {answers} labels of the readout head, in its order");
        }
        var labels = new List<string>();
        var ids = new List<int>();
        string before = Renderer == "options" ? Answer : "";
        int[] start = before.Length == 0 ? [] : tokenizer.EncodeToIds(before).ToArray();
        string space = before.Length == 0 ? "" : " ";
        foreach (string label in Named ?? Candidates())
        {
            int[] full = tokenizer.EncodeToIds(before + space + label).ToArray();
            if (full.Length == start.Length + 1 && full.AsSpan(0, start.Length).SequenceEqual(start) && !ids.Contains(full[^1]))
            {
                labels.Add(label);
                ids.Add(full[^1]);
            }
            else if (label.Length == 1)
            {
                throw new CliException($"the tokenizer does not encode the option letter '{label}' as one token");
            }
            if (ids.Count == MaxOptions)
            {
                break;
            }
        }
        return (labels.ToArray(), ids.ToArray());
    }

    private static IEnumerable<string> Candidates()
    {
        for (char a = 'A'; a <= 'Z'; a++)
        {
            yield return a.ToString();
        }
        for (char a = 'A'; a <= 'Z'; a++)
        {
            for (char b = 'A'; b <= 'Z'; b++)
            {
                yield return $"{a}{b}";
            }
        }
    }

    /// <summary>Every question's prompt. The template's own closing (an empty thought, say) is kept whole, so the
    /// token after the prompt is the label: nothing is generated to reach it.</summary>
    public List<DecisionPrompt> Render(JsonElement state, List<(string Id, JsonElement Question)> questions,
        ChatTemplate template, IReadOnlyList<string> labels) => Renderer switch
        {
            "record" => questions.Select(q => Record(state, q.Id, q.Question, template)).ToList(),
            "options" => OptionTurns(state, questions, template, labels),
            "text" => questions.Select(q => Filled(state, q.Id, q.Question, template, labels)).ToList(),
            _ => Tev1DecisionEngine.SchemaPrompts(state, questions, template),
        };

    // ── one JSON record a question ──────────────────────────────────────

    private DecisionPrompt Record(JsonElement state, string id, JsonElement q, ChatTemplate template)
    {
        var compiled = Tev1DecisionEngine.Compile(id, q);
        var options = compiled.Options;
        if (compiled.Type == "noul")
        {
            // Asked as yes or no, yes first, as the training records do.
            options = [options[1] with { Label = "A" }, options[0] with { Label = "B" }];
        }
        string Json(string s) => PyFormat.JsonDumps(JsonSerializer.SerializeToElement(s), sortKeys: false, ensureAscii: false);
        var text = new StringBuilder("{\"state\": ").Append(PyFormat.JsonDumps(state, sortKeys: false, ensureAscii: false))
            .Append(", \"question\": ").Append(Json(compiled.Instructions)).Append(", \"options\": [");
        for (int i = 0; i < options.Count; i++)
        {
            string key = compiled.Type == "noul" ? options[i].Key == "true" ? "yes" : "no" : options[i].Key;
            text.Append(i == 0 ? "" : ", ").Append("{\"label\": ").Append(Json(options[i].Label)).Append(", \"key\": ").Append(Json(key))
                .Append(", \"description\": ").Append(Json(options[i].Description)).Append('}');
        }
        string prompt = template.Render([new ChatMessage("system", System), new ChatMessage("user", text.Append("]}").ToString())],
            false, null, true);
        return new DecisionPrompt(id, compiled.Type, prompt, options);
    }

    // ── a user message with places for the state, question and options ──

    private DecisionPrompt Filled(JsonElement state, string id, JsonElement q, ChatTemplate template, IReadOnlyList<string> labels)
    {
        string type = q.GetProperty("type").GetString()!;
        var shown = ShownOptions(id, type, q, labels, this);
        string stem = Plain(q.GetProperty("instructions"));
        string lines = string.Join("\n", shown.Select(o => Fill(Option, ("label", o.Option.Label), ("text", o.Text))));
        string user = Fill(User, ("state", Plain(state)), ("question", stem), ("options", lines));
        return new DecisionPrompt(id, type, template.Render([new ChatMessage("system", System), new ChatMessage("user", user)], false, null, true),
            shown.Select(o => o.Option).ToList());
    }

    private static string Plain(JsonElement value) => value.ValueKind == JsonValueKind.String
        ? value.GetString()!
        : PyFormat.JsonDumps(value, sortKeys: false, ensureAscii: false);

    /// <summary>Every place filled in one pass, so text that itself reads <c>{options}</c> stays text.</summary>
    private static string Fill(string text, params (string Name, string Value)[] places) =>
        global::System.Text.RegularExpressions.Regex.Replace(text, @"\{(\w+)\}", m =>
        {
            int i = Array.FindIndex(places, p => p.Name == m.Groups[1].Value);
            return i < 0 ? m.Value : places[i].Value;
        });

    // ── the state as turns, then the question with lettered options ─────

    private List<DecisionPrompt> OptionTurns(JsonElement state, List<(string Id, JsonElement Question)> questions,
        ChatTemplate template, IReadOnlyList<string> labels)
    {
        const string slot = "\uE000question\uE000";   // private-use characters: no request's own text is taken for it
        string text = Turns(state, Instruction + "\n\n" + slot, template);
        int at = text.LastIndexOf(slot, StringComparison.Ordinal);
        if (at < 0)
        {
            throw new CliException("the chat template dropped the question");
        }
        string before = text[..at], after = text[(at + slot.Length)..] + Answer;
        return questions.Select(q =>
        {
            string type = q.Question.GetProperty("type").GetString()!;
            var options = ShownOptions(q.Id, type, q.Question, labels);
            string stem = Flat(q.Question.GetProperty("instructions"));
            string lines = string.Join("\n", options.Select(o => $"{o.Option.Label}. {o.Text}")).TrimEnd();
            return new DecisionPrompt(q.Id, type, $"{before}Question: {stem}\nOptions:\n{lines}{after}", options.Select(o => o.Option).ToList())
                { StatePrefix = before };
        }).ToList();
    }

    private static string Turns(JsonElement state, string ask, ChatTemplate template)
    {
        var whole = new ChatMessage("user", Flat(state));
        var turns = Conversation(state) ?? [whole];
        List<ChatMessage>[] tries =
        [
            [.. turns, new ChatMessage("user", ask)],
            // For a template that wants the turns to alternate.
            turns[^1].Role == "user" ? [.. turns.Take(turns.Count - 1), new ChatMessage("user", $"{turns[^1].Content}\n\n{ask}")] : [],
            [whole, new ChatMessage("user", ask)],
        ];
        ChatTemplateException? refused = null;
        foreach (var messages in tries.Where(t => t.Count > 0))
        {
            try
            {
                return template.Render(messages, false, null, true);
            }
            catch (ChatTemplateException e)
            {
                refused = e;
            }
        }
        throw refused!;
    }

    /// <summary>A state that is a conversation (a list of turns, alone or under <c>messages</c>), or null. One
    /// with anything but text in a turn is read as data.</summary>
    private static List<ChatMessage>? Conversation(JsonElement state)
    {
        if (state.ValueKind == JsonValueKind.Object && state.EnumerateObject().Count() == 1 && state.TryGetProperty("messages", out var inner))
        {
            state = inner;
        }
        if (state.ValueKind != JsonValueKind.Array || state.GetArrayLength() == 0)
        {
            return null;
        }
        var turns = new List<ChatMessage>();
        foreach (var turn in state.EnumerateArray())
        {
            if (turn.ValueKind != JsonValueKind.Object || turn.EnumerateObject().Any(p => p.Name is not ("role" or "content")) ||
                !turn.TryGetProperty("role", out var role) || role.ValueKind != JsonValueKind.String ||
                role.GetString() is not ("system" or "user" or "assistant") ||
                !turn.TryGetProperty("content", out var content) || content.ValueKind != JsonValueKind.String)
            {
                return null;
            }
            turns.Add(new ChatMessage(role.GetString()!, content.GetString()!));
        }
        return turns;
    }

    private static List<(Tev1DecisionEngine.Option Option, string Text)> ShownOptions(string id, string type, JsonElement q, IReadOnlyList<string> labels,
        DecisionLayout? plain = null)
    {
        var shown = new List<(Tev1DecisionEngine.Option, string)>();
        JsonElement criteria = q.TryGetProperty("criteria", out var c) ? c : default;
        void Add(string key, string description, string text)
        {
            if (shown.Count == labels.Count)
            {
                throw new DecisionRequestException($"questions.{id}: this model supports 2–{labels.Count} candidates");
            }
            shown.Add((new Tev1DecisionEngine.Option(labels[shown.Count], key, description), text));
        }
        switch (type)
        {
            case "noul":
                // Yes comes first; the checks on the criteria are the ones every layout makes.
                var sides = Tev1DecisionEngine.Compile(id, q).Options;
                bool described = criteria.ValueKind == JsonValueKind.Object;
                string Side(string key, string otherwise) => described && criteria.TryGetProperty(key, out _)
                    ? sides.First(o => o.Key == key).Description : otherwise;
                if (plain is not null)
                {
                    Add("false", sides[0].Description, Side("false", plain.No));
                    Add("true", sides[1].Description, Side("true", plain.Yes));
                    break;
                }
                Add("true", sides[1].Description, "Yes: " + Side("true", "yes"));
                Add("false", sides[0].Description, "No: " + Side("false", "no"));
                break;
            case "choice":
                if (criteria.ValueKind != JsonValueKind.Object)
                {
                    throw new DecisionRequestException($"questions.{id}: choice criteria must map option keys to descriptions or null");
                }
                foreach (var (key, value) in PyFormat.LastWins(criteria))
                {
                    if (string.IsNullOrWhiteSpace(key))
                    {
                        throw new DecisionRequestException($"questions.{id}: choice keys must not be empty");
                    }
                    if (value.ValueKind is not (JsonValueKind.String or JsonValueKind.Null))
                    {
                        throw new DecisionRequestException($"questions.{id}: choice criteria must map option keys to descriptions or null");
                    }
                    string? description = value.GetString();
                    Add(key, description ?? key, description is null ? key : $"{key}: {description}");
                }
                break;
            default:
                int level = 0;
                foreach (var value in criteria.EnumerateArray())   // an array of 2 to 10: ValidateRequest
                {
                    if (value.ValueKind != JsonValueKind.String)
                    {
                        throw new DecisionRequestException($"questions.{id}: score descriptions must be strings");
                    }
                    Add(level.ToString(), value.GetString()!, plain is null ? $"{level}: {value.GetString()}" : value.GetString()!);
                    level++;
                }
                break;
        }
        if (shown.Count < 2)
        {
            throw new DecisionRequestException($"questions.{id}: this model supports 2–{labels.Count} candidates");
        }
        return shown;
    }

    /// <summary>A value as indented text: strings as they are, <c>key: value</c> lines, <c>- item</c> lines. Fewer
    /// tokens than JSON, with real line breaks.</summary>
    public static string Flat(JsonElement value, int indent = 0)
    {
        string pad = new(' ', indent * 2);
        switch (value.ValueKind)
        {
            case JsonValueKind.String:
                string s = value.GetString()!;
                return indent == 0 ? s : string.Join("\n", Lines(s).Select(l => pad + l));
            case JsonValueKind.Object:
                return string.Join("\n", PyFormat.LastWins(value).Select(p =>
                    p.Value.ValueKind is JsonValueKind.Object or JsonValueKind.Array ||
                    (p.Value.ValueKind == JsonValueKind.String && p.Value.GetString()!.Contains('\n'))
                        ? $"{pad}{p.Key}:\n{Flat(p.Value, indent + 1)}"
                        : $"{pad}{p.Key}: {PyFormat.Str(p.Value)}"));
            case JsonValueKind.Array:
                return string.Join("\n", value.EnumerateArray().Select(v =>
                {
                    string body = Flat(v, indent + 1);
                    return body.Contains('\n') ? $"{pad}-\n{body}" : $"{pad}- {body.Trim()}";
                }));
            default:
                return pad + PyFormat.Str(value);
        }
    }

    /// <summary>Python's <c>splitlines()</c>, with one empty line for an empty string.</summary>
    private static string[] Lines(string s)
    {
        string[] lines = s.Replace("\r\n", "\n").Split('\n', '\r', '\v', '\f', '\x1c', '\x1d', '\x1e', '\x85', '\u2028', '\u2029');
        return lines.Length > 1 && lines[^1].Length == 0 ? lines[..^1] : lines;
    }
}
