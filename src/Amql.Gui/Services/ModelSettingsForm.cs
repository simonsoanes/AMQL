using System.Text.Json;
using System.Text.Json.Nodes;

namespace Amql.Gui.Services;

/// <summary>
/// The settings a model carries, as a form to fill in: read from the description that a server or a container on this
/// machine gives (docs/server.md, "Settings a model carries"), so a setting that is added there appears here with its
/// title, help, choices and limits. The desktop window and the terminal's list both draw this.
/// </summary>
public sealed class ModelSettingsForm
{
    /// <summary>One setting. <see cref="Text"/> is its value as it is typed or chosen; "" is not set.</summary>
    public sealed class Row
    {
        public required string Key { get; init; }
        public required string Title { get; init; }
        public required string Help { get; init; }
        public required string Kind { get; init; }
        public string Unset { get; init; } = "";
        public string? Unit { get; init; }
        public string? Range { get; init; }

        /// <summary>What can be chosen, "not set" first; empty for a value that is typed.</summary>
        public IReadOnlyList<(string Label, string Value)> Choices { get; init; } = [];

        /// <summary>What a person should know before changing it: that it does nothing here, or that something else
        /// decides; null when there is nothing to say.</summary>
        public string? Note { get; init; }

        public bool NeedsReload { get; init; }

        public string Saved { get; init; } = "";

        public string Text { get; set; } = "";

        public bool Changed => Text.Trim() != Saved;

        /// <summary>The help with the numbers it takes and when a change applies.</summary>
        public string FullHelp => Help + (Range is null ? "" : $" Takes {Range}{(Unit is null ? "" : " " + Unit)}.") +
            (NeedsReload ? " Used when the model next loads." : "");
    }

    public IReadOnlyList<(string Title, IReadOnlyList<Row> Rows)> Groups { get; private init; } = [];

    public IEnumerable<Row> Rows => Groups.SelectMany(g => g.Rows);

    /// <summary>What was wrong with the settings as they were read.</summary>
    public IReadOnlyList<string> Problems { get; private init; } = [];

    /// <summary>Saved settings that the running model takes up when it loads again.</summary>
    public IReadOnlyList<string> WaitingForReload { get; private init; } = [];

    /// <summary>Whether a server runs the model now, so that loading it again means something.</summary>
    public bool Loaded { get; private init; }

    public bool Changed => Rows.Any(r => r.Changed);

    /// <summary>The changes made, as the server and a container take them: null for one that was cleared.</summary>
    public JsonObject Changes() => new(Rows.Where(r => r.Changed)
        .Select(r => KeyValuePair.Create(r.Key, r.Text.Trim() is { Length: > 0 } text ? (JsonNode?)text : null)));

    public static ModelSettingsForm Read(JsonObject described)
    {
        static string S(JsonNode? n, string key) => (n as JsonObject)?[key]?.ToString() ?? "";
        static IEnumerable<JsonObject> Items(JsonNode? n) => (n as JsonArray ?? []).OfType<JsonObject>();
        var titles = new Dictionary<string, string>();
        Row RowOf(JsonObject s)
        {
            string kind = S(s, "kind"), unset = S(s, "unset"), saved = s["value"]?.ToString() ?? "";
            string? min = s["min"]?.ToString(), max = s["max"]?.ToString();
            var choices = kind == "toggle" ? [("On", "true"), ("Off", "false")]
                : Items(s["choices"]).Select(c => (Label: S(c, "label"), Value: S(c, "value"))).ToList();
            string Shown(string value) => choices.FirstOrDefault(c => c.Item2 == value) is { Item1: { } label } ? label : value;
            string title = S(s, "title");
            titles[S(s, "key")] = title;
            return new Row
            {
                Key = S(s, "key"), Title = title, Help = S(s, "help"), Kind = kind, Unset = unset, Unit = s["unit"]?.ToString(),
                Range = (min, max) switch { ({ }, { }) => $"{min} to {max}", ({ }, null) => $"{min} or more", (null, { }) => $"{max} or less", _ => null },
                Choices = choices.Count == 0 ? [] : [($"Not set ({unset})", ""), .. choices],
                Note = s["idle"] is { } idle ? $"Does nothing here: {idle}."
                    : s["from"] is { } from ? $"Not used now: {from} says {Shown(s["in_use"]?.ToString() ?? "")}." : null,
                NeedsReload = s["needs_reload"]?.GetValueKind() == JsonValueKind.True, Saved = saved, Text = saved,
            };
        }
        var groups = Items(described["groups"]).Select(g => (S(g, "title"), (IReadOnlyList<Row>)Items(g["settings"]).Select(RowOf).ToList())).ToList();
        return new ModelSettingsForm
        {
            Groups = groups,
            Problems = (described["problems"] as JsonArray ?? []).Select(p => p!.ToString()).ToList(),
            WaitingForReload = (described["needs_reload"] as JsonArray ?? []).Select(k => titles.GetValueOrDefault(k!.ToString(), k.ToString())).ToList(),
            Loaded = described["loaded"]?.GetValueKind() == JsonValueKind.True,
        };
    }

    /// <summary>What saving did, for people: where it took effect and what still waits.</summary>
    public static string Said(JsonObject described)
    {
        var form = Read(described);
        string text = "Saved in the container.";
        if (form.WaitingForReload.Count > 0)
        {
            text += $" Used when the model next loads: {string.Join(", ", form.WaitingForReload)}.";
        }
        if (described["model"] is null)
        {
            text += " A server running it now uses them when it next loads the model.";
        }
        var peers = (described["peers"] as JsonArray ?? []).OfType<JsonObject>().ToList();
        if (peers.Count > 0)
        {
            var failed = peers.Where(p => p["state"]?.ToString() is not "changed").ToList();
            text += failed.Count == 0 ? $" Repeated on {peers.Count} peer server(s)."
                : $" Not repeated on {string.Join(", ", failed.Select(p => p["address"]))}: {string.Join("; ", failed.Select(p => p["detail"]?.ToString() ?? p["state"]?.ToString()))}.";
        }
        return text;
    }
}
