using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Windows;
using System.Windows.Controls;

namespace Amql.Gui.Pages;

/// <summary>The classify and decide tabs: a text (or premise and hypothesis) sent to <c>/v1/classify</c>, and a state
/// with questions sent to <c>/v1/decisions</c>, each answer drawn as bars beside the raw response.</summary>
public partial class PlaygroundPage
{
    private static readonly JsonSerializerOptions Indented = new() { WriteIndented = true };

    /// <summary>The selected model when it has the capability, else the first model on the server that has it.</summary>
    private string? ModelWith(string capability) =>
        SelectedModel is { } id && _models.Any(m => m.Id == id && m.Capabilities.Contains(capability))
            ? id
            : _models.FirstOrDefault(m => m.Capabilities.Contains(capability)).Id;

    private async void OnClassify(object sender, RoutedEventArgs e)
    {
        ClassifyResults.Children.Clear();
        if (!TargetReady)
        {
            ClassifyStatsText.Text = "The server isn't running.";
            return;
        }
        if (ModelWith("classification") is not { } model)
        {
            ClassifyStatsText.Text = "No model on this server classifies.";
            return;
        }
        string text = ClassifyTextBox.Text.Trim(), hypothesis = ClassifyHypothesisBox.Text.Trim();
        if (text.Length == 0)
        {
            ClassifyStatsText.Text = "Type some text to classify.";
            return;
        }
        JsonNode input = hypothesis.Length == 0 ? JsonValue.Create(text) : new JsonObject { ["premise"] = text, ["hypothesis"] = hypothesis };
        var body = new JsonObject { ["model"] = model, ["input"] = input };
        ClassifyStatsText.Text = $"{model}: classifying…";
        var clock = Stopwatch.StartNew();
        try
        {
            string reply = await TargetClient().PostJsonAsync("/v1/classify", body.ToJsonString(), CancellationToken.None);
            ClassifyStatsText.Text = $"{model}: {clock.Elapsed.TotalSeconds:0.00} s";
            ShowClassification(reply);
        }
        catch (Exception ex)
        {
            ClassifyStatsText.Text = "";
            ClassifyResponseBox.Text = ex.Message;
        }
    }

    private void ShowClassification(string reply)
    {
        JsonObject? result;
        try
        {
            result = JsonNode.Parse(reply) as JsonObject;
        }
        catch (JsonException)
        {
            result = null;
        }
        ClassifyResponseBox.Text = result?.ToJsonString(Indented) ?? reply;
        if (result is null)
        {
            return;
        }
        var chosen = new HashSet<string>();
        if (result["label"]?.GetValue<string>() is { } label)
        {
            chosen.Add(label);
        }
        if (result["labels"] is JsonArray labels)
        {
            chosen.UnionWith(labels.Select(l => l?.GetValue<string>() ?? "").Where(l => l.Length > 0));
        }
        string headline = result["label"] is not null ? $"Label: {result["label"]}"
            : result["labels"] is JsonArray many ? (many.Count == 0 ? "No label above 0.5" : "Labels: " + string.Join(", ", chosen))
            : result["value"] is JsonValue v ? $"Value: {v.GetValue<double>().ToString("0.####", CultureInfo.InvariantCulture)}"
            : "";
        if (headline.Length > 0)
        {
            ClassifyResults.Children.Add(new TextBlock { Text = headline, FontWeight = FontWeights.SemiBold, Margin = new Thickness(0, 0, 0, 8) });
        }
        if (result["scores"] is JsonObject scores)
        {
            foreach (var (name, score) in scores.OrderByDescending(kv => Number(kv.Value)))
            {
                ClassifyResults.Children.Add(Bar(name, Number(score), chosen.Contains(name)));
            }
        }
    }

    private void OnDecideExample(object? sender, RoutedEventArgs? e)
    {
        var questions = new JsonObject
        {
            ["action"] = new JsonObject
            {
                ["type"] = "choice",
                ["instructions"] = "Choose the safest next action.",
                ["criteria"] = new JsonObject
                {
                    ["approve"] = "Approve the refund.",
                    ["review"] = "Send it to a person for approval.",
                    ["decline"] = "Decline the refund.",
                },
            },
            ["needs_human_review"] = new JsonObject { ["type"] = "noul", ["instructions"] = "Does this need a person to look at it?" },
            ["risk"] = new JsonObject
            {
                ["type"] = "score",
                ["instructions"] = "Score the financial and policy risk.",
                ["criteria"] = new JsonArray("Low", "Moderate", "High", "Critical"),
            },
        };
        DecideQuestionsBox.Text = questions.ToJsonString(Indented);
    }

    private async void OnDecide(object sender, RoutedEventArgs e)
    {
        DecideResults.Children.Clear();
        if (!TargetReady)
        {
            DecideStatsText.Text = "The server isn't running.";
            return;
        }
        if (ModelWith("decisions") is not { } model)
        {
            DecideStatsText.Text = "No decision model on this server.";
            return;
        }
        if (DecideQuestionsBox.Text.Trim().Length == 0)
        {
            OnDecideExample(null, null);
        }
        JsonObject? questions;
        try
        {
            questions = JsonNode.Parse(DecideQuestionsBox.Text) as JsonObject;
        }
        catch (JsonException ex)
        {
            DecideStatsText.Text = "The questions aren't valid JSON: " + ex.Message;
            return;
        }
        if (questions is null || questions.Count == 0)
        {
            DecideStatsText.Text = "The questions must be a JSON object with at least one question.";
            return;
        }
        // The state may be plain text or JSON; text that parses as an object or array goes as JSON.
        string stateText = DecideStateBox.Text.Trim();
        JsonNode state = JsonValue.Create(stateText);
        if (stateText.StartsWith('{') || stateText.StartsWith('['))
        {
            try
            {
                state = JsonNode.Parse(stateText) ?? state;
            }
            catch (JsonException)
            {
                // sent as text
            }
        }
        var body = new JsonObject { ["model"] = model, ["state"] = state, ["questions"] = questions };
        DecideStatsText.Text = $"{model}: deciding…";
        var clock = Stopwatch.StartNew();
        try
        {
            string reply = await TargetClient().PostJsonAsync("/v1/decisions", body.ToJsonString(), CancellationToken.None);
            DecideStatsText.Text = $"{model}: {clock.Elapsed.TotalSeconds:0.00} s";
            ShowDecisions(reply);
        }
        catch (Exception ex)
        {
            DecideStatsText.Text = "";
            DecideResponseBox.Text = ex.Message;
        }
    }

    private void ShowDecisions(string reply)
    {
        JsonObject? result;
        try
        {
            result = JsonNode.Parse(reply) as JsonObject;
        }
        catch (JsonException)
        {
            result = null;
        }
        DecideResponseBox.Text = result?.ToJsonString(Indented) ?? reply;
        if (result?["answers"] is not JsonObject answers)
        {
            return;
        }
        foreach (var (name, node) in answers)
        {
            if (node is not JsonObject answer)
            {
                continue;
            }
            string type = answer["type"]?.GetValue<string>() ?? "";
            string summary = type switch
            {
                "choice" => $"{answer["choice"]}" + Confidence(answer),
                "score" => $"{Number(answer["score"]):0.##}" + (Legend(answer, answer["score"]) is { } l ? $" ({l})" : "") + Confidence(answer),
                "noul" => $"{Number(answer["noul"]):0.###} that it is true",
                _ => "",
            };
            DecideResults.Children.Add(new TextBlock
            {
                Text = $"{name}: {summary}",
                FontWeight = FontWeights.SemiBold,
                TextWrapping = TextWrapping.Wrap,
                Margin = new Thickness(0, DecideResults.Children.Count == 0 ? 0 : 12, 0, 6),
            });
            if (type == "noul")
            {
                DecideResults.Children.Add(Bar("true", Number(answer["noul"]), Number(answer["noul"]) >= 0.5));
            }
            else if (answer["probabilities"] is JsonObject probabilities)
            {
                string? picked = type == "choice" ? answer["choice"]?.ToString() : null;
                foreach (var (option, p) in probabilities)
                {
                    string shown = type == "score" && Legend(answer, JsonValue.Create(option)) is { } level ? $"{option} {level}" : option;
                    DecideResults.Children.Add(Bar(shown, Number(p), option == picked));
                }
            }
        }
    }

    private static string Confidence(JsonObject answer) =>
        answer["confidence"] is JsonValue c ? $", confidence {Number(c):0.###}" : "";

    /// <summary>The legend's name for a score level, the score rounded to the nearest level.</summary>
    private static string? Legend(JsonObject answer, JsonNode? level)
    {
        if (answer["legend"] is not JsonObject legend || level is null)
        {
            return null;
        }
        string key = level.GetValueKind() == JsonValueKind.Number
            ? Math.Round(Number(level)).ToString(CultureInfo.InvariantCulture)
            : level.ToString();
        return legend[key]?.ToString();
    }

    private static double Number(JsonNode? node) =>
        node is JsonValue v && v.TryGetValue(out double d) ? d
        : node is JsonValue s && s.TryGetValue(out string? text) && double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out d) ? d
        : 0;

    /// <summary>One row: a name, a bar as long as the share (0 to 1) and the number.</summary>
    private FrameworkElement Bar(string name, double share, bool chosen)
    {
        var grid = new Grid { Margin = new Thickness(0, 2, 0, 2) };
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(160) });
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(64) });
        var label = new TextBlock { Text = name, TextTrimming = TextTrimming.CharacterEllipsis, ToolTip = name, VerticalAlignment = VerticalAlignment.Center };
        if (chosen)
        {
            label.FontWeight = FontWeights.SemiBold;
        }
        var track = new Border { Height = 10, CornerRadius = new CornerRadius(3), VerticalAlignment = VerticalAlignment.Center };
        track.SetResourceReference(Border.BackgroundProperty, "ControlFillColorSecondaryBrush");
        var fill = new Border { Height = 10, CornerRadius = new CornerRadius(3), HorizontalAlignment = HorizontalAlignment.Left };
        fill.SetResourceReference(Border.BackgroundProperty, chosen ? "AccentFillColorDefaultBrush" : "TextFillColorTertiaryBrush");
        var bars = new Grid { VerticalAlignment = VerticalAlignment.Center };
        bars.Children.Add(track);
        bars.Children.Add(fill);
        bars.SizeChanged += (_, _) => fill.Width = Math.Clamp(share, 0, 1) * bars.ActualWidth;
        Grid.SetColumn(bars, 1);
        var value = new TextBlock { Text = share.ToString("0.###", CultureInfo.InvariantCulture), HorizontalAlignment = HorizontalAlignment.Right, VerticalAlignment = VerticalAlignment.Center };
        Grid.SetColumn(value, 2);
        grid.Children.Add(label);
        grid.Children.Add(bars);
        grid.Children.Add(value);
        return grid;
    }
}
