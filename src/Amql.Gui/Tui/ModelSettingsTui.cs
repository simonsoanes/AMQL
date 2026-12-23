using Amql.Gui.Explorer;
using Amql.Gui.Services;
using Terminal.Gui.ViewBase;
using Terminal.Gui.Views;

namespace Amql.Gui.Tui;

/// <summary>The settings a model carries, as a list to change in the terminal (the desktop's model settings window).</summary>
internal static class ModelSettingsTui
{
    public static async Task OpenAsync(ExplorerSource source)
    {
        var form = ModelSettingsForm.Read(await source.SettingsAsync());
        if (form.Problems.Count > 0)
        {
            TuiKit.Info("Model settings", string.Join("\n", form.Problems));
        }
        bool? reload = Ask(source.Title, form);
        if (reload is not { } again)
        {
            return;
        }
        TuiKit.Say(again ? "Saving, and loading the model again…" : "Saving…");
        TuiKit.Say(ModelSettingsForm.Said(await source.ChangeSettingsAsync(form.Changes(), again)));
    }

    internal static IEnumerable<Field> Fields(ModelSettingsForm form)
    {
        foreach (var (title, rows) in form.Groups)
        {
            yield return new HeaderField(title);
            foreach (var row in rows)
            {
                string help = row.FullHelp + (row.Note is null ? "" : " " + row.Note);
                if (row.Choices.Count > 0)
                {
                    yield return new ChoiceField<string>(row.Title, row.Choices.ToArray(), () => row.Text, v => row.Text = v, help);
                }
                else
                {
                    yield return new TextValueField(row.Title, () => row.Text, v => row.Text = v, help) { Placeholder = "not set: " + row.Unset };
                }
            }
        }
    }

    // Whether to load the model again after saving; null when nothing is to be saved.
    private static bool? Ask(string title, ModelSettingsForm form)
    {
        bool? answer = null;
        var dialog = new Dialog { Title = $"Model settings: {title}", Width = Dim.Percent(90), Height = Dim.Percent(85) };
        var list = new FieldList(helpLines: 3) { LabelWidth = 34, Height = Dim.Fill() };
        list.SetFields(Fields(form));
        dialog.Add(list);
        void Button(string text, Action run)
        {
            var button = new Button { ShadowStyle = ShadowStyles.None, Text = text };
            button.Accepting += (_, e) =>
            {
                e.Handled = true;
                run();
                dialog.RequestStop();
            };
            dialog.AddButton(button);
        }
        Button("_Close", () => { });
        if (form.Loaded)
        {
            Button("Save and _load again", () => answer = form.Changed || form.WaitingForReload.Count > 0 ? true : null);
        }
        Button("_Save", () => answer = form.Changed ? false : null);
        list.SetFocus();
        TuiKit.App.Run(dialog);
        dialog.Dispose();
        return answer;
    }
}
