using System.Diagnostics;
using System.Windows;
using Amql.Gui.Services;
using Microsoft.Win32;

namespace Amql.Gui.Pages;

/// <summary>The speech tab: a file transcribed by a model that serves <c>/v1/audio/transcriptions</c>,
/// its transcript shown as it is said.</summary>
public partial class PlaygroundPage
{
    private bool Hears(string id) => _models.Any(m => m.Id == id && m.Capabilities.Contains("transcription"));

    private async void OnTranscribeFile(object sender, RoutedEventArgs e)
    {
        if (!TargetReady)
        {
            SpeechOutputBox.Text = "The server isn't running.";
            return;
        }
        string? model = SelectedModel is { } id && Hears(id) ? id : _models.FirstOrDefault(m => m.Capabilities.Contains("transcription")).Id;
        if (model is null)
        {
            SpeechOutputBox.Text = "No model on this server transcribes speech.";
            return;
        }
        var pick = new OpenFileDialog { Filter = "Audio (*.wav;*.flac)|*.wav;*.flac|All files|*.*", Title = "Audio to transcribe" };
        if (pick.ShowDialog() != true)
        {
            return;
        }
        SpeechOutputBox.Text = "";
        SpeechStatsText.Text = $"{model}: listening…";
        var clock = Stopwatch.StartNew();
        double? first = null;
        try
        {
            string text = await TargetClient().TranscribeAsync(pick.FileName, model, SpeechLanguageBox.Text, delta =>
            {
                first ??= clock.Elapsed.TotalSeconds;
                Dispatcher.Invoke(() => SpeechOutputBox.AppendText(delta));
            }, CancellationToken.None);
            SpeechOutputBox.Text = text;
            SpeechStatsText.Text = $"{model}: {clock.Elapsed.TotalSeconds:0.00} s" + (first is { } f ? $", first words after {f:0.00} s" : "");
        }
        catch (Exception ex)
        {
            SpeechStatsText.Text = "";
            SpeechOutputBox.Text = ex.Message;
        }
    }
}
