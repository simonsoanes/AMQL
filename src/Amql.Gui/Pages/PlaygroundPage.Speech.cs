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

    private bool Speaks(string id) => _models.Any(m => m.Id == id && m.Capabilities.Contains("speech"));

    private byte[]? _lastSpeech;

    private async void OnSpeakVoicesOpened(object? sender, EventArgs e)
    {
        if (!TargetReady)
        {
            return;
        }
        try
        {
            var voices = await TargetClient().VoicesAsync(CancellationToken.None);
            string typed = SpeakVoiceBox.Text;
            SpeakVoiceBox.ItemsSource = voices;
            SpeakVoiceBox.Text = typed;
        }
        catch (Exception ex)
        {
            SpeakStatsText.Text = ex.Message;
        }
    }

    private async void OnSpeak(object sender, RoutedEventArgs e)
    {
        if (!TargetReady)
        {
            SpeakStatsText.Text = "The server isn't running.";
            return;
        }
        string? model = SelectedModel is { } id && Speaks(id) ? id : _models.FirstOrDefault(m => m.Capabilities.Contains("speech")).Id;
        if (model is null)
        {
            SpeakStatsText.Text = "No model on this server speaks.";
            return;
        }
        if (string.IsNullOrWhiteSpace(SpeakTextBox.Text) || string.IsNullOrWhiteSpace(SpeakVoiceBox.Text))
        {
            SpeakStatsText.Text = "Type some text and name a voice.";
            return;
        }
        SpeakStatsText.Text = $"{model}: speaking…";
        _speechPlayer?.Dispose();   // a reply still playing stops for the new one
        _speechPlayer = null;
        PcmPlayer? player = null;
        var clock = Stopwatch.StartNew();
        try
        {
            // Played as it arrives: the server streams the audio while it is still saying the rest.
            var (wav, first) = await TargetClient().SpeakAsync(SpeakTextBox.Text, model, SpeakVoiceBox.Text.Trim(), CancellationToken.None,
                (rate, pcm) => Dispatcher.Invoke(() =>
                {
                    if (player is not null && !ReferenceEquals(_speechPlayer, player))
                    {
                        return;   // a newer reply took over the output
                    }
                    player ??= _speechPlayer = new PcmPlayer(rate);
                    player.Write(pcm);
                }));
            _lastSpeech = wav;
            double seconds = (wav.Length - 44) / 2.0 / BitConverter.ToInt32(wav, 24);
            SpeakStatsText.Text = $"{model}: {seconds:0.0} s of speech in {clock.Elapsed.TotalSeconds:0.00} s, first audio after {first:0.00} s";
            if (player is not null)
            {
                await player.DrainAsync();
                if (ReferenceEquals(_speechPlayer, player))
                {
                    _speechPlayer = null;
                    player.Dispose();
                }
            }
        }
        catch (Exception ex)
        {
            SpeakStatsText.Text = ex.Message;
        }
    }

    private PcmPlayer? _speechPlayer;

    private void OnSaveSpeech(object sender, RoutedEventArgs e)
    {
        if (_lastSpeech is null)
        {
            SpeakStatsText.Text = "Nothing has been said yet.";
            return;
        }
        var save = new SaveFileDialog { Filter = "WAV (*.wav)|*.wav", FileName = "speech.wav" };
        if (save.ShowDialog() == true)
        {
            System.IO.File.WriteAllBytes(save.FileName, _lastSpeech);
        }
    }
}
