using System.IO;
using System.Windows;
using System.Windows.Media.Imaging;
using Microsoft.Win32;

namespace Amql.Gui.Pages;

public partial class PlaygroundPage
{
    private CancellationTokenSource? _imageJob;
    private byte[]? _png;

    private bool GeneratesImages(string id) =>
        _models.Any(m => m.Id == id && m.Capabilities.Contains("images.generations"));

    private async void OnGenerateImage(object sender, RoutedEventArgs e)
    {
        if (_imageJob != null)
        {
            _imageJob.Cancel();
            return;
        }
        if (!TargetReady || SelectedModel is not { } id || !GeneratesImages(id))
        {
            ImageStatus.Text = "Select an image generation model on a running server.";
            return;
        }
        int? seed = null;
        if (!string.IsNullOrWhiteSpace(ImageSeed.Text))
        {
            if (!int.TryParse(ImageSeed.Text, out int value))
            {
                ImageStatus.Text = "Enter an integer seed or leave it empty.";
                return;
            }
            seed = value;
        }
        using var job = new CancellationTokenSource();
        _imageJob = job;
        ImageRun.Content = "Cancel";
        ImageStatus.Text = $"Generating with {id}…";
        try
        {
            var png = await TargetClient().GenerateImageAsync(id, ImagePrompt.Text, ImageSize.Text.Trim(), seed, job.Token);
            using var stream = new MemoryStream(png);
            var bitmap = new PngBitmapDecoder(stream, BitmapCreateOptions.None, BitmapCacheOption.OnLoad).Frames[0];
            ImagePreview.Source = bitmap;
            _png = png;
            ImageSave.IsEnabled = true;
            ImageStatus.Text = $"{id} · {bitmap.PixelWidth} × {bitmap.PixelHeight}";
        }
        catch (OperationCanceledException) { ImageStatus.Text = "Cancelled."; }
        catch (Exception ex) { ImageStatus.Text = ex.Message; }
        finally
        {
            _imageJob = null;
            ImageRun.Content = "Generate";
        }
    }

    private async void OnSaveImage(object sender, RoutedEventArgs e)
    {
        var dialog = new SaveFileDialog { Filter = "PNG image|*.png", FileName = "image.png" };
        if (_png is not { } png || dialog.ShowDialog() != true) return;
        try { await File.WriteAllBytesAsync(dialog.FileName, png); }
        catch (Exception ex) { ImageStatus.Text = ex.Message; }
    }
}
