using Amql.Hf;
using Amql.Safetensors;

namespace Amql.Cli;

// unpack-weights: a model published in a vendor's own compressed weight files
// becomes an ordinary checkpoint directory (config.json + safetensors), which
// `encode` then reads like any other. All of it is import: see Neutrino2Import.
internal static partial class Program
{
    private static int UnpackWeights(string[] args)
    {
        string[] valued = { "--rotations", "--out", "--dtype", "--threads", "--compare", "--compare-layers" };
        string weights = FirstPositional(args, valued) ?? throw new CliException("unpack-weights requires the weight file (neutrino-2-server.weights)");
        string rotations = OptionValue(args, "--rotations")
            ?? throw new CliException("unpack-weights requires '--rotations <neutrino-2-mac.weights>': the server file's matrices are stored rotated, and only the Apple file lists the rotations");
        string outDir = OptionValue(args, "--out") ?? throw new CliException("unpack-weights requires '--out <checkpoint-dir>'");
        if (!Neutrino2Import.IsServerFile(weights))
        {
            throw new CliException($"'{weights}' is not a {Neutrino2Import.ServerMagic} weight file");
        }
        if (!Neutrino2Import.IsRotationFile(rotations))
        {
            throw new CliException($"'{rotations}' is not a {Neutrino2Import.RotationMagic} weight file");
        }
        if (Directory.Exists(outDir) && Directory.EnumerateFileSystemEntries(outDir).Any())
        {
            throw new CliException($"'{outDir}' is not empty");
        }
        Dtype dtype = (OptionValue(args, "--dtype") ?? "bf16").ToLowerInvariant() switch
        {
            "bf16" => Dtype.BF16,
            "f16" or "fp16" => Dtype.F16,
            "f32" or "fp32" => Dtype.F32,
            var other => throw new CliException($"--dtype {other}: bf16, f16 or f32"),
        };
        var options = new Neutrino2Import.Options
        {
            MatrixDtype = dtype,
            TransposeQ = HasOption(args, "--transpose-q"),
            VerifyHashes = !HasOption(args, "--no-verify"),
            Log = Console.WriteLine,
        };
        if (OptionValue(args, "--threads") is { } threads)
        {
            options = options with { Threads = int.TryParse(threads, out int n) && n > 0 ? n : throw new CliException("--threads takes a positive number") };
        }

        Console.WriteLine($"unpacking '{weights}' → '{outDir}' ({dtype.Label()} matrices, {options.Threads} threads)");
        CliProgress.Phase("unpack-weights");
        var report = Neutrino2Import.Unpack(weights, rotations, outDir, options);
        CliProgress.Complete($"{report.Tensors} tensors, {report.PayloadBytes} bytes");
        Console.WriteLine($"tensors:   {report.Tensors} in {report.Files.Count} files, {FormatBytes(report.PayloadBytes)}");
        Console.WriteLine($"copied:    {(report.Copied.Count > 0 ? string.Join(", ", report.Copied) : "nothing (no tokenizer.json or chat_template.jinja beside the weight file)")}");

        if (OptionValue(args, "--compare") is { } baseDir)
        {
            var layers = (OptionValue(args, "--compare-layers") ?? "0").Split(',', StringSplitOptions.RemoveEmptyEntries).Select(int.Parse);
            var scores = Neutrino2Import.CompareWithBase(outDir, baseDir, layers);
            if (scores.Count == 0)
            {
                Console.WriteLine("compare:   no attention matrix is held as plain floats, with one shape, by both checkpoints");
            }
            foreach (var (tensor, cosine) in scores)
            {
                Console.WriteLine($"compare:   {cosine,7:F4}  {tensor}");
            }
            if (scores.Count > 0 && scores.Average(s => s.Cosine) < 0.5)
            {
                Console.WriteLine("compare:   the unpacked matrices do not resemble the base model's. The rotations are being read wrongly" +
                                  (options.TransposeQ ? "." : " (try --transpose-q) or the files are of another model."));
                return ExitNegativeResult;
            }
        }
        Console.WriteLine($"done. encode it with: amql-cli encode \"{outDir}\" --out <container-dir>");
        return ExitOk;
    }
}
