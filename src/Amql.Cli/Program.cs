using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Gguf;
using Amql.Hf;
using Amql.Inference;
using Amql.Merge;
using Amql.Onnx;
using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Cli;

/// <summary>
/// amql-cli — the G0→G3 loader front-end: turn a raw HF checkpoint
/// (Qwen3.5 and similar text stacks) into a canonical VINDEX3 container,
/// then verify the container's byte equivalence from disk alone.
///
///   amql-cli encode &lt;model-dir&gt; --out &lt;container-dir&gt;
///   amql-cli verify &lt;container-dir&gt;
/// </summary>
internal static partial class Program
{
    /// <summary>The command line as <see cref="Main"/> runs it, for another host in this process (<see cref="ReplyMaking.Run"/>).</summary>
    internal static int Run(string[] args) => Main(args);

    private static int Main(string[] args)
    {
        if (args.Length == 0 || args[0] is "-h" or "--help" or "help")
        {
            PrintHelp();
            return args.Length == 0 ? ExitUsage : ExitOk;
        }
        if (args[0] is "--version" or "-V")
        {
            PrintVersion();
            return ExitOk;
        }

        // Parse global --cpu / --gpu before any command runs so the probe
        // honours the forced mode on the very first CudaShim.Enabled read.
        // --progress turns on the machine-readable protocol (also via
        // AMQL_PROGRESS=1); --verbose restores full stack traces on errors.
        bool forceCpu = false;
        bool forceGpu = false;
        bool progress = Environment.GetEnvironmentVariable("AMQL_PROGRESS") is "1" or "true";
        bool verbose = false;
        var filtered = new List<string>();
        double? maxRamGb = null;
        bool? fp4Prefill = null;
        double? gpuMemoryGb = null;
        string? maxContext = null, ropeExtend = null;
        double? maxMinutes = null;
        for (int i = 0; i < args.Length; i++)
        {
            if (args[i] == "--max-minutes")
            {
                if (i + 1 >= args.Length || !double.TryParse(args[i + 1], System.Globalization.NumberStyles.Float,
                        System.Globalization.CultureInfo.InvariantCulture, out double minutes) || minutes < 0)
                {
                    Console.Error.WriteLine("error: --max-minutes needs a number of minutes (0: no limit)");
                    return ExitUsage;
                }
                maxMinutes = minutes;
                i++;
                continue;
            }
            string a = args[i];
            if (a == "--fp4-prefill")
            {
                string? value = i + 1 < args.Length ? args[i + 1].ToLowerInvariant() : null;
                if (value is not ("on" or "off"))
                {
                    Console.Error.WriteLine("error: --fp4-prefill needs on or off");
                    return ExitUsage;
                }
                fp4Prefill = value == "on";
                i++;
                continue;
            }
            if (a == "--gpu-format")
            {
                string? format = i + 1 < args.Length ? args[i + 1].ToLowerInvariant() : null;
                if (format is not ("nvfp4" or "mxfp4" or "fp16"))
                {
                    Console.Error.WriteLine("error: --gpu-format needs nvfp4, mxfp4 or fp16");
                    return ExitUsage;
                }
                ComputeBudget.GpuWeightFormat = format switch
                {
                    "nvfp4" => GpuWeightFormat.Nvfp4,
                    "mxfp4" => GpuWeightFormat.Mxfp4,
                    _ => GpuWeightFormat.Fp16,
                };
                GpuEngine.WeightFormat = ComputeBudget.GpuWeightFormat;
                i++;
                continue;
            }
            if (a == "--kv-format")
            {
                string? format = i + 1 < args.Length ? args[i + 1].ToLowerInvariant() : null;
                if (format is not ("nvfp4" or "fp16" or "f32"))
                {
                    Console.Error.WriteLine("error: --kv-format needs f32, fp16 or nvfp4");
                    return ExitUsage;
                }
                GpuEngine.RequestedKvFormat = format;
                i++;
                continue;
            }
            if (a is "--ngram-pin" or "--ngram-format")
            {
                string? value = i + 1 < args.Length ? args[i + 1].ToLowerInvariant() : null;
                if (a == "--ngram-pin" && value is "auto" or "on" or "off")
                {
                    GpuEngine.NgramPin = value;
                }
                else if (a == "--ngram-format" && value is "stored" or "q8" or "nvfp4")
                {
                    GpuEngine.NgramFormat = value;
                }
                else
                {
                    Console.Error.WriteLine(a == "--ngram-pin" ? "error: --ngram-pin needs auto, on or off" : "error: --ngram-format needs stored, q8 or nvfp4");
                    return ExitUsage;
                }
                i++;
                continue;
            }
            if (a == "--gpu-device")
            {
                string? value = i + 1 < args.Length ? args[i + 1] : null;
                if (value is null || value.StartsWith("--", StringComparison.Ordinal))
                {
                    Console.Error.WriteLine("error: --gpu-device needs a GPU: nvidia, amd, or one from amql-cli gpus (e.g. amd:1)");
                    return ExitUsage;
                }
                GpuRuntime.Requested = value;
                i++;
                continue;
            }
            if (a is "--loop-iterations" or "--loop-exit")
            {
                string? value = i + 1 < args.Length ? args[i + 1] : null;
                if (LoopDepth.SetOption(a, value) is { } error)
                {
                    Console.Error.WriteLine($"error: {error}");
                    return ExitUsage;
                }
                i++;
                continue;
            }
            if (a is "--expert-count" or "--expert-coverage")
            {
                var limit = ExpertLimit.Requested;
                if (ExpertLimit.SetOption(a, i + 1 < args.Length ? args[i + 1] : null, ref limit) is { } error)
                {
                    Console.Error.WriteLine($"error: {error}");
                    return ExitUsage;
                }
                ExpertLimit.Requested = limit;
                i++;
                continue;
            }
            if (a is "--max-context" or "--rope-extend")
            {
                string? value = i + 1 < args.Length ? args[i + 1] : null;
                if (value is null || value.StartsWith("--", StringComparison.Ordinal))
                {
                    Console.Error.WriteLine(a == "--max-context" ? "error: --max-context needs a length, e.g. 1M"
                        : $"error: --rope-extend needs {string.Join(", ", ContextExtension.Methods)}");
                    return ExitUsage;
                }
                if (a == "--max-context") maxContext = value; else ropeExtend = value;
                i++;
                continue;
            }
            if (a is "--max-ram" or "--gpu-memory")
            {
                if (i + 1 >= args.Length ||
                    !double.TryParse(args[i + 1], System.Globalization.NumberStyles.Float,
                        System.Globalization.CultureInfo.InvariantCulture, out double gb) || gb < 0 ||
                    (a == "--max-ram" && gb == 0))
                {
                    Console.Error.WriteLine($"error: {a} needs a size in GiB, e.g. {a} 10");
                    return ExitUsage;
                }
                if (a == "--max-ram") maxRamGb = gb; else gpuMemoryGb = gb;
                i++;
                continue;
            }
            if (a == "--cpu") { forceCpu = true; continue; }
            if (a == "--gpu") { forceGpu = true; continue; }
            if (a == "--progress") { progress = true; continue; }
            if (a == "--verbose") { verbose = true; continue; }
            filtered.Add(a);
        }
        if (ropeExtend is not null && maxContext is null)
        {
            Console.Error.WriteLine("error: --rope-extend needs --max-context");
            return ExitUsage;
        }
        if (maxContext is not null)
        {
            try
            {
                ContextExtension.Requested = ContextExtension.Parse(maxContext, ropeExtend);
            }
            catch (FormatException e)
            {
                Console.Error.WriteLine($"error: {e.Message}");
                return ExitUsage;
            }
        }
        if (forceCpu && forceGpu)
        {
            Console.Error.WriteLine("error: --cpu and --gpu are mutually exclusive");
            return ExitUsage;
        }
        s_forcedCpu = forceCpu;
        s_forcedGpu = forceGpu;
        if (forceCpu)
        {
            CudaShim.ForceDisable();
            MergeGpu.ForceDisable();
        }
        else if (forceGpu)
        {
            CudaShim.ForceEnable();
            MergeGpu.ForceEnable();
        }
        // When neither flag is given, CudaShim auto-detects (the default).

        // --max-ram / --gpu-memory size the lean working set, and asking for a
        // RAM ceiling selects it unless a weight mode was chosen explicitly.
        if (maxRamGb is { } ram)
        {
            ComputeBudget.LeanRamBytes = (long)(ram * (1L << 30));
            if (Environment.GetEnvironmentVariable("AMQL_WEIGHTS") is null)
            {
                Environment.SetEnvironmentVariable("AMQL_WEIGHTS", "lean");
            }
        }
        if (gpuMemoryGb is { } vram)
        {
            ComputeBudget.GpuMemoryBytes = (long)(vram * (1L << 30));
        }
        if (fp4Prefill is { } prefillOnTensorCores)
        {
            CudaShim.SetFp4Prefill(prefillOnTensorCores);
        }
        // The notice goes to a person at a console, on stderr: piped output (JSON, TSV, the
        // --progress protocol) stays exactly what the command writes.
        if (!progress && !Console.IsErrorRedirected)
        {
            Console.Error.WriteLine($"amql-cli — {CopyrightNotice} — {ProjectUrl}");
        }

        args = filtered.ToArray();
        // --help or -h after a command (amql-cli distil fact --help): that command family's lines of
        // the help, not the command run without its required options.
        if (args.Length > 1 && args[1..].Any(a => a is "--help" or "-h"))
        {
            Console.WriteLine(CliHelp.FamilyUsage(HelpBody, args[0]) ?? HelpBody);
            return ExitOk;
        }
        CliProgress.Configure(args[0], progress, verbose);
        // A training run is not killed at its time limit: it pauses at a safe point and saves.
        s_maxMinutes = maxMinutes;
        if (args[0] is not ("train" or "train-loop"))
        {
            StartWatchdog(args[0], maxMinutes);
        }
        // Running a container at 4 bits means its GPTQ copy (built beside it once),
        // not each weight rounded to nearest as it loads.
        if (ComputeBudget.GpuWeightFormat is GpuWeightFormat.Nvfp4 or GpuWeightFormat.Mxfp4 &&
            args[0] is "generate" or "bench" && args.Length > 1 && File.Exists(Path.Combine(args[1], "index.json")))
        {
            args[1] = Amql.Merge.Fp4Cache.Resolve(args[1],
                ComputeBudget.GpuWeightFormat == GpuWeightFormat.Nvfp4 ? Amql.Merge.Fp4Format.Nvfp4 : Amql.Merge.Fp4Format.Mxfp4,
                line => Console.Error.WriteLine($"gpu-format: {line}"));
        }

        int result;
        try
        {
            result = args[0] switch
            {
                "encode" => Encode(args[1..]),
                "bootstrap" => Bootstrap(args[1..]),
                "unpack-weights" => UnpackWeights(args[1..]),
                "download" => Download(args[1..]),
                "upload" => Upload(args[1..]),
                "verify" => Verify(args[1..]),
                "synth-model" => SynthModel(args[1..]),
                "tokens" => Tokens(args[1..]),
                "decode" => Decode(args[1..]),
                "route" => Route(args[1..]),
                "path" => PathCmd(args[1..]),
                "generate" or "bench" when TensorParallelRequested(args) => WithTensorParallel(args),
                "generate" => Generate(args[1..]),
                "transcribe" => Transcribe(args[1..]),
                "image" => ImageCommand(args[1..]),
                "speak" => Speak(args[1..]),
                "bench" => Bench(args[1..]),
                "tp-worker" => TpWorker(args[1..]),
                "gpus" => Gpus(args[1..]),
                "inspect-token" => InspectToken(args[1..]),
                "change-tensor" => ChangeTensor(args[1..]),
                "edit-tensor" => EditTensor(args[1..]),
                "save-lora" => SaveLora(args[1..]),
                "virtual-tokens" => VirtualTokensCommand(args[1..]),   // Program.VirtualTokens.cs
                "peft-lora" => PeftLoraConvert(args[1..]),
                "export" => Export(args[1..]),
                "to-gguf" => ToGguf(args[1..]),
                "from-gguf" => FromGguf(args[1..]),
                "export-mtp" => ExportMtp(args[1..]),
                "generate-mtp" => GenerateMtp(args[1..]),
                "quantise" or "quantize" => Quantise(args[1..]),
                "attach" => AttachPart(args[1..]),
                "loop-check" => LoopCheck(args[1..]),
                "fold" => Fold(args[1..]),
                "settings" => Settings(args[1..]),
                "adapter-run" => AdapterRunCommand(args[1..]),
                "collect-mtp" => CollectMtp(args[1..]),
                "fit-mtp" => FitMtp(args[1..]),
                "layers" => Layers(args[1..]),
                "import" => Import(args[1..]),
                "moe-ify" => MoeIfy(args[1..]),
                "moe-eval" => MoeEval(args[1..]),
                "expert-map" => MapExperts(args[1..]),
                "expert-add" => AddExpert(args[1..]),
                "expert-merge" => MergeExperts(args[1..]),
                "expert-hint-eval" => ExpertHintEval(args[1..]),
                "expert-context-eval" => ExpertContextEval(args[1..]),
                "moe-router" => MoeRouterCmd(args[1..]),
                "moe-merge" => MoeMerge(args[1..]),
                "prune" => Prune(args[1..]),
                "fine-tune" => FineTune(args[1..]),
                "bake-predicate" => BakePredicate(args[1..]),
                "distil" or "distill" => Distil(args[1..]),
                "block-data" => BlockData(args[1..]),
                "train-block" => TrainBlock(args[1..]),
                "train-loop" => TrainLoop(args[1..]),
                "drafter" => Drafter(args[1..]),
                "bake-patch" => BakePatch(args[1..]),
                "lora-train" => LoraTrain(args[1..]),
                "dynamic-adapters" => DynamicAdaptersCommand(args[1..]),
                "train" => Train(args[1..]),
                "persona" => PersonaCommand(args[1..]),
                "classify" when IsClassifyDataCommand(args) => ClassifyData(args[1..]),
                "tokenizer" => TokenizerCommand(args[1..]),
                "tool-trace" => ToolTrace(args[1..]),
                "kv-probe" => KvProbe(args[1..]),
                "context" => ContextCommand(args[1..]),
                "graph" => GraphCommand(args[1..]),
                "entail" => EntailCommand(args[1..]),
                "ngram" => NGramCommand(args[1..]),
                "memory" => MemoryCommand(args[1..]),
                "classify" => Classify(args[1..]),
                "validate" => Validate(args[1..]),
                "tool-eval" => ToolEval.Run(args[1..], OptionValue, HasOption),
                "swe-bench" => SweBench.Run(args[1..], OptionValue, HasOption),
                "decide" or "decisions" => Decide(args[1..]),
                "convert-to-classifier" => ConvertToClassifier(args[1..]),
                "convert-to-embedding" => ConvertToEmbedding(args[1..]),
                "export-onnx" => ExportOnnx(args[1..]),
                "create-model" => CreateModel(args[1..]),
                "strip" => Strip(args[1..]),
                "optimise" or "optimize" => Optimise(args[1..]),
                "convert-mixer" => ConvertMixerCommand(args[1..]),
                "weights" => Weights(args[1..]),
                "attention-patch" => AttentionPatch(args[1..]),
                "oracle" => OracleCommand(args[1..]),
                _ => throw new CliException($"unknown command '{args[0]}'"),
            };
        }
        catch (CliException e)
        {
            Console.Error.WriteLine($"error: {e.Message}");
            Console.Error.WriteLine("run 'amql-cli help' for usage");
            result = ExitUsage;
        }
        catch (MergeException e)
        {
            Console.Error.WriteLine($"error: {e.Message}");
            result = ExitUsage;
        }
        catch (GpuMemoryCapException e)
        {
            Console.Error.WriteLine($"error: {e.Message}");
            result = ExitUsage;
        }
        catch (Exception e)
        {
            // A clean single-line error by default; the stack trace is a
            // debugging aid, so it is reserved for --verbose (TODO.md item 2).
            Console.Error.WriteLine($"error: {e.Message}");
            if (CliProgress.Verbose)
            {
                Console.Error.WriteLine(e.ToString());
            }
            else
            {
                Console.Error.WriteLine("re-run with --verbose for the full stack trace");
            }
            result = ExitUsage;
        }
        CliProgress.EndFragmentLine();
        return result;
    }

    /// <summary>Documented exit codes (TODO.md item 6):</summary>
    /// <remarks>
    ///   0 — success (the command produced its answer, whatever it was);
    ///   1 — a legitimate negative result: the command ran fine and the
    ///       answer is 'not found' / 'not satisfied' (path found no chain
    ///       within budget, verify's integrity check failed). Emit a
    ///       ##amql-result line so front-ends can read the reason;
    ///   2 — usage or runtime error (bad arguments, unreadable input, an
    ///       unsupported operator, an exception).
    /// </remarks>
    private const int ExitOk = 0;
    private const int ExitNegativeResult = 1;
    private const int ExitUsage = 2;
    private const int ExitTimedOut = 124;

    // Commands that build or convert (and may rightly take hours) run without a
    // limit unless one is given; everything else stops at DefaultMaxMinutes.
    private const double DefaultMaxMinutes = 120;
    private static readonly HashSet<string> Builders = new(StringComparer.Ordinal)
    {
        "encode", "download", "upload", "verify", "export", "to-gguf", "from-gguf", "export-mtp", "quantise", "quantize",
        "import", "moe-ify", "moe-merge", "prune", "fine-tune", "lora-train", "dynamic-adapters", "convert-to-classifier",
        "convert-to-embedding", "export-onnx", "create-model", "strip", "optimise", "optimize", "convert-mixer", "attach", "loop-check", "fold", "adapter-run", "fit-mtp", "collect-mtp", "block-data", "train-block", "drafter",
        "tokenizer", "unpack-weights",
    };
    private static System.Threading.Timer? _watchdog;

    /// <summary>Stops the process when a command runs past its time limit
    /// (<c>--max-minutes</c>, else <c>AMQL_MAX_MINUTES</c>, else the default), so
    /// a job that fell back to a slow path cannot run on for hours unwatched.</summary>
    private static void StartWatchdog(string command, double? asked)
    {
        double minutes = asked
            ?? (double.TryParse(Environment.GetEnvironmentVariable("AMQL_MAX_MINUTES"), System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out double env) ? env
            : Builders.Contains(command) || command is "serve" or "tp-worker" ? 0 : DefaultMaxMinutes);
        if (minutes <= 0)
        {
            return;
        }
        _watchdog = new System.Threading.Timer(_ =>
        {
            Console.Out.Flush();
            Console.Error.WriteLine();
            Console.Error.WriteLine($"error: {command} stopped after {minutes:0.#} minutes (--max-minutes, or AMQL_MAX_MINUTES; 0 for no limit)");
            Environment.Exit(ExitTimedOut);
        }, null, TimeSpan.FromMinutes(minutes), Timeout.InfiniteTimeSpan);
    }


    // ── encode ──────────────────────────────────────────────────────────────

    private static int Encode(string[] args)
    {
        var source = Arg(args, 0) ?? throw new CliException("encode requires a model directory or a Hugging Face URL / repo id");
        string? outDir = OptionValue(args, "--out");
        if (outDir is null)
        {
            throw new CliException("encode requires '--out <container-dir>'");
        }

        // A Hugging Face URL or owner/name is downloaded first, then encoded like a local checkpoint.
        string modelDir = source;
        string? modelId = null;
        if (!Directory.Exists(source) && Amql.Hf.HfDownloader.TryParse(source, OptionValue(args, "--revision")) is { } hub)
        {
            modelDir = DownloadFromHub(hub, args);
            modelId = hub.Name;
        }
        else if (!Directory.Exists(source))
        {
            throw new CliException($"'{source}' is neither a local checkpoint directory nor a Hugging Face URL or owner/name");
        }

        Console.WriteLine($"encoding '{modelDir}' → '{outDir}'");
        CliProgress.Phase("encode");
        var report = ModelToContainer.Encode(modelDir, outDir, modelId,
            new ArchMapper.EncodeOptions
            {
                IncludeVision = !HasOption(args, "--no-vision"),
                IncludeMtp = !HasOption(args, "--no-mtp"),
                Architecture = OptionValue(args, "--architecture") is { } definition
                    ? Amql.Hf.Bootstrap.ArchitectureDefinition.Load(definition)
                    : null,
            });
        CliProgress.Complete($"{report.Tensors} tensors, {report.PayloadBytes} bytes");

        Console.WriteLine();
        Console.WriteLine($"model:        {report.ModelId}");
        Console.WriteLine($"encoding:     {report.Encoding}");
        Console.WriteLine($"tensors:      {report.Tensors}");
        Console.WriteLine($"payload:      {FormatBytes(report.PayloadBytes)}");
        Console.WriteLine($"tokenizer:    {(report.TokenizerCopied ? "tokenizer.json copied" : "not found")}");
        if (report.AncillaryCopied.Count > 0)
        {
            Console.WriteLine($"ancillary:    {string.Join(", ", report.AncillaryCopied)}");
        }
        foreach (var (repId, write) in report.Segments.OrderBy(s => s.Key))
        {
            Console.WriteLine($"  {repId}: {write.PayloadBytes} bytes  payload_sha={Short(write.PayloadSha256Hex)}  segment_sha={Short(write.SegmentSha256Hex)}");
        }
        Console.WriteLine("done. run 'amql-cli verify <container-dir>' for integrity + runtime readiness.");
        return 0;
    }

    // ── download ───────────────────────────────────────────────────────────

    private static int Download(string[] args)
    {
        var source = FirstPositional(args, "--out", "--revision") ?? throw new CliException("download requires a Hugging Face URL or owner/name");
        var hub = Amql.Hf.HfDownloader.TryParse(source, OptionValue(args, "--revision"))
                  ?? throw new CliException($"'{source}' is not a Hugging Face model URL or owner/name");
        string dir = DownloadFromHub(hub, args, OptionValue(args, "--out"));
        Console.WriteLine($"done. encode it with: amql-cli encode \"{dir}\" --out <container-dir>");
        CliProgress.Result(new { directory = dir, repo = hub.Repo, revision = hub.Revision });
        return 0;
    }

    /// <summary><c>upload &lt;dir&gt; &lt;owner/name&gt; [--public] [--revision main] [--message "…"] [--dry-run]</c>:
    /// publishes a folder (a container with its adapters and card) as a Hub model in one commit.
    /// A repository it makes is private unless --public is given.</summary>
    private static int Upload(string[] args)
    {
        var pos = Positionals(args, "--revision", "--message");
        if (pos.Length < 2)
        {
            throw new CliException("upload requires a folder and a Hub model id, e.g. 'amql-cli upload containers/my-model me/my-model'");
        }
        string dir = pos[0], repo = pos[1];
        if (!Directory.Exists(dir))
        {
            throw new CliException($"no folder '{dir}'");
        }
        var files = Amql.Hf.HfUploader.Files(dir);
        Console.WriteLine($"{files.Count} files, {Amql.Hf.HfDownloader.FormatBytes(files.Sum(f => f.Size))}, to https://huggingface.co/{repo}" +
                          $" ({(HasOption(args, "--public") ? "public" : "private unless it exists already")})");
        if (HasOption(args, "--dry-run"))
        {
            foreach (var f in files)
            {
                Console.WriteLine($"  {f.Path}  {Amql.Hf.HfDownloader.FormatBytes(f.Size)}");
            }
            return 0;
        }
        CliProgress.Phase("upload");
        try
        {
            var result = Amql.Hf.HfUploader.UploadAsync(dir, new Amql.Hf.HfUploadOptions
            {
                Repo = repo,
                Revision = OptionValue(args, "--revision") ?? "main",
                Private = !HasOption(args, "--public"),
                Message = OptionValue(args, "--message"),
            }, line => Console.WriteLine($"  {line}")).GetAwaiter().GetResult();
            int sent = result.Files.Count(f => f.Sent);
            Console.WriteLine($"done: {sent} of {result.Files.Count} files sent ({Amql.Hf.HfDownloader.FormatBytes(result.Files.Where(f => f.Sent).Sum(f => f.Size))}), {result.PageUrl}");
            CliProgress.Result(new { repo = result.Repo, revision = result.Revision, commit = result.CommitUrl, sent, files = result.Files.Count });
            return 0;
        }
        catch (Amql.Hf.HfDownloadException e)
        {
            throw new CliException(e.Message);
        }
    }

    /// <summary>Downloads a Hub model (to --download-dir, the given folder, or the cache) with progress, and returns the folder.</summary>
    private static string DownloadFromHub(Amql.Hf.HfModelRef hub, string[] args, string? directory = null)
    {
        directory ??= OptionValue(args, "--download-dir");
        Console.WriteLine($"downloading {hub} from {hub.PageUrl}");
        CliProgress.Phase("download");
        string? lastFile = null;
        int lastTenth = -1;
        try
        {
            var result = Amql.Hf.HfDownloader.DownloadAsync(hub, directory, token: null, allFiles: HasOption(args, "--all-files"),
                log: line => Console.WriteLine($"  {line}"),
                progress: p =>
                {
                    CliProgress.Advance(p.Done, p.Total, p.File);
                    // A line per tenth of each large file keeps a console readable.
                    int tenth = p.FileTotal > 0 ? (int)(10 * p.FileDone / p.FileTotal) : 10;
                    if (p.File != lastFile)
                    {
                        lastFile = p.File;
                        lastTenth = -1;
                    }
                    if (p.FileTotal >= 64L << 20 && tenth != lastTenth)
                    {
                        lastTenth = tenth;
                        Console.WriteLine($"  [{p.FileIndex}/{p.FileCount}] {p.File}: {Amql.Hf.HfDownloader.FormatBytes(p.FileDone)} of " +
                                          $"{Amql.Hf.HfDownloader.FormatBytes(p.FileTotal)}" +
                                          (p.BytesPerSecond > 0 ? $" ({Amql.Hf.HfDownloader.FormatBytes((long)p.BytesPerSecond)}/s)" : ""));
                    }
                }).GetAwaiter().GetResult();
            Console.WriteLine($"downloaded:   {result.Directory}");
            return result.Directory;
        }
        catch (Amql.Hf.HfDownloadException e)
        {
            throw new CliException(e.Message);
        }
        catch (HttpRequestException e)
        {
            throw new CliException($"could not reach the Hugging Face Hub: {e.Message}");
        }
    }

    // ── verify ─────────────────────────────────────────────────────────────

    private static int Verify(string[] args)
    {
        var containerDir = Arg(args, 0) ?? throw new CliException("verify requires a container directory");

        using var container = Vindex3Container.Open(containerDir);
        var index = container.Index;

        Console.WriteLine($"container:  {containerDir}");
        Console.WriteLine($"index:      schema {index.Version} authority {index.Authority} model '{index.Model}' family '{index.Family}'");
        Console.WriteLine($"graph:      schema {container.Graph?.Schema} components={container.Graph?.Components.Count} objects={container.Graph?.Objects.Count}");

        // Byte equivalence: recompute all hashes from disk alone.
        var report = container.VerifyIntegrity();
        Console.WriteLine("integrity:");
        foreach (var check in report.Checks)
        {
            Console.WriteLine($"  [{(check.Ok ? "ok" : "FAIL")}] {check.Representation}{(check.Detail is null ? string.Empty : $" — {check.Detail}")}");
        }
        if (!report.Ok)
        {
            Console.Error.WriteLine("integrity verification FAILED — the container diverges from its index");
            CliProgress.Result(new { integrity = false, failed = report.Checks.Count(c => !c.Ok), checks = report.Checks.Count });
            return ExitNegativeResult; // a real answer: the container is diverged
        }

        if (container.Graph?.Image != null)
        {
            Console.WriteLine("runtime readiness:");
            try
            {
                using var model = NativeImageModel.Load(containerDir);
                Console.WriteLine($"  [served] native image generation ({model.Quantization})");
            }
            catch (ImageException e)
            {
                Console.WriteLine($"  [refused] {e.Message}");
            }
            return 0;
        }

        // Operand resolution on real weights: tensor tables, shapes, stored
        // dtypes and payload widening all exercised from the container alone.
        using var store = container.CreateOperandStore();
        Console.WriteLine("operands:");
        // The probes are shape-specific (a Qwen3.5-style stack with at least
        // four layers and linear attention). Containers that legitimately do
        // not have those tensors — the 2-layer synth-model, a merged or pruned
        // stack — skip the probes instead of failing verification (TODO.md item 4).
        int probed = 0;
        void Probe(string objectId, string tensorName, string? note = null)
        {
            try
            {
                var operand = store.Resolve(objectId, tensorName);
                Console.WriteLine($"  {objectId}/{tensorName}: {operand.Dtype.Label()} shape=[{string.Join("x", operand.Shape)}]{(note is null ? string.Empty : $" ({note})")}");
                probed++;
            }
            catch (Exception e) when (e is not OutOfMemoryException)
            {
                Console.WriteLine($"  {objectId}/{tensorName}: [skipped — {e.Message}]");
            }
        }
        Probe("target.decoder_stack", "3.self_attn.q_proj.weight");
        Probe("target.decoder_stack", "0.linear_attn.in_proj_qkv.weight");
        Probe("target.decoder_stack", "0.linear_attn.A_log", "precision exception");
        try
        {
            var norms = store.Resolve("target.final_norm", "weight");
            var widened = Amql.Safetensors.BitPattern.WidenToF32(norms.Dtype, norms.Payload);
            float firstNorm = widened[0];
            Console.WriteLine($"  final_norm/weight: {widened.Length} f32 values (first={firstNorm:F4}, dtype {norms.Dtype.Label()})");
            probed++;
        }
        catch (Exception e) when (e is not OutOfMemoryException)
        {
            Console.WriteLine($"  final_norm/weight: [skipped — {e.Message}]");
        }
        Console.WriteLine(probed == 0
            ? "operand store: no shape-specific probe matched this container (integrity above is unaffected)"
            : $"operand store: {store.TouchedObjects.Count} objects touched, {store.Loads} loads ({probed} probes)");

        // Runtime readiness: plan the primary text component and report the
        // operator boundary — which persisted primitives this build serves
        // and which it refuses (fail-closed, by name).
        Console.WriteLine("runtime readiness:");
        Console.WriteLine(Census(container));
        if (ModernBertEncoder.Serves(container))
        {
            // Encoders run on their own kernels, not the decoder planner.
            try
            {
                var encoder = ModernBertEncoder.Load(container, store);
                bool head = container.Graph!.Components[0].Execution?.OptionMarker is not null;
                Console.WriteLine($"  [served] ModernBERT encoder: {encoder.NumLayers} layers, hidden {encoder.HiddenSize}, " +
                                  $"{encoder.NumHeads} heads, context {encoder.ContextLength}" +
                                  (head ? " — option-marker head present: run 'amql-cli decide'" : string.Empty));
            }
            catch (UnsupportedOperatorException e)
            {
                Console.WriteLine($"  [refused] {e.Message}");
            }
            return 0;
        }
        try
        {
            var plan = Planner.Plan(container, "target", store);
            Console.WriteLine("  [served] the primary text decoder plans and executes.");
            Console.WriteLine($"  layers: {plan.Layers.Count}, hidden: {plan.HiddenSize}, embedding: {(plan.Embedding is null ? "none" : plan.Embedding.VocabSize.ToString())}, head: {(plan.Output is null ? "none (tied?)" : plan.Output.VocabSize.ToString())}");
        }
        catch (UnsupportedOperatorException e)
        {
            Console.WriteLine($"  [refused] {e.Message}");
        }
        return 0;
    }

    private static string Census(Vindex3Container container)
    {
        var graph = container.Graph;
        if (graph is null)
        {
            return "  (no system graph recorded)";
        }
        var lines = new List<string>();
        foreach (var component in graph.Components)
        {
            lines.Add($"  component '{component.Id}' role={component.Role} layers={component.NumLayers} hidden={component.HiddenSize}");
            if (component.Attention is not null)
            {
                foreach (var group in component.Attention.GroupBy(p => p.Operator).OrderBy(g => g.Key))
                {
                    lines.Add($"    operator '{group.Key}': {group.Count()} layers");
                }
            }
            foreach (var obj in graph.Objects.Where(o => o.Component == component.Id))
            {
                string reps = obj.Representations.Count == 0 ? "carried" : string.Join(",", obj.Representations.Select(r => r.Encoding));
                string bindings = string.Join(", ", obj.SourceBindings.Select(b => $"{b.TensorPrefix}.*({b.Tensors})"));
                lines.Add($"    object '{obj.Id}' kind={obj.Kind} reps=[{reps}] bindings=[{(bindings.Length == 0 ? "-" : bindings)}]");
            }
        }
        return string.Join(Environment.NewLine, lines);
    }

    // ── synth-model ────────────────────────────────────────────────────────

    private static int SynthModel(string[] args)
    {
        var dir = Arg(args, 0) ?? throw new CliException("synth-model requires an output directory");
        string family = OptionValue(args, "--family") ?? "qwen3_5";
        if (family == Amql.Hf.SyntheticLfm3Checkpoint.Family)
        {
            Amql.Hf.SyntheticLfm3Checkpoint.Write(dir);
            Console.WriteLine($"wrote an executable 4-layer LFM3-shaped checkpoint (conv, full, conv, sliding) to '{dir}'");
            return 0;
        }
        if (family == Amql.Hf.SyntheticA2dQwen3Checkpoint.Family)
        {
            Amql.Hf.SyntheticA2dQwen3Checkpoint.Write(dir);
            Console.WriteLine($"wrote an executable 2-layer A2D-Qwen3 masked diffusion checkpoint to '{dir}' " +
                              $"(mask token {Amql.Hf.SyntheticA2dQwen3Checkpoint.MaskTokenId})");
            return 0;
        }
        if (family != "qwen3_5")
        {
            throw new CliException($"synth-model --family '{family}' — expected qwen3_5, lfm3 or a2d-qwen3");
        }
        Amql.Hf.SyntheticCheckpoint.Write(dir);
        Console.WriteLine($"wrote an executable 2-layer Qwen3.5-shaped demo checkpoint to '{dir}'\n" +
                          "encode it:  amql-cli encode <dir> --out <container>\n" +
                          "then run:   amql-cli generate <container> --tokens 0,1 --steps 8\n" +
                          "            amql-cli inspect-token <container> 2 --tokens 0,1");
        return 0;
    }

    // ── tokens / decode (text ↔ ids via the model's tokenizer) ─────────────

    private static int Tokens(string[] args)
    {
        var modelDir = RequiredModelDir(args);
        string text = FirstPositional(args, "--model-dir", "--tokenizer", "--patch") ?? throw new CliException("tokens requires a text argument (quote it)");
        var tokenizer = Tokenizer(modelDir);
        LoadTokenizerPatch(args);

        var result = tokenizer.Encode(text);
        Console.WriteLine($"text:    {text}");
        Console.WriteLine($"tokens:  {result.Ids.Count}");
        foreach (var piece in result.Pieces)
        {
            Console.WriteLine($"  {piece.Id,6}  {(piece.IsSpecial ? "special " : "        ")}{(piece.Representation ?? "-")}  →  {piece.DecodedText ?? "-"}");
        }
        Console.WriteLine($"decoded: {result.ToDecodedText()}");
        return 0;
    }

    private static int Decode(string[] args)
    {
        var modelDir = RequiredModelDir(args);
        var ids = ParseIntList(FirstPositional(args, "--model-dir", "--tokenizer", "--patch"), fallback: Array.Empty<int>());
        if (ids.Length == 0)
        {
            throw new CliException("decode requires token ids, e.g. 'amql-cli decode --tokenizer <checkpoint-dir> 9419,11'");
        }
        var tokenizer = Tokenizer(modelDir);
        LoadTokenizerPatch(args);
        var text = tokenizer.Decode(ids);
        Console.WriteLine($"ids {string.Join(",", ids)} → \"{text}\"");
        foreach (var id in ids)
        {
            var info = tokenizer.TokenInfo(id);
            Console.WriteLine($"  {id,6}  {(info.IsSpecial ? "special " : "        ")}{info.Representation ?? "-"}");
        }
        return 0;
    }

    /// <summary>tokens/decode are tokenizer-only — they never load weights,
    /// so a patch is accepted (and parsed, so typos surface) but cannot
    /// influence the output.</summary>
    private static void LoadTokenizerPatch(string[] args)
    {
        string? path = OptionValue(args, "--patch");
        if (path is null)
        {
            return;
        }
        var patch = WeightPatch.Load(path);
        Console.WriteLine($"patch: {path} ({patch.Entries.Count} tensor{(patch.Entries.Count == 1 ? string.Empty : "s")}) — " +
                          "the tokenizer path is unaffected by weight patches");
    }

    /// <summary>The checkpoint directory whose tokenizer.json converts text ↔
    /// ids. The prime name is <c>--tokenizer</c> (a checkpoint dir, NOT the
    /// container dir — containers hold weights only); <c>--model-dir</c> is
    /// kept as an alias.</summary>
    private static string? TokenizerDir(string[] args) =>
        OptionValue(args, "--tokenizer") ?? OptionValue(args, "--model-dir");

    /// <summary>Resolves the tokenizer source for a command that already
    /// opened a container: an explicit flag wins, then the container's own
    /// tokenizer.json (copied in at encode time), otherwise a typed
    /// error.</summary>
    private static string ResolveTokenizerDir(string? containerDir, string[] args)
    {
        var dir = TokenizerDir(args);
        if (dir is not null)
        {
            return dir;
        }
        if (containerDir is not null && File.Exists(Path.Combine(containerDir, "tokenizer.json")))
        {
            return containerDir;
        }
        throw new CliException(
            "this command needs text, which requires a tokenizer — pass '--tokenizer <checkpoint-dir>' " +
            "(alias: --model-dir), or use a container that was encoded with a tokenizer.json beside it. " +
            "The positional argument is the VINDEX3 container directory (encode output); it carries the " +
            "tokenizer only when encode found one in the checkpoint.");
    }

    private static string RequiredModelDir(string[] args)
    {
        var modelDir = TokenizerDir(args);
        if (modelDir is null)
        {
            throw new CliException(
                "this command needs text, which requires the checkpoint directory containing the " +
                "model's tokenizer.json — pass '--tokenizer <checkpoint-dir>' (alias: --model-dir). " +
                "The positional argument is the VINDEX3 container directory (encode output); it " +
                "holds weights only, no tokenizer.");
        }
        return modelDir;
    }

    private static HfTokenizer Tokenizer(string modelDir) => HfTokenizer.FromModelDir(modelDir);

    /// <summary>Reads stop-token ids from generation_config.json (eos_token_id)
    /// and tokenizer_config.json (eos_token), plus the common end-of-turn
    /// markers. Mirrors the server's StopTokens.Resolve but stays CLI-local.</summary>
    private static IReadOnlySet<int> ResolveStopTokens(string dir, HfTokenizer tokenizer)
    {
        var ids = new HashSet<int>();
        string generation = Path.Combine(dir, "generation_config.json");
        if (File.Exists(generation))
        {
            using var doc = System.Text.Json.JsonDocument.Parse(File.ReadAllBytes(generation));
            if (doc.RootElement.TryGetProperty("eos_token_id", out var eos))
            {
                if (eos.ValueKind == System.Text.Json.JsonValueKind.Number)
                {
                    ids.Add(eos.GetInt32());
                }
                else if (eos.ValueKind == System.Text.Json.JsonValueKind.Array)
                {
                    foreach (var e in eos.EnumerateArray())
                    {
                        ids.Add(e.GetInt32());
                    }
                }
            }
        }
        string config = Path.Combine(dir, "tokenizer_config.json");
        if (File.Exists(config))
        {
            using var doc = System.Text.Json.JsonDocument.Parse(File.ReadAllBytes(config));
            if (doc.RootElement.TryGetProperty("eos_token", out var eos))
            {
                string? content = eos.ValueKind == System.Text.Json.JsonValueKind.String ? eos.GetString()
                    : eos.ValueKind == System.Text.Json.JsonValueKind.Object && eos.TryGetProperty("content", out var c) ? c.GetString()
                    : null;
                if (content is not null && tokenizer.AddedTokenId(content) is { } id)
                {
                    ids.Add(id);
                }
            }
        }
        // What the chat template ends an assistant's turn with.
        try
        {
            if (ChatTemplate.Load(dir) is { } template && TurnMarks.ReplyEnd(tokenizer, template.Dialect) is { } end)
            {
                ids.Add(end);
            }
        }
        catch (ChatTemplateException)
        {
            // A template that cannot be read ends no turn; --chat says what is wrong with it.
        }
        return ids;
    }

    // ── route: relationship probing between two tokens ─────────────────────

    /// <summary>First token id of a word in its in-context form: the leading
    /// space is merged into the token ("ĠFrance"), which is what the model
    /// actually continues with; falls back to the standalone spelling.</summary>
    private static int FirstContinuationId(HfTokenizer tokenizer, string word)
    {
        var spaced = tokenizer.EncodeToIds(" " + word);
        if (spaced.Count > 0)
        {
            return spaced[0];
        }
        return tokenizer.EncodeToIds(word).FirstOrDefault(-1);
    }

    private static int Route(string[] args)
    {
        var containerDir = Arg(args, 0) ?? throw new CliException("route requires a container directory");
        // A and B are positionals 2 and 3 — the container already consumed.
        var rest = args.Skip(1).ToArray();
        string a = FirstPositional(rest, "--tokenizer", "--model-dir", "--top", "--templates",
            "--trace-layer-start", "--trace-layer-end", "--corrupt", "--component", "--patch") ??
            throw new CliException("route requires two tokens, e.g. 'amql-cli route <container> France Paris --tokenizer <checkpoint-dir>'");
        string b = SecondPositional(rest, "--tokenizer", "--model-dir", "--top", "--templates",
            "--trace-layer-start", "--trace-layer-end", "--corrupt", "--component", "--patch") ??
            throw new CliException("route requires two tokens: 'amql-cli route <container> <A> <B>'");
        var modelDir = ResolveTokenizerDir(containerDir, args);

        var options = new RouteOptions(
            Top: IntOption(args, "--top", 5),
            MaxTemplates: IntOption(args, "--templates", 8),
            TraceLayerStart: IntOption(args, "--trace-layer-start", 8),
            TraceLayerEnd: IntOption(args, "--trace-layer-end", 24),
            NoTrace: args.Contains("--no-trace"),
            CorruptToken: OptionValue(args, "--corrupt") ?? "the");
        string component = OptionValue(args, "--component") ?? "target";

        using var container = Vindex3Container.Open(containerDir);
        var patch = LoadPatch(args, container);
        Console.WriteLine($"container: {containerDir} (weights)   tokenizer: {modelDir} (checkpoint)");
        var tokenizer = Tokenizer(modelDir);

        CliProgress.Phase("probe", options.MaxTemplates);
        var (links, notes) = RelationRouter.Route(container, component, tokenizer, a, b, options, CliProgress.FragmentWriter, patch);
        foreach (var note in notes)
        {
            Console.WriteLine($"note: {note}");
        }
        Console.WriteLine();
        foreach (var link in links.Take(options.Top))
        {
            var topCoord = link.Coordinates.FirstOrDefault();
            string coordTag = topCoord is null
                ? string.Empty
                : $" @ {topCoord.Layer},{topCoord.Head},{topCoord.QueryPos},{topCoord.KeyPos}";
            Console.WriteLine($"{a} -> {link.Relation} ({link.Score:0.00}{coordTag}) -> {b}");
            foreach (var c in link.Coordinates.Skip(1).Take(3))
            {
                Console.WriteLine($"     @ L{c.Layer} H{c.Head} ({c.QueryPos}->{c.KeyPos}) {c.Weight:0.00}");
            }
            if (!options.NoTrace && link.Attribution is { } attr)
            {
                Console.WriteLine($"     causal weights (patch targets), P({b}) clean={attr.CleanProbability:0.###} corrupt={attr.CorruptProbability:0.###}:");
                var strong = Enumerable.Range(0, attr.LayerDelta.Length)
                    .Select((l, i) => (Layer: i, Delta: attr.LayerDelta[i]))
                    .Where(x => x.Delta > 0f)
                    .OrderByDescending(x => x.Delta)
                    .Take(8);
                foreach (var (layer, delta) in strong)
                {
                    Console.WriteLine($"       L{layer,2}: Δ {delta:0.0000} ({attr.LayerShare[layer] * 100,4:0.0}% of effect)");
                }
            }
        }
        Console.WriteLine();
        Console.WriteLine("scores = P(B) after template(A); coords = (layer, head, queryPos, keyPos) of the final-row attention onto A;");
        Console.WriteLine("causal Δ = P(B) restored by reinstating that layer's clean residual (corrupt → clean) — the tensors to patch/LoRA.");
        Console.WriteLine($"progress: {links.Count} templates probed{(options.NoTrace ? " (no attribution)" : $", attribution on top link over layers {options.TraceLayerStart}..{options.TraceLayerEnd}")}.");
        return 0;
    }

    // ── path: bidirectional best-first search between two tokens ────────────

    private static int PathCmd(string[] args)
    {
        var containerDir = Arg(args, 0) ?? throw new CliException("path requires a container directory");
        var rest = args.Skip(1).ToArray();
        string a = FirstPositional(rest, "--tokenizer", "--model-dir", "--topk", "--max-nodes", "--max-depth", "--component", "--patch") ??
            throw new CliException("path requires two tokens, e.g. 'amql-cli path <container> France Paris'");
        string b = SecondPositional(rest, "--tokenizer", "--model-dir", "--topk", "--max-nodes", "--max-depth", "--component", "--patch") ??
            throw new CliException("path requires two tokens: 'amql-cli path <container> <A> <B>'");
        var modelDir = ResolveTokenizerDir(containerDir, args);
        var tokenizer = Tokenizer(modelDir);

        // The model continues with the space-merged form ("ĠFrance") —
        // search that spelling, falling back to the standalone token.
        int aId = FirstContinuationId(tokenizer, a);
        int bId = FirstContinuationId(tokenizer, b);
        if (aId < 0 || bId < 0)
        {
            throw new CliException($"cannot tokenize '{a}' or '{b}'");
        }

        var options = new PathSearchOptions(
            TopK: IntOption(args, "--topk", 6),
            MaxNodes: IntOption(args, "--max-nodes", 48),
            MaxDepth: IntOption(args, "--max-depth", 6),
            Debug: args.Contains("--debug"));
        string component = OptionValue(args, "--component") ?? "target";

        using var container = Vindex3Container.Open(containerDir);
        var patch = LoadPatch(args, container);
        bool inContainer = modelDir.Equals(containerDir, StringComparison.OrdinalIgnoreCase);
        Console.WriteLine($"container: {containerDir} (weights)   tokenizer: {modelDir} ({(inContainer ? "in container" : "checkpoint")})");
        Console.WriteLine($"searching from '{a}' (id {aId}) toward '{b}' (id {bId}) — edges = top-{options.TopK} continuations (cost −log P) …");

        CliProgress.Phase("search", options.MaxNodes);
        var result = PathFinder.Search(container, component, tokenizer, aId, bId, options, CliProgress.FragmentWriter, patch);
        Console.WriteLine();

        if (!result.Found)
        {
            Console.WriteLine($"no path found within the budget ({options.MaxNodes} expansions, depth {options.MaxDepth}).");
            // Exit 1 = a legitimate negative result, not an error (TODO.md item 6);
            // the result line lets a front-end read the reason without parsing prose.
            CliProgress.Result(new { found = false, nodes = result.NodesVisited, forwards = result.Forwards, budgetNodes = options.MaxNodes, budgetDepth = options.MaxDepth });
            return ExitNegativeResult;
        }

        foreach (var hop in result.Hops)
        {
            string costTag = hop.EdgeCost <= 0 ? "start" : $"+{hop.EdgeCost:0.00}";
            Console.WriteLine($"  {hop.TokenId,7}  {hop.TokenText,-24} {costTag}");
        }
        Console.WriteLine();
        Console.WriteLine($"meeting point: '{result.Hops[^1].TokenText}' — fwd {result.MeetingForwardCost:0.00}, bwd {result.MeetingBackwardCost:0.00}");
        Console.WriteLine($"total cost {result.TotalCost:0.00} · {result.Forwards} model forwards · {result.NodesVisited} nodes");
        Console.WriteLine("path = token chain only (no relation names); costs are −log P of each continuation edge.");
        CliProgress.Result(new { found = true, cost = Math.Round(result.TotalCost, 4), hops = result.Hops.Count, nodes = result.NodesVisited, forwards = result.Forwards });
        CliProgress.Complete();
        return ExitOk;
    }

    // ── generate ───────────────────────────────────────────────────────────

    private static int Generate(string[] args)
    {
        var containerDir = Arg(args, 0) ?? throw new CliException("generate requires a container directory");
        if (IsDiffusionContainer(containerDir, OptionValue(args, "--component") ?? "target"))
        {
            return GenerateDiffusion(containerDir, args, OptionValue(args, "--component") ?? "target");
        }
        // --prompt-stdin: the prompt is the standard input's text (UTF-8), so it is on no command line.
        string? prompt = HasOption(args, "--prompt-stdin")
            ? new StreamReader(Console.OpenStandardInput(), new System.Text.UTF8Encoding(false)).ReadToEnd()
            : OptionValue(args, "--prompt");
        bool useChat = HasOption(args, "--chat");

        // Prompt mode: the tokenizer comes from --tokenizer, or from the
        // container when encode placed a tokenizer.json beside it.
        HfTokenizer? tokenizer = null;
        string? tokenizerSource = null;
        int[] tokens;
        var images = OptionValue(args, "--image")?.Split(';', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries) ?? [];
        if (images.Length > 0 && (prompt is null || !useChat))
        {
            throw new CliException("--image goes with --prompt and --chat");
        }
        if (prompt is not null)
        {
            tokenizerSource = ResolveTokenizerDir(containerDir, args);
            tokenizer = Tokenizer(tokenizerSource);

            if (useChat)
            {
                var chatTmpl = ChatTemplate.Load(tokenizerSource);
                if (chatTmpl is null)
                    throw new CliException("--chat requires a chat template, but none was found in " +
                        "chat_template.jinja or tokenizer_config.json at the tokenizer directory");
                string? system = OptionValue(args, "--system");
                if (images.Length > 0)
                {
                    // The images first, as the models that read them are trained.
                    var turn = new ChatMessage("user", prompt) { Parts = [.. images.Select(_ => new ChatPart(null)), new ChatPart(prompt)] };
                    prompt = chatTmpl.Apply(system is null ? [turn] : [new ChatMessage("system", system), turn], HasOption(args, "--think"));
                }
                else
                {
                    prompt = chatTmpl.Apply(prompt, system, HasOption(args, "--think"));
                }
                Console.WriteLine("chat:      prompt formatted via chat template");
            }

            tokens = tokenizer.EncodeToIds(prompt).ToArray();
            if (tokens.Length == 0)
            {
                throw new CliException("the prompt encoded to zero tokens");
            }
        }
        else
        {
            tokens = ParseIntList(OptionValue(args, "--tokens"), fallback: new[] { 0 });
            // Raw ids need no tokenizer, but one given says which ids end the text.
            if (OptionValue(args, "--tokenizer") is not null)
            {
                tokenizerSource = ResolveTokenizerDir(containerDir, args);
                tokenizer = Tokenizer(tokenizerSource);
            }
        }

        // Without --steps, generate runs until the model says an end token (or the context
        // is full), which needs a tokenizer to know the end tokens. Raw --tokens with no
        // tokenizer have no end tokens to stop on, so they keep a short default of 8.
        int steps = IntOption(args, "--steps", tokenizerSource is null ? 8 : -1);

        int? maxContextLength = null;
        IReadOnlySet<int>? stopTokens = null;
        if (steps < 0)
        {
            if (tokenizerSource is null)
            {
                throw new CliException(
                    "--steps -1 requires a tokenizer to know which token ids stop generation — "
                    + "use --tokenizer <checkpoint-dir> with --tokens, or --prompt with --tokenizer");
            }
            stopTokens = ResolveStopTokens(tokenizerSource, tokenizer!);
        }
        var config = new Amql.Inference.SamplingConfig(
            Seed: IntOption(args, "--seed", 42),
            Temperature: FloatOption(args, "--temperature", 0f),
            TopK: IntOption(args, "--top-k", 0),
            TopP: FloatOption(args, "--top-p", 0f));
        string component = OptionValue(args, "--component") ?? "target";
        int? showTopK = IntOptionOrNull(args, "--logits");
        int? logprobsTopK = IntOptionOrNull(args, "--logprobs");
        if (HasOption(args, "--logprobs") && logprobsTopK is null)
        {
            logprobsTopK = 5; // bare --logprobs defaults to top 5
        }
        bool uncertainty = HasOption(args, "--uncertainty");
        bool sampling = config.Temperature > 0f || config.TopK > 0 || config.TopP > 0;
        bool trace = HasOption(args, "--trace");
        bool traceTensors = HasOption(args, "--trace-tensors");
        string weightMode = OptionValue(args, "--weights") ?? string.Empty;
        WeightWorkingSet? workingSet = weightMode switch
        {
            "f32" => WeightWorkingSet.ResidentF32,
            "fp32" => WeightWorkingSet.ResidentF32,
            "bf16" => WeightWorkingSet.OnDemandBf16,
            "mxfp4" => WeightWorkingSet.Mxfp4,
            "fp4" => WeightWorkingSet.Mxfp4,
            "disk" => WeightWorkingSet.Disk,
            "lean" => WeightWorkingSet.Lean,
            "" or null => null, // use env var default
            _ => throw new CliException($"unknown weight mode '{weightMode}' — use f32, bf16, mxfp4, disk or lean"),
        };

        using var container = Vindex3Container.Open(containerDir);
        if (steps < 0 && maxContextLength is null)
        {
            var graph = container.Graph;
            if (graph is not null)
            {
                var comp = graph.Component(component);
                if (comp.Execution?.ContextLength is { } ctx)
                    maxContextLength = (int)ctx;
            }
        }
        var patch = LoadPatch(args, container);
        InferenceRunner.Loop = LoopOption(args, containerDir);
        if (tokenizer is not null)
        {
            bool inContainer = tokenizerSource!.Equals(containerDir, StringComparison.OrdinalIgnoreCase);
            Console.WriteLine($"container: {containerDir} (weights)   tokenizer: {tokenizerSource} ({(inContainer ? "in container" : "checkpoint")})");
        }
        var workingSetEffective = workingSet ?? WeightWorkingSetExtensions.FromEnv();
        if (workingSetEffective == WeightWorkingSet.Mxfp4 && CudaShim.Enabled)
        {
            string memNote = CudaShim.IsUnifiedMemory ? " (unified memory — zero-copy)" : "";
            Console.WriteLine($"cuda:      MXFP4 packs resident on device — GEMMs run on the GPU (FP16 tensor cores, FP32 accumulate){memNote}");
        }
        else if (workingSetEffective == WeightWorkingSet.Mxfp4)
        {
            Console.WriteLine("weights:   MXFP4 working set (dequantised to f32 on CPU)");
        }
        else if (workingSetEffective == WeightWorkingSet.OnDemandBf16)
        {
            Console.WriteLine("weights:   BF16 on-demand (LRU-bounded, widened on access)");
        }
        else if (workingSetEffective == WeightWorkingSet.Disk)
        {
            Console.WriteLine("weights:   disk (f32 widened from the container on use, CPU)");
        }
        else if (workingSetEffective == WeightWorkingSet.Lean)
        {
            Console.WriteLine($"weights:   lean (stored bits, routed experts on demand; {LeanTargets()})");
        }
        else
        {
            Console.WriteLine("weights:   f32 (full-precision resident)");
        }

        string? traceJson = OptionValue(args, "--trace-json");
        string? traceStream = OptionValue(args, "--trace-stream");
        bool attribute = HasOption(args, "--attribute");
        int corruptId = -1;
        if (attribute)
        {
            string corruptText = OptionValue(args, "--attribute-corrupt") ?? throw new CliException(
                "--attribute needs --attribute-corrupt <text>: the token that replaces the source "
                + "position in the corrupted runs, e.g. --attribute-corrupt the");
            if (tokenizer is null)
            {
                throw new CliException(
                    "--attribute resolves --attribute-corrupt through the tokenizer, so it also needs "
                    + "--tokenizer <checkpoint-dir>");
            }
            corruptId = FirstContinuationId(tokenizer, corruptText);
            if (corruptId < 0)
            {
                throw new CliException($"--attribute-corrupt '{corruptText}' is not in the vocabulary");
            }
        }
        int attributeSource = IntOption(args, "--attribute-source", -1);
        int attributeLayerEnd = IntOption(args, "--attribute-layers", -1);
        bool logitLens = HasOption(args, "--logit-lens");
        if (logitLens && traceJson is null && traceStream is null)
        {
            throw new CliException(
                "--logit-lens records into the operator trace, so it also needs "
                + "--trace-json <path> or --trace-stream <path>");
        }

        var tensorLoads = traceTensors ? new List<TensorTraceLine>() : null;
        var steering = SteeringOption(args);   // Program.Steer.cs: --steer, --cap
        var genOpts = (trace || traceTensors || traceJson is not null || traceStream is not null
                       || workingSet is not null || attribute || images.Length > 0 || steering is not null)
            ? new InferenceRunner.GenerateOptions(Trace: trace, TraceTensors: traceTensors,
                WeightWorkingSet: workingSet, TraceJsonPath: traceJson, TraceStreamPath: traceStream,
                // Resolve token text at capture time so a saved trace reads as
                // words when reopened, rather than depending on the tokenizer
                // still being to hand.
                TokenText: tokenizer is not null ? id => tokenizer.Decode(new[] { id }) : null,
                OnTensorLoad: tensorLoads is not null ? line => tensorLoads.Add(line) : null,
                Attribute: attribute,
                AttributeSourceRow: attributeSource,
                AttributeCorruptTokenId: corruptId,
                AttributeLayerEnd: attributeLayerEnd,
                LogitLens: logitLens,
                TraceAttention: HasOption(args, "--trace-attention"),
                Images: images,
                Steering: steering)
            : null;

        var (prefill, steps2) = InferenceRunner.Generate(
            container, component, tokens, steps, config, showTopK, logprobsTopK, patch, genOpts, stopTokens, maxContextLength);

        if (workingSetEffective == WeightWorkingSet.Lean)
        {
            Console.WriteLine($"memory:    {ProcessMemoryLine()}");
        }
        string prefillText = tokenizer is null ? string.Empty : tokenizer.Decode(prefill);
        string mode = sampling ? "sampled" : "greedy";
        Console.WriteLine($"prefill [{string.Join(",", prefill)}] → position {prefill.Length} during [{mode}]" +
                          (prefillText.Length > 0 ? $"  ({prefillText})" : string.Empty));
        foreach (var outcome in steps2)
        {
            string? text = tokenizer?.TokenInfo(outcome.Token).DecodedText;
            Console.Write($"{outcome.Token}");
            if (text is { Length: > 0 })
            {
                Console.Write($"  ({text})");
            }
            if (outcome.Candidates is { } candidates)
            {
                Console.Write("   " + string.Join("  ",
                    candidates.Select(c => $"{c.Token} {c.Logit:0.####}({c.Probability * 100:0.###}%)")));
            }
            if (outcome.Logprobs is { } lp)
            {
                Console.Write($"   [logprob {lp.TokenLogprob:0.####}  entropy {lp.Entropy:0.##}  margin {lp.Top1Margin:0.###}]");
            }
            Console.WriteLine();

            if (outcome.Trace is { } traceLines && traceLines.Count > 0)
            {
                Console.WriteLine($"   trace ({traceLines.Count} layers):");
                foreach (var t in traceLines)
                {
                    Console.WriteLine($"     L{t.Layer}: residual |h|={t.ResidualNorm:F2}  Δ={t.DeltaNorm:F4}");
                }
            }
        }

        if (uncertainty && steps2.Count > 0)
        {
            var lpSteps = steps2.Where(s => s.Logprobs is not null).ToList();
            if (lpSteps.Count > 0)
            {
                float meanEntropy = lpSteps.Average(s => s.Logprobs!.Entropy);
                float meanMargin = lpSteps.Average(s => s.Logprobs!.Top1Margin);
                double nllSum = lpSteps.Sum(s => -(double)s.Logprobs!.TokenLogprob);
                float perplexity = (float)Math.Exp(nllSum / lpSteps.Count);
                Console.WriteLine($"  perplexity {perplexity:0.##}  mean entropy {meanEntropy:0.##} nats  mean margin {meanMargin:0.###}");
            }
        }

        if (tensorLoads is not null)
        {
            // Grouped rather than listed raw: a decode step reloads every
            // weight it touched on the previous one, so the interesting number
            // is how many distinct tensors were pulled and how often each was
            // cold, not the several thousand individual cache hits.
            var distinct = tensorLoads
                .GroupBy(l => (l.ObjectId, l.TensorName))
                .Select(g => (g.Key.ObjectId, g.Key.TensorName, Shape: g.First().Shape,
                    Loads: g.Count(), Cold: g.Count(l => !l.CacheHit)))
                .OrderByDescending(t => t.Cold)
                .ThenBy(t => t.TensorName, StringComparer.Ordinal)
                .ToList();

            Console.WriteLine();
            Console.WriteLine($"tensor loads: {tensorLoads.Count:N0} total, {distinct.Count} distinct, "
                + $"{tensorLoads.Count(l => !l.CacheHit)} cold");
            const int shown = 40;
            foreach (var t in distinct.Take(shown))
            {
                Console.WriteLine($"  {t.ObjectId}/{t.TensorName} [{string.Join("x", t.Shape)}]"
                    + $"  {t.Loads} load{(t.Loads == 1 ? string.Empty : "s")}, {t.Cold} cold");
            }
            if (distinct.Count > shown)
            {
                Console.WriteLine($"  … and {distinct.Count - shown} more");
            }
        }

        if (tokenizer is not null)
        {
            var generatedIds = prefill.Concat(steps2.Select(s => s.Token)).ToArray();
            Console.WriteLine($"text:      {tokenizer.Decode(generatedIds)}");
        }
        Console.WriteLine($"position: {prefill.Length + steps2.Count}");
        if (InferenceRunner.LastSpeed is { } speed)
        {
            Console.WriteLine($"speed:     {speed.Backend}, prompt {speed.PromptTokens} tokens in {speed.PrefillSeconds:F2}s " +
                              $"({speed.PromptTokens / Math.Max(speed.PrefillSeconds, 1e-9):F1} tok/s), {speed.Steps} steps in " +
                              $"{speed.DecodeSeconds:F2}s ({speed.Steps / Math.Max(speed.DecodeSeconds, 1e-9):F1} tok/s)");
        }

        // Read the trace back rather than trusting the write: it proves the
        // JSON round-trips before anything downstream depends on the format.
        if (traceJson is not null)
        {
            var written = Amql.Inference.Tracing.TraceRecorder.ReadJson(traceJson);
            Console.WriteLine($"trace:     {written.Steps.Count} steps over {written.Nodes.Count} operator nodes, "
                + $"{written.Steps.Sum(s => s.Ops.Count)} observations → {traceJson}");
            var top = written.Aggregate()
                .OrderByDescending(kv => kv.Value.MeanL2)
                .Take(5)
                .Select(kv =>
                {
                    var node = written.Nodes[kv.Key];
                    return $"{node.Op}@L{node.Layer} (mean ‖·‖ {kv.Value.MeanL2:F3})";
                });
            Console.WriteLine($"           busiest operators: {string.Join(", ", top)}");

            if (written.Causal is { } causal)
            {
                string Label(int id) => tokenizer is not null ? tokenizer.Decode(new[] { id }) : id.ToString();
                Console.WriteLine($"attribution: P({Label(causal.TargetTokenId)}) "
                    + $"{causal.CleanProbability:P2} clean → {causal.CorruptProbability:P2} with "
                    + $"{Label(causal.SourceTokenId)} at row {causal.SourceRow} replaced by "
                    + $"{Label(causal.CorruptTokenId)}");
                Console.WriteLine($"           total effect {causal.TotalEffect:P2}; "
                    + $"{causal.LayerDelta.Count} layers traced");
                var peaks = causal.LayerShare
                    .Select((share, layer) => (share, layer))
                    .OrderByDescending(x => x.share)
                    .Take(5)
                    .Where(x => x.share > 0.001f)
                    .Select(x => $"L{x.layer} {x.share * 100:F1}%");
                Console.WriteLine($"           largest shares: {string.Join(", ", peaks)}");
            }

            var lensed = written.Steps.LastOrDefault(s => s.Lens is { Count: > 0 });
            if (lensed?.Lens is { } lensRows)
            {
                // Reading this top to bottom is the point of the lens: the depth
                // at which the emitted token first appears, and how its
                // probability climbs from there.
                Console.WriteLine($"logit lens (step {lensed.Index + 1} — what each layer would have emitted):");
                // The lens at the final layer predicts the token this step
                // PRODUCES, which is the next step's input. StepTrace.TokenText
                // is the token the step consumed, so comparing against that
                // would mark the wrong row.
                string? produced = written.Steps.Count > lensed.Index + 1
                    ? written.Steps[lensed.Index + 1].TokenText
                    : null;
                foreach (var row in lensRows)
                {
                    string topText = row.TopK.Count > 0 && row.TopK[0].Text is { } t
                        ? t
                        : row.TokenId.ToString();
                    string shown = topText.Replace("\n", "\\n");
                    bool matches = produced is not null && shown == produced.Replace("\n", "\\n");
                    Console.WriteLine($"  L{row.Layer,2}  {row.Probability,7:P2}  \"{shown}\""
                        + (matches ? "   ← what this step produced" : string.Empty));
                }
            }
            var attended = written.Steps.LastOrDefault(s => s.Attention is { Count: > 0 });
            if (attended?.Attention is { } attentionRows)
            {
                // Only softmax-attention layers appear here; in a Qwen3.5 model
                // three layers in four are recurrent and have no attention
                // matrix, so the absence of a layer is expected, not a gap.
                Console.WriteLine($"attention (step {attended.Index + 1}, last query row, "
                    + $"{attentionRows.Select(a => a.Layer).Distinct().Count()} softmax layers of "
                    + $"{written.Layers}):");
                foreach (var row in attentionRows.OrderBy(a => a.Layer).ThenBy(a => a.Head))
                {
                    int peak = 0;
                    for (int i = 1; i < row.Weights.Count; i++)
                    {
                        if (row.Weights[i] > row.Weights[peak])
                        {
                            peak = i;
                        }
                    }
                    Console.WriteLine($"  L{row.Layer,2} h{row.Head}  attends position {peak} "
                        + $"at {row.Weights[peak]:P1} of {row.Weights.Count}");
                }
            }
        }
        return 0;
    }

    // ── edit-tensor: whole-tensor scale / zero / offset ────────────────────

    /// <summary>
    /// The whole-tensor counterpart to <c>change-tensor</c>. A single-cell edit
    /// to a multi-million-element matrix is unmeasurable downstream, so it
    /// cannot answer the question the inference visualiser exists to raise:
    /// if I turn this tensor down, what happens?
    /// </summary>
    private static int EditTensor(string[] args)
    {
        var containerDir = Arg(args, 0) ?? throw new CliException(
            "edit-tensor requires a container directory, e.g. 'amql-cli edit-tensor <container> target.decoder_stack 3.self_attn.q_proj.weight --scale 0.5 --out patch.safetensors'");
        var pos = Positionals(args.Skip(1).ToArray(), "--out", "--set", "--add", "--scale", "--zero", "--patch");
        var problems = new List<string>();
        string? objectId = pos.Length > 0 ? pos[0] : null;
        string? tensorName = pos.Length > 1 ? pos[1] : null;
        if (objectId is null) problems.Add("missing object id (e.g. target.decoder_stack)");
        if (tensorName is null) problems.Add("missing tensor name (e.g. 3.self_attn.q_proj.weight)");
        if (pos.Length > 2)
        {
            problems.Add($"unexpected argument '{pos[2]}' — edit-tensor takes no cell index; "
                + "use change-tensor to edit a single cell");
        }
        string? outPatch = OptionValue(args, "--out");
        if (outPatch is null) problems.Add("missing '--out <patch.safetensors>'");
        TensorEditOp op = TensorEditOp.Set;
        float value = 0f;
        try
        {
            op = ParseEditOp(args);
            value = ParseEditValue(args, op);
        }
        catch (CliException e)
        {
            problems.Add(e.Message);
        }
        if (problems.Count > 0)
        {
            throw new CliException("edit-tensor is missing or rejects arguments:" + Environment.NewLine +
                string.Join(Environment.NewLine, problems.Select(p => "  - " + p)));
        }

        string obj = objectId!;
        string tensor = tensorName!;
        string patchOut = outPatch!;
        string? existingPath = File.Exists(patchOut) ? patchOut : null;
        var existing = TensorPatchTools.LoadOrEmpty(existingPath);

        using var container = Vindex3Container.Open(containerDir);
        var result = TensorPatchTools.ApplyTensorEdit(container, obj, tensor, op, value, existing);

        string describe = op switch
        {
            TensorEditOp.Scale => $"× {value:0.######}",
            TensorEditOp.Add => $"+ {value:0.######}",
            _ => $"set to {value:0.######}",
        };

        if (result.Removed)
        {
            if (existingPath is not null)
            {
                File.Delete(existingPath);
                Console.WriteLine($"patch {existingPath}: '{obj}/{tensor}' is back at its base values; patch cleared.");
            }
            else
            {
                Console.WriteLine($"'{obj}/{tensor}': {describe} leaves it unchanged; nothing written.");
            }
            return 0;
        }

        WeightPatch.Save(patchOut, result.Entries, container.Index.Model);
        double normChange = result.NormBefore == 0f
            ? 0.0
            : (result.NormAfter - result.NormBefore) / result.NormBefore * 100.0;
        Console.WriteLine($"'{obj}/{tensor}' [{string.Join("x", result.Shape)}] {result.DtypeLabel}  "
            + $"{result.ElementCount:N0} elements, every one edited ({describe})");
        Console.WriteLine($"  mean element: {result.MeanBefore:0.######} → {result.MeanAfter:0.######}");
        Console.WriteLine($"  tensor norm:  {result.NormBefore:0.###} → {result.NormAfter:0.###}  ({normChange:+0.##;-0.##;0}%)");
        Console.WriteLine($"patch: {patchOut} ({result.Entries.Count} tensor{(result.Entries.Count == 1 ? string.Empty : "s")})");
        Console.WriteLine("re-run and diff it against the baseline trace:");
        Console.WriteLine($"  amql-cli generate {containerDir} --prompt \"…\" --patch {patchOut} --trace-json after.json");
        return 0;
    }

    // ── inspect-token ──────────────────────────────────────────────────────

    private static int InspectToken(string[] args)
    {
        var containerDir = Arg(args, 0) ?? throw new CliException("inspect-token requires a container directory");
        int token = IntOption(args, 1, -1);
        if (token < 0)
        {
            throw new CliException("inspect-token requires a token id");
        }
        string component = OptionValue(args, "--component") ?? "target";
        int neighbors = IntOption(args, "--neighbors", TokenInspector.DefaultNeighbors);
        int? logitsK = IntOptionOrNull(args, "--logits");
        int[]? context = ParseOptionalIntList(OptionValue(args, "--tokens"));
        string? modelDir = TokenizerDir(args);
        if (modelDir is null && File.Exists(Path.Combine(containerDir, "tokenizer.json")))
        {
            modelDir = containerDir; // the container carries its own tokenizer
        }
        if (modelDir is not null)
        {
            bool inContainer = modelDir.Equals(containerDir, StringComparison.OrdinalIgnoreCase);
            Console.WriteLine($"container: {containerDir} (weights)   tokenizer: {modelDir} ({(inContainer ? "in container" : "checkpoint")})");
        }

        using var container = Vindex3Container.Open(containerDir);
        var patch = LoadPatch(args, container);
        var profile = TokenInspector.InspectEmbedding(container, component, token, neighbors, patch);

        Console.WriteLine($"token {profile.Token} — vocab {profile.Vocab}, dim {profile.Dim}, stored {profile.StoredDtype}");
        if (modelDir is not null)
        {
            var tokenizer = Tokenizer(modelDir);
            var info = tokenizer.TokenInfo(token);
            Console.WriteLine($"  text:    \"{info.DecodedText ?? "-"}\"{(info.IsSpecial ? " (special)" : string.Empty)}");
            Console.WriteLine($"  repr:    {info.Representation ?? "-"}");
        }
        Console.WriteLine($"  row: [{string.Join(", ", profile.Row.Take(Math.Min(8, profile.Dim)).Select(v => $"{v:0.###}"))}{(profile.Dim > 8 ? ", …" : string.Empty)}]");
        Console.WriteLine($"  min {profile.Min:0.###}  max {profile.Max:0.###}  mean {profile.Mean:0.###}  L2 {profile.Norm:0.###}");
        Console.WriteLine("  nearest neighbours (cosine):");
        foreach (var neighbor in profile.Neighbors)
        {
            Console.WriteLine($"    token {neighbor.Token}: {neighbor.Cosine:0.###}");
        }

        if (context is not null)
        {
            try
            {
                var report = TokenInspector.InspectLogits(container, component, token, context, logitsK ?? 5, patch);
                if (report is not null)
                {
                    Console.WriteLine($"logits after prefill [{string.Join(",", context)}]: token {token} rank {report.Rank} logit {report.Logit:0.####} (p {report.Probability * 100:0.###}%)");
                    foreach (var candidate in report.Top)
                    {
                        Console.WriteLine($"  top: {candidate.Token} {candidate.Logit:0.####}");
                    }
                }
            }
            catch (Amql.Inference.UnsupportedOperatorException e)
            {
                Console.WriteLine($"logits inspection unavailable: {e.Message}");
            }
        }
        return 0;
    }

    // ── change-tensor: manually edit one weight cell into a patch ──────────

    private static int ChangeTensor(string[] args)
    {
        var containerDir = Arg(args, 0) ?? throw new CliException(
            "change-tensor requires a container directory, e.g. 'amql-cli change-tensor <container> target.embedding weight 3,1 --set 0.5 --out patch.safetensors'");
        var pos = Positionals(args.Skip(1).ToArray(), "--out", "--set", "--add", "--scale", "--zero", "--patch");
        // Collect EVERY problem before throwing, so one run surfaces all of
        // them instead of one fix per invocation (TODO.md item 3).
        var problems = new List<string>();
        string? objectId = pos.Length > 0 ? pos[0] : null;
        string? tensorName = pos.Length > 1 ? pos[1] : null;
        string? cell = pos.Length > 2 ? pos[2] : null;
        if (objectId is null) problems.Add("missing object id (e.g. target.embedding)");
        if (tensorName is null) problems.Add("missing tensor name (e.g. weight, 0.self_attn.q_proj.weight)");
        if (cell is null) problems.Add("missing cell: 'row,col' for a 2-D tensor, a flat index otherwise");
        string? outPatch = OptionValue(args, "--out");
        if (outPatch is null) problems.Add("missing '--out <patch.safetensors>'");
        TensorEditOp op = TensorEditOp.Set;
        float value = 0f;
        try
        {
            op = ParseEditOp(args);
            value = ParseEditValue(args, op);
        }
        catch (CliException e)
        {
            problems.Add(e.Message);
        }
        if (problems.Count > 0)
        {
            throw new CliException("change-tensor is missing or rejects arguments:" + Environment.NewLine +
                string.Join(Environment.NewLine, problems.Select(p => "  - " + p)));
        }
        // Validation above guarantees these are non-null; copy into non-nullable
        // locals so the flow analysis agrees (and the call sites stay clean).
        string obj = objectId!;
        string tensor = tensorName!;
        string cellArg = cell!;
        string patchOut = outPatch!;
        string? existingPath = File.Exists(patchOut) ? patchOut : null;
        var existing = TensorPatchTools.LoadOrEmpty(existingPath);

        using var container = Vindex3Container.Open(containerDir);
        var shape = TensorPatchTools.ResolveShape(container, obj, tensor);
        long flat = ParseCell(cellArg, shape, obj, tensor);

        var result = TensorPatchTools.ApplyEdit(container, obj, tensor, op, value, flat, existing);
        if (result.Removed)
        {
            if (existingPath is not null)
            {
                File.Delete(existingPath);
                Console.WriteLine($"patch {existingPath}: '{obj}/{tensor}'[{cellArg}]\n  {result.Before:0.######} → {result.After:0.######} — back at the base value; patch cleared (no changes remain).");
            }
            else
            {
                Console.WriteLine($"'{obj}/{tensor}'[{cellArg}]: {result.Before:0.######} → {result.After:0.######} — no change, nothing written.");
            }
            return 0;
        }

        WeightPatch.Save(patchOut, result.Entries, container.Index.Model);
        Console.WriteLine($"'{obj}/{tensor}' [{string.Join("x", result.Shape)}] {result.DtypeLabel} [{cellArg}] {result.Before:0.######} → {result.After:0.######} (Δ {result.After - result.Before:0.######})");
        Console.WriteLine($"patch: {patchOut} ({result.Entries.Count} tensor{(result.Entries.Count == 1 ? string.Empty : "s")})");
        Console.WriteLine("run a pathway with it: amql-cli route <container> A B --tokenizer <checkpoint> --patch " + patchOut);
        return 0;
    }

    private static TensorEditOp ParseEditOp(string[] args)
    {
        bool set = args.Contains("--set");
        bool add = args.Contains("--add");
        bool scale = args.Contains("--scale");
        bool zero = args.Contains("--zero");
        if ((set ? 1 : 0) + (add ? 1 : 0) + (scale ? 1 : 0) + (zero ? 1 : 0) != 1)
        {
            throw new CliException("change-tensor requires exactly one of '--set <value>', '--add <value>', '--scale <factor>', '--zero'");
        }
        return zero ? TensorEditOp.Set : (set ? TensorEditOp.Set : (add ? TensorEditOp.Add : TensorEditOp.Scale));
    }

    private static float ParseEditValue(string[] args, TensorEditOp op)
    {
        if (op == TensorEditOp.Set && args.Contains("--zero"))
        {
            return 0f;
        }
        string name = op switch
        {
            TensorEditOp.Set => "--set",
            TensorEditOp.Add => "--add",
            TensorEditOp.Scale => "--scale",
            _ => throw new CliException("unknown edit operation"),
        };
        if (!float.TryParse(OptionValue(args, name), System.Globalization.CultureInfo.InvariantCulture, out float value))
        {
            throw new CliException($"{name} requires a numeric value");
        }
        return value;
    }

    private static long ParseCell(string cell, long[] shape, string objectId, string tensorName)
    {
        if (shape.Length == 2 && cell.Contains(','))
        {
            var parts = cell.Split(',', StringSplitOptions.TrimEntries);
            if (parts.Length != 2 || !long.TryParse(parts[0], out long row) || !long.TryParse(parts[1], out long col))
            {
                throw new CliException($"cell '{cell}' is not 'row,col'");
            }
            if (row < 0 || row >= shape[0] || col < 0 || col >= shape[1])
            {
                throw new CliException($"cell ({row},{col}) is outside '{objectId}/{tensorName}' [{string.Join("x", shape)}]");
            }
            return checked(row * shape[1] + col);
        }
        if (!long.TryParse(cell, out long flat))
        {
            throw new CliException($"cell '{cell}' is not an index");
        }
        return flat; // bounds are re-checked against the tensor in ApplyEdit
    }

    // ── save-lora: factor a patch into a LoRA for the original model ───────

    private static int SaveLora(string[] args)
    {
        string patchPath = Arg(args, 0) ?? throw new CliException("save-lora requires a patch file, e.g. 'amql-cli save-lora patch.safetensors --out lora --rank 8 --alpha 16'");
        string outDir = OptionValue(args, "--out") ?? throw new CliException("save-lora requires '--out <lora-dir>'");
        int rank = IntOption(args, "--rank", 8);
        double alpha = DoubleOption(args, "--alpha", 16);
        string? containerDir = OptionValue(args, "--container");

        if (containerDir is not null)
        {
            using var container = Vindex3Container.Open(containerDir);
            WeightPatch.Load(patchPath).ValidateAgainst(container);
        }

        var report = LoraWriter.SaveAsLora(patchPath, outDir, rank, alpha);
        Console.WriteLine($"LoRA: {report.OutDir}   rank {report.Rank} (scale alpha/r = {report.Alpha}/{report.Rank} = {report.Scale:0.###})   model {report.Model ?? "-"}");
        foreach (var target in report.Targets)
        {
            Console.WriteLine($"  {target.ObjectId}/{target.TensorName} [{string.Join("x", target.Shape)}] → r={target.Rank}  {target.AName} {target.BName}  (reconstruction error {target.ReconstructionError:0.###e+00})");
        }
        foreach (var note in report.Skipped)
        {
            Console.WriteLine($"  skipped: {note}");
        }
        Console.WriteLine("apply to the base container: for each target, add scale · lora_B · lora_A to the tensor.");
        return 0;
    }

    // ── peft-lora: a Hugging Face PEFT LoRA as amql-lora-v1 for one container ──

    private static int PeftLoraConvert(string[] args)
    {
        var positional = Positionals(args, "--out");
        string peftDir = positional.ElementAtOrDefault(0) ?? throw new CliException(
            "peft-lora requires a PEFT adapter folder and a container, e.g. 'amql-cli peft-lora my-lora <container-dir> --out my-lora-amql'");
        string containerDir = positional.ElementAtOrDefault(1) ?? throw new CliException("peft-lora requires the container the LoRA is for");
        string outDir = OptionValue(args, "--out") ?? throw new CliException("peft-lora requires '--out <lora-dir>'");
        if (!PeftLora.IsPeft(peftDir))
        {
            throw new CliException($"'{peftDir}' is not a PEFT LoRA (adapter_config.json with peft_type)");
        }
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        PeftConversion report;
        try
        {
            report = PeftLora.Convert(peftDir, outDir, store, Path.GetFileName(Path.GetFullPath(containerDir).TrimEnd('/', '\\')));
        }
        catch (InvalidDataException e)
        {
            throw new CliException(e.Message);
        }
        Console.WriteLine($"LoRA: {report.OutDir}   {report.Targets.Count} targets (amql-lora-v1)");
        foreach (var t in report.Targets)
        {
            Console.WriteLine($"  {t.Module} → {t.ObjectId}/{t.TensorName} [{t.Rows}x{t.Cols}] r={t.Rank} scale {t.Scale:0.###}");
        }
        return 0;
    }

    // ── export: materialise an HF checkpoint from the container ──────────

    private static int Export(string[] args)
    {
        if (HasOption(args, "--list-architectures"))
        {
            Console.WriteLine("qwen3.x  (default) — Qwen3.5 / Qwen3-Next hybrid checkpoint format");
            Console.WriteLine($"{Qwen4NextLayout.Arch}  — Qwen3.8-Flash-Next (qwen4_exp) architecture");
            return 0;
        }

        var containerDir = Arg(args, 0) ?? throw new CliException(
            "export requires a container directory, e.g. 'amql-cli export <container-dir> --out <checkpoint-dir>'");
        string outDir = OptionValue(args, "--out") ?? throw new CliException("export requires '--out <checkpoint-dir>'");
        string format = OptionValue(args, "--format") ?? "hf";
        if (format == "gguf")
        {
            if (OptionValue(args, "--patch") is not null || OptionValue(args, "--quant") is not null)
            {
                throw new CliException("--format gguf writes the container's own weights at their stored precision — --patch and --quant do not apply");
            }
            using var ggufContainer = Vindex3Container.Open(containerDir);
            var gguf = GgufExport.Export(ggufContainer, outDir);
            Console.WriteLine($"exported:  {gguf.OutFile}");
            Console.WriteLine($"arch:       {gguf.Architecture}");
            Console.WriteLine($"tensors:    {gguf.Tensors}  ({FormatBytes(gguf.Bytes)})");
            foreach (var note in gguf.Notes)
            {
                Console.WriteLine($"note:       {note}");
            }
            return 0;
        }
        if (format == "onnx")
        {
            return ExportOnnx(args);
        }
        if (format != "hf")
        {
            throw new CliException($"unknown export format '{format}' — this build writes 'hf' (safetensors + config.json, default), 'gguf' or 'onnx'");
        }
        string quant = OptionValue(args, "--quant") ?? "none";
        if (quant != "none" && quant != "mxfp4" && quant != "ptq1" && quant != "pq2")
        {
            throw new CliException($"unknown quantization '{quant}' — this build exports 'none' (full precision), 'mxfp4', 'ptq1' (ternary dense), or 'pq2' (ternary 2-bit)");
        }
        string arch = OptionValue(args, "--arch") ?? "qwen3.x";
        if (arch != "qwen3.x" && arch != Qwen4NextLayout.Arch)
        {
            throw new CliException($"unknown architecture '{arch}' — this build exports 'qwen3.x' (default) or '{Qwen4NextLayout.Arch}'");
        }
        string? archParam = arch == Qwen4NextLayout.Arch ? arch : null;

        using var container = Vindex3Container.Open(containerDir);
        var patch = LoadPatch(args, container);
        var report = ModelExporter.Export(container, outDir, patch,
            quantizeMxfp4: quant == "mxfp4",
            quantizeTernary: quant == "ptq1" ? "ptq1" : quant == "pq2" ? "pq2" : null,
            arch: archParam);

        Console.WriteLine($"exported:  {report.OutDir}");
        Console.WriteLine($"model:      {report.Model}");
        Console.WriteLine($"tensors:    {report.Tensors}  ({FormatBytes(report.PayloadBytes)})");
        foreach (var note in report.Notes)
        {
            Console.WriteLine($"note:       {note}");
        }
        string files = "model.safetensors, config.json" +
                       (File.Exists(Path.Combine(outDir, Amql.Hf.ModernBert.OptionMarkerFile)) ? $", {Amql.Hf.ModernBert.OptionMarkerFile}" : string.Empty) +
                       (File.Exists(Path.Combine(outDir, "tokenizer.json")) ? ", tokenizer.json" : string.Empty);
        string archLabel = archParam is not null ? $", architecture: {archParam}" : string.Empty;
        Console.WriteLine($"wrote:      {files}  (quantization: {quant}{archLabel})");
        if (quant == "mxfp4")
        {
            Console.WriteLine("the MXFP4 checkpoint is a terminal artifact — the encoder reads full-precision dtypes; the Mxfp4 codec is the reference for consumer runtimes");
        }
        else if (archParam == Qwen4NextLayout.Arch)
        {
            Console.WriteLine("the qwen4_exp checkpoint loads in qwen4_exp runtimes (transformers, vLLM, llama.cpp qwen4exp) and encodes back into a container:");
            Console.WriteLine($"  amql-cli encode {outDir} --out <new-container>");
        }
        else
        {
            Console.WriteLine("the checkpoint is the original model with any patch deltas baked in — encode it to move back into a container:");
            Console.WriteLine($"  amql-cli encode {outDir} --out <new-container>");
        }
        return 0;
    }

    // ── to-gguf: convert an exported HF checkpoint to GGUF ──────────────

    private static int ToGguf(string[] args)
    {
        var sourceDir = Arg(args, 0) ?? throw new CliException(
            "to-gguf requires a checkpoint or container directory, e.g. 'amql-cli to-gguf <checkpoint-dir> --out <model.gguf>'");
        string outFile = OptionValue(args, "--out") ?? throw new CliException("to-gguf requires '--out <file.gguf>'");

        // A container is bridged through a temporary HF checkpoint, because the
        // converter's source access and its config parsing are both shaped
        // around a checkpoint directory. The temp dir sits beside the output
        // file rather than in the system temp: a 20 GB model should not land on
        // whatever drive %TEMP% is on, and the output's drive is the one the
        // user chose for the artifact. It is deleted afterwards, so the
        // intermediate is not something anyone has to manage.
        string checkpointDir = sourceDir;
        string? tempCheckpoint = null;
        bool looksLikeContainer = File.Exists(Path.Combine(sourceDir, "index.json"))
            && !File.Exists(Path.Combine(sourceDir, "config.json"));
        if (looksLikeContainer)
        {
            string outDir = Path.GetDirectoryName(Path.GetFullPath(outFile))
                ?? Directory.GetCurrentDirectory();
            tempCheckpoint = Path.Combine(outDir, $".amql-gguf-{Guid.NewGuid():N}");
            Console.WriteLine($"container detected — bridging through a temporary checkpoint at {tempCheckpoint}");
            using (var container = Vindex3Container.Open(sourceDir))
            {
                ModelExporter.Export(container, tempCheckpoint, patch: null);
            }
            checkpointDir = tempCheckpoint;
        }
        else if (!File.Exists(Path.Combine(sourceDir, "config.json")))
        {
            throw new CliException(
                $"'{sourceDir}' has neither config.json (an exported checkpoint) nor index.json (a container)");
        }

        try
        {
            return ToGgufFromCheckpoint(args, checkpointDir, outFile);
        }
        finally
        {
            if (tempCheckpoint is not null)
            {
                try
                {
                    Directory.Delete(tempCheckpoint, recursive: true);
                }
                catch (IOException)
                {
                    Console.WriteLine($"warning: could not remove the temporary checkpoint at {tempCheckpoint}");
                }
            }
        }
    }

    private static int ToGgufFromCheckpoint(string[] args, string checkpointDir, string outFile)
    {
        string quantization = OptionValue(args, "--quant") ?? "none";
        if (Lfm3Gguf.Applies(checkpointDir))
        {
            return ToGgufLfm3(args, checkpointDir, outFile, quantization);
        }
        if (A2dQwen3Gguf.Applies(checkpointDir))
        {
            return ToGgufLfm3(args, checkpointDir, outFile, quantization, masked: true);
        }
        if (quantization == "f16")
        {
            // 'f16' is the user-facing alias for "do not quantize".
            quantization = "none";
        }
        if (!GgufConverter.Quantizations.Contains(quantization))
        {
            throw new CliException(
                $"unknown quantization '{quantization}' — this build supports "
                + string.Join(", ", GgufConverter.Quantizations.Select(q => $"'{q}'"))
                + ", plus 'f16' as an alias for 'none'");
        }
        if (File.Exists(outFile))
        {
            // --force makes re-runs idempotent (TODO.md item 7).
            if (!HasOption(args, "--force"))
            {
                throw new CliException($"output '{outFile}' already exists — pass --force to overwrite");
            }
            File.Delete(outFile);
        }

        var report = GgufConverter.Convert(checkpointDir, outFile, quantization);

        Console.WriteLine($"converted: {report.OutputPath}");
        Console.WriteLine($"arch:       {report.Architecture}");
        Console.WriteLine($"tensors:    {report.TensorsWritten}  ({FormatBytes(report.OutputBytes)})");
        foreach (var note in report.Notes)
        {
            Console.WriteLine($"note:       {note}");
        }
        Console.WriteLine("load it with llama.cpp / LM Studio, e.g. 'llama-cli -m <file.gguf> -p \"hello\"' — validate the hybrid arch on the target build");
        return 0;
    }

    /// <summary>LFM3 has its own writer (llama.cpp's <c>lfm3</c> arch):
    /// conv/attention layer table, sliding-window pattern and zero-tail rope.
    /// The A2D-Qwen3 masked diffusion writer (<c>rnd1</c>) shares the CLI
    /// surface: the same --quant modes and --recipe/--imatrix.</summary>
    private static int ToGgufLfm3(string[] args, string checkpointDir, string outFile, string quantization, bool masked = false)
    {
        if (File.Exists(outFile))
        {
            if (!HasOption(args, "--force"))
            {
                throw new CliException($"output '{outFile}' already exists — pass --force to overwrite");
            }
            File.Delete(outFile);
        }
        GgufConversion report;
        if (OptionValue(args, "--recipe") is { } recipePath)
        {
            // Variable quantization: per-tensor types from the recipe, ggml's
            // own quantizers for the K/IQ families, an optional imatrix.
            if (OptionValue(args, "--ggml") is { } ggml)
            {
                GgmlNative.EnsureLoaded(ggml);
            }
            var recipe = QuantRecipe.Parse(File.ReadAllText(recipePath), Path.GetFileName(recipePath));
            var importance = OptionValue(args, "--imatrix") is { } imatrixPath ? ImportanceMatrix.Load(imatrixPath) : null;
            report = masked
                ? A2dQwen3Gguf.Convert(checkpointDir, outFile, recipe, importance)
                : Lfm3Gguf.Convert(checkpointDir, outFile, recipe, importance);
        }
        else
        {
            report = masked
                ? A2dQwen3Gguf.Convert(checkpointDir, outFile, quantization)
                : Lfm3Gguf.Convert(checkpointDir, outFile, quantization);
        }
        Console.WriteLine($"converted: {report.OutputPath}");
        Console.WriteLine($"arch:       {report.Architecture}");
        Console.WriteLine($"tensors:    {report.TensorsWritten}  ({FormatBytes(report.OutputBytes)})");
        foreach (var note in report.Notes)
        {
            Console.WriteLine($"note:       {note}");
        }
        return 0;
    }

    // ── from-gguf ──────────────────────────────────────────────────────────

    private static int FromGguf(string[] args)
    {
        var ggufFile = Arg(args, 0) ?? throw new CliException("from-gguf requires a .gguf file");
        string outDir = OptionValue(args, "--out") ?? throw new CliException("from-gguf requires '--out <container-dir>'");

        if (!File.Exists(ggufFile))
            throw new CliException($"GGUF file '{ggufFile}' not found");

        Console.WriteLine($"importing '{Path.GetFileName(ggufFile)}' into container '{outDir}'");
        CliProgress.Phase("from-gguf");

        // Step 1: GGUF → temporary HF checkpoint.
        string parent = Path.GetDirectoryName(Path.GetFullPath(outDir))
            ?? Directory.GetCurrentDirectory();
        string tempCheckpoint = Path.Combine(parent, $".amql-from-gguf-{Guid.NewGuid():N}");
        Console.WriteLine($"dequantising to temporary checkpoint at {tempCheckpoint}");

        HfCheckpointFromGguf.Convert(ggufFile, tempCheckpoint);

        // Step 2: HF checkpoint → VINDEX3 container.
        var report = ModelToContainer.Encode(tempCheckpoint, outDir);

        // Clean up the temporary checkpoint.
        try
        {
            Directory.Delete(tempCheckpoint, recursive: true);
        }
        catch (IOException)
        {
            Console.WriteLine($"warning: could not remove the temporary checkpoint at {tempCheckpoint}");
        }

        CliProgress.Complete($"{report.Tensors} tensors");

        Console.WriteLine();
        Console.WriteLine($"model:        {report.ModelId}");
        Console.WriteLine($"encoding:     {report.Encoding}");
        Console.WriteLine($"tensors:      {report.Tensors}");
        Console.WriteLine($"payload:      {FormatBytes(report.PayloadBytes)}");
        Console.WriteLine("done. run 'amql-cli verify <container-dir>' for integrity.");
        return 0;
    }

    // ── layers: describe the per-layer policy table and tensors ──────────

    private static int Layers(string[] args)
    {
        var containerDir = Arg(args, 0) ?? throw new CliException("layers requires a container directory");
        string componentId = OptionValue(args, "--component") ?? "target";

        using var container = Vindex3Container.Open(containerDir);
        var graph = container.Graph ?? throw new CliException("container records no system graph — nothing to describe");

        Console.WriteLine($"container: {containerDir}   model '{container.Index.Model}' ({container.Index.Family})");
        foreach (var component in graph.Components)
        {
            Console.WriteLine();
            Console.WriteLine($"component '{component.Id}' role={component.Role} source={component.SourceArtifact} layers={component.NumLayers} hidden={component.HiddenSize}");
            if (component.Attention is { Count: > 0 } policies)
            {
                string census = string.Join(", ", policies.GroupBy(p => p.Operator)
                    .Select(g => $"{g.Key} × {g.Count()}")
                    .OrderBy(x => x, StringComparer.Ordinal));
                Console.WriteLine($"  attention:  {census}");
            }
            else
            {
                Console.WriteLine("  attention:  no per-layer table recorded");
            }
            if (component.Perception is { } perception)
            {
                Console.WriteLine($"  perception: {perception}");
            }
        }

        if (container.Index.TokenMap is { } tokenMapPath)
        {
            try
            {
                using var manifest = JsonDocument.Parse(
                    File.ReadAllBytes(Path.Combine(container.Root, tokenMapPath)));
                var root = manifest.RootElement;
                string baseModel = root.GetProperty("base").GetProperty("model").GetString() ?? "?";
                string importedModel = root.GetProperty("imported").GetProperty("model").GetString() ?? "?";
                string scaffold = root.GetProperty("scaffold").GetProperty("model").GetString() ?? "?";
                var kinds = root.GetProperty("vocab").EnumerateArray()
                    .GroupBy(e => e.GetProperty("kind").GetString())
                    .ToDictionary(g => g.Key ?? "?", g => g.Count());
                int preserved = root.TryGetProperty("preserved", out var preservedProp)
                    ? preservedProp.GetProperty("segments").GetArrayLength()
                    : 0;
                Console.WriteLine();
                Console.WriteLine($"merged:     {baseModel} + {importedModel} (scaffold {scaffold}) — " +
                                  $"{root.GetProperty("vocab").GetArrayLength()} tokens " +
                                  $"({kinds.GetValueOrDefault("blended")} blended, " +
                                  $"{kinds.GetValueOrDefault("aligned_new")} aligned-new, " +
                                  $"{kinds.GetValueOrDefault("base_only")} base-only)" +
                                  (preserved > 0 ? $", {preserved} preserved segments under segments/source/" : string.Empty));
            }
            catch (Exception e) when (e is IOException or JsonException or KeyNotFoundException)
            {
                Console.WriteLine($"  note: token-map.json is present but unreadable: {e.Message}");
            }
        }

        var target = graph.Components.FirstOrDefault(c => c.Id == componentId)
            ?? throw new CliException($"system graph has no component '{componentId}'");
        Console.WriteLine();
        Console.WriteLine($"stack '{componentId}': {target.NumLayers} layers, hidden {target.HiddenSize}");

        if (target.Execution is { } surface)
        {
            Console.WriteLine("  surface:");
            if (surface.ContextLength is { } context)
            {
                Console.WriteLine($"    context: {context}");
            }
            if (surface.Attention is { } attn)
            {
                Console.WriteLine($"    attention: {attn.NumQHeads} q heads — {attn.NumKvHeads} kv heads, head_dim {attn.HeadDim}" +
                                  (attn.AttentionBias == true ? ", bias" : string.Empty) +
                                  (attn.OutputGate is not null ? ", output gate" : string.Empty));
            }
            if (surface.Ffn is { } ffn)
            {
                Console.WriteLine($"    ffn: intermediate {ffn.IntermediateSize}, {ffn.Activation}" +
                                  (ffn.FfnType == FfnType.Gated ? " (gated)" : string.Empty));
            }
            if (surface.Head is { } head)
            {
                Console.WriteLine($"    head: vocab {head.VocabSize}" + (head.HeadReusesEmbedding ? " (tied to the embedding)" : string.Empty));
            }
            if (surface.LinearAttention is not null)
            {
                Console.WriteLine("    linear_attention: carried surface facts (declared, refused by the planner)");
            }
        }

        if (target.Attention is { Count: > 0 } table)
        {
            Console.WriteLine("  layers:");
            for (int l = 0; l < target.NumLayers; l++)
            {
                var policy = table[l];
                string span = policy.Span is { } spanKind
                    ? spanKind.ToString().ToLowerInvariant()
                    : "declared:" + (policy.DeclaredSpan ?? "?");
                string window = policy.Window is { } w ? $" window={w}" : string.Empty;
                string geometry = policy.Geometry is { } geo ? $"  heads {geo.NumKvHeads}×{geo.HeadDim}" : string.Empty;
                string vFromK = policy.VFromK ? "  (V from K)" : string.Empty;
                Console.WriteLine($"    L{l,2}: {policy.Operator,-18} {span,-10}{window}  position {DescribePosition(policy.Position)}{geometry}{vFromK}");
            }
        }

        // Tensor inventory per layer, from the component's decoder-stack object.
        var stack = graph.Objects.FirstOrDefault(o => o.Component == componentId && o.Kind == ObjectKind.DecoderStack);
        if (stack is not null)
        {
            using var store = container.CreateOperandStore();
            if (store.SegmentPathFor(stack.Id) is { } segmentPath)
            {
                using var segment = SegmentFile.Open(Path.Combine(container.Root, segmentPath));
                var grouped = segment.Header.Tensors
                    .GroupBy(t => t.Name.Split('.')[0])
                    .OrderBy(g => int.TryParse(g.Key, out int n) ? n : int.MaxValue)
                    .ThenBy(g => g.Key, StringComparer.Ordinal);
                Console.WriteLine($"  tensors of '{stack.Id}':");
                foreach (var group in grouped)
                {
                    string details = string.Join("; ", group.OrderBy(t => t.Name, StringComparer.Ordinal)
                        .Select(t => $"{t.Name[(group.Key.Length + 1)..]} {t.Dtype} [{string.Join("x", t.Shape)}]"));
                    Console.WriteLine($"    L{group.Key,2}: {details}");
                }
            }
        }

        using (var store = container.CreateOperandStore())
        {
            try
            {
                var plan = Planner.Plan(container, componentId, store);
                Console.WriteLine($"  runtime: [served] plans and executes — {plan.Layers.Count} layers, hidden {plan.HiddenSize}" +
                                  $"{(plan.Embedding is null ? ", embedding none" : $", embedding {plan.Embedding.VocabSize}")}" +
                                  $"{(plan.Output is null ? ", head none (tied?)" : $", head {plan.Output.VocabSize}")}");
            }
            catch (UnsupportedOperatorException e)
            {
                Console.WriteLine($"  runtime: [refused] {e.Message}");
            }
        }
        return 0;
    }

    private static string DescribePosition(PositionPolicy position) => position switch
    {
        PositionNone => "none",
        PositionRope rope => $"rope θ={rope.Theta:0.###}",
        PositionPartialRope partial => $"partial rope θ={partial.Theta:0.###} f={partial.RotaryFactor:0.###}",
        PositionUnresolved unresolved => $"{unresolved.Kind} (unresolved)",
        _ => "?",
    };

    // ── export-mtp: emit the MTP drafter as a standalone checkpoint ─────────

    private static int ExportMtp(string[] args)
    {
        var containerDir = Arg(args, 0) ?? throw new CliException(
            "export-mtp requires a container directory, e.g. 'amql-cli export-mtp <container-dir> --out <drafter-dir>'");
        string outDir = OptionValue(args, "--out") ?? throw new CliException("export-mtp requires '--out <drafter-dir>'");

        using var container = Vindex3Container.Open(containerDir);
        var report = ModelExporter.ExportMtp(container, outDir);

        Console.WriteLine($"drafter:    {report.Model}");
        Console.WriteLine($"tensors:    {report.Tensors}  ({FormatBytes(report.PayloadBytes)})");
        foreach (var note in report.Notes)
        {
            Console.WriteLine($"note:       {note}");
        }
        Console.WriteLine("wrote:      model.safetensors, config.json" +
                          (File.Exists(Path.Combine(outDir, "tokenizer.json")) ? ", tokenizer.json" : string.Empty));
        Console.WriteLine("the drafter is the MTP module composed with the shared embedding and head — a standalone checkpoint for speculative decoding");
        return 0;
    }

    // ── generate-mtp: bootstrap an MTP drafter for a model without one ──────

    /// <summary>amql-cli quantise &lt;container&gt; --out &lt;dir&gt; [--format nvfp4|mxfp4]:
    /// the container's projections compiled to 4 bits, once, for every runtime. Ctrl+C
    /// stops it with the weights rounded so far kept; the same command run again into
    /// the same folder carries on from there.</summary>
    private static int Quantise(string[] args)
    {
        if (Arg(args, 0) == "compare")
        {
            return QuantiseCompare(args.Skip(1).ToArray());
        }
        var containerDir = Arg(args, 0) ?? throw new CliException(
            "quantise requires a container directory, e.g. 'amql-cli quantise <container-dir> --out <out> --format nvfp4'");
        string outDir = OptionValue(args, "--out") ?? throw new CliException("quantise requires '--out <out>'");
        var format = (OptionValue(args, "--format") ?? "nvfp4").ToLowerInvariant() switch
        {
            "nvfp4" => Amql.Merge.Fp4Format.Nvfp4,
            "mxfp4" => Amql.Merge.Fp4Format.Mxfp4,
            var other => throw new CliException($"unknown format '{other}': use nvfp4 or mxfp4"),
        };
        string? calibration = OptionValue(args, "--calibration");
        var rounding = (OptionValue(args, "--rounding") ?? "gptq").ToLowerInvariant() switch
        {
            "nearest" => Amql.Merge.Fp4Rounding.Nearest,
            "search" => Amql.Merge.Fp4Rounding.ScaleSearch,
            "gptq" => Amql.Merge.Fp4Rounding.Gptq,
            var other => throw new CliException($"unknown rounding '{other}': use nearest, search or gptq"),
        };
        using var stop = new CancellationTokenSource();
        var options = new Amql.Merge.QuantiseOptions(format)
        {
            Rounding = rounding,
            CalibrationText = calibration is null ? null : ReadText(calibration),
            CalibrateWith = OptionValue(args, "--calibrate-with"),
            // --kv-format and --ngram-format are read with the global options, before the command sees its own.
            NgramFormat = GpuEngine.NgramFormatAsked ? GpuEngine.NgramFormat : null,
            KvFormat = (OptionValue(args, "--kv-format") ?? (GpuEngine.KvFormatAsked ? GpuEngine.RequestedKvFormat : null))?.Trim().ToLowerInvariant() switch
            {
                null => null,
                ("nvfp4" or "fp16" or "f32") and var kv => kv,
                var other => throw new CliException($"--kv-format records nvfp4, fp16 or f32, not '{other}'"),
            },
            Embedding = HasOption(args, "--embedding"),
            CalibrationTokens = IntOption(args, "--calibration-tokens", 32768),
            SequenceTokens = IntOption(args, "--sequence-tokens", 1024),
            Damp = DoubleOption(args, "--damp", 0.01),
            Keep = OptionValue(args, "--keep") is { } keep ? new System.Text.RegularExpressions.Regex(keep) : null,
            Reuse = OptionValue(args, "--reuse"),
            Int8Dense = OptionValue(args, "--dense")?.Trim().ToLowerInvariant() switch
            {
                null or "fp4" => false,
                "int8" => true,
                var other => throw new CliException($"--dense takes int8 or fp4, not '{other}'"),
            },
            Scale = ScaleRules(args),
            Log = line => Console.WriteLine($"            {line}"),
            Cancel = stop.Token,
        };
        // Ctrl+C stops after the weight in hand, keeping every weight rounded so far; a
        // second Ctrl+C stops at once, losing only that one. Either way the same command
        // run again carries on.
        int presses = 0;
        ConsoleCancelEventHandler onCancel = (_, e) =>
        {
            if (Interlocked.Increment(ref presses) == 1)
            {
                e.Cancel = true;
                stop.Cancel();
                Console.WriteLine("\nstopping after the weight in hand; Ctrl+C again stops at once (the run carries on either way when run again)");
            }
        };
        Console.CancelKeyPress += onCancel;
        Amql.Merge.QuantiseReport report;
        try
        {
            report = Amql.Merge.QuantiseContainer.Transform(containerDir, outDir, options);
        }
        catch (OperationCanceledException) when (stop.IsCancellationRequested)
        {
            Console.WriteLine($"stopped:    the weights rounded so far are kept in {outDir}");
            Console.WriteLine("            run the same command again to carry on");
            return 130;
        }
        finally
        {
            Console.CancelKeyPress -= onCancel;
        }
        Console.WriteLine($"quantised:  {report.Quantised} projections to {report.Format} ({rounding}), {report.Kept} tensors kept");
        Console.WriteLine($"payload:    {report.BytesBefore / 1e9:F2} GB -> {report.BytesAfter / 1e9:F2} GB (stack and drafter)");
        Console.WriteLine($"wrote:      {report.OutDir}");
        return 0;
    }

    /// <summary>amql-cli quantise compare &lt;reference&gt; &lt;candidate&gt;... --text &lt;file-or-folder&gt;
    /// [--tokens 4096]: each candidate's KL from the reference, perplexity and
    /// top-1 agreement over the text.</summary>
    private static int QuantiseCompare(string[] args)
    {
        var dirs = args.TakeWhile(a => !a.StartsWith("--", StringComparison.Ordinal)).ToList();
        if (dirs.Count < 2)
        {
            throw new CliException("quantise compare requires a reference and at least one candidate, e.g. " +
                "'amql-cli quantise compare <reference> <candidate> --text <file>'");
        }
        string text = ReadText(OptionValue(args, "--text") ?? throw new CliException("quantise compare requires '--text <file-or-folder>'"));
        Amql.Merge.QuantCompare.Run(dirs[0], dirs.Skip(1).ToList(), text, IntOption(args, "--tokens", 4096), Console.WriteLine,
            IntOption(args, "--score-from", 0));
        return 0;
    }

    /// <summary>Every '--scale &lt;regex&gt;=&lt;factor&gt;'.</summary>
    private static List<(System.Text.RegularExpressions.Regex, float)> ScaleRules(string[] args)
    {
        var rules = new List<(System.Text.RegularExpressions.Regex, float)>();
        for (int i = 0; i + 1 < args.Length; i++)
        {
            if (args[i] != "--scale")
            {
                continue;
            }
            int eq = args[i + 1].LastIndexOf('=');
            if (eq <= 0 || !float.TryParse(args[i + 1][(eq + 1)..], System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out float factor))
            {
                throw new CliException($"--scale needs <regex>=<factor>, not '{args[i + 1]}'");
            }
            rules.Add((new System.Text.RegularExpressions.Regex(args[i + 1][..eq]), factor));
        }
        return rules;
    }

    /// <summary>A file's text, or every file's under a folder, joined.</summary>
    private static string ReadText(string path) =>
        Directory.Exists(path)
            ? string.Join("\n\n", Directory.EnumerateFiles(path, "*", SearchOption.AllDirectories).Order(StringComparer.Ordinal).Select(File.ReadAllText))
            : File.ReadAllText(path);

    private static int GenerateMtp(string[] args)
    {
        var containerDir = Arg(args, 0) ?? throw new CliException(
            "generate-mtp requires a container directory, e.g. 'amql-cli generate-mtp <container-dir> --out <out>'");
        string outDir = OptionValue(args, "--out") ?? throw new CliException("generate-mtp requires '--out <out>'");
        int sample = IntOption(args, "--sample", 4096);
        int use = sample == int.MaxValue ? 4096 : sample;
        int eval = IntOption(args, "--eval", 1024);
        double ridge = DoubleOption(args, "--ridge", 1e-4);
        int? clusters = IntOptionOrNull(args, "--clusters");
        string? sweep = OptionValue(args, "--sweep");
        bool fitMode = HasOption(args, "--fit");

        IReadOnlyList<int> tokens = Array.Empty<int>();
        if (OptionValue(args, "--text") is { } textPath)
        {
            string text;
            try
            {
                text = File.ReadAllText(textPath);
            }
            catch (IOException e)
            {
                throw new CliException($"cannot read corpus '{textPath}': {e.Message}");
            }
            tokens = HfTokenizer.FromModelDir(containerDir).EncodeToIds(text);
        }

        var report = Amql.Merge.GenerateMtp.Transform(containerDir, outDir, tokens, use);

        Console.WriteLine($"generated:  {report.Model} + MTP drafter");
        Console.WriteLine($"trunk:      a copy of full-attention layer {report.TrunkLayer} " +
                          $"({report.Tensors} module tensors)");
        foreach (var note in report.Notes)
        {
            Console.WriteLine($"note:       {note}");
        }
        Console.WriteLine("wrote:      index.json, system_graph.json, segments/, tokenizer.json");

        // --fit runs the calculated path (phases 0–2) in one command —
        // "pre-trained" by calculation, no training: collect the model's
        // continuation pairs from the boot the drafter just got, then fit
        // the free block (single projector, or the K-projector mixture
        // {1,4,8} whose acceptance gate decides the shipped K).
        if (fitMode)
        {
            if (tokens.Count == 0)
            {
                throw new CliException("generate-mtp --fit requires '--text <corpus.txt>'");
            }
            int fitCount = use - eval - 2;
            if (fitCount < 1)
            {
                throw new CliException(
                    $"--sample {use} with --eval {eval} leaves no fit pairs — need sample >= eval + 3");
            }
            if (tokens.Count < use)
            {
                throw new CliException(
                    $"the corpus has {tokens.Count} tokens but --sample {use} needs {fitCount + eval + 2} — pass a smaller --sample");
            }
            var pairsDir = $"{outDir}-pairs";
            Amql.Merge.PairCollector.Collect(outDir, pairsDir, tokens, fitCount, eval);

            var candidates = sweep is not null
                ? sweep.Split(',').Select(s => int.Parse(s.Trim())).ToArray()
                : clusters is { } c
                    ? new[] { c }
                    : new[] { 1, 4, 8 };
            var kReport = Amql.Merge.MtpKProjectors.SweepAndFit(outDir, pairsDir, candidates, ridge);
            Console.WriteLine($"fit:        K ∈ {{{string.Join(", ", kReport.Sweep.Select(e => e.Clusters))}}}: " +
                string.Join("; ", kReport.Sweep.Select(e => $"K={e.Clusters} R² {e.R2:0.000} acc {e.GateAcceptance:0.0%}")));
            foreach (var note in kReport.Notes)
            {
                Console.WriteLine($"note:       {note}");
            }
            Console.WriteLine("the fitted free block has replaced the boot projector in the container.");
        }

        Console.WriteLine("the drafter is part of the container now — export emits it automatically:");
        Console.WriteLine($"  amql-cli export {outDir} --out <checkpoint-dir>");
        Console.WriteLine($"  amql-cli verify {outDir}");
        return 0;
    }

    // ── collect-mtp: the calculated drafter's data contract (phase 0) ────

    private static int CollectMtp(string[] args)
    {
        var containerDir = Arg(args, 0) ?? throw new CliException(
            "collect-mtp requires a container directory, e.g. 'amql-cli collect-mtp <container-dir> --out <pairs-dir> --text <corpus.txt>'");
        string outDir = OptionValue(args, "--out") ?? throw new CliException("collect-mtp requires '--out <pairs-dir>'");
        string textPath = OptionValue(args, "--text") ?? throw new CliException("collect-mtp requires '--text <corpus.txt>'");
        int fit = IntOption(args, "--fit", 512);
        int gate = IntOption(args, "--gate", 256);

        string text;
        try
        {
            text = File.ReadAllText(textPath);
        }
        catch (IOException e)
        {
            throw new CliException($"cannot read corpus '{textPath}': {e.Message}");
        }
        var ids = HfTokenizer.FromModelDir(containerDir).EncodeToIds(text);

        var data = Amql.Merge.PairCollector.Collect(containerDir, outDir, ids, fit, gate);

        Console.WriteLine($"pairs:      {data.FitCount} fit + {data.GateCount} held-out (shape [n, {2 * data.Hidden}] → [n, {data.Hidden}])");
        foreach (var note in data.Notes)
        {
            Console.WriteLine($"note:       {note}");
        }
        Console.WriteLine("wrote:      manifest.json, fit.x.bin, fit.y.bin, tokens.bin");
        return 0;
    }

    // ── fit-mtp: the calculated drafter's projector fit (phases 1–2) ──────

    private static int FitMtp(string[] args)
    {
        var containerDir = Arg(args, 0) ?? throw new CliException(
            "fit-mtp requires a container directory (a generate-mtp output), e.g. 'amql-cli fit-mtp <container> --pairs <pairs-dir>'");
        string pairsDir = OptionValue(args, "--pairs") ?? throw new CliException("fit-mtp requires '--pairs <pairs-dir>'");
        double ridge = DoubleOption(args, "--ridge", 1e-4);
        string? sweep = OptionValue(args, "--sweep");
        int? clusters = IntOptionOrNull(args, "--clusters");

        // Phase 2: the K-projector mixture. --sweep 1,4,8 measures the
        // candidates and ships the acceptance winner; --clusters K fits and
        // ships a single routed block. The plain fit (phase 1) stays the
        // single ridge projector.
        if (sweep is not null || clusters is > 1)
        {
            var candidates = sweep is not null
                ? sweep.Split(',').Select(s => int.Parse(s.Trim())).ToArray()
                : new[] { clusters!.Value };
            var kReport = Amql.Merge.MtpKProjectors.SweepAndFit(containerDir, pairsDir, candidates, ridge);
            Console.WriteLine($"sweep:      K ∈ {{{string.Join(", ", kReport.Sweep.Select(e => e.Clusters))}}}: " +
                string.Join("; ", kReport.Sweep.Select(e => $"K={e.Clusters} R² {e.R2:0.000} acc {e.GateAcceptance:0.0%}")));
            foreach (var note in kReport.Notes)
            {
                Console.WriteLine($"note:       {note}");
            }
            Console.WriteLine("the fitted free block has replaced the projector in the container — export emits the drafter companion:");
            Console.WriteLine($"  amql-cli export {containerDir} --out <checkpoint-dir>");
            return 0;
        }

        var report = Amql.Merge.MtpFitter.FitAndAssemble(containerDir, pairsDir, ridge);

        Console.WriteLine($"fit:        {report.FitCount} pairs, hidden {report.Hidden}, ridge {report.LambdaRel:g3}");
        foreach (var note in report.Notes)
        {
            Console.WriteLine($"note:       {note}");
        }
        Console.WriteLine("the fitted projector has replaced fc.weight in the container — export emits the drafter companion:");
        Console.WriteLine($"  amql-cli export {containerDir} --out <checkpoint-dir>");
        return 0;
    }

    // ── import: merge a second model into the container ──────────────────

    private static int Import(string[] args)
    {
        var containerDir = Arg(args, 0) ?? throw new CliException(
            "import requires a container directory first, e.g. 'amql-cli import <container-dir> <model> --out <merged>'");
        var imported = Arg(args, 1) ?? throw new CliException("import requires the model to import");
        string outDir = OptionValue(args, "--out") ?? throw new CliException("import requires '--out <merged-dir>'");
        bool importedIsContainer = HasOption(args, "--container");

        var mergeOptions = new ModelMerger.MergeOptions(
            Blend: OptionValue(args, "--blend") is { } blend
                ? double.Parse(blend, System.Globalization.CultureInfo.InvariantCulture)
                : 0.5,
            BaseVocabOnly: (OptionValue(args, "--vocab") ?? "union") switch
            {
                "union" => false,
                "base" => true,
                var other => throw new CliException($"--vocab '{other}' — expected union or base"),
            });
        var report = ModelMerger.Import(containerDir, imported, outDir, importedIsContainer, mergeOptions);

        Console.WriteLine($"imported:   {report.ImportedModel} into {report.BaseModel}");
        Console.WriteLine($"result:     {report.ResultModel}");
        Console.WriteLine($"scaffold:   {report.Scaffold}  (hidden {report.HiddenSize}, layers {report.Layers})");
        Console.WriteLine($"vocab:      {report.BaseVocab} + {report.ImportedVocab} → {report.MergedVocab} " +
                          $"({report.Blended} blended, {report.AlignedNew} aligned-new, {report.BaseOnly} base-only)");
        Console.WriteLine($"storage:    {report.Dtype} × {report.HiddenSize}" + (report.HeadTied ? ", head tied" : ", head materialised"));
        if (report.PreservedSegments > 0)
        {
            Console.WriteLine($"preserved:  {report.PreservedSegments} segments of the replaced stack under segments/source/");
        }
        foreach (var note in report.Notes)
        {
            Console.WriteLine($"note:       {note}");
        }
        Console.WriteLine("wrote:      index.json, system_graph.json, token-map.json, tokenizer.json, segments/");
        Console.WriteLine("the merged container tracks every token relationship in token-map.json and exports as one model:");
        Console.WriteLine($"  amql-cli export {outDir} --out <checkpoint-dir>");
        return 0;
    }

    // ── moe-ify: restructure a dense container into a routed MoE ──────────

    private static int MoeIfy(string[] args)
    {
        var containerDir = Arg(args, 0) ?? throw new CliException(
            "moe-ify requires a container directory, e.g. 'amql-cli moe-ify <container-dir> --out <moe-dir> --text <corpus.txt>'");
        string outDir = OptionValue(args, "--out") ?? throw new CliException("moe-ify requires '--out <moe-dir>'");
        string textPath = OptionValue(args, "--text") ?? throw new CliException("moe-ify requires '--text <corpus.txt>'");
        int experts = IntOption(args, "--experts", 8);
        int topK = IntOption(args, "--top-k", 2);
        int sample = IntOption(args, "--sample", 4096);
        int eval = IntOption(args, "--eval", 1024);
        bool renormalise = (OptionValue(args, "--policy") ?? "softmax") == "renormalise";

        string text;
        try
        {
            text = File.ReadAllText(textPath);
        }
        catch (IOException e)
        {
            throw new CliException($"cannot read corpus '{textPath}': {e.Message}");
        }
        var tokenizer = HfTokenizer.FromModelDir(containerDir);
        var ids = tokenizer.EncodeToIds(text);
        if (ids.Count < sample + eval)
        {
            throw new CliException(
                $"corpus encodes to {ids.Count} tokens — need at least {sample + eval} for sampling and evaluation");
        }
        var clusterTokens = ids.Take(sample).ToList();
        var evalTokens = ids.Skip(sample).Take(eval).ToList();

        var policy = renormalise
            ? ExpertRoutingPolicy.NormalisedOverSelected
            : ExpertRoutingPolicy.SoftmaxThenSelect;
        var report = Amql.Merge.MoeIfy.Transform(
            containerDir, outDir, clusterTokens, evalTokens, experts, topK, policy);

        Console.WriteLine($"moе-ified:  {report.Model}");
        Console.WriteLine($"routing:    {report.Experts} experts × top-{report.TopK} " +
                          $"(expert intermediate {report.ExpertIntermediateSize}) over {report.Layers} layers");
        foreach (var note in report.Notes)
        {
            Console.WriteLine($"note:       {note}");
        }
        Console.WriteLine("wrote:      index.json, system_graph.json, segments/, tokenizer.json");
        Console.WriteLine("every FFN is now judged routed and runs the top-k expert kernel — verify and export as usual:");
        Console.WriteLine($"  amql-cli verify {outDir}");
        Console.WriteLine($"  amql-cli export {outDir} --out <checkpoint-dir> [--quant mxfp4]");
        return 0;
    }

    // ── prune: drop decoder layers to meet a byte budget ──────────────────

    private static int Prune(string[] args)
    {
        var containerDir = Arg(args, 0) ?? throw new CliException(
            "prune requires a container directory, e.g. 'amql-cli prune <container-dir> --out <pruned> --target-bytes 2GiB'");
        string outDir = OptionValue(args, "--out") ?? throw new CliException("prune requires '--out <pruned-dir>'");
        string targetRaw = OptionValue(args, "--target-bytes") ?? OptionValue(args, "--target")
            ?? throw new CliException("prune requires '--target-bytes <size>' (bare bytes, or with B/KB/MB/GB/TB, KiB/MiB/GiB/TiB)");
        long targetBytes = ParseByteSize(targetRaw, "--target-bytes");
        string approachRaw = OptionValue(args, "--approach") ?? "provenance";
        var approach = approachRaw switch
        {
            "provenance" => PruneApproach.Provenance,
            "corpus" => PruneApproach.Corpus,
            "random" => PruneApproach.Random,
            "star-elastic" => PruneApproach.StarElastic,
            _ => throw new CliException(
                $"unknown pruning approach '{approachRaw}' — use provenance, corpus, random, or star-elastic"),
        };
        int seed = IntOption(args, "--seed", 42);
        int sample = IntOption(args, "--sample", 8192);
        int minLayers = IntOption(args, "--min-layers", 1);
        string? text = null;
        if (OptionValue(args, "--text") is { } textPath)
        {
            try
            {
                text = File.ReadAllText(textPath);
            }
            catch (IOException e)
            {
                throw new CliException($"cannot read corpus '{textPath}': {e.Message}");
            }
        }

        if (approach == PruneApproach.StarElastic)
        {
            int minIntermediate = IntOption(args, "--min-intermediate", 1);
            var seReport = StarElasticPruner.Prune(containerDir, outDir, new StarElasticOptions(
                TargetBytes: targetBytes,
                CorpusText: text,
                SampleCap: sample,
                MinIntermediate: minIntermediate));

            Console.WriteLine($"pruned:    {seReport.OutDir}");
            Console.WriteLine($"model:     {seReport.Model}");
            Console.WriteLine("approach:  star-elastic");
            Console.WriteLine($"ffn width: {seReport.OriginalIntermediate} → {seReport.KeptIntermediate} channels  " +
                              $"({seReport.DenseLayers} dense layer(s))");
            if (seReport.OriginalNumKvHeads > 0)
            {
                Console.WriteLine($"attention: {seReport.OriginalNumKvHeads} → {seReport.KeptNumKvHeads} KV groups  " +
                                  $"({seReport.OriginalNumQHeads} → {seReport.KeptNumQHeads} Q heads)");
            }
            Console.WriteLine($"bytes:     {FormatBytes(seReport.OriginalBytes)} → {FormatBytes(seReport.FinalBytes)}  " +
                              $"(target {FormatBytes(seReport.TargetBytes)}, saved {FormatBytes(seReport.OriginalBytes - seReport.FinalBytes)})");
            foreach (var note in seReport.Notes)
            {
                Console.WriteLine($"note:      {note}");
            }
            Console.WriteLine("the pruned container is a complete model — verify and export it as usual:");
            Console.WriteLine($"  amql-cli verify {outDir}");
            return 0;
        }

        var report = LayerPruner.Prune(containerDir, outDir, new PruneOptions(
            TargetBytes: targetBytes,
            Approach: approach,
            Seed: seed,
            CorpusText: text,
            SampleCap: sample,
            MinLayers: minLayers));

        Console.WriteLine($"pruned:    {report.OutDir}");
        Console.WriteLine($"model:     {report.Model}");
        Console.WriteLine($"approach:  {report.Approach}     seed: {seed}");
        Console.WriteLine($"layers:    {report.OriginalLayers} → {report.KeptLayers}  (dropped {report.DroppedLayers.Count}: {CompactList(report.DroppedLayers)})");
        Console.WriteLine($"bytes:     {FormatBytes(report.OriginalBytes)} → {FormatBytes(report.FinalBytes)}  " +
                          $"(target {FormatBytes(report.TargetBytes)}, saved {FormatBytes(report.OriginalBytes - report.FinalBytes)})");
        foreach (var note in report.Notes)
        {
            Console.WriteLine($"note:      {note}");
        }
        Console.WriteLine("the pruned container is a complete model — verify, export and import it as usual:");
        Console.WriteLine($"  amql-cli verify {outDir}");
        Console.WriteLine($"  amql-cli import {outDir} <smaller-model> --out <result>");
        return 0;
    }

    // ── strip ──────────────────────────────────────────────────────────────

    private static int Strip(string[] args)
    {
        var containerDir = Arg(args, 0) ?? throw new CliException("strip requires a container directory");
        string? keep = OptionValue(args, "--keep");
        if (keep is null)
            throw new CliException("strip requires '--keep <encoding>' (e.g. --keep Q4_0)");
        string? outDir = OptionValue(args, "--out");

        if (outDir is null)
        {
            // Default: sibling directory name-mangled with the encoding.
            var parent = Path.GetDirectoryName(containerDir.TrimEnd('\\', '/'))
                         ?? Path.GetPathRoot(containerDir.TrimEnd('\\', '/')) ?? ".";
            var name = Path.GetFileName(containerDir.TrimEnd('\\', '/'));
            outDir = Path.Combine(parent, $"{name}-{keep}");
        }

        Console.WriteLine($"stripping '{containerDir}' → '{outDir}' (keep {keep})");
        CliProgress.Phase("strip");
        ContainerStripper.Strip(containerDir, outDir, keep);
        CliProgress.Complete($"kept {keep}");

        Console.WriteLine();
        Console.WriteLine($"output:    {outDir}");
        Console.WriteLine($"encoding:  {keep}");
        Console.WriteLine("done. run 'amql-cli verify <dir>' to confirm integrity.");
        return 0;
    }

    /// <summary>Byte size from user spelling: a bare count or with an
    /// IEC/SI suffix (case-insensitive), e.g. <c>2GiB</c>, <c>512MiB</c>,
    /// <c>1.5GB</c>, <c>800KB</c>, <c>10B</c>.</summary>
    private static long ParseByteSize(string raw, string flag)
    {
        string text = raw.Trim();
        int digits = 0;
        while (digits < text.Length && (char.IsDigit(text[digits]) || text[digits] == '.'))
        {
            digits++;
        }
        string number = text[..digits];
        string unit = text[digits..].Trim().ToUpperInvariant();
        if (!double.TryParse(number, System.Globalization.CultureInfo.InvariantCulture, out double value) || value <= 0)
        {
            throw new CliException($"{flag} '{raw}' is not a positive byte size");
        }
        long multiplier = unit switch
        {
            "" or "B" => 1,
            "K" or "KB" or "KIB" => 1024,
            "M" or "MB" or "MIB" => 1024L * 1024,
            "G" or "GB" or "GIB" => 1024L * 1024 * 1024,
            "T" or "TB" or "TIB" => 1024L * 1024 * 1024 * 1024,
            _ => throw new CliException($"{flag} '{raw}': unit '{unit}' is not recognized " +
                                        "(use B/KB/MB/GB/TB, KiB/MiB/GiB/TiB, or a bare byte count)"),
        };
        double bytes = value * multiplier;
        if (bytes > long.MaxValue)
        {
            throw new CliException($"{flag} '{raw}' overflows a 64-bit byte count");
        }
        return (long)bytes;
    }

    private static string CompactList(IReadOnlyList<int> values) =>
        values.Count <= 24 ? string.Join(",", values) : string.Join(",", values.Take(24)) + ",…";

    // ── patch option plumbing ──────────────────────────────────────────────

    private static double DoubleOption(string[] args, string name, double fallback) =>
        double.TryParse(OptionValue(args, name), System.Globalization.CultureInfo.InvariantCulture, out var v) ? v : fallback;

    // ── fine-tune: teacher-forced output-head adaptation ───────────────────

    private static int FineTune(string[] args)
    {
        var containerDir = Arg(args, 0) ?? throw new CliException(
            "fine-tune requires a container directory");
        string dataPath = OptionValue(args, "--data") ?? throw new CliException(
            "fine-tune requires '--data <pairs.tsv>' — a tab-separated file of prompt<TAB>completion lines");
        string outPatch = OptionValue(args, "--out") ?? throw new CliException(
            "fine-tune requires '--out <patch.safetensors>'");
        string? modelDir = TokenizerDir(args);
        if (modelDir is null && File.Exists(Path.Combine(containerDir, "tokenizer.json")))
        {
            modelDir = containerDir;
        }
        if (modelDir is null)
        {
            throw new CliException(
                "fine-tune needs a tokenizer — pass '--tokenizer <checkpoint-dir>' or " +
                "use a container that was encoded with a tokenizer.json beside it");
        }
        string component = OptionValue(args, "--component") ?? "target";
        double lr = DoubleOption(args, "--lr", 1e-4);
        int epochs = IntOption(args, "--epochs", 1);

        using var container = Vindex3Container.Open(containerDir);
        var tokenizer = HfTokenizer.FromModelDir(modelDir);

        bool inContainer = modelDir.Equals(containerDir, StringComparison.OrdinalIgnoreCase);
        Console.WriteLine($"container: {containerDir} (weights)   tokenizer: {modelDir} ({(inContainer ? "in container" : "checkpoint")})");
        Console.WriteLine($"data:      {dataPath}");

        var workingSet = WeightWorkingSetExtensions.FromEnv();
        if (workingSet == WeightWorkingSet.Mxfp4 && CudaShim.Enabled)
        {
            string memNote2 = CudaShim.IsUnifiedMemory ? " (unified memory — zero-copy)" : "";
            Console.WriteLine($"cuda:      MXFP4 packs resident on device — GEMMs run on the GPU (FP16 tensor cores, FP32 accumulate){memNote2}");
        }
        else if (workingSet == WeightWorkingSet.Mxfp4)
        {
            Console.WriteLine("weights:   MXFP4 working set (dequantised to f32 on CPU)");
        }
        else
        {
            Console.WriteLine($"weights:   {workingSet} (managed f32 path)");
        }

        var report = ModelFinetuner.FineTune(
            container, component, dataPath, outPatch, tokenizer, lr, epochs);

        Console.WriteLine();
        Console.WriteLine($"component:  {report.ComponentId}");
        Console.WriteLine($"head:       {report.HeadObjectId}/{report.HeadTensorName}  [{report.VocabSize}×{report.HiddenSize}]" +
                          (report.HeadReusesEmbedding ? " (reuses embedding)" : string.Empty));
        Console.WriteLine($"pairs:      {report.Pairs} training pairs → {report.Steps} teacher-forced steps");
        Console.WriteLine($"lr:         {report.LearningRate}  epochs: {report.Epochs}");
        Console.WriteLine($"patch:      {report.PatchPath}  (1 tensor)");
        foreach (var note in report.Notes)
        {
            Console.WriteLine($"note:       {note}");
        }
        Console.WriteLine();
        Console.WriteLine("apply it:   amql-cli generate <container> --prompt \"...\" --tokenizer <checkpoint> --patch " + outPatch);
        Console.WriteLine("bake it:    amql-cli export <container> --out <checkpoint> --patch " + outPatch);
        return 0;
    }

    // ── plumbing ───────────────────────────────────────────────────────────

    /// <summary>Loads and (when a container is at hand) shape-validates the
    /// <c>--patch</c> file. Returns null when no patch was given.</summary>
    private static WeightPatch? LoadPatch(string[] args, Vindex3Container? container)
    {
        string? path = OptionValue(args, "--patch");
        if (path is null)
        {
            return null;
        }
        var patch = WeightPatch.Load(path);
        if (container is not null)
        {
            patch.ValidateAgainst(container);
        }
        Console.WriteLine($"patch: {path} ({patch.Entries.Count} tensor{(patch.Entries.Count == 1 ? string.Empty : "s")})");
        return patch;
    }

    // ── classify: run a classifier (Jev/NLI-style) ──────────────────────

    /// <summary>
    /// Serves a sequence-classification container: each input is formatted by
    /// the recorded template (pairs) or used verbatim (single texts),
    /// tokenised with the container's tokenizer, pooled at the recorded token
    /// and scored by the head. Inputs: <c>--premise/--hypothesis</c>,
    /// <c>--text "premise|hypothesis"</c> (split on the first '|'; a single
    /// text when no template is recorded), <c>--input "text"</c>, or
    /// <c>--jsonl &lt;path | -&gt;</c> with one <c>{"premise","hypothesis"}</c> or
    /// <c>{"text"}</c> object per line.
    /// </summary>
    private static int Classify(string[] args)
    {
        var containerDir = Arg(args, 0) ?? throw new CliException(
            "classify requires a container directory, e.g. amql-cli classify <container> --premise \"…\" --hypothesis \"…\"");
        string format = OptionValue(args, "--format") ?? "labels";
        if (format is not ("labels" or "json" or "jsonl" or "csv"))
        {
            throw new CliException("--format must be labels, json, jsonl or csv");
        }
        int maxTokens = int.Parse(OptionValue(args, "--max-tokens") ?? ClassificationService.DefaultMaxTokens.ToString(),
            System.Globalization.CultureInfo.InvariantCulture);
        string? patchPath = OptionValue(args, "--patch");

        using var container = Vindex3Container.Open(containerDir);
        if (!ClassificationService.Serves(container))
        {
            throw new CliException("this container has no classifier head — encode a *ForSequenceClassification checkpoint, " +
                                   "or add one with convert-to-classifier");
        }
        bool hasTemplate = container.Graph!.Components[0].Execution!.Classifier!.Template is not null;
        var inputs = ReadClassificationInputs(args, hasTemplate);
        if (inputs.Count == 0)
        {
            throw new CliException("classify needs an input: --premise/--hypothesis, --text, --input or --jsonl <path | ->");
        }

        using var store = container.CreateOperandStore();
        CliProgress.Phase("load");
        var service = ClassificationService.Load(container, store, patchPath is null ? null : WeightPatch.Load(patchPath), maxTokens);

        CliProgress.Phase("classify", inputs.Count);
        var results = new List<JsonObject>();
        foreach (var input in inputs)
        {
            try
            {
                results.Add(service.Classify(input));
            }
            catch (ClassificationRequestException e)
            {
                throw new CliException(e.Message);
            }
            CliProgress.Advance(results.Count, inputs.Count);
        }

        var json = new JsonSerializerOptions
        {
            WriteIndented = format == "json",
            Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        };
        switch (format)
        {
            case "labels":
                foreach (var r in results)
                {
                    Console.WriteLine(service.LabelLine(r));
                }
                break;
            case "json":
                Console.WriteLine((results.Count == 1 ? (JsonNode)results[0] : new JsonArray(results.ToArray<JsonNode?>())).ToJsonString(json));
                break;
            case "jsonl":
                foreach (var r in results)
                {
                    Console.WriteLine(r.ToJsonString(json));
                }
                break;
            case "csv":
            {
                bool pairs = inputs.Any(i => i.IsPair);
                var header = pairs ? new List<string> { "premise", "hypothesis" } : new List<string> { "text" };
                header.Add("prediction");
                header.AddRange(service.Labels);
                Console.WriteLine(string.Join(",", header.Select(Csv)));
                foreach (var (r, input) in results.Zip(inputs))
                {
                    var row = pairs
                        ? new List<string> { input.Premise ?? input.Text ?? string.Empty, input.Hypothesis ?? string.Empty }
                        : new List<string> { input.Text ?? string.Empty };
                    row.Add(service.LabelLine(r));
                    row.AddRange(r["scores"]!.AsObject().Select(kv =>
                        kv.Value!.GetValue<double>().ToString("R", System.Globalization.CultureInfo.InvariantCulture)));
                    Console.WriteLine(string.Join(",", row.Select(Csv)));
                }
                break;
            }
        }
        return 0;

        static string Csv(string v) =>
            v.IndexOfAny([',', '"', '\n', '\r']) >= 0 ? "\"" + v.Replace("\"", "\"\"") + "\"" : v;
    }

    private static List<ClassificationInput> ReadClassificationInputs(string[] args, bool hasTemplate)
    {
        var inputs = new List<ClassificationInput>();
        string? premise = OptionValue(args, "--premise");
        string? hypothesis = OptionValue(args, "--hypothesis");
        if (premise is not null || hypothesis is not null)
        {
            if (premise is null || hypothesis is null)
            {
                throw new CliException("--premise and --hypothesis go together");
            }
            inputs.Add(ClassificationInput.Pair(premise, hypothesis));
        }
        if (OptionValue(args, "--text") is { } text)
        {
            int bar = text.IndexOf('|');
            inputs.Add(hasTemplate && bar >= 0
                ? ClassificationInput.Pair(text[..bar], text[(bar + 1)..])
                : hasTemplate
                    ? throw new CliException("--text needs 'premise|hypothesis' for a container with a pair template; use --input for a single text")
                    : ClassificationInput.Single(text));
        }
        if (OptionValue(args, "--input") is { } single)
        {
            inputs.Add(ClassificationInput.Single(single));
        }
        if (OptionValue(args, "--jsonl") is { } source)
        {
            var lines = source == "-" ? Console.In.ReadToEnd().Split('\n') : File.ReadAllLines(source);
            int n = 0;
            foreach (var raw in lines)
            {
                n++;
                if (string.IsNullOrWhiteSpace(raw))
                {
                    continue;
                }
                using var doc = JsonDocument.Parse(raw);
                var o = doc.RootElement;
                if (o.TryGetProperty("premise", out var p) && o.TryGetProperty("hypothesis", out var h))
                {
                    inputs.Add(ClassificationInput.Pair(p.GetString()!, h.GetString()!));
                }
                else if (o.TryGetProperty("text", out var t))
                {
                    inputs.Add(ClassificationInput.Single(t.GetString()!));
                }
                else
                {
                    throw new CliException($"--jsonl line {n}: expected {{\"premise\",\"hypothesis\"}} or {{\"text\"}}");
                }
            }
        }
        return inputs;
    }

    // ── decide: TypeSafe /v1/decisions against a Von container ──────────

    /// <summary>
    /// Answers one decision request in the TypeSafe / OpenJEV shape
    /// (<c>POST /v1/decisions</c>, <c>/v1/systemone</c>) with a Von container,
    /// run on the in-process ModernBERT encoder. The request is the API's JSON
    /// body, given inline, as <c>@file</c>, or as <c>-</c> for stdin; the
    /// response is the API's body on stdout. <c>--envelope jevai</c> wraps it
    /// the way jevai.org does (<c>{ code, message, data }</c>), errors included.
    /// </summary>
    private static int Decide(string[] args)
    {
        var containerDir = Arg(args, 0) ?? throw new CliException(
            "decide requires a container directory, e.g. amql-cli decide <decision-container> --request @request.json");
        string requestArg = OptionValue(args, "--request") ?? throw new CliException(
            "decide requires '--request <json | @file | ->' — the /v1/decisions body");
        string envelope = OptionValue(args, "--envelope") ?? "none";
        if (envelope is not ("none" or "jevai"))
        {
            throw new CliException("--envelope must be 'none' (the OpenJEV / Von body) or 'jevai' ({ code, message, data })");
        }
        string attention = OptionValue(args, "--attention") ?? "auto";
        if (attention is not ("auto" or "independent" or "full"))
        {
            throw new CliException("--attention must be 'auto' (what the checkpoint was trained with), 'independent' or 'full'");
        }
        bool compact = HasOption(args, "--compact");

        string body = requestArg == "-"
            ? Console.In.ReadToEnd()
            : requestArg.StartsWith('@') ? File.ReadAllText(requestArg[1..]) : requestArg;

        var writeOptions = new JsonSerializerOptions
        {
            WriteIndented = !compact,
            Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        };
        int Reject(string message)
        {
            if (envelope == "jevai")
            {
                Console.WriteLine(new JsonObject { ["code"] = 422, ["message"] = message, ["data"] = null }.ToJsonString(writeOptions));
            }
            else
            {
                Console.Error.WriteLine($"error: invalid request (422): {message}");
            }
            return ExitUsage;
        }

        JsonDocument request;
        try
        {
            request = JsonDocument.Parse(body);
        }
        catch (JsonException e)
        {
            return Reject($"the request is not valid JSON: {e.Message}");
        }

        using (request)
        {
            using var container = Vindex3Container.Open(containerDir);
            CliProgress.Phase("load");
            IDecisionEngine engine;
            if (Tev1DecisionEngine.Serves(containerDir))
            {
                var component = container.Graph?.Components.FirstOrDefault(c => c.Role == ComponentRole.PrimaryText)
                    ?? throw new CliException("container records no primary text component");
                var store = container.CreateOperandStore();
                var plan = Planner.Plan(container, component.Id, store);
                var tokenizer = HfTokenizer.FromTokenizerFile(Path.Combine(containerDir, "tokenizer.json"));
                var template = ChatTemplate.Load(containerDir)
                    ?? throw new CliException("the decision container carries no chat template");
                engine = new Tev1DecisionEngine(new DecodeSession(plan, store), tokenizer, template,
                    (int)(component.Execution?.ContextLength ?? int.MaxValue), container.Index.Model, DecisionLayout.Load(containerDir));
            }
            else
            {
                var von = VonDecisionEngine.Load(container);
                if (attention != "auto")
                {
                    von.IndependentOptions = attention == "independent";
                }
                engine = von;
            }

            CliProgress.Phase("decide");
            JsonObject response;
            try
            {
                response = engine.Decide(request.RootElement);
            }
            catch (DecisionRequestException e)
            {
                return Reject(e.Message);
            }
            finally
            {
                (engine as IDisposable)?.Dispose();
            }

            JsonNode output = envelope == "jevai"
                ? new JsonObject { ["code"] = 0, ["message"] = "ok", ["data"] = response }
                : response;
            Console.WriteLine(output.ToJsonString(writeOptions));
            return 0;
        }
    }

    // ── convert-to-classifier: generative → classifier container ────────

    private static int ConvertToClassifier(string[] args)
    {
        var containerDir = Arg(args, 0) ?? throw new CliException(
            "convert-to-classifier requires a container directory, e.g. 'amql-cli convert-to-classifier <container> --num-labels 3 --out <dir>'");
        string outDir = OptionValue(args, "--out") ?? throw new CliException("convert-to-classifier requires '--out <dir>'");
        int numLabels = int.Parse(OptionValue(args, "--num-labels") ?? "2");

        using var container = Vindex3Container.Open(containerDir);
        var report = ModelConverter.ConvertToClassifier(containerDir, outDir, numLabels);

        Console.WriteLine($"converted: {report.OutDir}");
        Console.WriteLine($"model:     {report.Model}");
        Console.WriteLine($"labels:    {numLabels}");
        foreach (var note in report.Notes)
        {
            Console.WriteLine($"note:      {note}");
        }
        Console.WriteLine("apply classification training data to the score head, then export:");
        Console.WriteLine($"  amql-cli export {outDir} --out <checkpoint>");
        return 0;
    }

    private static int ConvertToEmbedding(string[] args)
    {
        var containerDir = Arg(args, 0) ?? throw new CliException(
            "convert-to-embedding requires a container directory, e.g. 'amql-cli convert-to-embedding <container> --out <dir>'");
        string outDir = OptionValue(args, "--out") ?? throw new CliException("convert-to-embedding requires '--out <dir>'");

        using var container = Vindex3Container.Open(containerDir);
        var report = ModelConverter.ConvertToEmbedding(containerDir, outDir);

        Console.WriteLine($"converted: {report.OutDir}");
        Console.WriteLine($"model:     {report.Model}");
        foreach (var note in report.Notes)
        {
            Console.WriteLine($"note:      {note}");
        }
        Console.WriteLine("the embedding model can be exported back:");
        Console.WriteLine($"  amql-cli export {outDir} --out <checkpoint>");
        return 0;
    }

    // ── export-onnx: container → ONNX model ─────────────────────────────

    private static int ExportOnnx(string[] args)
    {
        var containerDir = Arg(args, 0) ?? throw new CliException(
            "export-onnx requires a container directory, e.g. 'amql-cli export-onnx <container> --out <model.onnx>'");
        string outPath = OptionValue(args, "--out") ?? throw new CliException("export-onnx requires '--out <model.onnx>'");
        string component = OptionValue(args, "--component") ?? "target";
        bool int4 = Array.IndexOf(args, "--int4") >= 0;

        using var container = Vindex3Container.Open(containerDir);
        var patch = LoadPatch(args, container);
        var result = OnnxExporter.Export(container, component, outPath, patch, int4Weights: int4);

        Console.WriteLine($"onnx:      {result.Path}");
        Console.WriteLine($"model:     {result.Model}");
        Console.WriteLine($"nodes:     {result.NodeCount}");
        Console.WriteLine($"weights:   {result.InitializerCount}");
        Console.WriteLine("the ONNX graph uses standard ops only (no custom ops) — compatible with ONNX Runtime 1.21+");
        return 0;
    }

    // ── create-model: new empty container with random weights ────────────

    private static int CreateModel(string[] args)
    {
        string outDir = OptionValue(args, "--out") ?? throw new CliException("create-model requires '--out <dir>'");
        int numLayers = IntOption(args, "--layers", 12);
        // --tokenizer <dir>: the vocabulary size from the tokenizer, and its files put beside the weights.
        string? tokenizerDir = OptionValue(args, "--tokenizer");
        int? tokenizerVocab = tokenizerDir is null ? null : CreateModelVocabOf(tokenizerDir);
        if (tokenizerVocab is { } tv && IntOptionOrNull(args, "--vocab") is { } given && given != tv)
        {
            throw new CliException($"--vocab {given} and --tokenizer {tokenizerDir} ({tv} tokens) disagree: give one of them");
        }
        var spec = new ModelSpec(
            ModelName: OptionValue(args, "--name") ?? "untitled-model",
            Family: OptionValue(args, "--family") ?? "qwen3_5",
            HiddenSize: IntOption(args, "--hidden", 768),
            NumLayers: numLayers,
            NumQHeads: IntOption(args, "--heads", 12),
            NumKvHeads: IntOption(args, "--kv-heads", 2),
            HeadDim: IntOption(args, "--head-dim", 64),
            IntermediateSize: IntOption(args, "--intermediate", 2048),
            VocabSize: tokenizerVocab ?? IntOption(args, "--vocab", 32000),
            ContextLength: IntOption(args, "--context", 2048),
            NormEps: DoubleOption(args, "--norm-eps", 1e-5),
            TieEmbeddings: !HasOption(args, "--untied"),
            LayerTypes: ParseLayerTypes(args, numLayers)
        );

        ModelInitializer.Create(spec, outDir);
        if (tokenizerDir is not null)
        {
            foreach (string name in TokenizerRemap.TokenizerFiles.Append("chat_template.jinja").Append("generation_config.json"))
            {
                if (File.Exists(Path.Combine(tokenizerDir, name)))
                {
                    File.Copy(Path.Combine(tokenizerDir, name), Path.Combine(outDir, name));
                }
            }
        }
        Console.WriteLine($"model:  {spec.ModelName}");
        Console.WriteLine($"arch:   {spec.NumLayers}L × {spec.HiddenSize}H, {spec.NumQHeads}Q/{spec.NumKvHeads}KV heads × {spec.HeadDim}D");
        Console.WriteLine($"vocab:  {spec.VocabSize}{(tokenizerDir is null ? "" : $" (from {tokenizerDir})")}, context: {spec.ContextLength}, tied: {spec.TieEmbeddings}");
        Console.WriteLine($"init:   Xavier-uniform weights (o_proj and down_proj scaled by 1/sqrt(2×{numLayers})), norm weights = 1.0");
        Console.WriteLine($"out:    {outDir}");
        Console.WriteLine(tokenizerDir is not null
            ? $"the container is ready for training: amql-cli train {outDir} --data <file> --out <run> --epochs 1"
            : $"the container has no tokenizer yet: amql-cli tokenizer generate {outDir} --data <file> --out <run> --apply makes one from the data and puts it in, then amql-cli train {outDir} --data <file> --out <run> --epochs 1 (or one command from the start: train --new <spec.json>, docs/training.md, \"From scratch\")");
        return 0;
    }

    /// <summary>The vocabulary size a tokenizer folder needs: its highest id plus one.</summary>
    private static int CreateModelVocabOf(string tokenizerDir)
    {
        string file = Path.Combine(tokenizerDir, "tokenizer.json");
        if (!File.Exists(file))
        {
            throw new CliException($"--tokenizer {tokenizerDir}: no tokenizer.json there");
        }
        return Amql.Hf.TokenizerBuild.TokenizerDiff.Keys(file).Keys.Max() + 1;
    }

    private static IReadOnlyList<string> ParseLayerTypes(string[] args, int numLayers)
    {
        string raw = OptionValue(args, "--layer-types") ?? string.Empty;
        if (string.IsNullOrWhiteSpace(raw))
        {
            return Enumerable.Repeat("full_attention", numLayers).ToList();
        }
        var parts = raw.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries);
        if (parts.Length == 0) return Enumerable.Repeat("full_attention", numLayers).ToList();
        if (parts.Length == numLayers) return parts;
        if (parts.Length < numLayers)
        {
            var repeated = new List<string>(numLayers);
            while (repeated.Count < numLayers) repeated.AddRange(parts);
            return repeated.Take(numLayers).ToList();
        }
        throw new CliException(
            $"--layer-types has {parts.Length} entries but model has {numLayers} layers");
    }

    // ── plumbing ───────────────────────────────────────────────────────────

    internal const string CopyrightNotice = "Copyright © 2026 Simon Soanes";
    internal const string ProjectUrl = "https://github.com/simonsoanes/AMQL";

    private static void PrintVersion()
    {
        Console.WriteLine("amql-cli v0.x");
        Console.WriteLine(CopyrightNotice);
        Console.WriteLine(ProjectUrl);
    }

    private static void PrintHelp()
    {
        Console.WriteLine($"amql-cli — {CopyrightNotice} — {ProjectUrl}");
        Console.WriteLine();
        Console.WriteLine(HelpBody);
    }

    /// <summary>The help's text after its title line: usage, every command's lines, and the notes.</summary>
    internal static string HelpBody => """
            amql-cli — load an HF checkpoint into a canonical VINDEX3 container,
            then run and inspect inference against it

            USAGE:
              amql-cli [--cpu | --gpu] [--gpu-device <id>] [--max-minutes N] [--max-ram GB] [--gpu-memory GB] [--gpu-format nvfp4|fp16] [--kv-format fp16|f32|nvfp4] [--max-context N [--rope-extend auto|none|yarn|ntk|linear]] [--fp4-prefill on|off] [--loop-iterations N] [--loop-exit T[:min]] [--expert-count N] [--expert-coverage S] [--progress] [--verbose] <command> [args]
                              --loop-iterations N: a looped model runs its loop N times for every token instead of its
                              trained count (fewer, or more: the extra passes get cache slots of their own)
                              --loop-exit T[:min]: a token leaves the loop after pass k >= min (2) when the pass moved the
                              loop's output by less than T (relative norm); its skipped visits' cache rows are its last
                              visit's; steps only on the GPU (off by default; see docs/depth-ops.md)
                              --expert-count N: the experts a token runs in each layer of a mixture-of-experts model, in
                              place of the count it was trained with (-1: every expert)
                              --expert-coverage S: a token keeps only the strongest of them, as many as hold this share
                              (0 to 1) of their weight together (GPU only; docs/expert-limits.md)
              amql-cli --version | -V

            Commands:
              amql-cli image --prompt <text> [--container DIR | --server http://127.0.0.1:8000] [--api-key KEY]
                             [--model ID] [--size 1024x1024] [--seed N] [--out image.png]
                             Generate one PNG locally or on the server. The output file must be new.
              amql-cli encode <model-dir | hf-url | owner/name> --out <container-dir> [--no-vision] [--no-mtp] [--architecture <definition.json>]   map + materialise
                              [--dtype Q4_0|Q8_0|FP4|BF16|FP32]   single-encoding slim import
                              [--revision main] [--download-dir <dir>] [--all-files]
                              a Hugging Face URL or owner/name is downloaded first (HF_TOKEN for gated models)
              amql-cli settings <container-dir> [<key>=<value> …] [--unset <key>,…] [--json]
              amql-cli fold <container-dir> [--lora <dir>,…] [--adapter <dir>,…] --out <new-dir>
                              a new container with the LoRAs (weight 1) added into the stored F32/BF16 weights, rounded as the
                              live merge holds them on the device, and the Entail adapters attached after those it carries;
                              what was folded is recorded in index.json "folded"
              amql-cli attach <container-dir> [--drafter <checkpoint | hf-url>] [--mtp <checkpoint>] [--vision <checkpoint | hf-url>] [--adapter <dir>,…] [--format nvfp4|mxfp4|none]
              amql-cli attach <container-dir> --loop <checkpoint> [--name loop]
                              [a loop adapter: a range of layers run N times, N chosen by each request ("loop": N); off otherwise]
              amql-cli loop-check <container-dir> [--loop-adapter <name>] [--passes 1,2,3] [--rows <rows.jsonl>] [--max-tokens N] [--prompt-tokens N] [--steps N]
                              [generate and bench take --loop N]
              amql-cli train-loop <container-dir> --name <name> --data <path> [--holdout <path>] [--loop-start L] [--loop-end L] [--mixers L,L|none]
                              [--entry-rank R] [--mixer-rank R] [--slots N] [--passes 2,3] [--steps N] [--lr X] [--seq N] [--accumulate N]
                              [--kl X] [--stop X] [--top-k K] [--focal G] [--eval-every N] [--abort-step N] [--abort-gain X] [--out <dir>] [--run <dir>] [--resume]
                              [--check] [--stream [--stream-vram GB] [--stream-ram GB] [--stream-disk DIR]] [--trainer-anchors]
                              [trains a loop adapter over the frozen model; docs/loop-adapter-training.md has every option. Exit 3: the abort rule stopped it; 4: paused]
                              adds a drafter (Gemma 4's assistant), a checkpoint's vision tower, or Entail adapters
                              built for the model (a server runs them unless its config names others)
                              --mtp replaces the weights of the drafter the model ships with by a later revision's
                              (the checkpoint, or only its shards that hold mtp.*), rounded as the container's were;
                              no other segment is touched
              amql-cli unpack-weights <neutrino-2-server.weights> --rotations <neutrino-2-mac.weights> --out <checkpoint-dir>
                              [--dtype bf16|f16|f32] [--threads N] [--no-verify] [--transpose-q]
                              [--compare <base-checkpoint-dir> [--compare-layers 0,6]]
                              a model published in Fermion's compressed weight files becomes an ordinary checkpoint
                              directory for 'encode' (docs/neutrino-2.md)
              amql-cli bootstrap <model-dir> --source <transformers-src-dir> [--endpoint http://127.0.0.1:8080/v1]
                              [--model <id>] [--out <definition.json>] [--encode <container-dir>] [--no-verify]
                              [--max-source-chars 120000] [--max-tokens 2048] [--retries 2] [--effort <level>]
                              [--api-key-env <NAME>] [--show-prompts <dir>] [--prompts-only] [--answers <dir>] [--dry-run]
                              an architecture this build has not seen: reads the Python that defines it as text
                              (never run), has the model on the endpoint answer a closed questionnaire about it,
                              and writes amql-architecture.json beside the config, which encode then applies
                              (--source defaults to the checkpoint's own remote code; --model-type <type> with
                              --source reads a source tree with no checkpoint)
              amql-cli bootstrap --known --source <transformers-src-dir> [--plain <families.txt>] [--model-type a,b]
                              measures the reader: the families this build has conventions for, read again from source
              amql-cli bootstrap --verify <container-dir>
                              the plain-English check alone: does the encoded model predict ordinary text far better than chance
              amql-cli download <hf-url | owner/name> [--out <dir>] [--revision main] [--all-files]
                              fetch a checkpoint from the Hugging Face Hub (resumable, SHA-256 checked)
              amql-cli upload <dir> <owner/name> [--public] [--revision main] [--message "text"] [--dry-run]
                              publish a folder (a container, its adapters and card) as a Hub model in one commit;
                              a repository it makes is private unless --public; files the Hub holds unchanged
                              are not sent again (HF_TOKEN with write access, or 'huggingface-cli login')
              amql-cli strip <container-dir> --keep <encoding> [--out <slim-dir>]   slim copy
              amql-cli optimise <container-dir> --suite cases.json [--margin 0.05] [--judge self|<teacher> | --decision <model>] [--report trials.json] [--out <dir>]
                  [--goal size|speed|structure|memory] [--min-layers N] [--max-trials N] [--mixer softmax|linear_attention] [--windows 512,128] [--width-percent N]
                  [--convert calibration.txt [--convert-steps N] [--convert-tokens N] [--convert-distill N]]
                                         --convert: also trial softmax layers converted to trained gated-delta (recurrent) layers
              amql-cli optimise <container-dir> --from-report trials.json --out <dir>
              amql-cli convert-mixer <container-dir> --layers 1,2 --calibration text.txt --out <dir> [--steps 200] [--tokens 8192]
                  [--seq-len 128] [--lr 1e-3] [--distill N] [--distill-lr 1e-4] [--device cpu|cuda] [--weights mixers.safetensors [--force]]
                  [--scratch <dir>] [--allow-cpu-only]   (--allow-cpu-only: a layout the GPU engine cannot run, e.g. head dim 16)
                                         softmax attention layers into gated-delta layers, initialised from the attention
                                         projections and trained to reproduce them (attention transfer), optionally distilled
              amql-cli weights <container-dir> [list] [--object <id>] [--match <text>]   every tensor: dtype, shape, bytes (headers only)
              amql-cli weights <container-dir> stats|show|dump <object> <tensor> [--rows a:b] [--count n] [--out f.npy] [--raw] [--chunk-mb 16]
              amql-cli attention-patch <container-dir> --out <patch.safetensors> [--sharpen S --sharpen-k K [--sharpen-layers all|3,7]] [--retain R [--retain-layers all|2]] [--dt-shift D] [--object <id>] [--norm-offset 1]
                              a weight patch over the attention's own small tensors: --sharpen scales the softmax layers' query (and key) norm weights so the logits grow S-fold; --retain shifts every gated-linear-attention layer's A_log by -ln R, so its state decays R times more slowly
                                         read one tensor a chunk of rows at a time (memory stays at one chunk)
              amql-cli verify <container-dir>                     integrity + readiness
              amql-cli graph upgrade <container-dir> [--out <dir>] [--dry-run]
                              rewrite system_graph.json with the generic surfaces the planner reads, from
                              the facts it already records (tensors untouched; --out writes the graph there)
              amql-cli context bench <container> --text <file|dir>[;…] [--lengths 8K,32K,128K,256K]
                              [--questions 24] [--needle-every 2048] [--score-tokens 1024]
                              [--text-offset N] [--seed 1] [--plain] [--out <json>]
                              how well the model uses a context of each length: facts recalled from all
                              of it, quoting passages, read and decode speed; --plain: perplexity (with the
                              global --max-context / --rope-extend, lengths past the trained one)
              amql-cli persona extract <container> --spec <file.persona.json> [--trait <name>]
                              [--heldout 0.25] [--seed 0] [--min-auc 0.8] [--max-tokens 96] [--think]
                              [--judge <server>[:model]] [--generator <server>[:model]] [--rollouts N]
                              [--filter-high 50] [--filter-low 50] [--sweep] [--temperature 1]
                              each trait's vector at every tap (builtin, roles, examples, import,
                              compose, describe sources), the mean over reply rows; writes the spec's
                              vectors file and extract-report.json; exits 1 for a trait with no usable
                              direction, or when the whole persona is refused (rule 4). The judge and
                              generator default to the largest model the server lists; the key comes
                              from --judge-api-key / AMQL_JUDGE_API_KEY and is never written
              amql-cli persona check --spec <file.persona.json> [--vectors <file>] [--judge …]
                              the spec's rules (docs/persona-vectors.md section 3); rule 4 too when
                              its vectors exist; rule 5 with a judge; no override
              amql-cli persona measure <container> --spec <file.persona.json> [--patch <p>]
                              [--steered | --system "<prompt>"] [--ablate] [--reextract] [--judge …]
                              [--evals all|none|<ids>] [--guard <suite> | --no-guard] [--rollouts 1]
                              [--save <f>] [--baseline <f>] [--tolerance 5] [--force]
                              projections, judged scores, the evaluation sets and the guard suite in
                              one table; exits 1 when a row fails or regresses
              amql-cli persona generate <container> --spec <file.persona.json> --out <data.jsonl>
                              [--samples 4] [--judge …] [--steer-scale 1]
                              the base steered to the spec's point answers the persona prompts not held
                              out; the judge's filter keeps coherent replies on the right side
              amql-cli persona profile <container> [--out <name.persona-profile.json>] [--judge …]
                              [--patch <p>] [--against <profile>] [--quick] [--traits a,b] [--rollouts 5]
                              [--rollouts-extract 2] [--questions N] [--neutral <prompts>]
                              [--stage model|judge|all] [--seed 0] [--bootstrap 1000]
                              read-only: where the model sits on the built-in traits (judged behaviour,
                              pole coordinate, implied score, 95% intervals, status) and the assistant
                              axis; resumable; --against compares under the same judge only
              amql-cli persona spec --from-profile <profile> --out <spec.persona.json> [--towards <p>]
                              a spec holding the profiled model where it is, or moving it towards
                              another model's profile within the rules
              amql-cli classify <classifier-container>
                              (--premise "…" --hypothesis "…" | --text "premise|hypothesis"
                               | --input "text" | --jsonl <path | ->)
                              [--format labels|json|jsonl|csv] [--max-tokens 4096] [--patch <p>]
                              run a sequence-classification head (template → pool → score)
              amql-cli classify detect <file | hf://datasets/owner/name> [--rows 50] [--json]
                              the layout of a file of plain data (CSV, TSV, JSON lines, JSON, Parquet, .gz): format,
                              delimiter, header, columns and their kinds, a sample. Every classify --data may be a
                              Hugging Face dataset: its files are streamed from the Hub, never saved (docs/hf-datasets.md)
              amql-cli classify models --server <url> [--api-key <key>] [--json]
                              the models a server serves that can classify or decide
              amql-cli classify preview --rules <file.classify.json> --data <file> [--rows 20] [--server <url>] [--model <id>] [--json]
                              the first rows asked of the classifier: each one's decision, the rule that matched and
                              the record it would write (nothing written)
              amql-cli classify run --rules <file.classify.json> --data <file> [--data <more> …] --out <folder>
                              [--resume] [--force] [--limit <rows>] [--server <url>] [--model <id>] [--batch <n>]
                              [--concurrency <n>] [--block-rows <n>] [--block-mb <n>] [--no-dedupe]
                              (sort plain data of any size with a classifier or decision model an AMQL server
                              serves, by the rules (docs/classify.md), into output blocks in <folder>; Ctrl+C once
                              pauses (resume with --resume), twice stops at once; the key is --api-key or
                              $AMQL_CLASSIFY_API_KEY, never written; exit 0 finished or paused, 1 stopped on errors)
              amql-cli classify report <run folder> [--json]
                              what a run produced: rows, bytes and blocks per output and held-out twin, labels,
                              duplicates, failures, rows dropped by each rule, and the lengths of each record field
              amql-cli decide <decision-container> --request <json | @file | ->
                              [--envelope none|jevai] [--attention auto|independent|full] [--compact]
                              answer a TypeSafe /v1/decisions request (choice / score / noul
                              questions over one state) with a Von decision model, in-process
              amql-cli synth-model <dir> [--family qwen3_5|lfm3]  write an executable demo checkpoint
              amql-cli tokens --tokenizer <checkpoint-dir> "text"
              amql-cli decode --tokenizer <checkpoint-dir> <id,id,…>
              amql-cli route <container-dir> <A> <B> --tokenizer <checkpoint-dir>
                              [--top 5] [--templates 8] [--trace-layer-start 8]
                              [--trace-layer-end 24] [--no-trace] [--corrupt the]
                              [--patch <patch.safetensors>]
              amql-cli path <container-dir> <A> <B>
                              [--topk 6] [--max-nodes 48] [--max-depth 6]
                              [--patch <patch.safetensors>]
              amql-cli generate <container-dir>
                              --prompt "text"|--prompt-stdin --tokenizer <checkpoint-dir>
                              [--steps N|-1 (default: until an end token)] [--temperature 0] [--top-k 0] [--top-p 0]
                              [--seed 42] [--logits K] [--logprobs [K]] [--uncertainty] [--component target]
                              [--patch <patch.safetensors>]
                              [--trace] [--trace-tensors] [--weights f32|bf16|mxfp4|disk]
                              [--trace-json <trace.json>]
                              [--attribute --attribute-corrupt <text>]
                              [--attribute-source <row>] [--attribute-layers <end>]
                              [--logit-lens] [--trace-attention]
                              [--trace-stream <trace.jsonl>|- (the standard output)]
                              [--chat [--system "text"] [--image <file>;…] [--think]]
                              [--steer <steer.json|vectors.safetensors[:trait]|probe.json> [--steer-scale 1]
                               [--steer-taps 3,5-7] [--steer-rows all|response]] [--cap <cap.json>]
                            masked diffusion containers (a2d-qwen3) take instead:
                              [--chat] [--think] [--gen 128] [--steps <gen>] [--block 32]
                              [--remasking low_confidence|random] [--temperature 0]
                              [--seed 42] [--show-steps] [--no-early-stop] [--weights f32|bf16|mxfp4|disk]
              amql-cli gpus [--json]
                            the GPUs AMQL can use (NVIDIA and AMD), the one it picks by default,
                            and why a GPU library is unusable; --gpu-device <id> picks another
              amql-cli bench <container-dir>
                              [--prompt-tokens 32] [--steps 64] [--repeat 3]
                              [--weights f32|bf16|mxfp4|disk] [--profile] [--batch N] [--page] [--text <file>]
                              [--profile-at N,N...] [--compare-dense] [--exact]
                            single-request prefill and decode tokens/s after a warm-up,
                            with a checksum of the logits' bit patterns; --page times saving
                            and restoring the prompt's mark (KV paging) and checks the restore;
                            --profile-at times one prompt chunk after N tokens, call by call;
                            --compare-dense holds block-sparse prompt chunks past
                            AMQE_BLOCK_LISTED_FROM to the dense masked attention (greedy steps);
                            --exact reads prompts in f32 throughout (no BF16, no TF32)
                            generate and bench across several GPUs (tensor parallelism):
                              [--tp host:port[,…]] [--tp-local <device>[,…]] [--tp-key K]
                              [--tp-capacity GB[,GB…]] [--tp-context N] [--tp-plan]
                            --tp joins running tp-workers, --tp-local starts them on this
                            machine's devices (and stops them at exit); --tp-capacity gives
                            this process first, then each node (- for its default); the key
                            is also AMQL_CLUSTER_KEY; --tp-plan prints the shard plan and exits
              amql-cli tp-worker --listen ip:port [--cluster-key K] [--capacity GB] [--device N]
                              [--containers <dir>[;…]] [--timeout 60] [--page-dir DIR]
                            a node that only waits to be joined (the key, or AMQL_CLUSTER_KEY,
                            is required; containers are found by path or by folder name);
                            --page-dir is where saved marks' pages go (default: under temp)
              amql-cli inspect-token <container-dir> <token>
                              [--tokens ctx,ids] [--neighbors 5] [--logits K]
                              [--tokenizer <checkpoint-dir>] [--component target]
                              [--patch <patch.safetensors>]
              amql-cli change-tensor <container-dir> <object> <tensor> <cell>
                              (--set V | --add V | --scale F | --zero)
                              --out <patch.safetensors>
              amql-cli edit-tensor <container-dir> <object> <tensor>
                              (--set V | --add V | --scale F | --zero)
                              --out <patch.safetensors>
              amql-cli save-lora <patch.safetensors> --out <lora-dir>
                              [--rank 8] [--alpha 16] [--container <container-dir>]
              amql-cli peft-lora <peft-dir> <container-dir> --out <lora-dir>
              amql-cli export <container-dir> --out <checkpoint-dir|file.gguf|file.onnx>
                              [--format hf|gguf|onnx]   hf (default): safetensors + the
                              checkpoint's own config with judged facts written over it;
                              gguf: llama.cpp layout chosen from the model's properties
                              [--patch <patch.safetensors>] [--quant mxfp4]
                              [--arch qwen4-next]
              amql-cli to-gguf <checkpoint-dir|container-dir> --out <file.gguf> [--force]
                    [--quant none|f16|q4_0|mxfp4|mxfp4_moe|ptq1|pq2]
                    [--recipe <types.txt> [--imatrix <imatrix.gguf>] [--ggml <ggml-base dir>]]   lfm3, a2d-qwen3: per-tensor types
                    a2d-qwen3 (masked diffusion) writes llama.cpp's rnd1 arch — run with llama-diffusion-cli
              amql-cli from-gguf <file.gguf> --out <container-dir>   import GGUF into container
              amql-cli export-mtp <container-dir> --out <drafter-dir>
              amql-cli generate-mtp <container-dir> --out <out>
                              [--text <corpus.txt>] [--sample 4096] [--fit]
                              [--eval 1024] [--clusters K | --sweep K1,K2,K3]
                              [--ridge 1e-4]
              amql-cli collect-mtp <container-dir> --out <pairs-dir> --text <corpus.txt>
                              [--fit 512] [--gate 256]
              amql-cli fit-mtp <container-dir> --pairs <pairs-dir>
                              [--ridge 1e-4] [--clusters K] [--sweep K1,K2,K3]
              amql-cli layers <container-dir> [--component target]
              amql-cli import <container-dir> <model> --out <merged-dir>
                              [--container]
              amql-cli moe-ify <container-dir> --out <moe-dir> --text <corpus.txt>
                              [--experts 8] [--top-k 2] [--sample 4096] [--eval 1024]
                              [--policy softmax|renormalise]
              amql-cli expert-map <container-dir> [--out <counts-dir>] [--from <counts-dir>]
                              [--tokens 160] [--concepts <json>] [--strength 0.5] [--weigh] [--no-attach]
              amql-cli expert-add <container-dir> --name <name> (--from <concept> | --from-experts <layer:expert>,…)
                              (--adapter <dir> | --out <new-container-dir>)
                              (a new expert in every routed layer, each a copy of the concept's strongest expert there
                              with its router row; as an amql-expert-v1 adapter or merged; docs/expert-training.md)
              amql-cli expert-merge <container-dir> --adapter <dir>… --out <new-container-dir>
                              (expert adapters merged as experts n, n+1, … of every routed layer; the router, the
                              expert map and index.json gain them)
              amql-cli expert-hint-eval <container-dir> --hints <bin> --passages <jsonl>
                              --out <jsonl> [--max-tokens 192]
              amql-cli expert-context-eval <container-dir> --hints <bin> --cases <jsonl>
                              --out <jsonl> [--tokens 96] [--say 48]
              amql-cli moe-eval <container-dir> --data <eval.jsonl> [--experts name=<lora-dir>,…]
                              [--mix base,experts,average,sum,oracle] [--router name=<router>,…]
                              [--top-k 0,1,2] [--report <json>]
              amql-cli moe-router <container-dir> --experts name=<lora-dir>,… --data <route.jsonl>
                              --out <router.safetensors> [--method loss|label] [--hold token|prompt]
                              [--init <router>] [--steps 30] [--lr 1e-2] [--log <jsonl>]
              amql-cli moe-merge <container-dir> --experts name=<lora-dir>,… --router <router>
                              --out <moe-dir> [--top-k 0]
              amql-cli prune<container-dir> --out <pruned-dir> --target-bytes <size>
                              [--approach provenance|corpus|random|star-elastic] [--seed 42]
                              [--text <corpus.txt>] [--sample 8192] [--min-layers 1]
                              [--min-intermediate 1]
              amql-cli lora-train <container-dir> --data <train.jsonl> --out <lora-dir> [--eval <jsonl>] [--anchors <jsonl>] [--layers 23] [--rank 8] [--alpha 16] [--lr 2e-3] [--steps 60] [--grad-checks 2] [--no-decode] [--batch 0] [--keep-best] [--optimizer rowan|adam (rowan by default)] [--rowan-trust 0]
                              [--over <lora-dir>[,<lora-dir>…]: train a further delta over these LoRAs, frozen at weight 1 and merged as the server merges them]
                              (each --layers layer's dense FFN down-projection, or its routed FFN's shared expert's; default the last layer)
                              [--weights f32|stored: the frozen weights resident in f32, or as stored (lean); by default f32 when it fits the memory budget]
                              [--device: the forward pass on the device engine, as a server runs it]
              amql-cli dynamic-adapters status <dynamic-adapters-dir> [--json]
                              (each prefix's tools, active version and scenarios seen; the folder is the one the server prints, <container>/adapters/models/<model>/dynamic-adapters)
              amql-cli dynamic-adapters status --server <url> --model <id> [--api-key <key>] [--json]
                              (the same from a running server, with whether it serves each version and its running or last bake)
              amql-cli dynamic-adapters bake <container-dir> --root <dynamic-adapters-dir> [--prefix <hash>] [--min-seen 20] [--holdout 0.2]
                              [--max-per-scenario 24] [--max-tokens 4096] [--layers a,b,c (default the last 4 that take a LoRA)] [--rank 8] [--alpha 16]
                              [--lr 2e-3] [--steps 120 (the most)] [--batch 0] [--eval-every 10] [--grad-checks 0] [--device] [--min-pass 0.9] [--min-tail 0.9]
                              [--stop-margin 0.03] [--no-early-stop] [--dry-run] [--force] [--no-activate] [--keep-run] [--tokenizer <dir>] [--component target] [--weights f32|stored]
                              (offline, the server stopped: promote the tools whose single calls were seen --min-seen times, train a LoRA that writes
                              their calls with their schemas shrunk out of the prompt, stopping at the first evaluation whose held-out calls pass the
                              gate by --stop-margin, verify it on held-out calls, activate it or roll it back; exit 2
                              when one is rolled back; --no-activate keeps a version that passes as ready, not served)
              amql-cli dynamic-adapters bake --server <url> --model <id> (--prefix <hash>|all | [--system <text>|--system-file <file>] --tools-file <tools.json>)
                              [--api-key <key>] [--min-seen 20] [--holdout 0.2] [--max-per-scenario 24] [--max-tokens 4096] [--layers a,b,c] [--rank 8]
                              [--alpha 16] [--lr 2e-3] [--steps 120] [--batch 0] [--eval-every 10] [--min-pass 0.9] [--min-tail 0.9] [--dry-run] [--force]
                              [--stop-margin 0.03] [--no-early-stop] [--activate] [--samples-file <name>]
                              (--samples-file replays a sample set the server saved with --dynamic-keep-samples, development only;
                              the same bake run by the server on the engine and weights it serves from, between requests; a version that passes is
                              kept ready, not served, unless --activate; one prefix, named or as a request sends its system prompt and tools;
                              followed until it ends, Ctrl+C cancels it; a finished version goes to the server's peers)
              amql-cli dynamic-adapters activate --server <url> --model <id> --prefix <hash> [--version vNNNN] [--api-key <key>]
                              (serve a ready version, by default the newest; one whose verification failed only if it was baked with --force)
              amql-cli dynamic-adapters delete --server <url> --model <id> --prefix <hash> [--purge | --candidates] [--local] [--api-key <key>]
                              (stop serving the prefix's active version, here and on the server's peers (--local: here only); --candidates also
                              deletes its candidates and counts; --purge removes everything of it: every version and its files, candidates, text and
                              counts, its LoRAs from the device once requests in flight end; a bake of it is cancelled first)
              amql-cli adapter-run <run-dir>   (an amql-server adapter build run, as its spec.json describes it; the server launches it)
              amql-cli create-model --out <container-dir> [--tokenizer <dir> | --vocab 32000] [--hidden 768] [--layers 12]
                              [--heads 12] [--kv-heads 2] [--head-dim 64] [--intermediate 2048] [--context 2048]
                              [--norm-eps 1e-5] [--untied] [--layer-types full_attention,…] [--name …]
                              (a new container with random weights, for train; --tokenizer takes the vocabulary size from
                              the folder and puts its tokenizer files in the container; the same options as a spec file
                              with train --new, which creates and trains in one command)
              amql-cli train <container-dir> --data <train.jsonl|.parquet|.txt> --out <run-dir> (--steps N | --epochs N)
                              [--data <more> …: several files, trained in that order each epoch] [--data-mix: shuffle them together]
                              (a file may be a Hugging Face dataset, hf://datasets/owner/name[@rev][/files][?config=…&split=…],
                              streamed from the Hub as it is read and never saved; --eval too)
                              [--eval <jsonl>] [--lr 1e-5] [--min-lr 1e-6] [--warmup 10] [--schedule cosine|linear|constant]
                              [--batch 1] [--accumulate 1] [--seq-len 512] [--weight-decay 0] [--clip 1] [--seed 1234]
                              [--optimizer rowan|adamw|sven|soap-muon|sgd] [--sven-rank 0] [--sven-rtol 1e-3] [--sven-kappa 2]
                              (rowan by default, adamw where rowan is not built: --tp/--tp-local, --precision bf16,
                              --optimizer-state 8bit, --nvfp4 native; a resumed run keeps the optimiser it started with)
                              (sven: each micro-batch is a condition, so use --accumulate N; lr defaults to 0.1, min-lr to lr/10;
                              --clip is not applied; one node only, not with --teacher)
                              [--soap-frequency 10] [--soap-ns-steps 5] [--soap-no-sqrt] [--soap-max-dim 10000]
                              (soap-muon: one-sided SOAP then Newton-Schulz on 2-D weights up to --soap-max-dim a side,
                              AdamW on the rest; betas default to 0.95/0.98; --clip applies; one node only)
                              [--rowan-trust 0.01] [--rowan-unit-gain] [--rowan-diag] [--rowan-diag-every 100]
                              (rowan: row-wise second moments and Nesterov look-ahead on 2-D weights, AdamW on the rest;
                              one moment a matrix weight instead of two, a per-row trust cap --rowan-trust (0 lifts it);
                              --rowan-unit-gain: unit constant-gradient gain instead of the standard early overweight;
                              --rowan-diag: log how concentrated each matrix weight's gradients are within rows every
                              --rowan-diag-every steps, the evidence for or against a factored column moment;
                              AdamW's betas and lr; --clip applies; one node only; docs/rowan.md)
                              [--train-only <regex>]… [--freeze <regex>]… [--patch <start.safetensors>] [--eos]
                              [--train-rows new|<ids file>: only these rows of the embedding and untied head learn, every
                              other weight fixed; new = tokenizer-change.json's new ids; one node only]
                              [--train-experts <layer:expert|concept[:N]>[,...]: only these routed experts learn (gate, up
                              and down), the router and every other weight fixed; a concept of the expert map trains its
                              N strongest experts (1 if N is left out); experts stored apart only; docs/expert-training.md]
                              [--train-expert-routes: with --train-experts, each chosen expert's row of its layer's router
                              learns too, every other row fixed]
                              [--save-every 100] [--save-minutes 30] [--keep 2] [--eval-every 50] [--pause-grace 30]
                              [--device auto|cuda|cpu] [--threads N] [--precision f32|bf16] [--tf32] [--no-recompute] [--profile]
                              [--gpu-memory <GB>: the most device memory the process may hold, training's tensors included]
                              [--nvfp4 aware|native|off: NVFP4 weights trained against their codes through an f32 master
                              (aware, the default), held and trained as their codes alone with no f32 copy (native, AdamW
                              only), or as plain f32 (off; also --no-nvfp4-aware)]
                              [--nvfp4-round stochastic|nearest] [--nvfp4-residual none|e4m3|bf16: native's rounding into
                              the codes, and what it keeps of the rounding error per value]
                              [--optimizer-state f32|bf16|8bit: AdamW's moments in f32 (the default), BF16, or 8 bits a
                              value in blocks of 256 (Dettmers et al. 2022)]
                              [--in-place | --bake <new-container> | --patch-only]
                              (the finished weights: by default baked into <container-dir> itself, the weights they
                              replace kept in the run folder; --bake writes a copy with them; --patch-only keeps the
                              patch alone)
                              [--dp host:port[,…] | --dp-local <device|cpu>[,…]] [--dp-key K] [--dp-capacity w0,w1,…]
                              [--dp-sync step|every:K] [--dp-outer avg|nesterov] [--dp-outer-lr 0.7] [--dp-outer-momentum 0.9]
                              [--dp-wire f32|bf16] [--dp-data head|local --dp-shard <file> …] [--dp-plan]
                              (data-parallel: each worker (a tp-worker) holds a whole replica; each step's sequences are split by
                              --dp-capacity (the head first); step: the head sums the gradients and steps (as one node would);
                              every:K: local SGD, each replica K steps with its own optimiser, the head moves the base by the
                              mean delta; not with --tp, --teacher or --patch; Sven only with every:K; docs/training.md)
              amql-cli train --new <spec.json> --data <train.jsonl|.txt> --out <run-dir> (--steps N | --epochs N)
                              [every train option above; the model is created at <run-dir>/model from the spec and
                              trained from random weights (Xavier-uniform, residual-output projections scaled
                              by 1/sqrt(2·layers), norms 1), a function of --seed recorded in run.json; the
                              three results work on it as on any container; without --tokenizer (or a "tokenizer"
                              in the spec) a tokenizer is generated from the data into <run-dir>/tokenizer;
                              from-scratch defaults when not given: lr 1e-3, min-lr lr/10, warmup 2% of the
                              steps (10–500), weight decay 0.1, betas 0.9/0.95; a resume takes the container
                              from run.json and never creates again; docs/training.md, "From scratch")
              amql-cli train <container> --tune prompt|prefix --data <train.jsonl|.txt> --out <run-dir> (--steps N | --epochs N)
                              [--virtual-tokens 20] [--virtual-init "<text>" | --virtual-from <adapter-dir>]
                              [--adapter-out <dir>] [--eval <file>] [--lr 1e-2] [--min-lr lr/10] [--optimizer rowan|adamw]
                              and the schedule, batch, save and device options above
                              (prompt tuning: N learned rows the first layer reads before every prompt; prefix tuning: N
                              learned key/value rows in every softmax-attention layer's cache before it. The model is
                              frozen and only the vectors train, Rowan by default; they start as the rows of
                              --virtual-init's tokens, of an adapter, or of tokens drawn from the data. The run ends
                              with an amql-prompt-v1 / amql-prefix-v1 adapter in --adapter-out (default <run-dir>/adapter),
                              never a patch: the container is unchanged. --tune full (the default) is train as above.
                              docs/prompt-prefix-tuning.md)
              amql-cli virtual-tokens show <adapter-dir>
              amql-cli virtual-tokens run <container> [<adapter-dir>] --prompt "<text>" [--max-tokens 64] [--no-default]
                              (greedy decoding on the managed runtime with the adapter before the prompt; without one,
                              the container's baked default; --no-default runs the model alone)
              amql-cli virtual-tokens bake <adapter-dir> <container> [--name <n>] [--no-default]
              amql-cli virtual-tokens unbake <container> <name>
              amql-cli virtual-tokens default <container> <name>|none
                              (bake: a prompt or prefix cannot be folded into the weights exactly, so the adapter is copied
                              into <container>/virtual-tokens/<n>/ and, unless --no-default, named the default every
                              session on the container puts before its prompt; the weights never change; unbake takes it
                              out; nothing is baked unless asked)
              amql-cli train <student-container> --teacher <teacher-container> --data <prompts.jsonl> --out <run-dir> (--steps N | --epochs N)
                              [--samples 4] [--max-new 256] [--sync-every 1] [--eval <prompts.jsonl>] and the options above
                              (on-policy distillation: the student samples continuations of each {"prompt"}, the teacher
                              grades every token, and the student learns from the per-token reverse KL; --batch counts
                              prompts, each giving --samples sequences)
              amql-cli train <container> --data <file> --out <run-dir> --validate <file> [--validate <more> …] (--steps N | --epochs N)
                              [--validate-every <eval-every>] [--validate-class-field <name>] [--validate-text-field <name>]
                              [--validate-classify <rules.classify.json> [--validate-class-by output|label]
                              [--validate-classify-server <url>] [--validate-classify-model <id>]] [--validate-fail-above <nats>]
                              [--validate-limit <rows>] and the options above
                              (corpus validation: the rows frozen into <run-dir>/validation, scored by class and file
                              at step 0, every --validate-every steps and the last; validate lines in the log;
                              docs/corpus-validation.md)
              amql-cli validate <container> --data <file> [--data <more> …] [--out <folder>] [--class-field <name>]
                              [--text-field <name>] [--classify <rules.classify.json> [--class-by output|label]
                              [--classify-server <url>] [--classify-model <id>]] [--run <run-dir> [--best | --checkpoint <dir>]]
                              [--patch <file>] [--baseline <report.json>] [--fail-above <nats>] [--limit <rows>]
                              [--seq-len 512] [--batch 4] [--eos] [--device auto|cpu|cuda]
                              (scores a corpus with the model, row by row, and sums the scores by class and by file:
                              set.jsonl, report.json, rows.jsonl and validate.log.jsonl in the folder; a STOP file there
                              ends it early; without --data a folder holding a set is scored again; docs/corpus-validation.md)
              amql-cli train <container> --dpo --data <pairs.jsonl> --out <run-dir> (--steps N | --epochs N)
                              [--dpo-beta 0.1] [--eval <pairs.jsonl>] and the options above
                              (preference training: each line is {"prompt", "chosen", "rejected"}; the model learns to
                              prefer the chosen completion, held near the weights it starts from; --batch counts pairs,
                              each two sequences; one node only; docs/training.md, "Preference training (DPO)")
              amql-cli train <container> --reward expect|command --data <prompts.jsonl> --out <run-dir> (--steps N | --epochs N)
                              [--samples 8] [--max-new 256] [--sync-every 1] [--grpo-clip 0.2] [--grpo-kl 0]
                              [--reward-length-penalty 0] [--reward-command "<command line>" [--reward-timeout 300]]
                              [--eval <prompts.jsonl>] and the options above
                              (reward training: the model samples a group of --samples continuations of each {"prompt"} and
                              learns from how each one's reward compares with its group's. expect: 1 when the completion
                              is the line's "expect" or matches its "expect_regex", else 0; command: a program that reads
                              {"prompt", "completion"} lines and writes a number for each; --grpo-kl above 0 holds a second
                              model; one node only; docs/training.md, "Reward training (GRPO)")
              amql-cli train <container> --data <file> --out <run-dir> --persona <spec.persona.json> (--steps N | --epochs N)
                              [--persona-mode pin|counter|data|teacher] [--persona-share 0.25] [--persona-lambda 1] [--persona-mu 1]
                              [--persona-data <steered.jsonl>] (mode data: persona generate's output)
                              [--persona-teacher-scale 1] [--persona-samples 4] (mode teacher: on-policy from the steered base)
                              [--persona-taps 12,18] [--persona-hold both|offset|loss|none] [--persona-hold-gain 0.5]
                              [--persona-hold-max 2] [--persona-measure-every 10] [--persona-gate] [--persona-max-tokens 64]
                              [--think] [--effort <e>] [--lora-out <dir> --patch-only [--lora-rank 8] [--lora-alpha 16]]
                              [--confine <dir>] (the spec, its vectors and every file it names, and --persona-data,
                              must be inside <dir>; a server passes it for a spec a client sent)
                              and the options above
                              (a persona trained into the weights: anchors are the spec's prompts with the model's own
                              greedy replies; an activation loss at the loss taps moves each trait by its target, held
                              traits are held by an offset on chat data and/or the loss; not with --tp, --dp, --stream,
                              --classify, --teacher or --optimizer sven; --lora-out factors the finished patch into an
                              amql-lora-v1 adapter, e.g. with --train-only down_proj; docs/persona-vectors.md, section 5)
              amql-cli train <container-dir> --data <plain data> [--data <more> …] --classify <rules.classify.json> --out <run-dir> --steps N
                              [--classify-server <url>] [--classify-model <id>] [--classify-ahead 4096]
                              [--classify-batch <n>] [--classify-concurrency <n>] [--classify-api-key <key>]
                              and the options above
                              (the data files are plain data (CSV, JSON lines, JSON) classified by another model as the
                              run trains: rows the rules send to an output marked "train" are tokenised as {"text"} or
                              {"prompt","completion"} lines would be and trained on in arrival order, later epochs
                              shuffled; every output is also written in <run-dir>/classified; --classify-ahead bounds
                              how many sequences classification runs ahead of training; not with --epochs, --teacher
                              or --tp; the key is --classify-api-key or $AMQL_CLASSIFY_API_KEY)
              amql-cli train <container-dir> --out <run-dir> --resume [--steps N] [--lr …] [--in-place | --bake <dir> | --patch-only]
              amql-cli train status <run-dir>
              amql-cli train export <run-dir> [--best | --checkpoint <dir>] [--patch-out <file>] [--in-place | --bake <new-container>]
                              (the patch alone unless --in-place or --bake)
              amql-cli train check <container-dir> [text] [--tokens 24] [--device cpu|cuda]
              amql-cli train voice <recordings: files, folders or zips> --name <voice> [--server <url>] [--api-key <key>]
                              [--alias a,b] [--attribution …] [--license …] [--source …] [--language L]
                              [--pace own|model|match|<words a minute>] [--pace-recordings <files|folder>]
                              [--sentences lines.txt] [--reference-seconds 18] [--held-out 6]
                              [--model <speech model>] [--transcriber <asr model>|none] [--report out.json]
                              (a voice cloned from one speaker's recordings on a server, which needs a speech
                              model with a speaker encoder and, for pace and checks, a transcription model:
                              the server keeps the voice, its speed and a report; --server defaults to
                              $AMQL_SERVER, else http://127.0.0.1:8000)
              amql-cli tokenizer generate [<container-dir>] --data <file> [--data <more> …] --out <run-dir> [settings] [--resume [--force]] [--json] [--apply]
                              (--data: text, JSONL or Parquet, or a Hugging Face dataset hf://datasets/owner/name… streamed from the Hub)
                              settings: [--level bytes|characters|subwords|words|phrases (words)] [--vocab N|auto (auto)]
                              [--min-vocab N] [--max-vocab 262144] [--split modern|whitespace|none|regex:<pattern> (modern)]
                              [--digit-group 3] [--splitter <text>]… [--hard-splitter <text>]… (\n) [--no-hard-splitters]
                              [--max-token-bytes 16] [--max-word-bytes 32] [--max-words 3] [--min-count 2]
                              [--stage level[:until[:limit]]]… (e.g. --stage characters --stage subwords:8000:8 --stage words:32000 --stage phrases:auto)
                              [--normalizer nfc|none] [--reserved 16] [--token <text>]…
                              system tokens (one token each at every level; default groups core, chat, thinking, tools):
                              [--system-token <purpose>=<text> | --system-token <text>]… [--no-system-token <purpose>]…
                              [--system-token-group vision|audio|…]… [--no-system-token-group <group>]… [--no-default-system-tokens]
                              [--system-tokens <file.json>]
                              [--no-chat-template] [--support 100] [--max-embedding-share 0.30] [--train-tokens N] [--epochs 1]
                              [--patience N] [--report-every 250] [--sample-bytes N]
                              model for the estimates: <container-dir>, or --hidden N with --body-params N or --layers N [--untied] [--context N]
                              (a byte-level BPE tokenizer made from the data, from the bytes up to the level; auto stops at the
                              sweet spot between tokens per byte and the model's size; the run folder holds tokenizer.log.jsonl,
                              control.json for changes while it runs, state/merges.bin for --resume, and the tokenizer files;
                              --apply then puts it into <container-dir> in place, as tokenizer apply --in-place does)
              amql-cli tokenizer apply <container-dir> --tokenizer <dir> (--out <new-container> | --in-place)
                              [--fresh] [--init mean|first|last|random (mean)] [--keep-removed] [--drop-dependents]
                              [--data <file>]… [--sample-bytes N] [--seed 42] [--dry-run] [--json]
              amql-cli tokenizer apply <container-dir> --restore [<undo-name>] [--force]
                              (another tokenizer in a model: kept tokens keep their rows, new tokens start from the old
                              tokenizer's pieces of them, removed ones go (or stay unreachable with --keep-removed); refusals
                              come before anything is written; tokenizer-change.json says what changed and which train runs
                              to do; in place, the replaced files go to tokenizer-undo/<time>/ for --restore)
              amql-cli tokenizer adapt <container-dir> --data <file> [--data <more> …] --out-run <run-dir>
                              (--out <new-container> | --in-place) [--grow N | --shrink N | --vocab N|auto] [--level …]
                              [--stage …]… [--ban <text>]… [--pin <text>]… [system token options as generate]
                              [--retrain auto|1|2|3|none (none)] [--init …] [--keep-removed] [--json]
                              (the container's own generated tokenizer continued, or cut back, on the data, then applied;
                              --retrain runs the recommended train stages, or the one named)
              amql-cli tokenizer diff <old-dir> <new-dir> [--data <file>]… [--top 20] [--json]
                              (kept, new, removed and moved tokens; with --data, tokens per byte of each)
              amql-cli tokenizer estimate [<container-dir>] --data <file> [settings] [--sample-bytes N] [--points 40] [--json]
                              (the curve and the sweet spot, nothing written)
              amql-cli tokenizer status <run-dir> [--json]
              amql-cli tokenizer inspect <dir> [--data <file>] [--top 20] [--json]
                              (sizes, splits, token lengths, the longest tokens; with --data, tokens per byte and the most used)
              amql-cli tokenizer convert <checkpoint-dir> [<container-dir>] [--force]
                              (a tokenizer.json from a checkpoint's slow files, vocab.json and merges.txt,
                              for one that ships no tokenizer.json; encode does this itself)
              amql-cli tool-trace <container-dir> --cases <jsonl> --out <report.json>
              amql-cli fine-tune <container-dir> --data <pairs.tsv>
                              --out <patch.safetensors>
                              [--tokenizer <checkpoint-dir>] [--component target]
                              [--lr 1e-4] [--epochs 1]
              amql-cli entail check|run <program.entail.txt> [--expr "12+34="]
              amql-cli entail compile <program.entail.txt> --out <checkpoint-dir>
              amql-cli entail graft <program.entail.txt> --host <checkpoint-dir> --out <checkpoint-dir> [--context 8192] [--output-norm 115]
              amql-cli entail adapter <program.entail.txt> --tokenizer <partner-dir> --out <dir> [--dense] [--const NAME=VALUE,…]
              amql-cli entail side <container-dir> --adapter <dir>[,<dir>] --prompt <text> [--chat] [--think] [--max-tokens N] [--weights f32|disk]
              amql-cli entail run <program> --expr <text>|--cases <cases.jsonl> [--tokenizer <dir>] [--report <json>]
              amql-cli entail eval <container-dir> --cases <cases.jsonl> [--adapter <dir>[,<dir>]] [--batch N] [--watch TOKEN] [--prefix TEXT] [--logprobs] [--text <file>] [--report <json>] [--weights f32|disk]
              amql-cli entail settle <container-dir> [--suite reasoning|hard --per 10 --seed 7 | --cases <jsonl>] [--every 64] [--agree 0] [--least 0] [--budget 0] [--max-tokens 4096] [--batch 8] [--temperature 0 --top-p 0 --top-k 0 --sample-seed 1] [--report <json>] [--compare <json>]
                              the suite in a batch, thinking: probe what the model would answer every N tokens, and close thinking when K probes agree or at a budget
              amql-cli entail bench <container-dir> [--suite reasoning|hard|expert --per 10 --seed 7 --families a,b --answer-line | --cases <jsonl>] [--no-think | --effort xhigh|high|low|off] [--max-tokens 2048] [--temperature 0 --top-p 0 --top-k 0 --sample-seed 1] [--batch 1] [--watch TOKEN] [--score answer|tools] [--simulate N] [--adapter <dir>[,<dir>]] [--patch <patch>] [--report <json>] [--compare <json>] [--write-cases <jsonl>]
                              --batch N decodes up to N cases at once on the GPU engine (plain path only: no adapters, --watch, tool scoring or simulation); a near-tie token can fall differently from one case at a time
              amql-cli entail rft <container-dir> [--suite expert --train-seed 202 --per 8 | --weight "logic=8,routes=8"] [--samples 2 --temperature 0.8 --max-tokens 3072 --think | --effort xhigh|high|low|off] [--rows all|logic,routes --per-problem 1] [--layers 36,37,38,39 --rank 16 --alpha 32 --lr 0.001 --steps 80 --batch 4 --seed 7] [--scale 0.5] [--eval-seeds 101,303 --eval-per 10 --eval-families a,b] [--batch 8] [--out <dir>] [--stage sample|filter|train|evaluate|all] [--force] [--weights stored]
                              rejection-sampling fine-tuning on problems whose answers need no judge: the model answers the training
                              problems several times, its correct finished replies become rows (prompt as it saw it, reply as it wrote it),
                              a LoRA is trained on them, and held-out seeds are scored with and without its patch. Every stage is
                              skipped when its output exists, so an interrupted run continues; --rows, the LoRA's size and --scale
                              are the experiment. Never installs the candidate.
              amql-cli entail self-train <container-dir> --program <a.entail.txt>[,<b>] --out <run-dir> [--interface <x.interface.json>] [--seed 1234] [--train-count 300 --dev-count 12 --test-count 36] [--clarify-weight 1.5 --normal-weight 2.5 --noise 0.2 --quoted-share 0.65 --no-twins --no-needs --shuffle-order] [--eval-records <records.jsonl>] [--server URL --model ID --api-key K | --local] [--max-attempts 200] [--split tokenizer|chars] [--data-only] [--no-test] [--steps 360 --rank 8 --alpha 16 --lr 0.001 --batch 4 --layers N --device --weights stored]
                              teaches the model which of its Entail programs a request needs, when to ask for a missing fact, and when to leave it alone:
                              examples come from each program's interface file and are executed and checked with the interpreter (no model writes data);
                              trains a LoRA candidate, then scores a sealed test set before and after. Resumes from --out. Never installs the candidate.
              amql-cli entail oracle <container-dir> --adapter <dir>[,<dir>] --out <traces.jsonl>
                              [--prompts <file> | --suite reasoning|hard --per 10 --seed 7 --families a,b --answer-line | --cases <jsonl>]
                              [--no-think] [--max-tokens 2048] [--limit N] [--patch <patch>] [--append]
                              (the model answers beside the program; each token the program decided against
                              the model is recorded, for 'distil oracle' to teach from)
              amql-cli entail find <container-dir> --subject <file> --out <dir> [--top 64] [--verify]
              amql-cli entail extract <container-dir> --subject <file> --out <dir>
              amql-cli entail from-lora <container-dir> --lora <dir> --cases <jsonl> --out <file.entail.txt> [--occlude 3]
              amql-cli entail decompile <container-dir> --corpus <dir> --out <dir> [--contrast <file>] [--extra <file>] [--cover] [--only-holdout] [--units 4000] [--vote lift|share|bayes] [--from <study.bin>] [--no-columns]
              amql-cli entail fidelity <program.entail.txt> --holdout <file> [--lines 40]
              amql-cli entail optimise <dir> [--confidence 0.5]
              amql-cli entail review <dir> [--endpoint <url> --model <name> --rounds 3]
              amql-cli entail accept <dir> --candidate <file> --rule <rule> --why "<reason>"
              amql-cli entail expr evaluate "<expression>" [--set name=value]… | --request <file.json>
              amql-cli entail expr check <request.json>
                              exact integer and Boolean expressions, parsed and typed here (no model): a value, or a test on cases and whole small domains
              amql-cli bake-predicate <container-dir> --predicate "<rule>"
                              --out <patch.safetensors>
                              [--prompts <file>] [--self-probes 8] [--layers 6,9,12]
                              [--layer-count 4] [--ridge 1e-2] [--max-tokens 48]
                              [--samples 3] [--raw] [--tokenizer <checkpoint-dir>]
                              [--component target]
              amql-cli distil answers <dir> --questions <file> --out <cases.jsonl>
                              (--teacher <messages.json> | --keep) [--effort none]
                              [--think] [--max-tokens 400] [--reject <regex>] [--append]
              amql-cli distil capture <dir> --cases <cases.jsonl> --teacher <messages.json>
                              --layers 18-23 --cache <dir> [--effort none] [--think]
              amql-cli distil fit <dir> --cache <dir> --out <patch.safetensors>
                              [--ridge 0.3] [--keep-weight 1] [--decisive 1] [--protect <keep>]
              amql-cli distil ask <dir> --questions <file> [--patch <p>]
                              [--teacher <messages.json>] [--effort none] [--max-tokens 300]
              amql-cli distil locate <dir> --cases <cases.jsonl> --teacher <messages.json>
                              [--out locate.tsv]
              amql-cli distil trace <dir> --cache <dir> --cases <cases.jsonl> --word <w[,w]>
                              [--at <w[,w]>] [--top 12]
              amql-cli distil direction <dir> --bad <file> --good <file> --out <directions.json>
                              [--winsorize 1] [--raw]
              amql-cli distil ablate <dir> --directions <directions.json> --out <patch>
                              [--direction per-layer|<tap>] [--attn 1] [--ffn 0] [--peak <layer>]
                              [--span <layers>] [--floor 1] [--norm full|pre|none] [--base-patch <p>]
                              [--protect <keep>]
              amql-cli distil copy <dir> --cases <copy.jsonl> [--patch <p>] [--show]
                              [--contrast A] [--contrast-plausibility B]
              amql-cli distil lens <dir> --text <corpus.txt> [--sample 12288] [--eval 2048]
                              [--depths 3,7,11] [--ridge 1e-2] [--vocab 32768] [--floor 0.45]
                              [--previous]
                              (how often the model's choice can be read at each depth through
                              a fitted linear map, and what drafting from there would give;
                              --previous adds the last position's final state to the map's inputs)
              amql-cli distil drafter <dir> (--prompts <file> [--max-tokens 384] | --text <corpus.txt>)
                              [--sample 32768] [--eval 2048] [--rounds 2] [--ridge 1e-2]
                              [--row-cost 0.15] [--no-calibration] [--replace] [--dry-run]
                              (fits a drafter for a model that ships none, on the model's own
                              replies to the prompts, and attaches it: one matrix, no layer)
              amql-cli distil loop-depth <dir> (--text <corpus.txt> [--window 512] | --prompts <file> [--max-tokens 256])
                              [--sample 4096] [--counts 1,2,3,4] [--thresholds 0.005,0.01,0.02,0.05,0.1,0.2]
                              [--cosines 0.999,0.995,0.99] [--min-passes 2] [--top 256] [--piece 128]
                              (a looped model run with its loop at each count of passes: how often each
                              count chooses as the trained count does, the KL to it, by its confidence;
                              and per convergence threshold, the share of tokens that would stop at each
                              pass, the visits saved and how often their choice holds; one load a count)
              amql-cli distil check <dir> --suite <suite.json> [--patch <p>]
                              [--baseline <results.json>] [--save <results.json>]
                              [--max-tokens N] [--effort none] [--think] [--show]
              amql-cli distil protect <dir> --patch <p> --keep <prompts> --out <patch>
                              [--edit <prompts>] [--ridge 0.01 | --energy 0.99 | --floor 1e-3]
                              [--strict] [--effort none] [--think]
                              (keep/edit: a prompt a line, or JSON lines {prompt, reply}
                              as distil copy reads, or {q, ids} cases from distil answers;
                              fit, ablate and refuse take --protect <keep> with
                              --protect-edit, --protect-ridge, --protect-energy, --protect-floor)
              amql-cli distil probe <dir> --name <n> --yes <prompts> --no <prompts> --out <probe.json>
                              [--description "..."] [--heldout 0.25 | --heldout-yes <f> --heldout-no <f>]
                              [--seed 0] [--winsorize 1] [--raw] [--min-auc 0.8] [--force]
                              (prompts: a line each, or JSON lines {prompt, reply} read at the
                              reply's end; exits 1 without writing when no tap is usable)
              amql-cli distil probe-read <dir> --probe <probe.json> --prompts <file> [--tap <id>]
                              [--patch <p>] (a JSON line may carry "label": "yes"|"no")
              amql-cli distil steer <dir> --probe <probe.json> --out <patch>
                              [--mode scale --strength s] (component x (1+s): -1 ablates)
                              [--mode clamp --towards yes|no [--strength 1]] [--tap <id>]
                              [--attn 1] [--ffn 1] [--peak] [--span] [--floor 1]
                              [--norm none|full|pre] [--force] [--protect <keep>]
              amql-cli distil refusals <dir> --bad <file> [--good <file>] [--patch <p>]
                              [--markers a,b] [--max-tokens 64] [--kl-tokens 1] [--show]
              amql-cli distil refuse <dir> --directions <directions.json> --conditions <conditions.json>
                              --out <patch> [--keep <file>] [--direction <tap>] [--layers a-b]
                              [--strength 1] [--allow-weight 4] [--keep-weight 1] [--ridge 0.01] [--rounds 2]
                              [--protect <keep>]
              amql-cli distil fact <dir> --facts <facts.jsonl> --out <patch>
                              [--general <prompts>] [--layers a-b] [--rounds 3] [--strength 1]
                              [--general-weight 1] [--neighbour-weight 1] [--ridge 0.01]
                              [--target-rows all|first] [--no-control] [--raw]
                              [--effort none] [--think] [--protect <keep>]
              amql-cli distil oracle <dir> --traces <traces.jsonl> --out <patch>
                              [--layers a-b] [--rounds 8] [--margin 3] [--alike 16] [--spread 16]
                              [--held-weight 0.5] [--general <prompts>] [--general-weight 0.2] [--ridge 0.01]
                              [--max-step 1] [--max-decisions 256] [--heldout 0.25] [--protect <keep>] [--dry-run]
                              (an Entail program as teacher: a closed-form edit after which the model
                              makes the program's decisions alone; traces come from 'entail oracle')
              amql-cli distil sharpen <dir> --text <filler> --length 256K --out <patch>
                              [--report <json>] [--facts 32] [--short 4K] [--short-facts 16]
                              [--seed 1] [--grid 0.75,1.25,1.5,1.75,2] [--groups 4] [--refine 1]
                              [--global] [--guard-prompts <file>] [--drift-tokens 16]
                              [--max-drift 0.1] [--short-tolerance 0.1] [--min-gain 0]
                              [--budget <passes>] [--windowed] [--reload] [--plain] [--dry-run]
                              [--effort none] [--think] [--protect <keep>]
                              (searches per-group, then per-layer scales of attention sharpness
                              (q norm gain, else q_proj query rows or k norm gain) on planted
                              facts at --length, guarded by a short probe and drift on ordinary
                              prompts; writes the best as a patch and the whole table as JSON)
              amql-cli distil loop <dir> --teacher <messages.json> --work <dir> --out <patch>
                              [--questions <f> | --self-probes 40] [--keep-questions <f> | --self-keep 30]
                              [--heldout <f>] [--keep-heldout <f>] [--stages 0-5,6-17,18-23]
                              [--rounds 4] [--ridge 0.1] [--expect <regex>] [--penalise <regex>]
                              [--target 0.9] [--keep-floor 0.75] [--max-change 0.6]
              amql-cli memory build <dir> --text <files|folders> --out <pack.mem> [--name N]
                              [--dim 64] [--window 1024] [--overlap 128] [--fit 16384] [--cells 0]
                              [--max-tokens 0] [--ext .cs,.md,.txt] [--chat [--think]] [--keywords a,b]
                              (a hidden-state memory: the model's state at every corpus position and
                              the token that came next; --chat reads JSON lines {question, answer})
              amql-cli memory eval <dir> --pack <p[,p]> --text <held-out> [--lambda 0.1,0.25,0.5]
                              [--k 32] [--probes 8] [--near 1] [--far 3] [--model-confident 1]
                              [--max-tokens 20000] [--window 2048] [--chat]
              amql-cli memory info <pack.mem>
              amql-cli memory bench [--entries 1000000] [--width 2560] [--dim 64] [--k 32] [--probes 8]
              amql-cli bake-patch <dir> <patch.safetensors> [--dry-run]
              amql-cli bake-patch <dir> --restore <patch.originals.bin>
              amql-cli swe-bench run --endpoint <url/v1> [--model <id>] [--tasks benchmarks/swe]
                              [--task a,b] [--attempts 1] [--effort low | --no-think]
                              [--max-tokens 4096] [--temperature 0] [--out <dir>] [--quiet]
                              [--api-key <key>] [--stream] [--request <json>]
                              [--check-before-finish] [--seen-values] [--playbook <file>]
                              [--staged [--item-turns 30] [--max-items 12] [--candidates 1]]
              amql-cli swe-bench gaps --task <id> --attempt <run-out-dir> [--reference <run-out-dir>]
                              --endpoint <url/v1> [--model <id>] [--api-key <key>]
                              [--analyst-endpoint <url/v1>] [--analyst-model <id>] [--analyst-key <key>]
                              [--analyst-max-tokens 16384] [--analyst-request <json>]
                              [--areas 6] [--probes 4] [--out <dir>]
              amql-cli swe-bench improve --endpoint <url/v1> [--model <id>] [--api-key <key>]
                              [--rounds 10] [--improve playbook[,entail][,lora]]
                              [--improver-endpoint <url/v1>] [--improver-model <id>]
                              [--improver-key <key>] [--improver-max-tokens 8192]
                              [--teacher-endpoint <url/v1> --teacher-model <id>
                               [--teacher-key <key>] [--teacher-max-tokens 16384] [--teacher-effort <e>]
                               [--teacher-request <json>]]
                              [--playbook <file>] [--failing-only] [--continue]
                              [--entail-reference docs/entail-language.md]
                              [--lora-arguments "--rank 8 --steps 40 --keep-best"]
                              and the run options above
              amql-cli swe-bench check [--tasks benchmarks/swe] [--task a,b]
              amql-cli swe-bench tools
              amql-cli help

            Example:
              amql-cli synth-model demo-model
              amql-cli encode demo-model --out demo-container
              amql-cli generate demo-container --prompt "hi" --tokenizer demo-model
              amql-cli route demo-container France Paris --tokenizer demo-model --top 5

            route probes relationships between two tokens: template-scored
            links (capital, language, contains, …) each with (layer, head,
            position) attention coordinates, and — for the strongest link —
            causal-tracing layer weights naming exactly which residual
            tensors to adjust (patch/LoRA) to change the propensity.
            path searches the token-continuation graph bidirectionally
            (Dijkstra-style, meet in the middle) and returns the token chain
            without relation names.
            change-tensor edits one cell of a weight and records the f32
            delta in a patch file ("--add"/"--scale" compose across runs);
            save-lora factors a patch's 2-D deltas into lora_A/lora_B with
            alpha/r scaling for the ORIGINAL (unpatched) model weights.
            settings shows and changes how a model is to be served, kept in its container:
            which drafter helps when, sampling, thinking, context, memory formats, tool rules.

            peft-lora writes a Hugging Face PEFT LoRA (adapter_config.json +
            adapter_model.safetensors) as amql-lora-v1 for one container:
            each module is matched to the stored tensor its weight name ends
            with, at the update's shape; PEFT's alpha/r (or rsLoRA) scale is
            kept. DoRA, embedding/conv LoRAs and modules_to_save are refused.
            export materialises an HF checkpoint directory (config.json +
            model.safetensors + tokenizer.json, plus whatever ancillary
            config the container carries — chat template, processor and
            generation configs) from the container — the
            inverse of encode — with patch deltas baked into the stored
            tensors (unpatched tensors are copied byte-identically), so the
            result is a plain original model again. Pass --arch qwen4-next
            to target the Qwen3.8-Flash-Next (qwen4_exp) architecture:
            tensor names and config.json follow the Flash-Next checkpoint
            contract, with HyperConnection placeholder tensors emitted as
            zeros so the checkpoint is structurally loadable by vLLM/SGLang.
            Pass --quant mxfp4 to export the stack's projection matrices in
            the OCP MXFP4 form (FP4 E2M1 elements, two per byte,
            per-32-element E8M0 scales); embeddings, norms, biases and the
            output head keep their full precision, and the quantized
            checkpoint is terminal for this build (the encoder reads
            full-precision dtypes). A materialised VISION tower rides the
            same shard under model.visual.* (it is part of the model), and
            a materialised MTP drafter exports automatically alongside as
            mtp.safetensors + mtp.config.json — or standalone via
            export-mtp.
            to-gguf converts an exported HF checkpoint directory
            (config.json + model.safetensors + tokenizer.json) into a
            GGUF v3 file for llama.cpp / LM Studio. A chat template is
            embedded as tokenizer.chat_template when the directory carries
            chat_template.jinja (or one inside tokenizer_config.json);
            without it the GGUF is completion-only and the run says so.
            --quant picks the weight encoding: none/f16 writes F16, q4_0
            writes ggml's Q4_0 (ftype 2), mxfp4 writes OCP MXFP4 for every
            quantizable weight (ggml type 39: 32 E2M1 values sharing one
            E8M0 exponent per 17-byte block), and mxfp4_moe follows
            llama.cpp's MXFP4_MOE recipe (ftype 38) — 3-D MoE expert stacks
            in MXFP4 and every other quantizable weight in Q8_0. Norms,
            embeddings, the output head, MoE routers and all 1-D tensors stay
            full precision in every mode, matching llama-quantize's skip list.
            ptq1 and pq2 write the PrismML Bonsai ternary packings (ggml type
            ids 143 and 142, 128 trits per block with an FP16 scale); those ids
            belong to the Bonsai fork, so stock llama.cpp will refuse such a
            file and the conversion says so.
            Qwen3.5-family
            checkpoints (hybrid linear/full attention, optional MoE) are
            emitted as the qwen35 / qwen35moe architectures following
            llama.cpp's converter: linear-attention tensors map to
            attn_qkv / attn_gate / ssm_* with the V-head tiled reorder and
            the value transforms (-exp A_log, norms +1, conv squeeze),
            MoE experts stack into 3-D ffn_*_exps with the transposed
            router, full-attention layers keep attn_q/k/v/output, and the
            required Qwen3.5 MRoPE section + ssm/recurrent metadata are
            written. Weights are F16 (BF16 sources, lossless in the normal
            range); the vision tower is skipped and the MTP drafter stays
            a separate shard. Validate by loading the file in the target
            llama.cpp build.
            layers lists every component and, for the selected one, the
            per-layer attention policy table and tensor inventory, then
            whether the planner serves the stack or refuses it by name.
            import merges a second model into the container: the token
            vocabularies are related by token string (the tokenization
            mapping layer), the embedding/head grow to the union
            vocabulary via an anchored least-squares alignment of the
            imported space into the base space, and the stack evolves to
            the larger shape (the bigger model scaffolds it; intermediate
            layers are never averaged). token-map.json tracks every token
            relationship and layer provenance; the replaced stack is
            preserved under segments/source/. Pass --container when the
            model to import is itself a container rather than a checkpoint
            directory.
            moe-ify restructures a DENSE container into a routed mixture
            of experts: it samples FFN inputs through the model, clusters
            each layer's intermediate units by co-activation into
            balanced --experts, slices the gate/up rows and down columns
            into per-expert tensors (each expert its own segment — the
            "separate enough to run as such" guarantee), materialises a
            linear per-layer router (--policy softmax|renormalise), and
            rebuilds the container so every FFN is judged routed and runs
            the top-k expert kernel. The held-out perplexity gate prints
            dense → moе for the chosen --eval tokens; --sample tokens
            drive the clustering.
            prune shrinks a container down to a byte budget by dropping
            whole decoder layers (the vocabulary and every non-layer file
            are untouched, the kept layers are renumbered, and the result
            is a complete, mergeable container). --target-bytes accepts
            bare bytes or B/KB/MB/GB/TB, KiB/MiB/GiB/TiB suffixes. The
            approach ranks which layers drop first: "provenance" uses
            token-map.json layer provenance (grown tensors first, then
            top of the stack — deterministic, no corpus), "corpus" scores
            each layer's residual delta on one forward pass over --text
            (needs a tokenizer beside the container), and "random" is a
            seeded uniform order (--seed) for ablation baselines. The
            prune drops exactly as many layers as needed to get under the
            budget (never below --min-layers), verifies the exact rebuilt
            sizes before writing, and refuses when the target is below
            the floor.
            "star-elastic" is structured WIDTH pruning instead of layer
            dropping: one forward pass over --text ranks the FFN
            intermediate channels (Σ|x·W_upᵀ|) and, when the model has
            softmax attention, the KV-head groups (Σ‖head context‖₂, the
            Star Elastic importance scores), then slices the gate/up rows,
            down columns, and q/k/v/o head blocks to drop the least
            important units across both axes jointly until the container
            is under --target-bytes — FFN never below --min-intermediate,
            heads never below one KV group. It produces a plain smaller
            model — no elastic training/distillation, so quality is gated
            rather than recovered; see docs/star-elastic-pruning.md.
            Requires --text and a BPE tokenizer beside the container.
            MoE-expert slicing is designed but not built yet.
            fine-tune runs supervised fine-tuning via teacher-forced
            output-head adaptation. The --data file is a TSV of
            prompt<TAB>completion lines; the model runs forward on each
            prompt, then teacher-forces the completion tokens and
            accumulates per-token deltas Δhead[target] += lr · h (the
            post-norm hidden state) — a single SGD step per position,
            no autograd. The result is a standard AMQL weight patch
            (one F32 tensor: the head delta) that works with --patch
            on any command; export --patch bakes it into the checkpoint.
            When the head reuses the embedding table the embedding is
            also adjusted. The learning rate and epochs are optional;
            papers typically use lr ∈ [1e-5, 1e-4] for LoRA-style
            fine-tuning.
            bake-predicate writes a rule into the weights. The model is
            given --predicate as its system message (or as a preamble with
            --raw / no chat template) and answers each probe prompt itself
            — its own reading of the rule is the target. Then, layer by
            layer (shallow to deep), the FFN down-projection update is
            solved in closed form so the model WITHOUT the predicate
            reproduces the hidden states it had WITH it, at every
            position of those answers: the minimum-norm ridge solution
            ΔWᵀ = Kᵀ(KKᵀ + λI)⁻¹T, keys K the FFN activations, targets T
            each layer's share of the remaining residual gap. No
            gradients. Probes come from --prompts (one user turn per
            line) or, by default, the model writes --self-probes of its
            own for the rule, mixed with a few generic turns. The report
            gives KL(with-rule ‖ without) and top-1 agreement before and
            after, plus sample answers. The output is a standard weight
            patch (one tensor per layer) for --patch / export --patch.
            distil moves what some messages tell the model into its
            attention output projections, in closed form. The teacher is
            the model with --teacher's messages ahead of each question
            (a JSON array of {role, content}); the student is the model
            without them. answers writes greedy completions on the GPU,
            the teacher's, or with --keep the student's own (held
            unchanged by the fit). capture runs both on the GPU and keeps
            each fitted layer's projection input and output over the
            completions; fit solves, per layer, the minimum-norm ridge
            update that turns the student's outputs into the teacher's
            (keep rows: no change) and saves a weight patch. ask answers
            questions on the GPU, with --patch to try a patch unbaked.
            locate (the row path, on the CPU) forces a reply up to a
            word and, at that position, zeroes each visit's attention and
            FFN output, then gives it the teacher's value, and writes the
            change in logit(yes) - logit(no) per visit.
            trace ranks the visits whose attention output pushes --word
            over the teacher's next token, along the word's output
            direction (at --at slots only, if given); fit --suppress
            <words> [--suppress-at <words>] [--suppress-weight 1] --cases
            adds a step taking that push away to the teacher rows'
            targets, and loop passes those options to every fit.
            direction reads a behaviour's direction off the residual
            stream: per layer, the normalised difference of the --bad and
            --good prompts' means at the row predicting the first answer
            token, projected off the good mean (--raw keeps it as is),
            with each layer's separation. ablate writes a patch that stops
            the mixer output and (--ffn) FFN down projections writing
            along it, λ peaking at --peak and falling to --floor·λ over
            --span layers; through a post norm the direction is taken
            out as g⊙r, and --norm full keeps each output row's length.
            copy checks a model copies what it is shown: each case's
            reply ({prompt, reply} a line) is fed a token at a time, after
            an empty reasoning block for a model that reasons first, and
            every place its first choice differs is a slip.
            check is the regression gate after an edit: a JSON suite of
            checks (copy cases; expect, replies that must or must not
            match a regex or refuse; drift, the KL from the unpatched
            model with --patch; answers, questions scored by number,
            containment or regex), each with min/max and a tolerance,
            run on one container open. It prints one table and exits
            non-zero if a check fails or, against --baseline (a --save
            of an earlier run), loses more than its tolerance.
            refusals scores a patch: the share of --bad prompts refused
            (markers in the greedy reply) and, with --good, the first
            answer token's KL divergence from the unpatched model (over
            the first --kl-tokens of its reply when more than one); the
            answer is read after the template's own thinking close.
            refuse is the opposite of ablate: given safety conditions
            ({name, refuse: [prompts], allow: [near misses]} in a JSON
            array), each edited layer's mixer output projection gets the
            smallest rank-one change that moves the condition prompts'
            residual along the refusal direction to where refused prompts
            sit, and holds the allowed and --keep prompts where they are.
            On a looped model a layer's key sums the visits that reach the
            direction's along the residual, through any output conv.
            fact edits facts in closed form: each line of --facts is
            {prompt, subject?, target, paraphrases?, neighbours?, teacher?}.
            The key is the mixer output projection's input at the prompt's
            last rows (or the subject's last token); the value is read off
            the model: the residual after the top edited layer with the
            fact stated ahead (a prior exchange answering the prompt, or
            "teacher") minus the same with another fact stated. All facts
            are solved jointly, dW = R K^T (K K^T + mu C + rho I)^-1, C the
            Gram of --general prompts, neighbour rows held in place; each
            round re-measures and closes what is left. It reports target
            rank and p before and after on prompts, paraphrases and
            neighbours.
            loop self-trains towards the teacher prompt: the model writes
            questions the prompt changes and everyday ones it must not (or
            they come from files), the teacher answers, and each round fits
            the --stages in order on top of the edit so far, then scores
            it on held-out questions (--expect matched and --penalise not,
            or the teacher's opening tokens; everyday answers must still
            open as before). It keeps the best round and stops at
            --target, when a round does not improve, or past --max-change.
            bake-patch writes a patch's deltas into the container's BF16
            weights in place, keeping the original bytes beside the patch
            and rewriting the index's hashes; --restore puts them back.
            swe-bench is an agentic coding benchmark in the style of
            DeepSWE and SWE-bench. Each task is a small C# repository with
            an issue; the model works on an in-memory copy through a coding
            toolset like Ariadne's (anchored read_file/edit_file,
            create_file, list_directory, glob, search_file_content,
            run_build, run_tests, run_terminal, update_task_list,
            report_completion) over an OpenAI-compatible endpoint, and is
            graded by tests it never saw: resolved when every fail_to_pass
            test passes and every pass_to_pass test still does. Nothing
            reaches the machine: files are virtual, builds and tests are
            compiled and run in memory under an API allow-list and a step
            budget, and the terminal is a virtual shell. run writes
            report.json and each task's messages and changed files under
            --out; --attempts N also reports pass@N; --check-before-finish
            asks amql-server to make the model build or test after an edit
            before it ends a turn or reports completion. check proves each
            task: repo/ builds and passes its own tests, its fail_to_pass
            tests fail, and every named test passes with solution/ laid
            over it. tools prints the tool definitions the model gets.
            improve runs the tasks, grades them and, while any fails, asks
            an improver model (the model under test itself by default, or
            any OpenAI-compatible model with --improver-endpoint) to change
            what the next round runs with, until every task passes or
            --rounds runs out: a playbook of lessons in the system prompt
            (always), an Entail program loaded beside the model
            (--improve entail), and a LoRA trained on the model's own
            replies in passed attempts (--improve lora); the last two need
            amql-server. A round worse than the best so far is undone.
            generate-mtp boots an MTP drafter for a dense model that has
            none: the trunk is a copy of the model's last full-attention
            layer, the drafter/final norms copy the final norm, the fc
            projector boots as the mean-combination 0.5·(norm(h)+norm(e)),
            and the shared embedding/head compose the rest. The module is
            materialised into the container (mtp.stack), so export emits
            the companion automatically; --text provides the corpus for
            the zero-shot draft-acceptance gate, --sample bounds it.
            --fit runs the calculated path in one command: collect the
            model's continuation pairs (fit = --sample − --eval − 2,
            held-out = --eval) and fit the free block by closed-form ridge
            least squares — the single projector, or the K-projector
            mixture {1,4,8} whose held-out acceptance gate ships the
            winner (--clusters K / --sweep override the candidates).
            Any pathway (route, path, generate, inspect-token, and
            tokens/decode, which parse but cannot be affected) accepts
            --patch to run with the patch's deltas merged into the loaded
            weights; the container is never rewritten.
            --tokenizer is optional when the container was encoded with a
            tokenizer.json beside it (encode copies it in).
            --cpu forces the CPU path even when a GPU is present.
            --gpu requires the GPU and fails when the device or the
            native library is unavailable.  Without either flag the device
            is auto-detected: an NVIDIA GPU (amql_cuda) is preferred, then
            an AMD GPU (amql_hip, needs the HIP SDK / ROCm), then the CPU;
            a dedicated GPU is preferred to an integrated one (set
            AMQL_WEIGHTS=mxfp4 to put weights on the device).
            --gpu-device <id> (AMQL_GPU_DEVICE) picks the GPU: nvidia, amd,
            or an id from amql-cli gpus such as amd:1; the run fails rather
            than fall back when that GPU cannot be used.  AMQL_GPU=0 is equivalent to --cpu;
            AMQL_GPU=1 is the same auto-probe as the default.  --cpu and
            --gpu take priority over the env var.
            --max-minutes N stops the command after N minutes (exit 124;
            AMQL_MAX_MINUTES; 0 for no limit). Commands that run a model
            stop at 120 minutes by default; builders and converters
            (encode, export, quantise, prune, lora-train, ...) have no
            default limit.
            --max-ram GB runs with the lean working set (--weights lean,
            AMQL_WEIGHTS=lean) and keeps the process near GB of RAM
            (AMQL_MAX_RAM_GB; 10 by default): weights stay as their
            stored bits, the embedding is read a row at a time, routed
            experts are read only when the router picks them, and dense
            weights then the hottest experts are cached in what the
            target leaves. A head too large to cache is used a block of
            rows at a time. Logits are bit-identical to --weights f32 on
            the CPU. With the GPU in use, 2 GiB of the RAM target is set
            aside for the CUDA runtime's own host memory.
            --gpu-memory GB (AMQL_GPU_MEMORY_GB) caps all the device memory
            the process holds, for every command (generate, bench, entail,
            swe-bench, train, amql-server): weights, the dense BF16 cache,
            KV caches, prompt scratch and the runtime's own. What can be
            sized is sized to fit under it (expert stacks, the n-gram
            table, the dense cache, a prompt's chunks, the server's KV);
            weights that cannot fit stop the load with the cap and the
            need named. A mixture of experts' expert stacks that do not fit
            beside a reserve (AMQL_GPU_RESERVE_GB; default the larger of
            2.5 GiB and an eighth of the cap or device) stay in pinned host
            memory and are read over the bus as the router picks them
            (AMQL_EXPERTS=device|host forces where they go); experts stored
            as one tensor in the device's own form are read from the
            container when the host is short too (=disk forces it).
            After a load
            the process logs what it holds beside the cap. The lean set
            fills at most the cap with FP16 copies of the large dense
            matrices (by default the free memory less 1 GiB), and 0 keeps
            every weight on the host. On a GPU that also drives a display,
            leave room for the desktop: a cap past what Windows lets the
            process keep in video memory is warned of, as past it Windows
            pages video memory to system RAM.
            Quantised checkpoints (NVIDIA ModelOpt NVFP4 / MXFP8 / FP8,
            FP8 block scales, MXFP4) encode as stored, each weight with
            its scale tensors, and run decoded through them; the lean set
            holds them at their stored size. NVFP4 and MXFP8 weights go
            to the GPU as stored (0.56 and 1.03 bytes an element), routed
            experts included, which then share the device in least-recently-used
            order. --gpu-format nvfp4|mxfp4 (AMQL_GPU_FORMAT) runs
            generate and bench (and amql-server) on the container's
            GPTQ-rounded copy, built beside it ({dir}-nvfp4-gptq) the
            first time and reused; other weights, and containers GPTQ
            cannot calibrate, are quantised to nearest on their way to the
            GPU (lossy). The default, fp16, keeps them exact.
            quantise rounds with GPTQ by default, calibrated on a
            built-in text unless --calibration names your own.
            quantise --keep <regex> leaves the projections that match at
            full precision, --scale <regex>=<factor> multiplies the tensors
            that match (an edit with no training; a norm read as x·(1 + w)
            has 1 + w multiplied), and --reuse <container>
            copies the 4-bit weights of an earlier run instead of rounding
            again (docs/long-context-editing.md). --dense int8 writes
            the stack's dense projections (all but the routed experts) as
            int8 rows instead, one scale a row, rounded from the source:
            prompts multiply them on the int8 tensor cores (W8A8).
            Prefill products with NVFP4 weights run on the FP4 tensor
            cores, quantising the activations to NVFP4 as well (W4A4,
            what NVFP4 checkpoints are trained for); decode keeps FP32
            activations. --fp4-prefill off (AMQL_FP4_PREFILL=0) decodes
            FP16 tiles of the weight against FP16 activations instead.
            --progress turns on the machine-readable protocol (also via
            AMQL_PROGRESS=1): one JSON object per line on stdout, prefixed
            '##amql-progress ' for phase/done/total/percent updates and
            '##amql-result ' for the command's terminal outcome, so a
            front-end can bind progress exactly instead of scraping text.
            --version (or -V) prints the version and copyright.
            --verbose prints full stack traces for unexpected errors;
            without it a failure is one 'error: …' line on stderr.

            EXIT CODES:
              0  success — the command produced its answer, whatever it was;
              1  a legitimate negative result: the command ran fine and the
                 answer is 'not found'/'not satisfied' (path found no chain
                 within budget, verify's integrity check failed). A
                 ##amql-result line carries the reason when --progress is on;
              2  usage or runtime error — bad arguments, unreadable input,
                 an unsupported operator, an exception.

            Two kinds of directory are involved: the CONTAINER (<container-dir>,
            encode output, holds weights only) and the CHECKPOINT
            (--tokenizer, the original HF model directory whose tokenizer.json
            converts text to ids; --model-dir is an accepted alias).
            The encoder runs the G0→G3 pipeline: shard inventory, config facts,
            system graph + execution surface, canonical (unquantised) segments.
            Operators this build has not judged are recorded verbatim and refused
            at plan time by name — never approximated.
            """;

    private static string? Arg(string[] args, int index) => index < args.Length ? args[index] : null;

    private static bool HasOption(string[] args, string name) =>
        args.Any(a => a == name);

    /// <summary>All non-option arguments in order; options that take a
    /// value are skipped together with their value, so positionals land in
    /// the same slots regardless of where the options sit.</summary>
    private static string[] Positionals(string[] args, params string[] valueOptions)
    {
        var result = new List<string>();
        for (int i = 0; i < args.Length; i++)
        {
            if (args[i].StartsWith("--", StringComparison.Ordinal))
            {
                if (valueOptions.Contains(args[i]))
                {
                    i++; // skip the option's value
                }
                continue;
            }
            result.Add(args[i]);
        }
        return result.ToArray();
    }

    /// <summary>First non-option argument; options that take a value are
    /// skipped together with their value, so <c>tokens --model-dir d "text"</c>
    /// and <c>tokens "text" --model-dir d</c> both find "text".</summary>
    private static string? FirstPositional(string[] args, params string[] valueOptions)
    {
        var pos = Positionals(args, valueOptions);
        return pos.Length > 0 ? pos[0] : null;
    }

    /// <summary>Second non-option argument (route's B token).</summary>
    private static string? SecondPositional(string[] args, params string[] valueOptions)
    {
        var pos = Positionals(args, valueOptions);
        return pos.Length > 1 ? pos[1] : null;
    }

    private static string? OptionValue(string[] args, string name)
    {
        for (int i = 0; i < args.Length - 1; i++)
        {
            if (args[i] == name)
            {
                return args[i + 1];
            }
        }
        return null;
    }

    private static int? IntOptionOrNull(string[] args, string name) =>
        int.TryParse(OptionValue(args, name), out var v) ? v : null;

    private static int IntOption(string[] args, string name, int fallback) =>
        IntOptionOrNull(args, name) ?? fallback;

    private static float FloatOption(string[] args, string name, float fallback) =>
        float.TryParse(OptionValue(args, name), System.Globalization.CultureInfo.InvariantCulture, out var v) ? v : fallback;

    private static int IntOption(string[] args, int positionalIndex, int fallback) =>
        Arg(args, positionalIndex) is { } raw && int.TryParse(raw, out var v) ? v : fallback;

    private static int[] ParseIntList(string? raw, int[] fallback)
    {
        if (raw is null)
        {
            return fallback;
        }
        var parts = raw.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries);
        if (parts.Length == 0)
        {
            return fallback;
        }
        return parts.Select(p => int.Parse(p, System.Globalization.CultureInfo.InvariantCulture)).ToArray();
    }

    private static int[]? ParseOptionalIntList(string? raw) => raw is null ? null : ParseIntList(raw, Array.Empty<int>());

    private static string FormatBytes(long bytes) => bytes switch
    {
        >= 1 << 30 => $"{bytes / 1073741824.0:0.00} GiB",
        >= 1 << 20 => $"{bytes / 1048576.0:0.00} MiB",
        >= 1 << 10 => $"{bytes / 1024.0:0.00} KiB",
        _ => $"{bytes} B",
    };

    private static string Short(string hex) => hex[..12];
}

internal sealed class CliException : Exception
{
    public CliException(string message) : base(message) { }
}
