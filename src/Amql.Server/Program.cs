using Amql.Server;

// amql-server --model [id=]<container-dir> [--model …] [--urls http://127.0.0.1:8000]
//             [--api-key KEY | AMQL_API_KEY] [--max-tokens N] [--no-warm]
//             [--adapter [id=]<dir>[,<dir>…]] [--think] [--thinking-budget N] [--temperature T] [--top-p P] [--top-k K]
//             [--config <models.json>] [--gpu-format nvfp4|mxfp4|fp16]
using System.Globalization;
using System.Text.Json;

// amql-server drafter-replies <container> [amql-cli drafter replies options]: a block drafter's data made with the
// container's inference pipeline as this server runs it, in this process and with no port opened
// (ServedReplyMaker); the job, resume and file are amql-cli's (drafter replies).
if (args is ["drafter-replies", ..])
{
    Amql.Cli.ReplyMaking.Open = ServedReplyMaker.Open;
    return Amql.Cli.ReplyMaking.Run(["drafter", "replies", .. args[1..]]);
}

// ── provisioning (docs/provisioning.md): before anything else, bring the manifest's models down and serve them ──
// --provision URL|DIR (AMQL_PROVISION_URL), --provision-key KEY (AMQL_PROVISION_KEY), --provision-dir DIR
// (AMQL_PROVISION_DIR; default: the model store, else ./provisioned). The manifest's server flags come first, so
// the command line's own win; its models are added as a --config file.
string[] startArgs = args;
string? provisionFrom = Environment.GetEnvironmentVariable("AMQL_PROVISION_URL") is { Length: > 0 } pu ? pu : null;
string? provisionKey = Environment.GetEnvironmentVariable("AMQL_PROVISION_KEY") is { Length: > 0 } pk ? pk : null;
string? provisionDir = Environment.GetEnvironmentVariable("AMQL_PROVISION_DIR") is { Length: > 0 } pd ? pd : null;
// Models the manifest lists but marks not wanted: listed at start, not loaded (the state file's word wins).
var provisionedNotWanted = new HashSet<string>(StringComparer.Ordinal);
string? provisionServe = Environment.GetEnvironmentVariable("AMQL_PROVISION_SERVE") is { Length: > 0 } ps ? ps : null;
{
    var rest = new List<string>();
    for (int i = 0; i < args.Length; i++)
    {
        bool hasValue = i + 1 < args.Length;
        switch (args[i])
        {
            case "--provision" when hasValue: provisionFrom = args[++i]; break;
            case "--provision-key" when hasValue: provisionKey = args[++i]; break;
            case "--provision-dir" when hasValue: provisionDir = args[++i]; break;
            case "--provision-serve" when hasValue: provisionServe = Path.GetFullPath(args[++i]); break;
            default: rest.Add(args[i]); break;
        }
    }
    if (provisionFrom is not null)
    {
        int store = rest.IndexOf("--model-store");
        provisionDir ??= store >= 0 && store + 1 < rest.Count ? rest[store + 1]
            : Environment.GetEnvironmentVariable("AMQL_MODEL_STORE") is { Length: > 0 } s ? s : "provisioned";
        try
        {
            var got = await Provisioning.ProvisionAsync(provisionFrom, provisionKey, provisionDir,
                line => Console.Error.WriteLine($"{DateTime.Now:HH:mm:ss.fff} {line}"));
            Console.Error.WriteLine($"{DateTime.Now:HH:mm:ss.fff} provision: {got.Models} models, flags: {string.Join(' ', got.ServerArgs)}");
            rest = [.. got.ServerArgs, "--config", got.ConfigFile, .. rest];
            provisionedNotWanted.UnionWith(got.NotWanted);
        }
        catch (Exception e) when (e is HttpRequestException or IOException or InvalidDataException or JsonException or
                                       UnauthorizedAccessException or FormatException or InvalidOperationException)
        {
            Console.Error.WriteLine($"provision: {e.Message}");
            return 2;
        }
    }
    args = rest.ToArray();
}

var containers = new List<ConfiguredModel>();
string? clusterListen = null;
string? clusterName = null;
string? statePath = null;
string? voiceStore = null;
string? modelStore = Environment.GetEnvironmentVariable("AMQL_MODEL_STORE") is { Length: > 0 } envStore ? Path.GetFullPath(envStore) : null;
string? trainRuns = null;
string? judgeHosts = null;
// Training runs are on by default (in the model store when --train-runs is not given); --no-train turns them off.
bool trainEnabled = true;
bool selfTrainAuto = false, selfTrainLoad = false;
int selfTrainEvery = 600;
// AMQL Studio in a browser at /studio/, and the other servers whose page may call this one.
bool studio = true;
IReadOnlyList<string> studioOrigins = [];
// The other servers adapter changes are repeated on (--peers, AMQL_PEERS, "peers" in --config); off by default.
IReadOnlyList<string> peers = [];
try
{
    peers = AdapterPeers.ParseList(Environment.GetEnvironmentVariable("AMQL_PEERS"));
}
catch (ArgumentException e)
{
    Console.Error.WriteLine($"AMQL_PEERS: {e.Message}");
    return 2;
}
bool peersGiven = peers.Count > 0;
// Where the start list came from, as GET /amql/peers reports it (a list saved through PUT /amql/peers wins over it).
string peersSource = peersGiven ? "env" : "none";
long? clusterCapacity = null;
string? clusterKey = Environment.GetEnvironmentVariable("AMQL_CLUSTER_KEY");
string? maxContext = null, ropeExtend = null;
int thinkingBudget = 0;
var dynamicAdapters = new DynamicAdapterSettings();
int voteAnswers = 0;
float voteTemperature = VoteSettings.DefaultTemperature;
var adapterSpecs = new List<(string? Id, string[] Dirs)>();
string? imageSpec = null;
string urls = "http://127.0.0.1:8000";
// A 4-bit format serves each container's GPTQ copy (Fp4Cache), not weights rounded to nearest as they load.
string? gpuFormat = Environment.GetEnvironmentVariable("AMQL_GPU_FORMAT")?.Trim().ToLowerInvariant() switch
{
    "nvfp4" or "fp4" => "nvfp4",
    "mxfp4" => "mxfp4",
    _ => null,
};
string? apiKey = Environment.GetEnvironmentVariable("AMQL_API_KEY");
int? maxTokens = null;
bool warm = true, think = false;
float? temperature = null, topP = null;
int? topK = null;
var ngramPacks = new Dictionary<string, Amql.Inference.NGram.NGramPack>();
var ngram = new Amql.Inference.NGram.NGramPrior(Array.Empty<Amql.Inference.NGram.NGramPack>());
var memory = new ServerMemory();
double Num(string s) => double.Parse(s, CultureInfo.InvariantCulture);
// --contrast and its settings, into the server's contrast defaults; the error, if the value is not one.
string? ContrastOption(string name, string value)
{
    var d = ContrastPrompt.Defaults;
    float Fraction(float max) => float.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out float f) && f >= 0 && f <= max
        ? f : throw new ArgumentException($"{name} needs a number from 0 to {max}");
    try
    {
        ContrastPrompt.Defaults = name switch
        {
            "--contrast" => d with { Alpha = Fraction(10) },
            "--contrast-messages" => d with { Messages = ContrastPrompt.SelectorList(value) is { Count: > 0 } list ? list : throw new ArgumentException("--contrast-messages needs roles or message indices") },
            "--contrast-mode" => d with { Mode = value is "blank" or "drop" ? value : throw new ArgumentException("--contrast-mode needs blank or drop") },
            "--contrast-plausibility" => d with { Plausibility = Fraction(1) },
            _ => d with { InThinking = true },
        };
        return null;
    }
    catch (ArgumentException e)
    {
        return e.Message;
    }
}
// --cpu before any other flag: some (--kv-format, …) look at the GPU as they are read, and --cpu must come first.
if (args.Contains("--cpu"))
{
    Amql.Inference.CudaShim.ForceDisable();
}
for (int i = 0; i < args.Length; i++)
{
    string Next() => i + 1 < args.Length ? args[++i] : throw new ArgumentException($"{args[i]} needs a value");
    switch (args[i])
    {
        case "--image-model":
            if (imageSpec != null) throw new ArgumentException("Only one image model can be loaded.");
            imageSpec = Next();
            break;
        case "--model":
        {
            string spec = Next();
            int eq = spec.IndexOf('=');
            string path = eq > 0 ? spec[(eq + 1)..] : spec;
            string id = eq > 0 ? spec[..eq] : Path.GetFileName(Path.GetFullPath(path).TrimEnd('/', '\\'));
            containers.Add(new ConfiguredModel(id, path, null, new ModelDefaults()));
            break;
        }
        case "--cluster-listen": clusterListen = Next(); break;
        case "--cluster-name": clusterName = Next(); break;
        case "--state": statePath = Next(); break;
        case "--model-store": modelStore = Path.GetFullPath(Next()); break;
        case "--voice-store": voiceStore = Path.GetFullPath(Next()); break;
        case "--train-runs": trainRuns = Path.GetFullPath(Next()); break;
        case "--judge-hosts": judgeHosts = Next(); break;
        case "--no-train": trainEnabled = false; break;
        case "--self-train":
            (selfTrainAuto, selfTrainLoad) = Next() switch
            {
                "auto" => (true, false),
                "load" => (true, true),
                "off" => (false, false),
                var other => throw new ArgumentException($"--self-train is auto, load or off, not '{other}'"),
            };
            break;
        case "--self-train-every": selfTrainEvery = int.Parse(Next(), System.Globalization.CultureInfo.InvariantCulture); break;
        case "--no-studio": studio = false; break;
        case "--studio-origins":
            try
            {
                studioOrigins = StudioRoutes.ParseOrigins(Next());
            }
            catch (ArgumentException e)
            {
                Console.Error.WriteLine($"--studio-origins: {e.Message}");
                return 2;
            }
            break;
        case "--peers":
            try
            {
                peers = AdapterPeers.ParseList(Next());
                peersGiven = true;
                peersSource = "flag";
            }
            catch (ArgumentException e)
            {
                Console.Error.WriteLine($"--peers: {e.Message}");
                return 2;
            }
            break;
        case "--cluster-key": clusterKey = Next(); break;
        case "--cluster-capacity":
            if (!double.TryParse(Next(), NumberStyles.Float, CultureInfo.InvariantCulture, out double capacityGb) || capacityGb <= 0)
            {
                Console.Error.WriteLine("--cluster-capacity needs a size in GiB, e.g. --cluster-capacity 12");
                return 2;
            }
            clusterCapacity = (long)(capacityGb * (1L << 30));
            break;
        case "--config":
        {
            try
            {
                var file = Next();
                containers.AddRange(ServerConfig.Read(file, out var configPeers));
                if (!peersGiven && configPeers.Count > 0)
                {
                    peers = peers.Concat(configPeers).Distinct(StringComparer.OrdinalIgnoreCase).ToList();
                    peersSource = "config";
                }
            }
            catch (Exception e) when (e is JsonException or InvalidDataException or IOException)
            {
                Console.Error.WriteLine($"--config: {e.Message}");
                return 2;
            }
            break;
        }
        case "--gpu-format":
        {
            string f = Next().ToLowerInvariant();
            if (f is not ("nvfp4" or "mxfp4" or "fp16"))
            {
                Console.Error.WriteLine("--gpu-format needs nvfp4, mxfp4 or fp16");
                return 2;
            }
            gpuFormat = f;
            break;
        }
        case "--max-ram" or "--gpu-memory":
        {
            // As amql-cli: GiB targets for the lean working set; a RAM ceiling selects it
            // unless a weight mode was chosen explicitly.
            string flag = args[i];
            if (!double.TryParse(Next(), NumberStyles.Float, CultureInfo.InvariantCulture, out double gb) || gb < 0 ||
                (flag == "--max-ram" && gb == 0))
            {
                Console.Error.WriteLine($"{flag} needs a size in GiB, e.g. {flag} 10");
                return 2;
            }
            if (flag == "--max-ram")
            {
                Amql.Inference.ComputeBudget.LeanRamBytes = (long)(gb * (1L << 30));
                if (Environment.GetEnvironmentVariable("AMQL_WEIGHTS") is null)
                {
                    Environment.SetEnvironmentVariable("AMQL_WEIGHTS", "lean");
                }
            }
            else
            {
                Amql.Inference.ComputeBudget.GpuMemoryBytes = (long)(gb * (1L << 30));
            }
            break;
        }
        case "--cpu":
            break;   // taken before the loop
        case "--micro-checkpoint":
        {
            if (!double.TryParse(Next(), NumberStyles.Float, CultureInfo.InvariantCulture, out double sec) || sec < 0)
            {
                Console.Error.WriteLine("--micro-checkpoint needs seconds (0: only at snapshots, unloads, backups and the end)");
                return 2;
            }
            ModelRegistry.MicroCheckpointInterval = TimeSpan.FromSeconds(sec);
            break;
        }
        case "--gpu-device":
            // nvidia, amd, or an id from amql-cli gpus (amd:1); fails the start rather than fall back
            Amql.Inference.GpuRuntime.Requested = Next();
            break;
        case "--urls": urls = Next(); break;
        case "--api-key": apiKey = Next(); break;
        case "--max-tokens": maxTokens = int.Parse(Next()); break;
        case "--no-warm": warm = false; break;
        case "--no-batch": TextGenerator.BatchingEnabled = false; break;
        case "--no-prefix-reuse": BatchScheduler.PrefixReuse = false; break;
        case "--no-kv-share": BatchScheduler.ShareKept = false; break;
        case "--copy-draft" or "--draft-branches":
        {
            string flag = args[i];
            int most = flag == "--copy-draft" ? Amql.Inference.CopyDraftIndex.LongestMatch : Amql.Inference.DraftBranches.HardCap;
            if (!int.TryParse(Next(), NumberStyles.Integer, CultureInfo.InvariantCulture, out int v) || v < (flag == "--copy-draft" ? 0 : 1) || v > most)
            {
                Console.Error.WriteLine(flag == "--copy-draft" ? $"--copy-draft needs 0 (off) to {most} tokens" : $"--draft-branches needs 1 to {most}");
                return 2;
            }
            if (flag == "--copy-draft")
            {
                BatchScheduler.CopyDraftKey = v;
            }
            else
            {
                BatchScheduler.DraftBranchCount = v;
            }
            break;
        }
        case "--kv-idle" or "--kv-expire" or "--kv-gpu-budget" or "--kv-gpu-reserve" or "--kv-gpu-min" or "--memory-limit" or "--kv-disk-budget":
        {
            string flag = args[i];
            if (!double.TryParse(Next(), NumberStyles.Float, CultureInfo.InvariantCulture, out double v) || v < 0 || (flag == "--memory-limit" && v is 0 or > 100))
            {
                Console.Error.WriteLine($"{flag} needs a number ({(flag == "--memory-limit" ? "percent, up to 100" : flag.Contains("-idle") || flag.Contains("-expire") ? "seconds, 0 for never" : "GiB")})");
                return 2;
            }
            KvPaging.Defaults = flag switch
            {
                "--kv-idle" => KvPaging.Defaults with { IdleSeconds = v },
                "--kv-expire" => KvPaging.Defaults with { ExpireSeconds = v },
                "--kv-gpu-budget" => KvPaging.Defaults with { GpuBudgetBytes = (long)(v * (1L << 30)) },
                "--kv-gpu-reserve" => KvPaging.Defaults with { GpuReserveBytes = (long)(v * (1L << 30)) },
                "--kv-gpu-min" => KvPaging.Defaults with { GpuMinimumBytes = (long)(v * (1L << 30)) },
                "--memory-limit" => KvPaging.Defaults with { MemoryLimit = v / 100 },
                _ => KvPaging.Defaults with { DiskBudgetBytes = (long)(v * (1L << 30)) },
            };
            break;
        }
        case "--kv-disk": KvPaging.DiskEnabled = true; break;
        case "--kv-restart": KvPaging.RestartEnabled = true; break;
        case "--no-kv-peers": KvPeers.Enabled = false; break;
        case "--kv-exact-format":
        {
            string v = Next().ToLowerInvariant();
            if (v is not ("f32" or "f16" or "fp16"))
            {
                Console.Error.WriteLine("--kv-exact-format needs f32 or f16");
                return 2;
            }
            KvPaging.Defaults = KvPaging.Defaults with { ExactF16 = v != "f32" };
            break;
        }
        case "--kv-exact-prefix":
        {
            string v = Next().ToLowerInvariant();
            int n = 0;
            if (v != "auto" && (!int.TryParse(v, out n) || n < 0))
            {
                Console.Error.WriteLine("--kv-exact-prefix needs auto, 0 or a token count");
                return 2;
            }
            KvPaging.Defaults = KvPaging.Defaults with { ExactPrefix = v == "auto" ? -1 : n };
            break;
        }
        case "--kv-format":
        {
            string f = Next().ToLowerInvariant();
            if (f is not ("nvfp4" or "fp16" or "f32"))
            {
                Console.Error.WriteLine("--kv-format needs f32, fp16 or nvfp4");
                return 2;
            }
            Amql.Inference.GpuEngine.RequestedKvFormat = f;
            break;
        }
        case "--ngram-pin":
        {
            string v = Next().ToLowerInvariant();
            if (v is not ("auto" or "on" or "off"))
            {
                Console.Error.WriteLine("--ngram-pin needs auto, on or off");
                return 2;
            }
            Amql.Inference.GpuEngine.NgramPin = v;
            break;
        }
        case "--ngram-format":
        {
            string v = Next().ToLowerInvariant();
            if (v is not ("stored" or "q8" or "nvfp4"))
            {
                Console.Error.WriteLine("--ngram-format needs stored, q8 or nvfp4");
                return 2;
            }
            Amql.Inference.GpuEngine.NgramFormat = v;
            break;
        }
        case "--max-context": maxContext = Next(); break;
        case "--rope-extend": ropeExtend = Next(); break;
        case "--kv-dir": KvPaging.DiskRoot = Next(); KvPaging.DiskEnabled = true; break;
        case "--prefix-disk":
        {
            string v = Next().ToLowerInvariant();
            if (v is not ("on" or "off"))
            {
                Console.Error.WriteLine("--prefix-disk needs on or off");
                return 2;
            }
            PrefixDisk.Defaults = PrefixDisk.Defaults with { Enabled = v == "on" };
            break;
        }
        case "--prefix-dir": PrefixDisk.Defaults = PrefixDisk.Defaults with { Root = Path.GetFullPath(Next()) }; break;
        case "--prefix-disk-budget" or "--prefix-disk-count" or "--prefix-sightings" or "--prefix-min-tokens":
        {
            string flag = args[i];
            if (!double.TryParse(Next(), NumberStyles.Float, CultureInfo.InvariantCulture, out double v) || v < (flag == "--prefix-sightings" ? 2 : 0))
            {
                Console.Error.WriteLine($"{flag} needs {(flag == "--prefix-disk-budget" ? "a size in GiB" : flag == "--prefix-sightings" ? "a count of 2 or more" : "a count")}");
                return 2;
            }
            PrefixDisk.Defaults = flag switch
            {
                "--prefix-disk-budget" => PrefixDisk.Defaults with { BudgetBytes = (long)(v * (1L << 30)) },
                "--prefix-disk-count" => PrefixDisk.Defaults with { MaxCount = (int)v },
                "--prefix-sightings" => PrefixDisk.Defaults with { Threshold = (int)v },
                _ => PrefixDisk.Defaults with { MinTokens = (int)v },
            };
            break;
        }
        case "--no-loop-guard": TextGenerator.LoopGuardEnabled = false; break;
        case "--cap":
        {
            string capPath = Next();
            if (!File.Exists(capPath))
            {
                Console.Error.WriteLine($"--cap {capPath}: no such file");
                return 2;
            }
            ModelHost.CapFile = capPath;
            break;
        }
        case "--free-tool-calls": TextGenerator.ToolGrammarEnabled = false; break;
        case "--mention-rule": TextGenerator.MentionRuleEnabled = true; break;
        case "--announce-rule": GenerationRun.AnnounceRuleEnabled = true; break;
        case "--no-mention-rule": TextGenerator.MentionRuleEnabled = false; break;      // the defaults; kept for existing command lines
        case "--no-announce-rule": GenerationRun.AnnounceRuleEnabled = false; break;
        case "--refuse-repeated-calls": ServerApp.RefuseStaleCalls = true; break;
        case "--allow-repeated-calls": ServerApp.RefuseStaleCalls = false; break;       // the default; kept likewise
        case "--loop-iterations":
        case "--loop-exit":
        {
            string name = args[i];
            if (Amql.Inference.LoopDepth.SetOption(name, Next()) is { } error)
            {
                Console.Error.WriteLine(error);
                return 2;
            }
            break;
        }
        case "--expert-count":
        case "--expert-coverage":
        {
            string name = args[i];
            if (Amql.Inference.ExpertLimit.SetOption(name, Next(), ref ExpertLimitRequest.Default) is { } error)
            {
                Console.Error.WriteLine(error);
                return 2;
            }
            break;
        }
        case "--stall-rule":
            if (!int.TryParse(Next(), out ServerApp.StallCalls) || ServerApp.StallCalls < 1)
            {
                Console.Error.WriteLine("--stall-rule needs a count of calls (K: at K in a row that bring nothing new their tools are withheld, at 2K calls close)");
                return 2;
            }
            break;
        case "--check-before-finish":
            try
            {
                ServerApp.CheckRelations.Add(CheckRelation.Parse(Next()));
            }
            catch (ArgumentException e)
            {
                Console.Error.WriteLine($"--check-before-finish: {e.Message}");
                return 2;
            }
            break;
        case "--hide-line-marks": ServerApp.PlainToolResults = true; break;
        case "--keep-line-marks": ServerApp.PlainToolResults = false; break;   // the default; kept for existing command lines
        case "--copy-prior": ServerApp.CopyPrior = true; break;
        case "--contrast" or "--contrast-messages" or "--contrast-mode" or "--contrast-plausibility" or "--contrast-thinking":
            if (ContrastOption(args[i], args[i] == "--contrast-thinking" ? "" : Next()) is { } contrastError)
            {
                Console.Error.WriteLine(contrastError);
                return 2;
            }
            break;
        case "--seen-values":
            try
            {
                ServerApp.SeenValueDefault = SeenValueRule.Parse(Next());
            }
            catch (ArgumentException e)
            {
                Console.Error.WriteLine(e.Message);
                return 2;
            }
            break;
        case "--ngram-pack":
        {
            var pack = Amql.Inference.NGram.NGramPack.Load(Next());
            ngramPacks[pack.Name] = pack;
            break;
        }
        case "--ngram-lambda": ngram = new(ngram.Packs) { Lambda = Num(Next()), HalfCount = ngram.HalfCount, MinContext = ngram.MinContext, ModelConfident = ngram.ModelConfident, PackConfident = ngram.PackConfident }; break;
        case "--ngram-min-context": ngram = new(ngram.Packs) { Lambda = ngram.Lambda, HalfCount = ngram.HalfCount, MinContext = int.Parse(Next()), ModelConfident = ngram.ModelConfident, PackConfident = ngram.PackConfident }; break;
        case "--ngram-model-confident": ngram = new(ngram.Packs) { Lambda = ngram.Lambda, HalfCount = ngram.HalfCount, MinContext = ngram.MinContext, ModelConfident = Num(Next()), PackConfident = ngram.PackConfident }; break;
        case "--ngram-members-only": ngram = new(ngram.Packs) { Lambda = ngram.Lambda, HalfCount = ngram.HalfCount, MinContext = ngram.MinContext, ModelConfident = ngram.ModelConfident, PackConfident = ngram.PackConfident, MembersOnly = _ => "" }; break;
        case "--ngram-pack-confident": ngram = new(ngram.Packs) { Lambda = ngram.Lambda, HalfCount = ngram.HalfCount, MinContext = ngram.MinContext, ModelConfident = ngram.ModelConfident, PackConfident = Num(Next()) }; break;
        case var option when option.StartsWith("--memory-", StringComparison.Ordinal) && memory.Parse(option, Next): break;
        case "--batch-bf16":
            // Batches of 4 or more run their projections on tensor cores (activations
            // rounded to BF16), as prompts already do: ~1.6x the throughput, but a reply
            // then depends slightly on what shares its batch.
            Environment.SetEnvironmentVariable("AMQE_GEMM_FROM", "4");
            break;
        case "--think": think = true; break;
        case "--thinking-budget":
            if (!int.TryParse(Next(), out thinkingBudget) || thinkingBudget < 0)
            {
                Console.Error.WriteLine("--thinking-budget needs a token count (0: no limit)");
                return 2;
            }
            break;
        case "--dynamic-adapters":
            if (DynamicAdapterHost.ModeOf(Next()) is not { } dynamicMode)
            {
                Console.Error.WriteLine("--dynamic-adapters is off, record, on or auto");
                return 2;
            }
            dynamicAdapters = dynamicAdapters with { Mode = dynamicMode };
            break;
        case "--dynamic-adapters-dir": dynamicAdapters = dynamicAdapters with { Dir = Path.GetFullPath(Next()) }; break;
        case "--dynamic-candidates-mb":
            if (!long.TryParse(Next(), NumberStyles.None, CultureInfo.InvariantCulture, out long candidateMb) || candidateMb < 1)
            {
                Console.Error.WriteLine("--dynamic-candidates-mb needs a number of MiB (1 or more)");
                return 2;
            }
            dynamicAdapters = dynamicAdapters with { CandidateBytes = candidateMb << 20 };
            break;
        case "--dynamic-candidates":
            if (DynamicAdapterHost.CandidatesOf(Next()) is not { } candidateStorage)
            {
                Console.Error.WriteLine("--dynamic-candidates is memory or disk");
                return 2;
            }
            dynamicAdapters = dynamicAdapters with { Candidates = candidateStorage };
            break;
        case "--dynamic-collect-after":
            if (!int.TryParse(Next(), NumberStyles.None, CultureInfo.InvariantCulture, out int collectAfter) || collectAfter < 1)
            {
                Console.Error.WriteLine("--dynamic-collect-after needs a number of requests (1 or more)");
                return 2;
            }
            dynamicAdapters = dynamicAdapters with { CollectAfter = collectAfter };
            break;
        case "--dynamic-examples":
            if (Next() is not { Length: > 0 } examples)
            {
                Console.Error.WriteLine("--dynamic-examples needs a Hugging Face dataset (hf://datasets/owner/name), a local file or folder, or none");
                return 2;
            }
            dynamicAdapters = dynamicAdapters with { Examples = examples.Trim() };
            break;
        case "--dynamic-keep-samples":
            if (Next() is not { Length: > 0 } keepSamples)
            {
                Console.Error.WriteLine("--dynamic-keep-samples needs a folder (development only: bakes from samples save their samples there)");
                return 2;
            }
            dynamicAdapters = dynamicAdapters with { KeepSamples = Path.GetFullPath(keepSamples) };
            break;
        case "--dynamic-candidate-minutes":
            if (!double.TryParse(Next(), NumberStyles.Float, CultureInfo.InvariantCulture, out double candidateMinutes) || candidateMinutes <= 0)
            {
                Console.Error.WriteLine("--dynamic-candidate-minutes needs a number of minutes above 0");
                return 2;
            }
            dynamicAdapters = dynamicAdapters with { CandidateMinutes = candidateMinutes };
            break;
        case "--dynamic-prefix-minutes":
            if (!double.TryParse(Next(), NumberStyles.Float, CultureInfo.InvariantCulture, out double prefixMinutes) || prefixMinutes <= 0)
            {
                Console.Error.WriteLine("--dynamic-prefix-minutes needs a number of minutes above 0");
                return 2;
            }
            dynamicAdapters = dynamicAdapters with { PrefixMinutes = prefixMinutes };
            break;
        case "--dynamic-control":
            if (!double.TryParse(Next(), NumberStyles.Float, CultureInfo.InvariantCulture, out double control) || control is < 0 or > 1)
            {
                Console.Error.WriteLine("--dynamic-control needs a fraction from 0 to 1");
                return 2;
            }
            dynamicAdapters = dynamicAdapters with { Control = control };
            break;
        case "--dynamic-bake-after":
            if (!int.TryParse(Next(), NumberStyles.None, CultureInfo.InvariantCulture, out int bakeAfter) || bakeAfter < 1)
            {
                Console.Error.WriteLine("--dynamic-bake-after needs a number of candidates (1 or more)");
                return 2;
            }
            dynamicAdapters = dynamicAdapters with { BakeAfter = bakeAfter };
            break;
        case "--dynamic-bake-share":
            if (!double.TryParse(Next(), NumberStyles.Float, CultureInfo.InvariantCulture, out double bakeShare) || bakeShare is <= 0 or > 1)
            {
                Console.Error.WriteLine("--dynamic-bake-share needs a fraction above 0, at most 1");
                return 2;
            }
            dynamicAdapters = dynamicAdapters with { BakeShare = bakeShare };
            break;
        case "--training-ungoverned":
            TrainingRoutes.Ungoverned = true;
            break;
        case "--training-share" or "--training-slowdown" or "--training-pause" or "--token-target" or "--first-token-target":
        {
            string flag = args[i];
            if (!double.TryParse(Next(), NumberStyles.Float, CultureInfo.InvariantCulture, out double v) || !double.IsFinite(v) || v < 0 ||
                (flag == "--training-share" && v is 0 or > 1) || (flag == "--training-slowdown" && v < 1))
            {
                Console.Error.WriteLine($"{flag} needs {flag switch
                {
                    "--training-share" => "a fraction above 0, at most 1",
                    "--training-slowdown" => "a factor of at least 1",
                    "--training-pause" => "seconds, 0 for no limit",
                    _ => "milliseconds, 0 for none",
                }}");
                return 2;
            }
            var governor = Amql.Inference.Scheduling.GpuGovernor.Shared;
            governor.Options = flag switch
            {
                "--training-share" => governor.Options with { ShareWithReplies = true, MaxShare = v, MinShare = Math.Min(v, governor.Options.MinShare) },
                "--training-slowdown" => governor.Options with { Slowdown = v },
                "--training-pause" => governor.Options with { MaxPauseSeconds = v },
                "--token-target" => governor.Options with { TokenTargetMs = v },
                _ => governor.Options with { FirstTokenTargetMs = v },
            };
            break;
        }
        case "--vote":
            if (!int.TryParse(Next(), out voteAnswers) || voteAnswers < 0)
            {
                Console.Error.WriteLine("--vote needs a number of answers (3 to 8; 0 is off)");
                return 2;
            }
            break;
        case "--vote-temperature":
            if (!float.TryParse(Next(), NumberStyles.Float, CultureInfo.InvariantCulture, out voteTemperature))
            {
                Console.Error.WriteLine("--vote-temperature needs a number");
                return 2;
            }
            break;
        case "--temperature": temperature = float.Parse(Next(), CultureInfo.InvariantCulture); break;
        case "--top-p": topP = float.Parse(Next(), CultureInfo.InvariantCulture); break;
        case "--top-k": topK = int.Parse(Next()); break;
        case "--adapter":
        {
            string spec = Next();
            int eq = spec.IndexOf('=');
            // "id=dir" names a model; a bare list goes to every chat model.
            bool named = eq > 0;
            adapterSpecs.Add((named ? spec[..eq] : null, (named ? spec[(eq + 1)..] : spec).Split(',', StringSplitOptions.RemoveEmptyEntries)));
            break;
        }
        case "--help" or "-h":
            Console.WriteLine("""
                amql-server --image-model [id=]<image-container> [--model [id=]<container-dir>]

                amql-server --model [id=]<container-dir> [--model …] [--urls http://127.0.0.1:8000]
                            [--api-key KEY] [--max-tokens N] [--no-warm]
                            [--adapter [id=]<dir>[,<dir>…]] [--think] [--thinking-budget N] [--temperature T] [--top-p P] [--top-k K]
                            [--vote K] [--vote-temperature T]
                            [--config <models.json>] [--peers URL,…] [--gpu-format nvfp4|mxfp4|fp16] [--max-context N] [--rope-extend auto|none|yarn|ntk|linear] [--max-ram GB] [--gpu-memory GB] [--micro-checkpoint S] [--cpu] [--no-batch] [--no-prefix-reuse] [--no-kv-share] [--kv-format f32|fp16|nvfp4] [--kv-exact-prefix auto|N|0] [--kv-exact-format f16|f32] [--kv-idle S] [--kv-gpu-budget GB] [--kv-gpu-min GB] [--memory-limit PCT] [--kv-disk] [--kv-dir DIR] [--kv-disk-budget GB] [--kv-expire S] [--no-kv-peers] [--batch-bf16] [--no-loop-guard] [--cap <cap.json>] [--free-tool-calls] [--no-mention-rule] [--loop-iterations N] [--loop-exit T[:min]] [--expert-count N] [--expert-coverage S]

                Serves each container on the endpoints it can answer:
                  Von decision model          POST /v1/decisions, /v1/systemone, /api/v1/decisions (jevai envelope)
                  embedding container         POST /v1/embeddings
                  classifier container        POST /v1/classify
                  speech recogniser           POST /v1/audio/transcriptions (multipart; stream or not)
                  generative decoder + chat   POST /v1/chat/completions, /v1/responses (stream or not)
                  all                         GET  /v1/models, /v1/models/{id}, /health
                The API key may also come from AMQL_API_KEY; without one, requests are not authenticated.

                Models can be added, removed, loaded and unloaded while the server runs (with no API key, only
                from this machine): PUT /v1/models/{id} {"path": …, settings as in --config, "load": true},
                DELETE /v1/models/{id}, POST /v1/models/{id}/load, POST /v1/models/{id}/unload. A request for
                an unloaded model loads it. See docs/server.md.
                  --cluster-listen IP:PORT  open this host's cluster node endpoint (off by default: no cluster port)
                  --cluster-key KEY         the key a coordinator must prove to join this host (also AMQL_CLUSTER_KEY,
                                            or PUT /v1/cluster/key from this machine); with none, joins are refused
                  --cluster-capacity GB     what this node gives a cluster that does not say (default: free device
                                            memory at the join, less a reserve)
                  --cluster-name NAME       this server's name for itself as a coordinator, the same across its restarts
                                            (default: the machine's name and --urls): a node still holding a shard of
                                            its previous life frees it at the next join instead of waiting 60 s
                  --model-store DIR         a folder of containers other machines can list, send and delete over
                                            /amql/containers (also AMQL_MODEL_STORE); as a cluster node, a
                                            coordinator's container is looked for here by its folder name.
                                            Default: the folder the first model's container is in; with no
                                            model, containers beside --state, else in %LOCALAPPDATA%/amql
                  --voice-store DIR         named voices for /v1/audio/speech (GET /v1/audio/voices, POST and DELETE
                                            /amql/voices); default: a voices folder beside --model-store
                  --train-runs DIR          run amql-cli train for a remote client over /amql/training, one run at a
                                            time, each in DIR/<name>/ (containers from --model-store). On by
                                            default: DIR is .train-runs in the model store
                  --judge-hosts LIST        the judge servers a persona run (/amql/persona-runs) may reach: host
                                            names, addresses and CIDR ranges, comma-separated; default: this
                                            server only (localhost,127.0.0.0/8,::1). Link-local never; loopback
                                            and private addresses only when their range is listed
                  --no-train                do not run training: every /amql/training route answers 501
                  --self-train auto|load|off auto: self-train each idle model's Entail adapters that have interfaces whenever
                                            they change (a gated candidate); load: and load one that passes, when idle;
                                            --self-train-every S (600)
                  --state FILE              keep run-time changes here (models added, distributions set or removed,
                                            which models are wanted loaded; never keys) and apply them at the next
                                            start, after --model/--config. An unreadable file is reported and ignored
                  --provision URL|DIR       at start, read amql-manifest.json there (a backup folder, a web server
                                            serving one, or another server's /amql/provision) and bring its files into
                                            --provision-dir where missing, a different size or older (resuming a broken
                                            download; nothing hashed, nothing deleted), then serve its models with its
                                            flags (yours win). Also AMQL_PROVISION_URL. See docs/provisioning.md
                  --provision-key KEY       sent as "Authorization: Bearer KEY" (also AMQL_PROVISION_KEY)
                  --provision-dir DIR       where the files go (also AMQL_PROVISION_DIR; default: --model-store, else
                                            ./provisioned)
                  --provision-serve DIR     serve a backup folder at /amql/provision/… to other servers' --provision
                                            (the API key guards it). POST /amql/backup {"to": DIR} writes one: the
                                            models served now, their settings and their files, copied by date
                  --peers URL,…             the other servers' base URLs (also AMQL_PEERS, "peers" at the top of
                                            --config): a successful adapter change is repeated on every peer model
                                            of the same container (?peers=none changes only this server), and
                                            POST /v1/models/{id}/adapters/sync makes them carry exactly this
                                            model's adapters; also the default "nodes" of POST /amql/update.
                                            Off by default: a server with no peers behaves as before.
                                            PUT /amql/peers changes them at run time (with --state, which keeps
                                            them and then wins over this flag); DELETE /amql/peers returns here
                A distributed model never stops the start: while its nodes cannot be reached or refuse it waits
                (state "waiting", requests get 503 model_waiting_for_cluster with Retry-After) and is tried again
                in the background; a cluster that ends goes back to waiting and forms again by itself.

                Chat runs the model's own chat template and serves tools (OpenAI function calling) in the
                form it writes calls, learned from it. It returns thinking as reasoning_content (chat) or reasoning items (responses), and keeps responses for
                previous_response_id.
                  --adapter     Entail adapters to run beside a chat model (id= picks the model; bare: all)
                  --gpu-format  nvfp4 or mxfp4 serves each container's GPTQ-rounded 4-bit copy, built beside it
                                ({dir}-nvfp4-gptq) the first time and reused; a container stored at 4 bits is served
                                as it is (also AMQL_GPU_FORMAT, or "format" per model in --config)
                  --max-ram     GiB the process aims to stay under: weights stream through a cache sized to fit
                                (the lean working set, as amql-cli --max-ram)
                  --gpu-memory  GiB of GPU memory the process may hold: weights, caches, KV and scratch of every
                                model (0 keeps every weight on the host). What can be sized (KV budgets, expert
                                stacks, the n-gram table, the dense cache) is sized under it, and weights that
                                cannot fit stop the load. A mixture of experts' expert stacks that do not fit beside
                                a reserve (AMQL_GPU_RESERVE_GB) stay in pinned host memory, read over the bus as the
                                router picks them, or, for experts stored as one tensor, are read from the container when
                                the host is short too; AMQL_EXPERTS=device|host|disk forces where they go. Micromodels' GPU pool takes at most 1 GiB and at most this (0: they
                                run on the CPU)
                  --micro-checkpoint S  seconds between checkpoints of a loaded micromodel that learnt since its
                                last one (default 60; 0: only at snapshots, unloads, backups and the end)
                  --cpu         run on the CPU even when a GPU is available
                  --gpu-device  the GPU to run on: nvidia, amd, or an id from amql-cli gpus such as amd:1
                                (also AMQL_GPU_DEVICE); the start fails if it cannot be used. By default an
                                NVIDIA GPU, else an AMD one, else the CPU; a dedicated GPU before an integrated one
                  --think       think when a request does not say (enable_thinking / reasoning effort)
                  --thinking-budget N  close a reply's thinking after N tokens (at the end of a line) so that it
                                commits to an answer, and before its token limit would leave no room for one
                                (default 0, no limit; "thinking_budget" per model in --config and per request)
                  --vote K      fork and vote (default off): a reply that reasons, with no tools on offer, branches
                                into K answers (3 to 8) where its reasoning closes, its own and K-1 sampled, run
                                together in one batch; the answer most agree on is returned (its own when none
                                agree). Usage reports the agreement under "vote"; "vote" per request (K, or 0)
                  --vote-temperature T  the sampled answers' temperature (default 0.6; top-p 0.95 and top-k 20
                                unless the request narrows its own)
                  --dynamic-adapters off|record|on|auto  dynamic adapters (default off): record keeps tool requests and
                                their validated replies as candidates for a bake (POST
                                /v1/models/{id}/dynamic-adapters/bake, on the serving engine between requests);
                                on also serves the active baked adapter of a request's system prompt and tools, with
                                those tools' schemas left out of its prompt; auto also bakes a prefix by itself when its
                                traffic promotes tools its active version does not bake ("dynamic_adapters" per model)
                  --dynamic-candidates memory|disk  where candidates and the prompts they came with are kept
                                (default memory: in memory only, for the minutes below; on disk only hashes, counts
                                and adapter weights). disk writes request and reply text beside the adapters, which
                                amql-cli dynamic-adapters bake reads offline ("dynamic_candidates" per model)
                  --dynamic-collect-after N  the requests a system prompt and toolset are seen in before anything of
                                them is kept beyond a hash and a count (default 20; "dynamic_collect_after" per model)
                  --dynamic-examples SRC  where a bake from samples draws opening user turns: a Hugging Face dataset
                                (hf://datasets/owner/name) or a local file or folder (Parquet, JSONL, JSON, CSV),
                                streamed; none for none (default hf://datasets/allenai/tulu-3-sft-mixture;
                                "dynamic_examples" per model)
                  --dynamic-keep-samples DIR  DEVELOPMENT ONLY: each bake from samples saves its samples to DIR (the
                                clients' system prompt and tools as sent, and the model's replies), and a bake may
                                replay one from there ("samples_file"); never on a server whose prompts and replies
                                must stay off disk (default: kept in memory only)
                  --dynamic-candidate-minutes M  in memory, how long a candidate is kept (default 30)
                  --dynamic-prefix-minutes M  in memory, how long a prompt and its candidates are kept after its last
                                request (default 10); each request keeps it longer
                  --dynamic-adapters-dir DIR  where (DIR/<model id>; default: in the model's container,
                                adapters/models/<model id>/dynamic-adapters)
                  --dynamic-candidates-mb N  the most candidate bytes kept per model (default 256); the oldest go first
                  --dynamic-control F  the fraction of requests that could be adapted served as before instead
                                (default 0.05): fresh candidates of the model alone, and a comparison
                  --dynamic-bake-after N  in auto mode, the candidates a prefix records (and in memory holds) between
                                two bakes the server starts by itself (default 200); one bake at a time
                  --dynamic-bake-share F  the most of the device's time a bake takes while requests run or wait
                                (default 0.2; 1 alternates a training piece with each batch iteration); idle, it runs back to back
                  --training-share F  training in this process runs beside replies, taking at most this share of the GPU's
                                time; it is cut below that when tokens slow down, and stops for speech and long prompts.
                                Without it (the default) training waits while any request is open and goes on as the last ends
                  --training-slowdown F  with --training-share: how much slower tokens may come beside training before it is cut (default 1.25)
                  --training-pause S  with --training-share: the longest long prompts or speech keep training from a small step (default 30; 0 no limit)
                  --training-ungoverned  training over a loaded model takes the GPU as it would alone (for comparison)
                  --token-target MS, --first-token-target MS   cut training too when a token, or a short prompt's first
                                token, takes longer than this (default 0: only the slowdown counts)
                  --max-tokens  default token limit per reply: 1024, or 4096 with --think
                  --temperature, --top-p, --top-k   sampling defaults for requests that leave them out
                  --no-batch    one request at a time per model, even on the GPU engine (which otherwise
                                batches up to 8 requests per step)
                  --max-context N  serve the models at this context length instead of their own (1048576, 512K,
                                1M; "max_context" per model in --config). Longer than a model was trained to needs
                                the KV memory too: --kv-format nvfp4 holds 1M tokens of Qwen 3.5 4B in about 11 GB
                  --rope-extend M  how positions past the trained length rotate: auto (the default), none (as
                                trained), yarn, ntk or linear ("rope_extend" per model in --config)
                  --no-prefix-reuse  prefill every prompt whole (by default a prompt that starts like an
                                earlier one, up to that one's last turn, picks up from the state saved there)
                  --copy-draft N  draft from the context: when a reply's last N tokens (default 8) occurred
                                earlier in its prompt or reply, what followed them there is verified as a draft,
                                on any model, with or without a drafter; 0 turns it off (AMQL_COPY_DRAFT)
                  --draft-branches N  drafts a reply verifies side by side in one pass: 1 (the default) one;
                                2 or 3 also the copy draft's rivals (the drafter's draft, another occurrence),
                                each on a copy of the reply's state; pauses itself when the extra rows do not
                                win tokens (AMQL_DRAFT_BRANCHES)
                  --kv-format F how the GPU engine stores its KV cache. Without it a model uses the format its
                                container records it was tuned with ("kv_format" in the index's quantisation
                                record), and fp16 where it records none. fp16 stores the cache as FP16: half f32's memory, a
                                little faster decode at long contexts, and no measurable difference on Qwen 3.5 4B.
                                f32 keeps the values as computed. nvfp4 (E2M1 values, an E4M3 scale per 16, an f32
                                scale per head) takes ~7x less memory a token than f32, with replies that differ
                                slightly from f32's (also AMQL_KV_FORMAT)
                  --ngram-pin auto|on|off  a hashed n-gram table (Qwen4's engram) that does not fit in GPU
                                memory goes to pinned host memory the GPU reads directly, so decode steps stay
                                captured: auto (the default) when the host has the room, on whatever it has, off to
                                read its rows from the container each step (slow). A table that fits on the GPU, or
                                any table on a unified-memory GPU (DGX Spark), is loaded there once (AMQL_NGRAM_PIN)
                  --ngram-format stored|q8|nvfp4  n-gram table rows as the container holds them (the default),
                                or quantised while loading: q8 (half BF16's size) or nvfp4 (~0.3x) (AMQL_NGRAM_FORMAT)
                  --kv-exact-prefix auto|N|0  with --kv-format nvfp4, keep each conversation's first positions
                                out of the 4-bit rounding: auto (the default) through its first user message (system
                                prompt, tools, the first instruction), N tokens, or 0 for none
                  --kv-exact-format f16|f32  those positions at FP16 (the default: half f32's memory, ~2e-4
                                relative rounding) or f32 (bit for bit an f32 cache's); K and V are computed in f32
                                whatever the weights' format
                  --kv-idle S   seconds a finished conversation's state stays in GPU memory unused (default 300
                                with --kv-disk, where it is then paged out; without, --kv-expire's 1800, after
                                which it is released, or where a memory limit holds only once memory is short;
                                0 keeps it until the budget needs the room)
                  --memory-limit PCT  how much of all memory may be in use, by any program (default 95 where the GPU
                                shares the system's memory; off on a card of its own, unless given): past it kept
                                state leaves, oldest first, and new requests wait for running ones to finish
                  --no-kv-share  every kept conversation in caches of its own (by default those that wait and begin
                                 with the same tokens hold the rows of those once, moved while no reply runs)
                  --kv-gpu-min GB  kept state a model holds on to while active work competes for the memory
                                (default a 32nd of all memory with a memory limit, else 0)
                  --kv-gpu-budget GB  a hard cap on the GPU memory unused kept state may hold (default 0: none)
                  --kv-disk     page released state out to disk (default off), each model to kv-cache in its
                                container; a later prompt that starts the same way loads it instead of prefilling
                  --kv-restart  keep conversations across a restart (default off): what is in GPU memory is written
                                to kv-cache in each model's container when the server stops or hands over to an
                                update, and loaded back instead of prefilling; nothing is written while it serves
                  --kv-dir DIR  page out under DIR/<model id> instead (turns --kv-disk on; "kv_dir" per model
                                in --config names a model's own folder)
                  --kv-disk-budget GB  disk each model's paged-out state may take (default 1; 16 with --kv-restart
                                alone); oldest deleted first
                  --kv-expire S seconds after its last use paged-out state is deleted (default 1800; 0 never)
                  --no-studio  do not serve AMQL Studio, the web page at /studio/
                  --studio-origins URL,…  other servers (http://host:port) whose Studio page may call this one, and
                                which this one's page may call; name each on the other (default none)
                  --no-kv-peers  do not fetch conversations from the servers in --peers, nor answer theirs. By
                                default a prompt whose state a peer keeps in memory gets it over the network when
                                that is quicker than reading it again, and an update leaves this server's with a peer
                  --prefix-disk on|off  keep a few frequent system blocks (system prompt and tools, 1,024+ tokens)
                                on disk as engine state, written only once the same block has come 3 times, and
                                restored instead of prefilled after a restart, a reload or eviction (default on;
                                AMQL_PREFIX_DISK=0 turns it off). GET /amql/prefixes lists them, DELETE clears them
                  --prefix-dir DIR  where (DIR/<model id>; default: under --kv-dir, else beside --state, else
                                the user's local application data, amql/prefixes); never inside a container
                  --prefix-disk-count N, --prefix-disk-budget GB  the most kept per model (default 8, 4 GiB)
                  --prefix-sightings N  sightings before a block is written (default 3)
                  --prefix-min-tokens N  shorter blocks are not kept (default 1024)
                  --free-tool-calls  do not hold calls to the request's tools (by default a call names a
                                declared tool and its parameters, gives the required ones, and typed values parse)
                  --mention-rule  for a very small model: call the tool the user's message names first, and open an
                                optional parameter the reply's thinking or the newest user/tool message names,
                                when the model gives it any chance (default off)
                  --ngram-pack FILE  load an n-gram pack (amql-cli ngram build); a request names packs with
                                "ngram_packs", a model with "ngram_packs" in --config, else a pack is chosen when
                                one of its keywords is in the current task
                  --ngram-lambda, --ngram-min-context, --ngram-model-confident, --ngram-pack-confident
                                how a chosen pack is blended (a request may set "ngram_lambda")
                  --memory-pack FILE  load a memory pack (amql-cli memory build): the model's own states over a
                                corpus and what came next, looked up by its state as it decodes. Off unless a
                                request names it ("memory_packs": ["name"]); refused on another model
                  --memory-lambda L   the cap on the memory's share (default 0.25; "memory_lambda" per request)
                  --memory-model-confident P  skip the lookup where the model's top token has P (default 0.9)
                  --memory-k K, --memory-probes N, --memory-far R  neighbours read (32), cells scanned (8), and
                                the distance, in the pack's typical units, at which the memory falls silent (3)
                  --refuse-repeated-calls  for a very small model: generate the reply again when it makes a call that has
                                already returned the same result twice with no new call made in between (default off)
                  --loop-iterations N     a model that loops a range of its layers runs the loop N times for every token
                                          instead of its trained count (fewer is faster; more gets cache slots of its own)
                  --cap <cap.json>        clamp the residual's projection on each direction the file names, at its taps, on
                                          every token of every generative model it fits (the assistant-axis cap,
                                          docs/persona-vectors.md); a model it does not fit says so in its notes (default off)
                  --loop-exit T[:min]     a token leaves the loop after pass k >= min (2) when the pass moved the loop's
                                          output by less than T (relative norm); never measured, see docs/depth-ops.md
                  --expert-count N        the experts a token runs in each layer of a mixture-of-experts model, for requests and
                                          models that do not say: 1 or more, -1 for every expert, 0 for the model's own count
                                          (the default). A request's "amql": {"expert_count": N} comes first
                  --expert-coverage S     a token keeps only the strongest of those experts, as many as hold this share (0 to 1)
                                          of their weight together (default: all of them; docs/expert-limits.md)
                  --stall-rule K          once K calls in a row (in the user's current turn) bring nothing new, a reply may
                                          not call the tools they used, and goes on with the others; at 2K it makes no call
                                          and says where things stand (default off)
                  --check-before-finish AFTER:CHECK[:FINISH[:MAX]]  after a call to a tool matching AFTER, the turn may not
                                          end (a reply with no call, or a call matching FINISH) before a call matching CHECK:
                                          the reply goes on to that call instead, at most MAX (3) times a turn. Patterns over
                                          tool names: | between alternatives, * any run. Repeatable; a request may give its
                                          own as "check_before_finish" (default off)
                  --hide-line-marks       show tool results without their line decoration (line numbers, hashes) until a call
                                          names a line by it; for a very small model that misreads it as the file's text
                  --copy-prior            in a tool call's value that is one unbroken word so far (a path, an anchor, a name),
                                          favour how the conversation's own text goes on (experimental)
                  --contrast A            contrastive context decoding for every chat reply (default 0, off; a request turns it
                                          on or off with "context_contrast"): a second sequence runs the prompt without its
                                          context, and the reply takes (1 + A)*with - A*without over the tokens plausible with
                                          it, so it follows what is in front of it over what it remembers. 0.5 is a start; 1
                                          is strong. The reply runs as two rows of the batch and does not speculate
                  --contrast-messages L   what the context is: roles and message indices, comma-separated (default tool)
                  --contrast-mode M       blank (the default: the messages stay, empty) or drop
                  --contrast-plausibility B  only tokens at least B times the top token's probability with the
                                          context may be chosen (default 0.1)
                  --contrast-thinking     contrast the thinking too (by default only the answer is)
                  --seen-values TOOL:ARG,…  hold these string arguments to a value already in the conversation's user
                                          messages or tool results (a whole word: read_file:path writes only a path in
                                          view); off by default, and a request's "seen_values" overrides it
                  --announce-rule  for a very small model: where a reply with tools would end on a colon ("now let me
                                build it:"), open the call when the model gives it any chance (default off)
                  --no-loop-guard  let a reply repeat itself to its token limit (by default a reply whose
                                own tail repeats a stretch 4+ times, 192+ tokens, is stopped, or its thinking closed)
                  --batch-bf16  batches of 4+ on tensor cores, activations rounded to BF16: ~1.6x the
                                throughput, but a reply then depends slightly on what shares its batch

                Several models are served at once, each under its own id; a request names one with "model".
                --config takes a JSON file of models, each with its own adapters and defaults (paths are
                relative to the file); the flags above are the defaults for what a model leaves out:
                  {"models": [{"id": "qwen-think", "path": "qwen3.5-0.8b", "adapters": ["stop-circling"],
                               "think": true, "max_tokens": 4096, "temperature": 0.6, "top_p": 0.95, "top_k": 20},
                              {"id": "qwen", "path": "qwen3.5-0.8b"}]}
                """);
            return 0;
        default:
            Console.Error.WriteLine($"unknown argument '{args[i]}' (see --help)");
            return 2;
    }
}
if (PrefixDisk.Defaults is { Enabled: true, Root: null })
{
    // Beside the server's other state: the KV folder, else the state file's folder, else the user's local data.
    PrefixDisk.Defaults = PrefixDisk.Defaults with
    {
        Root = KvPaging.DiskRoot is { } kvRoot ? Path.Combine(Path.GetFullPath(kvRoot), "_prefixes")
            : statePath is not null ? Path.Combine(Path.GetDirectoryName(Path.GetFullPath(statePath))!, "prefixes")
            : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "amql", "prefixes"),
    };
}
if (ropeExtend is not null && maxContext is null)
{
    Console.Error.WriteLine("--rope-extend needs --max-context");
    return 2;
}
if (maxContext is not null)
{
    try
    {
        Amql.Vindex3.ContextExtension.Requested = Amql.Vindex3.ContextExtension.Parse(maxContext, ropeExtend);
    }
    catch (FormatException e)
    {
        Console.Error.WriteLine(e.Message);
        return 2;
    }
}
VoteSettings? vote;
try
{
    vote = AnswerVote.Validate(voteAnswers, voteTemperature, message => new ArgumentException($"--vote: {message}"));
}
catch (ArgumentException e)
{
    Console.Error.WriteLine(e.Message);
    return 2;
}
NativeImageBackend? images;
try
{
    // Studio writes the same --config entry for all local VINDEX3 models.
    // Route image graphs before the text model loader can attempt GPTQ calibration.
    foreach (var spec in containers.ToArray())
    {
        if (!NativeImageBackend.IsImageContainer(spec.Path)) continue;
        if (imageSpec != null) throw new ArgumentException("Only one image model can be loaded.");
        // A --config entry carries text-serving settings. The ones that would change what an image
        // model computes are refused; the rest do not apply to it and are named, not silently dropped.
        if (spec.Distribution != null || spec.Adapters is { Count: > 0 } || spec.Loras is { Count: > 0 })
            throw new ArgumentException($"Image model '{spec.Id}': cluster distribution, adapters and LoRAs are not supported for image models.");
        var ignored = new List<string>();
        if (spec.Format != null) ignored.Add($"format '{spec.Format}' (an image model serves the precision its container stores: quantise the container with amql-cli quantise)");
        if (spec.Defaults != new ModelDefaults()) ignored.Add("sampling defaults (think, max_tokens, temperature, top_p, top_k, n-gram packs, thinking budget)");
        if (spec.Context != null) ignored.Add("max_context");
        if (spec.KvDir != null) ignored.Add("kv_dir");
        if (spec.IdleMinutes is > 0) ignored.Add("idle_minutes (the image model stays loaded)");
        if (ignored.Count > 0)
            Console.Error.WriteLine($"Image model '{spec.Id}': ignoring {string.Join("; ", ignored)}.");
        imageSpec = spec.Id + "=" + spec.Path;
        containers.Remove(spec);
    }
    images = imageSpec == null ? null : new NativeImageBackend(imageSpec);
    if (images != null && containers.Any(c => c.Id == images.Id))
        throw new ArgumentException($"Duplicate image model id '{images.Id}'.");
}
catch (Exception e)
{
    Console.Error.WriteLine(e.Message);
    return 2;
}
if (images is null && containers.Count == 0 && clusterListen is null && statePath is null && modelStore is null && provisionServe is null)
{
    Console.Error.WriteLine("amql-server needs at least one --model <container-dir> or --config <models.json> (see --help); " +
                            "with --cluster-listen or --model-store it may start with none and be given models (PUT /v1/models/{id}) or joined to clusters");
    return 2;
}
if (containers.GroupBy(c => c.Id).FirstOrDefault(g => g.Count() > 1) is { } dup)
{
    Console.Error.WriteLine($"two containers share the model id '{dup.Key}' — name them with --model id=<dir>");
    return 2;
}

// A self-update successor waits for its predecessor to exit fully BEFORE probing the GPU or
// loading models. The predecessor holds the CUDA context until it exits, and a probe in that
// window reports "no GPU" (ClusterBackends.Create → CudaShim.Enabled) — which with --cluster-listen
// is fatal (return 2). Waiting here also releases the cluster node and HTTP ports before anything
// binds, so the successor never races the old process for the device or a port.
if (int.TryParse(Environment.GetEnvironmentVariable("AMQL_PREDECESSOR_PID"), out int predecessorPid) && predecessorPid > 0)
{
    var predecessorDeadline = DateTime.UtcNow.AddSeconds(60);
    while (DateTime.UtcNow < predecessorDeadline)
    {
        try
        {
            if (System.Diagnostics.Process.GetProcessById(predecessorPid).HasExited)
            {
                break;
            }
        }
        catch (ArgumentException)
        {
            break;   // the predecessor is gone
        }
        await Task.Delay(250);
    }
}

// The models are a registry the API can change at run time; those given at start are listed and loaded
// now, in order, as they always were. The cluster backend is picked in ClusterBackends.Create.
var keys = new ClusterKeyRing();
if (!string.IsNullOrEmpty(clusterKey))
{
    keys.Set(new ClusterKey(ClusterKeyRing.DefaultName, clusterKey));
}
var backend = ClusterBackends.Create();
if ((clusterListen is not null || containers.Any(c => c.Distribution is not null)) && !backend.Available)
{
    Console.Error.WriteLine($"{(clusterListen is not null ? "--cluster-listen" : "a model's \"cluster\" in --config")}: {NoClusterBackend.ReasonOf(backend)} (cluster_not_available)");
    return 2;
}
var registry = new ModelRegistry(new LocalModelLoader(gpuFormat, adapterSpecs, warm), backend, keys)
{
    Lineage = clusterName ?? $"{Environment.MachineName}|{urls}",
};

// The start settings, then the state file's run-time changes over them.
ServerState? state = null;
if (statePath is not null)
{
    var file = new ServerStateFile(statePath);
    state = file.Read(out string? stateError);
    if (state is null)
    {
        Console.Error.WriteLine($"state:     {file.Path} cannot be read ({stateError}); ignored (kept as {Path.GetFileName(file.Path)}.unreadable), and written anew");
    }
    else
    {
        Console.WriteLine($"state:     {file.Path}: {state.Models.Count(m => m.Spec is not null)} model(s) changed at run time, " +
                          $"{state.RemovedConfig.Count} start model(s) deleted");
    }
    registry.StateFile = file;
}
// Containers and training runs are kept with the containers served, unless told where (--model-store, --train-runs).
modelStore ??= DefaultFolders.ModelStore(
    [.. containers.Select(c => c.Path), .. images is null ? [] : new[] { imageSpec![(imageSpec!.IndexOf('=') + 1)..] },
     .. (state?.Models ?? []).Select(m => m.Spec?.Path).OfType<string>()], statePath);
dynamicAdapters = dynamicAdapters with { FormerRoot = DefaultFolders.FormerDynamicAdapters(statePath) };
if (!trainEnabled)
{
    trainRuns = null;
}
else if (trainRuns is null)
{
    trainRuns = DefaultFolders.TrainRuns(modelStore);
    string former = DefaultFolders.FormerTrainRuns(statePath);
    if (Directory.Exists(former) && Directory.EnumerateDirectories(former).Any())
    {
        Console.WriteLine($"training:  earlier runs are in {former}, which is no longer the default: --train-runs \"{former}\" goes on using it");
    }
}

// The node endpoint opens first, so a coordinator waiting for this host forms as soon as it can, whatever
// this host's own models are doing.
if (clusterListen is not null)
{
    if (!System.Net.IPEndPoint.TryParse(clusterListen, out var listen) || listen.Port == 0)
    {
        Console.Error.WriteLine("--cluster-listen needs ip:port, e.g. --cluster-listen 0.0.0.0:7100");
        return 2;
    }
    await backend.StartNodeAsync(new ClusterNodeOptions(listen, keys, clusterCapacity, registry, ModelHost.DeviceGate)
    {
        ContainerRoots = [modelStore],
    }, CancellationToken.None);
    Console.WriteLine($"cluster:   node endpoint on {backend.Listening ?? clusterListen}" +
                      (keys.Keys.Count == 0 ? " (no key set: joins are refused until one is, PUT /v1/cluster/key)" : ""));
}

// One peer list for the server's life: the start settings', or the one saved at run time in the state file.
var peerList = PeerList.AtStart(peers, peersSource, state);
if (state?.Peers is { } savedPeers)
{
    Console.WriteLine($"state:     peers saved at run time: {(savedPeers.Count == 0 ? "none" : string.Join(", ", savedPeers))} " +
                      $"(over the start list{(peers.Count == 0 ? "" : $" {string.Join(", ", peers)}, {peersSource}")}; DELETE /amql/peers returns to it)");
}
registry.Peers = peerList;
var (startExit, models) = await ServerStart.LoadStartModelsAsync(registry, containers, state, provisionedNotWanted, Console.Out, Console.Error);
if (startExit is { } code)
{
    return code;
}
registry.SaveState();

// GPU status — same diagnostic the CLI prints, so the operator knows
// whether GPU acceleration is engaged (and on which GPU) before the first request lands.
{
    var ws = Amql.Inference.WeightWorkingSetExtensions.FromEnv();
    if (Amql.Inference.CudaShim.Enabled)
    {
        if (Amql.Inference.GpuRuntime.Selected is { } gpu)
        {
            Console.WriteLine($"gpu:       {gpu.Describe()}");
        }
        string memNote = Amql.Inference.CudaShim.IsUnifiedMemory
            ? " (unified memory — zero-copy, scratch-buffer staging skipped)"
            : "";
        if (ws == Amql.Inference.WeightWorkingSet.Mxfp4)
        {
            Console.WriteLine($"gpu:       MXFP4 packs resident on device — GEMMs run on the GPU (FP16 tensor cores, FP32 accumulate){memNote}");
        }
        else
        {
            Console.WriteLine($"gpu:       GPU available — {ws} weights uploaded as FP16 for device GEMMs{memNote}");
        }
        if (models.Count(m => m.Capabilities != Capability.None) > 1)
        {
            Console.WriteLine("gpu:       models share the GPU: batching models interleave a step at a time, others a request at a time");
        }
    }
    else
    {
        string why = Amql.Inference.GpuRuntime.Failure is { } failure ? $" ({failure})" : " or disabled (AMQL_GPU, --cpu)";
        Console.WriteLine($"gpu:       GPU not available{why} — all GEMMs run on the CPU");
    }
}

if (adapterSpecs.FirstOrDefault(a => a.Id is not null && containers.All(c => c.Id != a.Id)) is { Id: { } unknown })
{
    Console.Error.WriteLine($"--adapter names the model '{unknown}', which is not loaded");
    return 2;
}
foreach (var pack in ngramPacks.Values)
{
    Console.WriteLine($"ngram:     pack {pack.Name}, order {pack.Order}, {pack.ContextCount:N0} contexts from {pack.CorpusTokens:N0} tokens; " +
                      $"chosen for {(pack.Keywords.Count > 0 ? string.Join(", ", pack.Keywords) : "requests that name it")}");
}
memory.Log(models);
var app = ServerApp.Build(registry, new ServerSettings(apiKey, maxTokens ?? (think ? 4096 : 1024), think, temperature, topP, topK)
{
    NGramPacks = ngramPacks,
    Memory = memory,
    NGramDefaults = ngram,
    ThinkingBudget = thinkingBudget,
    Images = images,
    Vote = vote,
    ModelStore = modelStore,
    VoiceStore = voiceStore,
    TrainRuns = trainRuns,
    SelfTrainAuto = selfTrainAuto,
    SelfTrainLoad = selfTrainLoad,
    SelfTrainEvery = TimeSpan.FromSeconds(Math.Max(30, selfTrainEvery)),
    JudgeHosts = judgeHosts,
    PeerList = peerList,
    Studio = studio,
    StudioOrigins = studioOrigins,
    DynamicAdapters = dynamicAdapters,
    BackupArgs = Provisioning.PortableArgs(startArgs),
    ProvisionServe = provisionServe,
});
if (dynamicAdapters.Mode != DynamicAdapterMode.Off)
{
    Console.WriteLine($"dynamic:   adapters {DynamicAdapterHost.ModeName(dynamicAdapters.Mode)}; " +
                      (dynamicAdapters.Candidates == Amql.Inference.DynamicAdapters.DynamicCandidateStorage.Memory ? "request and reply text in memory only, " : "request and reply text kept on disk, ") +
                      $"up to {dynamicAdapters.CandidateBytes >> 20} MiB per model; control fraction {dynamicAdapters.Control:0.###}" +
                      (dynamicAdapters.Mode == DynamicAdapterMode.Auto ? $"; a prefix is baked again after {dynamicAdapters.BakeAfter} new candidates" : ""));
}
Console.WriteLine($"store:     containers are received into and listed from {modelStore} (/amql/containers)");
if (trainRuns is not null)
{
    Console.WriteLine($"training:  runs go in {trainRuns} (/amql/training; --no-train turns this off)");
    if (selfTrainAuto)
    {
        Console.WriteLine($"self-train: automatic every {Math.Max(30, selfTrainEvery)} s for idle models whose Entail adapters have interfaces" +
                          (selfTrainLoad ? "; a candidate that passes is loaded" : "; candidates are kept, not loaded"));
    }
}
if (peerList.Current.Count > 0)
{
    Console.WriteLine($"peers:     adapter changes are repeated on {string.Join(", ", peerList.Current)} ({peerList.Source}; ?peers=none changes only this server)");
}
if (vote is not null)
{
    Console.WriteLine($"vote:      replies that reason get {AnswerVote.Describe(vote)}, forked where the reasoning closes; the majority answer is returned");
}
app.Urls.Add(urls);
if (studio)
{
    Console.WriteLine($"studio:    open {urls.Split(';')[0].TrimEnd('/')}{StudioRoutes.Path}/ in a browser (--no-studio turns this off)");
}
Console.WriteLine($"mcp:       every operation is a tool at {McpRoutes.Path} (?groups=inference,models or ?read_only=true for fewer)");
Console.WriteLine($"listening on {urls}{(apiKey is null ? " (no API key — requests are not authenticated)" : "")}");
using var memoryLog = TestMemoryLog.Start();   // AMQL_TEST_MEMORY_LOG_SECONDS: a test hook, off unless set
// A self-update successor (AMQL_BIND_RETRY) waits for the draining predecessor to release the port
// instead of failing the start; every other start binds at once, as before.
if (int.TryParse(Environment.GetEnvironmentVariable("AMQL_BIND_RETRY"), out int bindRetry) && bindRetry > 0)
{
    var bindDeadline = DateTime.UtcNow.AddSeconds(bindRetry);
    while (true)
    {
        try
        {
            await app.StartAsync();
            break;
        }
        catch (IOException) when (DateTime.UtcNow < bindDeadline)
        {
            await Task.Delay(500);
        }
    }
    // Serving (the models loaded before it listened): under a service, make this build the one it restarts on.
    SelfUpdate.PromoteIfSuccessor();
    await app.WaitForShutdownAsync();
}
else
{
    await app.RunAsync();
}
await registry.DisposeAsync();
await backend.DisposeAsync();
return 0;
