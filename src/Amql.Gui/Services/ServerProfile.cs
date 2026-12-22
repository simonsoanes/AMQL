using System.Text.Json.Serialization;

namespace Amql.Gui.Services;

// Kept apart from AppSettings (which needs the rest of the app) so that the server's start-up (ServerLaunch) can be
// built and tested without the UI.

/// <summary>How amql-server is started: what it loads and the limits it runs under.</summary>
public sealed class ServerProfile
{
    /// <summary>The models to load, in order.</summary>
    public List<ServedModel> Models { get; set; } = new();

    public int Port { get; set; } = 8000;

    /// <summary>Listen on every interface instead of only this machine.</summary>
    public bool ListenOnNetwork { get; set; }

    public string ApiKey { get; set; } = string.Empty;

    /// <summary>--max-ram GiB; null lets the server use what it needs.</summary>
    public double? MaxRamGb { get; set; }

    /// <summary>--gpu-memory GiB; null lets the server take the GPU's free memory.</summary>
    public double? GpuMemoryGb { get; set; }

    /// <summary>"gpu" (auto) or "cpu".</summary>
    public string Device { get; set; } = "gpu";

    /// <summary>--gpu-device: the GPU to run on, an id from amql-cli gpus ("nvidia:0", "amd:1");
    /// empty lets the server choose (NVIDIA, then AMD; dedicated before integrated).</summary>
    public string GpuDevice { get; set; } = string.Empty;

    /// <summary>--gpu-format for every model that does not choose: "", "nvfp4", "mxfp4", "fp16".</summary>
    public string GpuFormat { get; set; } = string.Empty;

    /// <summary>--kv-format: "" (the server's, FP16), "nvfp4" or "f32".</summary>
    public string KvFormat { get; set; } = string.Empty;

    /// <summary>--ngram-pin: "" (auto), "on" or "off": "Pin N-Gram tables" in host memory when they do not fit on the GPU.</summary>
    public string NgramPin { get; set; } = string.Empty;

    /// <summary>--ngram-format: "" (as stored), "q8" or "nvfp4".</summary>
    public string NgramFormat { get; set; } = string.Empty;

    /// <summary>--kv-gpu-reserve GiB: device memory the dynamic prefix cache leaves free for active
    /// work; null keeps the server's default (4). The cache grows into free memory beyond this.</summary>
    public double? KvGpuReserveGb { get; set; }

    /// <summary>--kv-gpu-budget GiB: a hard cap on the prefix cache; null is dynamic (the default —
    /// the cache grows into free memory beyond the reserve and releases it under load).</summary>
    public double? KvGpuBudgetGb { get; set; }

    /// <summary>--kv-idle seconds: a kept sequence is released after this long unused; null keeps the server's default (300 with the disk tier, the expiry without).</summary>
    public double? KvIdleSeconds { get; set; }

    /// <summary>--kv-disk-budget GiB: what --kv-disk or --kv-restart may write; null keeps 1 (16 with --kv-restart alone).</summary>
    public double? KvDiskBudgetGb { get; set; }

    /// <summary>--kv-expire seconds: a paged-out state is deleted after this long unused; null keeps 1800.</summary>
    public double? KvExpireSeconds { get; set; }

    // Defaults for chat models.
    public bool Think { get; set; }
    public int? MaxTokens { get; set; }
    public double? Temperature { get; set; }
    public double? TopP { get; set; }
    public int? TopK { get; set; }

    /// <summary>--vote K: answers forked where a reply's reasoning closes, the majority returned (null: off).</summary>
    public int? Vote { get; set; }

    /// <summary>--vote-temperature: the sampled answers' temperature (null: the server's, 0.6).</summary>
    public double? VoteTemperature { get; set; }

    // Serving behaviour (advanced): each is the server's default when false.
    public bool NoWarm { get; set; }
    public bool NoBatch { get; set; }
    public bool NoPrefixReuse { get; set; }
    public bool KvDisk { get; set; }

    /// <summary>--kv-restart: conversations in GPU memory are written when the server stops and loaded back after.</summary>
    public bool KvRestart { get; set; }

    /// <summary>--no-kv-peers: conversations are neither fetched from the server's peers nor sent to them.</summary>
    public bool NoKvPeers { get; set; }
    public bool BatchBf16 { get; set; }
    public bool NoLoopGuard { get; set; }
    public bool FreeToolCalls { get; set; }
    public bool NoMentionRule { get; set; }
    public bool NoAnnounceRule { get; set; }
    public bool AllowRepeatedCalls { get; set; }
    public bool KeepLineMarks { get; set; }

    /// <summary>--thinking-budget N: a reply's thinking is closed after N tokens; null leaves it unlimited.</summary>
    public int? ThinkingBudget { get; set; }

    /// <summary>--stall-rule K; null leaves it off.</summary>
    public int? StallRule { get; set; }

    /// <summary>--loop-iterations N for a model that loops a range of its layers; null runs its trained count.</summary>
    public int? LoopIterations { get; set; }

    /// <summary>--loop-exit T[:min]; empty leaves every token on every pass.</summary>
    public string LoopExit { get; set; } = string.Empty;

    /// <summary>--check-before-finish relations (AFTER:CHECK[:FINISH[:MAX]]), one per line; empty leaves it off.</summary>
    public List<string> CheckBeforeFinish { get; set; } = new();
    /// <summary>--contrast A (contrastive context decoding's strength); null leaves it off.</summary>
    public double? ContextContrast { get; set; }

    /// <summary>--contrast-messages: what the context is (roles, message indices); empty: the server's (tool).</summary>
    public string ContrastMessages { get; set; } = "";

    /// <summary>--contrast-thinking: contrast the thinking too, not only the answer.</summary>
    public bool ContrastThinking { get; set; }

    /// <summary>--seen-values: tool:argument pairs held to values already in the conversation (empty: off).</summary>
    public string SeenValues { get; set; } = string.Empty;

    /// <summary>N-gram pack files loaded with --ngram-pack.</summary>
    public List<string> NGramPacks { get; set; } = new();

    /// <summary>Memory pack files loaded with --memory-pack (off for a request unless it names one).</summary>
    public List<string> MemoryPacks { get; set; } = new();

    /// <summary>Anything else to pass, as typed (split on spaces, quotes respected).</summary>
    public string ExtraArguments { get; set; } = string.Empty;

    /// <summary>Stop the server when AMQL Studio closes.</summary>
    public bool StopOnExit { get; set; } = true;

    /// <summary>Clusters: accepting joins, the key (protected), capacity, and the other servers.</summary>
    public ClusterSettings Cluster { get; set; } = new();

    [JsonIgnore]
    public string BaseUrl => $"http://127.0.0.1:{Port}";
}

/// <summary>One model the server loads, with what it may override.</summary>
public sealed class ServedModel
{
    public string Path { get; set; } = string.Empty;

    /// <summary>The id requests name it by; empty uses the folder name.</summary>
    public string Id { get; set; } = string.Empty;

    public bool Enabled { get; set; } = true;

    /// <summary>"", "nvfp4", "mxfp4" or "fp16": empty follows the server's default.</summary>
    public string Format { get; set; } = string.Empty;

    /// <summary>Per-model think default (null: the server's).</summary>
    public bool? Think { get; set; }

    public int? MaxTokens { get; set; }
    public double? Temperature { get; set; }
    public double? TopP { get; set; }
    public int? TopK { get; set; }

    /// <summary>A context length other than the model's own ("1M", "512K"); empty keeps it.</summary>
    public string MaxContext { get; set; } = string.Empty;

    /// <summary>Entail adapter folders run beside a chat model.</summary>
    public List<string> Adapters { get; set; } = new();

    [JsonIgnore]
    public string EffectiveId => string.IsNullOrWhiteSpace(Id)
        ? System.IO.Path.GetFileName(Path.TrimEnd('/', '\\'))
        : Id.Trim();
}
