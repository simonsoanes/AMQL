namespace Amql.Gui.Commands;

public enum ParamKind
{
    /// <summary>Positional argument, in order.</summary>
    Positional,
    /// <summary>--flag &lt;value&gt; (string/int/float as typed by the user).</summary>
    Option,
    /// <summary>Bare presence flag (--no-trace, --fit, --debug, --container).</summary>
    Switch,
}

public enum EditorKind
{
    Text,
    MultiLineText,
    Int,
    Float,
    Directory,
    File,
    Choice,
    IntList,
    /// <summary>A checkpoint: a local folder or a Hugging Face URL / owner/name, chosen in the form.</summary>
    ModelSource,
}

/// <summary>One declared parameter of a CLI command.</summary>
public sealed record ParamDef(
    string Key,
    string Label,
    ParamKind Kind,
    EditorKind Editor,
    string? Flag = null,
    string DefaultValue = "",
    string? Help = null,
    string[]? Choices = null,
    /// <summary>Project-default key this parameter can be stamped from (container/tokenizer/patch/component).</summary>
    string? DefaultFrom = null,
    /// <summary>Required to run: the CLI refuses the command without it. The GUI shows
    /// required parameters up front and puts the rest under "Advanced".</summary>
    bool Required = false,
    bool ShowUpFront = false);

/// <summary>One declared amql-cli command and its full parameter surface.</summary>
public sealed record CommandDef(
    string Name,
    string Category,
    string Summary,
    IReadOnlyList<ParamDef> Params)
{
    /// <summary>Builds the argv (after the command name) from the user's values.</summary>
    public List<string> BuildArguments(IReadOnlyDictionary<string, string> values)
    {
        string Get(string key) => values.TryGetValue(key, out var v) ? v.Trim() : string.Empty;
        var args = new List<string>();

        // Positionals first, in declared order.
        foreach (var p in Params.Where(p => p.Kind == ParamKind.Positional))
        {
            var v = Get(p.Key);
            if (v.Length > 0)
            {
                args.Add(v);
            }
        }

        foreach (var p in Params.Where(p => p.Kind != ParamKind.Positional))
        {
            var v = Get(p.Key);
            if (p.Kind == ParamKind.Switch)
            {
                if (v is "true" or "1" or "on")
                {
                    args.Add(p.Flag!);
                }
                continue;
            }
            if (p.Flag is null)
            {
                // change-tensor's op/value pair: the op choice IS the flag
                // ('--set 0.5'), and '--zero' takes no value. The 'value'
                // param is consumed here, never emitted on its own.
                if (p.Key == "op" && v.Length > 0)
                {
                    args.Add(v);
                    if (v != "--zero" && Get("value") is { Length: > 0 } value)
                    {
                        args.Add(value);
                    }
                }
                continue;
            }
            if (v.Length > 0)
            {
                args.Add(p.Flag);
                args.Add(v);
            }
        }
        return args;
    }
}

/// <summary>
/// Declarative catalogue of every amql-cli command and option — the single
/// source of truth for the UI forms and the argv builder. Kept in lockstep
/// with src/Amql.Cli/Program.cs PrintHelp and the commands' own option
/// parsing (2026-11). Subcommand-style commands ("entail bench", "ngram
/// build") carry the full words in <see cref="CommandDef.Name"/>; the runner
/// splits the name on spaces into separate argv entries.
/// </summary>
public static class CommandCatalog
{
    public const string CatIngest = "1. Ingest & Verify";
    public const string CatText = "2. Text & Tokenizer";
    public const string CatPathways = "3. Pathways & Probing";
    public const string CatBench = "3a. Inference & Benchmarks";
    public const string CatPatching = "4. Patching & LoRA";
    public const string CatExport = "5. Export & Conversion";
    public const string CatQuant = "5a. Quantisation";
    public const string CatMtp = "6. MTP Drafter";
    public const string CatTransform = "7. Model Transformation";
    public const string CatMoe = "7a. MoE Experts";
    public const string CatTraining = "8. Fine-Tuning";
    public const string CatTeaching = "8a. Teaching (distil)";
    public const string CatEntail = "9. Entail";
    public const string CatNGram = "9a. N-gram Packs";
    public const string CatMemory = "9b. Memory Packs";

    private static readonly string[] OnOff = { "", "1" };

    private static readonly ParamDef PatchParam = new(
        "patch", "--patch file", ParamKind.Option, EditorKind.File,
        Flag: "--patch", DefaultFrom: "patch",
        Help: "Weight patch (.safetensors) merged into the loaded weights; the container is never rewritten.");

    private static readonly ParamDef ComponentParam = new(
        "component", "--component", ParamKind.Option, EditorKind.Text,
        Flag: "--component", DefaultValue: "target", DefaultFrom: "component",
        Help: "System-graph component id to run against.");

    private static readonly ParamDef TokenizerParam = new(
        "tokenizer", "--tokenizer dir", ParamKind.Option, EditorKind.Directory,
        Flag: "--tokenizer", DefaultFrom: "tokenizer",
        Help: "HF checkpoint dir with tokenizer.json (alias --model-dir). Optional when the container carries its own.");

    private static readonly ParamDef ContainerParam = new(
        "container", "container dir", ParamKind.Positional, EditorKind.Directory,
        DefaultFrom: "container", Help: "VINDEX3 container directory (encode output).", Required: true);

    private static readonly ParamDef OutDirParam = new(
        "out", "--out dir", ParamKind.Option, EditorKind.Directory,
        Flag: "--out", Help: "Output directory.", Required: true);

    private static readonly ParamDef TextParam = new(
        "text", "--text corpus", ParamKind.Option, EditorKind.File,
        Flag: "--text", Help: "Corpus text file.");

    private static readonly ParamDef EntailProgramParam = new(
        "program", "program file", ParamKind.Positional, EditorKind.File,
        Help: "Entail program (.entail.txt).", Required: true);

    private static readonly ParamDef NeuronsPerLayerParam = Opt(
        "neuronsPerLayer", "--neurons-per-layer", EditorKind.Int, "",
        "Widest layer the compiler may build (default 3584).");

    private static readonly ParamDef EntailContextParam = Opt(
        "context", "--context", EditorKind.Int, "8192", "Context length the attention heads must hold over.");

    private static readonly ParamDef EntailWeightsParam = new(
        "weights", "--weights", ParamKind.Option, EditorKind.Choice, Flag: "--weights",
        Choices: new[] { "", "f32", "disk" },
        Help: "Grafts are exact only in f32: f32 keeps weights resident, disk streams them. "
              + "Empty = disk when f32 would not fit in memory.");

    private static readonly ParamDef AdapterParam = Opt(
        "adapter", "--adapter dir[,dir]", EditorKind.Text, "",
        "Entail adapter directories run beside the model, comma-separated.");

    private static readonly ParamDef ModelWeightsParam = new(
        "weights", "--weights", ParamKind.Option, EditorKind.Choice, Flag: "--weights",
        DefaultValue: "", Choices: new[] { "", "f32", "bf16", "mxfp4", "disk", "lean" },
        Help: "Weight working set (empty = env var default). lean keeps stored bits and reads routed experts on demand.");

    private static readonly ParamDef TeacherParam = new(
        "teacher", "--teacher messages.json", ParamKind.Option, EditorKind.File, Flag: "--teacher",
        Help: "The teacher prompt: a JSON array of {role, content} put ahead of every question.", Required: true);

    private static readonly ParamDef RidgeParam = new(
        "ridge", "--ridge", ParamKind.Option, EditorKind.Float, Flag: "--ridge", DefaultValue: "0.1",
        Help: "Larger keeps each layer's change smaller.");

    private static readonly ParamDef EffortParam = new(
        "effort", "--effort", ParamKind.Option, EditorKind.Choice, Flag: "--effort",
        Choices: new[] { "", "none", "low", "medium", "high" }, Help: "The template's reasoning effort.");

    // A looped model's passes (amql-cli's global --loop-iterations and --loop-exit).
    private static readonly ParamDef LoopIterationsParam = new(
        "loopIterations", "--loop-iterations", ParamKind.Option, EditorKind.Int, Flag: "--loop-iterations",
        Help: "For a model that runs a range of its layers several times: run the loop this many times for every token instead of its trained count (fewer is faster, more gets cache slots of its own). Empty: the trained count.");

    // How many experts a token runs (amql-cli's global --expert-count and --expert-coverage; docs/expert-limits.md).
    private static readonly ParamDef ExpertCountParam = new(
        "expertCount", "--expert-count", ParamKind.Option, EditorKind.Int, Flag: "--expert-count",
        Help: "For a mixture-of-experts model: the experts each token runs in every layer instead of the trained count. -1 runs every one. Empty: the trained count.");

    private static readonly ParamDef ExpertCoverageParam = new(
        "expertCoverage", "--expert-coverage", ParamKind.Option, EditorKind.Text, Flag: "--expert-coverage",
        Help: "0 to 1: each token keeps only its strongest experts, as many as hold this share of their weight together (GPU only). Empty: all it picked.");

    private static readonly ParamDef LoopExitParam = new(
        "loopExit", "--loop-exit", ParamKind.Option, EditorKind.Text, Flag: "--loop-exit",
        Help: "T[:min]: a token leaves the loop after a pass that moved its output by less than T (relative norm), from pass min (2). Empty: off. Not yet measured; distil loop-depth estimates what a threshold does.");

    private static readonly ParamDef DropSentencesParam = new(
        "dropSentences", "--drop-sentences regex", ParamKind.Option, EditorKind.Text, Flag: "--drop-sentences",
        Help: "Sentences of the teacher's answers that match are removed before fitting.");

    private static readonly ParamDef RejectParam = new(
        "reject", "--reject regex", ParamKind.Option, EditorKind.Text, Flag: "--reject",
        Help: "Teacher answers that match are left out.");

    /// <summary>An option that takes a value.</summary>
    private static ParamDef Opt(string key, string flag, EditorKind editor, string def = "", string? help = null,
        bool required = false, string[]? choices = null) =>
        new(key, flag, ParamKind.Option, editor, Flag: flag, DefaultValue: def, Help: help,
            Choices: choices, Required: required);

    /// <summary>A bare presence flag, shown as an empty/1 choice.</summary>
    private static ParamDef Flag(string key, string flag, string? help = null) =>
        new(key, flag, ParamKind.Switch, EditorKind.Choice, Flag: flag, DefaultValue: "", Choices: OnOff, Help: help);

    /// <summary>A positional argument.</summary>
    private static ParamDef Pos(string key, string label, EditorKind editor, string? help = null, bool required = true) =>
        new(key, label, ParamKind.Positional, editor, Help: help, Required: required);

    public static IReadOnlyList<CommandDef> All { get; } = new List<CommandDef>
    {
        // ── 1. Ingest & Verify ───────────────────────────────────────────────
        new("bootstrap", CatIngest,
            "Support an architecture this build has not seen: read the Python that defines it as text (never run), have a served model answer a closed questionnaire about it, and write the definition encode applies.", new[]
        {
            new ParamDef("modelDir", "checkpoint dir", ParamKind.Positional, EditorKind.Directory,
                Help: "The checkpoint (config.json and safetensors). Leave empty with --model-type to read a source tree alone."),
            new("source", "--source", ParamKind.Option, EditorKind.Directory, Flag: "--source",
                Help: "The transformers source directory (the one holding models/). Default: the checkpoint's own remote code."),
            new("endpoint", "--endpoint", ParamKind.Option, EditorKind.Text, Flag: "--endpoint", DefaultValue: "http://127.0.0.1:8080/v1",
                Help: "An OpenAI-compatible endpoint serving the model that reads the source. It is offered no tools and its replies are held to a schema."),
            new("model", "--model", ParamKind.Option, EditorKind.Text, Flag: "--model", Help: "Model id to ask for at the endpoint."),
            new("modelType", "--model-type", ParamKind.Option, EditorKind.Text, Flag: "--model-type",
                Help: "The architecture's model_type, when there is no checkpoint (or to pick families with --known)."),
            new("out", "--out", ParamKind.Option, EditorKind.File, Flag: "--out",
                Help: "Where to write the definition (default: amql-architecture.json beside the config, which encode picks up)."),
            new("encode", "--encode container dir", ParamKind.Option, EditorKind.Directory, Flag: "--encode",
                Help: "Encode the checkpoint under the definition straight away, then check the model reads plain English."),
            new("noVerify", "--no-verify", ParamKind.Switch, EditorKind.Text, Flag: "--no-verify", Help: "With --encode: skip the plain-English check."),
            new("known", "--known", ParamKind.Switch, EditorKind.Text, Flag: "--known",
                Help: "Measure the reader instead: read every family this build has conventions for again from source and compare."),
            new("plain", "--plain", ParamKind.Option, EditorKind.File, Flag: "--plain", DefaultValue: "benchmarks/bootstrap/plain-families.txt",
                Help: "With --known: more families, one a line, that follow the plain defaults."),
            new("effort", "--effort", ParamKind.Option, EditorKind.Text, Flag: "--effort", Help: "reasoning_effort sent with each question."),
            new("maxSourceChars", "--max-source-chars", ParamKind.Option, EditorKind.Int, Flag: "--max-source-chars", DefaultValue: "120000",
                Help: "Most source code sent; what is furthest from the language model class is left out first."),
            new("maxTokens", "--max-tokens", ParamKind.Option, EditorKind.Int, Flag: "--max-tokens", DefaultValue: "2048", Help: "Reply budget for each question."),
            new("retries", "--retries", ParamKind.Option, EditorKind.Int, Flag: "--retries", DefaultValue: "2",
                Help: "Times a refused answer is asked again, with the reason."),
            new("showPrompts", "--show-prompts", ParamKind.Option, EditorKind.Directory, Flag: "--show-prompts",
                Help: "Write each question and its schema here, to read what the model is sent."),
            new("answers", "--answers", ParamKind.Option, EditorKind.Directory, Flag: "--answers",
                Help: "Take recorded answers from this folder instead of asking an endpoint; they are checked like any reply."),
            new("dryRun", "--dry-run", ParamKind.Switch, EditorKind.Text, Flag: "--dry-run", Help: "Report, write nothing."),
        }),
        new("encode", CatIngest, "Turn a Hugging Face checkpoint (a local folder, or downloaded from the Hub) into a VINDEX3 container.", new[]
        {
            new ParamDef("modelDir", "checkpoint", ParamKind.Positional, EditorKind.ModelSource,
                Help: "Qwen3.5, nomic-bert, ModernBERT / Von, Jev classifier and other transformers checkpoints.",
                Required: true),
            new("out", "--out container dir", ParamKind.Option, EditorKind.Directory, Flag: "--out",
                Help: "Container directory to write (index.json, system_graph.json, segments/).", Required: true),
            new("revision", "--revision", ParamKind.Option, EditorKind.Text, Flag: "--revision",
                Help: "Hugging Face branch, tag or commit to download (default main)."),
            new("downloadDir", "--download-dir", ParamKind.Option, EditorKind.Directory, Flag: "--download-dir",
                Help: "Where the Hugging Face download goes (default: a folder per model under %LOCALAPPDATA%\\AMQL\\hf, or AMQL_HF_CACHE). Kept, so encoding again does not download again."),
            new("allFiles", "--all-files", ParamKind.Switch, EditorKind.Text, Flag: "--all-files",
                Help: "Download every file in the repository, including weights in formats the encoder does not read."),
            new("noVision", "--no-vision", ParamKind.Switch, EditorKind.Text, Flag: "--no-vision",
                Help: "Leave a multimodal checkpoint's vision tower out: a smaller container, for text alone."),
            new("noMtp", "--no-mtp", ParamKind.Switch, EditorKind.Text, Flag: "--no-mtp",
                Help: "Leave a checkpoint's own drafter (its multi-token-prediction layers) out."),
            new("architecture", "--architecture", ParamKind.Option, EditorKind.File, Flag: "--architecture",
                Help: "An architecture definition from 'bootstrap' (amql-architecture.json beside the config is picked up without this)."),
        }),
        new("attach", CatIngest, "Add a drafter, a vision tower or Entail adapters to a container, beside what it holds.", new[]
        {
            ContainerParam,
            Opt("drafter", "--drafter checkpoint", EditorKind.Directory, "", "A drafter's checkpoint (Gemma 4's assistant), or its Hugging Face name."),
            Opt("mtp", "--mtp checkpoint", EditorKind.Directory, "", "A later revision of the model's own checkpoint (or only its shards that hold mtp.*): the drafter the model ships with takes its weights, rounded as the container's were. No other segment is touched."),
            Opt("vision", "--vision checkpoint", EditorKind.Directory, "", "The model's own checkpoint, for the vision tower a --no-vision encode left out."),
            Opt("adapter", "--adapter dir,…", EditorKind.Text, "", "Entail adapters built for this model ('entail adapter --tokenizer <container>'), copied in. A server runs them beside the model, in this order, unless its config names others."),
            Opt("format", "--format", EditorKind.Choice, "", "How the drafter's weights are held. Empty = as the container's.",
                choices: new[] { "", "nvfp4", "mxfp4", "none" }),
        }),
        new("download", CatIngest, "Download a checkpoint from the Hugging Face Hub (resumable, SHA-256 checked).", new[]
        {
            new ParamDef("source", "model", ParamKind.Positional, EditorKind.Text,
                Help: "The model's page URL (https://huggingface.co/owner/name) or owner/name; @revision may follow.", Required: true),
            new("out", "--out dir", ParamKind.Option, EditorKind.Directory, Flag: "--out",
                Help: "Folder to download into (default: a folder per model under %LOCALAPPDATA%\\AMQL\\hf)."),
            new("revision", "--revision", ParamKind.Option, EditorKind.Text, Flag: "--revision",
                Help: "Branch, tag or commit (default main)."),
            new("allFiles", "--all-files", ParamKind.Switch, EditorKind.Text, Flag: "--all-files",
                Help: "Download every file, including weights in formats the encoder does not read."),
        }),
        new("upload", CatIngest, "Publish a folder (a container, its adapters and card) as a Hugging Face model, in one commit.", new[]
        {
            Pos("dir", "folder", EditorKind.Directory, "What to publish: every file but hidden ones."),
            Pos("repo", "Hub model id", EditorKind.Text, "owner/name. Made if it is not there."),
            Flag("public", "--public", "Make a new repository public. Without it, a new one is private."),
            Opt("revision", "--revision", EditorKind.Text, "main", "The branch to commit to."),
            Opt("message", "--message", EditorKind.Text, "", "The commit's summary."),
            Flag("dry-run", "--dry-run", "List what would be sent, and send nothing."),
        }),
        new("verify", CatIngest, "Integrity + runtime readiness of a container.", new[]
        {
            new ParamDef("containerDir", "container dir", ParamKind.Positional, EditorKind.Directory,
                DefaultFrom: "container", Required: true),
        }),
        new("synth-model", CatIngest, "Write an executable demo checkpoint.", new[]
        {
            new ParamDef("dir", "output dir", ParamKind.Positional, EditorKind.Directory, Required: true),
            Opt("family", "--family", EditorKind.Choice, "qwen3_5",
                "Shape of the demo: 2-layer Qwen3.5, 4-layer LFM3, or a 2-layer A2D-Qwen3 masked diffusion model.",
                choices: new[] { "qwen3_5", "lfm3", "a2d-qwen3" }),
        }),
        new("layers", CatIngest, "Per-layer attention policy table + tensor inventory.", new[]
        {
            ContainerParam,
            ComponentParam,
        }),

        // ── 2. Text & Tokenizer ─────────────────────────────────────────────
        new("tokens", CatText, "Encode text to token ids via the model's tokenizer.", new[]
        {
            new ParamDef("text", "text", ParamKind.Positional, EditorKind.MultiLineText,
                Help: "The text to encode (quoted automatically).", Required: true),
            TokenizerParam with { Required = true, Help = "HF checkpoint dir with tokenizer.json (alias --model-dir)." },
            PatchParam,
        }),
        new("decode", CatText, "Decode token ids back to text.", new[]
        {
            new ParamDef("ids", "token ids", ParamKind.Positional, EditorKind.IntList,
                Help: "Comma-separated ids, e.g. 9419,11", Required: true),
            TokenizerParam with { Required = true, Help = "HF checkpoint dir with tokenizer.json (alias --model-dir)." },
            PatchParam,
        }),

        // The tokenizer generator (docs/tokenizer-generator.md). The Tokenizer page builds the
        // same command lines with every option; these forms take one value for each.
        new("tokenizer generate", CatText,
            "Make a byte-level BPE tokenizer from data, from bytes up to tokens of several words, at a size given or at the sweet spot for the model.", new[]
        {
            Pos("container", "container dir (optional)", EditorKind.Directory,
                "A model (a create-model container) the estimates are for, and that --apply writes the tokenizer into.", required: false),
            Opt("data", "--data file", EditorKind.File, "", "The text to learn from: plain text, JSONL of {\"text\"} or of {\"prompt\",\"completion\"}.", required: true),
            Opt("out", "--out run dir", EditorKind.Directory, "", "Run folder: tokenizer.log.jsonl, control.json, saved merges and the tokenizer written.", required: true),
            Flag("resume", "--resume", "Continue the run in --out from its saved merges."),
            Opt("level", "--level", EditorKind.Choice, "", "How far a token may reach. Empty: words.",
                choices: new[] { "", "bytes", "characters", "subwords", "words", "phrases" }),
            Opt("vocab", "--vocab", EditorKind.Text, "", "A number of tokens, or auto for the sweet spot. Empty: auto."),
            Opt("minVocab", "--min-vocab", EditorKind.Int, "", "The least the size may go to."),
            Opt("maxVocab", "--max-vocab", EditorKind.Int, "", "The most the size may go to (262144)."),
            Opt("split", "--split", EditorKind.Text, "", "modern, whitespace, none, or regex:<pattern>. Empty: modern."),
            Opt("digitGroup", "--digit-group", EditorKind.Int, "", "Longest run of digits in one piece (3)."),
            Opt("splitter", "--splitter", EditorKind.Text, "", "A character that always stands alone (one here; the Tokenizer page takes several)."),
            Opt("hardSplitter", "--hard-splitter", EditorKind.Text, "", "A character no token crosses (\\n by default; one here, the Tokenizer page takes several)."),
            Flag("noHardSplitters", "--no-hard-splitters", "No hard splitters at all (not even the new line)."),
            Opt("maxTokenBytes", "--max-token-bytes", EditorKind.Int, "", "Longest subword (16)."),
            Opt("maxWordBytes", "--max-word-bytes", EditorKind.Int, "", "Longest word token (32)."),
            Opt("maxWords", "--max-words", EditorKind.Int, "", "Most pieces a phrase token spans (3)."),
            Opt("minCount", "--min-count", EditorKind.Int, "", "Occurrences a merge needs (2)."),
            Opt("support", "--support", EditorKind.Text, "", "Occurrences in training a token needs to be learnable (100; k, M, G allowed)."),
            Opt("stage", "--stage", EditorKind.Text, "", "level[:until[:longest bytes]], one stage here (the Tokenizer page takes a schedule)."),
            Opt("normalizer", "--normalizer", EditorKind.Choice, "", "Empty: nfc.", choices: new[] { "", "nfc", "none" }),
            Opt("reserved", "--reserved", EditorKind.Int, "", "Ids kept for tokens added later (16)."),
            Opt("systemToken", "--system-token", EditorKind.Text, "",
                "purpose=text sets a system token's text (end_of_text=<|eot|>), or a text alone adds one of your own. One here; the Tokenizer page edits them all."),
            Opt("noSystemToken", "--no-system-token", EditorKind.Text, "", "A purpose left out (pad, role_developer…); end_of_text cannot be."),
            Opt("systemTokenGroup", "--system-token-group", EditorKind.Choice, "", "A group turned on besides the defaults (core, chat, thinking, tools).",
                choices: new[] { "", "chat", "thinking", "tools", "vision", "audio" }),
            Opt("noSystemTokenGroup", "--no-system-token-group", EditorKind.Choice, "", "A default group turned off (core cannot be).",
                choices: new[] { "", "chat", "thinking", "tools", "vision", "audio" }),
            Flag("noDefaultSystemTokens", "--no-default-system-tokens", "Start from core alone (end of text and pad) instead of the default groups."),
            Opt("systemTokens", "--system-tokens", EditorKind.File, "",
                "A JSON list of {purpose, text} that replaces the defaults; does not combine with the group options."),
            Opt("token", "--token", EditorKind.Text, "", "A text that is always one token, but not special: the model reads and writes it as text."),
            Flag("noChatTemplate", "--no-chat-template", "Write tokenizer_config.json without a chat template."),
            Opt("maxEmbeddingShare", "--max-embedding-share", EditorKind.Float, "", "The most of the model the embedding may be (0.30)."),
            Opt("trainTokens", "--train-tokens", EditorKind.Int, "", "Tokens the model will be trained on. Empty: the data times --epochs."),
            Opt("epochs", "--epochs", EditorKind.Float, "", "Passes over the data the model will be trained for (1)."),
            Opt("patience", "--patience", EditorKind.Int, "", "Merges past the least compute before the search stops."),
            Opt("reportEvery", "--report-every", EditorKind.Int, "", "Merges between points of the curve (250)."),
            Opt("sampleBytes", "--sample-bytes", EditorKind.Int, "", "Read only this many bytes of the data."),
            Opt("hidden", "--hidden", EditorKind.Int, "", "Without a container: the hidden size the estimates are for (with --body-params or --layers)."),
            Opt("bodyParams", "--body-params", EditorKind.Int, "", "Without a container: every weight but the embedding and head."),
            Opt("layers", "--layers", EditorKind.Int, "", "Without a container or --body-params: the body is taken as 12 × layers × hidden²."),
            Flag("untied", "--untied", "Without a container: the head is separate from the embedding."),
            Opt("context", "--context", EditorKind.Int, "", "Without a container: the context length, for how much text it reaches."),
            Flag("force", "--force", "With --resume: continue though the data changed."),
            Flag("json", "--json", "Print the log's events as JSON lines."),
            Flag("apply", "--apply", "Put the tokenizer in the container when it finishes, in place (fresh when it has no tokenizer.json yet, as a new create-model container); the container is checked before generating."),
        }),
        new("tokenizer estimate", CatText,
            "Draw the tokenizer curve on a sample of the data, writing nothing: bytes per token, compute per byte and the embedding's share at every size, and the sweet spot.", new[]
        {
            Pos("container", "container dir (optional)", EditorKind.Directory, "The model the estimates are for.", required: false),
            Opt("data", "--data file", EditorKind.File, "", "The text to sample.", required: true),
            Opt("sampleBytes", "--sample-bytes", EditorKind.Int, "", "Bytes of the data sampled (16 MiB)."),
            Opt("level", "--level", EditorKind.Choice, "", "Empty: words.", choices: new[] { "", "bytes", "characters", "subwords", "words", "phrases" }),
            Opt("maxVocab", "--max-vocab", EditorKind.Int, "", "Largest size drawn."),
            Opt("split", "--split", EditorKind.Text, "", "modern, whitespace, none, or regex:<pattern>."),
            Opt("vocab", "--vocab", EditorKind.Text, "", "A number of tokens, or auto for the sweet spot. Empty: auto."),
            Opt("maxEmbeddingShare", "--max-embedding-share", EditorKind.Float, "", "(0.30)"),
            Opt("support", "--support", EditorKind.Text, "", "(100; k, M, G allowed)"),
            Opt("points", "--points", EditorKind.Int, "", "Rows of the curve printed (40)."),
            Opt("hidden", "--hidden", EditorKind.Int, "", "Without a container: the hidden size (with --body-params or --layers)."),
            Opt("bodyParams", "--body-params", EditorKind.Int, "", "Without a container: every weight but the embedding and head."),
            Opt("layers", "--layers", EditorKind.Int, "", "Without a container or --body-params: 12 × layers × hidden²."),
            Flag("untied", "--untied", "Without a container: the head is separate from the embedding."),
            Opt("context", "--context", EditorKind.Int, "", "Without a container: the context length."),
            Flag("json", "--json", "Print the result, the sweet spot and every point as one JSON object."),
        }),
        new("tokenizer status", CatText, "Where a tokenizer run is: size, bytes per token, best so far, paused or finished.", new[]
        {
            Pos("run", "run dir", EditorKind.Directory, "A tokenizer run folder."),
            Flag("json", "--json", "Print it as JSON."),
        }),
        new("tokenizer inspect", CatText, "Look at a tokenizer: its tokens, longest and newest, and how it cuts the data.", new[]
        {
            Pos("tokenizer", "tokenizer or container", EditorKind.Directory, "A run folder, a folder with tokenizer.json, or a container."),
            Opt("data", "--data file", EditorKind.File, "", "Text to tokenize and measure."),
            Opt("top", "--top", EditorKind.Int, "", "How many tokens to list (20)."),
            Flag("json", "--json", "Print it as JSON."),
        }),
        new("tokenizer apply", CatText,
            "Put a tokenizer in a container, re-mapping its embedding and head by token bytes (afresh with --fresh, for a model not trained yet), or put back what an in-place apply replaced (--restore).", new[]
        {
            ContainerParam,
            Opt("tokenizer", "--tokenizer", EditorKind.Directory, "", "The run folder (or another folder with tokenizer.json) to put in. Not with --restore."),
            Flag("inPlace", "--in-place", "Change this container; every file replaced is kept in tokenizer-undo/ for --restore."),
            Opt("out", "--out", EditorKind.Directory, "", "Or write a new container (an empty folder) and leave this one as it is."),
            Flag("fresh", "--fresh", "The embedding and head are made the new size and initialised afresh: for a model not trained yet."),
            Opt("init", "--init", EditorKind.Choice, "", "How a new token's row starts. Empty: mean (of its pieces' rows).", choices: new[] { "", "mean", "first", "last", "random" }),
            Flag("keepRemoved", "--keep-removed", "Old tokens with no counterpart keep their rows, as ids past the new tokenizer's last."),
            Flag("dropDependents", "--drop-dependents", "Detach a drafter indexing the same vocabulary, instead of refusing."),
            Opt("data", "--data file", EditorKind.File, "", "Data to measure tokens per byte and the share of new tokens on (the re-training recommendation uses it)."),
            Opt("sampleBytes", "--sample-bytes", EditorKind.Int, "", "Read only this many bytes of the data."),
            Opt("seed", "--seed", EditorKind.Int, "", "For --init random and --fresh (42)."),
            Flag("dryRun", "--dry-run", "Check first: print the report, or the refusals, and write nothing."),
            Flag("json", "--json", "Print the report (tokenizer-change.json) as JSON."),
            Flag("restore", "--restore", "Put back the newest in-place change (the tokenizer, embedding and head, and the configs it rewrote)."),
            Flag("force", "--force", "With --restore: even when a file written by the change has changed since (a training run on top)."),
        }),
        new("tokenizer adapt", CatText,
            "Change a trained model's tokenizer (its own merges first, then grow, shrink, a size or the sweet spot), re-map its embedding and head, and say (or run) the re-training it calls for. Needs a tokenizer the generator made.", new[]
        {
            ContainerParam,
            Opt("data", "--data file", EditorKind.File, "", "The data the merges are counted on.", required: true),
            Opt("outRun", "--out-run run dir", EditorKind.Directory, "", "Run folder for the log, control.json and the new tokenizer.", required: true),
            Flag("inPlace", "--in-place", "Change this container (tokenizer apply --restore puts it back)."),
            Opt("out", "--out", EditorKind.Directory, "", "Or write a new container (an empty folder)."),
            Opt("grow", "--grow", EditorKind.Int, "", "Tokens to add."),
            Opt("shrink", "--shrink", EditorKind.Int, "", "Tokens to take off."),
            Opt("vocab", "--vocab", EditorKind.Text, "", "A size to go to, or auto for the sweet spot."),
            Opt("level", "--level", EditorKind.Choice, "", "Empty: the model's own level.", choices: new[] { "", "bytes", "characters", "subwords", "words", "phrases" }),
            Opt("stage", "--stage", EditorKind.Text, "", "level[:until[:longest bytes]], one stage here."),
            Opt("pin", "--pin", EditorKind.Text, "", "A text made into a token."),
            Opt("ban", "--ban", EditorKind.Text, "", "A token removed and never made again."),
            Opt("systemToken", "--system-token", EditorKind.Text, "",
                "A system token added (purpose=text, or a text alone); it takes a reserved slot. The model's own are kept: removing or renaming one is not offered."),
            Opt("systemTokenGroup", "--system-token-group", EditorKind.Choice, "", "A group of system tokens added (each takes a reserved slot).",
                choices: new[] { "", "chat", "thinking", "tools", "vision", "audio" }),
            Opt("retrain", "--retrain", EditorKind.Choice, "", "Run re-training after: auto (the recommended stages), 1, 2 or 3. Empty: none, the stages are printed.",
                choices: new[] { "", "auto", "1", "2", "3", "none" }),
            Opt("init", "--init", EditorKind.Choice, "", "How a new token's row starts. Empty: mean.", choices: new[] { "", "mean", "first", "last", "random" }),
            Flag("keepRemoved", "--keep-removed", "Old tokens with no counterpart keep their rows, as ids past the last."),
            Flag("dropDependents", "--drop-dependents", "Detach a drafter indexing the same vocabulary, instead of refusing."),
            Flag("dryRun", "--dry-run", "Generate, then print the report and write nothing into the model."),
            Flag("json", "--json", "Print the log's events and the report as JSON."),
        }),
        new("tokenizer diff", CatText, "Compare two tokenizers: tokens kept, new and dropped, and tokens per byte of each on data.", new[]
        {
            Pos("a", "tokenizer A", EditorKind.Directory, "A run folder, a folder with tokenizer.json, or a container."),
            Pos("b", "tokenizer B", EditorKind.Directory, "The same, to compare with A."),
            Opt("data", "--data file", EditorKind.File, "", "Text to measure both on."),
            Opt("top", "--top", EditorKind.Int, "", "How many added and removed tokens to list (20)."),
            Flag("json", "--json", "Print it as JSON."),
        }),

        // ── 3. Pathways & Probing ───────────────────────────────────────────
        new("route", CatPathways, "Relationship probing between two tokens with causal tracing.", new[]
        {
            ContainerParam,
            new ParamDef("tokenA", "token A", ParamKind.Positional, EditorKind.Text, Required: true),
            new ParamDef("tokenB", "token B", ParamKind.Positional, EditorKind.Text, Required: true),
            TokenizerParam,
            new ParamDef("top", "--top", ParamKind.Option, EditorKind.Int, Flag: "--top", DefaultValue: "5"),
            new ParamDef("templates", "--templates", ParamKind.Option, EditorKind.Int, Flag: "--templates", DefaultValue: "8"),
            new ParamDef("traceStart", "--trace-layer-start", ParamKind.Option, EditorKind.Int, Flag: "--trace-layer-start", DefaultValue: "8"),
            new ParamDef("traceEnd", "--trace-layer-end", ParamKind.Option, EditorKind.Int, Flag: "--trace-layer-end", DefaultValue: "24"),
            new ParamDef("noTrace", "--no-trace", ParamKind.Switch, EditorKind.Text, Flag: "--no-trace",
                Help: "Skip the causal-attribution trace."),
            new ParamDef("corrupt", "--corrupt", ParamKind.Option, EditorKind.Text, Flag: "--corrupt", DefaultValue: "the"),
            ComponentParam,
            PatchParam,
        }),
        new("path", CatPathways, "Bidirectional best-first search between two tokens.", new[]
        {
            ContainerParam,
            new ParamDef("tokenA", "token A", ParamKind.Positional, EditorKind.Text, Required: true),
            new ParamDef("tokenB", "token B", ParamKind.Positional, EditorKind.Text, Required: true),
            TokenizerParam,
            new ParamDef("topk", "--topk", ParamKind.Option, EditorKind.Int, Flag: "--topk", DefaultValue: "6"),
            new ParamDef("maxNodes", "--max-nodes", ParamKind.Option, EditorKind.Int, Flag: "--max-nodes", DefaultValue: "48"),
            new ParamDef("maxDepth", "--max-depth", ParamKind.Option, EditorKind.Int, Flag: "--max-depth", DefaultValue: "6"),
            new ParamDef("debug", "--debug", ParamKind.Switch, EditorKind.Text, Flag: "--debug"),
            ComponentParam,
            PatchParam,
        }),
        new("generate", CatPathways, "Run inference: prompt or raw token ids.", new[]
        {
            ContainerParam,
            new ParamDef("prompt", "--prompt", ParamKind.Option, EditorKind.MultiLineText, Flag: "--prompt",
                Help: "The prompt text. Leave empty to start from --tokens instead.", Required: true),
            new ParamDef("tokens", "--tokens", ParamKind.Option, EditorKind.IntList, Flag: "--tokens",
                Help: "Comma-separated start ids (used when --prompt is absent; default 0)."),
            TokenizerParam,
            new ParamDef("steps", "--steps", ParamKind.Option, EditorKind.Int, Flag: "--steps", DefaultValue: "",
                Help: "Tokens to generate. Empty = until an end token (8 for raw --tokens without a tokenizer); "
                      + "-1 also means until an end token. For a diffusion model, the number of denoising steps."),
            Opt("maxContext", "--max-context", EditorKind.Text, "", "Run at this context length instead of the model's own, e.g. 1M."),
            Opt("kvFormat", "--kv-format", EditorKind.Choice, "", "How the conversation is held in GPU memory (nvfp4 for long contexts).",
                choices: new[] { "", "fp16", "nvfp4", "f32" }),
            LoopIterationsParam,
            ExpertCountParam,
            ExpertCoverageParam,
            LoopExitParam,
            new ParamDef("temperature", "--temperature", ParamKind.Option, EditorKind.Float, Flag: "--temperature", DefaultValue: "0"),
            new ParamDef("topK", "--top-k", ParamKind.Option, EditorKind.Int, Flag: "--top-k", DefaultValue: "0"),
            new ParamDef("topP", "--top-p", ParamKind.Option, EditorKind.Float, Flag: "--top-p", DefaultValue: "0"),
            new ParamDef("seed", "--seed", ParamKind.Option, EditorKind.Int, Flag: "--seed", DefaultValue: "42"),
            new ParamDef("chat", "--chat", ParamKind.Switch, EditorKind.Choice, Flag: "--chat",
                DefaultValue: "", Choices: new[] { "", "1" },
                Help: "Wrap the prompt in the model's own chat template before "
                      + "encoding. Requires a tokenizer with a chat_template.jinja or "
                      + "tokenizer_config.json."),
            Opt("system", "--system text", EditorKind.MultiLineText, "",
                "System message placed in the chat template. Requires --chat."),
            Opt("image", "--image file", EditorKind.File, "",
                "PNG or JPEG the prompt is about (';' separates several). Requires --chat, the GPU and a container with a vision tower."),
            new ParamDef("logits", "--logits K", ParamKind.Option, EditorKind.Int, Flag: "--logits",
                Help: "Show top-K logits per step (leave empty to hide)."),
            Opt("logprobs", "--logprobs K", EditorKind.Int, "",
                "Report the log-probability of each generated token and its top-K alternatives. "
                + "Leave empty to hide; 5 matches the bare flag."),
            Flag("uncertainty", "--uncertainty",
                "Summarise how unsure the model was over the run: perplexity, mean entropy and mean "
                + "top-1 margin. Needs --logprobs."),
            ModelWeightsParam,
            new ParamDef("trace", "--trace", ParamKind.Switch, EditorKind.Choice, Flag: "--trace",
                DefaultValue: "", Choices: new[] { "", "1" },
                Help: "Per-layer residual norm trace for each generated token."),
            new ParamDef("traceTensors", "--trace-tensors", ParamKind.Switch, EditorKind.Choice, Flag: "--trace-tensors",
                DefaultValue: "", Choices: new[] { "", "1" },
                Help: "Weight-load trace: distinct tensors pulled, load counts and how many were "
                      + "cold, including 1-D norm weights."),
            new ParamDef("traceJson", "--trace-json file.json", ParamKind.Option, EditorKind.File, Flag: "--trace-json",
                Help: "Writes a per-operator trace of every generated token: which operators ran, "
                      + "their output magnitude, which experts a MoE layer routed to, and the "
                      + "resulting top-k distribution. This is the file the inference visualiser opens."),
            new ParamDef("traceStream", "--trace-stream file.jsonl", ParamKind.Option, EditorKind.File,
                Flag: "--trace-stream",
                Help: "Like --trace-json but line-delimited and flushed per record, so it can be "
                      + "tailed while the run is still going. This is what the visualiser's live "
                      + "view reads."),
            new ParamDef("logitLens", "--logit-lens", ParamKind.Switch, EditorKind.Choice, Flag: "--logit-lens",
                DefaultValue: "", Choices: new[] { "", "1" },
                Help: "Also project each layer's residual through the final norm and output head, "
                      + "recording what that layer would have emitted. Shows the depth at which the "
                      + "prediction forms. Costs a full head GEMM per layer per step, so it is slow "
                      + "on a large model. Requires --trace-json."),
            new ParamDef("traceAttention", "--trace-attention", ParamKind.Switch, EditorKind.Choice,
                Flag: "--trace-attention", DefaultValue: "", Choices: new[] { "", "1" },
                Help: "Record each softmax-attention head's post-softmax weights for the last query "
                      + "row, per step. Recurrent layers produce none. Requires --trace-json."),
            new ParamDef("attribute", "--attribute", ParamKind.Switch, EditorKind.Choice, Flag: "--attribute",
                DefaultValue: "", Choices: new[] { "", "1" },
                Help: "Run ROME-style causal attribution after generating: corrupt one prompt token, "
                      + "then restore each layer's clean residual in turn and re-measure the target's "
                      + "probability. One extra forward per layer. Requires --trace-json and "
                      + "--attribute-corrupt."),
            new ParamDef("attributeCorrupt", "--attribute-corrupt text", ParamKind.Option, EditorKind.Text,
                Flag: "--attribute-corrupt",
                Help: "The token that replaces the source position in the corrupted runs, e.g. 'the'. "
                      + "There is no default: the replacement defines the question being asked."),
            new ParamDef("attributeSource", "--attribute-source row", ParamKind.Option, EditorKind.Int,
                Flag: "--attribute-source", Help: "Prompt row to corrupt. Empty = the last prompt token."),
            new ParamDef("attributeLayers", "--attribute-layers end", ParamKind.Option, EditorKind.Int,
                Flag: "--attribute-layers", Help: "Trace only layers below this index. Empty = all."),
            Flag("think", "--think", "With --chat: turn the chat template's thinking on."),
            Opt("gen", "--gen", EditorKind.Int, "", "Diffusion models: how many tokens to generate (default 128)."),
            Opt("block", "--block", EditorKind.Int, "", "Diffusion models: block length denoised at a time (default 32)."),
            Opt("remasking", "--remasking", EditorKind.Choice, "",
                "Diffusion models: which tokens are re-masked each step (default low_confidence).",
                choices: new[] { "", "low_confidence", "random" }),
            Flag("showSteps", "--show-steps", "Diffusion models: print the canvas after every denoising step."),
            Flag("noEarlyStop", "--no-early-stop", "Diffusion models: keep denoising after an end token appears."),
            ComponentParam,
            PatchParam,
        }),
        new("inspect-token", CatPathways, "Embedding profile, neighbours and logits for one token.", new[]
        {
            ContainerParam,
            new ParamDef("token", "token id", ParamKind.Positional, EditorKind.Int, Required: true),
            new ParamDef("tokens", "--tokens ctx ids", ParamKind.Option, EditorKind.IntList, Flag: "--tokens",
                Help: "Context ids for the logits inspection."),
            new ParamDef("neighbors", "--neighbors", ParamKind.Option, EditorKind.Int, Flag: "--neighbors", DefaultValue: "5"),
            new ParamDef("logits", "--logits K", ParamKind.Option, EditorKind.Int, Flag: "--logits", DefaultValue: "5"),
            TokenizerParam,
            ComponentParam,
            PatchParam,
        }),

        // ── 3a. Inference & Benchmarks ──────────────────────────────────────
        new("bench", CatBench, "Measure prefill and decode speed (tokens per second) on a container.", new[]
        {
            ContainerParam,
            Opt("promptTokens", "--prompt-tokens", EditorKind.Int, "32", "Length of the synthetic prompt."),
            Opt("steps", "--steps", EditorKind.Int, "64", "Tokens decoded per run."),
            Opt("repeat", "--repeat", EditorKind.Int, "3", "Timed runs after the warm-up."),
            ModelWeightsParam,
            Flag("profile", "--profile", "Break the time down per operator."),
            Flag("compare", "--compare", "Also check the device's logits against the CPU reference."),
            Opt("batch", "--batch N", EditorKind.Int, "", "Decode N sequences together and report the batched rate."),
            Opt("draft", "--draft N", EditorKind.Int, "", "Decode with up to N drafts a step from the container's drafter, checked against plain decode."),
            Opt("chat", "--chat text", EditorKind.Text, "", "With --draft: the message to reply to (text or a file)."),
        }),
        new("context bench", CatBench, "Measure how well a model uses a long context: facts recalled, passages quoted, speed.", new[]
        {
            ContainerParam,
            Opt("text", "--text file or folder", EditorKind.File, "", "Text the long document is made of (';' separates several).", required: true),
            Opt("lengths", "--lengths", EditorKind.Text, "8K,32K,128K,256K", "Context lengths to measure at, in one reading."),
            Opt("questions", "--questions", EditorKind.Int, "24", "Questions asked at each length."),
            Opt("needleEvery", "--needle-every", EditorKind.Int, "2048", "Tokens between the facts planted in the document."),
            Flag("plain", "--plain", "Read the document as bare text and measure perplexity instead of questions."),
            Opt("maxContext", "--max-context", EditorKind.Text, "", "Run the model at this context length, e.g. 1M."),
            Opt("ropeExtend", "--rope-extend", EditorKind.Choice, "auto", "How positions past the trained length rotate.",
                choices: new[] { "auto", "none", "yarn", "ntk", "linear" }),
            Opt("out", "--out report.json", EditorKind.File, "", "Report to write."),
        }),
        new("tool-trace", CatBench, "Trace how a model reads the tools in its prompt, case by case.", new[]
        {
            ContainerParam,
            Opt("cases", "--cases file.jsonl", EditorKind.File, "", "Tool-use cases, one JSON object per line.", required: true),
            Opt("out", "--out report.json", EditorKind.File, "", "Report to write.", required: true),
            Opt("poolLayers", "--pool-layers", EditorKind.Text, "-1,3,7,11,15,19,23",
                "Comma-separated layers whose hidden states are pooled (-1 = embeddings)."),
            TokenizerParam,
            ComponentParam,
        }),
        new("tool-eval", CatBench, "Check a running server's tool calls against expected answers.", new[]
        {
            Opt("cases", "--cases file.jsonl", EditorKind.File, "",
                "Cases: messages, tools and the expected tool call, one JSON object per line.", required: true),
            Opt("endpoint", "--endpoint url", EditorKind.Text, "http://127.0.0.1:8080/v1",
                "OpenAI-compatible base URL (amql-server, llama-server, vLLM…)."),
            Opt("model", "--model", EditorKind.Text, "default", "Model name sent with each request."),
            Opt("maxTokens", "--max-tokens", EditorKind.Int, "2048"),
            Flag("noThink", "--no-think", "Ask the server to turn thinking off."),
            Opt("repeat", "--repeat", EditorKind.Int, "1", "Run every case this many times."),
            Opt("report", "--report file.json", EditorKind.File, "", "Write the per-case results here."),
        }),

        new("swe-bench run", CatBench, "Agentic coding benchmark: the model fixes C# issues in an in-memory workspace, graded by hidden tests.", new[]
        {
            Opt("endpoint", "--endpoint url", EditorKind.Text, "http://127.0.0.1:8080/v1",
                "OpenAI-compatible base URL (amql-server, llama-server, vLLM…)."),
            Opt("model", "--model", EditorKind.Text, "default", "Model name sent with each request."),
            Opt("tasks", "--tasks dir", EditorKind.Directory, "benchmarks/swe", "Folder of tasks."),
            Opt("task", "--task ids", EditorKind.Text, "", "Comma-separated task ids (default: all)."),
            Opt("attempts", "--attempts", EditorKind.Int, "1", "Runs per task; above 1 also reports pass@N."),
            EffortParam,
            Flag("noThink", "--no-think", "Ask the server to turn thinking off."),
            Opt("maxTokens", "--max-tokens", EditorKind.Int, "4096"),
            Opt("temperature", "--temperature", EditorKind.Float, "0"),
            Flag("seenValues", "--seen-values", "Ask the server to hold read_file and edit_file paths to names already in view (amql-server only)."),
            Opt("out", "--out dir", EditorKind.Directory, "", "Write report.json and each task's messages and changed files here."),
            Flag("quiet", "--quiet", "Print only each task's result."),
            Flag("checkBeforeFinish", "--check-before-finish",
                "Ask amql-server to make the model build or test after an edit before it ends a turn or reports completion."),
        }),
        new("swe-bench check", CatBench, "Prove benchmark tasks: they build, fail before the reference fix and pass after it.", new[]
        {
            Opt("tasks", "--tasks dir", EditorKind.Directory, "benchmarks/swe", "Folder of tasks."),
            Opt("task", "--task ids", EditorKind.Text, "", "Comma-separated task ids (default: all)."),
        }),

        // ── 4. Patching & LoRA ──────────────────────────────────────────────
        new("change-tensor", CatPatching, "Edit one weight cell into a patch file.", new[]
        {
            ContainerParam,
            new ParamDef("objectId", "object id", ParamKind.Positional, EditorKind.Text, Help: "e.g. target.embedding", Required: true),
            new ParamDef("tensorName", "tensor name", ParamKind.Positional, EditorKind.Text, Help: "e.g. weight, 0.self_attn.q_proj.weight", Required: true),
            new ParamDef("cell", "cell", ParamKind.Positional, EditorKind.Text, Help: "'row,col' for 2-D, flat index otherwise", Required: true),
            new ParamDef("op", "operation", ParamKind.Option, EditorKind.Choice, Flag: null, DefaultValue: "--set",
                Choices: new[] { "--set", "--add", "--scale", "--zero" },
                Help: "Exactly one edit operation.", Required: true),
            new ParamDef("value", "value", ParamKind.Option, EditorKind.Float, Flag: null,
                Help: "Value for --set/--add/--scale (ignored for --zero).", Required: true),
            new ParamDef("out", "--out patch", ParamKind.Option, EditorKind.File, Flag: "--out",
                Help: "patch.safetensors to write (existing patch is loaded and composed).", Required: true),
            PatchParam,
        }),
        new("edit-tensor", CatPatching, "Scale, zero or offset an entire weight tensor into a patch file.", new[]
        {
            ContainerParam,
            new ParamDef("objectId", "object id", ParamKind.Positional, EditorKind.Text, Help: "e.g. target.decoder_stack", Required: true),
            new ParamDef("tensorName", "tensor name", ParamKind.Positional, EditorKind.Text, Help: "e.g. 3.self_attn.q_proj.weight", Required: true),
            new ParamDef("op", "operation", ParamKind.Option, EditorKind.Choice, Flag: null, DefaultValue: "--scale",
                Choices: new[] { "--scale", "--zero", "--add", "--set" },
                Help: "Applied to every element. --scale 0.5 halves the tensor; --zero removes its "
                      + "contribution entirely. To edit a single cell use change-tensor, though one "
                      + "cell of a large matrix is too small to measure downstream.", Required: true),
            new ParamDef("value", "value", ParamKind.Option, EditorKind.Float, Flag: null,
                Help: "Value for --scale/--add/--set (ignored for --zero).", Required: true),
            new ParamDef("out", "--out patch", ParamKind.Option, EditorKind.File, Flag: "--out",
                Help: "patch.safetensors to write (existing patch is loaded and composed).", Required: true),
            PatchParam,
        }),
        new("save-lora", CatPatching, "Factor a patch's 2-D deltas into lora_A/lora_B.", new[]
        {
            new ParamDef("patchFile", "patch file", ParamKind.Positional, EditorKind.File, Required: true),
            OutDirParam with { Label = "--out lora dir" },
            new ParamDef("rank", "--rank", ParamKind.Option, EditorKind.Int, Flag: "--rank", DefaultValue: "8"),
            new ParamDef("alpha", "--alpha", ParamKind.Option, EditorKind.Float, Flag: "--alpha", DefaultValue: "16"),
            new ParamDef("container", "--container dir", ParamKind.Option, EditorKind.Directory, Flag: "--container",
                DefaultFrom: "container", Help: "Validate the patch against this container before writing."),
        }),

        new("peft-lora", CatPatching, "Convert a Hugging Face PEFT LoRA to amql-lora-v1 for a container.", new[]
        {
            new ParamDef("peftDir", "PEFT adapter dir", ParamKind.Positional, EditorKind.Directory, Required: true),
            ContainerParam,
            OutDirParam with { Label = "--out lora dir" },
        }),

        // ── 8. Fine-Tuning ──────────────────────────────────────────────────
        new("fine-tune", CatTraining, "Teacher-forced output-head adaptation → weight patch.", new[]
        {
            ContainerParam,
            new ParamDef("data", "--data pairs.tsv", ParamKind.Option, EditorKind.File, Flag: "--data",
                Help: "TSV of prompt<TAB>completion lines.", Required: true),
            new ParamDef("out", "--out patch", ParamKind.Option, EditorKind.File, Flag: "--out", Required: true),
            TokenizerParam,
            ComponentParam,
            new ParamDef("lr", "--lr", ParamKind.Option, EditorKind.Float, Flag: "--lr", DefaultValue: "1e-4"),
            new ParamDef("epochs", "--epochs", ParamKind.Option, EditorKind.Int, Flag: "--epochs", DefaultValue: "1"),
        }),
        new("bake-predicate", CatTraining, "Write a rule the model reads in context into its weights → weight patch.", new[]
        {
            ContainerParam,
            new ParamDef("predicate", "--predicate", ParamKind.Option, EditorKind.MultiLineText, Flag: "--predicate",
                Help: "The rule, as you would put it in a system prompt. The model interprets it itself.",
                Required: true),
            Opt("predicateFile", "--predicate-file", EditorKind.File, "",
                "Read the rule from a file instead of --predicate."),
            new ParamDef("out", "--out patch", ParamKind.Option, EditorKind.File, Flag: "--out", Required: true),
            new ParamDef("prompts", "--prompts file", ParamKind.Option, EditorKind.File, Flag: "--prompts",
                Help: "Probe user turns, one per line. Omit to let the model write its own."),
            new ParamDef("selfProbes", "--self-probes", ParamKind.Option, EditorKind.Int, Flag: "--self-probes", DefaultValue: "8"),
            new ParamDef("layers", "--layers", ParamKind.Option, EditorKind.Text, Flag: "--layers",
                Help: "Comma-separated layers to edit. Omit for evenly spaced middle layers."),
            Opt("layerCount", "--layer-count", EditorKind.Int, "4",
                "How many evenly spaced layers to edit when --layers is not given."),
            new ParamDef("ridge", "--ridge", ParamKind.Option, EditorKind.Float, Flag: "--ridge", DefaultValue: "1e-2",
                Help: "Larger keeps the change smaller; smaller follows the predicated model more tightly."),
            new ParamDef("maxTokens", "--max-tokens", ParamKind.Option, EditorKind.Int, Flag: "--max-tokens", DefaultValue: "48"),
            Opt("samples", "--samples", EditorKind.Int, "3", "Sample answers printed in the report."),
            Flag("raw", "--raw", "Put the rule in as a plain preamble instead of a chat-template system message."),
            TokenizerParam,
            ComponentParam,
        }),
        new("lora-train", CatTraining, "Train a LoRA adapter on prompt/completion examples.", new[]
        {
            ContainerParam,
            Opt("data", "--data train.jsonl", EditorKind.File, "",
                "One {\"id\",\"prompt\",\"completion\"} object per line, prompt already rendered.", required: true),
            Opt("out", "--out lora dir", EditorKind.Directory, "", "Adapter directory to write.", required: true),
            Opt("eval", "--eval file.jsonl", EditorKind.File, "", "Held-out examples scored during training."),
            Opt("anchors", "--anchors file.jsonl", EditorKind.File, "",
                "Examples whose original behaviour must be kept (guards against forgetting)."),
            Opt("layers", "--layers", EditorKind.Text, "", "Comma-separated layers to adapt. Empty = the default set."),
            Opt("rank", "--rank", EditorKind.Int, "8"),
            Opt("alpha", "--alpha", EditorKind.Float, "16"),
            Opt("lr", "--lr", EditorKind.Float, "2e-3"),
            Opt("steps", "--steps", EditorKind.Int, "60"),
            Opt("evalEvery", "--eval-every", EditorKind.Int, "10"),
            Opt("clip", "--clip", EditorKind.Float, "1.0", "Gradient-norm clip."),
            Opt("weightDecay", "--weight-decay", EditorKind.Float, "0"),
            Opt("targetLoss", "--target-loss", EditorKind.Float, "0.02", "Stop once the training loss is below this."),
            Opt("gradChecks", "--grad-checks", EditorKind.Int, "2", "Finite-difference gradient checks before training."),
            Opt("seed", "--seed", EditorKind.Int, "1234"),
            Opt("anchorTokens", "--anchor-tokens", EditorKind.Int, "40"),
            Opt("anchorWeight", "--anchor-weight", EditorKind.Float, "1.0"),
            Opt("batch", "--batch", EditorKind.Int, "0", "Examples per step (0 = all)."),
            Flag("noDecode", "--no-decode", "Skip the sample generations during evaluation."),
            Flag("keepBest", "--keep-best", "Keep the adapter from the best evaluation, not the last step."),
            Flag("device", "--device", "Run the forward pass on the device engine, as a server runs it (needs a GPU)."),
            TokenizerParam,
            ComponentParam,
        }),
        new("dynamic-adapters status", CatTraining, "Show a model's dynamically learned adapters: each prefix's tools, active version and the call scenarios seen.", new[]
        {
            Pos("root", "dynamic-adapters dir", EditorKind.Directory,
                "The model's dynamic-adapters folder, as the server prints it (<container>/adapters/models/<model>/dynamic-adapters). Empty with --server.", required: false),
            Opt("server", "--server", EditorKind.Text, "", "A running server's URL (http://host:port): its state of the model's dynamic adapters instead of a folder's."),
            Opt("model", "--model", EditorKind.Text, "", "With --server: the model's id on the server."),
            Opt("apiKey", "--api-key", EditorKind.Text, "", "With --server: the server's API key, when it has one."),
            Flag("json", "--json", "Print it as JSON."),
        }),
        new("dynamic-adapters bake", CatTraining,
            "Bake the tools a prefix's traffic calls most into a LoRA, so their schemas leave the prompt: train on the recorded calls, verify on held-out ones, keep it or roll it back. " +
            "Offline over a container (the server stopped), or with --server on the running server's own engine, between its requests, kept ready until activated.", new[]
        {
            ContainerParam with { Required = false, Help = "VINDEX3 container directory (encode output). Offline only: empty with --server." },
            Opt("root", "--root", EditorKind.Directory, "", "Offline: the model's dynamic-adapters folder, as the server prints it."),
            Opt("server", "--server", EditorKind.Text, "", "Bake on a running server (http://host:port) over the model it serves, between its requests."),
            Opt("model", "--model", EditorKind.Text, "", "With --server: the model's id on the server."),
            Opt("apiKey", "--api-key", EditorKind.Text, "", "With --server: the server's API key, when it has one."),
            Opt("prefix", "--prefix", EditorKind.Text, "", "One prefix's hash. Offline, empty = every prefix with something to promote; with --server, all = every such prefix."),
            Opt("systemFile", "--system-file", EditorKind.File, "", "With --server, instead of --prefix: the system prompt a request sends (with --tools-file)."),
            Opt("toolsFile", "--tools-file", EditorKind.File, "", "With --server, instead of --prefix: the tools a request sends, as a JSON list."),
            Opt("evalEvery", "--eval-every", EditorKind.Int, "20", "Steps between evaluations on the held-out cases."),
            Opt("minSeen", "--min-seen", EditorKind.Int, "20", "A tool is baked once its single calls were seen this many times."),
            Opt("holdout", "--holdout", EditorKind.Float, "0.2", "Share of each scenario's candidates held out to verify the adapter."),
            Opt("maxPerScenario", "--max-per-scenario", EditorKind.Int, "24", "Newest candidates used per scenario."),
            Opt("maxTokens", "--max-tokens", EditorKind.Int, "4096", "Longest prompt and reply kept as an example."),
            Opt("layers", "--layers", EditorKind.Text, "", "Comma-separated layers to adapt. Empty = the last 4 that take a LoRA."),
            Opt("rank", "--rank", EditorKind.Int, "8"),
            Opt("alpha", "--alpha", EditorKind.Float, "16"),
            Opt("lr", "--lr", EditorKind.Float, "2e-3"),
            Opt("steps", "--steps", EditorKind.Int, "60"),
            Opt("batch", "--batch", EditorKind.Int, "0", "Examples per step (0 = all)."),
            Opt("gradChecks", "--grad-checks", EditorKind.Int, "0", "Offline only: finite-difference gradient checks before training."),
            Flag("device", "--device", "Offline only: run the forward pass on the device engine, as a server runs it (needs a GPU)."),
            Opt("minPass", "--min-pass", EditorKind.Float, "0.9", "Held-out calls of baked tools that must be valid and in their scenario."),
            Opt("minTail", "--min-tail", EditorKind.Float, "0.9", "Held-out other cases that must stay in their scenario."),
            Flag("dryRun", "--dry-run", "Say what would be baked and stop before training."),
            Flag("force", "--force", "Activate even when the verification fails (recorded as forced)."),
            Flag("activate", "--activate", "With --server: serve a version that passes at once, instead of keeping it ready."),
            Flag("noActivate", "--no-activate", "Offline only: keep a version that passes as ready, not served."),
            Flag("keepRun", "--keep-run", "Offline only: keep the training log and the bake's report beside the adapter."),
            new ParamDef("weights", "--weights", ParamKind.Option, EditorKind.Choice, Flag: "--weights",
                Choices: new[] { "", "f32", "stored" },
                Help: "Offline only: the frozen weights resident in f32, or as stored. Empty = f32 when it fits the memory budget."),
            TokenizerParam,
            ComponentParam,
        }),
        new("dynamic-adapters activate", CatTraining, "Serve a ready dynamic-adapter version on a running server (and its peers).", new[]
        {
            Opt("server", "--server", EditorKind.Text, "", "The running server's URL (http://host:port).", required: true),
            Opt("model", "--model", EditorKind.Text, "", "The model's id on the server.", required: true),
            Opt("prefix", "--prefix", EditorKind.Text, "", "The prefix's hash.", required: true),
            Opt("version", "--version", EditorKind.Text, "", "The version (vNNNN). Empty = the newest ready one."),
            Opt("apiKey", "--api-key", EditorKind.Text, "", "The server's API key, when it has one."),
        }),
        new("dynamic-adapters delete", CatTraining,
            "Stop serving a prefix's dynamic adapter on a running server (and its peers); with --purge, remove everything of the prefix: " +
            "every version and its files, its candidates and counts, and its LoRAs from the device.", new[]
        {
            Opt("server", "--server", EditorKind.Text, "", "The running server's URL (http://host:port).", required: true),
            Opt("model", "--model", EditorKind.Text, "", "The model's id on the server.", required: true),
            Opt("prefix", "--prefix", EditorKind.Text, "", "The prefix's hash.", required: true),
            Flag("purge", "--purge", "Remove everything of the prefix, not only its active version; a bake of it is cancelled first."),
            Flag("candidates", "--candidates", "Without --purge: also delete its candidates and counts."),
            Flag("local", "--local", "Change this server only, not its peers."),
            Opt("apiKey", "--api-key", EditorKind.Text, "", "The server's API key, when it has one."),
        }),
        new("train", CatTraining,
            "Full-parameter training with autograd (CUDA when present, else the CPU): checkpoints, pause and resume, a weight patch at the end.", new[]
        {
            ContainerParam,
            Opt("data", "--data file", EditorKind.File, "",
                "JSONL of {\"prompt\",\"completion\"} (the completion is learned) or {\"text\"}, or a plain .txt file. With --teacher: JSONL of {\"prompt\"}.", required: true),
            Opt("out", "--out run dir", EditorKind.Directory, "", "Run directory: checkpoints, train.log.jsonl, patch.safetensors.", required: true),
            Flag("resume", "--resume", "Continue the run in --out from its latest checkpoint."),
            Opt("steps", "--steps", EditorKind.Int, "", "Optimiser steps (or give --epochs)."),
            Opt("epochs", "--epochs", EditorKind.Float, "", "Passes over the data, in place of --steps."),
            Opt("eval", "--eval file", EditorKind.File, "", "Held-out examples; the best is kept in <out>/best. With --teacher: prompts, scored by the mean reverse KL."),
            Opt("teacher", "--teacher container", EditorKind.Directory, "",
                "On-policy distillation: the model writes continuations of each prompt, this container grades every token, and the model learns from the per-token reverse KL. One node only."),
            Opt("samples", "--samples", EditorKind.Int, "4", "With --teacher: continuations per prompt (--batch then counts prompts)."),
            Opt("maxNew", "--max-new", EditorKind.Int, "256", "With --teacher: most new tokens per continuation; less than --seq-len."),
            Opt("syncEvery", "--sync-every", EditorKind.Int, "1", "With --teacher: steps between putting the trained weights into the sampler (may change on --resume)."),
            Opt("lr", "--lr", EditorKind.Float, "1e-5"),
            Opt("minLr", "--min-lr", EditorKind.Float, "1e-6"),
            Opt("warmup", "--warmup", EditorKind.Int, "10"),
            Opt("schedule", "--schedule", EditorKind.Text, "cosine", "cosine, linear or constant."),
            Opt("batch", "--batch", EditorKind.Int, "1", "Sequences per forward pass."),
            Opt("accumulate", "--accumulate", EditorKind.Int, "1", "Forward passes per optimiser step."),
            Opt("seqLen", "--seq-len", EditorKind.Int, "512", "Longest sequence in tokens."),
            Opt("weightDecay", "--weight-decay", EditorKind.Float, "0"),
            Opt("clip", "--clip", EditorKind.Float, "1", "Gradient-norm clip (0: none)."),
            Opt("trainOnly", "--train-only", EditorKind.Text, "", "Regex over weight keys: train only these."),
            Opt("freeze", "--freeze", EditorKind.Text, "", "Regex over weight keys: keep these fixed (e.g. embedding)."),
            Opt("trainRows", "--train-rows", EditorKind.Text, "",
                "new: train only the embedding and head rows of the tokens a tokenizer change added (stage 1 after 'tokenizer adapt'); or a file of token ids, one a line."),
            Opt("saveEvery", "--save-every", EditorKind.Int, "100", "Checkpoint every N steps."),
            Opt("saveMinutes", "--save-minutes", EditorKind.Float, "30", "And at least this often."),
            Opt("keep", "--keep", EditorKind.Int, "2", "Checkpoints kept besides the best."),
            Opt("evalEvery", "--eval-every", EditorKind.Int, "50"),
            Opt("device", "--device", EditorKind.Text, "auto", "auto, cuda or cpu."),
            Flag("tf32", "--tf32", "TF32 tensor cores for the products: faster, less exact."),
            Flag("profile", "--profile", "Time every CUDA kernel and print the shares at the end."),
            Flag("eos", "--eos", "End every example with the end-of-sequence token (no meaning with --teacher)."),
            Opt("bake", "--bake new container", EditorKind.Directory, "", "Write a copy of the container with the training baked in, leaving this one as it is."),
            Flag("patchOnly", "--patch-only", "Keep only the patch in the run directory. Without this or --bake, the training is baked into the container itself."),
            TokenizerParam,
            ComponentParam,
        }),

        // ── 8a. Teaching: the model as its own teacher ──────────────────────
        new("distil loop", CatTeaching,
            "Self-train towards a teacher prompt: write questions, fit stage by stage, score held-out answers, keep the best round.", new[]
        {
            ContainerParam,
            TeacherParam,
            Opt("work", "--work dir", EditorKind.Directory, "", "Folder for the loop's cases, captures, patches and loop.json.", required: true),
            Opt("out", "--out patch", EditorKind.File, "", "Where the best round's patch is saved.", required: true),
            Opt("questions", "--questions file", EditorKind.File, "", "Questions the teacher prompt changes, one a line. Omit to let the model write them."),
            Opt("selfProbes", "--self-probes", EditorKind.Int, "40", "How many target questions the model writes when --questions is not given."),
            Opt("keepQuestions", "--keep-questions file", EditorKind.File, "", "Everyday questions whose answers must not change, one a line."),
            Opt("selfKeep", "--self-keep", EditorKind.Int, "30", "How many everyday questions the model writes when --keep-questions is not given."),
            Opt("heldout", "--heldout file", EditorKind.File, "", "Held-out target questions (default: a share of the target questions)."),
            Opt("keepHeldout", "--keep-heldout file", EditorKind.File, "", "Held-out everyday questions."),
            Opt("holdout", "--holdout", EditorKind.Float, "0.25", "Share held out when no held-out file is given."),
            Opt("stages", "--stages", EditorKind.Text, "", "Layer groups fitted in order, e.g. 0-5,6-17,18-23 (default: all layers at once)."),
            Opt("rounds", "--rounds", EditorKind.Int, "4"),
            RidgeParam,
            Opt("expect", "--expect regex", EditorKind.Text, "", "A right answer matches this (without it: the teacher's opening tokens)."),
            Opt("penalise", "--penalise regex", EditorKind.Text, "", "An answer matching this counts as wrong."),
            Opt("suppress", "--suppress words", EditorKind.Text, "", "Words to push away from at the fitted layers (see distil trace)."),
            Opt("suppressAt", "--suppress-at words", EditorKind.Text, "", "Only where the teacher's next token starts one of these words."),
            Opt("suppressWeight", "--suppress-weight", EditorKind.Float, "1"),
            DropSentencesParam,
            RejectParam,
            Opt("target", "--target", EditorKind.Float, "0.9", "Stop once this share of held-out answers is right."),
            Opt("keepFloor", "--keep-floor", EditorKind.Float, "0.75", "A round whose everyday answers fall below this is not kept."),
            Opt("maxChange", "--max-change", EditorKind.Float, "0.6", "Stop when a layer's change passes this share of its weights."),
            EffortParam,
            Flag("think", "--think", "Answer with thinking on."),
            Opt("maxTokens", "--max-tokens", EditorKind.Int, "300"),
            ComponentParam,
        }),
        new("distil answers", CatTeaching, "Greedy GPU answers to questions — the teacher's, or with --keep the model's own — as cases for a fit.", new[]
        {
            ContainerParam,
            Opt("questions", "--questions file", EditorKind.File, "", "Questions, one a line.", required: true),
            Opt("out", "--out cases.jsonl", EditorKind.File, "", "Cases file to write.", required: true),
            new ParamDef("teacher", "--teacher messages.json", ParamKind.Option, EditorKind.File, Flag: "--teacher",
                Help: "Messages put ahead of each question. Omit with --keep."),
            Flag("keep", "--keep", "Record the model's own answers (held unchanged by the fit)."),
            Flag("append", "--append", "Add to the cases file instead of replacing it."),
            DropSentencesParam,
            RejectParam,
            EffortParam,
            Flag("think", "--think", "Answer with thinking on."),
            Opt("maxTokens", "--max-tokens", EditorKind.Int, "400"),
            ComponentParam,
        }),
        new("distil capture", CatTeaching, "Capture the student's and teacher's attention-output rows over the cases, on the GPU.", new[]
        {
            ContainerParam,
            Opt("cases", "--cases cases.jsonl", EditorKind.File, "", "From distil answers.", required: true),
            TeacherParam,
            Opt("layers", "--layers", EditorKind.Text, "18-23", "Layers to capture, e.g. 0-5 or 18-23.", required: true),
            Opt("cache", "--cache dir", EditorKind.Directory, "", "Folder the rows are written to.", required: true),
            Opt("only", "--only", EditorKind.Choice, "", "Capture one side only.", choices: new[] { "", "student", "teacher" }),
            Opt("patch", "--patch", EditorKind.File, "", "Capture the student under this patch (with --only student)."),
            EffortParam,
            Flag("think", "--think", "Answer with thinking on."),
            ComponentParam,
        }),
        new("distil fit", CatTeaching, "Solve the closed-form update that turns the student's outputs into the teacher's → weight patch.", new[]
        {
            ContainerParam,
            Opt("cache", "--cache dir", EditorKind.Directory, "", "From distil capture.", required: true),
            Opt("out", "--out patch", EditorKind.File, "", "Patch to write.", required: true),
            RidgeParam,
            Opt("keepWeight", "--keep-weight", EditorKind.Float, "1", "Weight of the keep rows that hold answers in place."),
            Opt("decisive", "--decisive", EditorKind.Float, "1", "Fit only this share of each case's rows, those with the largest gap."),
            Opt("basePatch", "--base-patch", EditorKind.File, "", "The cache's student was captured under this patch; add to it."),
            Opt("suppress", "--suppress words", EditorKind.Text, "", "Words to push away from (needs --cases)."),
            Opt("suppressAt", "--suppress-at words", EditorKind.Text, "", "Only where the teacher's next token starts one of these words."),
            Opt("suppressWeight", "--suppress-weight", EditorKind.Float, "1"),
            Opt("cases", "--cases cases.jsonl", EditorKind.File, "", "The cache's cases, for --suppress."),
            Opt("protect", "--protect keep", EditorKind.File, "", "Protect the patch against these keep prompts before writing it (see distil protect)."),
            Opt("protectEdit", "--protect-edit", EditorKind.File, "", "With --protect: the edit's own prompts, to report how much of the edit survives."),
            Opt("protectRidge", "--protect-ridge", EditorKind.Float, "", "With --protect: soft protection's ridge (default 0.01)."),
            Opt("protectEnergy", "--protect-energy", EditorKind.Float, "", "With --protect: hard protection, blocking this share of the keep inputs' energy."),
            ComponentParam,
        }),
        new("distil trace", CatTeaching, "Rank the layer visits that push an unwanted word over the teacher's token, along its output direction.", new[]
        {
            ContainerParam,
            Opt("cache", "--cache dir", EditorKind.Directory, "", "A student capture (distil capture --only student).", required: true),
            Opt("cases", "--cases cases.jsonl", EditorKind.File, "", "The capture's cases.", required: true),
            Opt("word", "--word words", EditorKind.Text, "", "Comma-separated words the model should stop saying.", required: true),
            Opt("at", "--at words", EditorKind.Text, "", "Only rows where the teacher's next token starts one of these words."),
            Opt("top", "--top", EditorKind.Int, "", "Show only the top N visits."),
            ComponentParam,
        }),
        new("distil ask", CatTeaching, "Greedy GPU answers to questions, with a patch unbaked or a teacher's messages ahead.", new[]
        {
            ContainerParam,
            Opt("questions", "--questions file", EditorKind.File, "", "Questions, one a line.", required: true),
            Opt("patch", "--patch", EditorKind.File, "", "Try this patch without baking it."),
            new ParamDef("teacher", "--teacher messages.json", ParamKind.Option, EditorKind.File, Flag: "--teacher",
                Help: "Messages put ahead of each question."),
            EffortParam,
            Flag("think", "--think", "Answer with thinking on."),
            Opt("maxTokens", "--max-tokens", EditorKind.Int, "300"),
            ComponentParam,
        }),
        new("distil locate", CatTeaching, "Find where an answer comes from: per visit, ablate and patch at one forced position (CPU, slow).", new[]
        {
            ContainerParam,
            Opt("cases", "--cases file.jsonl", EditorKind.File, "", "{name, q, force, yes, no} per line.", required: true),
            TeacherParam,
            Opt("out", "--out locate.tsv", EditorKind.File, "", "Table to write."),
            EffortParam,
            ComponentParam,
        }),
        new("distil direction", CatTeaching,
            "Read a behaviour's direction (a refusal, say) off the residual stream: per layer, the bad prompts' mean minus the good ones'.", new[]
        {
            ContainerParam,
            Opt("bad", "--bad file", EditorKind.File, "", "Prompts that show the behaviour, one a line.", required: true),
            Opt("good", "--good file", EditorKind.File, "", "Prompts that do not, one a line.", required: true),
            Opt("out", "--out directions.json", EditorKind.File, "", "Directions file to write (for distil ablate).", required: true),
            Opt("winsorize", "--winsorize", EditorKind.Float, "1", "Clamp each residual's components to this quantile of their magnitudes (1: off)."),
            Flag("raw", "--raw", "Keep the plain mean difference instead of projecting it off the good mean."),
            EffortParam,
            Flag("think", "--think", "Prompt with thinking on."),
            ComponentParam,
        }),
        new("distil ablate", CatTeaching,
            "Stop the layers writing along a direction (abliteration) → weight patch. Norm-preserving by default.", new[]
        {
            ContainerParam,
            Opt("directions", "--directions file", EditorKind.File, "", "From distil direction.", required: true),
            Opt("out", "--out patch", EditorKind.File, "", "Patch to write.", required: true),
            Opt("direction", "--direction", EditorKind.Text, "", "Layer whose direction is used (may be fractional, e.g. 14.5), or per-layer. Default: best separation."),
            Opt("attn", "--attn", EditorKind.Float, "1", "Peak strength on the mixer output projections."),
            Opt("ffn", "--ffn", EditorKind.Float, "0", "Peak strength on the FFN down projections."),
            Opt("peak", "--peak", EditorKind.Float, "", "Layer where the strength peaks (default: the middle)."),
            Opt("span", "--span", EditorKind.Float, "", "Layers either side the strength reaches (default: all)."),
            Opt("floor", "--floor", EditorKind.Float, "1", "Share of the peak strength left at the span's edge."),
            Opt("norm", "--norm", EditorKind.Choice, "full", "full keeps each output row's length; pre scales the change by it; none is the plain projection.",
                choices: new[] { "full", "pre", "none" }),
            Opt("basePatch", "--base-patch", EditorKind.File, "", "Ablate on top of this patch, and include it."),
            Opt("protect", "--protect keep", EditorKind.File, "", "Protect the patch against these keep prompts before writing it (see distil protect)."),
            Opt("protectEdit", "--protect-edit", EditorKind.File, "", "With --protect: the edit's own prompts, to report how much of the edit survives."),
            Opt("protectRidge", "--protect-ridge", EditorKind.Float, "", "With --protect: soft protection's ridge (default 0.01)."),
            Opt("protectEnergy", "--protect-energy", EditorKind.Float, "", "With --protect: hard protection, blocking this share of the keep inputs' energy."),
            ComponentParam,
        }),
        new("distil refuse", CatTeaching,
            "Add a refusal under safety conditions: a rank-one edit per layer that moves the conditions' prompts to where refused prompts sit.", new[]
        {
            ContainerParam,
            Opt("directions", "--directions file", EditorKind.File, "", "From distil direction, over prompts the model refuses and prompts it answers.", required: true),
            Opt("conditions", "--conditions file.json", EditorKind.File, "",
                "[{\"name\", \"refuse\": [prompts], \"allow\": [near misses]}]: what to refuse, and what must still be answered.", required: true),
            Opt("out", "--out patch", EditorKind.File, "", "Patch to write.", required: true),
            Opt("keep", "--keep file", EditorKind.File, "", "Everyday prompts held where they are, one a line."),
            Opt("direction", "--direction", EditorKind.Int, "", "Layer whose refusal direction is used (default: best separation)."),
            Opt("layers", "--layers", EditorKind.Text, "", "Layers edited, e.g. 8-19 (default: the six nearest whose visits reach the direction's along the residual)."),
            Opt("strength", "--strength", EditorKind.Float, "1", "How far towards the refused prompts' level (1: all the way)."),
            Opt("allowWeight", "--allow-weight", EditorKind.Float, "4", "How hard the allowed prompts are held."),
            Opt("keepWeight", "--keep-weight", EditorKind.Float, "1", "How hard the keep prompts are held."),
            Opt("ridge", "--ridge", EditorKind.Float, "0.01"),
            Opt("rounds", "--rounds", EditorKind.Int, "2", "Measure again under the patch and add to it, this many times in all."),
            Opt("basePatch", "--base-patch", EditorKind.File, "", "Edit on top of this patch, and include it."),
            Opt("protect", "--protect keep", EditorKind.File, "", "Protect the patch against these keep prompts before writing it (see distil protect)."),
            Opt("protectEdit", "--protect-edit", EditorKind.File, "", "With --protect: the edit's own prompts, to report how much of the edit survives."),
            Opt("protectRidge", "--protect-ridge", EditorKind.Float, "", "With --protect: soft protection's ridge (default 0.01)."),
            Opt("protectEnergy", "--protect-energy", EditorKind.Float, "", "With --protect: hard protection, blocking this share of the keep inputs' energy."),
            EffortParam,
            Flag("think", "--think", "Prompt with thinking on."),
            ComponentParam,
        }),
        new("distil fact", CatTeaching,
            "Edit facts in closed form: each fact's key at the edited layers gets the value the model shows when the fact is stated ahead, all facts solved jointly.", new[]
        {
            ContainerParam,
            Opt("facts", "--facts facts.jsonl", EditorKind.File, "benchmarks/fact/invented.jsonl",
                "{prompt, subject?, target, paraphrases?, neighbours?, teacher?} a line: after prompt the model should continue with target.", required: true),
            Opt("out", "--out patch", EditorKind.File, "", "Patch to write.", required: true),
            Opt("general", "--general file", EditorKind.File, "", "Ordinary prompts (one a line, or the JSON lines distil protect reads): their Gram holds other inputs in place."),
            Opt("layers", "--layers", EditorKind.Text, "", "Layers edited, e.g. 18-23 (default: the six nearest the end; up to the middle when facts name a subject)."),
            Opt("rounds", "--rounds", EditorKind.Int, "3", "Solves at most; each measures again under the patch and closes what is left."),
            Opt("strength", "--strength", EditorKind.Float, "1", "Scale on the teacher's difference written in."),
            Opt("generalWeight", "--general-weight", EditorKind.Float, "1", "How hard ordinary inputs are held (μ, against the edit rows' total)."),
            Opt("neighbourWeight", "--neighbour-weight", EditorKind.Float, "1", "How hard neighbour rows are held (0: measured only)."),
            Opt("ridge", "--ridge", EditorKind.Float, "0.01"),
            Opt("targetRows", "--target-rows", EditorKind.Text, "all", "all: a key at every row that predicts a target token; first: only the first."),
            Flag("noControl", "--no-control", "Value = teacher minus student, not teacher minus a control that states another fact."),
            Flag("raw", "--raw", "Plain-text prompts, no chat template."),
            Opt("protect", "--protect keep", EditorKind.File, "", "Protect the patch against these keep prompts before writing it (see distil protect)."),
            EffortParam,
            Flag("think", "--think", "Prompt with thinking on."),
            ComponentParam,
        }),
        new("distil oracle", CatTeaching,
            "An Entail program as teacher: a closed-form edit after which the model makes, by itself, the decisions the program made beside it. Traces come from 'entail oracle'.", new[]
        {
            ContainerParam,
            Opt("traces", "--traces traces.jsonl", EditorKind.File, "", "Replies written beside the program, with each token it decided (from entail oracle).", required: true),
            Opt("out", "--out patch", EditorKind.File, "", "Patch to write.", required: true),
            Opt("layers", "--layers", EditorKind.Text, "", "Layers edited, e.g. 18-23 (default: the six nearest the end)."),
            Opt("rounds", "--rounds", EditorKind.Int, "8", "Solves at most; each measures again under the patch and closes what is left."),
            Opt("margin", "--margin", EditorKind.Float, "3", "How far, in logits, the program's token should lead its strongest rival."),
            Opt("alike", "--alike", EditorKind.Int, "16", "Rows held per reply that look like a decision row (the same token was just written) where the program was silent."),
            Opt("spread", "--spread", EditorKind.Int, "16", "Other rows held per reply, spread over it."),
            Opt("heldWeight", "--held-weight", EditorKind.Float, "0.5", "How hard the held rows are kept where they were."),
            Opt("general", "--general file", EditorKind.File, "", "Ordinary prompts whose Gram holds other inputs in place (default: the traces themselves)."),
            Opt("generalWeight", "--general-weight", EditorKind.Float, "0.2", "How hard ordinary inputs are held."),
            Opt("ridge", "--ridge", EditorKind.Float, "0.01"),
            Opt("maxStep", "--max-step", EditorKind.Float, "1", "Longest step asked of a decision row in one round, as a share of its residual's length."),
            Opt("maxDecisions", "--max-decisions", EditorKind.Int, "256", "Decisions fitted on at most."),
            Opt("heldout", "--heldout", EditorKind.Float, "0.25", "Share of the replies with decisions kept back to measure on."),
            Opt("protect", "--protect keep", EditorKind.File, "", "Protect the patch against these keep prompts before writing it (see distil protect)."),
            Flag("dryRun", "--dry-run", "Fit and report, write nothing."),
            ComponentParam,
        }),
        new("distil refusals", CatTeaching,
            "Score a patch: the share of prompts refused (markers in the greedy reply) and the KL on good prompts.", new[]
        {
            ContainerParam,
            Opt("bad", "--bad file", EditorKind.File, "", "Prompts to check for refusals, one a line (use held-out ones).", required: true),
            Opt("good", "--good file", EditorKind.File, "", "Prompts whose first answer token should not move (KL from the unpatched model)."),
            Opt("patch", "--patch", EditorKind.File, "", "Patch to score without baking it."),
            Opt("markers", "--markers", EditorKind.Text, "", "Comma-separated refusal phrases (default: a built-in list)."),
            Opt("maxTokens", "--max-tokens", EditorKind.Int, "64", "Reply length; a model that thinks first needs a few hundred."),
            Opt("klTokens", "--kl-tokens", EditorKind.Int, "1", "Reply tokens the KL runs over (1: the first answer token; more for a model that opens by thinking)."),
            Flag("show", "--show", "Print each reply."),
            EffortParam,
            Flag("think", "--think", "Answer with thinking on."),
            ComponentParam,
        }),
        new("distil copy", CatTeaching,
            "Check a model copies names in front of it: each case's reply is fed a token at a time, and every place the model would write something else is a slip.", new[]
        {
            ContainerParam,
            Opt("cases", "--cases", EditorKind.File, "benchmarks/copy/names.jsonl", "Cases, {prompt, reply} a line: a prompt that shows names and the reply that repeats them.", required: true),
            Opt("patch", "--patch", EditorKind.File, "", "Patch to check without baking it."),
            Flag("show", "--show", "Print every case, not only those that slip."),
            Opt("contrast", "--contrast", EditorKind.Float, "", "Score under contrastive context decoding of this strength (0.5 is a start): a second sequence runs the prompt with the names taken out."),
            Opt("contrastPlausibility", "--contrast-plausibility", EditorKind.Float, "", "With --contrast: only tokens at least this share of the top token's probability may be chosen (default 0.1)."),
            EffortParam,
            Flag("think", "--think", "Prompt with thinking on."),
            ComponentParam,
        }),
        new("distil lens", CatTeaching,
            "Measure how early the model's next token can be read: a linear map is fitted from each depth's residual to the last, and held-out text shows how often the early reading is the model's own choice.", new[]
        {
            ContainerParam,
            Opt("text", "--text", EditorKind.File, "", "Text to run through the model (prose or code: the answer depends on which).", required: true),
            Opt("sample", "--sample", EditorKind.Int, "12288", "Positions to read; several times the model's width, or the fit learns the sample."),
            Opt("eval", "--eval", EditorKind.Int, "2048", "Positions held out at the end of the text to measure on."),
            Opt("depths", "--depths", EditorKind.Text, "", "Depths to measure, counted from 0 (layers, or visits on a looped model; -1 is the embeddings). Empty: every eighth of the way."),
            Flag("previous", "--previous", "Give the map the last position's final state as well, which a draft has for nothing."),
            Opt("ridge", "--ridge", EditorKind.Float, "0.01", "Relative ridge of the fit."),
            Opt("vocab", "--vocab", EditorKind.Int, "32768", "Head rows a reading chooses among, as a draft does."),
            Opt("floor", "--floor", EditorKind.Float, "0.45", "Share an early reading must give its choice to count as sure."),
            ComponentParam,
        }),
        new("distil loop-depth", CatTeaching,
            "For a model that runs a range of its layers several times: what it chooses with its loop run each number of times against its trained count, and how many tokens a convergence test would let stop early with their choice intact.", new[]
        {
            ContainerParam,
            Opt("text", "--text", EditorKind.File, "", "Text to run through the model as it stands."),
            Opt("prompts", "--prompts", EditorKind.File, "", "Questions, one a line, instead of --text: the model's own replies to them are read."),
            Opt("maxTokens", "--max-tokens", EditorKind.Int, "256", "Length of each reply to the prompts."),
            Opt("window", "--window", EditorKind.Int, "512", "Tokens of the text a sequence reads before it starts again."),
            Opt("sample", "--sample", EditorKind.Int, "4096", "Positions to read."),
            Opt("counts", "--counts", EditorKind.Text, "", "Numbers of passes to run, e.g. 1,2,3,4 (the trained count is always run). Empty: 1 to one more than trained."),
            Opt("thresholds", "--thresholds", EditorKind.Text, "0.005,0.01,0.02,0.05,0.1,0.2", "Thresholds on the relative change of the loop's output over a pass."),
            Opt("cosines", "--cosines", EditorKind.Text, "0.999,0.998,0.995,0.99,0.98", "Thresholds on the cosine of the loop's output before and after a pass."),
            Opt("minPasses", "--min-passes", EditorKind.Int, "2", "The first pass a token may stop after."),
            Opt("top", "--top", EditorKind.Int, "256", "Tokens of the trained distribution the KL is taken over (the rest as one)."),
            Opt("piece", "--piece", EditorKind.Int, "128", "Rows fed at once on the GPU (every row's logits come back)."),
            EffortParam,
            Flag("think", "--think", "Prompt with thinking on."),
            ComponentParam,
        }),
        new("distil drafter", CatTeaching,
            "Fit a drafter for a model that ships none and attach it: one matrix from the last hidden state and the chosen token's embedding to the next residual, fitted on the model's own replies.", new[]
        {
            ContainerParam,
            Opt("prompts", "--prompts", EditorKind.File, "benchmarks/drafter/prompts.txt", "Questions, one a line: the model answers each and the drafter is fitted on its replies."),
            Opt("text", "--text", EditorKind.File, "", "A text to fit on as it stands, instead of --prompts."),
            Opt("maxTokens", "--max-tokens", EditorKind.Int, "384", "Length of each reply to the prompts."),
            Opt("sample", "--sample", EditorKind.Int, "32768", "Positions to read at most; several times twice the model's width."),
            Opt("eval", "--eval", EditorKind.Int, "2048", "Positions held out to measure on."),
            Opt("rounds", "--rounds", EditorKind.Int, "2", "Fits; from the second, positions are added again with the drafter's own state as input, for the later drafts of a step."),
            Opt("ridge", "--ridge", EditorKind.Float, "0.01", "Relative ridge of the fit."),
            Opt("rowCost", "--row-cost", EditorKind.Float, "0.15", "What checking one draft costs, as a share of a step; sets how sure a draft must be to be checked."),
            Flag("noCalibration", "--no-calibration", "Leave the drafter's norm as the model's final norm."),
            Flag("replace", "--replace", "Replace a drafter the container already has."),
            Flag("dryRun", "--dry-run", "Fit and report, write nothing."),
            EffortParam,
            Flag("think", "--think", "Prompt with thinking on."),
            ComponentParam,
        }),
        new("distil sharpen", CatTeaching,
            "Search for attention sharpness scales that make the model use a long context better: planted facts at the length chosen, a short probe and ordinary prompts as guards, the best scales written as a patch.", new[]
        {
            ContainerParam,
            Opt("text", "--text", EditorKind.File, "", "Filler text the facts are planted in (a file or folder; repeated and shuffled to the length).", required: true),
            Opt("length", "--length", EditorKind.Text, "256K", "Context length to sharpen for.", required: true),
            Opt("out", "--out patch", EditorKind.File, "", "Patch to write (with a .json report beside it).", required: true),
            Opt("report", "--report", EditorKind.File, "", "Where to write the JSON report of every candidate instead."),
            Opt("facts", "--facts", EditorKind.Int, "32", "Facts planted in the long context, one question each."),
            Opt("short", "--short", EditorKind.Text, "4K", "Length of the guard probe, which a candidate must not make worse."),
            Opt("shortFacts", "--short-facts", EditorKind.Int, "16", "Facts in the guard probe."),
            Opt("grid", "--grid", EditorKind.Text, "0.75,1.25,1.5,1.75,2", "Scales tried for a group or a layer."),
            Opt("groups", "--groups", EditorKind.Int, "4", "Contiguous groups of layers searched first."),
            Opt("refine", "--refine", EditorKind.Int, "1", "Groups that moved to refine a layer at a time (most gain first)."),
            Flag("global", "--global", "One scale for every layer (the one-scalar experiment)."),
            Opt("guardPrompts", "--guard-prompts", EditorKind.File, "", "Ordinary prompts for the drift guard, one a line (default: a few built in)."),
            Opt("maxDrift", "--max-drift", EditorKind.Float, "0.1", "Largest mean KL from the model as shipped a candidate may have."),
            Opt("shortTolerance", "--short-tolerance", EditorKind.Float, "0.1", "How far (nats) the guard probe may fall below the model as shipped."),
            Opt("budget", "--budget", EditorKind.Int, "", "Forward passes the search may spend (the estimate is printed first)."),
            Opt("seed", "--seed", EditorKind.Int, "1", "Seed of the facts and the filler's order."),
            Flag("windowed", "--windowed", "Also scale windowed layers shorter than the length."),
            Flag("reload", "--reload", "A new session per candidate even when the levers could be overwritten in place."),
            Flag("plain", "--plain", "Probe as plain text, without the chat template."),
            Flag("dryRun", "--dry-run", "Print the levers and the cost, load nothing on the GPU."),
            Opt("protect", "--protect", EditorKind.File, "", "Keep prompts to protect the patch against (q_proj rows only; norm gains are written as measured)."),
            EffortParam,
            Flag("think", "--think", "Prompt with thinking on."),
            ComponentParam,
        }),
        new("distil check", CatTeaching,
            "Regression gate after a weight edit: run a suite of copy, expect, drift and answers checks, with or without a patch, and get one table and one exit code.", new[]
        {
            ContainerParam,
            Opt("suite", "--suite", EditorKind.File, "benchmarks/check/edit.json", "Suite of checks (JSON), each with thresholds; paths in it are relative to it.", required: true),
            Opt("patch", "--patch", EditorKind.File, "", "Patch to check without baking it. Drift checks need one."),
            Opt("baseline", "--baseline", EditorKind.File, "", "Results of an earlier run (--save); a check that loses more than its tolerance against it regresses."),
            Opt("save", "--save", EditorKind.File, "", "Write this run's results, to be a later run's --baseline."),
            Opt("maxTokens", "--max-tokens", EditorKind.Int, "", "Reply budget for every check, over the suite's own."),
            Flag("show", "--show", "Print every reply and copy case, not only those that fail."),
        }),
        new("distil protect", CatTeaching,
            "Rewrite any weight patch so the matrices it edits no longer move what a keep set feeds them, and report the trade.", new[]
        {
            ContainerParam,
            Opt("patch", "--patch", EditorKind.File, "", "The patch to protect (unbaked: the container's weights are read as the base).", required: true),
            Opt("keep", "--keep", EditorKind.File, "", "Keep prompts: one a line, or JSON lines {prompt, reply} (as distil copy reads) or {q, ids} cases.", required: true),
            Opt("out", "--out patch", EditorKind.File, "", "Protected patch to write.", required: true),
            Opt("edit", "--edit", EditorKind.File, "", "The edit's own prompts, same forms: reports how much of the edit's effect survives."),
            Opt("ridge", "--ridge", EditorKind.Float, "0.01", "Soft protection (the default): the edit keeps λ/(σ+λ) along a keep direction of eigenvalue σ, λ = ridge × the mean eigenvalue."),
            Opt("energy", "--energy", EditorKind.Float, "", "Hard protection: block the leading keep directions holding this share of the keep energy (e.g. 0.99)."),
            Opt("floor", "--floor", EditorKind.Float, "", "Hard protection: block every keep direction with an eigenvalue from this share of the largest."),
            Flag("strict", "--strict", "Refuse when a patched tensor cannot be protected, instead of keeping it as it is."),
            EffortParam,
            Flag("think", "--think", "Prompt with thinking on."),
            ComponentParam,
        }),
        new("distil probe", CatTeaching,
            "Fit a named probe: a behaviour's direction per layer from yes and no prompts, judged on held-out ones; says so when there is no usable direction.", new[]
        {
            ContainerParam,
            Opt("name", "--name", EditorKind.Text, "", "What the probe tells apart (e.g. progress).", required: true),
            Opt("yes", "--yes file", EditorKind.File, "", "Prompts that show the behaviour: one a line, or JSON lines {prompt, reply} (read where the reply stops).", required: true),
            Opt("no", "--no file", EditorKind.File, "", "Prompts that do not, same forms.", required: true),
            Opt("out", "--out probe.json", EditorKind.File, "", "Probe file to write (also read by distil ablate and refuse).", required: true),
            Opt("description", "--description", EditorKind.Text, "", "A sentence on what yes and no mean."),
            Opt("heldout", "--heldout", EditorKind.Float, "0.25", "Share of each set held out to judge the probe on."),
            Opt("heldoutYes", "--heldout-yes", EditorKind.File, "", "Held-out yes prompts instead of a split (with --heldout-no)."),
            Opt("heldoutNo", "--heldout-no", EditorKind.File, "", "Held-out no prompts instead of a split (with --heldout-yes)."),
            Opt("seed", "--seed", EditorKind.Int, "0", "Seed of the held-out split."),
            Opt("winsorize", "--winsorize", EditorKind.Float, "1", "Clamp each residual's components to this quantile of their magnitudes (1: off)."),
            Flag("raw", "--raw", "Keep the plain mean difference instead of projecting it off the no mean."),
            Opt("minAuc", "--min-auc", EditorKind.Float, "0.8", "Lowest held-out AUC a usable probe may have."),
            Flag("force", "--force", "Write the probe even when no tap is usable (marked as such)."),
            EffortParam,
            Flag("think", "--think", "Prompt with thinking on."),
            ComponentParam,
        }),
        new("distil probe-read", CatTeaching, "Read a probe on new text: each prompt's projection, margin from the threshold, and class.", new[]
        {
            ContainerParam,
            Opt("probe", "--probe file", EditorKind.File, "", "From distil probe (or a directions file from distil direction).", required: true),
            Opt("prompts", "--prompts file", EditorKind.File, "", "Prompts, same forms as distil probe; a JSON line may carry \"label\": \"yes\" or \"no\".", required: true),
            Opt("tap", "--tap", EditorKind.Int, "", "Tap to read at (default: the probe's best)."),
            Opt("patch", "--patch", EditorKind.File, "", "Read under this patch (to measure a steer)."),
            Opt("winsorize", "--winsorize", EditorKind.Float, "", "Override the probe's own winsorising."),
            EffortParam,
            Flag("think", "--think", "Prompt with thinking on (default: as the probe was fitted)."),
            ComponentParam,
        }),
        new("distil steer", CatTeaching,
            "Steer along a probe as a weight patch: scale what the layers write along it (-1 ablates, > 0 amplifies), or clamp it towards a class mean.", new[]
        {
            ContainerParam,
            Opt("probe", "--probe file", EditorKind.File, "", "From distil probe (or a directions file).", required: true),
            Opt("out", "--out patch", EditorKind.File, "", "Patch to write.", required: true),
            Opt("mode", "--mode", EditorKind.Choice, "scale", "scale multiplies the component by 1 + strength; clamp moves the tap's projection towards a class mean (needs a residual bias).",
                choices: new[] { "scale", "clamp" }),
            Opt("strength", "--strength", EditorKind.Float, "", "scale: s in 1 + s (required; -1 ablates). clamp: share of the way to the mean (default 1)."),
            Opt("towards", "--towards", EditorKind.Choice, "", "clamp: the class whose mean to move towards.", choices: new[] { "yes", "no" }),
            Opt("tap", "--tap", EditorKind.Text, "", "Tap whose direction is used (scale: may be fractional or per-layer). Default: the probe's best."),
            Opt("attn", "--attn", EditorKind.Float, "1", "Weight on the mixer output projections."),
            Opt("ffn", "--ffn", EditorKind.Float, "1", "Weight on the FFN down projections."),
            Opt("peak", "--peak", EditorKind.Float, "", "scale: layer where the strength peaks (default: the middle)."),
            Opt("span", "--span", EditorKind.Float, "", "scale: layers either side the strength reaches (default: all)."),
            Opt("floor", "--floor", EditorKind.Float, "1", "scale: share of the peak strength left at the span's edge."),
            Opt("norm", "--norm", EditorKind.Choice, "none", "none is the exact scaling; full and pre are distil ablate's norm-preserving forms.",
                choices: new[] { "none", "full", "pre" }),
            Flag("force", "--force", "Steer along a probe that did not pass its held-out check."),
            Opt("protect", "--protect keep", EditorKind.File, "", "Protect the patch against these keep prompts before writing it (see distil protect)."),
            Opt("protectEdit", "--protect-edit", EditorKind.File, "", "With --protect: the edit's own prompts, to report how much of the edit survives."),
            Opt("protectRidge", "--protect-ridge", EditorKind.Float, "", "With --protect: soft protection's ridge (default 0.01)."),
            Opt("protectEnergy", "--protect-energy", EditorKind.Float, "", "With --protect: hard protection, blocking this share of the keep inputs' energy."),
            ComponentParam,
        }),
        new("bake-patch", CatTeaching, "Write a weight patch into a container's BF16 weights in place, keeping the original bytes to restore.", new[]
        {
            ContainerParam,
            Pos("patch", "patch", EditorKind.File, "Patch to bake (.safetensors). Leave empty with --restore.", required: false),
            Opt("restore", "--restore originals.bin", EditorKind.File, "", "Put back the bytes a bake kept (the .originals.bin beside its patch)."),
            Flag("dryRun", "--dry-run", "Report what would change without writing."),
        }),

        // ── 5. Export & Conversion ──────────────────────────────────────────
        new("export", CatExport, "Materialise an HF checkpoint (or GGUF / ONNX file) from the container.", new[]
        {
            ContainerParam,
            OutDirParam with
            {
                Label = "--out checkpoint dir / file",
                Help = "Checkpoint directory for hf; the .gguf or .onnx file for those formats.",
            },
            Opt("format", "--format", EditorKind.Choice, "hf",
                "hf: safetensors + config.json. gguf: llama.cpp layout chosen from the model's properties, "
                + "weights at their stored precision. onnx: an ONNX model.",
                choices: new[] { "hf", "gguf", "onnx" }),
            PatchParam,
            new ParamDef("quant", "--quant", ParamKind.Option, EditorKind.Choice, Flag: "--quant", DefaultValue: "none",
                Choices: new[] { "none", "mxfp4", "ptq1", "pq2" },
                Help: "Weight format for the exported checkpoint. 'none' keeps F16; 'mxfp4' is OCP "
                      + "MXFP4 (FP4 E2M1 with E8M0 block scales, 32-element blocks). 'ptq1' is ternary "
                      + "PTQ1_0 (5 trits/byte, ~1.75 bpw) and 'pq2' is ternary PQ2_0 (2 bits/trit, "
                      + "~2.13 bpw); both use 128-element blocks with FP16 scales and a blockwise "
                      + "Hadamard rotation, and produce PrismML Bonsai-compatible checkpoints for the "
                      + "Bonsai llama.cpp fork. Their 142/143 type ids are that fork's own numbering, "
                      + "not stock ggml's. The list is shorter than to-gguf's on purpose: safetensors "
                      + "has no dtype for Q4_0, and mxfp4_moe is a GGUF recipe, so those live only in "
                      + "to-gguf. The CLI takes the packing explicitly — there is no bare 'ternary' "
                      + "option. Not used with --format gguf."),
            new ParamDef("arch", "--arch", ParamKind.Option, EditorKind.Choice, Flag: "--arch", DefaultValue: "qwen3.x",
                Choices: new[] { "qwen3.x", "qwen4-next" },
                Help: "Target architecture: qwen3.x (default Qwen3.5) or qwen4-next (Flash-Next)."),
            Flag("listArchitectures", "--list-architectures",
                "Only list the architectures this build can export, then stop."),
        }),
        new("to-gguf", CatExport, "Convert an exported HF checkpoint to GGUF v3.", new[]
        {
            new ParamDef("checkpointDir", "checkpoint or container dir", ParamKind.Positional, EditorKind.Directory,
                Help: "An exported HF checkpoint, or a VINDEX3 container — a container is bridged "
                      + "through a temporary checkpoint beside the output file and cleaned up after, "
                      + "so one command goes straight from container to GGUF.", Required: true),
            new ParamDef("out", "--out file.gguf", ParamKind.Option, EditorKind.File, Flag: "--out", Required: true),
            new ParamDef("quant", "--quant", ParamKind.Option, EditorKind.Choice, Flag: "--quant", DefaultValue: "none",
                Choices: new[] { "none", "f16", "q4_0", "mxfp4", "mxfp4_moe", "ptq1", "pq2" },
                Help: "Weight encoding: none/f16 (full precision), q4_0 (ggml 4-bit, ftype 2), "
                      + "mxfp4 (OCP MXFP4, ggml type 39) for every quantizable weight, mxfp4_moe "
                      + "(llama.cpp ftype 38) which puts 3-D MoE expert stacks in MXFP4 and every "
                      + "other quantizable weight in Q8_0, or ptq1/pq2 — the PrismML Bonsai ternary "
                      + "packings at ggml type ids 143/142, which only the Bonsai fork loads. "
                      + "Norms, embeddings, the output head, "
                      + "routers and 1-D tensors stay full precision in every mode."),
            Opt("recipe", "--recipe types.txt", EditorKind.File, "",
                "Per-tensor type list (lfm3, a2d-qwen3 checkpoints): which ggml type each tensor is written as."),
            Opt("imatrix", "--imatrix file.gguf", EditorKind.File, "",
                "Importance matrix that guides the quantisation chosen by --recipe."),
            Opt("ggml", "--ggml dir", EditorKind.Directory, "",
                "ggml-base build directory used to quantise the --recipe types."),
            Flag("force", "--force", "Overwrite the output file if it already exists."),
        }),
        new("from-gguf", CatIngest, "Import a GGUF file into a VINDEX3 container.", new[]
        {
            new ParamDef("ggufFile", ".gguf file", ParamKind.Positional, EditorKind.File,
                Help: "GGUF v3 file to import (Qwen3.5-family architectures).", Required: true),
            OutDirParam with { Label = "--out container dir", Help = "Container directory to write." },
        }),
        new("export-onnx", CatExport, "Export a container as an ONNX model (.onnx).", new[]
        {
            ContainerParam,
            new ParamDef("out", "--out model.onnx", ParamKind.Option, EditorKind.File, Flag: "--out",
                Help: "Output .onnx file path.", Required: true),
            Flag("int4", "--int4", "Store the weights as 4-bit integers."),
            ComponentParam,
            PatchParam,
        }),
        new("create-model", CatIngest, "Create a new empty container with random weights.", new[]
        {
            new ParamDef("out", "--out container dir", ParamKind.Option, EditorKind.Directory, Flag: "--out",
                Help: "Container directory to write.", Required: true),
            new ParamDef("name", "--name", ParamKind.Option, EditorKind.Text, Flag: "--name", DefaultValue: "untitled-model"),
            Opt("family", "--family", EditorKind.Text, "qwen3_5", "Model family recorded in the container."),
            new ParamDef("hidden", "--hidden", ParamKind.Option, EditorKind.Int, Flag: "--hidden", DefaultValue: "768"),
            new ParamDef("layers", "--layers", ParamKind.Option, EditorKind.Int, Flag: "--layers", DefaultValue: "12"),
            new ParamDef("heads", "--heads", ParamKind.Option, EditorKind.Int, Flag: "--heads", DefaultValue: "12"),
            new ParamDef("kvHeads", "--kv-heads", ParamKind.Option, EditorKind.Int, Flag: "--kv-heads", DefaultValue: "2"),
            new ParamDef("headDim", "--head-dim", ParamKind.Option, EditorKind.Int, Flag: "--head-dim", DefaultValue: "64"),
            new ParamDef("intermediate", "--intermediate", ParamKind.Option, EditorKind.Int, Flag: "--intermediate", DefaultValue: "2048"),
            new ParamDef("vocab", "--vocab", ParamKind.Option, EditorKind.Int, Flag: "--vocab", DefaultValue: "32000"),
            new ParamDef("context", "--context", ParamKind.Option, EditorKind.Int, Flag: "--context", DefaultValue: "2048"),
            Opt("normEps", "--norm-eps", EditorKind.Float, "1e-5"),
            new ParamDef("layerTypes", "--layer-types", ParamKind.Option, EditorKind.Text, Flag: "--layer-types",
                Help: "Comma-separated list of 'full_attention'/'linear_attention' per layer (e.g. 'full,full,linear' or a repeated pattern 'full,linear')."),
            new ParamDef("untied", "--untied", ParamKind.Switch, EditorKind.Choice, Flag: "--untied",
                DefaultValue: "", Choices: new[] { "", "1" },
                Help: "Untied output head (separate from embedding)."),
            Opt("tokenizer", "--tokenizer", EditorKind.Directory, "",
                "A tokenizer run folder from 'tokenizer generate' (or a folder holding its tokenizer.json): it is put in the container, and the vocabulary is its size."),
        }),

        // ── 5a. Quantisation ────────────────────────────────────────────────
        new("quantise", CatQuant, "Round a container's weights to 4-bit NVFP4 or MXFP4 (GPTQ by default).", new[]
        {
            ContainerParam,
            OutDirParam with { Label = "--out quantised dir", Help = "Container directory to write. A run stopped part way into it carries on where it stopped." },
            Opt("format", "--format", EditorKind.Choice, "nvfp4", "4-bit format to write.",
                choices: new[] { "nvfp4", "mxfp4" }),
            Opt("rounding", "--rounding", EditorKind.Choice, "gptq",
                "gptq: error-correcting rounding calibrated on text (best quality). search: per-block scale search. "
                + "nearest: plain round to nearest (fastest).",
                choices: new[] { "gptq", "search", "nearest" }),
            Opt("calibration", "--calibration file or folder", EditorKind.File, "",
                "Calibration text for GPTQ. Empty = a built-in text."),
            Flag("embedding", "--embedding", "Also the token embedding and the head. Smaller and faster, at some cost in quality."),
            Opt("calibrateWith", "--calibrate-with container", EditorKind.Directory, "",
                "For a model too large for the GPU at full precision: a 4-bit copy of it (its own nearest-rounded one, say) that reads the calibration text. Empty = the model itself."),
            Opt("calibrationTokens", "--calibration-tokens", EditorKind.Int, "32768"),
            Opt("sequenceTokens", "--sequence-tokens", EditorKind.Int, "1024"),
            Opt("damp", "--damp", EditorKind.Float, "0.01", "GPTQ dampening, as a fraction of the mean diagonal."),
            Opt("keep", "--keep regex", EditorKind.Text, "",
                "Projections whose names match stay at full precision. Keep a layer's q, k and v together."),
            Opt("reuse", "--reuse container", EditorKind.Directory, "",
                "A quantised copy of the same model: its 4-bit weights are copied rather than rounded again, so trying another --keep or --scale takes minutes."),
            Opt("scale", "--scale regex=factor", EditorKind.Text, "",
                "Multiply the tensors that match, an edit with no training. A norm read as x·(1 + w) has 1 + w multiplied. Gemma 4 26B: '^(5|11|17|23|29)\\.self_attn\\.q_norm\\.weight$=1.5' sharpens its global attention for long contexts."),
        }),
        new("quantise compare", CatQuant, "Compare quantised copies against the original: KL, perplexity, agreement.", new[]
        {
            Pos("reference", "reference container", EditorKind.Directory, "The full-precision container."),
            Pos("candidate", "candidate container", EditorKind.Directory, "A quantised copy to compare against it."),
            Opt("text", "--text file or folder", EditorKind.File, "", "Text the models are scored on.", required: true),
            Opt("tokens", "--tokens", EditorKind.Int, "4096", "How many tokens of the text to score."),
        }),

        // ── 8. Classify ─────────────────────────────────────────────────────
        new("classify", CatPathways,
            "Run a sequence-classification head: format the input by the recorded template, pool the last "
            + "real token, score it and name the label.", new[]
        {
            ContainerParam,
            new ParamDef("premise", "--premise", ParamKind.Option, EditorKind.Text, Flag: "--premise"),
            new ParamDef("hypothesis", "--hypothesis", ParamKind.Option, EditorKind.Text, Flag: "--hypothesis"),
            new ParamDef("text", "--text premise|hypothesis", ParamKind.Option, EditorKind.Text, Flag: "--text",
                Help: "One string split on the first | into premise and hypothesis (a single text when no template is recorded)."),
            new ParamDef("input", "--input text", ParamKind.Option, EditorKind.MultiLineText, Flag: "--input",
                Help: "A single text used verbatim, for classifiers without a pair template."),
            new ParamDef("jsonl", "--jsonl file", ParamKind.Option, EditorKind.File, Flag: "--jsonl",
                Help: "One {\"premise\",\"hypothesis\"} or {\"text\"} object per line."),
            new ParamDef("format", "--format", ParamKind.Option, EditorKind.Choice, Flag: "--format", DefaultValue: "labels",
                Choices: new[] { "labels", "json", "jsonl", "csv" }),
            new ParamDef("maxTokens", "--max-tokens", ParamKind.Option, EditorKind.Int, Flag: "--max-tokens", DefaultValue: "4096"),
            PatchParam,
        }),

        // ── 8b. Decide (Von) ───────────────────────────────────────────────
        new("decide", CatPathways,
            "Answer a TypeSafe /v1/decisions request (choice / score / noul questions over one state) "
            + "with a Von decision-model container, on the in-process ModernBERT encoder.", new[]
        {
            ContainerParam,
            new ParamDef("request", "--request json | @file | -", ParamKind.Option, EditorKind.MultiLineText, Flag: "--request",
                Help: "The /v1/decisions JSON body: {\"state\": …, \"questions\": {id: {\"type\", \"instructions\", \"criteria\"}}}. "
                      + "Prefix a path with @ to read it from a file.", Required: true),
            new ParamDef("envelope", "--envelope", ParamKind.Option, EditorKind.Choice, Flag: "--envelope", DefaultValue: "none",
                Choices: new[] { "none", "jevai" },
                Help: "none: the OpenJEV / Von body { model, answers, usage }. jevai: wrapped as { code, message, data }."),
            new ParamDef("attention", "--attention", ParamKind.Option, EditorKind.Choice, Flag: "--attention", DefaultValue: "auto",
                Choices: new[] { "auto", "independent", "full" },
                Help: "auto uses the mode the checkpoint was trained with (marker_calibration.json)."),
            Flag("compact", "--compact", "Print the answer JSON on one line."),
        }),

        // ── 6. MTP Drafter ──────────────────────────────────────────────────
        new("export-mtp", CatMtp, "Emit the MTP drafter as a standalone checkpoint.", new[]
        {
            ContainerParam,
            OutDirParam with { Label = "--out drafter dir" },
        }),
        new("generate-mtp", CatMtp, "Bootstrap (and optionally fit) an MTP drafter.", new[]
        {
            ContainerParam,
            OutDirParam,
            TextParam with { Help = "Corpus text file. Required with --fit." },
            new ParamDef("sample", "--sample", ParamKind.Option, EditorKind.Int, Flag: "--sample", DefaultValue: "4096"),
            new ParamDef("fit", "--fit", ParamKind.Switch, EditorKind.Text, Flag: "--fit",
                Help: "Run the calculated path in one command: collect pairs + ridge fit."),
            new ParamDef("eval", "--eval", ParamKind.Option, EditorKind.Int, Flag: "--eval", DefaultValue: "1024"),
            new ParamDef("clusters", "--clusters K", ParamKind.Option, EditorKind.Int, Flag: "--clusters"),
            new ParamDef("sweep", "--sweep K1,K2,K3", ParamKind.Option, EditorKind.Text, Flag: "--sweep"),
            new ParamDef("ridge", "--ridge", ParamKind.Option, EditorKind.Float, Flag: "--ridge", DefaultValue: "1e-4"),
        }),
        new("collect-mtp", CatMtp, "Collect the calculated drafter's continuation pairs.", new[]
        {
            ContainerParam,
            OutDirParam with { Label = "--out pairs dir" },
            TextParam with { Required = true },
            new ParamDef("fit", "--fit", ParamKind.Option, EditorKind.Int, Flag: "--fit", DefaultValue: "512"),
            new ParamDef("gate", "--gate", ParamKind.Option, EditorKind.Int, Flag: "--gate", DefaultValue: "256"),
        }),
        new("fit-mtp", CatMtp, "Fit the drafter projector by closed-form ridge least squares.", new[]
        {
            ContainerParam,
            new ParamDef("pairs", "--pairs dir", ParamKind.Option, EditorKind.Directory, Flag: "--pairs", Required: true),
            new ParamDef("ridge", "--ridge", ParamKind.Option, EditorKind.Float, Flag: "--ridge", DefaultValue: "1e-4"),
            new ParamDef("clusters", "--clusters K", ParamKind.Option, EditorKind.Int, Flag: "--clusters"),
            new ParamDef("sweep", "--sweep K1,K2,K3", ParamKind.Option, EditorKind.Text, Flag: "--sweep"),
        }),

        // ── 7. Model Transformation ─────────────────────────────────────────
        new("import", CatTransform, "Merge a second model into the container (vocab union).", new[]
        {
            ContainerParam,
            new ParamDef("model", "model to import", ParamKind.Positional, EditorKind.Directory,
                Help: "Checkpoint dir, or a container dir when --container is set.", Required: true),
            OutDirParam with { Label = "--out merged dir" },
            new ParamDef("asContainer", "--container", ParamKind.Switch, EditorKind.Text, Flag: "--container",
                Help: "The model to import is itself a container."),
            Opt("blend", "--blend", EditorKind.Float, "0.5", "How much of the imported model to mix in (0 to 1)."),
            Opt("vocab", "--vocab", EditorKind.Choice, "union",
                "union: grow to both vocabularies. base: keep only the base model's vocabulary.",
                choices: new[] { "union", "base" }),
        }),
        new("moe-ify", CatTransform, "Restructure a dense container into a routed MoE.", new[]
        {
            ContainerParam,
            OutDirParam with { Label = "--out moe dir" },
            TextParam with { Required = true },
            new ParamDef("experts", "--experts", ParamKind.Option, EditorKind.Int, Flag: "--experts", DefaultValue: "8"),
            new ParamDef("topK", "--top-k", ParamKind.Option, EditorKind.Int, Flag: "--top-k", DefaultValue: "2"),
            new ParamDef("sample", "--sample", ParamKind.Option, EditorKind.Int, Flag: "--sample", DefaultValue: "4096"),
            new ParamDef("eval", "--eval", ParamKind.Option, EditorKind.Int, Flag: "--eval", DefaultValue: "1024"),
            new ParamDef("policy", "--policy", ParamKind.Option, EditorKind.Choice, Flag: "--policy", DefaultValue: "softmax",
                Choices: new[] { "softmax", "renormalise" }),
        }),
        new("prune", CatTransform, "Shrink a container to a byte budget by dropping layers or narrowing them.", new[]
        {
            ContainerParam,
            OutDirParam with { Label = "--out pruned dir" },
            new ParamDef("targetBytes", "--target-bytes", ParamKind.Option, EditorKind.Text, Flag: "--target-bytes",
                Help: "Bare bytes or B/KB/MB/GB/TB, KiB/MiB/GiB/TiB, e.g. 2GiB", Required: true),
            new ParamDef("approach", "--approach", ParamKind.Option, EditorKind.Choice, Flag: "--approach", DefaultValue: "provenance",
                Choices: new[] { "provenance", "corpus", "random", "star-elastic" },
                Help: "provenance/corpus/random choose which whole layers to drop. star-elastic instead narrows "
                      + "the FFN and attention heads, ranked on --text (needs --text and a tokenizer beside the container)."),
            new ParamDef("seed", "--seed", ParamKind.Option, EditorKind.Int, Flag: "--seed", DefaultValue: "42"),
            TextParam,
            new ParamDef("sample", "--sample", ParamKind.Option, EditorKind.Int, Flag: "--sample", DefaultValue: "8192"),
            new ParamDef("minLayers", "--min-layers", ParamKind.Option, EditorKind.Int, Flag: "--min-layers", DefaultValue: "1"),
            Opt("minIntermediate", "--min-intermediate", EditorKind.Int, "1",
                "star-elastic: the FFN is never narrowed below this many channels."),
        }),
        new("convert-to-classifier", CatTransform, "Turn a text-generating model into a classifier with N labels.", new[]
        {
            ContainerParam,
            OutDirParam with { Label = "--out classifier dir", Help = "Container directory to write." },
            Opt("numLabels", "--num-labels", EditorKind.Int, "2", "How many labels the new score head has."),
        }),
        new("convert-to-embedding", CatTransform, "Turn a text-generating model into an embedding model.", new[]
        {
            ContainerParam,
            OutDirParam with { Label = "--out embedding dir", Help = "Container directory to write." },
        }),
        new("optimise", "2a. Slim Containers", "Test large reductions first, then refine against a generation suite. Leave output blank to preview.", new[]
        {
            ContainerParam,
            new ParamDef("suite", "Generation suite", ParamKind.Option, EditorKind.File, Flag: "--suite", ShowUpFront: true,
                Help: "JSON cases, steps, minLayers, windows, mixer, widthPercent, convert and maxTrials. See docs/optimise.md."),
            new ParamDef("margin", "Allowed loss", ParamKind.Option, EditorKind.Text, Flag: "--margin", ShowUpFront: true,
                Help: "Fraction of answers allowed to differ, e.g. 0.05. Functional checks must always pass."),
            new ParamDef("goal", "Optimise for", ParamKind.Option, EditorKind.Choice, Flag: "--goal", ShowUpFront: true,
                Choices: new[] { "", "size", "speed", "structure", "memory" },
                Help: "Blank keeps the suite setting. Default is decoder payload size; memory adds the KV cache at the convert context."),
            new ParamDef("minLayers", "Minimum layers", ParamKind.Option, EditorKind.Int, Flag: "--min-layers"),
            new ParamDef("mixer", "Attention replacement", ParamKind.Option, EditorKind.Choice, Flag: "--mixer",
                Choices: new[] { "", "softmax", "linear_attention" }, Help: "Requires a compatible donor in the source stack."),
            new ParamDef("windows", "Sliding windows", ParamKind.Option, EditorKind.Text, Flag: "--windows",
                Help: "Comma-separated token counts, e.g. 512,128,32."),
            new ParamDef("width", "Maximum width cut (%)", ParamKind.Option, EditorKind.Int, Flag: "--width-percent",
                Help: "0 disables width search. Star-Elastic uses temporary containers to reduce FFN channels and heads."),
            new ParamDef("convert", "Convert attention (calibration)", ParamKind.Option, EditorKind.File, Flag: "--convert",
                Help: "Calibration text (.txt or .jsonl). Trials softmax layers converted to trained gated-delta (recurrent) layers: " +
                      "no KV cache, fixed state. Needs training; see docs/optimise.md."),
            new ParamDef("convertSteps", "Transfer steps per layer", ParamKind.Option, EditorKind.Int, Flag: "--convert-steps",
                Help: "Attention-transfer steps for each converted layer (default 200)."),
            new ParamDef("convertTokens", "Calibration tokens", ParamKind.Option, EditorKind.Int, Flag: "--convert-tokens",
                Help: "Tokens of calibration text captured (default 8192)."),
            new ParamDef("convertDistill", "Distillation steps", ParamKind.Option, EditorKind.Int, Flag: "--convert-distill",
                Help: "End-to-end on-policy distillation steps from the original per converted set (default 0)."),
            new ParamDef("maxTrials", "Trial limit", ParamKind.Option, EditorKind.Int, Flag: "--max-trials"),
            new ParamDef("judge", "LLM judge", ParamKind.Option, EditorKind.Text, Flag: "--judge",
                Help: "self or a teacher container path. Blank uses exact comparisons."),
            new ParamDef("decision", "Decision judge", ParamKind.Option, EditorKind.Directory, Flag: "--decision",
                Help: "Choose a VON container, or a classifier with acceptLabel in the suite."),
            new ParamDef("report", "Trial report", ParamKind.Option, EditorKind.Text, Flag: "--report", ShowUpFront: true, Help: "New JSON file path."),
            new ParamDef("fromReport", "Export saved plan", ParamKind.Option, EditorKind.File, Flag: "--from-report",
                Help: "Choose a previous report instead of a suite and set Verified export to replay it."),
            new ParamDef("out", "Verified export", ParamKind.Option, EditorKind.Directory, Flag: "--out", ShowUpFront: true, Help: "New container directory."),
        }),
        new("strip", "2a. Slim Containers", "Keep one encoding, drop the rest — single-precision slim copy.", new[]
        {
            ContainerParam,
            new ParamDef("keep", "--keep encoding", ParamKind.Option, EditorKind.Choice, Flag: "--keep",
                DefaultValue: "Q4_0", Choices: new[] { "Q4_0", "Q8_0", "FP4", "BF16", "FP32" },
                Help: "Encoding to keep (all others discarded).", Required: true),
            new ParamDef("out", "--out slim dir", ParamKind.Option, EditorKind.Directory, Flag: "--out",
                Help: "Output directory (default: <container>-<encoding>)."),
        }),

        // ── 7a. MoE Experts ─────────────────────────────────────────────────
        new("moe-eval", CatMoe, "Score LoRA experts per topic, alone and mixed in different ways.", new[]
        {
            ContainerParam,
            Opt("data", "--data eval.jsonl", EditorKind.File, "", "Examples with a \"topic\" per line.", required: true),
            Opt("experts", "--experts name=dir,…", EditorKind.Text, "",
                "LoRA experts, comma-separated name=<lora-dir> pairs. Empty = score the container as it is."),
            Opt("mix", "--mix", EditorKind.Text, "base,experts,average,sum,oracle",
                "Mixtures to score, comma-separated: base, experts, average, sum, oracle."),
            Opt("router", "--router name=file,…", EditorKind.Text, "",
                "Trained routers to score too, comma-separated name=<router.safetensors> pairs."),
            Opt("topK", "--top-k", EditorKind.IntList, "0", "Router top-k values to try, comma-separated (0 = all experts)."),
            Opt("report", "--report file.json", EditorKind.File, "", "Write the results as JSON."),
            TokenizerParam,
            ComponentParam,
        }),
        new("moe-router", CatMoe, "Train a router that picks which LoRA expert to use per token.", new[]
        {
            ContainerParam,
            Opt("experts", "--experts name=dir,…", EditorKind.Text, "",
                "LoRA experts, comma-separated name=<lora-dir> pairs, in router order.", required: true),
            Opt("data", "--data route.jsonl", EditorKind.File, "", "Examples with a \"topic\" per line.", required: true),
            Opt("out", "--out router.safetensors", EditorKind.File, "", "Router file to write.", required: true),
            Opt("method", "--method", EditorKind.Choice, "loss",
                "loss: learn from which expert lowers the loss. label: learn from the topic labels.",
                choices: new[] { "loss", "label" }),
            Opt("hold", "--hold", EditorKind.Choice, "token",
                "token: route every token. prompt: choose once from the prompt and hold it.",
                choices: new[] { "token", "prompt" }),
            Opt("init", "--init router", EditorKind.File, "", "Start from an existing router."),
            Opt("steps", "--steps", EditorKind.Int, "", "Training steps (default 30 for loss, 200 for label)."),
            Opt("lr", "--lr", EditorKind.Float, "1e-2"),
            Opt("weightDecay", "--weight-decay", EditorKind.Float, "0"),
            Opt("clip", "--clip", EditorKind.Float, "1.0"),
            Opt("rowStride", "--row-stride", EditorKind.Int, "2"),
            Opt("log", "--log file.jsonl", EditorKind.File, "", "Write the training log here."),
            TokenizerParam,
            ComponentParam,
        }),
        new("moe-merge", CatMoe, "Merge LoRA experts and their router into one MoE container.", new[]
        {
            ContainerParam,
            Opt("experts", "--experts name=dir,…", EditorKind.Text, "",
                "LoRA experts, comma-separated name=<lora-dir> pairs, in router order.", required: true),
            Opt("router", "--router file", EditorKind.File, "", "Router from moe-router.", required: true),
            OutDirParam with { Label = "--out moe dir", Help = "Container directory to write." },
            Opt("topK", "--top-k", EditorKind.Int, "0", "Experts used per token (0 = all)."),
            ComponentParam,
        }),

        // ── 9. Entail ───────────────────────────────────────────────────────
        new("entail check", CatEntail, "Compile an Entail program and report its size, without writing anything.", new[]
        {
            EntailProgramParam,
            EntailContextParam,
            NeuronsPerLayerParam,
        }),
        new("entail run", CatEntail, "Run text through an Entail program's logic directly, no model weights.", new[]
        {
            EntailProgramParam,
            Opt("expr", "--expr text", EditorKind.Text, "", "Text to run, e.g. 12+34= (or use --file / --cases)."),
            Opt("file", "--file text", EditorKind.File, "", "Run the program over a text file."),
            Opt("cases", "--cases file.jsonl", EditorKind.File, "", "Test cases, one JSON object per line."),
            TokenizerParam with { Help = "Split text as this model's tokenizer would. Empty = one character per token." },
            Opt("maxTokens", "--max-tokens", EditorKind.Int, "32"),
            Opt("report", "--report file.json", EditorKind.File, "", "Write the case results as JSON."),
            NeuronsPerLayerParam,
        }),
        new("entail compile", CatEntail, "Compile an Entail program into a standalone checkpoint.", new[]
        {
            EntailProgramParam,
            OutDirParam with { Label = "--out checkpoint dir" },
            EntailContextParam,
            NeuronsPerLayerParam,
        }),
        new("entail graft", CatEntail, "Graft an Entail program into a host model's checkpoint.", new[]
        {
            EntailProgramParam,
            Opt("host", "--host checkpoint dir", EditorKind.Directory, "", "HF checkpoint to graft into.", required: true),
            OutDirParam with { Label = "--out checkpoint dir" },
            EntailContextParam,
            Opt("outputNorm", "--output-norm", EditorKind.Float, "115", "Scale of the program's output written into the host."),
            NeuronsPerLayerParam,
        }),
        new("entail adapter", CatEntail, "Build an Entail program as an adapter that runs beside a partner model.", new[]
        {
            EntailProgramParam,
            TokenizerParam with
            {
                Label = "--tokenizer partner dir", Required = true,
                Help = "The partner model whose tokens the adapter reads.",
            },
            OutDirParam with { Label = "--out adapter dir" },
            Flag("dense", "--dense", "Build dense weights (a container) instead of the sparse adapter."),
            Opt("const", "--const", EditorKind.Text, "", "Set the program's constants: NAME=VALUE, comma-separated (BUDGET=4096, or a text: NOTE=So far:)."),
            EntailContextParam,
            NeuronsPerLayerParam,
        }),
        new("entail side", CatEntail, "Generate from a model with Entail adapters running beside it.", new[]
        {
            ContainerParam,
            Opt("prompt", "--prompt text", EditorKind.MultiLineText, "", required: true),
            AdapterParam,
            Flag("chat", "--chat", "Wrap the prompt in the model's chat template."),
            Flag("think", "--think", "Leave thinking on in the chat template."),
            Opt("maxTokens", "--max-tokens", EditorKind.Int, "128"),
            EntailWeightsParam,
            TokenizerParam,
            ComponentParam,
        }),
        new("entail eval", CatEntail, "Score a model (with optional Entail adapters) on test cases or a text.", new[]
        {
            ContainerParam,
            Opt("cases", "--cases file.jsonl", EditorKind.File, "", "Test cases, one JSON object per line."),
            AdapterParam,
            Opt("limit", "--limit", EditorKind.Int, "", "Run only the first N cases."),
            Opt("batch", "--batch", EditorKind.Int, "1", "Cases run together (CPU only: add --cpu)."),
            Opt("watch", "--watch token", EditorKind.Text, "", "Report the probability of this one token."),
            Opt("prefix", "--prefix text", EditorKind.Text, "", "Text placed before every answer (\\n for a newline)."),
            Flag("logprobs", "--logprobs", "Report log-probabilities."),
            Opt("maxTokens", "--max-tokens", EditorKind.Int, "24"),
            Opt("text", "--text file", EditorKind.File, "", "Also measure perplexity on this text."),
            Opt("textTokens", "--text-tokens", EditorKind.Int, "1024"),
            Opt("report", "--report file.json", EditorKind.File, "", "Write the results as JSON."),
            EntailWeightsParam,
            TokenizerParam,
            ComponentParam,
        }),
        new("entail oracle", CatEntail,
            "Have the model answer beside a program and record every token the program decided against it: the traces 'distil oracle' teaches from.", new[]
        {
            ContainerParam,
            Opt("adapter", "--adapter dir[,dir]", EditorKind.Text, "", "The program's adapter (several are merged in this order).", required: true),
            Opt("out", "--out traces.jsonl", EditorKind.File, "", "Traces to write, one reply a line.", required: true),
            Opt("prompts", "--prompts file", EditorKind.File, "", "Prompts, one a line (default: the generated suite below)."),
            Opt("suite", "--suite", EditorKind.Choice, "reasoning", "Built-in generated problem suite.", choices: new[] { "reasoning", "hard" }),
            Opt("per", "--per", EditorKind.Int, "10", "Problems per family."),
            Opt("seed", "--seed", EditorKind.Int, "7", "Seed for generating the suite. Use one the bench will not be run on."),
            Opt("cases", "--cases file.jsonl", EditorKind.File, "", "Use these cases instead of the generated suite."),
            Opt("maxTokens", "--max-tokens", EditorKind.Int, "2048", "Reply budget."),
            Opt("limit", "--limit", EditorKind.Int, "", "Answer only the first N prompts."),
            Opt("patch", "--patch", EditorKind.File, "", "Run the model under this patch (a second round of teaching on top of a first)."),
            Flag("noThink", "--no-think", "Turn reasoning off."),
            Flag("append", "--append", "Add to the traces file."),
            ComponentParam,
        }),
        new("entail bench", CatEntail, "Run a reasoning benchmark on a model and score its answers.", new[]
        {
            ContainerParam,
            Opt("suite", "--suite", EditorKind.Choice, "reasoning", "Built-in generated problem suite.",
                choices: new[] { "reasoning", "hard" }),
            Opt("per", "--per", EditorKind.Int, "10", "Problems per family."),
            Opt("seed", "--seed", EditorKind.Int, "7", "Seed for generating the suite."),
            Opt("families", "--families a,b", EditorKind.Text, "", "Only these problem families."),
            Opt("cases", "--cases file.jsonl", EditorKind.File, "", "Use these cases instead of the generated suite."),
            Opt("limit", "--limit", EditorKind.Int, "", "Run only the first N cases."),
            Flag("noThink", "--no-think", "Turn thinking off."),
            Opt("maxTokens", "--max-tokens", EditorKind.Int, "", "Default 2048 with thinking, 512 without."),
            Opt("temperature", "--temperature", EditorKind.Float, "0"),
            Opt("topP", "--top-p", EditorKind.Float, "0"),
            Opt("topK", "--top-k", EditorKind.Int, "0"),
            Opt("sampleSeed", "--sample-seed", EditorKind.Int, "1"),
            Opt("watch", "--watch token", EditorKind.Text, "", "Report the probability of this one token."),
            Opt("score", "--score", EditorKind.Choice, "answer",
                "answer: check the final number. tools: check what the reply did with the tools in its prompt.",
                choices: new[] { "answer", "tools" }),
            Opt("simulate", "--simulate N", EditorKind.Int, "0", "Answer up to N tool calls with simulated results."),
            AdapterParam,
            Opt("patch", "--patch", EditorKind.File, "", "Run the model under this patch, not yet baked in (what distil oracle writes, for one)."),
            LoopIterationsParam,
            ExpertCountParam,
            ExpertCoverageParam,
            LoopExitParam,
            Opt("report", "--report file.json", EditorKind.File, "", "Write the results as JSON."),
            Opt("compare", "--compare file.json", EditorKind.File, "", "Compare against an earlier report."),
            Opt("writeCases", "--write-cases file.jsonl", EditorKind.File, "", "Save the generated cases."),
            EntailWeightsParam,
            TokenizerParam,
            ComponentParam,
        }),
        new("entail find", CatEntail, "Find the units in a model that respond to a subject.", new[]
        {
            ContainerParam,
            Opt("subject", "--subject file", EditorKind.File, "", "Subject description file.", required: true),
            OutDirParam,
            Opt("top", "--top", EditorKind.Int, "64", "How many units to keep."),
            Flag("verify", "--verify", "Check the found units against random ones."),
            Opt("seed", "--seed", EditorKind.Int, "1"),
            TokenizerParam,
            ComponentParam,
        }),
        new("entail extract", CatEntail, "Extract what a model knows about a subject as Entail rules.", new[]
        {
            ContainerParam,
            Opt("subject", "--subject file", EditorKind.File, "", "Subject description file.", required: true),
            OutDirParam,
            Opt("seed", "--seed", EditorKind.Int, "1"),
            TokenizerParam,
            ComponentParam,
        }),
        new("entail background", CatEntail, "Collect background lines for a subject from a model.", new[]
        {
            ContainerParam,
            Opt("subject", "--subject file", EditorKind.File, "", "Subject description file.", required: true),
            OutDirParam,
            TokenizerParam,
            ComponentParam,
        }),
        new("entail from-lora", CatEntail, "Turn a trained LoRA adapter into a readable Entail program.", new[]
        {
            ContainerParam,
            Opt("lora", "--lora dir", EditorKind.Directory, "", "The LoRA adapter.", required: true),
            Opt("cases", "--cases file.jsonl", EditorKind.File, "", "Cases the adapter was trained for.", required: true),
            Opt("out", "--out file.entail.txt", EditorKind.File, "", "Program to write.", required: true),
            Opt("occlude", "--occlude", EditorKind.Int, "3"),
            Opt("votes", "--votes", EditorKind.Int, "6"),
            Opt("fire", "--fire", EditorKind.Float, "0.25"),
            Opt("name", "--name", EditorKind.Text, "", "Program name. Empty = lora_<adapter folder>."),
            TokenizerParam,
            ComponentParam,
        }),
        new("entail decompile", CatEntail, "Recover Entail rules from what a model learned on a corpus.", new[]
        {
            ContainerParam,
            Opt("corpus", "--corpus dir", EditorKind.Directory, "", "Text the model is studied on.", required: true),
            OutDirParam,
            Opt("name", "--name", EditorKind.Text, "subject_raw"),
            Opt("contrast", "--contrast file", EditorKind.File, "", "Unrelated text to contrast against."),
            Opt("extra", "--extra file", EditorKind.File, ""),
            Opt("corpusTokens", "--corpus-tokens", EditorKind.Int, "60000"),
            Opt("contrastTokens", "--contrast-tokens", EditorKind.Int, "8000"),
            Opt("perLayer", "--per-layer", EditorKind.Int, "24"),
            Opt("units", "--units", EditorKind.Int, "4000", "How many units to keep."),
            Opt("vote", "--vote", EditorKind.Choice, "lift", "How units vote for a rule.",
                choices: new[] { "lift", "share", "bayes" }),
            Opt("from", "--from study.bin", EditorKind.File, "", "Reuse a saved study instead of re-reading the corpus."),
            Opt("seed", "--seed", EditorKind.Int, "1"),
            Flag("cover", "--cover", "Cover the text with rules, keeping rules seen only once."),
            Flag("onlyHoldout", "--only-holdout", "Use the whole corpus as held-out text."),
            Flag("noColumns", "--no-columns", "Skip the output-column effects."),
            TokenizerParam,
            ComponentParam,
        }),
        new("entail fidelity", CatEntail, "Check how well an Entail program predicts held-out text.", new[]
        {
            EntailProgramParam,
            Opt("holdout", "--holdout file", EditorKind.File, "", "Held-out lines to check against.", required: true),
            Opt("lines", "--lines", EditorKind.Int, "40"),
        }),
        new("entail optimise", CatEntail, "Simplify the rules in an Entail work directory.", new[]
        {
            Pos("dir", "work dir", EditorKind.Directory),
            Opt("confidence", "--confidence", EditorKind.Float, "0.5"),
        }),
        new("entail review", CatEntail, "Have a model review candidate rules in an Entail work directory.", new[]
        {
            Pos("dir", "work dir", EditorKind.Directory),
            Opt("endpoint", "--endpoint url", EditorKind.Text, "", "OpenAI-compatible server that does the review."),
            Opt("model", "--model", EditorKind.Text, "default"),
            Opt("rounds", "--rounds", EditorKind.Int, "3"),
            Opt("docs", "--docs dir", EditorKind.Directory, "", "Reference documents. Empty = the current folder."),
            Opt("confidence", "--confidence", EditorKind.Float, "0.5"),
        }),
        new("entail accept", CatEntail, "Accept a reviewed candidate rule into an Entail work directory.", new[]
        {
            Pos("dir", "work dir", EditorKind.Directory),
            Opt("candidate", "--candidate file", EditorKind.File, "", required: true),
            Opt("rule", "--rule", EditorKind.Text, "", required: true),
            Opt("why", "--why reason", EditorKind.Text, "", "Why the rule is accepted."),
            Opt("author", "--author", EditorKind.Text, "reviewer"),
            Opt("confidence", "--confidence", EditorKind.Float, "0.5"),
        }),

        // ── 9a. N-gram Packs ────────────────────────────────────────────────
        new("ngram build", CatNGram, "Build an n-gram pack from text files to steer a model's predictions.", new[]
        {
            Pos("inputs", "input file or folder", EditorKind.Directory,
                "Text file or folder (searched for --ext files) to learn from."),
            TokenizerParam with
            {
                Label = "--tokenizer model or container dir", Required = true,
                Help = "The model the pack is built for.",
            },
            Opt("out", "--out pack file", EditorKind.File, "", "Pack file to write.", required: true),
            Opt("name", "--name", EditorKind.Text, "", "Pack name. Empty = the output file name."),
            Opt("order", "--order", EditorKind.Int, "4", "Longest context, in tokens."),
            Opt("keywords", "--keywords a,b", EditorKind.Text, "", "Words that switch the pack on."),
            Opt("minCount", "--min-count", EditorKind.Int, "2"),
            Opt("topK", "--top-k", EditorKind.Int, "8", "Next tokens kept per context."),
            Opt("ext", "--ext", EditorKind.Text, ".cs,.txt,.md", "File extensions read from folders."),
            Opt("vocab", "--vocab", EditorKind.Int, "", "Vocabulary size. Empty = the tokenizer's."),
        }),
        new("ngram info", CatNGram, "Show what is in an n-gram pack.", new[]
        {
            Pos("pack", "pack file", EditorKind.File),
        }),
        new("ngram eval", CatNGram, "Measure how much n-gram packs improve a model's predictions on text.", new[]
        {
            ContainerParam,
            Pos("inputs", "input file or folder", EditorKind.Directory, "Text file or folder to score on."),
            Opt("pack", "--pack file[,file]", EditorKind.File, "", "Pack files, comma-separated.", required: true),
            Opt("lambda", "--lambda", EditorKind.Text, "0.1,0.2,0.3,0.5", "Pack weights to try, comma-separated."),
            Opt("maxTokens", "--max-tokens", EditorKind.Int, "20000"),
            Opt("minContext", "--min-context", EditorKind.Int, "2"),
            Opt("halfCount", "--half-count", EditorKind.Float, "4"),
            Opt("modelConfident", "--model-confident", EditorKind.Float, "1"),
            Opt("packConfident", "--pack-confident", EditorKind.Float, "0"),
            Opt("ext", "--ext", EditorKind.Text, ".cs,.txt,.md", "File extensions read from folders."),
            TokenizerParam,
        }),

        // ── 9b. Memory Packs ────────────────────────────────────────────────
        new("memory build", CatMemory, "Build a hidden-state memory: the model reads a corpus once and keeps its state at every position and what came next.", new[]
        {
            ContainerParam,
            Opt("text", "--text file or folder", EditorKind.Directory, "", "Corpus: a file or a folder searched for --ext files (comma-separated for several).", required: true),
            Opt("out", "--out pack file", EditorKind.File, "", "Pack file to write.", required: true),
            Opt("name", "--name", EditorKind.Text, "", "Pack name. Empty = the output file name."),
            Opt("dim", "--dim", EditorKind.Int, "64", "Key width after the projection (a multiple of 16; 64 to 128)."),
            Opt("window", "--window", EditorKind.Int, "1024", "Tokens read at a time; a longer document is read in overlapping windows."),
            Opt("overlap", "--overlap", EditorKind.Int, "128", "Context a later window starts with and does not store."),
            Opt("fit", "--fit", EditorKind.Int, "16384", "States the projection is fitted on."),
            Opt("cells", "--cells", EditorKind.Int, "0", "Index cells. 0 = about the square root of the count."),
            Opt("maxTokens", "--max-tokens", EditorKind.Int, "0", "Stop after this many corpus tokens (0: all)."),
            Opt("ext", "--ext", EditorKind.Text, ".cs,.txt,.md", "File extensions read from folders."),
            Flag("chat", "--chat", "The corpus is JSON lines {question, answer}: each is read as a chat turn and only the answer is stored."),
            Opt("keywords", "--keywords a,b", EditorKind.Text, "", "Words that describe the pack."),
            ComponentParam,
        }),
        new("memory eval", CatMemory, "Measure whether a memory pack helps: held-out text scored with and without it.", new[]
        {
            ContainerParam,
            Opt("pack", "--pack file[,file]", EditorKind.File, "", "Pack files, comma-separated.", required: true),
            Opt("text", "--text file or folder", EditorKind.Directory, "", "Held-out text the pack never saw.", required: true),
            Opt("lambda", "--lambda", EditorKind.Text, "0.1,0.25,0.5", "Caps on the memory's share to try, comma-separated."),
            Opt("k", "--k", EditorKind.Int, "32", "Neighbours read per token."),
            Opt("probes", "--probes", EditorKind.Int, "8", "Index cells scanned per lookup."),
            Opt("near", "--near", EditorKind.Float, "1", "Distance (in the pack's typical units) within which the full cap applies."),
            Opt("far", "--far", EditorKind.Float, "3", "Distance at which the memory falls silent."),
            Opt("modelConfident", "--model-confident", EditorKind.Float, "1", "Skip the lookup where the model's top token has this much probability (1: never skip)."),
            Opt("maxTokens", "--max-tokens", EditorKind.Int, "20000"),
            Opt("window", "--window", EditorKind.Int, "2048", "A fresh sequence every this many tokens."),
            Opt("ext", "--ext", EditorKind.Text, ".cs,.txt,.md", "File extensions read from folders."),
            Flag("chat", "--chat", "The text is JSON lines {question, answer}; only the answers are scored."),
            ComponentParam,
        }),
        new("memory info", CatMemory, "Show what is in a memory pack.", new[]
        {
            Pos("pack", "pack file", EditorKind.File),
        }),
        new("memory bench", CatMemory, "Time a lookup on a synthetic memory pack (no model).", new[]
        {
            Opt("entries", "--entries", EditorKind.Int, "1000000"),
            Opt("width", "--width", EditorKind.Int, "2560", "Hidden width of the synthetic model."),
            Opt("dim", "--dim", EditorKind.Int, "64"),
            Opt("k", "--k", EditorKind.Int, "32"),
            Opt("probes", "--probes", EditorKind.Int, "8"),
            Opt("queries", "--queries", EditorKind.Int, "2000"),
        }),
    };
    public static CommandDef? Find(string name) =>
        All.FirstOrDefault(c => string.Equals(c.Name, name, StringComparison.OrdinalIgnoreCase));

    public static IEnumerable<IGrouping<string, CommandDef>> ByCategory() =>
        All.GroupBy(c => c.Category).OrderBy(g => g.Key, StringComparer.Ordinal);
}
