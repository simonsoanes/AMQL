using System.Globalization;
using System.IO;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Amql.Gui.Training;
using Tb = Amql.Hf.TokenizerBuild;

namespace Amql.Gui.Tokenizing;

// What a tokenizer run is to AMQL Studio, without any UI and without anything
// else from the app: the settings a run is started with and the
// `amql-cli tokenizer …` arguments they become, the lines of
// <run>/tokenizer.log.jsonl and the numbers they build up, the requests written
// to <run>/control.json and the answers to them, the run folders on disk, the
// change report a re-tokenized model carries and the re-training it calls for.
// The contract is docs/tokenizer-generator.md. Both front ends use it through
// TokenizerSession; the tests compile this file on its own (with TrainingModel.cs,
// for the Train page settings a re-training stage becomes).

/// <summary>What the page does: make a tokenizer for an untrained model, or change a trained model's.</summary>
public enum TokenizerMode
{
    /// <summary><c>tokenizer generate</c>: the pre-training step, for a <c>create-model</c> container or none.</summary>
    New,

    /// <summary><c>tokenizer adapt</c>: grow, shrink or edit a trained model's tokenizer and re-map its embedding.</summary>
    Adjust,
}

/// <summary>The ladder of levels, most flexible first (docs/tokenizer-generator.md, Levels).</summary>
public enum TokenizerLevel
{
    Bytes,
    Characters,
    Subwords,
    Words,
    Phrases,
}

/// <summary>The soft split: how text is cut into pieces before merging.</summary>
public enum TokenizerSplit
{
    Modern,
    Whitespace,
    None,
    Custom,
}

/// <summary>What an adjustment changes, besides the settings.</summary>
public enum TokenizerChangeKind
{
    /// <summary>Only the settings (level, limits, tokens to add or remove, new data).</summary>
    Settings,

    /// <summary><c>--grow n</c>.</summary>
    Grow,

    /// <summary><c>--shrink n</c>.</summary>
    Shrink,

    /// <summary><c>--vocab n</c>.</summary>
    ToSize,

    /// <summary><c>--vocab auto</c>.</summary>
    SweetSpot,
}

/// <summary>Where an adjusted model goes.</summary>
public enum TokenizerOutput
{
    /// <summary><c>--in-place</c>: the model itself, with what it replaces kept for Undo.</summary>
    InPlace,

    /// <summary><c>--out &lt;container&gt;</c>: a new container, the model left as it is.</summary>
    NewModel,
}

/// <summary>One step of a schedule (<c>--stage level[:until_vocab[:max_token_bytes]]</c>).</summary>
public sealed class TokenizerStage
{
    public TokenizerLevel Level { get; set; } = TokenizerLevel.Subwords;

    /// <summary>The size this stage runs to: a number, "auto", or empty for the target.</summary>
    public string UntilVocab { get; set; } = string.Empty;

    /// <summary>The stage's own length limit; null for the setting's.</summary>
    public int? MaxTokenBytes { get; set; }

    /// <summary>The stage as the CLI writes it: <c>subwords:8000:8</c>, <c>words:32000</c>, <c>phrases:auto</c>, <c>characters</c>.</summary>
    public string Spec()
    {
        string until = UntilVocab.Trim();
        string s = TokenizerLevels.Name(Level);
        if (MaxTokenBytes is { } max)
        {
            return $"{s}:{(until.Length == 0 ? "" : until)}:{max.ToString(CultureInfo.InvariantCulture)}";
        }
        return until.Length == 0 ? s : $"{s}:{until}";
    }

    /// <summary>A stage read from its written form, or null when it is not one.</summary>
    public static TokenizerStage? Parse(string text)
    {
        var parts = text.Trim().Split(':');
        if (parts.Length is < 1 or > 3 || TokenizerLevels.Parse(parts[0]) is not { } level)
        {
            return null;
        }
        var stage = new TokenizerStage { Level = level };
        if (parts.Length > 1)
        {
            string until = parts[1].Trim();
            if (until.Length > 0 && until != "auto" && !int.TryParse(until, NumberStyles.Integer, CultureInfo.InvariantCulture, out _))
            {
                return null;
            }
            stage.UntilVocab = until;
        }
        if (parts.Length > 2)
        {
            if (!int.TryParse(parts[2].Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out int max) || max < 1)
            {
                return null;
            }
            stage.MaxTokenBytes = max;
        }
        return stage;
    }

    public TokenizerStage Clone() => (TokenizerStage)MemberwiseClone();
}

/// <summary>The five levels: their CLI names and what each allows, in words.</summary>
public static class TokenizerLevels
{
    public static readonly TokenizerLevel[] All = { TokenizerLevel.Bytes, TokenizerLevel.Characters, TokenizerLevel.Subwords, TokenizerLevel.Words, TokenizerLevel.Phrases };

    public static string Name(TokenizerLevel level) => level switch
    {
        TokenizerLevel.Bytes => "bytes",
        TokenizerLevel.Characters => "characters",
        TokenizerLevel.Subwords => "subwords",
        TokenizerLevel.Phrases => "phrases",
        _ => "words",
    };

    public static string Title(TokenizerLevel level) => level switch
    {
        TokenizerLevel.Bytes => "Bytes",
        TokenizerLevel.Characters => "Characters",
        TokenizerLevel.Subwords => "Subwords",
        TokenizerLevel.Phrases => "Phrases",
        _ => "Words",
    };

    public static TokenizerLevel? Parse(string? name) => name?.Trim().ToLowerInvariant() switch
    {
        "bytes" or "0" => TokenizerLevel.Bytes,
        "characters" or "1" => TokenizerLevel.Characters,
        "subwords" or "2" => TokenizerLevel.Subwords,
        "words" or "3" => TokenizerLevel.Words,
        "phrases" or "4" => TokenizerLevel.Phrases,
        _ => null,
    };

    /// <summary>One line on what the level allows, for the selector.</summary>
    public static string Describe(TokenizerLevel level, TokenizerSettings? s = null) => level switch
    {
        TokenizerLevel.Bytes =>
            "No merges: the 256 bytes and the special tokens. The smallest tokenizer: it can write anything, and every byte is a token, so text is long.",
        TokenizerLevel.Characters =>
            "Bytes join into the characters seen in the data (a token never spans two characters). Still very flexible; text is shorter for non-ASCII scripts.",
        TokenizerLevel.Subwords =>
            $"Tokens inside one piece of the split (a word, a number group, punctuation), at most {s?.MaxTokenBytes ?? TokenizerSettings.DefaultMaxTokenBytes} bytes. Common parts of words become tokens.",
        TokenizerLevel.Phrases =>
            $"Tokens may span up to {s?.MaxWords ?? TokenizerSettings.DefaultMaxWords} pieces of the split (a few words), never crossing a hard splitter. The most efficient, the least flexible.",
        _ =>
            $"As subwords, but a whole word may be one token (up to {s?.MaxWordBytes ?? TokenizerSettings.DefaultMaxWordBytes} bytes). The modern norm.",
    };
}

/// <summary>
/// The choices a tokenizer run is started with. Every default is amql-cli's own
/// (docs/tokenizer-generator.md, Settings), so a setting left alone adds nothing
/// to the command line.
/// </summary>
public sealed class TokenizerSettings
{
    public const int DefaultMaxVocab = 262144;
    public const int DefaultDigitGroup = 3;
    public const int DefaultMaxTokenBytes = 16;
    public const int DefaultMaxWordBytes = 32;
    public const int DefaultMaxWords = 3;
    public const int DefaultMinCount = 2;
    public const int DefaultReserved = 16;
    public const double DefaultMaxEmbeddingShare = 0.30;
    public const double DefaultEpochs = 1;
    public const int DefaultReportEvery = 250;
    public const long DefaultSampleBytes = 16L << 20;
    public const string DefaultHardSplitters = "\\n";

    public TokenizerMode Mode { get; set; } = TokenizerMode.New;

    /// <summary>The model: optional for a new tokenizer (its size feeds the estimates), required for an adjustment.</summary>
    public string Container { get; set; } = string.Empty;

    /// <summary>--data, once per file, in order.</summary>
    public List<string> DataFiles { get; set; } = new();

    /// <summary>The data files named, trimmed, empty entries left out.</summary>
    public List<string> DataList => DataFiles.Select(d => d.Trim()).Where(d => d.Length > 0).ToList();

    /// <summary>The run's folder: <c>--out</c> for generate, <c>--out-run</c> for adapt.</summary>
    public string RunDirectory { get; set; } = string.Empty;

    // ── settings up front ───────────────────────────────────────────────────

    public TokenizerLevel Level { get; set; } = TokenizerLevel.Words;

    /// <summary>True: <c>auto</c>, the sweet spot (the CLI's default). False: <see cref="Vocab"/>.</summary>
    public bool VocabAuto { get; set; } = true;

    /// <summary>The target size when not <see cref="VocabAuto"/>.</summary>
    public int Vocab { get; set; } = 32000;

    public TokenizerSplit Split { get; set; } = TokenizerSplit.Modern;

    /// <summary>The pattern of a custom split (written <c>regex:&lt;pattern&gt;</c>).</summary>
    public string SplitRegex { get; set; } = string.Empty;

    /// <summary>--splitter, once each: characters that always stand alone as a piece.</summary>
    public List<string> Splitters { get; set; } = new();

    /// <summary>
    /// The system tokens a new tokenizer gets, in id order: the library's defaults
    /// (<see cref="Tb.SystemTokens"/>) as changed on the page. The command line says only the
    /// difference (<see cref="TokenizerSystemTokens.Arguments"/>).
    /// </summary>
    public List<TokenizerSystemToken> SystemTokens { get; set; } = TokenizerSystemTokens.Defaults();

    /// <summary>--system-tokens: a file that replaces the list (it does not combine with the editor).</summary>
    public string SystemTokensFile { get; set; } = string.Empty;

    /// <summary>Adjusting a trained model: system tokens added to the ones it has (they take reserved slots).</summary>
    public List<TokenizerSystemToken> AddedSystemTokens { get; set; } = new();

    /// <summary>--token, once each: user tokens, not special, always kept whole.</summary>
    public List<string> UserTokens { get; set; } = new();

    // ── adjusting a trained model ───────────────────────────────────────────

    public TokenizerChangeKind Change { get; set; } = TokenizerChangeKind.Grow;

    /// <summary>The number for <see cref="TokenizerChangeKind.Grow"/>, <see cref="TokenizerChangeKind.Shrink"/> or <see cref="TokenizerChangeKind.ToSize"/>.</summary>
    public int ChangeBy { get; set; } = 1024;

    /// <summary>--pin, once each: texts made into tokens whatever their counts.</summary>
    public List<string> Pin { get; set; } = new();

    /// <summary>--ban, once each: tokens removed (with every merge built on them) and never made.</summary>
    public List<string> Ban { get; set; } = new();

    public TokenizerOutput Output { get; set; } = TokenizerOutput.InPlace;

    /// <summary>The new container's folder for <see cref="TokenizerOutput.NewModel"/>.</summary>
    public string NewModel { get; set; } = string.Empty;

    // ── advanced ────────────────────────────────────────────────────────────

    /// <summary>--min-vocab; null for the CLI's 256 + specials.</summary>
    public int? MinVocab { get; set; }

    public int MaxVocab { get; set; } = DefaultMaxVocab;
    public int DigitGroup { get; set; } = DefaultDigitGroup;

    /// <summary>--hard-splitter, once each, written with escapes (\n, \t); "\n" is the default.</summary>
    public List<string> HardSplitters { get; set; } = new() { DefaultHardSplitters };

    public int MaxTokenBytes { get; set; } = DefaultMaxTokenBytes;
    public int MaxWordBytes { get; set; } = DefaultMaxWordBytes;
    public int MaxWords { get; set; } = DefaultMaxWords;
    public int MinCount { get; set; } = DefaultMinCount;

    /// <summary>--support; 0 means the CLI's default (100). The page takes k, M and G (<see cref="TokenizerText.ParseCount"/>).</summary>
    public long Support { get; set; }

    public double MaxEmbeddingShare { get; set; } = DefaultMaxEmbeddingShare;

    /// <summary>--train-tokens; null for the corpus times the epochs.</summary>
    public long? TrainTokens { get; set; }

    /// <summary>--epochs: passes over the data the model will be trained for; a fraction is allowed.</summary>
    public double Epochs { get; set; } = DefaultEpochs;

    /// <summary>--patience in merges; null for 2% of the size, at least 256.</summary>
    public int? Patience { get; set; }

    /// <summary>--normalizer: "nfc" or "none" (binary data).</summary>
    public string Normalizer { get; set; } = "nfc";

    public int Reserved { get; set; } = DefaultReserved;
    public bool NoChatTemplate { get; set; }
    public int ReportEvery { get; set; } = DefaultReportEvery;

    /// <summary>A schedule of stages, in order; empty for one stage at <see cref="Level"/>.</summary>
    public List<TokenizerStage> Stages { get; set; } = new();

    /// <summary>
    /// The model the estimates are for when there is no container: --hidden with --body-params
    /// or --layers (the body is then 12·layers·hidden²), --untied, --context.
    /// </summary>
    public int? Hidden { get; set; }

    public long? BodyParams { get; set; }
    public int? Layers { get; set; }
    public bool Untied { get; set; }
    public int? Context { get; set; }

    /// <summary>The run finds the sweet spot somewhere: the size is auto, or a stage runs to auto.</summary>
    public bool FindsSweetSpot => Mode == TokenizerMode.New
        ? (Stages.Count == 0 ? VocabAuto : Stages[^1].UntilVocab is "auto" || (Stages[^1].UntilVocab.Length == 0 && VocabAuto))
        : Change == TokenizerChangeKind.SweetSpot;

    /// <summary>A model to estimate for is given: a container, or the hidden size with the body or the layers.</summary>
    public bool HasModel => Container.Trim().Length > 0 || (Hidden is not null && (BodyParams is not null || Layers is not null));

    /// <summary>--apply: a new tokenizer is put into the container when the run finishes (generate with a container only).</summary>
    public bool ApplyAtEnd { get; set; }

    // ── the re-map (apply, adapt, generate --apply) ─────────────────────────

    /// <summary>--init: how a new token's embedding row starts: "mean" (the CLI's default), "first", "last" or "random".</summary>
    public string Init { get; set; } = "mean";

    /// <summary>--keep-removed: old tokens with no counterpart keep their rows, as ids past the new tokenizer's last.</summary>
    public bool KeepRemoved { get; set; }

    /// <summary>--drop-dependents: a drafter indexing the same vocabulary is detached instead of refusing the change.</summary>
    public bool DropDependents { get; set; }

    /// <summary>--sample-bytes for Estimate.</summary>
    public long SampleBytes { get; set; } = DefaultSampleBytes;

    /// <summary>Anything else, as typed, after everything else.</summary>
    public string ExtraArguments { get; set; } = string.Empty;

    public TokenizerSettings Clone()
    {
        var copy = (TokenizerSettings)MemberwiseClone();
        copy.DataFiles = new List<string>(DataFiles);
        copy.Splitters = new List<string>(Splitters);
        copy.SystemTokens = SystemTokens.Select(t => t.Clone()).ToList();
        copy.AddedSystemTokens = AddedSystemTokens.Select(t => t.Clone()).ToList();
        copy.UserTokens = new List<string>(UserTokens);
        copy.Pin = new List<string>(Pin);
        copy.Ban = new List<string>(Ban);
        copy.HardSplitters = new List<string>(HardSplitters);
        copy.Stages = Stages.Select(s => s.Clone()).ToList();
        return copy;
    }
}

/// <summary>
/// The amql-cli arguments of everything the Tokenizer page runs, after the command name <c>tokenizer</c>.
/// This is the one place the page's command lines are built.
/// </summary>
public static class TokenizerArguments
{
    public const string Command = "tokenizer";

    private static string N(long v) => v.ToString(CultureInfo.InvariantCulture);

    private static string N(double v) => TrainingArguments.Number(v);

    /// <summary>The split as the CLI writes it.</summary>
    public static string SplitText(TokenizerSettings s) => s.Split switch
    {
        TokenizerSplit.Whitespace => "whitespace",
        TokenizerSplit.None => "none",
        TokenizerSplit.Custom => "regex:" + s.SplitRegex,
        _ => "modern",
    };

    /// <summary><c>generate [&lt;container&gt;] --data … --out &lt;run&gt; [settings]</c>, or <c>adapt &lt;container&gt; --data … --out-run &lt;run&gt; …</c>.</summary>
    public static List<string> Start(TokenizerSettings s) => s.Mode == TokenizerMode.Adjust ? Adapt(s) : Generate(s);

    public static List<string> Generate(TokenizerSettings s)
    {
        var a = new List<string> { "generate" };
        if (s.Container.Trim().Length > 0) a.Add(s.Container.Trim());
        AddData(a, s);
        a.Add("--out");
        a.Add(s.RunDirectory.Trim());
        AddSettings(a, s, withVocab: true);
        if (s.ApplyAtEnd && s.Container.Trim().Length > 0)
        {
            a.Add("--apply");
            AddRemap(a, s);
        }
        a.AddRange(TrainingArguments.SplitArguments(s.ExtraArguments));
        return a;
    }

    public static List<string> Adapt(TokenizerSettings s)
    {
        var a = new List<string> { "adapt", s.Container.Trim() };
        AddData(a, s);
        a.Add("--out-run");
        a.Add(s.RunDirectory.Trim());
        switch (s.Change)
        {
            case TokenizerChangeKind.Grow:
                a.Add("--grow");
                a.Add(N(s.ChangeBy));
                break;
            case TokenizerChangeKind.Shrink:
                a.Add("--shrink");
                a.Add(N(s.ChangeBy));
                break;
            case TokenizerChangeKind.ToSize:
                a.Add("--vocab");
                a.Add(N(s.ChangeBy));
                break;
            case TokenizerChangeKind.SweetSpot:
                a.Add("--vocab");
                a.Add("auto");
                break;
        }
        AddSettings(a, s, withVocab: false);
        foreach (var text in s.Pin.Where(t => t.Length > 0))
        {
            a.Add("--pin");
            a.Add(text);
        }
        foreach (var text in s.Ban.Where(t => t.Length > 0))
        {
            a.Add("--ban");
            a.Add(text);
        }
        if (s.Output == TokenizerOutput.NewModel)
        {
            a.Add("--out");
            a.Add(s.NewModel.Trim());
        }
        else
        {
            a.Add("--in-place");
        }
        AddRemap(a, s);
        a.AddRange(TrainingArguments.SplitArguments(s.ExtraArguments));
        return a;
    }

    /// <summary>The re-map's choices, when not the CLI's defaults: --init, --keep-removed, --drop-dependents.</summary>
    private static void AddRemap(List<string> a, TokenizerSettings s)
    {
        if (s.Init is { Length: > 0 } init && init != "mean")
        {
            a.Add("--init");
            a.Add(init);
        }
        if (s.KeepRemoved) a.Add("--keep-removed");
        if (s.DropDependents) a.Add("--drop-dependents");
    }

    /// <summary><c>estimate [&lt;container&gt;] --data … --sample-bytes n --json [settings]</c>: the curve, no files.</summary>
    public static List<string> Estimate(TokenizerSettings s)
    {
        var a = new List<string> { "estimate" };
        if (s.Container.Trim().Length > 0) a.Add(s.Container.Trim());
        AddData(a, s);
        if (s.SampleBytes > 0)
        {
            a.Add("--sample-bytes");
            a.Add(N(s.SampleBytes));
        }
        a.Add("--json");
        AddSettings(a, s, withVocab: true);
        return a;
    }

    /// <summary><c>generate --out &lt;run&gt; --resume</c> with the data and model it was started with, when known.</summary>
    public static List<string> Resume(string runDirectory, string? container, IReadOnlyList<string> data, TokenizerModelInfo? model = null)
    {
        var a = new List<string> { "generate" };
        if (!string.IsNullOrWhiteSpace(container)) a.Add(container.Trim());
        foreach (var file in data)
        {
            a.Add("--data");
            a.Add(file);
        }
        a.Add("--out");
        a.Add(runDirectory);
        a.Add("--resume");
        // A run that finds the sweet spot needs its model again: without a container, the numbers its start logged.
        if (string.IsNullOrWhiteSpace(container) && model is { Hidden: { } hidden, BodyParams: { } body })
        {
            a.Add("--hidden");
            a.Add(hidden.ToString(CultureInfo.InvariantCulture));
            a.Add("--body-params");
            a.Add(body.ToString(CultureInfo.InvariantCulture));
            if (model.Tied == false) a.Add("--untied");
            if (model.ContextLength is { } context)
            {
                a.Add("--context");
                a.Add(context.ToString(CultureInfo.InvariantCulture));
            }
        }
        return a;
    }

    /// <summary>
    /// <c>apply &lt;container&gt; --tokenizer &lt;dir&gt; --in-place [--fresh] [re-map choices] [--data …] [--dry-run] --json</c>:
    /// a tokenizer into a model, in place (Undo: <see cref="Restore"/>). <paramref name="fresh"/> for a model not trained
    /// yet (a new tokenizer's): its embedding and head are made afresh. With <paramref name="dryRun"/> nothing is written,
    /// and the report (or the refusals) say what would be.
    /// </summary>
    public static List<string> Apply(string container, string tokenizerDirectory, bool fresh, TokenizerSettings? s = null,
        IReadOnlyList<string>? data = null, bool dryRun = false, string? outDirectory = null)
    {
        var a = new List<string> { "apply", container, "--tokenizer", tokenizerDirectory };
        if (outDirectory is { Length: > 0 })
        {
            a.Add("--out");
            a.Add(outDirectory);
        }
        else
        {
            a.Add("--in-place");
        }
        if (fresh) a.Add("--fresh");
        if (s is not null) AddRemap(a, s);
        foreach (var file in data ?? [])
        {
            a.Add("--data");
            a.Add(file);
        }
        if (dryRun) a.Add("--dry-run");
        a.Add("--json");
        return a;
    }

    /// <summary>
    /// Check first, for an adjustment: the model's own tokenizer applied to it with <c>--dry-run</c>, so the container's
    /// refusals (a drafter on the same vocabulary, a packed embedding, a file a server holds open, a non-empty new
    /// folder) and what would be left stale are said before anything is generated or written.
    /// </summary>
    public static List<string> CheckAdjust(TokenizerSettings s) =>
        Apply(s.Container.Trim(), s.Container.Trim(), fresh: false, s, dryRun: true,
            outDirectory: s.Output == TokenizerOutput.NewModel ? s.NewModel.Trim() : null);

    /// <summary><c>apply &lt;container&gt; --restore [&lt;undo-name&gt;] [--force]</c>: puts back what an in-place apply replaced (the newest by default).</summary>
    public static List<string> Restore(string container, string? undoName = null, bool force = false)
    {
        var a = new List<string> { "apply", container, "--restore" };
        if (undoName is { Length: > 0 }) a.Add(undoName);
        if (force) a.Add("--force");
        return a;
    }

    /// <summary><c>status &lt;run&gt;</c>.</summary>
    public static List<string> Status(string runDirectory) => new() { "status", runDirectory };

    /// <summary><c>inspect &lt;dir-or-container&gt; [--data f] [--top n]</c>.</summary>
    public static List<string> Inspect(string target, string? data = null, int? top = null)
    {
        var a = new List<string> { "inspect", target };
        if (!string.IsNullOrWhiteSpace(data))
        {
            a.Add("--data");
            a.Add(data);
        }
        if (top is { } n)
        {
            a.Add("--top");
            a.Add(N(n));
        }
        return a;
    }

    private static void AddData(List<string> a, TokenizerSettings s)
    {
        var data = s.DataList;
        foreach (var file in data.Count == 0 ? new List<string> { "" } : data)
        {
            a.Add("--data");
            a.Add(file);
        }
    }

    /// <summary>Every setting that is not at the CLI's default, in the order of the design's table.</summary>
    private static void AddSettings(List<string> a, TokenizerSettings s, bool withVocab)
    {
        void Add(string flag, string value)
        {
            a.Add(flag);
            a.Add(value);
        }
        // A new tokenizer says its level when it is not the default; an adjustment keeps the model's unless it differs.
        var keepLevel = s.Mode == TokenizerMode.Adjust ? TokenizerModelSpec.Level(s.Container.Trim()) ?? TokenizerLevel.Words : TokenizerLevel.Words;
        if (s.Level != keepLevel) Add("--level", TokenizerLevels.Name(s.Level));
        if (withVocab && !s.VocabAuto) Add("--vocab", N(s.Vocab));
        if (s.MinVocab is { } min) Add("--min-vocab", N(min));
        if (s.MaxVocab != TokenizerSettings.DefaultMaxVocab) Add("--max-vocab", N(s.MaxVocab));
        if (s.Split != TokenizerSplit.Modern) Add("--split", SplitText(s));
        if (s.DigitGroup != TokenizerSettings.DefaultDigitGroup) Add("--digit-group", N(s.DigitGroup));
        foreach (var splitter in s.Splitters.Where(x => x.Length > 0)) Add("--splitter", splitter);
        var hard = s.HardSplitters.Where(x => x.Length > 0).ToList();
        if (!(hard.Count == 1 && hard[0] == TokenizerSettings.DefaultHardSplitters))
        {
            // The default is "\n" alone; none is --no-hard-splitters, anything else is said in full.
            if (hard.Count == 0) a.Add("--no-hard-splitters");
            foreach (var h in hard) Add("--hard-splitter", h);
        }
        if (s.MaxTokenBytes != TokenizerSettings.DefaultMaxTokenBytes) Add("--max-token-bytes", N(s.MaxTokenBytes));
        if (s.MaxWordBytes != TokenizerSettings.DefaultMaxWordBytes) Add("--max-word-bytes", N(s.MaxWordBytes));
        if (s.MaxWords != TokenizerSettings.DefaultMaxWords) Add("--max-words", N(s.MaxWords));
        if (s.MinCount != TokenizerSettings.DefaultMinCount) Add("--min-count", N(s.MinCount));
        if (s.Support != 0) Add("--support", N(s.Support));
        foreach (var stage in s.Stages) Add("--stage", stage.Spec());
        if (s.Normalizer == "none") Add("--normalizer", "none");
        if (s.Reserved != TokenizerSettings.DefaultReserved) Add("--reserved", N(s.Reserved));
        // System tokens: a new tokenizer's as the difference to the defaults; an adjustment adds to the model's.
        a.AddRange(s.Mode == TokenizerMode.Adjust
            ? TokenizerSystemTokens.AddArguments(s.AddedSystemTokens)
            : s.SystemTokensFile.Trim().Length > 0
                ? new List<string> { "--system-tokens", s.SystemTokensFile.Trim() }
                : TokenizerSystemTokens.Arguments(s.SystemTokens));
        foreach (var token in s.UserTokens.Where(x => x.Length > 0)) Add("--token", token);
        if (s.NoChatTemplate) a.Add("--no-chat-template");
        if (s.MaxEmbeddingShare != TokenizerSettings.DefaultMaxEmbeddingShare) Add("--max-embedding-share", N(s.MaxEmbeddingShare));
        if (s.TrainTokens is { } tokens) Add("--train-tokens", N(tokens));
        if (s.Epochs != TokenizerSettings.DefaultEpochs) Add("--epochs", N(s.Epochs));
        if (s.Patience is { } patience) Add("--patience", N(patience));
        if (s.ReportEvery != TokenizerSettings.DefaultReportEvery) Add("--report-every", N(s.ReportEvery));
        // The model's size only matters when there is no container to read it from.
        if (s.Container.Trim().Length == 0)
        {
            if (s.Hidden is { } hidden)
            {
                Add("--hidden", N(hidden));
                if (s.BodyParams is { } body) Add("--body-params", N(body));
                else if (s.Layers is { } layers) Add("--layers", N(layers));
                if (s.Untied) a.Add("--untied");
                if (s.Context is { } context) Add("--context", N(context));
            }
        }
    }

    /// <summary>The whole command line as text, for showing and copying.</summary>
    public static string CommandLine(IEnumerable<string> arguments) =>
        "amql-cli " + Command + " " + string.Join(' ', arguments.Select(a =>
            a.Length == 0 || a.Any(char.IsWhiteSpace) || a.Contains('"') ? "\"" + a.Replace("\"", "\\\"") + "\"" : a));

    /// <summary>What stops a run from starting, in words for the person filling the form in (empty when it can start).</summary>
    public static List<string> Problems(TokenizerSettings s, bool estimate = false)
    {
        var problems = new List<string>();
        string container = s.Container.Trim();
        if (s.Mode == TokenizerMode.Adjust && container.Length == 0)
        {
            problems.Add("Choose the trained model whose tokenizer is to change.");
        }
        else if (container.Length > 0 && !File.Exists(Path.Combine(container, "index.json")))
        {
            problems.Add($"{container} is not a container (it has no index.json).");
        }
        if (s.DataList.Count == 0)
        {
            problems.Add("Choose the data the tokenizer is made from.");
        }
        foreach (var file in s.DataList.Where(f => !Amql.Hf.Datasets.DataFiles.Exists(f)))
        {
            problems.Add($"The data file does not exist: {file}");
        }
        if (!estimate)
        {
            if (s.RunDirectory.Trim().Length == 0)
            {
                problems.Add("Give the run a folder.");
            }
            else if (TokenizerRuns.IsRun(s.RunDirectory.Trim()))
            {
                problems.Add($"{s.RunDirectory.Trim()} already holds a tokenizer run. Show or resume it from the list of runs, or give this one another name.");
            }
            if (s.Mode == TokenizerMode.Adjust && s.Output == TokenizerOutput.NewModel)
            {
                string target = s.NewModel.Trim();
                if (target.Length == 0)
                {
                    problems.Add("Give the new model a folder.");
                }
                else if (Directory.Exists(target) && Directory.EnumerateFileSystemEntries(target).Any())
                {
                    problems.Add($"The new model's folder is not empty: {target}");
                }
            }
        }
        if (s.Mode == TokenizerMode.Adjust && container.Length > 0 && File.Exists(Path.Combine(container, "index.json")) &&
            !File.Exists(Path.Combine(container, Tb.TokenizerSpec.FileName)))
        {
            problems.Add($"{Path.GetFileName(container.TrimEnd('/', '\\'))}'s tokenizer was not made by the tokenizer generator (it has no {Tb.TokenizerSpec.FileName}), " +
                         "so it cannot be adjusted: an adjustment continues from the generator's own settings and merges. Make a new tokenizer for it " +
                         "instead (New tokenizer), and put it in with tokenizer apply.");
        }
        if (s.Init is not ("mean" or "first" or "last" or "random"))
        {
            problems.Add("A new token's row starts as mean, first, last or random.");
        }
        if (s.Mode == TokenizerMode.Adjust && s.Change is TokenizerChangeKind.Grow or TokenizerChangeKind.Shrink or TokenizerChangeKind.ToSize && s.ChangeBy < 1)
        {
            problems.Add("The size to grow, shrink or go to must be at least 1.");
        }
        if (s.Mode == TokenizerMode.New && !s.VocabAuto && s.Vocab < 256)
        {
            problems.Add("A tokenizer has at least the 256 bytes: the size must be 256 or more.");
        }
        if (s.MaxVocab < 256 || (s.MinVocab is { } min && min > s.MaxVocab))
        {
            problems.Add("The largest size must be at least 256, and not below the smallest.");
        }
        if (s.Split == TokenizerSplit.Custom)
        {
            if (s.SplitRegex.Length == 0)
            {
                problems.Add("A custom split needs its regular expression.");
            }
            else
            {
                try
                {
                    _ = new Regex(s.SplitRegex);
                }
                catch (ArgumentException e)
                {
                    problems.Add($"The custom split is not a regular expression: {e.Message}");
                }
            }
        }
        if (s.MaxTokenBytes < 1 || s.MaxWordBytes < 1 || s.MaxWords < 1 || s.MinCount < 1 || s.DigitGroup < 1)
        {
            problems.Add("The length limits, the digit group and the least count are 1 or more.");
        }
        if (!(s.MaxEmbeddingShare is > 0 and <= 1))
        {
            problems.Add("The largest embedding share is more than 0 and at most 1 (0.30 is 30%).");
        }
        if (s.Normalizer is not ("nfc" or "none"))
        {
            problems.Add("The normaliser is nfc or none.");
        }
        if (s.Mode == TokenizerMode.New && s.FindsSweetSpot && !s.HasModel)
        {
            problems.Add("Finding the sweet spot needs the model it is for: choose the model, or give its hidden size with its other weights or its layers (Advanced), or give a number of tokens.");
        }
        if (s.Container.Trim().Length == 0 && s.Hidden is not null && s.BodyParams is null && s.Layers is null)
        {
            problems.Add("The hidden size needs the model's other weights or its number of layers beside it.");
        }
        problems.AddRange(TokenizerSystemTokens.Problems(s));
        return problems;
    }
}

// ── the log ─────────────────────────────────────────────────────────────────

/// <summary>The size the auto search settled on, or the best so far: <c>{vocab, cost, bound_by}</c>.</summary>
public sealed record TokenizerBest(int Vocab, double? Cost, string? BoundBy);

/// <summary>The corpus a run reads (<c>start.corpus</c>: <c>files</c> is a count; the paths are the spec's <c>data</c>).</summary>
public sealed record TokenizerCorpus
{
    /// <summary>The data files, from the run's spec (<c>spec.data</c>); empty when it does not say.</summary>
    public IReadOnlyList<string> Files { get; init; } = [];

    public int FileCount { get; init; }
    public long Documents { get; init; }
    public long AddedTokens { get; init; }
    public long Bytes { get; init; }
    public long Pieces { get; init; }
    public long DistinctPieces { get; init; }
    public string? Hash { get; init; }
}

/// <summary>The model a run estimates for (<c>start.model</c>).</summary>
public sealed record TokenizerModelInfo
{
    public string? Container { get; init; }
    public int? Hidden { get; init; }
    public bool? Tied { get; init; }
    public long? BodyParams { get; init; }
    public long? ActiveBodyParams { get; init; }
    public int? ContextLength { get; init; }
    public double? BytesPerParam { get; init; }
}

/// <summary>One measurement of the curve (a <c>point</c> line, or a point of an estimate).</summary>
public sealed record TokenizerPoint
{
    public int Vocab { get; init; }
    public int? Merges { get; init; }
    public long? Tokens { get; init; }
    public double? BytesPerToken { get; init; }
    public double? Cost { get; init; }
    public double? CostRelative { get; init; }
    public long? Params { get; init; }
    public long? EmbeddingParams { get; init; }
    public double? EmbeddingShare { get; init; }
    public long? ModelBytes { get; init; }
    public long? TrainBytes { get; init; }
    public long? LastCount { get; init; }
    public bool? SupportOk { get; init; }
    public double? EntropyBitsPerByte { get; init; }
    public double? WordCoverage { get; init; }
    public int? LongestTokenBytes { get; init; }
    public IReadOnlyList<string> Newest { get; init; } = [];
    public double? MergesPerSecond { get; init; }
    public double? EtaSeconds { get; init; }
    public TokenizerBest? Best { get; init; }

    /// <summary>The stage index (0 first), its level, and the context's reach in bytes (null without a context length).</summary>
    public int? Stage { get; init; }

    public string? Level { get; init; }
    public double? ContextBytes { get; init; }
}

/// <summary>One line of <c>tokenizer.log.jsonl</c>. Fields an event does not carry are null.</summary>
public sealed record TokenizerEvent(string Kind)
{
    public DateTime? Time { get; init; }

    // start
    public string? Spec { get; init; }
    public TokenizerCorpus? Corpus { get; init; }
    public TokenizerModelInfo? Model { get; init; }
    public string? ResumedFrom { get; init; }

    // stage
    public int? Index { get; init; }
    public string? Level { get; init; }
    public string? UntilVocab { get; init; }
    public IReadOnlyDictionary<string, string> Limits { get; init; } = new Dictionary<string, string>();

    // point
    public TokenizerPoint? Point { get; init; }

    // control: applied is a list of field names, refused field → reason
    public long? Seq { get; init; }
    public IReadOnlyList<string> Applied { get; init; } = [];
    public IReadOnlyDictionary<string, string> Refused { get; init; } = new Dictionary<string, string>();
    public int? TruncatedTo { get; init; }

    // paused, resumed, sweet_spot, snapshot, done
    public int? Vocab { get; init; }
    public string? BoundBy { get; init; }
    public double? Cost { get; init; }
    public double? BytesPerToken { get; init; }
    public long? Params { get; init; }
    public string? Path { get; init; }
    public long? Tokens { get; init; }
    public double? EmbeddingShare { get; init; }
    public double? Seconds { get; init; }
    public IReadOnlyList<string> Files { get; init; } = [];
    public string? StoppedBecause { get; init; }

    // error
    public string? Message { get; init; }
}

/// <summary>Reads the generator's log lines. The one place their JSON is read.</summary>
public static class TokenizerLog
{
    public const string FileName = "tokenizer.log.jsonl";

    /// <summary>A line as an event, or null when it is empty, cut short or not a log line.</summary>
    public static TokenizerEvent? Parse(string line)
    {
        if (string.IsNullOrWhiteSpace(line))
        {
            return null;
        }
        try
        {
            using var doc = JsonDocument.Parse(line);
            return FromElement(doc.RootElement);
        }
        catch (JsonException)
        {
            return null;
        }
    }

    /// <summary>An event from a JSON object with <c>"event"</c>; null for anything else.</summary>
    public static TokenizerEvent? FromElement(JsonElement o)
    {
        if (o.ValueKind != JsonValueKind.Object || J.Text(o, "event") is not { Length: > 0 } kind)
        {
            return null;
        }
        var e = new TokenizerEvent(kind)
        {
            Time = J.Text(o, "time") is { } t && DateTime.TryParse(t, CultureInfo.InvariantCulture, DateTimeStyles.RoundtripKind, out var at) ? at : null,
        };
        switch (kind)
        {
            case "start":
                var specData = o.TryGetProperty("spec", out var specObj) ? J.Strings(specObj, "data") : [];
                return e with
                {
                    Spec = o.TryGetProperty("spec", out var spec) && spec.ValueKind != JsonValueKind.Null ? spec.GetRawText() : null,
                    Corpus = o.TryGetProperty("corpus", out var corpus) && corpus.ValueKind == JsonValueKind.Object ? Corpus(corpus, specData) : null,
                    Model = o.TryGetProperty("model", out var model) && model.ValueKind == JsonValueKind.Object ? Model(model) : null,
                    ResumedFrom = o.TryGetProperty("resumed_from", out var r) && r.ValueKind is not (JsonValueKind.Null or JsonValueKind.Undefined)
                        ? (r.ValueKind == JsonValueKind.String ? r.GetString() : r.GetRawText())
                        : null,
                };
            case "stage":
                var limits = new Dictionary<string, string>(StringComparer.Ordinal);
                if (o.TryGetProperty("limits", out var l) && l.ValueKind == JsonValueKind.Object)
                {
                    foreach (var p in l.EnumerateObject())
                    {
                        limits[p.Name] = J.Scalar(p.Value);
                    }
                }
                foreach (var name in new[] { "max_token_bytes", "max_word_bytes", "max_words", "min_count" })
                {
                    if (o.TryGetProperty(name, out var v) && v.ValueKind != JsonValueKind.Null)
                    {
                        limits[name] = J.Scalar(v);
                    }
                }
                return e with
                {
                    Index = (int?)J.Long(o, "index"),
                    Level = J.Scalar(o, "level"),
                    UntilVocab = J.Scalar(o, "until_vocab"),
                    Limits = limits,
                };
            case "point":
                return e with { Point = Point(o), Vocab = (int?)J.Long(o, "vocab") };
            case "control":
                return e with
                {
                    Seq = J.Long(o, "seq"),
                    Applied = J.Strings(o, "applied"),
                    Refused = Reasons(o, "refused"),
                    TruncatedTo = (int?)J.Long(o, "truncated_to"),
                };
            case "error":
                return e with { Message = J.Text(o, "message") };
            default:
                // paused, resumed, sweet_spot, snapshot, done: a few plain fields each.
                return e with
                {
                    Vocab = (int?)J.Long(o, "vocab"),
                    BoundBy = J.Text(o, "bound_by"),
                    Cost = J.Number(o, "cost"),
                    BytesPerToken = J.Number(o, "bytes_per_token"),
                    Params = J.Long(o, "params"),
                    Path = J.Text(o, "path"),
                    Tokens = J.Long(o, "tokens"),
                    EmbeddingShare = J.Number(o, "embedding_share"),
                    Seconds = J.Number(o, "seconds"),
                    Files = J.Strings(o, "files"),
                    StoppedBecause = J.Text(o, "stopped_because"),
                    Message = J.Text(o, "message"),
                };
        }
    }

    /// <summary>A point's fields (the same in a <c>point</c> line and in an estimate's curve).</summary>
    public static TokenizerPoint Point(JsonElement o) => new()
    {
        Vocab = (int)(J.Long(o, "vocab") ?? 0),
        Merges = (int?)J.Long(o, "merges"),
        Tokens = J.Long(o, "tokens"),
        BytesPerToken = J.Number(o, "bytes_per_token"),
        Cost = J.Number(o, "cost"),
        CostRelative = J.Number(o, "cost_relative"),
        Params = J.Long(o, "params"),
        EmbeddingParams = J.Long(o, "embedding_params"),
        EmbeddingShare = J.Number(o, "embedding_share"),
        ModelBytes = J.Long(o, "model_bytes"),
        TrainBytes = J.Long(o, "train_bytes"),
        LastCount = J.Long(o, "last_count"),
        SupportOk = J.Bool(o, "support_ok"),
        EntropyBitsPerByte = J.Number(o, "entropy_bits_per_byte"),
        WordCoverage = J.Number(o, "word_coverage"),
        LongestTokenBytes = (int?)J.Long(o, "longest_token_bytes"),
        Newest = J.Strings(o, "newest"),
        MergesPerSecond = J.Number(o, "merges_per_second"),
        EtaSeconds = J.Number(o, "eta_seconds"),
        Best = o.TryGetProperty("best", out var b) && b.ValueKind == JsonValueKind.Object && J.Long(b, "vocab") is { } bv
            ? new TokenizerBest((int)bv, J.Number(b, "cost"), J.Text(b, "bound_by"))
            : null,
        Stage = (int?)J.Long(o, "stage"),
        Level = J.Text(o, "level"),
        ContextBytes = J.Number(o, "context_bytes"),
    };

    private static TokenizerCorpus Corpus(JsonElement o, IReadOnlyList<string> data)
    {
        return new TokenizerCorpus
        {
            Files = data,
            FileCount = (int)(J.Long(o, "files") ?? data.Count),
            Documents = J.Long(o, "documents") ?? 0,
            AddedTokens = J.Long(o, "added_tokens") ?? 0,
            Bytes = J.Long(o, "bytes") ?? 0,
            Pieces = J.Long(o, "pieces") ?? 0,
            DistinctPieces = J.Long(o, "distinct_pieces") ?? 0,
            Hash = J.Text(o, "hash"),
        };
    }

    private static TokenizerModelInfo Model(JsonElement o) => new()
    {
        Container = J.Text(o, "container"),
        Hidden = (int?)J.Long(o, "hidden"),
        Tied = J.Bool(o, "tied"),
        BodyParams = J.Long(o, "body_params"),
        ActiveBodyParams = J.Long(o, "active_body_params"),
        ContextLength = (int?)J.Long(o, "context_length"),
        BytesPerParam = J.Number(o, "bytes_per_param"),
    };

    /// <summary><c>refused</c>: an object of field → reason.</summary>
    private static IReadOnlyDictionary<string, string> Reasons(JsonElement o, string name)
    {
        var d = new Dictionary<string, string>(StringComparer.Ordinal);
        if (o.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.Object)
        {
            foreach (var p in v.EnumerateObject())
            {
                d[p.Name] = J.Scalar(p.Value);
            }
        }
        return d;
    }
}

/// <summary>Small JSON readers, lenient about what is missing.</summary>
internal static class J
{
    public static double? Number(JsonElement o, string name) =>
        o.ValueKind != JsonValueKind.Object || !o.TryGetProperty(name, out var v) ? null
        : v.ValueKind == JsonValueKind.Number ? v.GetDouble()
        : v.ValueKind == JsonValueKind.String && double.TryParse(v.GetString(), NumberStyles.Float, CultureInfo.InvariantCulture, out var d) ? d
        : null;

    public static long? Long(JsonElement o, string name) =>
        o.ValueKind == JsonValueKind.Object && o.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.Number && v.TryGetDouble(out var d) ? (long)d : null;

    public static bool? Bool(JsonElement o, string name) =>
        o.ValueKind == JsonValueKind.Object && o.TryGetProperty(name, out var v) ? v.ValueKind switch
        {
            JsonValueKind.True => true,
            JsonValueKind.False => false,
            _ => null,
        } : null;

    public static string? Text(JsonElement o, string name) =>
        o.ValueKind == JsonValueKind.Object && o.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;

    /// <summary>A string, a number or a boolean as text; null when absent or null.</summary>
    public static string? Scalar(JsonElement o, string name) =>
        o.ValueKind == JsonValueKind.Object && o.TryGetProperty(name, out var v) && v.ValueKind is not (JsonValueKind.Null or JsonValueKind.Undefined) ? Scalar(v) : null;

    public static string Scalar(JsonElement v) => v.ValueKind switch
    {
        JsonValueKind.String => v.GetString() ?? "",
        JsonValueKind.Number => v.GetRawText(),
        JsonValueKind.True => "true",
        JsonValueKind.False => "false",
        JsonValueKind.Null => "",
        _ => v.GetRawText(),
    };

    public static IReadOnlyList<string> Strings(JsonElement o, string name) =>
        o.ValueKind == JsonValueKind.Object && o.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.Array
            ? v.EnumerateArray().Where(x => x.ValueKind == JsonValueKind.String).Select(x => x.GetString()!).ToList()
            : [];
}

/// <summary>
/// Follows a log file the CLI is appending to: each call returns the complete
/// lines added since the last one. The file is opened for the read and closed
/// again, and a line still being written is left for the next call.
/// </summary>
public sealed class TokenizerLogReader
{
    private long _offset;

    public TokenizerLogReader(string path) => Path = path;

    public string Path { get; }

    public List<TokenizerEvent> ReadNew()
    {
        var events = new List<TokenizerEvent>();
        byte[] bytes;
        try
        {
            using var file = new FileStream(Path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            if (file.Length < _offset)
            {
                _offset = 0;        // the log was replaced by a shorter one
            }
            if (file.Length == _offset)
            {
                return events;
            }
            file.Seek(_offset, SeekOrigin.Begin);
            bytes = new byte[file.Length - _offset];
            int read = 0;
            while (read < bytes.Length)
            {
                int n = file.Read(bytes, read, bytes.Length - read);
                if (n <= 0)
                {
                    break;
                }
                read += n;
            }
            if (read < bytes.Length)
            {
                Array.Resize(ref bytes, read);
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return events;      // not there yet, or busy for a moment
        }
        int end = Array.LastIndexOf(bytes, (byte)'\n');
        if (end < 0)
        {
            return events;
        }
        _offset += end + 1;
        foreach (var line in Encoding.UTF8.GetString(bytes, 0, end).Split('\n'))
        {
            if (TokenizerLog.Parse(line) is { } e)
            {
                events.Add(e);
            }
        }
        return events;
    }
}

// ── the numbers a run shows ─────────────────────────────────────────────────

/// <summary>How a run's log says it ended.</summary>
public enum TokenizerEnd
{
    /// <summary>The log does not end with an ending: the run is going, or was cut off.</summary>
    None,
    Finished,
    Failed,
}

/// <summary>The run's answer to one control request.</summary>
public sealed record TokenizerControlAnswer(long Seq, IReadOnlyList<string> Applied, IReadOnlyDictionary<string, string> Refused, int? TruncatedTo)
{
    /// <summary>"applied vocab, level · refused split: needs the corpus read again · rolled back to 12,000".</summary>
    public string Summary
    {
        get
        {
            var parts = new List<string>();
            if (Applied.Count > 0) parts.Add("applied " + string.Join(", ", Applied));
            if (Refused.Count > 0) parts.Add("refused " + string.Join("; ", Refused.Select(r => r.Value.Length > 0 ? $"{r.Key}: {r.Value}" : r.Key)));
            if (TruncatedTo is { } t) parts.Add($"rolled back to {t:N0}");
            return parts.Count == 0 ? "nothing to change" : string.Join(" · ", parts);
        }
    }
}

/// <summary>
/// The numbers a tokenizer run shows, built up from its log events in order.
/// The curve is kept in vocabulary order: a rollback (or a point below the last
/// one) drops the points past it, as the merges past it are gone.
/// </summary>
public sealed class TokenizerProgress
{
    private readonly List<string> _newest = new();

    public bool Started { get; private set; }
    public string? Spec { get; private set; }
    public TokenizerCorpus? Corpus { get; private set; }
    public TokenizerModelInfo? Model { get; private set; }
    public string? ResumedFrom { get; private set; }

    /// <summary>The stage being run (its index and level), when the run has stages.</summary>
    public int? StageIndex { get; private set; }

    public string? StageLevel { get; private set; }
    public string? StageUntil { get; private set; }

    /// <summary>The curve so far, by vocabulary size.</summary>
    public List<TokenizerPoint> Points { get; } = new();

    public TokenizerPoint? Latest => Points.Count > 0 ? Points[^1] : null;

    /// <summary>The best size so far, as the run judges it.</summary>
    public TokenizerBest? Best { get; private set; }

    /// <summary>The size the auto search settled on (a <c>sweet_spot</c> line).</summary>
    public TokenizerBest? SweetSpot { get; private set; }

    /// <summary>The share the embedding may take (from the run's settings, then control requests).</summary>
    public double MaxEmbeddingShare { get; private set; } = TokenizerSettings.DefaultMaxEmbeddingShare;

    public bool Paused { get; private set; }
    public TokenizerEnd End { get; private set; }

    /// <summary>The <c>done</c> line's facts.</summary>
    public TokenizerEvent? Done { get; private set; }

    public string? Error { get; private set; }
    public DateTime? StartedAt { get; private set; }
    public DateTime? LastEventTime { get; private set; }

    /// <summary>The run's answers to control requests, by seq.</summary>
    public Dictionary<long, TokenizerControlAnswer> Answers { get; } = new();

    /// <summary>The highest seq the run has answered.</summary>
    public long LastAnsweredSeq { get; private set; }

    public List<(int Vocab, string Path)> Snapshots { get; } = new();

    /// <summary>The tokens most recently made, newest first (the log's <c>newest</c> lists, without repeats).</summary>
    public IReadOnlyList<string> Newest => _newest;

    /// <summary>The longest of the tokens seen made (by UTF-8 length), longest first.</summary>
    public IReadOnlyList<string> Longest => _newest.Concat(_seenLong).Distinct().OrderByDescending(t => Encoding.UTF8.GetByteCount(t)).ThenBy(t => t, StringComparer.Ordinal).Take(12).ToList();

    private readonly List<string> _seenLong = new();

    /// <summary>What happened besides numbers: stages, pauses, snapshots, refusals.</summary>
    public List<string> Notes { get; } = new();

    public void Apply(TokenizerEvent e)
    {
        LastEventTime = e.Time ?? LastEventTime;
        switch (e.Kind)
        {
            case "start":
                Started = true;
                StartedAt ??= e.Time;
                End = TokenizerEnd.None;
                Error = null;
                Done = null;
                Paused = false;
                Spec = e.Spec ?? Spec;
                Corpus = e.Corpus ?? Corpus;
                Model = e.Model ?? Model;
                ResumedFrom = e.ResumedFrom;
                if (Spec is not null && ShareFromSpec(Spec) is { } share)
                {
                    MaxEmbeddingShare = share;
                }
                break;
            case "stage":
                StageIndex = e.Index;
                StageLevel = e.Level;
                StageUntil = e.UntilVocab;
                Notes.Add($"Stage {(e.Index ?? 0) + 1}: {e.Level}" + (e.UntilVocab is { Length: > 0 } u ? $" until {u}" : ""));
                break;
            case "point" when e.Point is { } p:
                AddPoint(p);
                if (p.Best is { } best) Best = best;
                foreach (var t in p.Newest.Reverse())
                {
                    _newest.Remove(t);
                    _newest.Insert(0, t);
                    _seenLong.Add(t);
                }
                if (_newest.Count > 40) _newest.RemoveRange(40, _newest.Count - 40);
                if (_seenLong.Count > 400)
                {
                    var keep = _seenLong.Distinct().OrderByDescending(t => Encoding.UTF8.GetByteCount(t)).Take(40).ToList();
                    _seenLong.Clear();
                    _seenLong.AddRange(keep);
                }
                break;
            case "control":
                var answer = new TokenizerControlAnswer(e.Seq ?? 0, e.Applied, e.Refused, e.TruncatedTo);
                if (e.Seq is { } seq)
                {
                    Answers[seq] = answer;
                    LastAnsweredSeq = Math.Max(LastAnsweredSeq, seq);
                }
                if (e.TruncatedTo is { } to)
                {
                    Points.RemoveAll(x => x.Vocab > to);
                }
                foreach (var (field, reason) in e.Refused)
                {
                    Notes.Add($"Refused {field}" + (reason.Length > 0 ? $": {reason}" : ""));
                }
                break;
            case "paused":
                Paused = true;
                break;
            case "resumed":
                Paused = false;
                break;
            case "sweet_spot" when e.Vocab is { } v:
                SweetSpot = new TokenizerBest(v, e.Cost, e.BoundBy);
                break;
            case "snapshot":
                Snapshots.Add((e.Vocab ?? 0, e.Path ?? ""));
                Notes.Add($"Snapshot at {e.Vocab:N0}" + (e.Path is { Length: > 0 } path ? $" in {path}" : ""));
                break;
            case "done":
                Done = e;
                End = TokenizerEnd.Finished;
                Paused = false;
                break;
            case "error":
                Error = e.Message ?? "the run reported an error";
                End = TokenizerEnd.Failed;
                Paused = false;
                break;
        }
    }

    public void Apply(IEnumerable<TokenizerEvent> events)
    {
        foreach (var e in events)
        {
            Apply(e);
        }
    }

    /// <summary>A point of the curve: a point at or below the last one first drops the points from it on (they were rolled back).</summary>
    public void AddPoint(TokenizerPoint p)
    {
        if (Points.Count > 0 && p.Vocab <= Points[^1].Vocab)
        {
            Points.RemoveAll(x => x.Vocab >= p.Vocab);
        }
        Points.Add(p);
    }

    /// <summary>The progress a log file holds so far (empty when there is no file).</summary>
    public static TokenizerProgress FromLog(string path)
    {
        var progress = new TokenizerProgress();
        progress.Apply(new TokenizerLogReader(path).ReadNew());
        return progress;
    }

    /// <summary>The share limit the run took from a control request (the answer names the field, the request holds the value).</summary>
    public void TookEmbeddingShare(double share) => MaxEmbeddingShare = share;

    private static double? ShareFromSpec(string spec)
    {
        try
        {
            using var doc = JsonDocument.Parse(spec);
            return J.Number(doc.RootElement, "max_embedding_share");
        }
        catch (JsonException)
        {
            return null;
        }
    }

    // ── what the chart marks ────────────────────────────────────────────────

    /// <summary>The point of least compute per byte on the curve so far.</summary>
    public TokenizerPoint? CostMinimum => TokenizerCurve.CostMinimum(Points);

    /// <summary>The largest size whose newest token can still be learned, once a later one cannot; null before that.</summary>
    public int? SupportBound => TokenizerCurve.SupportBound(Points);

    /// <summary>The largest size within the embedding-share limit, once a later one passes it; null before that.</summary>
    public int? ShareBound => TokenizerCurve.ShareBound(Points, MaxEmbeddingShare);

    /// <summary>Bytes of context a model reaches at the latest size: its context length times bytes per token.</summary>
    public double? ContextReachBytes => Model?.ContextLength is { } ctx && Latest?.BytesPerToken is { } bpt ? ctx * bpt : null;
}

/// <summary>The marks on a curve, worked out from its points.</summary>
public static class TokenizerCurve
{
    public static TokenizerPoint? CostMinimum(IReadOnlyList<TokenizerPoint> points) =>
        points.Where(p => p.Cost is { } c && double.IsFinite(c)).MinBy(p => p.Cost!.Value)
        ?? points.Where(p => p.CostRelative is { } c && double.IsFinite(c)).MinBy(p => p.CostRelative!.Value);

    public static int? SupportBound(IReadOnlyList<TokenizerPoint> points)
    {
        int? lastOk = null;
        foreach (var p in points)
        {
            if (p.SupportOk == true) lastOk = p.Vocab;
            else if (p.SupportOk == false && lastOk is not null) return lastOk;
        }
        return null;
    }

    public static int? ShareBound(IReadOnlyList<TokenizerPoint> points, double limit)
    {
        int? lastOk = null;
        foreach (var p in points)
        {
            if (p.EmbeddingShare is not { } share) continue;
            if (share <= limit) lastOk = p.Vocab;
            else if (lastOk is not null) return lastOk;
        }
        return null;
    }
}

/// <summary>What <c>tokenizer estimate --json</c> printed: the curve and the size it would settle on.</summary>
public sealed class TokenizerEstimate
{
    public List<TokenizerPoint> Points { get; } = new();
    public TokenizerBest? SweetSpot { get; set; }
    public TokenizerCorpus? Corpus { get; set; }
    public TokenizerModelInfo? Model { get; set; }
    public double MaxEmbeddingShare { get; set; } = TokenizerSettings.DefaultMaxEmbeddingShare;

    /// <summary>
    /// Reads what <c>tokenizer estimate --json</c> prints: an object with the run's result
    /// (<c>vocab</c>, <c>tokens</c>, <c>bytes_per_token</c>, …, <c>stopped_because</c>), <c>corpus</c>,
    /// <c>sweet_spot</c> <c>{vocab, bound_by, cost}</c>, <c>model</c> (or null) and <c>curve</c>, every
    /// point as the log's <c>point</c> lines have it. Null when it is not that.
    /// </summary>
    public static TokenizerEstimate? Parse(string text)
    {
        try
        {
            using var doc = JsonDocument.Parse(text.Trim());
            var root = doc.RootElement;
            if (root.ValueKind != JsonValueKind.Object || !root.TryGetProperty("curve", out var curve) || curve.ValueKind != JsonValueKind.Array)
            {
                return null;
            }
            var result = new TokenizerEstimate { StoppedBecause = J.Text(root, "stopped_because") };
            var progress = new TokenizerProgress();
            foreach (var p in curve.EnumerateArray())
            {
                if (p.ValueKind == JsonValueKind.Object && J.Long(p, "vocab") is not null)
                {
                    progress.AddPoint(TokenizerLog.Point(p));
                }
            }
            result.Points.AddRange(progress.Points);
            if (root.TryGetProperty("sweet_spot", out var b) && b.ValueKind == JsonValueKind.Object && J.Long(b, "vocab") is { } v)
            {
                result.SweetSpot = new TokenizerBest((int)v, J.Number(b, "cost"), J.Text(b, "bound_by"));
            }
            if (root.TryGetProperty("corpus", out var corpus) && corpus.ValueKind == JsonValueKind.Object &&
                TokenizerLog.FromElement(Wrap("start", corpus, "corpus")) is { Corpus: { } c })
            {
                result.Corpus = c;
            }
            if (root.TryGetProperty("model", out var model) && model.ValueKind == JsonValueKind.Object &&
                TokenizerLog.FromElement(Wrap("start", model, "model")) is { Model: { } m })
            {
                result.Model = m;
            }
            return result;
        }
        catch (JsonException)
        {
            return null;
        }
    }

    /// <summary>Why the estimate's run ended: <c>sweet_spot</c>, <c>target</c>, <c>exhausted</c>.</summary>
    public string? StoppedBecause { get; set; }

    private static JsonElement Wrap(string kind, JsonElement inner, string name)
    {
        var o = new JsonObject { ["event"] = kind, [name] = JsonNode.Parse(inner.GetRawText()) };
        return JsonDocument.Parse(o.ToJsonString()).RootElement.Clone();
    }

    /// <summary>"Sweet spot 24,576 tokens (bound by compute) · 4.21 bytes a token".</summary>
    public string Summary()
    {
        var parts = new List<string>();
        if (SweetSpot is { } best)
        {
            var at = Points.LastOrDefault(p => p.Vocab <= best.Vocab);
            parts.Add($"Sweet spot {best.Vocab:N0} tokens" + (best.BoundBy is { } by ? $" ({TokenizerFormat.Bound(by)})" : ""));
            if (at?.BytesPerToken is { } bpt) parts.Add($"{bpt:0.00} bytes a token");
            if (at?.Params is { } p) parts.Add($"model {TokenizerFormat.Count(p)} parameters" + (at.EmbeddingShare is { } share ? $", {share * 100:0}% embedding" : ""));
        }
        if (Points.Count > 0)
        {
            parts.Add($"curve measured to {Points[^1].Vocab:N0}");
        }
        return parts.Count == 0 ? "The estimate gave no curve." : string.Join(" · ", parts);
    }
}

/// <summary>How the page writes numbers.</summary>
public static class TokenizerFormat
{
    /// <summary>1.2 K, 34 M, 1.1 B.</summary>
    public static string Count(double n) => Math.Abs(n) switch
    {
        >= 1e9 => $"{n / 1e9:0.##} B",
        >= 1e6 => $"{n / 1e6:0.#} M",
        >= 1e4 => $"{n / 1e3:0} K",
        _ => n.ToString("N0", CultureInfo.CurrentCulture),
    };

    public static string Bytes(double b) => Math.Abs(b) switch
    {
        >= 1L << 40 => $"{b / (1L << 40):0.0} TB",
        >= 1L << 30 => $"{b / (1L << 30):0.0} GB",
        >= 1L << 20 => $"{b / (1L << 20):0.0} MB",
        >= 1L << 10 => $"{b / 1024:0} KB",
        _ => $"{b:0} B",
    };

    /// <summary>The bound's name in words.</summary>
    public static string Bound(string? boundBy) => boundBy switch
    {
        "cost" => "least compute per byte",
        "support" => "rarest learnable token",
        "share" => "embedding-share limit",
        "max_vocab" => "largest size allowed",
        null or "" => "",
        _ => boundBy,
    };

    /// <summary>Why the run stopped, in words.</summary>
    public static string Stopped(string? because) => because switch
    {
        "target" => "reached the size asked for",
        "sweet_spot" => "found the sweet spot",
        "exhausted" => "nothing left to merge",
        "stopped" => "stopped by request",
        null or "" => "finished",
        _ => because,
    };

    /// <summary>A token with what cannot be seen made visible: spaces as ␣, newlines as ⏎, tabs as ⇥, other controls as \xNN.</summary>
    public static string Visible(string token)
    {
        var sb = new StringBuilder(token.Length);
        foreach (char c in token)
        {
            sb.Append(c switch
            {
                ' ' => "␣",
                '\n' => "⏎",
                '\r' => "␍",
                '\t' => "⇥",
                _ when char.IsControl(c) => $"\\x{(int)c:X2}",
                _ => c.ToString(),
            });
        }
        return sb.ToString();
    }
}

// ── control.json ────────────────────────────────────────────────────────────

/// <summary>
/// One request to a running generator. A field left null changes nothing
/// (docs/tokenizer-generator.md, control.json).
/// </summary>
public sealed class TokenizerControlRequest
{
    public bool? Pause { get; set; }

    /// <summary>"here" or "best".</summary>
    public string? Stop { get; set; }

    /// <summary>A size, or "auto".</summary>
    public string? Vocab { get; set; }

    public int? Rollback { get; set; }
    public TokenizerLevel? Level { get; set; }
    public int? MaxTokenBytes { get; set; }
    public int? MaxWordBytes { get; set; }
    public int? MaxWords { get; set; }
    public int? MinCount { get; set; }
    public int? MaxVocab { get; set; }
    public int? Support { get; set; }
    public double? MaxEmbeddingShare { get; set; }
    public long? TrainTokens { get; set; }
    public int? Patience { get; set; }
    public List<string> Ban { get; set; } = new();
    public List<string> Pin { get; set; } = new();
    public bool? Snapshot { get; set; }

    public bool IsEmpty => ToJson(0).Count <= 1;

    /// <summary>The request as control.json holds it, with its seq.</summary>
    public JsonObject ToJson(long seq)
    {
        var o = new JsonObject { ["seq"] = seq };
        if (Pause is { } pause) o["pause"] = pause;
        if (Stop is { } stop) o["stop"] = stop;
        if (Vocab is { } vocab) o["vocab"] = vocab == "auto" ? "auto" : long.TryParse(vocab, NumberStyles.Integer, CultureInfo.InvariantCulture, out long v) ? v : vocab;
        if (Rollback is { } rollback) o["rollback"] = rollback;
        if (Level is { } level) o["level"] = TokenizerLevels.Name(level);
        if (MaxTokenBytes is { } mtb) o["max_token_bytes"] = mtb;
        if (MaxWordBytes is { } mwb) o["max_word_bytes"] = mwb;
        if (MaxWords is { } mw) o["max_words"] = mw;
        if (MinCount is { } mc) o["min_count"] = mc;
        if (MaxVocab is { } mv) o["max_vocab"] = mv;
        if (Support is { } support) o["support"] = support;
        if (MaxEmbeddingShare is { } share) o["max_embedding_share"] = share;
        if (TrainTokens is { } tt) o["train_tokens"] = tt;
        if (Patience is { } patience) o["patience"] = patience;
        if (Ban.Count > 0) o["ban"] = new JsonArray(Ban.Select(b => (JsonNode?)b).ToArray());
        if (Pin.Count > 0) o["pin"] = new JsonArray(Pin.Select(p => (JsonNode?)p).ToArray());
        if (Snapshot is { } snapshot) o["snapshot"] = snapshot;
        return o;
    }

    /// <summary>The fields asked for, in a few words: "vocab = 24000, level = phrases".</summary>
    public string Describe()
    {
        var o = ToJson(0);
        o.Remove("seq");
        return string.Join(", ", o.Select(p => p.Value is JsonArray list
            ? $"{p.Key} {string.Join(" ", list.Select(x => "\"" + TokenizerFormat.Visible(x?.GetValue<string>() ?? "") + "\""))}"
            : $"{p.Key} = {p.Value?.ToJsonString().Trim('"')}"));
    }

    /// <summary>This request with <paramref name="later"/> on top: its fields win, and the lists are joined.</summary>
    public TokenizerControlRequest Merge(TokenizerControlRequest later)
    {
        var m = new TokenizerControlRequest
        {
            Pause = later.Pause ?? Pause,
            Stop = later.Stop ?? Stop,
            Vocab = later.Vocab ?? Vocab,
            Rollback = later.Rollback ?? Rollback,
            Level = later.Level ?? Level,
            MaxTokenBytes = later.MaxTokenBytes ?? MaxTokenBytes,
            MaxWordBytes = later.MaxWordBytes ?? MaxWordBytes,
            MaxWords = later.MaxWords ?? MaxWords,
            MinCount = later.MinCount ?? MinCount,
            MaxVocab = later.MaxVocab ?? MaxVocab,
            Support = later.Support ?? Support,
            MaxEmbeddingShare = later.MaxEmbeddingShare ?? MaxEmbeddingShare,
            TrainTokens = later.TrainTokens ?? TrainTokens,
            Patience = later.Patience ?? Patience,
            Ban = Ban.Concat(later.Ban).Distinct(StringComparer.Ordinal).ToList(),
            Pin = Pin.Concat(later.Pin).Distinct(StringComparer.Ordinal).ToList(),
            Snapshot = later.Snapshot ?? Snapshot,
        };
        return m;
    }
}

/// <summary>A request sent to the run, and what became of it.</summary>
public sealed class TokenizerControlEntry
{
    public required long Seq { get; init; }
    public required string Description { get; init; }

    /// <summary>What was asked (the answer names the fields taken; their values are here).</summary>
    public TokenizerControlRequest? Request { get; init; }

    public DateTime WrittenAt { get; init; }
    public TokenizerControlAnswer? Answer { get; set; }

    /// <summary>"#3 vocab = 24000: applied vocab = 24000", or "…: waiting for the run".</summary>
    public string Summary => $"#{Seq} {Description}: " + (Answer?.Summary ?? "waiting for the run to read it");

    public bool Refused => Answer is { Refused.Count: > 0 };
}

/// <summary>
/// Writes <c>&lt;run&gt;/control.json</c> and matches the run's answers to it by seq.
/// Each write is one request with a seq higher than any before it (in the file or the
/// log), written to a temporary file and renamed over control.json so the run never
/// reads half of one. The run reads the file at most four times a second, so a
/// request made while an earlier one is unanswered waits, merged with any others,
/// until the answer comes (or <see cref="AnswerTimeout"/> passes): none is lost by
/// being overwritten before it was read.
/// </summary>
public sealed class TokenizerControl
{
    public const string FileName = "control.json";

    /// <summary>How long an unanswered request holds back the next one.</summary>
    public static readonly TimeSpan AnswerTimeout = TimeSpan.FromSeconds(4);

    private readonly Func<DateTime> _now;
    private TokenizerControlRequest? _queued;
    private string? _queuedDescription;

    public TokenizerControl(string runDirectory, Func<DateTime>? now = null)
    {
        RunDirectory = runDirectory;
        _now = now ?? (() => DateTime.UtcNow);
        LastSeq = ReadSeq(Path);
    }

    public string RunDirectory { get; }

    public string Path => System.IO.Path.Combine(RunDirectory, FileName);

    /// <summary>The seq of the last request written.</summary>
    public long LastSeq { get; private set; }

    /// <summary>Every request written, oldest first.</summary>
    public List<TokenizerControlEntry> Entries { get; } = new();

    /// <summary>A request is waiting for an earlier one to be answered.</summary>
    public bool HasQueued => _queued is not null;

    /// <summary>
    /// Sends a request: written now when nothing is unanswered, else queued (merged with
    /// what is queued already) for <see cref="Tick"/>. Returns the entry written, or null when queued.
    /// </summary>
    public TokenizerControlEntry? Send(TokenizerControlRequest request, long answeredUpTo = 0)
    {
        if (request.IsEmpty)
        {
            return null;
        }
        if (Pending(answeredUpTo) is not null || _queued is not null)
        {
            _queued = _queued is null ? request : _queued.Merge(request);
            _queuedDescription = _queued.Describe();
            return null;
        }
        return Write(request);
    }

    /// <summary>
    /// Matches answers to the requests written, and writes the queued request once the
    /// one before it is answered or has waited <see cref="AnswerTimeout"/>. Returns the
    /// entry written, if one was.
    /// </summary>
    public TokenizerControlEntry? Tick(TokenizerProgress progress)
    {
        foreach (var entry in Entries)
        {
            if (entry.Answer is null && progress.Answers.TryGetValue(entry.Seq, out var answer))
            {
                entry.Answer = answer;
                if (answer.Applied.Contains("max_embedding_share") && entry.Request?.MaxEmbeddingShare is { } share)
                {
                    progress.TookEmbeddingShare(share);
                }
            }
        }
        if (_queued is null)
        {
            return null;
        }
        var pending = Pending(progress.LastAnsweredSeq);
        if (pending is not null && _now() - pending.WrittenAt < AnswerTimeout)
        {
            return null;
        }
        var request = _queued;
        _queued = null;
        _queuedDescription = null;
        return Write(request);
    }

    /// <summary>What is queued, in words, or null.</summary>
    public string? QueuedDescription => _queuedDescription;

    /// <summary>The last request written that has no answer yet (and is not older than an answered one).</summary>
    private TokenizerControlEntry? Pending(long answeredUpTo)
    {
        var last = Entries.Count > 0 ? Entries[^1] : null;
        return last is { Answer: null } && last.Seq > answeredUpTo ? last : null;
    }

    /// <summary>Raises the next seq above one the log shows (a run steered from elsewhere before).</summary>
    public void SeenSeq(long seq) => LastSeq = Math.Max(LastSeq, seq);

    private TokenizerControlEntry Write(TokenizerControlRequest request)
    {
        long seq = Math.Max(LastSeq, ReadSeq(Path)) + 1;
        WriteAtomically(Path, request.ToJson(seq).ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        LastSeq = seq;
        var entry = new TokenizerControlEntry { Seq = seq, Description = request.Describe(), Request = request, WrittenAt = _now() };
        Entries.Add(entry);
        return entry;
    }

    /// <summary>Writes a temporary file beside <paramref name="path"/> and renames it over it, trying again for a moment if the reader holds it.</summary>
    public static void WriteAtomically(string path, string text)
    {
        string dir = System.IO.Path.GetDirectoryName(System.IO.Path.GetFullPath(path))!;
        Directory.CreateDirectory(dir);
        string tmp = System.IO.Path.Combine(dir, System.IO.Path.GetFileName(path) + "." + Guid.NewGuid().ToString("N")[..8] + ".tmp");
        File.WriteAllText(tmp, text);
        for (int attempt = 0; ; attempt++)
        {
            try
            {
                File.Move(tmp, path, overwrite: true);
                return;
            }
            catch (Exception e) when ((e is IOException or UnauthorizedAccessException) && attempt < 20)
            {
                Thread.Sleep(25);
            }
            catch
            {
                try
                {
                    File.Delete(tmp);
                }
                catch (Exception d) when (d is IOException or UnauthorizedAccessException)
                {
                }
                throw;
            }
        }
    }

    /// <summary>The seq control.json holds now, or 0.</summary>
    public static long ReadSeq(string path)
    {
        try
        {
            if (!File.Exists(path))
            {
                return 0;
            }
            using var doc = JsonDocument.Parse(File.ReadAllText(path));
            return J.Long(doc.RootElement, "seq") ?? 0;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or JsonException)
        {
            return 0;
        }
    }
}

// ── run folders ─────────────────────────────────────────────────────────────

/// <summary>What a tokenizer run folder is, as far as its files say.</summary>
public enum TokenizerRunState
{
    /// <summary>The folder was set up but nothing was logged.</summary>
    NotStarted,

    /// <summary>Something is writing the log now.</summary>
    Running,

    /// <summary>Something is writing the log, and it is holding at a pause.</summary>
    Paused,
    Finished,

    /// <summary>The log ends with an error.</summary>
    Failed,

    /// <summary>The log stops without an ending and nothing is writing it: the process was stopped or died.</summary>
    Interrupted,
}

/// <summary>A tokenizer run folder read from disk.</summary>
public sealed class TokenizerRunInfo
{
    public required string Directory { get; init; }
    public string Name => System.IO.Path.GetFileName(Directory.TrimEnd('/', '\\'));
    public TokenizerRunState State { get; init; }
    public int? Vocab { get; init; }
    public double? BytesPerToken { get; init; }
    public string? Container { get; init; }
    public IReadOnlyList<string> DataFiles { get; init; } = [];
    public DateTime? Started { get; init; }
    public string? StoppedBecause { get; init; }
    public string? Error { get; init; }

    /// <summary>A tokenizer.json is in the folder (at the end, or from a snapshot).</summary>
    public bool HasTokenizer { get; init; }

    /// <summary>merges.bin is there to resume from.</summary>
    public bool CanResume => State == TokenizerRunState.Interrupted && File.Exists(System.IO.Path.Combine(Directory, TokenizerRuns.MergesFile));

    /// <summary>"Finished · 24,576 tokens · 4.21 bytes a token".</summary>
    public string Summary
    {
        get
        {
            string size = Vocab is { } v ? $"{v:N0} tokens" : "";
            string head = State switch
            {
                TokenizerRunState.Running => "Running" + (size.Length > 0 ? " · " + size : ""),
                TokenizerRunState.Paused => "Paused" + (size.Length > 0 ? " at " + size : ""),
                TokenizerRunState.Finished => "Finished" + (size.Length > 0 ? " · " + size : "") + (StoppedBecause is { } b ? $" ({TokenizerFormat.Stopped(b)})" : ""),
                TokenizerRunState.Failed => "Failed" + (Error is { } e ? ": " + e : ""),
                TokenizerRunState.Interrupted => "Interrupted" + (size.Length > 0 ? " at " + size : "") + (CanResume ? "" : ", nothing to resume"),
                _ => "Did not start",
            };
            return head + (BytesPerToken is { } bpt && State != TokenizerRunState.Failed ? $" · {bpt:0.00} bytes a token" : "");
        }
    }
}

/// <summary>Tokenizer run folders on disk: listing them, reading their state, naming new ones.</summary>
public static class TokenizerRuns
{
    public const string SpecFile = "tokenizer_spec.json";
    public const string TokenizerFile = "tokenizer.json";
    public static readonly string MergesFile = Path.Combine("state", "merges.bin");

    /// <summary>
    /// A log written within this long counts as a run going even when nothing holds the file open
    /// (a point is written at least every 2 seconds).
    /// </summary>
    public static readonly TimeSpan RecentWrite = TimeSpan.FromSeconds(10);

    /// <summary>True when the folder is a tokenizer run's (it has the log or the spec).</summary>
    public static bool IsRun(string directory) =>
        File.Exists(Path.Combine(directory, TokenizerLog.FileName)) || File.Exists(Path.Combine(directory, SpecFile));

    /// <summary>The tokenizer runs directly inside <paramref name="folder"/>, newest first.</summary>
    public static List<TokenizerRunInfo> List(string folder, Func<string, bool>? isBeingWritten = null, Func<DateTime>? now = null)
    {
        var runs = new List<TokenizerRunInfo>();
        try
        {
            if (!Directory.Exists(folder))
            {
                return runs;
            }
            foreach (var dir in Directory.EnumerateDirectories(folder))
            {
                if (IsRun(dir))
                {
                    runs.Add(Describe(dir, isBeingWritten, now));
                }
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // an unreadable folder lists what was read before it
        }
        return runs.OrderByDescending(r => r.Started ?? DateTime.MinValue).ThenBy(r => r.Name, StringComparer.OrdinalIgnoreCase).ToList();
    }

    /// <summary>
    /// Reads one run folder. Never throws. A run is going while a process holds its log open
    /// for writing, or (in case the generator does not hold it) while its last line is recent.
    /// </summary>
    public static TokenizerRunInfo Describe(string directory, Func<string, bool>? isBeingWritten = null, Func<DateTime>? now = null)
    {
        string logPath = Path.Combine(directory, TokenizerLog.FileName);
        var progress = TokenizerProgress.FromLog(logPath);
        bool writing = (isBeingWritten ?? TrainingRuns.IsBeingWritten)(logPath);
        if (!writing && progress.End == TokenizerEnd.None && progress.Started && isBeingWritten is null)
        {
            try
            {
                writing = (now ?? (() => DateTime.UtcNow))() - File.GetLastWriteTimeUtc(logPath) < RecentWrite;
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
            }
        }
        var state = progress.End switch
        {
            TokenizerEnd.Finished => TokenizerRunState.Finished,
            TokenizerEnd.Failed => TokenizerRunState.Failed,
            _ when writing => progress.Paused ? TokenizerRunState.Paused : TokenizerRunState.Running,
            _ when progress.Started => TokenizerRunState.Interrupted,
            _ => TokenizerRunState.NotStarted,
        };
        var latest = progress.Latest;
        return new TokenizerRunInfo
        {
            Directory = directory,
            State = state,
            Vocab = progress.Done?.Vocab ?? latest?.Vocab,
            BytesPerToken = progress.Done?.BytesPerToken ?? latest?.BytesPerToken,
            Container = progress.Model?.Container,
            DataFiles = progress.Corpus?.Files ?? [],
            Started = progress.StartedAt,
            StoppedBecause = progress.Done?.StoppedBecause,
            Error = progress.Error,
            HasTokenizer = File.Exists(Path.Combine(directory, TokenizerFile)),
        };
    }

    /// <summary>A name for a new run that no folder in <paramref name="runsFolder"/> has yet: "model-data-tok", then "-2".</summary>
    public static string SuggestName(string runsFolder, string container, string dataFile)
    {
        string model = Path.GetFileName(container.TrimEnd('/', '\\'));
        string data = Amql.Hf.Datasets.DataFiles.Stem(dataFile);
        string stem = model.Length > 0 && data.Length > 0 ? model + "-" + data : model + data;
        var invalid = Path.GetInvalidFileNameChars();
        stem = new string(stem.Select(c => invalid.Contains(c) || char.IsWhiteSpace(c) ? '_' : c).ToArray()).Trim('.', '_');
        return TrainingRuns.Free(runsFolder, (stem.Length == 0 ? "tokenizer" : stem) + "-tok");
    }
}

// ── after a change: the report and the re-training ──────────────────────────

/// <summary>A re-training stage as the change report recommends it: <c>{stage, why, command, args}</c>.</summary>
public sealed record TokenizerRecommendedStage(int Stage, string Why, string Command, IReadOnlyList<string> Args);

/// <summary>
/// <c>tokenizer-change.json</c>, the report <c>tokenizer apply</c> (and adapt, and generate --apply) writes into the
/// changed container, and prints with <c>--json</c> (docs/tokenizer-generator.md, The re-map). The one place it is read,
/// by the field names as built.
/// </summary>
public sealed class TokenizerChangeReport
{
    public const string FileName = "tokenizer-change.json";

    public string? Container { get; init; }
    public string? FromContainer { get; init; }
    public string? Tokenizer { get; init; }
    public bool Fresh { get; init; }
    public string? Init { get; init; }
    public bool? Tied { get; init; }

    /// <summary>The old tokenizer's size (null when the container had none: a fresh apply).</summary>
    public int? OldVocab { get; init; }
    public int? NewVocab { get; init; }
    public int? Rows { get; init; }
    public int? Kept { get; init; }
    public int? New { get; init; }
    public int? Dropped { get; init; }
    public int? Moved { get; init; }
    public IReadOnlyList<int> NewIds { get; init; } = [];

    /// <summary>Old tokens kept as unreachable ids (--keep-removed): old id, new id.</summary>
    public IReadOnlyList<(int OldId, int NewId)> KeptRemoved { get; init; } = [];

    /// <summary>System tokens the change added: id and text.</summary>
    public IReadOnlyList<(int Id, string Text)> NewSystemTokens { get; init; } = [];

    public IReadOnlyList<string> DataFiles { get; init; } = [];
    public long? DataBytes { get; init; }
    public long? TokensBefore { get; init; }
    public long? TokensAfter { get; init; }
    public double? TokensPerByteBefore { get; init; }
    public double? TokensPerByteAfter { get; init; }

    /// <summary>The share of the data's tokens, under the new tokenizer, that are new ids; null when the change was made without data (1 for a fresh one).</summary>
    public double? Affected { get; init; }

    public bool? LevelChanged { get; init; }
    public bool? SplitChanged { get; init; }

    /// <summary>The level or the split changed (stage 3 whatever the share).</summary>
    public bool LevelOrSplitChanged => LevelChanged == true || SplitChanged == true;

    /// <summary>The stages the CLI recommends, each with its reason and its own train arguments.</summary>
    public IReadOnlyList<TokenizerRecommendedStage> Recommended { get; init; } = [];

    /// <summary>What no longer matches and was left as it was: caches, GPU-format copies, adapters, a chat template.</summary>
    public IReadOnlyList<string> Stale { get; init; } = [];

    /// <summary>Components detached from the model by --drop-dependents (a drafter on the same vocabulary).</summary>
    public IReadOnlyList<string> DroppedDependents { get; init; } = [];

    public int? PaddingDropped { get; init; }

    /// <summary>The files written; null for a dry run.</summary>
    public IReadOnlyList<string>? Written { get; init; }

    /// <summary>The undo folder an in-place change left (tokenizer-undo/&lt;name&gt;), or null.</summary>
    public string? Undo { get; init; }

    public IReadOnlyList<string> Notes { get; init; } = [];

    /// <summary>True for <c>--dry-run</c>: nothing was written.</summary>
    public bool DryRun { get; init; }

    /// <summary>The report in <paramref name="container"/>, or null when there is none (or it cannot be read).</summary>
    public static TokenizerChangeReport? Read(string container)
    {
        try
        {
            string path = Path.Combine(container, FileName);
            return File.Exists(path) ? Parse(File.ReadAllText(path)) : null;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    /// <summary>Reads the report as built: an object with <c>new_size</c> and <c>recommended</c>; null when it is not one.</summary>
    public static TokenizerChangeReport? Parse(string json)
    {
        try
        {
            using var doc = JsonDocument.Parse(json.Trim());
            var o = doc.RootElement;
            if (o.ValueKind != JsonValueKind.Object || J.Long(o, "new_size") is null ||
                !o.TryGetProperty("recommended", out var rec) || rec.ValueKind != JsonValueKind.Array)
            {
                return null;
            }
            static IEnumerable<JsonElement> Items(JsonElement o, string name) =>
                o.TryGetProperty(name, out var a) && a.ValueKind == JsonValueKind.Array ? a.EnumerateArray().ToList() : [];
            int? I(JsonElement e, string name) => J.Long(e, name) is { } v ? (int)v : null;
            var data = o.TryGetProperty("data", out var d) && d.ValueKind == JsonValueKind.Object ? d : (JsonElement?)null;
            var recommended = new List<TokenizerRecommendedStage>();
            foreach (var r in rec.EnumerateArray())
            {
                if (r.ValueKind == JsonValueKind.Object && J.Long(r, "stage") is { } stage)
                {
                    recommended.Add(new TokenizerRecommendedStage((int)stage, J.Text(r, "why") ?? "", J.Text(r, "command") ?? "", J.Strings(r, "args")));
                }
            }
            return new TokenizerChangeReport
            {
                Container = J.Text(o, "container"),
                FromContainer = J.Text(o, "from_container"),
                Tokenizer = J.Text(o, "tokenizer"),
                Fresh = J.Bool(o, "fresh") == true,
                Init = J.Text(o, "init"),
                Tied = J.Bool(o, "tied"),
                OldVocab = I(o, "old_size"),
                NewVocab = I(o, "new_size"),
                Rows = I(o, "rows"),
                Kept = I(o, "kept"),
                New = I(o, "new"),
                Dropped = I(o, "dropped"),
                Moved = I(o, "moved"),
                NewIds = Items(o, "new_ids").Where(x => x.ValueKind == JsonValueKind.Number).Select(x => x.GetInt32()).ToList(),
                KeptRemoved = Items(o, "kept_removed").Where(x => x.ValueKind == JsonValueKind.Object)
                    .Select(x => ((int)(J.Long(x, "old_id") ?? 0), (int)(J.Long(x, "new_id") ?? 0))).ToList(),
                NewSystemTokens = Items(o, "new_system_tokens").Where(x => x.ValueKind == JsonValueKind.Object)
                    .Select(x => ((int)(J.Long(x, "id") ?? 0), J.Text(x, "text") ?? "")).ToList(),
                DataFiles = data is { } df ? J.Strings(df, "files") : [],
                DataBytes = data is { } db ? J.Long(db, "bytes") : null,
                TokensBefore = data is { } d1 ? J.Long(d1, "tokens_before") : null,
                TokensAfter = data is { } d2 ? J.Long(d2, "tokens_after") : null,
                TokensPerByteBefore = data is { } d3 ? J.Number(d3, "tokens_per_byte_before") : null,
                TokensPerByteAfter = data is { } d4 ? J.Number(d4, "tokens_per_byte_after") : null,
                Affected = J.Number(o, "affected"),
                LevelChanged = J.Bool(o, "level_changed"),
                SplitChanged = J.Bool(o, "split_changed"),
                Recommended = recommended,
                Stale = J.Strings(o, "stale"),
                DroppedDependents = J.Strings(o, "dropped_dependents"),
                PaddingDropped = I(o, "padding_dropped"),
                Written = o.TryGetProperty("written", out var w) && w.ValueKind == JsonValueKind.Array ? J.Strings(o, "written") : null,
                Undo = J.Text(o, "undo"),
                Notes = J.Strings(o, "notes"),
                DryRun = J.Bool(o, "dry_run") == true,
            };
        }
        catch (JsonException)
        {
            return null;
        }
    }

    /// <summary>"32,000 → 33,024 tokens · 31,990 kept, 1,034 new, 10 dropped · tokens a byte 0.252 → 0.236 · 4.1% of the data's tokens are new".</summary>
    public string Summary()
    {
        var parts = new List<string>();
        if (Fresh) parts.Add($"{NewVocab:N0} tokens, a fresh embedding and head");
        else if (OldVocab is { } o && NewVocab is { } n) parts.Add($"{o:N0} → {n:N0} tokens");
        var ids = new List<string>();
        if (!Fresh)
        {
            if (Kept is { } k) ids.Add($"{k:N0} kept");
            if (New is { } nw) ids.Add($"{nw:N0} new");
            if (Dropped is { } d) ids.Add($"{d:N0} dropped");
            if (Moved is { } m && m > 0) ids.Add($"{m:N0} moved");
        }
        if (ids.Count > 0) parts.Add(string.Join(", ", ids));
        if (NewSystemTokens.Count > 0) parts.Add("new system tokens " + string.Join(" ", NewSystemTokens.Select(t => t.Text)));
        if (TokensPerByteBefore is { } before && TokensPerByteAfter is { } after) parts.Add($"tokens a byte {before:0.000} → {after:0.000}");
        if (!Fresh && Affected is { } affected) parts.Add($"{affected * 100:0.#}% of the data's tokens are new tokens");
        if (LevelOrSplitChanged) parts.Add("the level or split changed");
        return parts.Count == 0 ? "The change report says nothing." : string.Join(" · ", parts);
    }

    /// <summary>What no longer matches the model, in words, one a line: the stale things and the detached components; empty when nothing.</summary>
    public List<string> Leftovers()
    {
        var lines = new List<string>();
        foreach (var s in Stale) lines.Add($"No longer matches, left as it was: {s}");
        foreach (var d in DroppedDependents) lines.Add($"Detached from the model (it indexed the old vocabulary): {d}");
        if (PaddingDropped is > 0 and var p) lines.Add($"{p:N0} padding row(s) past the old vocabulary were dropped.");
        foreach (var n in Notes) lines.Add("Note: " + n);
        return lines;
    }
}

/// <summary>A re-training stage the change calls for, and the Train page settings that run it.</summary>
public sealed record TokenizerRetrainStage(int Stage, string Title, string Why, string Command, TrainingSettings Settings);

/// <summary>
/// The re-training a change calls for. The report's own <c>recommended</c> entries are used as they are (their
/// reason, and their arguments put on the Train page, so what runs is what amql-cli recommended); the share rule
/// (docs/tokenizer-generator.md, Re-training what changed) is only a fallback for a report without them.
/// </summary>
public static class TokenizerRecommendations
{
    public const double Stage2Above = 0.05;
    public const double Stage3Above = 0.25;

    /// <summary>The fallback's stage 2 patterns: the embedding and the output head objects.</summary>
    public static readonly string[] Stage2Patterns = { "embedding", "output_head" };

    public static string Title(int stage) => stage switch
    {
        1 => "Stage 1: the new tokens' rows",
        2 => "Stage 2: the whole embedding and head",
        _ => "Stage 3: every weight",
    };

    /// <summary>The fallback rule: 1 always, 2 above 5% new, 3 above 25% or a change of level or split.</summary>
    public static List<int> Stages(TokenizerChangeReport report)
    {
        var stages = new SortedSet<int> { 1 };
        if (report.Affected is > Stage2Above) stages.Add(2);
        if (report.Affected is > Stage3Above || report.LevelOrSplitChanged) stages.Add(3);
        return stages.ToList();
    }

    /// <summary>
    /// The stages with the Train page settings that run each: from the report's <c>recommended</c> when it has any
    /// (a fresh model's is stage 3 alone), else from the share rule on <paramref name="container"/> and <paramref name="data"/>.
    /// </summary>
    public static List<TokenizerRetrainStage> For(TokenizerChangeReport report, string container, IReadOnlyList<string> data, string runsFolder)
    {
        if (report.Recommended.Count > 0)
        {
            return report.Recommended
                .Select(r => new TokenizerRetrainStage(r.Stage, Title(r.Stage), r.Why, r.Command, FromArgs(r.Args)))
                .ToList();
        }
        string affected = report.Affected is { } a ? $"{a * 100:0.#}% of the data's tokens are new" : "the share of new tokens is not known (the change was made without data)";
        var result = new List<TokenizerRetrainStage>();
        foreach (int stage in report.Fresh ? new List<int> { 3 } : Stages(report))
        {
            var s = new TrainingSettings
            {
                Container = container,
                DataFiles = data.ToList(),
                Length = TrainingLength.Epochs,
                Epochs = 1,
            };
            string model = Path.GetFileName(container.TrimEnd('/', '\\'));
            s.RunDirectory = Path.Combine(runsFolder, TrainingRuns.Free(runsFolder, $"{model}-retokenized-stage{stage}"));
            string why;
            switch (stage)
            {
                case 1:
                    s.TrainRows = "new";
                    why = $"Any change: only the embedding (and head) rows of the new tokens learn, every other weight stays bit-identical. {affected}.";
                    break;
                case 2:
                    s.Scope = TrainingScope.Custom;
                    s.TrainOnly = string.Join(", ", Stage2Patterns);
                    why = $"More than {Stage2Above * 100:0}% of the data's tokens are new: every row of the embedding and the head learns, the rest of the model is fixed.";
                    break;
                default:
                    why = report.Fresh ? "A fresh embedding and head: the model is trained with them from the start (pre-training)."
                        : report.LevelOrSplitChanged
                        ? "The level or the split changed: every weight learns, at a low learning rate."
                        : $"More than {Stage3Above * 100:0}% of the data's tokens are new: every weight learns, at a low learning rate.";
                    break;
            }
            result.Add(new TokenizerRetrainStage(stage, Title(stage), why, TrainingArguments.CommandLine(TrainingArguments.Start(s)), s));
        }
        return result;
    }

    /// <summary>The Train page settings of a recommended stage's <c>args</c> (<c>train &lt;container&gt; …</c>).</summary>
    public static TrainingSettings FromArgs(IReadOnlyList<string> args) =>
        TrainingArguments.Parse(args.Count > 0 && args[0] == TrainingArguments.Command ? args.Skip(1).ToList() : args);

    /// <summary>
    /// The Train page settings for pre-training a model that has just been given a tokenizer: the report's own
    /// recommendation (stage 3, with its learning rate) when there is one, else one epoch at the page's defaults.
    /// </summary>
    public static TrainingSettings PreTraining(string container, IReadOnlyList<string> data, string runsFolder, TokenizerChangeReport? report = null)
    {
        if (report?.Recommended.LastOrDefault(r => r.Stage == 3) is { } pre && !pre.Args.Contains("<file>"))
        {
            return FromArgs(pre.Args);
        }
        string model = Path.GetFileName(container.TrimEnd('/', '\\'));
        return new TrainingSettings
        {
            Container = container,
            DataFiles = data.ToList(),
            Length = TrainingLength.Epochs,
            Epochs = 1,
            RunDirectory = Path.Combine(runsFolder, TrainingRuns.Free(runsFolder, $"{model}-pre")),
        };
    }
}

/// <summary>What a container's tokenizer_spec.json says, for the page.</summary>
public static class TokenizerModelSpec
{
    /// <summary>The level of the last stage of the generated tokenizer in <paramref name="directory"/>, or null.</summary>
    public static TokenizerLevel? Level(string directory)
    {
        try
        {
            string path = Path.Combine(directory, Tb.TokenizerSpec.FileName);
            if (directory.Length == 0 || !File.Exists(path)) return null;
            return TokenizerLevels.Parse(Tb.TokenizerSpec.LevelName(Tb.TokenizerSpec.Load(path).EffectiveStages()[^1].Level));
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or JsonException or Amql.Hf.TokenizerException or InvalidOperationException or FormatException)
        {
            return null;
        }
    }
}

// ── the tokens of a tokenizer.json ──────────────────────────────────────────

/// <summary>Reads the tokens of a byte-level BPE <c>tokenizer.json</c> as text.</summary>
public static class TokenizerFiles
{
    private static readonly Dictionary<char, byte> ByteOf = BuildByteMap();

    /// <summary>The GPT-2 byte-level alphabet: the printable bytes stand for themselves, the rest are shifted past 255.</summary>
    private static Dictionary<char, byte> BuildByteMap()
    {
        var map = new Dictionary<char, byte>();
        int shifted = 0;
        for (int b = 0; b < 256; b++)
        {
            bool printable = b is >= 33 and <= 126 or >= 161 and <= 172 or >= 174 and <= 255;
            map[(char)(printable ? b : 256 + shifted++)] = (byte)b;
        }
        return map;
    }

    /// <summary>A vocabulary entry as the text it stands for; one that is not byte-level (a special token) as it is.</summary>
    public static string Decode(string token)
    {
        var bytes = new byte[token.Length];
        for (int i = 0; i < token.Length; i++)
        {
            if (!ByteOf.TryGetValue(token[i], out bytes[i]))
            {
                return token;
            }
        }
        return Encoding.UTF8.GetString(bytes);
    }

    /// <summary>The <paramref name="count"/> longest tokens (by bytes) of a tokenizer.json, as text; empty when it cannot be read.</summary>
    public static List<string> Longest(string tokenizerJson, int count)
    {
        try
        {
            using var stream = File.OpenRead(tokenizerJson);
            using var doc = JsonDocument.Parse(stream);
            if (!doc.RootElement.TryGetProperty("model", out var model) || !model.TryGetProperty("vocab", out var vocab) || vocab.ValueKind != JsonValueKind.Object)
            {
                return new List<string>();
            }
            return vocab.EnumerateObject()
                .Select(p => Decode(p.Name))
                .Where(t => !(t.StartsWith("<|", StringComparison.Ordinal) && t.EndsWith("|>", StringComparison.Ordinal)))
                .OrderByDescending(t => Encoding.UTF8.GetByteCount(t)).ThenBy(t => t, StringComparer.Ordinal)
                .Take(count).ToList();
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or JsonException)
        {
            return new List<string>();
        }
    }
}

/// <summary>What the Tokenizer page remembers between sessions (in settings.json).</summary>
public sealed class TokenizerPageSettings
{
    /// <summary>The form as it was last left.</summary>
    public TokenizerSettings Form { get; set; } = new();

    /// <summary>False once the run name has been typed by hand.</summary>
    public bool AutoName { get; set; } = true;

    /// <summary>What Studio started, by run folder: the mode, model and data, so a finished run knows what to offer.</summary>
    public List<TokenizerRunRecord> Runs { get; set; } = new();

    /// <summary>The record of a run folder, or null.</summary>
    public TokenizerRunRecord? Find(string runDirectory) =>
        Runs.LastOrDefault(r => string.Equals(Path.GetFullPath(r.RunDirectory).TrimEnd('/', '\\'), Path.GetFullPath(runDirectory).TrimEnd('/', '\\'),
            OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal));

    /// <summary>Remembers a run (the last 100).</summary>
    public void Remember(TokenizerSettings s)
    {
        if (s.RunDirectory.Trim().Length == 0)
        {
            return;
        }
        if (Find(s.RunDirectory) is { } old)
        {
            Runs.Remove(old);
        }
        Runs.Add(TokenizerRunRecord.From(s));
        if (Runs.Count > 100)
        {
            Runs.RemoveRange(0, Runs.Count - 100);
        }
    }
}

/// <summary>A run Studio started: enough to offer what follows it.</summary>
public sealed class TokenizerRunRecord
{
    public string RunDirectory { get; set; } = string.Empty;
    public TokenizerMode Mode { get; set; }
    public string Container { get; set; } = string.Empty;
    public List<string> DataFiles { get; set; } = new();
    public TokenizerOutput Output { get; set; }
    public string NewModel { get; set; } = string.Empty;

    /// <summary>The record of a run started with <paramref name="s"/>.</summary>
    public static TokenizerRunRecord From(TokenizerSettings s) => new()
    {
        RunDirectory = Path.GetFullPath(s.RunDirectory.Trim()),
        Mode = s.Mode,
        Container = s.Container.Trim(),
        DataFiles = s.DataList,
        Output = s.Output,
        NewModel = s.NewModel.Trim(),
    };

    /// <summary>The container the change landed in: the model itself, or the new one.</summary>
    public string ChangedContainer => Mode == TokenizerMode.Adjust && Output == TokenizerOutput.NewModel && NewModel.Length > 0 ? NewModel : Container;
}

/// <summary>How the page's list boxes read: splitters separated by spaces, tokens one a line.</summary>
public static class TokenizerText
{
    /// <summary>A count as amql-cli reads it: digits, with k, M or G (thousands, millions, billions); null when it is not one.</summary>
    public static long? ParseCount(string? text)
    {
        string t = (text ?? "").Trim().Replace(",", "").Replace("_", "");
        if (t.Length == 0) return null;
        long scale = char.ToLowerInvariant(t[^1]) switch { 'k' => 1_000, 'm' => 1_000_000, 'g' => 1_000_000_000, _ => 1 };
        if (scale != 1) t = t[..^1];
        return double.TryParse(t, NumberStyles.Float, CultureInfo.InvariantCulture, out double v) && v >= 0 && v * scale <= long.MaxValue
            ? (long)Math.Round(v * scale) : null;
    }

    /// <summary>Items separated by white space, as typed (escapes such as \n are left for the CLI).</summary>
    public static List<string> Words(string? text) =>
        (text ?? "").Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries).ToList();

    public static string JoinWords(IEnumerable<string> items) => string.Join(" ", items);

    /// <summary>One item a line, kept as typed but for the line ending; empty lines left out.</summary>
    public static List<string> Lines(string? text) =>
        (text ?? "").Split('\n').Select(l => l.TrimEnd('\r')).Where(l => l.Length > 0).ToList();

    public static string JoinLines(IEnumerable<string> items) => string.Join(Environment.NewLine, items);

    /// <summary>A size on a logarithmic slider of 0 to 1000 between <paramref name="min"/> and <paramref name="max"/>.</summary>
    public static int SliderToVocab(double position, int min, int max)
    {
        min = Math.Max(1, min);
        max = Math.Max(min + 1, max);
        double f = Math.Clamp(position / 1000, 0, 1);
        return (int)Math.Round(Math.Exp(Math.Log(min) + f * (Math.Log(max) - Math.Log(min))));
    }

    public static double VocabToSlider(int vocab, int min, int max)
    {
        min = Math.Max(1, min);
        max = Math.Max(min + 1, max);
        return Math.Clamp((Math.Log(Math.Clamp(vocab, min, max)) - Math.Log(min)) / (Math.Log(max) - Math.Log(min)), 0, 1) * 1000;
    }
}

// ── system tokens ───────────────────────────────────────────────────────────

/// <summary>A system token as the page holds it (and settings.json keeps it): its purpose, or null for a custom one, and its text.</summary>
public sealed class TokenizerSystemToken
{
    public string? Purpose { get; set; }
    public string Text { get; set; } = string.Empty;

    public TokenizerSystemToken Clone() => new() { Purpose = Purpose, Text = Text };

    public Tb.SystemToken ToLibrary() => new(Purpose, Text);

    public static TokenizerSystemToken From(Tb.SystemToken t) => new() { Purpose = t.Purpose, Text = t.Text };

    public override string ToString() => (Purpose ?? "custom") + "=" + Text;
}

/// <summary>
/// System tokens on the page: the defaults, groups and purposes come from the generator's
/// own library (<see cref="Tb.SystemTokens"/>), never a copy of them; the command line is the
/// difference to the defaults; checks are the library's own (<see cref="Tb.TokenizerSpec.Validate"/>
/// and the id layout).
/// </summary>
public static class TokenizerSystemTokens
{
    /// <summary>What the page says of them, in plain words.</summary>
    public const string Guarantee =
        "Each system token is always exactly one token, at every level, bytes and characters included: it is never split, never merged with anything, and nothing merges across it.";

    public static IReadOnlyList<string> Groups => Tb.SystemTokens.Groups;

    public static IReadOnlyList<Tb.SystemTokenPurpose> Purposes => Tb.SystemTokens.Purposes;

    public static bool DefaultOn(string group) => Tb.SystemTokens.DefaultGroups.Contains(group);

    /// <summary>The library's defaults.</summary>
    public static List<TokenizerSystemToken> Defaults() => Tb.SystemTokens.Defaults().Select(TokenizerSystemToken.From).ToList();

    public static Tb.SystemTokenPurpose? Known(string? purpose) => Tb.SystemTokens.Known(purpose);

    /// <summary>The purposes of a group that come with it when it is turned on.</summary>
    public static IEnumerable<Tb.SystemTokenPurpose> PurposesOf(string group) => Purposes.Where(p => p.Group == group);

    /// <summary>A group is on when any of the purposes that come with it is in the list (core always is).</summary>
    public static bool IsOn(IReadOnlyList<TokenizerSystemToken> tokens, string group) =>
        group == Tb.SystemTokens.Core || PurposesOf(group).Any(p => p.OnWithGroup && tokens.Any(t => t.Purpose == p.Name));

    /// <summary>Turns a group on (its purposes, at their default texts) or off, as the CLI does.</summary>
    public static List<TokenizerSystemToken> SetGroup(IReadOnlyList<TokenizerSystemToken> tokens, string group, bool on)
    {
        var list = ToLibrary(tokens);
        Tb.SystemTokens.SetGroup(list, group, on);
        return list.Select(TokenizerSystemToken.From).ToList();
    }

    /// <summary>Sets a purpose's text, or adds a custom token (purpose null), where the CLI would put it.</summary>
    public static List<TokenizerSystemToken> Set(IReadOnlyList<TokenizerSystemToken> tokens, string? purpose, string text)
    {
        var list = ToLibrary(tokens);
        Tb.SystemTokens.Set(list, purpose, text);
        return list.Select(TokenizerSystemToken.From).ToList();
    }

    /// <summary>
    /// The list in the order the CLI builds it: the known purposes in the library's order, then the
    /// custom tokens in the order given. The editor keeps its list this way, so the command line
    /// gives the same ids.
    /// </summary>
    public static List<TokenizerSystemToken> Normalize(IReadOnlyList<TokenizerSystemToken> tokens)
    {
        int Rank(string? p)
        {
            for (int i = 0; i < Purposes.Count; i++)
            {
                if (Purposes[i].Name == p) return i;
            }
            return int.MaxValue;
        }
        return tokens.Select((t, i) => (t, i)).OrderBy(x => Rank(x.t.Purpose)).ThenBy(x => x.i).Select(x => x.t.Clone()).ToList();
    }

    private static List<Tb.SystemToken> ToLibrary(IEnumerable<TokenizerSystemToken> tokens) => tokens.Select(t => t.ToLibrary()).ToList();

    /// <summary>A text as the CLI's options take it: <c>\</c>, new lines, tabs and other control characters escaped (the inverse of TokenizerSpec.Unescape).</summary>
    public static string Escape(string text)
    {
        var sb = new StringBuilder();
        foreach (char c in text)
        {
            switch (c)
            {
                case '\\': sb.Append("\\\\"); break;
                case '\n': sb.Append("\\n"); break;
                case '\t': sb.Append("\\t"); break;
                case '\r': sb.Append("\\r"); break;
                default:
                    if (char.IsControl(c)) sb.Append("\\u").Append(((int)c).ToString("x4", CultureInfo.InvariantCulture));
                    else sb.Append(c);
                    break;
            }
        }
        return sb.ToString();
    }

    /// <summary>
    /// The options that turn the library's defaults into <paramref name="tokens"/>: groups
    /// switched (<c>--system-token-group</c>, <c>--no-system-token-group</c>), purposes removed
    /// (<c>--no-system-token</c>), texts changed or purposes added (<c>--system-token purpose=text</c>)
    /// and custom tokens (<c>--system-token text</c>). Empty for the defaults.
    /// </summary>
    public static List<string> Arguments(IReadOnlyList<TokenizerSystemToken> tokens)
    {
        var want = Normalize(tokens);
        var args = new List<string>();
        var sim = Tb.SystemTokens.Defaults();
        foreach (string group in Groups.Where(g => g != Tb.SystemTokens.Core))
        {
            bool on = IsOn(want, group);
            if (on != DefaultOn(group))
            {
                args.Add(on ? "--system-token-group" : "--no-system-token-group");
                args.Add(group);
                Tb.SystemTokens.SetGroup(sim, group, on);
            }
        }
        foreach (var t in sim.Where(t => t.Purpose is { } p && want.All(w => w.Purpose != p)).ToList())
        {
            args.Add("--no-system-token");
            args.Add(t.Purpose!);
            sim.RemoveAll(x => x.Purpose == t.Purpose);
        }
        foreach (var t in want)
        {
            if (t.Purpose is { } purpose)
            {
                if (sim.FirstOrDefault(x => x.Purpose == purpose) is { } have && have.Text == t.Text)
                {
                    continue;
                }
                args.Add("--system-token");
                args.Add(purpose + "=" + Escape(t.Text));
                Tb.SystemTokens.Set(sim, purpose, t.Text);
            }
            else
            {
                args.Add("--system-token");
                args.Add(Escape(t.Text));
                Tb.SystemTokens.Set(sim, null, t.Text);
            }
        }
        return args;
    }

    /// <summary>An adjustment's additions to the model's system tokens: <c>--system-token purpose=text</c> or <c>--system-token text</c>.</summary>
    public static List<string> AddArguments(IReadOnlyList<TokenizerSystemToken> added)
    {
        var args = new List<string>();
        foreach (var t in added.Where(t => t.Text.Length > 0))
        {
            args.Add("--system-token");
            args.Add(t.Purpose is { } p ? p + "=" + Escape(t.Text) : Escape(t.Text));
        }
        return args;
    }

    /// <summary>
    /// The list the CLI makes of these options, the way amql-cli reads them (defaults or core
    /// alone or a file, groups, removals, then texts in order), with the library's functions.
    /// Throws the library's <see cref="Amql.Hf.TokenizerException"/> where the CLI would refuse.
    /// </summary>
    public static List<TokenizerSystemToken> FromArguments(IReadOnlyList<string> args)
    {
        List<string> Values(string name)
        {
            var v = new List<string>();
            for (int i = 0; i + 1 < args.Count; i++)
            {
                if (args[i] == name) v.Add(args[i + 1]);
            }
            return v;
        }
        var file = Values("--system-tokens");
        var tokens = file.Count > 0 ? Tb.SystemTokens.Load(file[0])
            : args.Contains("--no-default-system-tokens") ? Tb.SystemTokens.ForGroups([]) : Tb.SystemTokens.Defaults();
        if (file.Count == 0)
        {
            foreach (var g in Values("--system-token-group")) Tb.SystemTokens.SetGroup(tokens, g, on: true);
            foreach (var g in Values("--no-system-token-group")) Tb.SystemTokens.SetGroup(tokens, g, on: false);
        }
        foreach (var p in Values("--no-system-token")) Tb.SystemTokens.Remove(tokens, p);
        foreach (var value in Values("--system-token"))
        {
            int eq = value.IndexOf('=');
            if (eq > 0 && Tb.SystemTokens.Known(value[..eq]) is { } known)
            {
                Tb.SystemTokens.Set(tokens, known.Name, Tb.TokenizerSpec.Unescape(value[(eq + 1)..]));
            }
            else
            {
                Tb.SystemTokens.Set(tokens, null, Tb.TokenizerSpec.Unescape(value));
            }
        }
        Tb.SystemTokens.Validate(tokens);
        return tokens.Select(TokenizerSystemToken.From).ToList();
    }

    /// <summary>The system tokens of a generated tokenizer or a model that holds one (its <c>tokenizer_spec.json</c>), or null.</summary>
    public static List<TokenizerSystemToken>? FromModel(string directory)
    {
        try
        {
            string path = Path.Combine(directory, Tb.TokenizerSpec.FileName);
            return File.Exists(path) ? Tb.TokenizerSpec.Load(path).SystemTokens.Select(TokenizerSystemToken.From).ToList() : null;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or JsonException or Amql.Hf.TokenizerException or InvalidOperationException or FormatException)
        {
            return null;
        }
    }

    /// <summary>The reserved slots of a generated tokenizer or model, and how many user tokens fill them; null when it has no spec.</summary>
    public static (int Reserved, int UserTokens)? SlotsOf(string directory)
    {
        try
        {
            string path = Path.Combine(directory, Tb.TokenizerSpec.FileName);
            if (!File.Exists(path)) return null;
            var spec = Tb.TokenizerSpec.Load(path);
            return (spec.Reserved, spec.Tokens.Count);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or JsonException or Amql.Hf.TokenizerException or InvalidOperationException or FormatException)
        {
            return null;
        }
    }

    /// <summary>
    /// What is wrong with the system and user tokens, in the library's own words: its
    /// TokenizerSpec.Validate (texts given twice, an empty one, end_of_text missing, a text both a
    /// system and a user token) and its id layout (a text written the same as a byte).
    /// </summary>
    public static List<string> Problems(TokenizerSettings s)
    {
        var problems = new List<string>();
        List<Tb.SystemToken> system;
        if (s.Mode == TokenizerMode.Adjust)
        {
            var existing = s.Container.Trim().Length > 0 ? FromModel(s.Container.Trim()) : null;
            if (s.AddedSystemTokens.Count == 0)
            {
                return problems;
            }
            if (existing is null)
            {
                problems.Add("System tokens can be added only to a model whose tokenizer was generated by amql-cli tokenizer (it has a tokenizer_spec.json).");
                return problems;
            }
            system = ToLibrary(existing);
            foreach (var t in s.AddedSystemTokens)
            {
                system.Add(t.ToLibrary());
            }
            if (SlotsOf(s.Container.Trim()) is { } slots && slots.UserTokens + s.AddedSystemTokens.Count > slots.Reserved)
            {
                problems.Add($"The model has {slots.Reserved - slots.UserTokens} free reserved slot(s); {s.AddedSystemTokens.Count} system token(s) are to be added.");
            }
        }
        else if (s.SystemTokensFile.Trim().Length > 0)
        {
            try
            {
                system = Tb.SystemTokens.Load(s.SystemTokensFile.Trim());
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException or JsonException or Amql.Hf.TokenizerException or InvalidOperationException)
            {
                problems.Add($"The system tokens file cannot be read: {e.Message}");
                return problems;
            }
        }
        else
        {
            system = ToLibrary(s.SystemTokens);
            foreach (var t in s.SystemTokens.Where(t => t.Purpose is null && t.Text.IndexOf('=') is > 0 and var eq && Known(t.Text[..eq]) is not null))
            {
                problems.Add($"The custom system token '{t.Text}' starts like a purpose ('{t.Text[..t.Text.IndexOf('=')]}='): amql-cli would read it as that purpose's text.");
            }
        }
        var spec = new Tb.TokenizerSpec { SystemTokens = system, Tokens = s.UserTokens.Where(t => t.Length > 0).Select(Tb.TokenizerSpec.Unescape).ToList(), Reserved = Math.Max(0, s.Reserved) };
        try
        {
            spec.Validate();
            _ = Tb.TokenizerLayout.FromSpec(spec);
        }
        catch (Amql.Hf.TokenizerException e)
        {
            problems.Add("System tokens: " + e.Message + ".");
        }
        catch (ArgumentException)
        {
            // a bad split pattern: said elsewhere
        }
        return problems;
    }
}

/// <summary>What the page says before a tokenizer is written into a model, for both front ends.</summary>
public static class TokenizerRemapText
{
    /// <summary>What an in-place change rewrites, and that Undo restores it.</summary>
    public static string Rewritten(string container, bool fresh)
    {
        string name = Path.GetFileName(container.TrimEnd('/', '\\'));
        return (fresh
                   ? $"{name}'s embedding and head are made the new size and initialised afresh, as create-model does: this is for a model not trained yet."
                   : $"{name}'s embedding and head are re-mapped to the new tokenizer: tokens it had keep their rows, new tokens start from their pieces' rows.")
               + " Rewritten: the embedding (and an untied head's) segment, index.json, system_graph.json, config.json and generation_config.json, " +
               "and the tokenizer files (tokenizer.json, tokenizer_config.json, tokenizer_spec.json, special_tokens_map.json); tokenizer-change.json is written. " +
               "Every file replaced is kept in tokenizer-undo/, and Undo (tokenizer apply --restore) puts the model back as it was, " +
               "as long as nothing has written to those files since (a training run on top, say).";
    }
}
