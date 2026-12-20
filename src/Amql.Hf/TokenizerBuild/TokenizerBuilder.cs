using System.Text;
using Amql.Hf.Tokenizers;

namespace Amql.Hf.TokenizerBuild;

/// <summary>
/// A tokenizer being made: the spec, the corpus counted with its split, and the trainer. The entry
/// points are <see cref="Open"/> (a new tokenizer from data) and <see cref="FromTokenizer"/> (continue
/// from a generated tokenizer's merges, for <c>tokenizer adapt</c>); <see cref="TokenizerGenerator"/>
/// runs one with a log and live control.
/// </summary>
public sealed class TokenizerBuilder
{
    private BpeUnits? _segments;

    private TokenizerBuilder(TokenizerSpec spec, TokenizerLayout layout, CorpusCounts corpus, BpeTrainer trainer,
        HfTokenizer softSplit, IReadOnlyList<string> data, long? sampleBytes)
    {
        Spec = spec;
        Layout = layout;
        Corpus = corpus;
        Trainer = trainer;
        SoftSplit = softSplit;
        Data = data;
        SampleBytes = sampleBytes;
    }

    public TokenizerSpec Spec { get; }
    public TokenizerLayout Layout { get; }
    public CorpusCounts Corpus { get; }
    public BpeTrainer Trainer { get; }

    /// <summary>The pre-tokenizer of levels below phrases (no merges).</summary>
    public HfTokenizer SoftSplit { get; }
    public IReadOnlyList<string> Data { get; }
    public long? SampleBytes { get; }

    public bool Nfc => Spec.Normalizer != "none";

    /// <summary>Reads and counts the corpus with the spec's split and starts a trainer with no merges.</summary>
    public static TokenizerBuilder Open(TokenizerSpec spec, IReadOnlyList<string> data, long? sampleBytes, Action<long>? progress = null)
    {
        spec.Validate();
        if (data.Count == 0)
        {
            throw new TokenizerException("no data: give at least one --data file");
        }
        var layout = TokenizerLayout.FromSpec(spec);
        var soft = TokenizerFiles.PreTokenizer(spec, layout, phrases: false);
        var corpus = TokenizerCorpus.Count(data, sampleBytes, spec.HardSplitters, soft, progress);
        long addedBytes = corpus.Bytes - corpus.Units.Bytes;
        var first = spec.EffectiveStages()[0];
        var trainer = new BpeTrainer(layout, corpus.Units, corpus.AddedTokens, addedBytes, soft, RulesFor(spec, first));
        trainer.PhraseSplit = TokenizerFiles.PreTokenizer(spec, layout, phrases: true);
        trainer.AddBans(spec.Ban.Select(t => ByteLevel.EncodeWord(spec.Normalizer == "none" ? t : t.Normalize(NormalizationForm.FormC))));
        return new TokenizerBuilder(spec, layout, corpus, trainer, soft, data, sampleBytes);
    }

    /// <summary>
    /// Continues from a generated tokenizer: its merges are made first, in order, on this data (each
    /// recorded with its count here), then generation goes on under <paramref name="spec"/> (the
    /// tokenizer's own spec when null). The split, splitters and special tokens may differ from the
    /// tokenizer's: merges are byte strings and are re-applied to the new pieces.
    /// </summary>
    public static TokenizerBuilder FromTokenizer(string tokenizerDir, IReadOnlyList<string> data, long? sampleBytes,
        TokenizerSpec? spec = null, Action<long>? progress = null)
    {
        var existing = TokenizerFiles.Read(tokenizerDir);
        var use = spec ?? existing.Spec.Clone();
        var builder = Open(use, data, sampleBytes, progress);
        builder.ContinueFrom(existing.Merges, existing.SegmentsFrom);
        return builder;
    }

    /// <summary>Makes these merges first (byte-level strings, in order); a phrase-level tail
    /// (<paramref name="segmentsFrom"/> onwards) runs on the corpus's segments.</summary>
    public void ContinueFrom(IReadOnlyList<(string Left, string Right)> merges, int? segmentsFrom)
    {
        bool needsSegments = segmentsFrom is { } sf && sf <= merges.Count;
        Trainer.Replay(merges, segmentsFrom, needsSegments ? Segments() : null);
    }

    /// <summary>The corpus's runs between hard splitters, counted on first use (the corpus is read again).</summary>
    public BpeUnits Segments(Action<long>? progress = null)
    {
        if (_segments is null)
        {
            var pre = TokenizerFiles.PreTokenizer(Spec, Layout, phrases: true);
            _segments = TokenizerCorpus.Count(Data, SampleBytes, Spec.HardSplitters, pre, progress).Units;
        }
        return _segments;
    }

    /// <summary>The rules of a stage, its own limits over the spec's.</summary>
    public static BpeRules RulesFor(TokenizerSpec spec, TokenizerStage stage) => new(
        stage.Level,
        stage.MaxTokenBytes ?? spec.MaxTokenBytes,
        stage.MaxWordBytes ?? spec.MaxWordBytes,
        stage.MaxWords ?? spec.MaxWords,
        stage.MinCount ?? spec.MinCount);

    /// <summary>Applies a stage: its rules, and the segments when it is the phrases level.</summary>
    public void EnterStage(TokenizerStage stage)
    {
        if (stage.Level == TokenizerLevel.Phrases && !Trainer.UsesSegments)
        {
            Trainer.UseSegments(Segments());
        }
        Trainer.SetRules(RulesFor(Spec, stage));
    }

    /// <summary>Whether a tokenizer of this many merges uses the phrase split.</summary>
    public bool PhraseSplitAt(int merges) => Trainer.SegmentsFrom is { } from && merges > from;

    /// <summary>Writes the tokenizer files for a size (the current size by default) into a folder.</summary>
    public IReadOnlyList<string> Write(string dir, int? vocab = null, long? contextLength = null)
    {
        int merges = Math.Clamp((vocab ?? Trainer.Vocab) - Trainer.BaseVocab, 0, Trainer.Merges.Count);
        var spec = Spec.Clone();
        var provenance = spec.Provenance ?? new System.Text.Json.Nodes.JsonObject();
        provenance["corpus"] = Corpus.ToJson();
        provenance["tokens"] = merges == 0 ? Trainer.BaseTokens : Trainer.Merges[merges - 1].TokensAfter;
        provenance["bytes"] = Trainer.Bytes;
        // The curve, at most about 200 points: [size, tokens].
        var curve = new System.Text.Json.Nodes.JsonArray { new System.Text.Json.Nodes.JsonArray(Trainer.BaseVocab, Trainer.BaseTokens) };
        int step = Math.Max(1, Trainer.Merges.Count / 200);
        for (int i = step - 1; i < Trainer.Merges.Count; i += step)
        {
            curve.Add(new System.Text.Json.Nodes.JsonArray(Trainer.BaseVocab + i + 1, Trainer.Merges[i].TokensAfter));
        }
        provenance["curve"] = curve;
        spec.Provenance = provenance;
        return TokenizerFiles.Write(dir, spec, Layout, Trainer.MergeReprs(merges), PhraseSplitAt(merges),
            Trainer.SegmentsFrom is { } from && from < merges ? from : null, contextLength);
    }
}
