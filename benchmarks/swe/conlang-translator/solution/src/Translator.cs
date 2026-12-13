namespace Ormesh;

/// <summary>English subset to Ormesh and back, per docs/GRAMMAR.md.</summary>
public static class Translator
{
    public static string ToOrmesh(string english) => Generator.Render(EnglishParser.Parse(english));

    public static string ToEnglish(string ormesh) => EnglishWriter.Write(Analyzer.Analyze(ormesh));
}
