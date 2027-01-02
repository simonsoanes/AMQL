namespace Amql.Server;

/// <summary>Deterministic on the saved attempt counter, including after a pause.</summary>
internal static class OnlineExamples
{
    // Pairwise coprime lengths rotate all three dimensions without a Cartesian-product table.
    private static readonly string[] Subjects =
    [
        "C# collections", "estimating quantities", "ocean currents", "writing a customer email",
        "a SQL report", "museum exhibits", "plant growth", "Python data processing",
        "a school timetable", "public transport", "Unix file handling", "ancient civilisations",
        "a recipe", "budgeting a project", "JavaScript events", "geometric shapes",
        "a short mystery story", "a C# async method", "a probability puzzle", "astronomy",
        "a spreadsheet formula", "music theory", "a software test case", "a translation",
        "a physics experiment", "editing a report", "a search algorithm", "team coordination",
        "a Rust iterator", "weather patterns", "a puzzle about dates"
    ];

    private static readonly string[] Tasks =
    [
        "work through a concrete example", "compare two alternatives", "find and fix a mistake",
        "make a step-by-step plan", "explain an unexpected result", "supply a short working example",
        "reason under a numeric constraint", "simplify a difficult concept", "improve a first attempt",
        "explain a trade-off", "describe what would change in a different scenario",
        "design a check for correctness", "give a concise tutorial"
    ];

    private static readonly string[] People =
    [
        "a student", "a team lead", "a hobbyist", "a teacher", "a researcher", "a new employee",
        "a parent", "a journalist", "a software developer", "a volunteer", "a small business owner"
    ];

    public static (string Seed, string Fallback) For(long serial)
    {
        string subject = Subjects[serial % Subjects.Length];
        string task = Tasks[serial % Tasks.Length];
        string person = People[serial % People.Length];
        return ($"Write one specific user request under 35 words from {person} about {subject}. Ask the assistant to {task}. Include any necessary details. Output only the request.",
            $"I am {person} learning about {subject}. Please {task}.");
    }
}

/// <summary>Count repeats over disjoint windows. Keep only fingerprints, never the examples.</summary>
internal sealed class OnlineDiversity
{
    private readonly HashSet<int> _requests = [];
    private readonly HashSet<int> _answers = [];
    private readonly HashSet<int> _openings = [];
    private int _count;

    private static int Fingerprint(ReadOnlySpan<int> ids)
    {
        var hash = new HashCode();
        foreach (int id in ids) hash.Add(id);
        return hash.ToHashCode();
    }

    public void Observe(ReadOnlySpan<int> request, ReadOnlySpan<int> answer)
    {
        _requests.Add(Fingerprint(request));
        _answers.Add(Fingerprint(answer));
        _openings.Add(Fingerprint(answer[..Math.Min(12, answer.Length)]));
        _count++;
    }

    public void Report(Action<string> log, bool flush = false)
    {
        if (_count == 0 || (!flush && _count < 64)) return;
        log($"diversity: {_count} examples, {_requests.Count} unique requests, {_answers.Count} unique answers, {_openings.Count} unique first 12 tokens");
        _requests.Clear();
        _answers.Clear();
        _openings.Clear();
        _count = 0;
    }
}
