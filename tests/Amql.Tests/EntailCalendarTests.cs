using System.Globalization;
using System.Text.RegularExpressions;
using Amql.Entail;
using Xunit;

namespace Amql.Tests;

/// <summary>scripts/entail/calendar.entail.txt: dates read wherever they stand, as a fold, and
/// what follows from them: the weekday, the ISO week, the days between two, a date moved.</summary>
public partial class EntailCalendarTests
{
    private static readonly Lazy<EntailProgram> Calendar = new(() =>
        // SAY = 1: beside a model the program prefers its answer, and asks the model how likely each
        // token is; with no model to ask it says the answer outright.
        EntailCompiler.Compile(EntailConstants.Set(
            File.ReadAllText(EntailTests.RepoFile("scripts", "entail", "calendar.entail.txt")), "SAY=1")));

    /// <summary>Cuts a text the way a tokenizer with single-digit tokens does: a digit is a token, a
    /// word takes the blank before it, a blank before a digit stands alone.</summary>
    private static List<string> Cut(string text) => [.. Pieces().Matches(text).Select(m => m.Value)];

    [GeneratedRegex(@" ?\*\*| ?[A-Za-z]+|\d| [=+]|.", RegexOptions.Singleline)]
    private static partial Regex Pieces();

    private static string Answer(string text) =>
        new EntailStream(Calendar.Value).Answer(Cut(text), limit: 16);

    [Theory]
    [InlineData("2024-03-15 was a", " Friday")]
    [InlineData("March 15, 2024 falls on a", " Friday")]
    [InlineData("The 15th of March 2024 was a", " Friday")]
    [InlineData("So 1 Jan 2000, is a", " Saturday")]
    [InlineData("**Mar. 15, 2024** fell on a", " Friday")]
    [InlineData("1900-02-28 was a", " Wednesday")]                   // 1900 is not a leap year
    [InlineData("2000-02-29 was a", " Tuesday")]                     // 2000 is
    [InlineData("1583-01-01 was a", " Saturday")]
    [InlineData("9999-12-31 will be a", " Friday")]
    [InlineData("2028-10-04 is in ISO week", "40")]
    [InlineData("The ISO 8601 week number of 4 October 2028 is week", "40")]   // 8601 is not a number of the text's
    [InlineData("2002-12-30 falls in week", "1")]                    // in the first week of the next year
    [InlineData("30 December 2043 is in ISO week", "53")]
    [InlineData("2021-01-03 is in week", "53")]                      // in the last week of the year before
    [InlineData("2023-01-01 is in ISO week", "52")]
    [InlineData("Days from 2024-01-01 to 2024-03-15 =", "74")]
    [InlineData("Days from 2024-03-15 to 2024-01-01 =", "74")]
    [InlineData("From 1 Jan 2000 until 3 Feb 2001 =", "399")]
    [InlineData("between March 31, 2001 and June 10, 2020 =", "7011")]
    [InlineData("Days from 2024-01-01 to 2024-03-15 = 7", "4")]       // goes on from what was written
    [InlineData("between March 31, 2001 and June 10, 2020 = 7,", "011")]  // and through a model's comma
    [InlineData("30 days after 15 March 2024 =", "2024-04-14")]
    [InlineData("771 days after 2008-01-21 =", "2010-03-02")]
    [InlineData("10 days before 2024-03-05 =", "2024-02-24")]         // back over a leap day
    [InlineData("613 days after December 17, 1955 =", "1957-08-21")]
    [InlineData("2024-03-15 plus 30 days =", "2024-04-14")]
    [InlineData("1999-12-31 + 9999 days =", "2027-05-17")]
    [InlineData("1 days before 2100-03-01 =", "2100-02-28")]          // 2100 is not a leap year
    [InlineData("771 days after 2008-01-21 = 2010-0", "3-02")]
    public void AnswersFromADate(string text, string answer) => Assert.Equal(answer, Answer(text));

    [Theory]
    [InlineData("2023-02-29 was a")]                    // no such day
    [InlineData("2024-13-01 was a")]
    [InlineData("1582-10-10 was a")]                    // before the first whole Gregorian year
    [InlineData("March 2024 was a")]                    // no day
    [InlineData("15 March was a")]                      // no year
    [InlineData("Chapter 15, page 2024 is a")]
    [InlineData("2024-03-15 has 31 days in its month and is a")]   // a number since the date
    [InlineData("Step 3: add 31 + 28 + 3 =")]
    [InlineData("Days from 2024-01-01 to 2024-03-15 inclusive =")] // both days counted: not this program's number
    [InlineData("Days from 2024-01-01 to 2024-03-15 = 8")]         // what was written is not the answer
    [InlineData("Days from 2024-01-01 to 2024-01-01 =")]
    [InlineData("Days from March 2024 to 2024-03-15 =")]
    [InlineData("9999 days after 9990-01-01 =")]        // past the last year
    public void SaysNothingWhenUnsure(string text) => Assert.Equal("", Answer(text));

    /// <summary>As written, the program forces nothing: every token is a preference the host weighs
    /// against its own model, so a model that means to write a step of its working can.</summary>
    [Fact]
    public void PrefersItsAnswerBesideAModel()
    {
        var p = EntailCompiler.Compile(File.ReadAllText(EntailTests.RepoFile("scripts", "entail", "calendar.entail.txt")));
        Assert.Empty(p.Emits);
        // seven weekdays with and without a blank, near a date and further from it; each digit as a
        // number's first, as a later one and as a week's second; the dash of a date
        Assert.Equal(7 * 2 * 2 + 10 * 3 + 1, p.Prefers.Count);
        Assert.All(p.Prefers, f => Assert.False(f.Strict));
    }

    /// <summary>Random dates in every form the program reads, against the framework's calendar.</summary>
    [Fact]
    public void AgreesWithTheCalendar()
    {
        var random = new Random(20261217);
        for (int n = 0; n < 240; n++)
        {
            DateTime a = Date(random), b = Date(random);
            switch (n % 4)
            {
                case 0:
                    Assert.Equal(" " + a.DayOfWeek, Answer($"{Form(a, random)} was a"));
                    break;
                case 1:
                    Assert.Equal(ISOWeek.GetWeekOfYear(a).ToString(CultureInfo.InvariantCulture), Answer($"{Form(a, random)} is in ISO week"));
                    break;
                case 2:
                    int days = Math.Abs((b - a).Days);
                    Assert.Equal(days == 0 ? "" : days.ToString(CultureInfo.InvariantCulture), Answer($"Days from {Form(a, random)} to {Form(b, random)} ="));
                    break;
                default:
                    int move = random.Next(1, 10000);
                    bool back = random.Next(2) == 0;
                    DateTime? moved = Moved(a, back ? -move : move);
                    Assert.Equal(moved?.ToString("yyyy-MM-dd", CultureInfo.InvariantCulture) ?? "",
                        Answer($"{move} days {(back ? "before" : "after")} {Form(a, random)} ="));
                    break;
            }
        }
    }

    private static DateTime Date(Random random)
    {
        int year = random.Next(3) == 0 ? random.Next(1583, 10000) : random.Next(1900, 2101);
        if (random.Next(6) == 0)
        {
            // the days a year turns on, where weeks and leap days go wrong
            (int m, int d)[] edges = [(1, 1), (1, 3), (1, 4), (12, 28), (12, 29), (12, 31), (2, 28), (3, 1)];
            var (month, day) = edges[random.Next(edges.Length)];
            return new DateTime(year, month, day);
        }
        return new DateTime(year, 1, 1).AddDays(random.Next(DateTime.IsLeapYear(year) ? 366 : 365));
    }

    private static DateTime? Moved(DateTime date, int days)
    {
        long ticks = date.Ticks + days * TimeSpan.TicksPerDay;
        if (ticks < new DateTime(1583, 1, 1).Ticks || ticks > DateTime.MaxValue.Ticks)
        {
            return null;
        }
        return new DateTime(ticks);
    }

    private static string Form(DateTime d, Random random)
    {
        string month = CultureInfo.InvariantCulture.DateTimeFormat.GetMonthName(d.Month);
        string ordinal = d.Day switch { 1 or 21 or 31 => "st", 2 or 22 => "nd", 3 or 23 => "rd", _ => "th" };
        return random.Next(6) switch
        {
            0 => $"{d.Day} {month} {d.Year}",
            1 => $"{month} {d.Day}, {d.Year}",
            2 => $"{d.Day}{ordinal} of {month}, {d.Year}",
            3 => $"{month[..3]} {d.Day} {d.Year}",
            _ => d.ToString("yyyy-MM-dd", CultureInfo.InvariantCulture),
        };
    }
}
