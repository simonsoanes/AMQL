namespace Amql.Bench.Sandbox;

/// <summary>
/// The source compiled into every sandboxed assembly beside the workspace's
/// files: a small xUnit-compatible surface (<c>[Fact]</c>, <c>[Theory]</c>,
/// <c>[InlineData]</c>, <c>Assert</c>) so tests read like ordinary .NET tests,
/// and the step budget the rewriter calls into. It is ours, so the API policy
/// and the rewriter skip it.
/// </summary>
internal static class TestFrameworkSource
{
    public const string Path = "<bench>/Xunit.cs";

    public const string Text = """
        #nullable enable
        namespace Xunit
        {
            using System;
            using System.Collections;
            using System.Collections.Generic;
            using System.Linq;

            [AttributeUsage(AttributeTargets.Method)]
            public class FactAttribute : Attribute { public string? Skip { get; set; } public string? DisplayName { get; set; } }

            [AttributeUsage(AttributeTargets.Method)]
            public sealed class TheoryAttribute : FactAttribute { }

            [AttributeUsage(AttributeTargets.Method, AllowMultiple = true)]
            public sealed class InlineDataAttribute : Attribute
            {
                public InlineDataAttribute(params object?[] data) { Data = data; }
                public object?[] Data { get; }
            }

            public class XunitException : Exception { public XunitException(string message) : base(message) { } }

            public static class Assert
            {
                static string Show(object? value) => value switch
                {
                    null => "null",
                    string s => "\"" + s + "\"",
                    char c => "'" + c + "'",
                    IEnumerable e => "[" + string.Join(", ", e.Cast<object?>().Select(Show)) + "]",
                    _ => value.ToString() ?? "",
                };

                static bool Matches(object? a, object? b)
                {
                    if (a is null || b is null) return a is null && b is null;
                    if (a is string || b is string) return Equals(a, b);
                    if (a is IEnumerable ea && b is IEnumerable eb)
                    {
                        var la = ea.Cast<object?>().ToList();
                        var lb = eb.Cast<object?>().ToList();
                        if (la.Count != lb.Count) return false;
                        for (int i = 0; i < la.Count; i++) if (!Matches(la[i], lb[i])) return false;
                        return true;
                    }
                    return Equals(a, b);
                }

                public static void Equal<T>(T expected, T actual)
                {
                    if (!Matches(expected, actual)) throw new XunitException("Assert.Equal() Failure\n  Expected: " + Show(expected) + "\n  Actual:   " + Show(actual));
                }

                public static void Equal<T>(IEnumerable<T> expected, IEnumerable<T> actual)
                {
                    if (!Matches(expected, actual)) throw new XunitException("Assert.Equal() Failure\n  Expected: " + Show(expected) + "\n  Actual:   " + Show(actual));
                }

                public static void Equal(double expected, double actual, int precision)
                {
                    if (Math.Round(expected, precision) != Math.Round(actual, precision))
                        throw new XunitException("Assert.Equal() Failure\n  Expected: " + expected + "\n  Actual:   " + actual + " (to " + precision + " places)");
                }

                public static void NotEqual<T>(T expected, T actual)
                {
                    if (Matches(expected, actual)) throw new XunitException("Assert.NotEqual() Failure\n  Not expected: " + Show(expected));
                }

                public static void True(bool condition, string? message = null)
                {
                    if (!condition) throw new XunitException(message ?? "Assert.True() Failure\n  Expected: True\n  Actual:   False");
                }

                public static void False(bool condition, string? message = null)
                {
                    if (condition) throw new XunitException(message ?? "Assert.False() Failure\n  Expected: False\n  Actual:   True");
                }

                public static void Null(object? value)
                {
                    if (value is not null) throw new XunitException("Assert.Null() Failure\n  Actual: " + Show(value));
                }

                public static void NotNull(object? value)
                {
                    if (value is null) throw new XunitException("Assert.NotNull() Failure");
                }

                public static void Same(object? expected, object? actual)
                {
                    if (!ReferenceEquals(expected, actual)) throw new XunitException("Assert.Same() Failure");
                }

                public static void NotSame(object? expected, object? actual)
                {
                    if (ReferenceEquals(expected, actual)) throw new XunitException("Assert.NotSame() Failure");
                }

                public static void Empty(IEnumerable collection)
                {
                    if (collection.Cast<object?>().Any()) throw new XunitException("Assert.Empty() Failure\n  Collection: " + Show(collection));
                }

                public static void NotEmpty(IEnumerable collection)
                {
                    if (!collection.Cast<object?>().Any()) throw new XunitException("Assert.NotEmpty() Failure");
                }

                public static T Single<T>(IEnumerable<T> collection)
                {
                    var list = collection.ToList();
                    if (list.Count != 1) throw new XunitException("Assert.Single() Failure\n  Collection: " + Show(list));
                    return list[0];
                }

                public static void Contains<T>(T expected, IEnumerable<T> collection)
                {
                    if (!collection.Any(x => Matches(x, expected))) throw new XunitException("Assert.Contains() Failure\n  Not found: " + Show(expected) + "\n  In: " + Show(collection));
                }

                public static void DoesNotContain<T>(T expected, IEnumerable<T> collection)
                {
                    if (collection.Any(x => Matches(x, expected))) throw new XunitException("Assert.DoesNotContain() Failure\n  Found: " + Show(expected));
                }

                public static void Contains(string expected, string? actual)
                {
                    if (actual is null || !actual.Contains(expected, StringComparison.Ordinal)) throw new XunitException("Assert.Contains() Failure\n  Not found: " + Show(expected) + "\n  In: " + Show(actual));
                }

                public static void StartsWith(string expected, string? actual)
                {
                    if (actual is null || !actual.StartsWith(expected, StringComparison.Ordinal)) throw new XunitException("Assert.StartsWith() Failure\n  Expected: " + Show(expected) + "\n  Actual:   " + Show(actual));
                }

                public static void InRange<T>(T actual, T low, T high) where T : IComparable<T>
                {
                    if (actual.CompareTo(low) < 0 || actual.CompareTo(high) > 0) throw new XunitException("Assert.InRange() Failure\n  Range: (" + low + " - " + high + ")\n  Actual: " + actual);
                }

                public static T IsType<T>(object? value)
                {
                    if (value is null || value.GetType() != typeof(T)) throw new XunitException("Assert.IsType() Failure\n  Expected: " + typeof(T).Name + "\n  Actual:   " + (value?.GetType().Name ?? "null"));
                    return (T)value;
                }

                public static T Throws<T>(Action action) where T : Exception
                {
                    try { action(); }
                    catch (global::BenchRuntime.BudgetExceededException) { throw; }
                    catch (Exception e)
                    {
                        if (e.GetType() == typeof(T)) return (T)e;
                        throw new XunitException("Assert.Throws() Failure\n  Expected: " + typeof(T).Name + "\n  Actual:   " + e.GetType().Name + ": " + e.Message);
                    }
                    throw new XunitException("Assert.Throws() Failure\n  Expected: " + typeof(T).Name + "\n  Actual:   (no exception was thrown)");
                }

                public static T Throws<T>(Func<object?> func) where T : Exception => Throws<T>(() => { func(); });

                public static T ThrowsAny<T>(Action action) where T : Exception
                {
                    try { action(); }
                    catch (global::BenchRuntime.BudgetExceededException) { throw; }
                    catch (T e) { return e; }
                    catch (Exception e) { throw new XunitException("Assert.ThrowsAny() Failure\n  Expected: " + typeof(T).Name + "\n  Actual:   " + e.GetType().Name + ": " + e.Message); }
                    throw new XunitException("Assert.ThrowsAny() Failure\n  Expected: " + typeof(T).Name + "\n  Actual:   (no exception was thrown)");
                }

                public static void All<T>(IEnumerable<T> collection, Action<T> action)
                {
                    int i = 0;
                    foreach (var item in collection)
                    {
                        try { action(item); }
                        catch (global::BenchRuntime.BudgetExceededException) { throw; }
                        catch (XunitException e) { throw new XunitException("Assert.All() Failure: item " + i + " " + Show(item) + "\n" + e.Message); }
                        i++;
                    }
                }

                public static void Fail(string message) => throw new XunitException("Assert.Fail(): " + message);
            }
        }

        namespace BenchRuntime
        {
            public sealed class BudgetExceededException : System.Exception
            {
                public BudgetExceededException(string message) : base(message) { }
            }

            /// <summary>Called at every loop iteration and member entry of the workspace's code.</summary>
            public static class Budget
            {
                public static long Steps;
                public static long MaxSteps = 200_000_000;
                public static long DeadlineMs = long.MaxValue;
                public static long MaxAllocatedBytes = 1L << 30;
                public static long AllocatedAtStart;
                public static string? Tripped;

                public static void Start(long maxSteps, long milliseconds, long maxAllocatedBytes)
                {
                    Steps = 0;
                    MaxSteps = maxSteps;
                    DeadlineMs = System.Environment.TickCount64 + milliseconds;
                    MaxAllocatedBytes = maxAllocatedBytes;
                    AllocatedAtStart = System.GC.GetAllocatedBytesForCurrentThread();
                    Tripped = null;
                }

                public static void Tick()
                {
                    if (Tripped is not null) throw new BudgetExceededException(Tripped);
                    if (++Steps > MaxSteps) Trip("the test ran more than " + MaxSteps.ToString("N0") + " steps (an endless loop?)");
                    if ((Steps & 4095) == 0)
                    {
                        if (System.Environment.TickCount64 > DeadlineMs) Trip("the test ran past its time limit (an endless loop?)");
                        if (System.GC.GetAllocatedBytesForCurrentThread() - AllocatedAtStart > MaxAllocatedBytes) Trip("the test allocated more than " + (MaxAllocatedBytes >> 20) + " MB");
                    }
                    try { System.Runtime.CompilerServices.RuntimeHelpers.EnsureSufficientExecutionStack(); }
                    catch (System.InsufficientExecutionStackException) { Trip("the stack overflowed (unbounded recursion?)"); }
                }

                public static T Pass<T>(T value) => value;

                static void Trip(string why)
                {
                    Tripped = why;
                    throw new BudgetExceededException(why);
                }
            }
        }
        """;
}
