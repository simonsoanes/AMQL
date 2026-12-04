using System.Collections;
using System.Reflection;
using Amql.Vindex3;

namespace Amql.Inference;

/// <summary>
/// A copy of a plan object (a <see cref="LayerPlan"/> and everything under it) whose every
/// <see cref="OperandRef"/> is moved by a mapping, and every string that names tensors by a
/// prefix (a routed FFN's expert prefixes) with it: the same structure over another object's
/// tensors. What is not a plan object (numbers, policies, flags) is shared as it is.
/// </summary>
public static class PlanRebind
{
    /// <summary>The copy. <paramref name="map"/> takes a reference and gives its new one;
    /// <paramref name="mapPrefix"/> takes a tensor-name prefix and gives its new one.</summary>
    public static T Copy<T>(T plan, Func<OperandRef, OperandRef> map, Func<string, string> mapPrefix) where T : class =>
        (T)CopyValue(plan, map, mapPrefix)!;

    private static readonly MethodInfo Clone = typeof(object).GetMethod("MemberwiseClone", BindingFlags.Instance | BindingFlags.NonPublic)!;

    private static object? CopyValue(object? value, Func<OperandRef, OperandRef> map, Func<string, string> mapPrefix)
    {
        switch (value)
        {
            case null:
                return null;
            case OperandRef r:
                return map(r);
            case string:
                return value;   // a string property is mapped by its owner, which knows whether it names tensors
        }
        var type = value.GetType();
        if (type.IsArray && type.GetElementType() is { } element && IsPlanType(element))
        {
            var source = (Array)value;
            var copy = Array.CreateInstance(element, source.Length);
            for (int i = 0; i < source.Length; i++)
            {
                copy.SetValue(CopyValue(source.GetValue(i), map, mapPrefix), i);
            }
            return copy;
        }
        if (value is IList list && type.IsGenericType && IsPlanType(type.GetGenericArguments()[0]))
        {
            var copy = (IList)Activator.CreateInstance(typeof(List<>).MakeGenericType(type.GetGenericArguments()[0]))!;
            foreach (var item in list)
            {
                copy.Add(CopyValue(item, map, mapPrefix));
            }
            return copy;
        }
        if (!IsPlanType(type) || type.IsValueType)
        {
            return value;
        }
        var clone = Clone.Invoke(value, null)!;
        foreach (var property in type.GetProperties(BindingFlags.Instance | BindingFlags.Public))
        {
            if (!property.CanWrite || property.GetIndexParameters().Length > 0)
            {
                continue;
            }
            object? current = property.GetValue(value);
            object? next = property.PropertyType == typeof(string) && current is string s && property.Name.EndsWith("Prefix", StringComparison.Ordinal)
                ? mapPrefix(s)
                : CopyValue(current, map, mapPrefix);
            if (!ReferenceEquals(next, current))
            {
                property.SetValue(clone, next);
            }
        }
        return clone;
    }

    /// <summary>A type that holds tensor references: the plan's own (and the references themselves).</summary>
    private static bool IsPlanType(Type type) =>
        type == typeof(OperandRef) ||
        (type.IsClass && type != typeof(string) && (type.Assembly == typeof(LayerPlan).Assembly || type.Namespace == typeof(OperandRef).Namespace) &&
         !type.IsSubclassOf(typeof(Delegate)));
}
