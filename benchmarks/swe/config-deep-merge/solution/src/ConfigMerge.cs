namespace Configuration;

/// <summary>A configuration is a dictionary whose values may be nested dictionaries (sections).</summary>
public static class ConfigMerge
{
    /// <summary>A new configuration: the overlay's values over the base's.</summary>
    public static Dictionary<string, object?> Merge(Dictionary<string, object?> baseConfig, Dictionary<string, object?> overlay)
    {
        var result = Copy(baseConfig);
        foreach (var (key, value) in overlay)
        {
            if (value is null)
            {
                result.Remove(key);
            }
            else if (value is Dictionary<string, object?> section && result.GetValueOrDefault(key) is Dictionary<string, object?> existing)
            {
                result[key] = Merge(existing, section);
            }
            else
            {
                result[key] = value is Dictionary<string, object?> s ? Copy(s) : value;
            }
        }
        return result;
    }

    private static Dictionary<string, object?> Copy(Dictionary<string, object?> section) =>
        section.ToDictionary(e => e.Key, e => e.Value is Dictionary<string, object?> inner ? (object?)Copy(inner) : e.Value);
}
