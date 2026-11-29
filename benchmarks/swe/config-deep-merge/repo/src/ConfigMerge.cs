namespace Configuration;

/// <summary>A configuration is a dictionary whose values may be nested dictionaries (sections).</summary>
public static class ConfigMerge
{
    /// <summary>A new configuration: the overlay's values over the base's.</summary>
    public static Dictionary<string, object?> Merge(Dictionary<string, object?> baseConfig, Dictionary<string, object?> overlay)
    {
        var result = new Dictionary<string, object?>(baseConfig);
        foreach (var (key, value) in overlay)
        {
            result[key] = value;
        }
        return result;
    }
}
