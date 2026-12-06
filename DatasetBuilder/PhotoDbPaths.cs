using System;
using System.IO;

namespace DatasetBuilder;

internal static class PhotoDbPaths
{
    public static string Expand(string path)
    {
        if (path.Contains("%PHOTODB_ROOT%", StringComparison.OrdinalIgnoreCase)
            && string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("PHOTODB_ROOT")))
            throw new InvalidOperationException("缺少环境变量 PHOTODB_ROOT（PhotoDB 资产根目录）。");
        return Environment.ExpandEnvironmentVariables(path);
    }

    public static string ResolveSource(string path)
    {
        string expanded = Path.GetFullPath(Expand(path));
        string? legacy = Environment.GetEnvironmentVariable("PHOTODB_LEGACY_ROOT");
        string? root = Environment.GetEnvironmentVariable("PHOTODB_ROOT");
        if (string.IsNullOrWhiteSpace(legacy) || string.IsNullOrWhiteSpace(root))
            return expanded;
        string legacyRoot = Path.GetFullPath(legacy);
        string relative = Path.GetRelativePath(legacyRoot, expanded);
        if (relative == "." || relative.StartsWith(".." + Path.DirectorySeparatorChar, StringComparison.Ordinal)
            || Path.IsPathRooted(relative))
            return expanded;
        return Path.GetFullPath(Path.Combine(root, "sources", relative));
    }
}
