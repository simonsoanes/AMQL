using System.IO;
using System.Runtime.InteropServices;
using System.Text;

namespace Amql.Gui.Services;

/// <summary>
/// Keeps a secret (the cluster key) out of the settings file in clear. On Windows it is encrypted
/// with DPAPI for the current user (the settings hold <c>dpapi:</c> and the encrypted bytes, which
/// only this Windows account on this machine can decrypt). Elsewhere, where there is no DPAPI, the
/// secret is written to a file of its own beside the settings, readable and writable by the owner
/// alone (mode 0600), and the settings hold only <c>file:</c> and that file's name.
/// </summary>
public static class SecretStore
{
    private const string DpapiPrefix = "dpapi:";
    private const string FilePrefix = "file:";
    private static readonly byte[] Entropy = Encoding.UTF8.GetBytes("AMQL Studio secret v1");

    /// <summary>The secret protected, as the settings may hold it. <paramref name="folder"/> and
    /// <paramref name="name"/> say where the file goes when there is no DPAPI.</summary>
    public static string Protect(string secret, string folder, string name)
    {
        if (OperatingSystem.IsWindows())
        {
            return DpapiPrefix + Convert.ToBase64String(Dpapi.Protect(Encoding.UTF8.GetBytes(secret), Entropy));
        }
        Directory.CreateDirectory(folder);
        string path = Path.Combine(folder, name);
        // Created empty with the owner's permissions alone, then written: never readable by others, even briefly.
        using (var stream = new FileStream(path, new FileStreamOptions
               {
                   Mode = FileMode.Create,
                   Access = FileAccess.Write,
                   UnixCreateMode = UnixFileMode.UserRead | UnixFileMode.UserWrite,
               }))
        {
            stream.Write(Encoding.UTF8.GetBytes(secret));
        }
        File.SetUnixFileMode(path, UnixFileMode.UserRead | UnixFileMode.UserWrite);
        return FilePrefix + name;
    }

    /// <summary>The secret back, or null when there is none or it cannot be read (another user, another machine, a damaged value).</summary>
    public static string? Unprotect(string? stored, string folder)
    {
        if (string.IsNullOrEmpty(stored))
        {
            return null;
        }
        try
        {
            if (stored.StartsWith(DpapiPrefix, StringComparison.Ordinal) && OperatingSystem.IsWindows())
            {
                return Encoding.UTF8.GetString(Dpapi.Unprotect(Convert.FromBase64String(stored[DpapiPrefix.Length..]), Entropy));
            }
            if (stored.StartsWith(FilePrefix, StringComparison.Ordinal))
            {
                string path = Path.Combine(folder, Path.GetFileName(stored[FilePrefix.Length..]));
                return File.Exists(path) ? File.ReadAllText(path, Encoding.UTF8) : null;
            }
        }
        catch (Exception e) when (e is FormatException or IOException or UnauthorizedAccessException or System.ComponentModel.Win32Exception)
        {
        }
        return null;
    }

    /// <summary>Forgets a stored secret: its file, when it has one.</summary>
    public static void Forget(string? stored, string folder)
    {
        if (stored is not null && stored.StartsWith(FilePrefix, StringComparison.Ordinal))
        {
            try
            {
                File.Delete(Path.Combine(folder, Path.GetFileName(stored[FilePrefix.Length..])));
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
            }
        }
    }

    /// <summary>CryptProtectData / CryptUnprotectData from crypt32, for the current user, without a prompt.</summary>
    private static class Dpapi
    {
        private const int UiForbidden = 0x1;

        [StructLayout(LayoutKind.Sequential)]
        private struct Blob
        {
            public int Size;
            public IntPtr Data;
        }

        [DllImport("crypt32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
        private static extern bool CryptProtectData(ref Blob dataIn, string? description, ref Blob entropy, IntPtr reserved,
            IntPtr prompt, int flags, ref Blob dataOut);

        [DllImport("crypt32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
        private static extern bool CryptUnprotectData(ref Blob dataIn, IntPtr description, ref Blob entropy, IntPtr reserved,
            IntPtr prompt, int flags, ref Blob dataOut);

        [DllImport("kernel32.dll")]
        private static extern IntPtr LocalFree(IntPtr memory);

        public static byte[] Protect(byte[] data, byte[] entropy) => Run(data, entropy, protect: true);

        public static byte[] Unprotect(byte[] data, byte[] entropy) => Run(data, entropy, protect: false);

        private static byte[] Run(byte[] data, byte[] entropy, bool protect)
        {
            var input = GCHandle.Alloc(data, GCHandleType.Pinned);
            var salt = GCHandle.Alloc(entropy, GCHandleType.Pinned);
            var output = new Blob();
            try
            {
                var dataIn = new Blob { Size = data.Length, Data = input.AddrOfPinnedObject() };
                var entropyIn = new Blob { Size = entropy.Length, Data = salt.AddrOfPinnedObject() };
                bool ok = protect
                    ? CryptProtectData(ref dataIn, "AMQL Studio", ref entropyIn, IntPtr.Zero, IntPtr.Zero, UiForbidden, ref output)
                    : CryptUnprotectData(ref dataIn, IntPtr.Zero, ref entropyIn, IntPtr.Zero, IntPtr.Zero, UiForbidden, ref output);
                if (!ok)
                {
                    throw new System.ComponentModel.Win32Exception(Marshal.GetLastWin32Error());
                }
                var result = new byte[output.Size];
                Marshal.Copy(output.Data, result, 0, output.Size);
                return result;
            }
            finally
            {
                if (output.Data != IntPtr.Zero)
                {
                    LocalFree(output.Data);
                }
                input.Free();
                salt.Free();
            }
        }
    }
}
