<#
binary-cache.ps1 — prebuilt native binary cache for amql_cuda / amql_hip.

Binaries are keyed by the target and a hash of the sources they are compiled from:

    <root>/<target>/<sha256 of sources>/<backend zip>

  target   os-cpu-backend-version-arch, lower case, e.g.
             win-x64-cuda13.3-sm_120
             linux-arm64-cuda13.0-sm_121
             win-x64-hip6.4-gfx1030+gfx1100
  hash     sha256 over the compiled sources (see Get-SourceHash); line endings
           are normalised so Windows and Linux checkouts hash the same.
  zip      amql_cuda.zip (CUDA) or amql_hip.zip (HIP), holding the library.

Where it fetches from and uploads to (any user can override either):
  AMQL_CACHE_SOURCE  fetch root: an http(s) URL, a file:// URL or a plain path
                     (UNC, D:\cache\AMQL, ...). Default https://static.nullify.net/AMQL
  AMQL_CACHE_DEST    upload root: any path the user can write. Default
                     \\hel-web1.nullify.net\Sites\static.nullify.net\AMQL; set it
                     "none" to never upload.
  -Source / -Dest    the same, on the command line (win over the env vars).
Set AMQL_CACHE=0 to turn the cache off (always build, never upload).

Actions:
  -Action fetch   download the zip into bin\ if it exists; exit 0 hit, 2 miss.
  -Action upload  zip bin\<library> and copy it to the share if reachable and
                  not already there; never fails the build (exit 0).
  -Action key     print the target and hash.

Upload the binaries in bin\ by hand (the standalone form):
  powershell -ExecutionPolicy Bypass -File native\amql_cuda\binary-cache.ps1 -Action upload -Backend cuda -Arch sm_120
  (the toolkit version is read from nvcc / the HIP SDK unless -Version is given)
#>
[CmdletBinding()]
param(
    [ValidateSet('fetch', 'upload', 'key')] [string] $Action = 'key',
    [ValidateSet('cuda', 'hip')] [string] $Backend = 'cuda',
    # sm_120 for CUDA; gfx targets for HIP, separated by ; or space
    [string] $Arch,
    # toolkit version, e.g. 13.3 (CUDA) or 6.4 (HIP); detected when empty
    [string] $Version,
    # where to fetch from (URL or path) / upload to (path); override the env vars
    [string] $Source,
    [string] $Dest,
    [switch] $Force
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression, System.IO.Compression.FileSystem
$here = $PSScriptRoot

# The files that go into the library: every .cu on the build lines and the
# headers they include. Keep in step with build-*.cmd / build-*.sh.
$Sources = @('amql_cuda.cu', 'amql_depth.cu', 'amql_engine.cu', 'amql_graph.cu', 'amql_hyper.cu',
             'amql_moe.cu', 'amql_sparse.cu', 'amql_train.cu', 'amql_vision.cu', 'amql_audio.cu', 'amql_speech.cu', 'amql_memory.cu', 'amql_block_draft.cu', 'amql_lora_train.cu', 'amql_gdn.cu', 'amql_streams.cu', 'amql_branch.cu', 'amql_window_memory.cu', 'amql_ffn.cu', 'amql_passes.cu', 'amql_block_attention.cu', 'amql_teacher.cu',
             'amql_engine.h', 'amql_gpu.h', 'amql_image.cuh', 'amql_image_decoder.cuh')

function Get-Sha256Hex([byte[]] $bytes) {
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try { return (($sha.ComputeHash($bytes) | ForEach-Object { $_.ToString('x2') }) -join '') }
    finally { $sha.Dispose() }
}

# sha256 of a manifest of "<sha256 of file>  <name>\n" lines in sorted name
# order, each file with CRLF turned into LF. build-cuda.sh computes the same.
function Get-SourceHash {
    $lines = foreach ($name in ($Sources | Sort-Object -CaseSensitive)) {
        $bytes = [System.IO.File]::ReadAllBytes((Join-Path $here $name))
        $out = New-Object System.IO.MemoryStream($bytes.Length)
        for ($i = 0; $i -lt $bytes.Length; $i++) {
            if ($bytes[$i] -eq 13 -and $i + 1 -lt $bytes.Length -and $bytes[$i + 1] -eq 10) { continue }
            $out.WriteByte($bytes[$i])
        }
        "$(Get-Sha256Hex $out.ToArray())  $name`n"
    }
    return Get-Sha256Hex ([System.Text.Encoding]::ASCII.GetBytes(($lines -join '')))
}

function Get-ToolkitVersion {
    if ($Backend -eq 'cuda') {
        $nvcc = if ($env:CUDA_ROOT) { Join-Path $env:CUDA_ROOT 'bin\nvcc.exe' } else { 'nvcc' }
        $text = & $nvcc --version 2>$null | Out-String
        if ($text -match 'release (\d+\.\d+)') { return $Matches[1] }
    } else {
        $hip = $env:HIP_PATH
        if ($hip -and (Test-Path (Join-Path $hip 'bin\hipconfig.exe'))) {
            $text = & (Join-Path $hip 'bin\hipconfig.exe') --version 2>$null | Out-String
            if ($text -match '(\d+\.\d+)') { return $Matches[1] }
        }
        if ($hip -and ($hip.TrimEnd('\') -match '(\d+\.\d+)$')) { return $Matches[1] }
    }
    throw "cannot tell the $Backend toolkit version: pass -Version"
}

function Get-Target {
    $cpu = switch ($env:PROCESSOR_ARCHITECTURE) { 'ARM64' { 'arm64' } default { 'x64' } }
    $v = if ($Version) { $Version } else { Get-ToolkitVersion }
    if (-not $Arch) { throw 'pass -Arch (sm_120, gfx1030;gfx1100, ...)' }
    $a = (($Arch -split '[;, ]+' | Where-Object { $_ } | Sort-Object -Unique) -join '+')
    return "win-$cpu-$Backend$v-$a".ToLowerInvariant()
}

$tag = "[amql-$Backend-cache]"
if ($env:AMQL_CACHE -eq '0' -and $Action -ne 'key') { Write-Host "$tag AMQL_CACHE=0: off"; exit 2 }

$lib = "amql_$Backend.dll"
$zipName = "amql_$Backend.zip"
$srcRoot = if ($Source) { $Source } elseif ($env:AMQL_CACHE_SOURCE) { $env:AMQL_CACHE_SOURCE } else { 'https://static.nullify.net/AMQL' }
$srcRoot = $srcRoot.TrimEnd('/', '\')
$shareRoot = if ($Dest) { $Dest } elseif ($null -ne $env:AMQL_CACHE_DEST) { $env:AMQL_CACHE_DEST } else { '\\hel-web1.nullify.net\Sites\static.nullify.net\AMQL' }
$srcIsUrl = $srcRoot -match '^https?://'
if ($srcRoot -match '^file://') { $srcRoot = ([uri]$srcRoot).LocalPath; $srcIsUrl = $false }

try { $target = Get-Target; $hash = Get-SourceHash }
catch { Write-Host "$tag $($_.Exception.Message)"; if ($Action -eq 'fetch') { exit 2 } else { exit 0 } }
$rel = "$target/$hash/$zipName"

switch ($Action) {
    'key' { Write-Host "$target/$hash"; exit 0 }

    'fetch' {
        $url = if ($srcIsUrl) { "$srcRoot/$rel" } else { Join-Path $srcRoot ($rel -replace '/', '\') }
        $tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("amql-cache-" + [guid]::NewGuid().ToString('n'))
        New-Item -ItemType Directory $tmp | Out-Null
        try {
            try {
                if ($srcIsUrl) {
                    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
                    Invoke-WebRequest -Uri $url -OutFile "$tmp\$zipName" -UseBasicParsing -TimeoutSec 60
                } else {
                    Copy-Item -LiteralPath $url "$tmp\$zipName"
                }
            }
            catch { Write-Host "$tag no prebuilt binary at ${url}: building"; exit 2 }
            try { [System.IO.Compression.ZipFile]::ExtractToDirectory("$tmp\$zipName", "$tmp\x") }
            catch { Write-Host "$tag bad zip at ${url}: building"; exit 2 }
            if (-not (Test-Path "$tmp\x\$lib")) { Write-Host "$tag $zipName has no ${lib}: building"; exit 2 }
            New-Item -ItemType Directory -Force (Join-Path $here 'bin') | Out-Null
            Copy-Item "$tmp\x\$lib" (Join-Path $here "bin\$lib") -Force
            Write-Host "$tag fetched prebuilt $lib from $url"
            exit 0
        } finally { Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue }
    }

    'upload' {
        $built = Join-Path $here "bin\$lib"
        if (-not (Test-Path $built)) { Write-Host "$tag no bin\$lib to upload"; exit 0 }
        if (-not $shareRoot -or $shareRoot -eq 'none') { Write-Host "$tag uploads off (AMQL_CACHE_DEST=none): not uploading"; exit 0 }
        if (-not (Test-Path $shareRoot)) { Write-Host "$tag $shareRoot not reachable: not uploading"; exit 0 }
        $destDir = Join-Path $shareRoot ($rel -replace '/', '\' | Split-Path)
        $dest = Join-Path $destDir $zipName
        if ((Test-Path $dest) -and -not $Force) { Write-Host "$tag already on the server: $rel"; exit 0 }
        try {
            $tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("amql-cache-" + [guid]::NewGuid().ToString('n'))
            New-Item -ItemType Directory $tmp | Out-Null
            $z = [System.IO.Compression.ZipFile]::Open("$tmp\$zipName", 'Create')
            try { [void][System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($z, $built, $lib, 'Optimal') }
            finally { $z.Dispose() }
            New-Item -ItemType Directory -Force $destDir | Out-Null
            # copy under a temporary name, then rename, so a reader never sees half a zip
            Copy-Item "$tmp\$zipName" "$dest.partial" -Force
            Move-Item "$dest.partial" $dest -Force
            Write-Host "$tag uploaded $dest"
        } catch { Write-Host "$tag upload failed: $($_.Exception.Message)" }
        finally { if ($tmp) { Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue } }
        exit 0
    }
}
