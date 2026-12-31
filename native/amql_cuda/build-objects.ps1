<#
build-objects.ps1 - incremental per-file build of a native GPU library (Windows).

Compiles each source to its own object in an object cache, reuses an object
whose key still matches, compiles the changed ones in parallel, then links all
of them into one library. Used by build-cuda.cmd; any other build script
(another library from other .cu files) can call it the same way.

The build is whole-program (no -rdc): every .cu is its own translation unit and
its device code never links against another file's, so per-file objects give
the same device code as one nvcc invocation over all the files.

An object's key is a sha256 over
  - the compile arguments (flags, arch) and the source's name,
  - the compiler's full --version text and the host compiler's banner (cl.exe),
  - the contents of the source and of every file it included last time it was
    compiled (the compiler's own dependency list, -MD -MF), system headers too.
A new #include changes the source itself, so it is caught by the source hash.

Layout:  <ObjDir>\<name>.obj   the object
         <ObjDir>\<name>.d     its dependency list (make syntax, from the compiler)
         <ObjDir>\<name>.key   the key it was compiled under
         <ObjDir>\link.key     the key of the last link (objects + link arguments)

The caller sets up the toolchain environment (vcvars64.bat) first.

Example (what build-cuda.cmd runs):
  powershell -NoProfile -ExecutionPolicy Bypass -File build-objects.ps1 `
      -Compiler "%CUDA_ROOT%\bin\nvcc.exe" -Tag amql-cuda `
      -Sources amql_cuda.cu,amql_engine.cu `
      -CompileArgs '-arch=sm_120a','-O3','-std=c++17','-Xcompiler','/MT' `
      -LinkArgs '-arch=sm_120a','-Xcompiler','/MT','--shared' `
      -Libs '-lcublasLt','-lcublas','-lcusolver','-lcudart' `
      -Output bin\amql_cuda.dll -ObjDir obj\amql_cuda\sm_120a

Environment:
  AMQL_NATIVE_JOBS   compilers run at once (default 2: the CPU is shared)
  AMQL_NATIVE_CLEAN  1: drop the cached objects and compile everything (same as -Clean)

Exit code 0 on success, 1 on a compile or link failure.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)] [string] $Compiler,
    # Lists are single strings (powershell -File passes "a,b" as one string):
    # sources separated by spaces or commas; arguments by spaces, "quoted" to keep one with a space.
    [Parameter(Mandatory)] [string] $Sources,
    [string] $CompileArgs = '',
    # Compile arguments that cannot change the object (e.g. nvcc --threads): passed, not keyed.
    [string] $UnkeyedArgs = '',
    [string] $LinkArgs = '',
    [string] $Libs = '',
    [Parameter(Mandatory)] [string] $Output,
    [Parameter(Mandatory)] [string] $ObjDir,
    [string] $ObjExt = '.obj',
    [string] $Tag = 'amql-native',
    [int] $Jobs = 0,
    [switch] $Clean,
    # The shared object cache's target (as binary-cache.ps1 names it): backend and arch,
    # e.g. -CacheBackend cuda -CacheArch sm_120a. Without them no object is shared.
    [string] $CacheBackend,
    [string] $CacheArch
)
$ErrorActionPreference = 'Stop'
$tag = "[$Tag]"
function Split-Args([string] $s) { @([regex]::Matches($s, '"([^"]*)"|(\S+)') | ForEach-Object { if ($_.Groups[1].Success) { $_.Groups[1].Value } else { $_.Groups[2].Value } }) }
# (New names: a [string] parameter would turn an array assigned to it back into one string.)
$srcList = @($Sources -split '[,;\s]+' | Where-Object { $_ })
$cArgs = Split-Args $CompileArgs
$uArgs = Split-Args $UnkeyedArgs
$lArgs = Split-Args $LinkArgs
$libList = Split-Args $Libs
# Bump when the way objects are compiled changes, so old objects are not reused.
$schema = 'build-objects v1'

if ($Jobs -le 0) { $Jobs = if ($env:AMQL_NATIVE_JOBS -match '^\d+$' -and [int]$env:AMQL_NATIVE_JOBS -gt 0) { [int]$env:AMQL_NATIVE_JOBS } else { 2 } }
if ($env:AMQL_NATIVE_CLEAN -eq '1') { $Clean = $true }

$here = (Get-Location).Path
$ObjDir = [System.IO.Path]::GetFullPath((Join-Path $here $ObjDir))
$Output = [System.IO.Path]::GetFullPath((Join-Path $here $Output))
if ($Clean -and (Test-Path $ObjDir)) {
    Write-Host "$tag clean build: removing $ObjDir"
    Remove-Item -Recurse -Force $ObjDir
}
New-Item -ItemType Directory -Force $ObjDir | Out-Null
New-Item -ItemType Directory -Force (Split-Path $Output) | Out-Null

# One build at a time per object folder: a second build in this checkout waits. Windows
# drops the lock when this process ends, however it ends.
$lockPath = Join-Path $ObjDir '.lock'
$lock = $null; $waited = $false
while (-not $lock) {
    try { $lock = [System.IO.File]::Open($lockPath, 'OpenOrCreate', 'ReadWrite', 'None') }
    catch [System.IO.IOException] {
        if (-not $waited) { Write-Host "$tag another build is using ${ObjDir}: waiting"; $waited = $true }
        Start-Sleep -Seconds 2
    }
}
# Holding the lock, what a killed build left half-written can go.
Get-ChildItem -LiteralPath $ObjDir -Filter '*.tmp.*' -File | Remove-Item -Force -ErrorAction SilentlyContinue

# -- hashing --------------------------------------------------------------
$sha = [System.Security.Cryptography.SHA256]::Create()
function Get-Hex([byte[]] $bytes) { (($sha.ComputeHash($bytes) | ForEach-Object { $_.ToString('x2') }) -join '') }
function Get-TextHash([string] $text) { Get-Hex ([System.Text.Encoding]::UTF8.GetBytes($text)) }
$fileHashes = @{}
function Get-FileHashHex([string] $path) {
    if (-not $fileHashes.ContainsKey($path)) {
        $fileHashes[$path] = if (Test-Path -LiteralPath $path -PathType Leaf) { Get-Hex ([System.IO.File]::ReadAllBytes($path)) } else { 'missing' }
    }
    return $fileHashes[$path]
}

# -- toolchain identity ---------------------------------------------------
# Native tools write to stderr; under 'Stop' Windows PowerShell would turn that into an error.
$ErrorActionPreference = 'Continue'
$compilerId = (& $Compiler --version 2>&1 | Out-String).Trim()
if ($LASTEXITCODE -ne 0 -or -not $compilerId) { Write-Host "$tag cannot run $Compiler --version"; exit 1 }
$hostId = ''
$cl = Get-Command cl.exe -ErrorAction SilentlyContinue
if ($cl) { $hostId = ((& $cl.Source 2>&1 | Out-String) -split "`n" | Select-Object -First 1).Trim() }
# Settings the compilers read from the environment change what they build: they go in the key.
$envId = (@('NVCC_PREPEND_FLAGS', 'NVCC_APPEND_FLAGS', 'NVCC_CCBIN', 'CL', '_CL_') | ForEach-Object { "$_=$([Environment]::GetEnvironmentVariable($_))" }) -join ' '
$toolId = "$schema`n$compilerId`n$hostId`n$envId"
$ErrorActionPreference = 'Stop'

# -- dependency files (make syntax: "obj : src \<newline> dep \ ...") ----
function Read-Deps([string] $depFile) {
    $text = [System.IO.File]::ReadAllText($depFile) -replace '\\\r?\n', ' '
    $deps = New-Object System.Collections.Generic.List[string]
    $seenTarget = $false
    foreach ($line in ($text -split '\r?\n')) {
        if (-not $line.Trim()) { continue }
        foreach ($tok in [regex]::Split($line.Trim(), '(?<!\\)\s+')) {
            if (-not $tok) { continue }
            if (-not $seenTarget) { if ($tok -eq ':' -or $tok.EndsWith(':')) { $seenTarget = $true }; continue }
            if ($tok -eq ':') { continue }
            $p = $tok -replace '\\ ', ' ' -replace '\\#', '#' -replace '\$\$', '$'
            if ($p.EndsWith(':')) { continue }   # a phony target line (-MP)
            $deps.Add([System.IO.Path]::GetFullPath([System.IO.Path]::Combine($here, $p)))
        }
    }
    return $deps
}

# The key names no machine path, so another checkout (another machine) with the
# same sources and toolchain computes the same key and can share the object:
# files beside the sources by their relative name, the rest (toolkit and system
# headers) by their contents alone.
$hereSlash = $here.TrimEnd('\') + '\'
function Get-ObjectKey([string] $src, [System.Collections.Generic.List[string]] $deps) {
    $lines = foreach ($d in ($deps | Sort-Object -Unique)) {
        if ($d.StartsWith($hereSlash, [System.StringComparison]::OrdinalIgnoreCase)) {
            "$(Get-FileHashHex $d)  $($d.Substring($hereSlash.Length).Replace('\', '/'))"
        } else { "$(Get-FileHashHex $d)  <system>" }
    }
    $text = "$toolId`nargs:$($cArgs -join ' ')`nsource:$src $(Get-FileHashHex (Join-Path $here $src))`n" + (($lines | Sort-Object) -join "`n")
    $script:lastKeyText = $text   # written beside the key (<name>.keytext): what the key covers, to tell why an object was rebuilt
    return Get-TextHash $text
}

# Quote one argument for a Windows command line (MSVCRT rules).
function ConvertTo-Arg([string] $a) {
    if ($a -and $a -notmatch '[\s"]') { return $a }
    return '"' + ($a -replace '(\\*)"', '$1$1\"' -replace '(\\+)$', '$1$1') + '"'
}

# -- which objects are up to date -----------------------------------------
$todo = New-Object System.Collections.Generic.List[string]
foreach ($src in $srcList) {
    if (-not (Test-Path -LiteralPath (Join-Path $here $src))) { Write-Host "$tag source not found: $src"; exit 1 }
    $name = [System.IO.Path]::GetFileNameWithoutExtension($src)
    $obj = Join-Path $ObjDir "$name$ObjExt"; $dep = Join-Path $ObjDir "$name.d"; $keyFile = Join-Path $ObjDir "$name.key"
    $fresh = $false
    if ((Test-Path $obj) -and (Test-Path $dep) -and (Test-Path $keyFile)) {
        try { $fresh = ((Get-Content -Raw $keyFile).Trim() -eq (Get-ObjectKey $src (Read-Deps $dep))) } catch { $fresh = $false }
    }
    if (-not $fresh) { $todo.Add($src) }
}

# -- shared object cache: fetch what another build already compiled -------
# <root>/<target>/obj/<source>/<key>.zip holding the object, beside the whole
# libraries binary-cache.ps1 keeps (same roots, same AMQL_CACHE switch), so a
# change to one file uploads and downloads that one object.
$remote = $null
if ($CacheBackend -and $CacheArch -and $env:AMQL_CACHE -ne '0') {
    $ver = if ($compilerId -match 'release (\d+\.\d+)') { $Matches[1] } elseif ($compilerId -match '(\d+\.\d+)') { $Matches[1] } else { $null }
    if ($ver) {
        $cpu = switch ($env:PROCESSOR_ARCHITECTURE) { 'ARM64' { 'arm64' } default { 'x64' } }
        $a = (($CacheArch -split '[;, ]+' | Where-Object { $_ } | Sort-Object -Unique) -join '+')
        $src = if ($env:AMQL_CACHE_SOURCE) { $env:AMQL_CACHE_SOURCE } else { 'https://static.nullify.net/AMQL' }
        $src = $src.TrimEnd('/', '\')
        $isUrl = $src -match '^https?://'
        if ($src -match '^file://') { $src = ([uri]$src).LocalPath; $isUrl = $false }
        $dst = if ($null -ne $env:AMQL_CACHE_DEST) { $env:AMQL_CACHE_DEST } else { '\\hel-web1.nullify.net\Sites\static.nullify.net\AMQL' }
        # Reachability is tested once: an unreachable share would otherwise stall every object.
        $canFetch = $isUrl -or (Test-Path -LiteralPath $src)
        $canSend = $dst -and $dst -ne 'none' -and (Test-Path -LiteralPath $dst)
        if (-not $canFetch) { Write-Host "$tag object cache $src not reachable: not fetching" }
        $remote = [pscustomobject]@{ Target = "win-$cpu-$CacheBackend$ver-$a".ToLowerInvariant(); Source = $src; IsUrl = $isUrl; Dest = $dst; CanFetch = $canFetch; CanSend = $canSend; Misses = 0 }
    }
}
Add-Type -AssemblyName System.IO.Compression, System.IO.Compression.FileSystem

function Get-RemoteRel([string] $src, [string] $key) { "$($remote.Target)/obj/$src/$key.zip" }

# Fetch one object into $obj; true on a hit.
function Receive-Object([string] $src, [string] $key, [string] $obj) {
    $rel = Get-RemoteRel $src $key
    $tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("amql-obj-" + [guid]::NewGuid().ToString('n'))
    New-Item -ItemType Directory $tmp | Out-Null
    try {
        if ($remote.IsUrl) {
            [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
            $ProgressPreference = 'SilentlyContinue'
            Invoke-WebRequest -Uri "$($remote.Source)/$rel" -OutFile "$tmp\o.zip" -UseBasicParsing -TimeoutSec 60
        } else {
            Copy-Item -LiteralPath (Join-Path $remote.Source ($rel -replace '/', '\')) "$tmp\o.zip"
        }
        [System.IO.Compression.ZipFile]::ExtractToDirectory("$tmp\o.zip", "$tmp\x")
        $name = [System.IO.Path]::GetFileName($obj)
        if (-not (Test-Path "$tmp\x\$name")) { return $false }
        Copy-Item "$tmp\x\$name" "$obj.tmp.$PID" -Force
        Move-Item "$obj.tmp.$PID" $obj -Force
        return $true
    } catch { Remove-Item "$obj.tmp.$PID" -ErrorAction SilentlyContinue; return $false }
    finally { Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue }
}

# Share one compiled object; never fails the build.
function Send-Object([string] $src, [string] $key, [string] $obj) {
    if (-not $remote -or -not $remote.CanSend) { return }
    $dest = Join-Path $remote.Dest ((Get-RemoteRel $src $key) -replace '/', '\')
    if (Test-Path $dest) { return }
    $tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("amql-obj-" + [guid]::NewGuid().ToString('n'))
    try {
        New-Item -ItemType Directory $tmp | Out-Null
        $z = [System.IO.Compression.ZipFile]::Open("$tmp\o.zip", 'Create')
        try { [void][System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($z, $obj, [System.IO.Path]::GetFileName($obj), 'Optimal') }
        finally { $z.Dispose() }
        New-Item -ItemType Directory -Force (Split-Path $dest) | Out-Null
        # (A name of its own per writer: two machines sharing one object never mix halves.)
        $partial = "$dest.partial.$PID.$env:COMPUTERNAME"
        Copy-Item "$tmp\o.zip" $partial -Force
        Move-Item $partial $dest -Force
        Write-Host "$tag shared $src ($((Split-Path -Leaf $dest)))"
    } catch {
        Remove-Item "$dest.partial.$PID.$env:COMPUTERNAME" -ErrorAction SilentlyContinue
        Write-Host "$tag sharing $src failed: $($_.Exception.Message)"
    }
    finally { Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue }
}

# A clean build compiles everything: it never fetches (it still shares what it compiles).
if ($remote -and $remote.CanFetch -and $todo.Count -gt 0 -and -not $Clean) {
    $fetched = New-Object System.Collections.Generic.List[string]
    foreach ($src in $todo) {
        $name = [System.IO.Path]::GetFileNameWithoutExtension($src)
        $obj = Join-Path $ObjDir "$name$ObjExt"; $dep = Join-Path $ObjDir "$name.d"; $keyFile = Join-Path $ObjDir "$name.key"
        # The key needs the file's dependencies: from its last compile, else from the preprocessor (-M).
        # (With a list from a last compile, an edit that added an #include just misses and compiles.)
        $depList = $null; $key = $null; $fresh = $false
        Remove-Item $keyFile -ErrorAction SilentlyContinue   # the object may be replaced: no key until it is whole
        if (Test-Path $dep) { try { $depList = Read-Deps $dep } catch { $depList = $null } }
        if ($depList) {
            $key = Get-ObjectKey $src $depList
            if (Receive-Object $src $key $obj) { $fresh = $true }
        } else {
            $mdep = Join-Path $ObjDir "$name.m.d"
            $p = Start-Process -FilePath $Compiler -ArgumentList ((@($cArgs) + @('-M', $src) | ForEach-Object { ConvertTo-Arg $_ }) -join ' ') `
                -WorkingDirectory $here -NoNewWindow -PassThru -RedirectStandardOutput $mdep -RedirectStandardError "$mdep.err"
            # Not -Wait: it also waits for what the compiler leaves behind, and cl's telemetry (vctip.exe) can stay for many minutes.
            $null = $p.Handle   # held, or ExitCode is not kept
            $p.WaitForExit()
            Remove-Item "$mdep.err" -ErrorAction SilentlyContinue
            if ($p.ExitCode -eq 0) {
                $depList = Read-Deps $mdep
                $key2 = Get-ObjectKey $src $depList
                if (Receive-Object $src $key2 $obj) { $fresh = $true; $key = $key2; Copy-Item $mdep $dep -Force }
            }
            Remove-Item $mdep -ErrorAction SilentlyContinue
        }
        if ($fresh) {
            Set-Content -NoNewline -Encoding ascii $keyFile $key
            $fetched.Add($src)
            Write-Host "$tag fetched $src from the object cache"
        }
    }
    foreach ($s in $fetched) { [void]$todo.Remove($s) }
}

$reused = $srcList.Count - $todo.Count
if ($todo.Count -eq 0) {
    Write-Host "$tag all $($srcList.Count) objects up to date in $ObjDir"
} else {
    Write-Host "$tag compiling $($todo.Count) of $($srcList.Count) files ($reused reused), $Jobs at once: $($todo -join ' ')"
}

# -- compile the stale ones, $Jobs at a time ------------------------------
$failed = New-Object System.Collections.Generic.List[string]
$running = @()
$queue = New-Object System.Collections.Generic.Queue[string]
foreach ($s in $todo) { $queue.Enqueue($s) }
$sw = [System.Diagnostics.Stopwatch]::StartNew()

# The compilers run in a job object that closes with this process: a build that is killed
# (not only one stopped with Ctrl+C) takes its compilers with it.
$killJob = [IntPtr]::Zero
if ($todo.Count -gt 0) {
    try {
        Add-Type -ErrorAction Stop -TypeDefinition @'
using System; using System.Runtime.InteropServices;
public static class AmqlKillJob {
    [StructLayout(LayoutKind.Sequential)] struct Basic { public long a, b; public uint Flags; public UIntPtr c, d; public IntPtr e; public UIntPtr f; public uint g, h; }
    [StructLayout(LayoutKind.Sequential)] struct Io { public ulong a, b, c, d, e, f; }
    [StructLayout(LayoutKind.Sequential)] struct Ext { public Basic B; public Io I; public UIntPtr p, q, r, s; }
    [DllImport("kernel32.dll")] static extern IntPtr CreateJobObject(IntPtr a, string n);
    [DllImport("kernel32.dll")] static extern bool SetInformationJobObject(IntPtr j, int c, ref Ext i, int n);
    [DllImport("kernel32.dll")] public static extern bool AssignProcessToJobObject(IntPtr j, IntPtr p);
    public static IntPtr Create() {
        IntPtr j = CreateJobObject(IntPtr.Zero, null);
        Ext e = new Ext(); e.B.Flags = 0x2000;   // JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        SetInformationJobObject(j, 9, ref e, Marshal.SizeOf(typeof(Ext)));
        return j;
    }
}
'@
        $killJob = [AmqlKillJob]::Create()
    } catch { $killJob = [IntPtr]::Zero }
}

function Complete-Job($job) {
    $job.Process.WaitForExit()
    $code = $job.Process.ExitCode
    $out = ((Get-Content -Raw $job.Out -ErrorAction SilentlyContinue) + (Get-Content -Raw $job.Err -ErrorAction SilentlyContinue))
    Remove-Item $job.Out, $job.Err -ErrorAction SilentlyContinue
    # The compiler echoes the file name; print anything beyond that (warnings, errors).
    $lines = @($out -split '\r?\n' | Where-Object { $_.Trim() -and $_.Trim() -ne $job.Src -and $_.Trim() -ne [System.IO.Path]::GetFileName($job.Src) -and $_.Trim() -notmatch '^tmpxft_\S*\.cpp$' })
    if ($lines.Count) { $lines | ForEach-Object { Write-Host $_ } }
    $secs = [math]::Round(((Get-Date) - $job.Start).TotalSeconds)
    if ($code -ne 0) {
        Write-Host "$tag FAILED $($job.Src) (exit $code, ${secs}s)"
        Remove-Item $job.TmpObj, $job.TmpDep, $job.Obj, $job.Dep, $job.Key -ErrorAction SilentlyContinue
        $script:failed.Add($job.Src)
        return
    }
    Move-Item $job.TmpObj $job.Obj -Force
    Move-Item $job.TmpDep $job.Dep -Force
    # Key over the dependencies this compile actually read, unless one of them (or the
    # source) changed while it ran - an edit or a pull: the object may be of the old text,
    # so it gets no key (the next build compiles it again) and is not shared.
    $deps = Read-Deps $job.Dep
    $changed = @(@((Join-Path $here $job.Src)) + @($deps) | Where-Object {
        (Test-Path -LiteralPath $_ -PathType Leaf) -and (Get-Item -LiteralPath $_).LastWriteTimeUtc -ge $job.StartUtc })
    if ($changed.Count) {
        Write-Host "$tag compiled $($job.Src) (${secs}s), but $(Split-Path -Leaf $changed[0]) changed meanwhile: not keyed, it compiles again next build"
        return
    }
    $script:fileHashes.Clear()
    $key = Get-ObjectKey $job.Src $deps
    Set-Content -NoNewline -Encoding ascii $job.Key $key
    Set-Content -NoNewline -Encoding utf8 ([System.IO.Path]::ChangeExtension($job.Key, '.keytext')) $script:lastKeyText
    Write-Host "$tag compiled $($job.Src) (${secs}s)"
    if ($remote) { Send-Object $job.Src $key $job.Obj }
}

# Stopped with Ctrl+C, the compilers still running are stopped too (with their children).
try {
while ($queue.Count -gt 0 -or $running.Count -gt 0) {
    while ($queue.Count -gt 0 -and $running.Count -lt $Jobs -and $failed.Count -eq 0) {
        $src = $queue.Dequeue()
        $name = [System.IO.Path]::GetFileNameWithoutExtension($src)
        $obj = Join-Path $ObjDir "$name$ObjExt"; $dep = Join-Path $ObjDir "$name.d"; $keyFile = Join-Path $ObjDir "$name.key"
        Remove-Item $keyFile -ErrorAction SilentlyContinue
        # Output to temporary names, moved into place once whole.
        $tmpObj = "$obj.tmp.$PID"; $tmpDep = "$dep.tmp.$PID"
        $startUtc = [DateTime]::UtcNow
        $argv = @($cArgs) + @($uArgs) + @('-c', $src, '-o', $tmpObj, '-MD', '-MF', $tmpDep)
        $outLog = Join-Path $ObjDir "$name.out.log"; $errLog = Join-Path $ObjDir "$name.err.log"
        $p = Start-Process -FilePath $Compiler -ArgumentList (($argv | ForEach-Object { ConvertTo-Arg $_ }) -join ' ') `
            -WorkingDirectory $here -NoNewWindow -PassThru -RedirectStandardOutput $outLog -RedirectStandardError $errLog
        $null = $p.Handle   # keep the handle so ExitCode is readable after exit
        if ($killJob -ne [IntPtr]::Zero) { [void][AmqlKillJob]::AssignProcessToJobObject($killJob, $p.Handle) }
        $running += [pscustomobject]@{ Process = $p; Src = $src; Obj = $obj; Dep = $dep; TmpObj = $tmpObj; TmpDep = $tmpDep; Key = $keyFile; Out = $outLog; Err = $errLog; Start = Get-Date; StartUtc = $startUtc }
    }
    if ($failed.Count -gt 0 -and $running.Count -eq 0) { break }
    $done = @($running | Where-Object { $_.Process.HasExited })
    if ($done.Count -eq 0) { Start-Sleep -Milliseconds 250; continue }
    foreach ($j in $done) { Complete-Job $j }
    $running = @($running | Where-Object { -not $_.Process.HasExited })
}
} finally {
    foreach ($j in @($running | Where-Object { -not $_.Process.HasExited })) {
        & taskkill.exe /T /F /PID $j.Process.Id 2>&1 | Out-Null
        Remove-Item $j.TmpObj, $j.TmpDep -ErrorAction SilentlyContinue
    }
}
if ($failed.Count -gt 0) {
    Write-Host "$tag compile FAILED: $($failed -join ' ')"
    exit 1
}
if ($todo.Count -gt 0) { Write-Host "$tag compiled $($todo.Count) files in $([math]::Round($sw.Elapsed.TotalSeconds))s" }

# -- link -----------------------------------------------------------------
$objs = @($srcList | ForEach-Object { Join-Path $ObjDir ([System.IO.Path]::GetFileNameWithoutExtension($_) + $ObjExt) })
# An object compiled while its inputs changed has no key: link, but not as up to date.
$keyFiles = @($srcList | ForEach-Object { Join-Path $ObjDir ([System.IO.Path]::GetFileNameWithoutExtension($_) + '.key') })
$unkeyed = @($keyFiles | Where-Object { -not (Test-Path $_) }).Count -gt 0
$linkKeyText = "$toolId`nlink:$($lArgs -join ' ')`nlibs:$($libList -join ' ')`nout:$Output`n" +
    ((0..($srcList.Count - 1) | ForEach-Object { "$($srcList[$_]) " + $(if (Test-Path $keyFiles[$_]) { (Get-Content -Raw $keyFiles[$_]).Trim() }) }) -join "`n")
$linkKeyFile = Join-Path $ObjDir 'link.key'
$outStamp = if (Test-Path $Output) { $i = Get-Item $Output; "$($i.Length) $($i.LastWriteTimeUtc.Ticks)" } else { '' }
$linkKey = Get-TextHash $linkKeyText
if ($outStamp -and (Test-Path $linkKeyFile) -and ((Get-Content -Raw $linkKeyFile).Trim() -eq "$linkKey $outStamp")) {
    Write-Host "$tag $([System.IO.Path]::GetFileName($Output)) up to date"
    exit 0
}
Remove-Item $linkKeyFile -ErrorAction SilentlyContinue
$argv = @($lArgs) + @('-o', $Output) + $objs + @($libList)
$linkLine = ($argv | ForEach-Object { ConvertTo-Arg $_ }) -join ' '
$lsw = [System.Diagnostics.Stopwatch]::StartNew()
$ErrorActionPreference = 'Continue'
& $Compiler @argv
if ($LASTEXITCODE -ne 0) { Write-Host "$tag link FAILED: $Compiler $linkLine"; exit 1 }
$i = Get-Item $Output
if (-not $unkeyed) { Set-Content -NoNewline -Encoding ascii $linkKeyFile "$linkKey $($i.Length) $($i.LastWriteTimeUtc.Ticks)" }
Write-Host "$tag linked $([System.IO.Path]::GetFileName($Output)) ($([math]::Round($lsw.Elapsed.TotalSeconds))s)"
exit 0
