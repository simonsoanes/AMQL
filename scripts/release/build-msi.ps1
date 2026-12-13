<#
.SYNOPSIS
  Builds the Windows installer: dist/amql-<version>-win-x64.msi.

.DESCRIPTION
  One MSI that installs AMQL Studio, amql-server, amql-cli and amql-manager to
  Program Files\AMQL, self-contained so the machine needs no .NET install, with a Start
  menu entry for Studio and the folder on the system PATH. The NVIDIA libraries
  amql_cuda.dll links against (cuBLAS, cuBLASLt, cuSOLVER, cuSPARSE: NVIDIA lists them as
  redistributable in the CUDA EULA) are an optional feature, on by default.

  Steps: package.ps1 -KeepStage publishes the win-x64 stage (and its ZIP), the CUDA DLLs
  are copied from -CudaBin, LICENSE becomes RTF for the licence page, and
  installer/windows/Amql.Installer.wixproj is built with the WiX SDK from NuGet.

.EXAMPLE
  scripts/release/build-msi.ps1 -Version 0.1.0
  scripts/release/build-msi.ps1 -Version 0.1.0-dev.20261213 -SkipPublish
#>
param(
    [Parameter(Mandatory)] [string] $Version,
    # The CUDA 13 toolkit's DLL folder (the toolkit amql_cuda.dll was built against).
    [string] $CudaBin,
    [string] $Out = 'dist',
    # Reuse <Out>/stage-win-x64/amql from an earlier run instead of publishing again.
    [switch] $SkipPublish
)
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '../..')
if ($Version -notmatch '^(\d+\.\d+\.\d+)(-[0-9A-Za-z.]+)?$') { throw "version '$Version' is not major.minor.patch[-label]" }
$msiVersion = $Matches[1]   # MSI versions are numeric; the label stays in the file name

# The four DLLs amql_cuda.dll needs, read from its import tables and theirs:
# amql_cuda -> cublas, cublasLt, cusolver; cusolver -> cusparse. The CUDA runtime is static.
$cudaDlls = 'cublas64_13.dll', 'cublasLt64_13.dll', 'cusolver64_12.dll', 'cusparse64_12.dll'
if (-not $CudaBin) {
    $roots = @($env:CUDA_PATH, 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3') | Where-Object { $_ }
    $found = foreach ($r in $roots) { foreach ($sub in 'bin\x64', 'bin') {
        $d = Join-Path $r $sub; if (Test-Path (Join-Path $d $cudaDlls[0])) { $d } } }
    $CudaBin = @($found)[0]
    if (-not $CudaBin) { throw "no CUDA 13 toolkit found: pass -CudaBin <folder holding $($cudaDlls -join ', ')>" }
}

$stage = Join-Path $Out 'stage-win-x64/amql'
if (-not $SkipPublish) {
    & (Join-Path $PSScriptRoot 'package.ps1') -Version $Version -Runtimes win-x64 -Out $Out -KeepStage
}
if (-not (Test-Path (Join-Path $stage 'amql-gui.exe'))) { throw "$stage has no publish: run without -SkipPublish" }
if (-not (Test-Path (Join-Path $stage 'amql_cuda.dll'))) { Write-Warning "amql_cuda.dll is not in the stage: the installer has no NVIDIA support (native/amql_cuda/build-cuda.cmd)" }

$work = Join-Path $Out 'msi-work'
if (Test-Path $work) { Remove-Item -Recurse -Force $work }
$cudaDir = New-Item -ItemType Directory -Force (Join-Path $work 'cuda')
foreach ($dll in $cudaDlls) {
    $src = Join-Path $CudaBin $dll
    if (-not (Test-Path $src)) { throw "$dll is not in $CudaBin" }
    Copy-Item $src $cudaDir
}
Write-Host "[msi] CUDA libraries from $CudaBin"

# LICENSE as RTF: escape the three RTF specials, one paragraph mark per line.
$rtf = Join-Path $work 'LICENSE.rtf'
$body = (Get-Content LICENSE | ForEach-Object { $_ -replace '\\', '\\' -replace '\{', '\{' -replace '\}', '\}' }) -join "\par`r`n"
Set-Content -Path $rtf -Encoding ascii -Value "{\rtf1\ansi\deff0{\fonttbl{\f0 Segoe UI;}}\fs18`r`n$body\par`r`n}"

$full = { param($p) (Resolve-Path $p).Path }
$bin = Join-Path $work 'out'
dotnet build installer/windows/Amql.Installer.wixproj -c Release -nologo -v minimal `
    "-p:AmqlStage=$(& $full $stage)" "-p:CudaDir=$($cudaDir.FullName)" `
    "-p:LicenseRtf=$(& $full $rtf)" "-p:ProductVersion=$msiVersion" "-p:OutputPath=$((New-Item -ItemType Directory -Force $bin).FullName)\"
if ($LASTEXITCODE -ne 0) { throw 'the WiX build failed' }

$msi = Join-Path $Out "amql-$Version-win-x64.msi"
Move-Item -Force (Join-Path $bin 'amql.msi') $msi
Remove-Item -Recurse -Force $work
$hash = (Get-FileHash $msi -Algorithm SHA256).Hash.ToLowerInvariant()
Write-Host ("[msi] {0} ({1:N0} MB) sha256 {2}" -f $msi, ((Get-Item $msi).Length / 1MB), $hash)

# package.ps1 wrote SHA256SUMS before this MSI existed (listing an earlier one, if any): its line now.
$sums = Join-Path $Out 'SHA256SUMS'
$name = Split-Path $msi -Leaf
$lines = @(if (Test-Path $sums) { Get-Content $sums | Where-Object { $_ -and -not $_.EndsWith("  $name") } }) + "$hash  $name"
Set-Content -Path $sums -Value $lines -Encoding ascii
