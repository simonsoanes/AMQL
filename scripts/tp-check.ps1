<#
  Tensor parallelism on one machine: greedy generation on the single engine against
  clusters of local workers (--tp-local), and decode speed with the exchange cost.
    scripts/tp-check.ps1 -Containers D:\Dev\AMQL\containers\qwen3.5-0.8b [-Out dir] [-Exe path]
  Each shape is "devices|capacities" for --tp-local and --tp-capacity (GB, - for the default).
  Refuses to run while Icarus is running (the GPU is someone else's then).
#>
param(
    [string[]]$Containers = @("D:\Dev\AMQL\containers\qwen3.5-0.8b", "D:\Dev\AMQL\containers\qwen3.5-4b"),
    [string[]]$Shapes = @("0|", "0,0|", "0,0|-,2,1"),
    [string]$Prompt = "Explain in two sentences why the sky is blue.",
    [int]$Steps = 60,
    [string]$Out = ".",
    [string]$Exe = ".\bin\win-x64\Release\amql-cli.exe",
    [int]$Pause = 20,
    [switch]$NoBench,
    [string[]]$Extra = @(),     # more for every cluster run, e.g. --tp-divide none
    [switch]$NoLocal
)
if (Get-Process -Name "*icarus*" -ErrorAction SilentlyContinue) { Write-Error "Icarus is running: no GPU runs"; exit 2 }
[System.Diagnostics.Process]::GetCurrentProcess().PriorityClass = 'BelowNormal'
New-Item -ItemType Directory -Force $Out | Out-Null

function Steps([string]$file) {
    Get-Content $file | Where-Object { $_ -match '^\d+  \(' } | ForEach-Object {
        $m = [regex]::Match($_, '^(\d+) .*?\)\s+(\d+) (-?[\d.]+)\(')
        [pscustomobject]@{ Token = [int]$m.Groups[1].Value; Logit = [double]$m.Groups[3].Value }
    }
}

foreach ($c in $Containers) {
    $name = Split-Path $c -Leaf
    $ref = Join-Path $Out "$name-local.txt"
    if (-not $NoLocal -or -not (Test-Path $ref)) {
        & $Exe generate $c --chat --prompt $Prompt --steps $Steps --logits 3 *> $ref
        Start-Sleep $Pause
    }
    $local = @(Steps $ref)
    $i = 0
    foreach ($shape in $Shapes) {
        $i++
        $devices, $caps = $shape -split '\|'
        $tpArgs = @("--tp-local", $devices) + $Extra
        if ($caps) { $tpArgs += @("--tp-capacity", $caps) }
        $file = Join-Path $Out "$name-tp$i.txt"
        & $Exe generate $c --chat --prompt $Prompt --steps $Steps --logits 3 @tpArgs *> $file
        Start-Sleep $Pause
        $run = @(Steps $file)
        $same = 0; $worst = 0.0
        for ($k = 0; $k -lt [Math]::Min($local.Count, $run.Count); $k++) {
            if ($local[$k].Token -ne $run[$k].Token) { break }
            $same++
            $worst = [Math]::Max($worst, [Math]::Abs($local[$k].Logit - $run[$k].Logit))
        }
        "{0} --tp-local {1} {2}: {3} of {4} greedy tokens equal, top logit within {5:G3}; {6}" -f $name, $devices,
            $(if ($caps) { "--tp-capacity $caps" } else { "" }), $same, $local.Count, $worst,
            ((Select-String -Path $file -Pattern '^tp: \d+ nodes formed|^tp: [\d,]+ operator' | ForEach-Object { $_.Line }) -join ' / ')
        if (-not $NoBench) {
            $bench = Join-Path $Out "$name-tp$i-bench.txt"
            & $Exe bench $c --prompt-tokens 64 --steps 128 --repeat 3 @tpArgs *> $bench
            Start-Sleep $Pause
            (Select-String -Path $bench -Pattern '^best:|^tp: [\d,]+ operator' | ForEach-Object { "  " + $_.Line }) -join "`n"
        }
    }
}
