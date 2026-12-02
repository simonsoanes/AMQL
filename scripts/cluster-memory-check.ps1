<#
  Does a coordinator's host memory grow over cluster form/end cycles? (docs/tensor-parallel.md, "Loose ends")
    scripts/cluster-memory-check.ps1 [-Cycles 30] [-Model <container>] [-Out dir] [-Exe amql-server.exe]
  A (coordinator, model x over B) and B (a node) as two amql-server processes on ports 7310/7320/7321.
  Phase "restart": kill and restart B $Cycles times. Phase "redistribute": DELETE and PUT x's distribution $Cycles times.
  A writes its memory figures every 2 s (AMQL_TEST_MEMORY_LOG_SECONDS, a test hook); after each cycle the last
  line goes to <Out>/curve.txt. Refuses to run while Icarus is running.
#>
param([int]$Cycles = 30, [string]$Exe = ".\bin\win-x64\Release\amql-server.exe",
      [string]$Model = "D:\Dev\AMQL\containers\qwen3.5-0.8b", [string]$Out = ".\cluster-memory")
$Exe = (Resolve-Path $Exe).Path
New-Item -ItemType Directory -Force $Out | Out-Null
$Out = (Resolve-Path $Out).Path
if (Get-Process -Name "*icarus*" -ErrorAction SilentlyContinue) { Write-Error "Icarus is running"; exit 2 }
New-Item -ItemType Directory -Force $Out | Out-Null
$key = "leak-test-key"
$aPort = 7310; $bPort = 7320; $nodePort = 7321
$config = Join-Path $Out "a.json"
@{ models = @(@{ id = "x"; path = $Model; cluster = @{ nodes = @("127.0.0.1:$nodePort"); capacity = "1GiB"; context = 2048 } }) } | ConvertTo-Json -Depth 6 | Set-Content $config

function Start-Server([string]$name, [string[]]$arguments, [hashtable]$envs) {
    # Through cmd so both streams go to the log (the memory lines are on stderr); killing cmd's tree ends the server.
    $log = Join-Path $Out "$name.log"
    $env:AMQL_CLUSTER_KEY = $key
    foreach ($k in $envs.Keys) { Set-Item "env:$k" $envs[$k] }
    $line = "`"$Exe`" " + (($arguments | ForEach-Object { "`"$_`"" }) -join " ") + " >> `"$log`" 2>&1"
    $p = Start-Process cmd.exe -ArgumentList "/s /c `"$line`"" -PassThru -WindowStyle Hidden
    foreach ($k in $envs.Keys) { Remove-Item "env:$k" }
    try { $p.PriorityClass = 'BelowNormal' } catch {}
    Start-Sleep -Milliseconds 500
    Get-CimInstance Win32_Process -Filter "ParentProcessId=$($p.Id)" | ForEach-Object { try { (Get-Process -Id $_.ProcessId).PriorityClass = 'BelowNormal' } catch {} }
    return $p
}
function Wait-Http([int]$port) { for ($i = 0; $i -lt 600; $i++) { try { Invoke-RestMethod "http://127.0.0.1:$port/health" -TimeoutSec 2 | Out-Null; return } catch { Start-Sleep -Milliseconds 200 } }; throw "no health on $port" }
function State() { try { (Invoke-RestMethod "http://127.0.0.1:$aPort/v1/models/x" -TimeoutSec 5).state } catch { "?" } }
function Wait-State([string]$want) { for ($i = 0; $i -lt 1200; $i++) { if ((State) -eq $want) { return } ; Start-Sleep -Milliseconds 100 }; throw "x never $want" }
function Chat() {
    $body = @{ model = "x"; max_tokens = 8; temperature = 0; messages = @(@{ role = "user"; content = "What is two plus two?" }) } | ConvertTo-Json -Depth 5
    Invoke-RestMethod "http://127.0.0.1:$aPort/v1/chat/completions" -Method Post -Body $body -ContentType "application/json" -TimeoutSec 120 | Out-Null
}
function Mem([string]$phase, [int]$cycle) {
    Start-Sleep -Seconds 5
    $line = Get-Content (Join-Path $Out "A.log") | Where-Object { $_ -like "test-memory:*" } | Select-Object -Last 1
    "$phase $cycle $line" | Tee-Object -FilePath (Join-Path $Out "curve.txt") -Append
}

Remove-Item (Join-Path $Out "*.log"), (Join-Path $Out "curve.txt") -ErrorAction SilentlyContinue
$b = Start-Server "B" @("--urls", "http://127.0.0.1:$bPort", "--no-warm", "--cluster-name", "B", "--cluster-listen", "127.0.0.1:$nodePort") @{}
Wait-Http $bPort
$a = Start-Server "A" @("--urls", "http://127.0.0.1:$aPort", "--no-warm", "--cluster-name", "A", "--config", $config) @{ AMQL_TEST_MEMORY_LOG_SECONDS = "2" }
try {
    Wait-Http $aPort
    Wait-State "loaded"; Chat; Mem "start" 0
    for ($c = 1; $c -le $Cycles; $c++) {
        $b.Kill($true); $b.WaitForExit(30000) | Out-Null
        Wait-State "waiting"
        $b = Start-Server "B" @("--urls", "http://127.0.0.1:$bPort", "--no-warm", "--cluster-name", "B", "--cluster-listen", "127.0.0.1:$nodePort") @{}
        Wait-State "loaded"; Chat; Mem "restart" $c
    }
    $dist = @{ nodes = @("127.0.0.1:$nodePort"); capacity = "1GiB"; context = 2048; load = $true } | ConvertTo-Json
    for ($c = 1; $c -le $Cycles; $c++) {
        Invoke-RestMethod "http://127.0.0.1:$aPort/v1/models/x/cluster" -Method Delete -TimeoutSec 120 | Out-Null
        Invoke-RestMethod "http://127.0.0.1:$aPort/v1/models/x/cluster" -Method Put -Body $dist -ContentType "application/json" -TimeoutSec 300 | Out-Null
        Wait-State "loaded"; Chat; Mem "redistribute" $c
    }
}
finally {
    foreach ($p in @($a, $b)) { try { if (-not $p.HasExited) { $p.Kill($true); $p.WaitForExit(30000) | Out-Null } } catch {} }
}
