# Local Qwen4 experiment only. No server, fold or bake commands.
param(
    [string] $Model = 'containers/Qwen4-35B-A3B-nvfp4-gptq',
    [string] $Cli = 'bin/win-x64/Release/amql-cli.exe',
    [string] $Out = "obj/cognition-lora-$(Get-Date -Format yyyyMMdd-HHmmss)"
)
$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $Out) { throw 'Use a fresh experiment directory' }
node scripts/entail/cognition_lora.mjs $Out
if ($LASTEXITCODE) { throw 'Case generation failed' }
$helpers = foreach ($name in 'goal-stack','answer-lock','ledger') {
    $group = if ($name -eq 'ledger') { 'memory' } else { 'reasoning' }
    $path = "$Out/adapters/$name"
    & $Cli entail adapter "scripts/entail/$group/$name.entail.txt" --tokenizer $Model --out $path | Out-Host
    if ($LASTEXITCODE) { throw "Cannot compile $name" }
    $path
}
foreach ($mode in 'base','pilot','tuned') {
    $extra = @()
    if ($mode -ne 'base') {
        $steps = if ($mode -eq 'pilot') { 40 } else { 200 }
        $interval = if ($mode -eq 'pilot') { 10 } else { 20 }
        & $Cli --gpu --max-context 512 lora-train $Model --data "$Out/train.jsonl" --eval "$Out/dev.jsonl" --out "$Out/$mode" --device --weights stored --rank 8 --alpha 16 --lr 0.002 --steps $steps --batch 4 --grad-checks 0 --eval-every $interval --keep-best --no-decode
        if ($LASTEXITCODE) { throw "Training failed for $mode" }
        $extra = @('--patch',"$Out/$mode/patch.safetensors")
    }
    & $Cli --gpu --max-context 512 entail bench $Model --weights stored --no-think --cases "$Out/test.jsonl" --report "$Out/$mode.json" --max-tokens 64 --adapter ($helpers -join ',') @extra
    if ($LASTEXITCODE) { throw "Generation failed for $mode" }
}
node scripts/entail/score_cognition_lora.mjs "$Out/test.jsonl" "$Out/base.json" "$Out/pilot.json" "$Out/tuned.json"
if ($LASTEXITCODE) { throw 'Scoring failed' }
