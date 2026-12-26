# From the AMQL root. Use an amql-cli build containing entail self-train.
param(
    [string] $Model='containers/Qwen4-35B-A3B-nvfp4-gptq',
    [string] $Cli='bin/win-x64/Release/amql-cli.exe',
    [string] $Out="obj/ariadne-review-$(Get-Date -Format yyyyMMdd-HHmmss)",
    [switch] $DataOnly
)
$ErrorActionPreference='Stop'
$review=Get-ChildItem scripts/entail/self-improvement/*.entail.txt
$facts=Get-ChildItem scripts/entail/factual/*.entail.txt
if ($review.Count -ne 8 -or $facts.Count -ne 7) { throw 'Unexpected program inventory' }
$opts=@('--gpu','--max-context','1024','entail','self-train',$Model,
    '--program',($review.FullName -join ','),'--out',$Out,'--local','--device','--weights','stored',
    '--train-count','144','--dev-count','24','--test-count','60','--steps','160',
    '--eval-every','80','--lr','0.001','--batch','4','--seed','1234')
& $Cli @opts --data-only
if ($LASTEXITCODE) { throw 'Interface verification or data generation failed' }
node scripts/entail/review_dispatch.mjs $Out
if ($LASTEXITCODE) { throw 'A request failed validation' }
if ($DataOnly) { return }
& $Cli @opts
if ($LASTEXITCODE) { throw 'Self-training failed' }
node scripts/entail/review_dispatch.mjs $Out $Cli
if ($LASTEXITCODE) { throw 'Dispatch check failed' }
