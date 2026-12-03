param(
  [ValidateSet('status','queue','resume','tests','compare','figures')][string]$Action='status',
  [string]$Python='python'
)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
switch ($Action) {
  'status' {
    $statusFile=Join-Path $PSScriptRoot 'runs\paired_100k\queue_status.json'
    if (Test-Path -LiteralPath $statusFile) { Get-Content -LiteralPath $statusFile -Encoding utf8 }
    else { Get-Content -LiteralPath (Join-Path $PSScriptRoot 'results\study_summary.json') -Encoding utf8 }
  }
  'queue' { & $Python -u -X utf8 run_queue.py }
  'resume' { & $Python -u -X utf8 run_queue.py --resume }
  'tests' {
    & $Python -X utf8 -m unittest test_science test_early_stopping test_checkpoint_io -v
    if ($LASTEXITCODE -ne 0) { throw 'Validation failed' }
  }
  'compare' { & $Python -X utf8 compare.py }
  'figures' { & $Python -X utf8 publish_results.py --figures-only }
}
if ($LASTEXITCODE -ne 0) { throw "Command failed: $LASTEXITCODE" }
