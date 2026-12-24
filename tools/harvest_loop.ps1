# ARCANA web harvester — Windows runner (light scraping is fine locally; no GPU needed).
# Usage (from the repo root):
#   powershell -ExecutionPolicy Bypass -File tools\harvest_loop.ps1                 # loop every hour
#   powershell -ExecutionPolicy Bypass -File tools\harvest_loop.ps1 -Once -MaxPages 20
param(
  [int]$Interval = 3600,
  [int]$Topics = 3,
  [int]$MaxPages = 20,
  [int]$Iterations = 0,
  [switch]$Once,
  [string]$HarvestDir = "data/harvest",
  [string]$Upload = "rclone"
)
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$env:PYTHONPATH = "$repo\src"
if (-not $env:ARCANA_CORPUS_CATALOG) { $env:ARCANA_CORPUS_CATALOG = "data/inventory/catalog.jsonl" }
New-Item -ItemType Directory -Force $HarvestDir | Out-Null
$log = Join-Path $HarvestDir "runner.log"
if ($Once) {
  python -m arcana.harvest run --dir $HarvestDir --topics $Topics --max-pages $MaxPages --upload $Upload *>> $log
} else {
  python -m arcana.harvest loop --dir $HarvestDir --interval $Interval --topics $Topics --max-pages $MaxPages `
    --iterations $Iterations --upload $Upload *>> $log
}
python -m arcana.harvest status --dir $HarvestDir
