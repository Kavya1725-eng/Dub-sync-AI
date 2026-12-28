# Launch DubSync AI Flask Web Application
# Keeps DUBSYNC_INDICF5_ENABLED=false by default unless -EnableIndicF5 is passed.
param(
    [int]$Port = 5000,
    [switch]$EnableIndicF5,
    [string]$IndicF5WorkerUrl = "http://127.0.0.1:5055",
    [string]$IndicF5Profile = "balanced"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$WebPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$AppScript = Join-Path $ProjectRoot "app.py"

if (-not (Test-Path $WebPython)) {
    throw "Project Flask venv not found at: $WebPython"
}

Set-Location $ProjectRoot
$env:PORT = "$Port"
$env:PYTHONIOENCODING = "utf-8"

if ($EnableIndicF5) {
    $env:DUBSYNC_INDICF5_ENABLED = "true"
    $env:INDICF5_WORKER_URL = $IndicF5WorkerUrl
    $env:INDICF5_QUALITY_PROFILE = $IndicF5Profile
    Write-Host "IndicF5 persistent worker ENABLED (profile=$IndicF5Profile, url=$IndicF5WorkerUrl)" -ForegroundColor Green
} else {
    $env:DUBSYNC_INDICF5_ENABLED = "false"
    Write-Host "IndicF5 persistent worker DISABLED by flag (using existing default TTS engine)." -ForegroundColor Yellow
}

Write-Host "Starting DubSync AI Flask Web App on http://127.0.0.1:$Port ..." -ForegroundColor Cyan
& $WebPython $AppScript
