# Launch DubSync AI Persistent IndicF5 Voice Worker (Loopback 127.0.0.1:5055)
# Runs strictly inside the isolated voice environment (no Flask .venv conflict).
param(
    [int]$Port = 5055,
    [switch]$SkipSha256
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$VoicePython = "C:\Users\User\dubsync_voice\venv\Scripts\python.exe"
$WorkerScript = Join-Path $ProjectRoot "voice_engine\phase2h\worker_server.py"

if (-not (Test-Path $VoicePython)) {
    throw "Isolated voice environment not found at: $VoicePython"
}
if (-not (Test-Path $WorkerScript)) {
    throw "Worker script not found at: $WorkerScript"
}

$env:PYTHONIOENCODING = "utf-8"
$env:HF_HOME = "C:\Users\User\dubsync_voice\hf_cache"
$env:HF_HUB_OFFLINE = "1"
$env:TORCH_COMPILE_DISABLE = "1"

$ArgsList = @($WorkerScript, "--host", "127.0.0.1", "--port", "$Port")
if ($SkipSha256) {
    $ArgsList += "--no-sha256"
}

Write-Host "Starting DubSync AI Persistent IndicF5 Worker on http://127.0.0.1:$Port ..." -ForegroundColor Cyan
& $VoicePython @ArgsList
