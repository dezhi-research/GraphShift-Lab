param(
    [ValidateSet('overview', 'compatibility', 'methodology', 'shift', 'adaptation', 'temporal', 'neural')]
    [string]$Lab = 'neural',
    [int]$Port = 8501,
    [switch]$NoBrowser
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    throw "GraphShift-Lab virtual environment not found at $python. Install dependencies first."
}

$base = "http://127.0.0.1:$Port"
$url = "$base/?lab=$Lab"
$health = "$base/_stcore/health"

function Test-LabHealth {
    try {
        $response = Invoke-WebRequest -Uri $health -UseBasicParsing -TimeoutSec 2
        return $response.StatusCode -eq 200
    }
    catch {
        return $false
    }
}

if (-not (Test-LabHealth)) {
    $arguments = @(
        '-m', 'streamlit', 'run', 'app.py',
        '--server.headless', 'true',
        '--server.address', '127.0.0.1',
        '--server.port', "$Port",
        '--server.fileWatcherType', 'none',
        '--browser.gatherUsageStats', 'false'
    )
    Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $root -WindowStyle Hidden | Out-Null
}

for ($attempt = 0; $attempt -lt 120; $attempt++) {
    if (Test-LabHealth) {
        Write-Host "GraphShift-Lab is ready: $url"
        if (-not $NoBrowser) {
            Start-Process $url
        }
        exit 0
    }
    Start-Sleep -Milliseconds 500
}

throw "GraphShift-Lab server did not become healthy at $health"
