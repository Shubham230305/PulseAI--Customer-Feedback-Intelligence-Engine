# PulseAI — Windows PowerShell Launcher
# Launches the independent FastAPI backend (backend/) and Streamlit frontend (frontend/).
# Supports either per-app virtual environments (backend\.venv, frontend\.venv) or a shared root .venv.

param(
    [switch]$BackendOnly,
    [switch]$FrontendOnly
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$BackendDir = Join-Path $ProjectRoot "backend"
$FrontendDir = Join-Path $ProjectRoot "frontend"

function Resolve-Python {
    param([string]$AppDir)
    $localPy = Join-Path $AppDir ".venv\Scripts\python.exe"
    if (Test-Path $localPy) { return $localPy }
    $sharedPy = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
    if (Test-Path $sharedPy) { return $sharedPy }
    return $null
}

$BackendPython = Resolve-Python $BackendDir
$FrontendPython = Resolve-Python $FrontendDir

if (-not $FrontendOnly -and -not $BackendPython) {
    Write-Host "Backend Python environment not found. Run .\setup.ps1 first." -ForegroundColor Yellow
    exit 1
}
if (-not $BackendOnly -and -not $FrontendPython) {
    Write-Host "Frontend Python environment not found. Run .\setup.ps1 first." -ForegroundColor Yellow
    exit 1
}

$backendProc = $null

if (-not $FrontendOnly) {
    Write-Host "Starting PulseAI Backend at http://127.0.0.1:8000 (Swagger: /docs)..." -ForegroundColor Green
    if ($BackendOnly) {
        Set-Location $BackendDir
        & $BackendPython -m uvicorn main:app --host 127.0.0.1 --port 8000
        exit 0
    }
    $backendProc = Start-Process -FilePath $BackendPython `
        -ArgumentList "-m uvicorn main:app --host 127.0.0.1 --port 8000" `
        -WorkingDirectory $BackendDir `
        -PassThru
    Start-Sleep -Seconds 2
}

if (-not $BackendOnly) {
    Write-Host "Starting PulseAI Frontend at http://127.0.0.1:8501 ..." -ForegroundColor Green
    Set-Location $FrontendDir
    try {
        & $FrontendPython -m streamlit run app.py --server.port 8501 --server.headless true
    } finally {
        if ($backendProc -and -not $backendProc.HasExited) {
            Write-Host "Stopping backend process ($($backendProc.Id))..." -ForegroundColor Yellow
            Stop-Process -Id $backendProc.Id -Force -ErrorAction SilentlyContinue
        }
        Set-Location $ProjectRoot
    }
}
