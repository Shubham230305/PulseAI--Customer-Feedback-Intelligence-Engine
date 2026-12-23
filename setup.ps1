# PulseAI — Windows PowerShell Setup Script
# Installs backend (ML/NLP + FastAPI) and frontend (Streamlit) dependencies.
# By default, uses separate virtual environments under backend\.venv and frontend\.venv.
# Pass -SharedVenv to install both into a single root .venv instead.

param(
    [switch]$SharedVenv,
    [switch]$DownloadModels,
    [switch]$SkipBackend,
    [switch]$SkipFrontend
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

function Ensure-EnvFile {
    param([string]$ExamplePath, [string]$TargetPath)
    if ((Test-Path $ExamplePath) -and -not (Test-Path $TargetPath)) {
        Copy-Item $ExamplePath $TargetPath
        Write-Host "Created $TargetPath from example." -ForegroundColor Gray
    }
}

if ($SharedVenv) {
    $venvPath = Join-Path $ProjectRoot ".venv"
    $py = Join-Path $venvPath "Scripts\python.exe"
    if (-not (Test-Path $py)) {
        Write-Host "Creating shared virtual environment at .venv ..." -ForegroundColor Cyan
        python -m venv $venvPath
    }
    if (-not $SkipBackend) {
        Write-Host "Installing backend dependencies (CPU PyTorch + ML/NLP + FastAPI)..." -ForegroundColor Green
        & $py -m pip install --upgrade pip
        & $py -m pip install torch --index-url https://download.pytorch.org/whl/cpu
        & $py -m pip install --prefer-binary -r (Join-Path $ProjectRoot "backend\requirements.txt")
        Ensure-EnvFile (Join-Path $ProjectRoot "backend\.env.example") (Join-Path $ProjectRoot "backend\.env")
    }
    if (-not $SkipFrontend) {
        Write-Host "Installing frontend dependencies (Streamlit + Plotly)..." -ForegroundColor Green
        & $py -m pip install --prefer-binary -r (Join-Path $ProjectRoot "frontend\requirements.txt")
        Ensure-EnvFile (Join-Path $ProjectRoot "frontend\.env.example") (Join-Path $ProjectRoot "frontend\.env")
    }
    if ($DownloadModels -and -not $SkipBackend) {
        Write-Host "Pre-downloading pretrained Hugging Face & NLTK models..." -ForegroundColor Green
        & $py (Join-Path $ProjectRoot "backend\scripts\download_models.py")
    }
} else {
    if (-not $SkipBackend) {
        $beVenv = Join-Path $ProjectRoot "backend\.venv"
        $bePy = Join-Path $beVenv "Scripts\python.exe"
        if (-not (Test-Path $bePy)) {
            Write-Host "Creating backend virtual environment at backend\.venv ..." -ForegroundColor Cyan
            python -m venv $beVenv
        }
        Write-Host "Installing backend dependencies (CPU PyTorch + ML/NLP + FastAPI)..." -ForegroundColor Green
        & $bePy -m pip install --upgrade pip
        & $bePy -m pip install torch --index-url https://download.pytorch.org/whl/cpu
        & $bePy -m pip install --prefer-binary -r (Join-Path $ProjectRoot "backend\requirements.txt")
        Ensure-EnvFile (Join-Path $ProjectRoot "backend\.env.example") (Join-Path $ProjectRoot "backend\.env")
        if ($DownloadModels) {
            Write-Host "Pre-downloading pretrained Hugging Face & NLTK models..." -ForegroundColor Green
            & $bePy (Join-Path $ProjectRoot "backend\scripts\download_models.py")
        }
    }

    if (-not $SkipFrontend) {
        $feVenv = Join-Path $ProjectRoot "frontend\.venv"
        $fePy = Join-Path $feVenv "Scripts\python.exe"
        if (-not (Test-Path $fePy)) {
            Write-Host "Creating frontend virtual environment at frontend\.venv ..." -ForegroundColor Cyan
            python -m venv $feVenv
        }
        Write-Host "Installing frontend dependencies (Streamlit + Plotly)..." -ForegroundColor Green
        & $fePy -m pip install --upgrade pip
        & $fePy -m pip install --prefer-binary -r (Join-Path $ProjectRoot "frontend\requirements.txt")
        Ensure-EnvFile (Join-Path $ProjectRoot "frontend\.env.example") (Join-Path $ProjectRoot "frontend\.env")
    }
}

Write-Host "`nSetup complete! Launch both apps with: .\run.ps1" -ForegroundColor Cyan
