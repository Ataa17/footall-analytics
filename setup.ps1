<#
    setup.ps1 - Windows install and GPU check for footall-analytics.

    Creates a virtual environment, installs PyTorch with CUDA plus the other
    dependencies, verifies that CUDA is visible to PyTorch, checks that FFmpeg
    and NVENC work, and pins the working versions into requirements.txt.

    Run from the repo root:  powershell -ExecutionPolicy Bypass -File .\setup.ps1

    This script never falls back to the CPU silently: if CUDA is not available
    to PyTorch it stops with a non-zero exit code and explains why.
#>

$ErrorActionPreference = "Stop"

# --- Config ---------------------------------------------------------------
$VenvDir     = ".venv"
# CUDA 12.1 wheels work on the RTX 2050 (Ampere, sm_86).
$TorchIndex  = "https://download.pytorch.org/whl/cu121"
$CoreDeps    = @(
    "ultralytics",
    "opencv-python",
    "numpy",
    "pandas",
    "pyarrow",
    "pyyaml",
    "scipy",
    "lap",
    "pillow",
    "streamlit",
    "streamlit-image-coordinates",
    "shapely",          # PnLCalib (automatic pitch pin)
    "lsq-ellipse",
    "matplotlib"
)
# Packages to pin into requirements.txt after a successful install.
$PinPackages = @(
    "torch", "torchvision",
    "ultralytics", "opencv-python", "numpy", "pandas",
    "pyarrow", "pyyaml", "scipy", "lap", "pillow", "streamlit", "streamlit-image-coordinates",
    "shapely", "lsq-ellipse", "matplotlib"
)

function Write-Step($msg) { Write-Host "`n=== $msg ===" -ForegroundColor Cyan }
function Fail($msg) { Write-Host "`nSETUP FAILED: $msg" -ForegroundColor Red; exit 1 }

# --- 1. Locate a CUDA-compatible Python -----------------------------------
# PyTorch CUDA wheels support Python 3.10-3.13 (not 3.14+ yet), so prefer a
# known-good version via the py launcher before falling back to 'python'.
Write-Step "Locating Python (3.10-3.13 for CUDA PyTorch)"
$py = $null
foreach ($cand in @("py -3.12", "py -3.11", "py -3.13", "py -3.10", "python")) {
    try {
        $parts = $cand.Split(" ")
        $ver = & $parts[0] $parts[1..($parts.Length-1)] --version 2>&1
        if ($LASTEXITCODE -eq 0) { $py = $cand; Write-Host "Using '$cand' -> $ver"; break }
    } catch { }
}
if (-not $py) { Fail "No Python interpreter found on PATH. Install Python 3.12 first." }
$pyParts = $py.Split(" ")

# --- 2. Create virtual environment ---------------------------------------
Write-Step "Creating virtual environment ($VenvDir)"
if (-not (Test-Path $VenvDir)) {
    & $pyParts[0] $pyParts[1..($pyParts.Length-1)] -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) { Fail "Could not create the virtual environment." }
} else {
    Write-Host "$VenvDir already exists - reusing it."
}

$VenvPy = Join-Path $VenvDir "Scripts\python.exe"
if (-not (Test-Path $VenvPy)) { Fail "Virtual environment python not found at $VenvPy." }

# --- 3. Upgrade pip -------------------------------------------------------
Write-Step "Upgrading pip"
& $VenvPy -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { Fail "pip upgrade failed." }

# --- 4. Install PyTorch with CUDA ----------------------------------------
Write-Step "Installing PyTorch with CUDA (index: $TorchIndex)"
& $VenvPy -m pip install torch torchvision --index-url $TorchIndex
if ($LASTEXITCODE -ne 0) { Fail "PyTorch (CUDA) install failed." }

# --- 5. Install the other dependencies -----------------------------------
Write-Step "Installing other dependencies"
& $VenvPy -m pip install @CoreDeps
if ($LASTEXITCODE -ne 0) { Fail "Dependency install failed." }

# --- 6. Verify CUDA is visible to PyTorch --------------------------------
Write-Step "Checking that PyTorch sees the GPU"
$cudaCheck = @"
import sys, torch
if not torch.cuda.is_available():
    print('CUDA_NOT_AVAILABLE')
    print('torch', torch.__version__)
    print('torch.version.cuda', torch.version.cuda)
    sys.exit(2)
print('CUDA_OK')
print('device', torch.cuda.get_device_name(0))
print('torch', torch.__version__, 'cuda', torch.version.cuda)
"@
& $VenvPy -c $cudaCheck
if ($LASTEXITCODE -ne 0) {
    Fail "PyTorch cannot see CUDA. Not falling back to the CPU. Check your NVIDIA driver and that the CUDA build of torch installed from $TorchIndex."
}

# --- 7. Check FFmpeg ------------------------------------------------------
Write-Step "Checking FFmpeg"
$ffmpeg = Get-Command ffmpeg -ErrorAction SilentlyContinue
if (-not $ffmpeg) {
    Fail "FFmpeg not found on PATH. Install it (e.g. 'winget install Gyan.FFmpeg') and reopen the shell."
}
Write-Host "FFmpeg: $($ffmpeg.Source)"
& ffmpeg -hide_banner -version | Select-Object -First 1

# --- 8. Check NVENC -------------------------------------------------------
Write-Step "Checking NVENC (h264_nvenc)"
$encoders = & ffmpeg -hide_banner -encoders 2>&1
if ($encoders -match "h264_nvenc") {
    Write-Host "h264_nvenc encoder is present. Running a tiny encode test..."
    $null = & ffmpeg -hide_banner -loglevel error -y -f lavfi -i testsrc=size=640x360:rate=25:duration=1 `
        -c:v h264_nvenc -f null - 2>&1
    if ($LASTEXITCODE -eq 0) {
        Write-Host "NVENC encode test PASSED." -ForegroundColor Green
    } else {
        Fail "h264_nvenc is listed but a test encode failed. Check your NVIDIA driver version."
    }
} else {
    Fail "h264_nvenc not available in this FFmpeg build. Install an FFmpeg build with NVENC support."
}

# --- 9. Pin working versions into requirements.txt -----------------------
Write-Step "Pinning working versions into requirements.txt"
$freeze = & $VenvPy -m pip freeze
$lines = @()
$lines += "# Pinned by setup.ps1 after a verified install."
$lines += "# PyTorch + torchvision come from the CUDA index below; install them with:"
$lines += "#   pip install torch torchvision --index-url $TorchIndex"
$lines += "--extra-index-url $TorchIndex"
foreach ($pkg in $PinPackages) {
    $match = $freeze | Where-Object { $_ -match "(?i)^$([regex]::Escape($pkg))==" }
    if ($match) { $lines += $match } else { Write-Host "  (warning: $pkg not found in pip freeze)" -ForegroundColor Yellow }
}
$lines | Set-Content -Path "requirements.txt" -Encoding utf8
Write-Host "Wrote requirements.txt:"
Get-Content requirements.txt | ForEach-Object { Write-Host "  $_" }

Write-Step "Setup complete"
Write-Host "Activate the environment with:  .\$VenvDir\Scripts\Activate.ps1" -ForegroundColor Green
