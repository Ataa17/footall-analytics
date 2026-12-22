<#
    run_app.ps1 - start the Footall Analytics web app.

        powershell -ExecutionPolicy Bypass -File .\run_app.ps1

    Opens on http://localhost:8501. Needs setup.ps1 to have run once.
#>
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { Write-Host "No .venv found. Run setup.ps1 first." -ForegroundColor Red; exit 1 }

# FFmpeg (NVENC) must be on PATH for the render stage. winget puts it on the
# user PATH, but a shell opened before the install will not see it yet.
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    $ff = Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages" -Recurse -Filter ffmpeg.exe -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($ff) { $env:Path = "$($ff.DirectoryName);$env:Path" }
    else { Write-Host "FFmpeg not found. Install it: winget install Gyan.FFmpeg" -ForegroundColor Red; exit 1 }
}

& $py -m streamlit run app.py --server.port 8501 @args
