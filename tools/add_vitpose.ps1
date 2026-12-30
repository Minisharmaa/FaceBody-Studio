# Adds the optional ViTPose body model: PyTorch and transformers into the app's own Python, then the
# ViTPose-Base model into models\vitpose. Needs internet (about 3 GB). Log: logs\add_vitpose_log.txt
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$env:PYTHONNOUSERSITE = "1"
$env:PYTHONPATH = ""
New-Item -ItemType Directory -Force -Path "$root\logs" | Out-Null
Start-Transcript -Path "$root\logs\add_vitpose_log.txt" -Append | Out-Null
$py = "$root\python\python.exe"
if (-not (Test-Path $py)) { Write-Host "Run 'Install FaceBody Studio' first." -ForegroundColor Red; Stop-Transcript | Out-Null; exit 1 }
# the versions FaceBody Studio 1.0 was tested with; the CUDA build also runs without a graphics card
& $py -m pip install "torch==2.6.0" "torchvision==0.21.0" --index-url https://download.pytorch.org/whl/cu124 --no-warn-script-location --disable-pip-version-check --no-cache-dir
if ($LASTEXITCODE -ne 0) { Write-Host "PyTorch could not be installed. See logs\add_vitpose_log.txt" -ForegroundColor Red; Stop-Transcript | Out-Null; exit 1 }
& $py -m pip install "transformers==5.21.0" --no-warn-script-location --disable-pip-version-check --no-cache-dir
if ($LASTEXITCODE -ne 0) { Write-Host "transformers could not be installed. See logs\add_vitpose_log.txt" -ForegroundColor Red; Stop-Transcript | Out-Null; exit 1 }
& $py -E -s -c "import sys; sys.path.insert(0, r'$root\src'); from facepose.body_models import ViTPose; ViTPose(); print('ViTPose ready')"
if ($LASTEXITCODE -ne 0) { Write-Host "The ViTPose model could not be downloaded. See logs\add_vitpose_log.txt" -ForegroundColor Red; Stop-Transcript | Out-Null; exit 1 }
Write-Host "ViTPose is ready. Restart FaceBody Studio and choose ViTPose-Base as the body model." -ForegroundColor Green
Stop-Transcript | Out-Null
