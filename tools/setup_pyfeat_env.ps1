# Creates Py-Feat's own Python environment (pyfeat_env) in the FaceBody Studio folder. Log: logs\pyfeat_env_setup.txt
# Kept separate so Py-Feat's PyTorch never replaces the app's (used by ViTPose on the graphics card).

$root = Split-Path -Parent $PSScriptRoot
$env:PYTHONNOUSERSITE = "1"
Set-Location $root
$log = "$root\logs\pyfeat_env_setup.txt"
"Setup started $(Get-Date)" | Out-File $log -Encoding utf8
# the app's own Python when installed with the installer, otherwise the computer's Python 3.13
$base = "$root\python\python.exe"
if (-not (Test-Path "$root\pyfeat_env\Scripts\python.exe")) {
    if (Test-Path $base) { & $base -m venv pyfeat_env *>> $log } else { py -3.13 -m venv pyfeat_env *>> $log }
}
$py = "$root\pyfeat_env\Scripts\python.exe"
& $py -m pip install --upgrade pip *>> $log
# PyTorch for NVIDIA graphics cards (CUDA 12.6 build; works with drivers for CUDA 12.6 or newer)
& $py -m pip install "torch==2.14.1" torchvision --index-url https://download.pytorch.org/whl/cu126 *>> $log
& $py -m pip install "py-feat==2.1.5" *>> $log
& $py -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" *>> $log
"SETUP_DONE $(Get-Date)" | Out-File $log -Append -Encoding utf8
Write-Host "Py-Feat setup finished. Details: logs\pyfeat_env_setup.txt. Restart FaceBody Studio to use it."
