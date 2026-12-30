# FaceBody Studio installer. Started by "Install FaceBody Studio.bat" in the FaceBody Studio folder.
# Installs the libraries the app needs into the app's own Python (folder "python"), so nothing else on the
# computer is changed, then puts a FaceBody Studio icon on the desktop and in this folder.
# Everything it does is written to logs\install_log.txt.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
# keep the app's Python apart from any other Python on this computer: no per-user packages, no pip cache
$env:PYTHONNOUSERSITE = "1"
$env:PYTHONPATH = ""
New-Item -ItemType Directory -Force -Path "$root\logs" | Out-Null
$log = "$root\logs\install_log.txt"
Start-Transcript -Path $log -Append | Out-Null
function Fail($why) {
    Write-Host ""
    Write-Host "INSTALLATION DID NOT FINISH: $why" -ForegroundColor Red
    Write-Host "Details are in $log . Please send that file if you report the problem (see REPORTING_BUGS.pdf)."
    Stop-Transcript | Out-Null
    exit 1
}
try {
    Write-Host "Installing FaceBody Studio in $root"
    Write-Host ("Windows: " + [Environment]::OSVersion.VersionString + ", 64-bit: " + [Environment]::Is64BitOperatingSystem)
    if (-not [Environment]::Is64BitOperatingSystem) { Fail "FaceBody Studio needs 64-bit Windows." }
    if ($root.Length -gt 150) { Fail "The folder path is very long. Move the FaceBody Studio folder closer to the top (for example C:\FaceBody Studio) and run the installer again." }
    $py = "$root\python\python.exe"
    if (-not (Test-Path $py)) { Fail "The app's own Python (folder 'python') is missing. Unzip the whole download again." }
    & $py --version

    Write-Host "Step 1 of 4: preparing the installer of Python libraries (pip)"
    & $py -m ensurepip --upgrade
    if ($LASTEXITCODE -ne 0) { Fail "pip could not be prepared." }

    $wheels = "$root\wheels"
    if (Test-Path $wheels) {
        Write-Host "Step 2 of 4: installing the libraries from this download (offline version; no internet needed)"
        & $py -m pip install --no-index --find-links $wheels -r "$root\requirements-lock.txt" --no-warn-script-location --disable-pip-version-check --no-cache-dir
    } else {
        Write-Host "Step 2 of 4: downloading and installing the libraries (about 500 MB; this needs internet and can take 10-20 minutes)"
        & $py -m pip install -r "$root\requirements-lock.txt" --no-warn-script-location --disable-pip-version-check --no-cache-dir
    }
    if ($LASTEXITCODE -ne 0) { Fail "The libraries could not be installed. Check the internet connection (or use the offline download) and run the installer again." }

    Write-Host "Step 3 of 4: checking that everything is in place"
    & $py -E -s -c "import mediapipe, cv2, PySide6, numpy, pandas, scipy, matplotlib, sounddevice, imageio_ffmpeg; import sys; sys.path.insert(0, r'$root\src'); import facepose; print('FaceBody Studio', facepose.__version__, 'ready')"
    if ($LASTEXITCODE -ne 0) { Fail "A library did not load after installing." }

    Write-Host "Step 4 of 4: making the FaceBody Studio icon"
    $pyw = "$root\python\pythonw.exe"
    $icon = "$root\src\facepose\assets\facebody_studio.ico"
    $shell = New-Object -ComObject WScript.Shell
    $desktop = [Environment]::GetFolderPath("Desktop")
    foreach ($lnk in @("$desktop\FaceBody Studio.lnk", "$root\FaceBody Studio.lnk")) {
        $s = $shell.CreateShortcut($lnk)
        $s.TargetPath = $pyw
        $s.Arguments = "-E -s `"$root\run_demo.py`""    # -E -s: ignore other Pythons' settings and packages
        $s.WorkingDirectory = $root
        $s.IconLocation = $icon
        $s.Description = "FaceBody Studio"
        $s.Save()
        Write-Host "  icon: $lnk"
    }
    Write-Host ""
    Write-Host "FaceBody Studio is installed. Start it from the FaceBody Studio icon on your desktop." -ForegroundColor Green
    Write-Host "First steps: QUICK_START.pdf in this folder."
    Stop-Transcript | Out-Null
    exit 0
} catch {
    Fail $_.Exception.Message
}
