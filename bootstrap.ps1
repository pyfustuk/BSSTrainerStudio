# BSSTrainer Studio - Self-healing Windows bootstrapper
# Auto-detects/installs official Python 3.12 (ignores Windows Store stub),
# checks VC++ Runtime, creates local .venv, installs CUDA or CPU PyTorch + YOLO,
# logs everything to setup_log.txt, and launches trainer_app.py automatically.
param(
    [switch]$CheckOnly
)
$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$AppDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $AppDir
$LogPath = Join-Path $AppDir "setup_log.txt"
try { Start-Transcript -Path $LogPath -Append | Out-Null } catch {}

function Write-Step($msg, $col = "Cyan") {
    Write-Host "[BSS] $msg" -ForegroundColor $col
}

function Find-RealPython {
    $cands = @()
    $localPy312 = Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"
    $localPy311 = Join-Path $env:LOCALAPPDATA "Programs\Python\Python311\python.exe"
    $localPy313 = Join-Path $env:LOCALAPPDATA "Programs\Python\Python313\python.exe"
    $pfPy312 = "C:\Program Files\Python312\python.exe"
    $pfPy311 = "C:\Program Files\Python311\python.exe"
    foreach ($p in @($localPy312, $localPy313, $localPy311, $pfPy312, $pfPy311)) {
        if ($p -and (Test-Path -LiteralPath $p)) { $cands += $p }
    }
    try {
        $found = & where.exe python 2>$null
        if ($found) {
            foreach ($f in $found) {
                if ($f -and ($f -notmatch "WindowsApps") -and (Test-Path -LiteralPath $f)) {
                    $cands += $f.Trim()
                }
            }
        }
    } catch {}
    foreach ($exe in ($cands | Select-Object -Unique)) {
        try {
            $ver = & $exe -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')" 2>$null
            if ($LASTEXITCODE -eq 0 -and $ver -match "^3\.(10|11|12|13)$") {
                return $exe
            }
        } catch {}
    }
    return $null
}

function Download-VerifiedExe($url, $outPath, $publisherMatch) {
    Write-Step "Downloading: $url" "Yellow"
    Invoke-WebRequest -Uri $url -OutFile $outPath -UseBasicParsing -MaximumRedirection 5 -TimeoutSec 300
    if (-not (Test-Path -LiteralPath $outPath)) {
        throw "Download failed: $outPath missing"
    }
    $bytes = [System.IO.File]::ReadAllBytes($outPath)
    if ($bytes.Length -lt 1000000 -or $bytes[0] -ne 0x4D -or $bytes[1] -ne 0x5A) {
        Remove-Item -LiteralPath $outPath -Force -ErrorAction SilentlyContinue
        throw "Invalid executable downloaded from $url"
    }
    $sig = Get-AuthenticodeSignature -LiteralPath $outPath
    if ($sig.Status -ne "Valid" -or ($sig.SignerCertificate.Subject -notmatch $publisherMatch)) {
        Remove-Item -LiteralPath $outPath -Force -ErrorAction SilentlyContinue
        throw "Signature verification failed ($($sig.Status)) for $url"
    }
    Write-Step "Verified signature: $($sig.SignerCertificate.Subject)" "Green"
}

$exitCode = 0
try {
    Write-Step "=== BSSTrainer Studio Bootstrap (log: setup_log.txt) ===" "Green"
    Write-Step "Folder: $AppDir"

    $realPy = Find-RealPython
    $hasVc = Test-Path -LiteralPath (Join-Path $env:SystemRoot "System32\vcruntime140_1.dll")
    $hasGpu = $false
    try {
        $null = Get-Command nvidia-smi -ErrorAction Stop
        $nvOut = & nvidia-smi --query-gpu=name --format=csv,noheader 2>$null
        if ($LASTEXITCODE -eq 0 -and $nvOut) { $hasGpu = $true }
    } catch {}

    $driveLetter = (Split-Path -Qualifier $AppDir).TrimEnd(":")
    $freeGb = 0
    try { $freeGb = [math]::Round((Get-PSDrive -Name $driveLetter).Free / 1GB, 1) } catch {}

    Write-Step "Detected Python: $(if ($realPy) { $realPy } else { 'MISSING' })"
    Write-Step "Detected VC++ runtime: $hasVc | NVIDIA GPU: $hasGpu | Free on ${driveLetter}: ${freeGb} GB"

    if ($CheckOnly) {
        Write-Step "CheckOnly mode finished cleanly." "Green"
        exit 0
    }

    if ($freeGb -gt 0 -and $freeGb -lt 4.5 -and $hasGpu) {
        Write-Step "WARNING: Only ${freeGb} GB free on ${driveLetter}: (CUDA PyTorch needs ~3-4 GB). Will fall back to CPU if needed." "Yellow"
    }

    $TmpDir = Join-Path $AppDir "_tmp"
    $CacheDir = Join-Path $AppDir "_pip_cache"
    New-Item -ItemType Directory -Path $TmpDir, $CacheDir, (Join-Path $AppDir "weights") -Force | Out-Null
    $env:TMP = $TmpDir
    $env:TEMP = $TmpDir
    $env:PIP_CACHE_DIR = $CacheDir

    if (-not $realPy) {
        Write-Step "Python 3.12 not found - installing official Python 3.12.9 (no admin needed)..." "Yellow"
        $pyExe = Join-Path $TmpDir "python-3.12.9-amd64.exe"
        Download-VerifiedExe "https://www.python.org/ftp/python/3.12.9/python-3.12.9-amd64.exe" $pyExe "Python Software Foundation"
        $proc = Start-Process -FilePath $pyExe -ArgumentList "/quiet","InstallAllUsers=0","PrependPath=1","Include_test=0","Include_pip=1","Include_tcltk=1" -Wait -PassThru
        if ($proc.ExitCode -ne 0) {
            throw "Python installer exited with code $($proc.ExitCode)"
        }
        $realPy = Find-RealPython
        if (-not $realPy) {
            $fallback = Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"
            if (Test-Path -LiteralPath $fallback) { $realPy = $fallback }
        }
        if (-not $realPy) { throw "Python 3.12 installed but python.exe not found!" }
        Write-Step "Python ready: $realPy" "Green"
    }

    if (-not $hasVc) {
        Write-Step "VC++ runtime missing - installing Microsoft VC++ 2015-2022 Redistributable..." "Yellow"
        $vcExe = Join-Path $TmpDir "vc_redist.x64.exe"
        Download-VerifiedExe "https://aka.ms/vs/17/release/vc_redist.x64.exe" $vcExe "Microsoft"
        $proc = Start-Process -FilePath $vcExe -ArgumentList "/install","/quiet","/norestart" -Wait -PassThru
        if ($proc.ExitCode -ne 0 -and $proc.ExitCode -ne 3010) {
            Write-Step "VC++ installer returned $($proc.ExitCode) (may need admin or already newer)" "Yellow"
        }
    }

    $VenvDir = Join-Path $AppDir ".venv"
    $VenvPy = Join-Path $VenvDir "Scripts\python.exe"
    $VenvPyw = Join-Path $VenvDir "Scripts\pythonw.exe"
    if (-not (Test-Path -LiteralPath $VenvPy)) {
        Write-Step "Creating virtual environment (.venv)..." "Cyan"
        & $realPy -m venv $VenvDir
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $VenvPy)) {
            throw "Failed to create .venv with $realPy"
        }
    }

    Write-Step "Upgrading pip..." "Cyan"
    & $VenvPy -m pip install --upgrade pip --no-warn-script-location
    if ($LASTEXITCODE -ne 0) { Write-Step "pip upgrade warning (continuing)" "Yellow" }

    Write-Step "Installing GUI & CV packages..." "Cyan"
    & $VenvPy -m pip install customtkinter opencv-python pillow numpy pyyaml psutil onnx --no-warn-script-location
    if ($LASTEXITCODE -ne 0) { throw "Failed to install core packages (customtkinter/cv2/etc.)" }

    if ($hasGpu -and ($freeGb -eq 0 -or $freeGb -ge 4.0)) {
        Write-Step "NVIDIA GPU detected - installing PyTorch CUDA (cu126)..." "Cyan"
        & $VenvPy -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126 --no-warn-script-location
        if ($LASTEXITCODE -ne 0) {
            Write-Step "CUDA wheel failed - falling back to CPU PyTorch..." "Yellow"
            & $VenvPy -m pip install torch torchvision --no-warn-script-location
        }
    } else {
        Write-Step "Installing PyTorch (CPU)..." "Cyan"
        & $VenvPy -m pip install torch torchvision --no-warn-script-location
    }
    if ($LASTEXITCODE -ne 0) { throw "Failed to install PyTorch!" }

    Write-Step "Installing ultralytics (YOLOv8)..." "Cyan"
    & $VenvPy -m pip install ultralytics --no-warn-script-location
    if ($LASTEXITCODE -ne 0) { throw "Failed to install ultralytics!" }

    $YoloBase = Join-Path $AppDir "weights\yolov8n.pt"
    if (-not (Test-Path -LiteralPath $YoloBase)) {
        Write-Step "Downloading yolov8n.pt (6.2 MB)..." "Cyan"
        & $VenvPy -c "from ultralytics import YOLO; YOLO(r'$YoloBase')"
    }

    Write-Step "Verifying imports..." "Cyan"
    & $VenvPy -c "import customtkinter, cv2, PIL, numpy, yaml, psutil, torch, ultralytics; print('IMPORTS_OK | CUDA:', torch.cuda.is_available())"
    if ($LASTEXITCODE -ne 0) { throw "Import check failed after install!" }

    # Clean temp install cache
    Remove-Item -LiteralPath $CacheDir, $TmpDir -Recurse -Force -ErrorAction SilentlyContinue

    Write-Step "=== SETUP COMPLETE! Launching BSSTrainer Studio... ===" "Green"
    if (Test-Path -LiteralPath $VenvPyw) {
        Start-Process -FilePath $VenvPyw -ArgumentList "trainer_app.py" -WorkingDirectory $AppDir
    } else {
        Start-Process -FilePath $VenvPy -ArgumentList "trainer_app.py" -WorkingDirectory $AppDir
    }
    Start-Sleep -Seconds 2
}
catch {
    $exitCode = 1
    Write-Host ""
    Write-Host "[ERROR] $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "Full log saved to: $LogPath" -ForegroundColor Yellow
    Write-Host "Send setup_log.txt to your friend for quick help!" -ForegroundColor Yellow
}
finally {
    try { Stop-Transcript | Out-Null } catch {}
}
if ($exitCode -ne 0) {
    Read-Host "Press Enter to close"
}
exit $exitCode
