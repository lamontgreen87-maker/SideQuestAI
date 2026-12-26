<#
.SYNOPSIS
    Configures the new Gaming PC (RX 9060 XT 16 GB or similar) after transferring C:\dt over Wi-Fi.
    Installs Python packages, sets up editable math-whiz, creates logs\, checks Ollama models,
    and places Desktop shortcuts for Gaming Mode (Pause / Resume / Toggle).
#>
[CmdletBinding()]
param(
    [string]$RootDir = "",
    [string]$LawrenceName = "",
    [switch]$CreateVenv,
    [switch]$SkipPip,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $RootDir) { $RootDir = Split-Path -Parent $ScriptDir }

$HiveDir = Join-Path $RootDir "hive_mind"
$MathDir = Join-Path $RootDir "mathwhiz"
$LogsDir = Join-Path $RootDir "logs"

Write-Host "=== New Gaming PC Setup ($RootDir) ===" -ForegroundColor Cyan

# 1. Verify Python >= 3.11
$pyCmd = Get-Command python -ErrorAction SilentlyContinue
if (-not $pyCmd) {
    throw "Python was not found on PATH. Install Python 3.11+ from python.org (check 'Add python.exe to PATH') and re-run."
}
$pyVer = & $pyCmd.Source -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')"
Write-Host "[1/5] Python found: $pyVer ($($pyCmd.Source))" -ForegroundColor Green

$pythonExe = $pyCmd.Source
if ($CreateVenv -and -not $DryRun) {
    $venvDir = Join-Path $RootDir ".venv"
    if (-not (Test-Path $venvDir)) {
        Write-Host "      Creating venv at $venvDir..." -ForegroundColor Yellow
        & $pyCmd.Source -m venv $venvDir
    }
    $pythonExe = Join-Path $venvDir "Scripts\python.exe"
}

# 2. Install Python dependencies for ScienceBot / Classroom + MathWhiz
$pkgs = @(
    "fastapi", "uvicorn", "pydantic", "requests", "python-dotenv",
    "sympy", "numpy", "scipy", "h5py", "matplotlib",
    "emcee", "z3-solver", "torch", "gwosc", "pytest", "pytest-asyncio"
)
if ($SkipPip) {
    Write-Host "[2/5] Skipping pip install (-SkipPip)." -ForegroundColor DarkGray
} elseif ($DryRun) {
    Write-Host "[DRY-RUN] Would run: $pythonExe -m pip install -U $($pkgs -join ' ')" -ForegroundColor Yellow
    if (Test-Path (Join-Path $MathDir "pyproject.toml")) {
        Write-Host "[DRY-RUN] Would run: $pythonExe -m pip install --no-deps -e `"$MathDir`"" -ForegroundColor Yellow
    }
} else {
    Write-Host "[2/5] Installing Python dependencies (this may take 1-3 minutes on first setup)..." -ForegroundColor Yellow
    & $pythonExe -m pip install --upgrade pip
    & $pythonExe -m pip install @pkgs
    if (Test-Path (Join-Path $MathDir "pyproject.toml")) {
        & $pythonExe -m pip install --no-deps -e $MathDir
    }
}

# 3. Create logs directory & validate .env presence + OLLAMA_MODELS drive path
if (-not $DryRun) {
    New-Item -ItemType Directory -Force -Path $LogsDir | Out-Null
}
$hiveEnvPath = Join-Path $HiveDir ".env"
if (-not $DryRun -and (Test-Path $hiveEnvPath)) {
    $envLines = Get-Content -Path $hiveEnvPath -Encoding UTF8
    $changedEnv = $false
    $updatedEnv = foreach ($ln in $envLines) {
        if ($ln -match '^\s*OLLAMA_MODELS\s*=\s*(.+)$') {
            $omPath = $Matches[1].Trim().Trim('"').Trim("'")
            $omRoot = [System.IO.Path]::GetPathRoot($omPath)
            if ($omRoot -and -not (Test-Path $omRoot)) {
                $changedEnv = $true
                Write-Host "[3/5] Drive '$omRoot' not present on this PC; commenting out OLLAMA_MODELS=$omPath so Ollama uses default local storage." -ForegroundColor Yellow
                "# $ln # disabled on target PC (missing $omRoot)"
                continue
            }
        }
        $ln
    }
    if ($changedEnv) {
        [System.IO.File]::WriteAllLines($hiveEnvPath, $updatedEnv, (New-Object System.Text.UTF8Encoding($false)))
    }
}
$missingEnv = @()
foreach ($sub in @("hive_mind\.env", "mathwhiz\.env")) {
    if (-not (Test-Path (Join-Path $RootDir $sub))) { $missingEnv += $sub }
}
if ($missingEnv.Count -eq 0) {
    Write-Host "[3/5] Verified .env config files in hive_mind and mathwhiz." -ForegroundColor Green
} else {
    Write-Host "[3/5] WARNING: Missing .env file(s): $($missingEnv -join ', ')" -ForegroundColor Yellow
}

# 3b. Ensure every new Lawrence instance gets a name picked by its user
if (-not $DryRun) {
    $idJsonPath = Join-Path $HiveDir "memory\lawrence_identity.json"
    $hasName = $false
    if (Test-Path $idJsonPath) {
        try {
            $idObj = Get-Content -Path $idJsonPath -Raw -Encoding UTF8 | ConvertFrom-Json
            if ($idObj.named_by_user -and $idObj.name) { $hasName = $true }
        } catch {}
    }
    if (-not $hasName) {
        $chosenName = $LawrenceName.Trim()
        if (-not $chosenName) {
            Write-Host ""
            Write-Host "=== Name Your New Lawrence Instance ===" -ForegroundColor Yellow
            Write-Host "Every bot that adds discoveries to the Knowledge Base gets credited under its chosen name." -ForegroundColor Gray
            $chosenName = (Read-Host "Pick a name for your new Lawrence (e.g. Atlas, Nova, Curie, Kepler)").Trim()
        }
        if ($chosenName.Length -ge 2) {
            $env:LAWRENCE_NAME = $chosenName
            & $pythonExe -c "import sys; sys.path.insert(0, r'$HiveDir'); from lawrence_identity import set_lawrence_identity; print('Named:', set_lawrence_identity(r'$chosenName')['name'])"
            Write-Host "[3/5] Your new Lawrence instance is named '$chosenName' (credited on all Knowledge Base additions)." -ForegroundColor Green
        } else {
            Write-Host "[3/5] Skipping CLI naming; the /science UI will prompt you to name your Lawrence on first visit." -ForegroundColor DarkGray
        }
    }
}

# 4. Create Desktop shortcuts for Gaming Mode & Bot Control
$desktop = [Environment]::GetFolderPath("Desktop")
if ($DryRun) {
    Write-Host "[DRY-RUN] Would create Desktop shortcuts in $desktop for Toggle/Pause/Resume Gaming Mode." -ForegroundColor Yellow
} elseif (Test-Path $desktop) {
    $shell = New-Object -ComObject WScript.Shell
    $shortcuts = @(
        @{ Name = "Toggle Gaming Mode (Bots).lnk"; Target = (Join-Path $PSScriptRoot "Toggle_Gaming_Mode.bat"); Desc = "Pause bots for gaming or resume bots after gaming" },
        @{ Name = "Pause Bots for Gaming.lnk"; Target = (Join-Path $PSScriptRoot "Pause_Bots_For_Gaming.bat"); Desc = "Stop ScienceBot/Classroom/MathWhiz and free GPU VRAM" },
        @{ Name = "Resume Bots.lnk"; Target = (Join-Path $PSScriptRoot "Resume_Bots.bat"); Desc = "Start Ollama, Classroom (:8000), and MathWhiz (:8765)" }
    )
    foreach ($sc in $shortcuts) {
        $lnk = $shell.CreateShortcut((Join-Path $desktop $sc.Name))
        $lnk.TargetPath = $sc.Target
        $lnk.WorkingDirectory = $PSScriptRoot
        $lnk.Description = $sc.Desc
        $lnk.Save()
    }
    Write-Host "[4/5] Added Desktop shortcuts for Gaming Mode control." -ForegroundColor Green
}

# 5. Check Ollama, auto-import any transferred C:\dt\models GGUFs, & AMD RX 9060 XT notes
Write-Host "[5/5] Checking Ollama installation..." -ForegroundColor Cyan
$ollamaCmd = Get-Command ollama -ErrorAction SilentlyContinue
$modelsDir = Join-Path $RootDir "models"
if ($ollamaCmd) {
    if (-not $DryRun -and (Test-Path $modelsDir)) {
        $ollamaUp = $false
        try {
            Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -Method Get -TimeoutSec 2 | Out-Null
            $ollamaUp = $true
        } catch {}
        if (-not $ollamaUp) {
            Write-Host "      Starting Ollama daemon for model import..." -ForegroundColor Yellow
            Start-Process -FilePath $ollamaCmd.Source -ArgumentList "serve" -WindowStyle Hidden | Out-Null
            for ($i = 0; $i -lt 20; $i++) {
                Start-Sleep -Milliseconds 500
                try {
                    Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -Method Get -TimeoutSec 1 | Out-Null
                    $ollamaUp = $true
                    break
                } catch {}
            }
        }
        $imports = @(
            @{ Model = "codebot-8b"; File = "Modelfile.codebot-8b" },
            @{ Model = "sciencebot-mk6-8b"; File = "Modelfile.sciencebot-mk6-8b" },
            @{ Model = "mathwhiz-distill:1.5b"; File = "Modelfile.mathwhiz-distill_1.5b" }
        )
        Push-Location $modelsDir
        try {
            foreach ($im in $imports) {
                if (Test-Path (Join-Path $modelsDir $im.File)) {
                    Write-Host "      Importing $($im.Model) from $modelsDir..." -ForegroundColor Yellow
                    & $ollamaCmd.Source create $im.Model -f $im.File
                }
            }
        } finally {
            Pop-Location
        }
    }
    $olist = & $ollamaCmd.Source list 2>$null | Out-String
    Write-Host "      Ollama detected. Installed models:`n$olist" -ForegroundColor Green
} else {
    Write-Host "      Ollama not installed yet: install from https://ollama.com/download" -ForegroundColor Yellow
}
Write-Host ""
Write-Host "=== RX 9060 XT (16 GB) Notes ===" -ForegroundColor Cyan
Write-Host "- On Windows, if Ollama falls back to CPU on AMD RDNA 4, add OLLAMA_VULKAN=1 to hive_mind\.env (or run Ollama inside Ubuntu WSL2 with ROCm)."
Write-Host "- Make sure your local models match .env (e.g. 'ollama create sciencebot-mk6-8b', 'codebot-8b', 'mathwhiz-distill:1.5b' from your GGUFs, or 'ollama pull qwen2.5-coder:7b')."
Write-Host "- Double-click 'Toggle Gaming Mode (Bots)' on your Desktop before launching a game!" -ForegroundColor Green
