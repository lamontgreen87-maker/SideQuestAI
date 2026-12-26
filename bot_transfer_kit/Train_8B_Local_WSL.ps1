<#
.SYNOPSIS
    Launches 16 GB QLoRA 8B fine-tuning inside WSL2 (Ubuntu ROCm) on your RX 9060 XT 16 GB PC.
    Automatically pauses Gaming Mode bots first so 100% of VRAM and RAM are free, runs the 4-stage
    QLoRA pipeline, copies the quantized Q4_K_M GGUF + Modelfile back to C:\dt\models\, and imports it to Ollama.
#>
[CmdletBinding()]
param(
    [ValidateSet("codebot", "sciencebot")]
    [string]$Target = "codebot",
    [string]$ModelName = "",
    [string]$BaseModel = "",
    [string]$Distro = "Ubuntu-24.04",
    [string]$MaxGrpoMinutes = "180",
    [switch]$SkipDatasetRebuild,
    [switch]$SkipOllamaImport,
    [switch]$ResumeBotsAfter,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RootDir = Split-Path -Parent $ScriptDir
$HiveDir = Join-Path $RootDir "hive_mind"
$ModelsDir = Join-Path $RootDir "models"
$LogsDir = Join-Path $RootDir "logs"

if (-not $ModelName) {
    $ModelName = if ($Target -eq "codebot") { "codebot-8b" } else { "sciencebot-mk7-8b" }
}
if (-not $BaseModel) {
    $BaseModel = if ($Target -eq "codebot") { "Qwen/Qwen2.5-Coder-7B-Instruct" } else { "Qwen/Qwen3-8B" }
}

function Convert-ToWslPath([string]$WinPath) {
    $full = [System.IO.Path]::GetFullPath($WinPath)
    if ($full -match '^([A-Za-z]):\\(.*)$') {
        $drv = $Matches[1].ToLowerInvariant()
        $rest = $Matches[2].Replace('\', '/')
        return "/mnt/$drv/$rest"
    }
    return $full.Replace('\', '/')
}

$wslHive = Convert-ToWslPath $HiveDir
$wslModels = Convert-ToWslPath $ModelsDir
$wslWork = "/tmp/local_16gb_train_${Target}"
$wslGgufOut = "${wslWork}/${ModelName}-gguf"
$wslMerged = "${wslWork}/${ModelName}-merged"

Write-Host "=== Local 16 GB QLoRA Training ($Target -> $ModelName) ===" -ForegroundColor Cyan

# 1. Stop live bots + Ollama so all 16 GB VRAM & 32 GB RAM go to training
$stopScript = Join-Path $ScriptDir "Stop_Bots_For_Gaming.ps1"
if (Test-Path $stopScript) {
    if ($DryRun) {
        Write-Host "[DRY-RUN] Would run: $stopScript" -ForegroundColor Yellow
    } else {
        Write-Host "[1/4] Freeing GPU VRAM by stopping live bots & Ollama..." -ForegroundColor Yellow
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $stopScript
    }
}

# 2. Rebuild training dataset on Windows side cleanly if requested
if (-not $SkipDatasetRebuild) {
    $dsScript = if ($Target -eq "codebot") { "build_codebot_dataset.py" } else { "build_mk6_combined_dataset.py" }
    $dsPath = Join-Path $HiveDir $dsScript
    if (Test-Path $dsPath) {
        if ($DryRun) {
            Write-Host "[DRY-RUN] Would rebuild dataset: python `"$dsPath`"" -ForegroundColor Yellow
        } else {
            Write-Host "[2/4] Rebuilding training dataset via $dsScript..." -ForegroundColor Yellow
            Push-Location $HiveDir
            try {
                & python $dsPath
                if ($LASTEXITCODE -ne 0) { throw "$dsScript exited with code $LASTEXITCODE" }
            } finally {
                Pop-Location
            }
        }
    }
} else {
    Write-Host "[2/4] Skipping dataset rebuild (-SkipDatasetRebuild)." -ForegroundColor DarkGray
}

# 3. Run QLoRA 16 GB training inside WSL2 ROCm venv
$trainScript = if ($Target -eq "codebot") { "train_codebot_2.py" } else { "train_mk4_grpo_rlvr.py" }
if ($Target -eq "sciencebot") {
    $sftFile = "${wslHive}/memory/training/mk6_combined_sft.jsonl"
    $dpoFile = "${wslHive}/memory/training/mk6_combined_dpo.jsonl"
    $rlvrFile = "${wslHive}/memory/training/mk6_combined_rlvr.jsonl"
    $extraDataExports = "SFT_FILE='$sftFile' DPO_FILE='$dpoFile' RLVR_FILE='$rlvrFile'"
} else {
    $extraDataExports = ""
}

$wslCmd = @(
    "set -euo pipefail",
    "source ~/rocm_train_venv/bin/activate",
    "cd '$wslHive'",
    "mkdir -p '$wslWork' '$wslModels'",
    "QLORA_16GB=1 MODEL_NAME='$ModelName' BASE_MODEL='$BaseModel' DATA_DIR='${wslHive}/memory/training' STAGE_WORK_DIR='$wslWork' OUT_MERGED='$wslMerged' OUT_GGUF='$wslGgufOut' GGUF_DELETE_MERGED_AFTER_CONVERT=1 MAX_GRPO_MINUTES='$MaxGrpoMinutes' $extraDataExports python -u $trainScript --qlora-16gb",
    "cp -vf '${wslGgufOut}'/*.Q4_K_M.gguf '${wslGgufOut}'/Modelfile.* '$wslModels/'",
    "rm -rf '$wslWork'"
) -join "; "

if ($DryRun) {
    Write-Host "[DRY-RUN] Would launch inside WSL distro '$Distro':" -ForegroundColor Yellow
    Write-Host "          $wslCmd" -ForegroundColor Gray
    Write-Host "[DRY-RUN] Would import '$ModelName' from $ModelsDir\Modelfile.$ModelName into Windows Ollama." -ForegroundColor Yellow
    exit 0
}

New-Item -ItemType Directory -Force -Path $LogsDir, $ModelsDir | Out-Null
$logPath = Join-Path $LogsDir "train_${Target}_$(Get-Date -Format 'yyyyMMdd_HHmmss').log"
Write-Host "[3/4] Running QLoRA training in WSL2 ($Distro). Log: $logPath" -ForegroundColor Yellow

$wslExe = Get-Command wsl.exe -ErrorAction SilentlyContinue
if (-not $wslExe) {
    throw "wsl.exe is required for local RX 9060 XT PyTorch training. Run Configure_WSL_Training.ps1 first."
}
& $wslExe.Source -d $Distro -- bash -lc $wslCmd 2>&1 | Tee-Object -FilePath $logPath
if ($LASTEXITCODE -ne 0) {
    throw "WSL2 training exited with code $LASTEXITCODE. Inspect log: $logPath"
}

# 4. Register finished GGUF in Windows Ollama
if (-not $SkipOllamaImport) {
    $modelfilePath = Join-Path $ModelsDir "Modelfile.$ModelName"
    $ollamaExe = Get-Command ollama -ErrorAction SilentlyContinue
    if ($ollamaExe -and (Test-Path $modelfilePath)) {
        Write-Host "[4/4] Importing $ModelName into Windows Ollama..." -ForegroundColor Yellow
        $startedTemp = $false
        $procServe = Get-Process -Name "ollama" -ErrorAction SilentlyContinue
        if (-not $procServe) {
            Start-Process -FilePath $ollamaExe.Source -ArgumentList "serve" -WindowStyle Hidden
            Start-Sleep -Seconds 3
            $startedTemp = $true
        }
        Push-Location $ModelsDir
        try {
            & $ollamaExe.Source create $ModelName -f "Modelfile.$ModelName"
        } finally {
            Pop-Location
            if ($startedTemp -and -not $ResumeBotsAfter) {
                Stop-Process -Name "ollama" -Force -ErrorAction SilentlyContinue
            }
        }
    }
}

if ($ResumeBotsAfter) {
    $startScript = Join-Path $ScriptDir "Start_Bots.ps1"
    if (Test-Path $startScript) {
        Write-Host "Resuming bots via Start_Bots.ps1..." -ForegroundColor Cyan
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $startScript
    }
}

Write-Host "=== Training Complete! Output saved in $ModelsDir ===" -ForegroundColor Green
