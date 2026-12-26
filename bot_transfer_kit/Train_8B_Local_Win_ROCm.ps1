<#
.SYNOPSIS
    Native Windows 11 16 GB QLoRA 8B training on AMD Radeon RX 9060 XT (ROCm 7.2.1).
    No WSL2 required. Saves checkpoints every 200 steps + after every stage so you can pause/resume anytime.
#>
[CmdletBinding()]
param(
    [ValidateSet("sciencebot", "codebot")]
    [string]$Target = "sciencebot",
    [string]$ModelName = "",
    [string]$BaseModel = "",
    [string]$SftEpochs = "1",
    [string]$MaxGrpoMinutes = "180",
    [switch]$SkipDatasetRebuild,
    [switch]$SkipOllamaImport,
    [switch]$SkipAutoPromote,
    [switch]$UploadToHF,
    [switch]$ResumeBotsAfter
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RootDir = Split-Path -Parent $ScriptDir
$HiveDir = Join-Path $RootDir "hive_mind"
$ModelsDir = Join-Path $RootDir "models"
$LogsDir = Join-Path $RootDir "logs"
$VenvPy = Join-Path $RootDir "rocm_train_venv\Scripts\python.exe"

if (-not (Test-Path $VenvPy)) {
    throw "ROCm training venv not found at $VenvPy"
}

if (-not $ModelName) {
    $ModelName = if ($Target -eq "codebot") { "codebot-8b" } else { "sciencebot-mk8-8b" }
}
if (-not $BaseModel) {
    $BaseModel = if ($Target -eq "codebot") { "Qwen/Qwen2.5-Coder-7B-Instruct" } else { "Qwen/Qwen3-8B" }
}

$WorkDir = Join-Path $ModelsDir "work_${ModelName}"
$OutMerged = Join-Path $WorkDir "${ModelName}-merged"
$OutGguf = Join-Path $WorkDir "${ModelName}-gguf"
New-Item -ItemType Directory -Force -Path $WorkDir, $ModelsDir, $LogsDir | Out-Null

# Load HF_TOKEN from hive_mind\.env only if -UploadToHF is requested
$hiveEnv = Join-Path $HiveDir ".env"
if (Test-Path $hiveEnv) {
    foreach ($rawLine in (Get-Content -Path $hiveEnv -Encoding UTF8)) {
        $line = $rawLine.Trim()
        if (-not $line -or $line.StartsWith("#") -or -not $line.Contains("=")) { continue }
        $idx = $line.IndexOf("=")
        $k = $line.Substring(0, $idx).Trim()
        $v = $line.Substring($idx + 1).Trim().Trim('"').Trim("'")
        if ($k -eq "HF_TOKEN" -and $UploadToHF) {
            [System.Environment]::SetEnvironmentVariable("HF_TOKEN", $v, "Process")
        }
    }
}
if (-not $UploadToHF) {
    [System.Environment]::SetEnvironmentVariable("HF_TOKEN", "", "Process")
}

Write-Host "=== Native Windows ROCm QLoRA Training ($Target -> $ModelName) ===" -ForegroundColor Cyan

# 1. Stop live bots & Ollama to free all 16 GB VRAM
$stopScript = Join-Path $ScriptDir "Stop_Bots_For_Gaming.ps1"
if (Test-Path $stopScript) {
    Write-Host "[1/4] Freeing RX 9060 XT VRAM by stopping live bots & Ollama..." -ForegroundColor Yellow
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $stopScript
}

$isMk8 = ($Target -eq "sciencebot") -and ($ModelName.ToLower().Contains("mk8"))
$isCodebot3 = ($Target -eq "codebot") -and ($ModelName.ToLower().Contains("3.0") -or $BaseModel.ToLower().Contains("qwen3"))

# 2. Rebuild dataset if requested
if (-not $SkipDatasetRebuild) {
    $dsScript = if ($isCodebot3) { "build_codebot3_dataset.py" } elseif ($Target -eq "codebot") { "build_codebot_dataset.py" } elseif ($isMk8) { "build_mk8_dataset.py" } else { "build_mk6_combined_dataset.py" }
    $dsPath = Join-Path $HiveDir $dsScript
    if (Test-Path $dsPath) {
        Write-Host "[2/4] Rebuilding training dataset via $dsScript..." -ForegroundColor Yellow
        Push-Location $HiveDir
        try {
            & $VenvPy $dsPath
            if ($LASTEXITCODE -ne 0) { throw "$dsScript exited with code $LASTEXITCODE" }
        } finally {
            Pop-Location
        }
    }
} else {
    Write-Host "[2/4] Skipping dataset rebuild (-SkipDatasetRebuild)." -ForegroundColor DarkGray
}

# 3. Configure environment & run trainer natively on RX 9060 XT
$trainScript = if ($Target -eq "codebot") { "train_codebot_2.py" } else { "train_mk4_grpo_rlvr.py" }
$env:QLORA_16GB = "1"
$env:MODEL_NAME = $ModelName
$env:BASE_MODEL = $BaseModel
$env:DATA_DIR = Join-Path $HiveDir "memory\training"
$env:STAGE_WORK_DIR = $WorkDir
$env:OUT_MERGED = $OutMerged
$env:OUT_GGUF = $OutGguf
$env:SFT_EPOCHS = $SftEpochs
$env:SFT_PACKING = if ($isMk8 -or $isCodebot3) { "0" } else { "1" }
$env:SFT_BATCH = "1"
$env:SFT_ACCUM = "8"
$env:SFT_SAVE_STEPS = "25"
if ($isMk8 -or $isCodebot3) {
    $env:DPO_LR = "1.5e-6"
    $env:DPO_BETA = "0.25"
    $env:DPO_MAX_MARGIN = "4.0"
    $env:DPO_EPOCHS = "1"
}
if ($isCodebot3) {
    $env:CODEBOT_ENABLE_THINK = "1"
    $env:CODEBOT_NUM_CTX = "3072"
    $env:CODEBOT_NUM_PREDICT = "2048"
    $env:SFT_FILE = Join-Path $HiveDir "memory\training\codebot3_sft.jsonl"
    $env:DPO_FILE = Join-Path $HiveDir "memory\training\codebot3_dpo.jsonl"
    $env:RLVR_FILE = Join-Path $HiveDir "memory\training\codebot3_rlvr.jsonl"
}
$env:RESUME_STAGES = "1"
$env:GGUF_DELETE_MERGED_AFTER_CONVERT = "1"
$env:MAX_GRPO_MINUTES = $MaxGrpoMinutes
$env:UPLOAD_MERGED_BF16 = "0"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONWARNINGS = "ignore::FutureWarning"
$env:TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL = "1"
$env:PYTORCH_HIP_ALLOC_CONF = "expandable_segments:True"
$env:TOKENIZERS_PARALLELISM = "false"

if ($Target -eq "sciencebot") {
    if ($isMk8) {
        $env:SFT_FILE = Join-Path $HiveDir "memory\training\mk8_frontier_sft.jsonl"
        $env:DPO_FILE = Join-Path $HiveDir "memory\training\mk8_frontier_dpo.jsonl"
        $env:RLVR_FILE = Join-Path $HiveDir "memory\training\mk8_frontier_rlvr.jsonl"
    } else {
        $env:SFT_FILE = Join-Path $HiveDir "memory\training\mk6_combined_sft.jsonl"
        $env:DPO_FILE = Join-Path $HiveDir "memory\training\mk6_combined_dpo.jsonl"
        $env:RLVR_FILE = Join-Path $HiveDir "memory\training\mk6_combined_rlvr.jsonl"
    }
}

$logPath = Join-Path $LogsDir "train_${Target}_win_$(Get-Date -Format 'yyyyMMdd_HHmmss').log"
Write-Host "[3/4] Training natively on RX 9060 XT (checkpoints in $WorkDir). Log: $logPath" -ForegroundColor Yellow

Push-Location $HiveDir
$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
try {
    & $VenvPy -u $trainScript --qlora-16gb 2>&1 | Tee-Object -FilePath $logPath
    $trainExit = $LASTEXITCODE
} finally {
    $ErrorActionPreference = $prevEap
    Pop-Location
}
if ($trainExit -ne 0) {
    throw "Training exited with code $trainExit. Checkpoints preserved in $WorkDir. Log: $logPath"
}

# Copy finished GGUF + Modelfile to C:\dt\models\
Get-ChildItem -Path $OutGguf -Filter "*.Q4_K_M.gguf" -ErrorAction SilentlyContinue | Copy-Item -Destination $ModelsDir -Force
Get-ChildItem -Path $OutGguf -Filter "Modelfile.*" -ErrorAction SilentlyContinue | Copy-Item -Destination $ModelsDir -Force

# 4. Import into Ollama
if (-not $SkipOllamaImport) {
    $modelfilePath = Join-Path $ModelsDir "Modelfile.$ModelName"
    $ollamaExe = Get-Command ollama -ErrorAction SilentlyContinue
    if (-not $ollamaExe) {
        $cand = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"
        if (Test-Path $cand) { $ollamaExe = @{ Source = $cand } }
    }
    if ($ollamaExe -and (Test-Path $modelfilePath)) {
        # Ensure num_ctx matches 4096 so ScienceBot + CodeBot + MathWhiz all stay co-resident in 16 GB VRAM
        $mfRaw = Get-Content -Path $modelfilePath -Raw -Encoding UTF8
        if ($mfRaw -match "PARAMETER num_ctx 8192") {
            Set-Content -Path $modelfilePath -Value ($mfRaw -replace "PARAMETER num_ctx 8192", "PARAMETER num_ctx 4096") -Encoding UTF8 -NoNewline
        }
        Write-Host "[4/4] Importing $ModelName into Ollama..." -ForegroundColor Yellow
        $startedTemp = $false
        if (-not (Get-Process -Name "ollama" -ErrorAction SilentlyContinue)) {
            Start-Process -FilePath $ollamaExe.Source -ArgumentList "serve" -WindowStyle Hidden
            Start-Sleep -Seconds 3
            $startedTemp = $true
        }
        Push-Location $ModelsDir
        try {
            & $ollamaExe.Source create $ModelName -f "Modelfile.$ModelName"
            if ($LASTEXITCODE -eq 0 -and $Target -eq "sciencebot" -and -not $SkipAutoPromote -and (Test-Path $hiveEnv)) {
                Write-Host "[4/4] Promoting $ModelName in $hiveEnv..." -ForegroundColor Green
                $envText = Get-Content -Path $hiveEnv -Raw -Encoding UTF8
                $envText = $envText -replace 'sciencebot-mk6-8b', $ModelName
                Set-Content -Path $hiveEnv -Value $envText -Encoding UTF8 -NoNewline
            }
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
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $startScript
    }
}

Write-Host "=== Local RX 9060 XT Training Complete! GGUF saved in $ModelsDir ===" -ForegroundColor Green
