<#
.SYNOPSIS
    Native Windows 11 16 GB ROCm QLoRA fine-tune of ScienceBot Mk8 -> sciencebot-mk9-8b (Q4_K_M).
    Warm-starts from adapter_final_sciencebot-mk8-8b on Qwen/Qwen3-8B, trains on verified
    sci_stats_kit + all 22 real catalogs + Validity-Gate DPO, and imports side-by-side in Ollama.
#>
[CmdletBinding()]
param(
    [string]$ModelName = "sciencebot-mk9-8b",
    [string]$BaseModel = "Qwen/Qwen3-8B",
    [string]$QuantType = "Q4_K_M",
    [string]$WorkSuffix = "v2",
    [switch]$SkipDatasetRebuild,
    [switch]$FreshStart,
    [switch]$ResumeBotsAfter
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RootDir = Split-Path -Parent $ScriptDir
$HiveDir = Join-Path $RootDir "hive_mind"
$ModelsDir = Join-Path $RootDir "models"
$LogsDir = Join-Path $RootDir "logs"
$VenvPy = Join-Path $RootDir "rocm_train_venv\Scripts\python.exe"
$SysPy = "C:\Users\Administrator\AppData\Local\Programs\Python\Python312\python.exe"
if (-not (Test-Path $SysPy)) { $SysPy = $VenvPy }

if (-not (Test-Path $VenvPy)) {
    throw "ROCm training venv not found at $VenvPy"
}

$WorkDir = Join-Path $ModelsDir "work_${ModelName}_${WorkSuffix}"
$OutMerged = Join-Path $WorkDir "${ModelName}-merged"
$OutGguf = Join-Path $WorkDir "${ModelName}-gguf"
if ($FreshStart -and (Test-Path $WorkDir)) {
    Remove-Item -Recurse -Force $WorkDir
}
New-Item -ItemType Directory -Force -Path $WorkDir, $ModelsDir, $LogsDir | Out-Null

Write-Host "=== ScienceBot Mk9 Local RX 9060 XT Fine-Tune ($ModelName | $QuantType) ===" -ForegroundColor Cyan

# 1. Build curated Mk9 SFT + Validity-Gate DPO dataset
if (-not $SkipDatasetRebuild) {
    Write-Host "[1/4] Building verified sci_stats_kit + 22-catalog SFT + DPO dataset..." -ForegroundColor Yellow
    Push-Location $HiveDir
    try {
        & $SysPy -u "build_mk9_dataset.py"
        if ($LASTEXITCODE -ne 0) { throw "build_mk9_dataset.py exited with code $LASTEXITCODE" }
    } finally {
        Pop-Location
    }
}

# 2. Stop live bots & Ollama to free all 16 GB VRAM
$stopScript = Join-Path $ScriptDir "Stop_Bots_For_Gaming.ps1"
if (Test-Path $stopScript) {
    Write-Host "[2/4] Freeing RX 9060 XT 16 GB VRAM (stopping local bots & Ollama)..." -ForegroundColor Yellow
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $stopScript
}

# 3. Run QLoRA SFT -> Validity-Gate DPO -> CPU merge -> Q4_K_M GGUF
$env:QLORA_16GB = "1"
$env:MODEL_NAME = $ModelName
$env:BASE_MODEL = $BaseModel
$env:GGUF_QUANT_TYPE = $QuantType
$env:DATA_DIR = Join-Path $HiveDir "memory\training"
$env:STAGE_WORK_DIR = $WorkDir
$env:OUT_MERGED = $OutMerged
$env:OUT_GGUF = $OutGguf
$env:SFT_EPOCHS = "1.0"
$env:SFT_LR = "8e-6"
$env:DPO_EPOCHS = "1.0"
$env:DPO_LR = "8e-7"
$env:DPO_BETA = "0.35"
$env:DPO_MAX_MARGIN = "4.0"
$env:RESUME_STAGES = if ($FreshStart) { "0" } else { "1" }
$env:GGUF_DELETE_MERGED_AFTER_CONVERT = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONWARNINGS = "ignore::FutureWarning"
$env:TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL = "1"
$env:PYTORCH_HIP_ALLOC_CONF = "expandable_segments:True"
$env:TOKENIZERS_PARALLELISM = "false"

$logPath = Join-Path $LogsDir "train_mk9_win_$(Get-Date -Format 'yyyyMMdd_HHmmss').log"
Write-Host "[3/4] Running SFT + DPO QLoRA on RX 9060 XT (log: $logPath)..." -ForegroundColor Yellow

Push-Location $HiveDir
$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
try {
    & $VenvPy -u "train_sciencebot_mk9.py" --qlora-16gb 2>&1 | Tee-Object -FilePath $logPath
    $trainExit = $LASTEXITCODE
} finally {
    $ErrorActionPreference = $prevEap
    Pop-Location
}
if ($trainExit -ne 0) {
    throw "Training exited with code $trainExit. Checkpoints preserved in $WorkDir. Log: $logPath"
}

Get-ChildItem -Path $OutGguf -Filter "*.gguf" -ErrorAction SilentlyContinue | Copy-Item -Destination $ModelsDir -Force
Get-ChildItem -Path $OutGguf -Filter "Modelfile.*" -ErrorAction SilentlyContinue | Copy-Item -Destination $ModelsDir -Force

# 4. Import into Ollama side-by-side as sciencebot-mk9-8b
$modelfilePath = Join-Path $ModelsDir "Modelfile.$ModelName"
$ollamaExe = Get-Command ollama -ErrorAction SilentlyContinue
if (-not $ollamaExe) {
    $cand = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"
    if (Test-Path $cand) { $ollamaExe = @{ Source = $cand } }
}
if ($ollamaExe -and (Test-Path $modelfilePath)) {
    Write-Host "[4/4] Importing $ModelName into Ollama (side-by-side with sciencebot-mk8-8b)..." -ForegroundColor Yellow
    $startedTemp = $false
    if (-not (Get-Process -Name "ollama" -ErrorAction SilentlyContinue)) {
        $env:OLLAMA_HOST = "0.0.0.0:11434"
        $env:OLLAMA_MAX_LOADED_MODELS = "4"
        $env:OLLAMA_NUM_PARALLEL = "2"
        $env:OLLAMA_FLASH_ATTENTION = "1"
        $env:OLLAMA_KV_CACHE_TYPE = "q8_0"
        $env:OLLAMA_KEEP_ALIVE = "24h"
        Start-Process -FilePath $ollamaExe.Source -ArgumentList "serve" -WindowStyle Hidden
        Start-Sleep -Seconds 3
        $startedTemp = $true
    }
    Push-Location $ModelsDir
    try {
        & $ollamaExe.Source create $ModelName -f "Modelfile.$ModelName"
    } finally {
        Pop-Location
    }
    if ($startedTemp -and -not $ResumeBotsAfter) {
        Get-Process -Name "ollama*" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    }
}

Write-Host "=== DONE: $ModelName ready for head-to-head benchmark vs sciencebot-mk8-8b ===" -ForegroundColor Green
