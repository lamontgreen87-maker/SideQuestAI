<#
.SYNOPSIS
    Native Windows 11 16 GB ROCm QLoRA fine-tune of Goedel-Prover-V2-8B -> goedel-prover-8b-v2 (Q3_K_S).
    Saves checkpoints every 40 steps + after each stage. Imports side-by-side in Ollama without
    overwriting base `goedel-prover-8b` until held-out Lean 4 evaluation passes.
#>
[CmdletBinding()]
param(
    [string]$ModelName = "goedel-prover-8b-v2",
    [string]$BaseModel = "Goedel-LM/Goedel-Prover-V2-8B",
    [string]$QuantType = "Q3_K_S",
    [switch]$SkipDatasetRebuild,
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

$WorkDir = Join-Path $ModelsDir "work_${ModelName}"
$OutMerged = Join-Path $WorkDir "${ModelName}-merged"
$OutGguf = Join-Path $WorkDir "${ModelName}-gguf"
New-Item -ItemType Directory -Force -Path $WorkDir, $ModelsDir, $LogsDir | Out-Null

Write-Host "=== MathWhiz Goedel-Prover-V2-8B Local RX 9060 XT Fine-Tune ($ModelName | $QuantType) ===" -ForegroundColor Cyan

# 1. Rebuild curated real-proof dataset (runs fast while bots are still live)
if (-not $SkipDatasetRebuild) {
    Write-Host "[1/4] Building curated Lean 4.36 SFT + DPO dataset from math_whiz.db..." -ForegroundColor Yellow
    Push-Location $HiveDir
    try {
        & $VenvPy "build_mathwhiz_goedel_dataset.py"
        if ($LASTEXITCODE -ne 0) { throw "build_mathwhiz_goedel_dataset.py exited with code $LASTEXITCODE" }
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

# 3. Run QLoRA SFT -> DPO -> CPU merge -> Q3_K_S GGUF
$env:QLORA_16GB = "1"
$env:MODEL_NAME = $ModelName
$env:BASE_MODEL = $BaseModel
$env:GGUF_QUANT_TYPE = $QuantType
$env:DATA_DIR = Join-Path $HiveDir "memory\training"
$env:STAGE_WORK_DIR = $WorkDir
$env:OUT_MERGED = $OutMerged
$env:OUT_GGUF = $OutGguf
$env:SFT_EPOCHS = "1.0"
$env:SFT_LR = "1.5e-5"
$env:DPO_EPOCHS = "1.0"
$env:DPO_LR = "1.5e-6"
$env:DPO_BETA = "0.25"
$env:RESUME_STAGES = "1"
$env:GGUF_DELETE_MERGED_AFTER_CONVERT = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONWARNINGS = "ignore::FutureWarning"
$env:TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL = "1"
$env:PYTORCH_HIP_ALLOC_CONF = "expandable_segments:True"
$env:TOKENIZERS_PARALLELISM = "false"

$logPath = Join-Path $LogsDir "train_goedel_win_$(Get-Date -Format 'yyyyMMdd_HHmmss').log"
Write-Host "[3/4] Running SFT + DPO QLoRA on RX 9060 XT (log: $logPath)..." -ForegroundColor Yellow

Push-Location $HiveDir
$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
try {
    & $VenvPy -u "train_mathwhiz_goedel.py" --qlora-16gb 2>&1 | Tee-Object -FilePath $logPath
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

# 4. Import into Ollama side-by-side as goedel-prover-8b-v2
$modelfilePath = Join-Path $ModelsDir "Modelfile.$ModelName"
$ollamaExe = Get-Command ollama -ErrorAction SilentlyContinue
if (-not $ollamaExe) {
    $cand = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"
    if (Test-Path $cand) { $ollamaExe = @{ Source = $cand } }
}
if ($ollamaExe -and (Test-Path $modelfilePath)) {
    Write-Host "[4/4] Importing $ModelName into Ollama (side-by-side with base goedel-prover-8b)..." -ForegroundColor Yellow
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
        if ($startedTemp -and -not $ResumeBotsAfter) {
            Stop-Process -Name "ollama" -Force -ErrorAction SilentlyContinue
        }
    }
}

if ($ResumeBotsAfter) {
    $startScript = Join-Path $ScriptDir "Start_Bots.ps1"
    if (Test-Path $startScript) {
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $startScript
    }
}

Write-Host "=== MathWhiz Goedel-Prover-V2-8B Fine-Tune Complete! ($ModelName in Ollama) ===" -ForegroundColor Green
