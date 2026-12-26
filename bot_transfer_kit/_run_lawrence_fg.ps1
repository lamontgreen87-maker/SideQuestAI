$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RootDir = Split-Path -Parent $ScriptDir
$HiveDir = Join-Path $RootDir "hive_mind"

$hiveEnvPath = Join-Path $HiveDir ".env"
if (Test-Path $hiveEnvPath) {
    foreach ($rawLine in (Get-Content -Path $hiveEnvPath -Encoding UTF8)) {
        $line = $rawLine.Trim()
        if (-not $line -or $line.StartsWith("#") -or -not $line.Contains("=")) { continue }
        $idx = $line.IndexOf("=")
        $k = $line.Substring(0, $idx).Trim()
        $v = $line.Substring($idx + 1).Trim().Trim('"').Trim("'")
        if ($k) { [System.Environment]::SetEnvironmentVariable($k, $v, "Process") }
    }
}

if (-not $env:OLLAMA_NUM_PARALLEL) { $env:OLLAMA_NUM_PARALLEL = "1" }
if (-not $env:OLLAMA_MAX_LOADED_MODELS) { $env:OLLAMA_MAX_LOADED_MODELS = "1" }
if (-not $env:OLLAMA_FLASH_ATTENTION) { $env:OLLAMA_FLASH_ATTENTION = "1" }
if (-not $env:OLLAMA_KV_CACHE_TYPE) { $env:OLLAMA_KV_CACHE_TYPE = "q8_0" }
if ($env:OLLAMA_MODELS) {
    $omRoot = [System.IO.Path]::GetPathRoot($env:OLLAMA_MODELS)
    if ($omRoot -and -not (Test-Path $omRoot)) {
        [System.Environment]::SetEnvironmentVariable("OLLAMA_MODELS", $null, "Process")
    }
}
if (-not $env:OLLAMA_MODELS -and (Test-Path "F:\OllamaModels")) { $env:OLLAMA_MODELS = "F:\OllamaModels" }

$ollamaUp = $false
try {
    Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -Method Get -TimeoutSec 2 | Out-Null
    $ollamaUp = $true
} catch {}
if (-not $ollamaUp) {
    $ollamaCmd = Get-Command ollama -ErrorAction SilentlyContinue
    if ($ollamaCmd) {
        Start-Process -FilePath $ollamaCmd.Source -ArgumentList "serve" -WindowStyle Hidden | Out-Null
        Start-Sleep -Seconds 3
    }
}

# Pre-warm CodeBot repair model with keep_alive=24h before 4x ScienceBot workers saturate Ollama
$cbModel = if ($env:CODEBOT_REPAIR_MODEL) { $env:CODEBOT_REPAIR_MODEL } else { "codebot-8b" }
try {
    $warmBody = @{
        model = $cbModel
        messages = @(@{ role = "user"; content = "OK" })
        stream = $false
        keep_alive = "24h"
        options = @{ num_ctx = 3072; num_predict = 4 }
    } | ConvertTo-Json -Depth 4
    Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/chat" -Method Post -ContentType "application/json" -Body $warmBody -TimeoutSec 30 | Out-Null
} catch {}

$venvPy = Join-Path $RootDir ".venv\Scripts\python.exe"
$pythonExe = if (Test-Path $venvPy) { $venvPy } else { (Get-Command python -ErrorAction Stop).Source }
Set-Location $HiveDir
& $pythonExe -u -m uvicorn api_server:app --app-dir $HiveDir --host 0.0.0.0 --port 8000
