<#
.SYNOPSIS
    Starts Ollama, ScienceBot + Lawrence Classroom (:8000), and MathWhiz (:8765) after gaming.
#>
[CmdletBinding()]
param(
    [string]$RootDir = "",
    [switch]$SkipOllama,
    [switch]$SkipMathWhiz,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $RootDir) { $RootDir = Split-Path -Parent $ScriptDir }

$HiveDir = Join-Path $RootDir "hive_mind"
$MathDir = Join-Path $RootDir "mathwhiz"
$LogsDir = Join-Path $RootDir "logs"

if (-not (Test-Path $HiveDir)) {
    throw "hive_mind directory not found at: $HiveDir"
}

function Import-DotEnvMap {
    param([string]$Path)
    $map = @{}
    if (-not (Test-Path $Path)) { return $map }
    foreach ($rawLine in (Get-Content -Path $Path -Encoding UTF8)) {
        $line = $rawLine.Trim()
        if (-not $line -or $line.StartsWith("#") -or -not $line.Contains("=")) { continue }
        $idx = $line.IndexOf("=")
        $k = $line.Substring(0, $idx).Trim()
        $v = $line.Substring($idx + 1).Trim().Trim('"').Trim("'")
        if ($k) { $map[$k] = $v }
    }
    return $map
}

function Apply-EnvVarsToCurrentProcess {
    param([hashtable]$EnvMap)
    foreach ($k in $EnvMap.Keys) {
        [System.Environment]::SetEnvironmentVariable($k, $EnvMap[$k], "Process")
    }
}

$hiveEnv = Import-DotEnvMap (Join-Path $HiveDir ".env")
$mathEnv = Import-DotEnvMap (Join-Path $MathDir ".env")

if (-not $DryRun) {
    New-Item -ItemType Directory -Force -Path $LogsDir | Out-Null
}

Write-Host "=== Starting Bots (ScienceBot/Classroom :8000 + MathWhiz :8765) ===" -ForegroundColor Cyan

# 1. Start Ollama if needed
if (-not $SkipOllama) {
    $ollamaUp = $false
    try {
        Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -Method Get -TimeoutSec 2 | Out-Null
        $ollamaUp = $true
    } catch {}

    if ($ollamaUp) {
        Write-Host "[1/3] Ollama already running on :11434." -ForegroundColor DarkGray
    } else {
        $ollamaCmd = Get-Command ollama -ErrorAction SilentlyContinue
        if (-not $ollamaCmd) {
            Write-Host "[1/3] WARNING: 'ollama' not found on PATH; skipping local Ollama startup." -ForegroundColor Yellow
        } elseif ($DryRun) {
            Write-Host "[DRY-RUN] Would start: $($ollamaCmd.Source) serve" -ForegroundColor Yellow
        } else {
            if (-not $env:OLLAMA_NUM_PARALLEL) { $env:OLLAMA_NUM_PARALLEL = "4" }
            if (-not $env:OLLAMA_MAX_LOADED_MODELS) { $env:OLLAMA_MAX_LOADED_MODELS = "3" }
            if (-not $env:OLLAMA_CONTEXT_LENGTH) { $env:OLLAMA_CONTEXT_LENGTH = "8192" }
            if (-not $env:OLLAMA_KEEP_ALIVE) { $env:OLLAMA_KEEP_ALIVE = "24h" }
            foreach ($ok in @("OLLAMA_VULKAN", "OLLAMA_NUM_PARALLEL", "OLLAMA_MAX_LOADED_MODELS", "OLLAMA_FLASH_ATTENTION", "OLLAMA_KV_CACHE_TYPE", "OLLAMA_NUM_CTX", "OLLAMA_MODELS")) {
                if ($hiveEnv.ContainsKey($ok) -and $hiveEnv[$ok]) {
                    if ($ok -eq "OLLAMA_MODELS") {
                        $omRoot = [System.IO.Path]::GetPathRoot($hiveEnv[$ok])
                        if ($omRoot -and -not (Test-Path $omRoot)) { continue }
                    }
                    [System.Environment]::SetEnvironmentVariable($ok, $hiveEnv[$ok], "Process")
                }
            }
            if ($env:OLLAMA_MODELS) {
                $omRoot2 = [System.IO.Path]::GetPathRoot($env:OLLAMA_MODELS)
                if ($omRoot2 -and -not (Test-Path $omRoot2)) {
                    [System.Environment]::SetEnvironmentVariable("OLLAMA_MODELS", $null, "Process")
                }
            }
            if (-not $env:OLLAMA_MODELS -and (Test-Path "F:\OllamaModels")) { $env:OLLAMA_MODELS = "F:\OllamaModels" }
            Write-Host "[1/3] Starting Ollama server..." -ForegroundColor Yellow
            Start-Process -FilePath $ollamaCmd.Source -ArgumentList "serve" -WindowStyle Hidden `
                -RedirectStandardOutput (Join-Path $LogsDir "ollama.out.log") `
                -RedirectStandardError (Join-Path $LogsDir "ollama.err.log") | Out-Null
            for ($i = 0; $i -lt 20; $i++) {
                Start-Sleep -Milliseconds 500
                try {
                    Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -Method Get -TimeoutSec 1 | Out-Null
                    $ollamaUp = $true
                    break
                } catch {}
            }
            if ($ollamaUp) { Write-Host "      Ollama ready on :11434." -ForegroundColor Green }
            else { Write-Host "      Ollama still warming up (check logs\ollama.err.log if it fails)." -ForegroundColor Yellow }
        }
    }
}

# Resolve python (prefer local .venv if present)
$venvPy = Join-Path $RootDir ".venv\Scripts\python.exe"
$pythonExe = if (Test-Path $venvPy) { $venvPy } else { (Get-Command python -ErrorAction Stop).Source }

# 2. Start ScienceBot + Lawrence Classroom (:8000)
$already8000 = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
    $_.CommandLine -and $_.CommandLine -match "api_server:app"
}
if ($already8000) {
    Write-Host "[2/3] Classroom / ScienceBot already running on :8000." -ForegroundColor DarkGray
} elseif ($DryRun) {
    Write-Host "[DRY-RUN] Would start: $pythonExe -u -m uvicorn api_server:app --app-dir `"$HiveDir`" --host 0.0.0.0 --port 8000" -ForegroundColor Yellow
} else {
    Apply-EnvVarsToCurrentProcess $hiveEnv
    Write-Host "[2/3] Starting Classroom + ScienceBot (:8000)..." -ForegroundColor Yellow
    Start-Process -FilePath $pythonExe -WorkingDirectory $HiveDir `
        -ArgumentList @("-u", "-m", "uvicorn", "api_server:app", "--app-dir", $HiveDir, "--host", "0.0.0.0", "--port", "8000") `
        -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $LogsDir "sciencebot.out.log") `
        -RedirectStandardError (Join-Path $LogsDir "sciencebot.err.log") | Out-Null
}

# 3. Start MathWhiz (:8765)
if (-not $SkipMathWhiz -and (Test-Path $MathDir)) {
    $already8765 = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
        $_.CommandLine -and $_.CommandLine -match "math_whiz\.cli"
    }
    if ($already8765) {
        Write-Host "[3/3] MathWhiz already running on :8765." -ForegroundColor DarkGray
    } elseif ($DryRun) {
        Write-Host "[DRY-RUN] Would start: $pythonExe -u -m math_whiz.cli --db `"$MathDir\data\math_whiz.db`" --checkpoints `"$MathDir\checkpoints`" web --host 0.0.0.0 --port 8765 --workers 2" -ForegroundColor Yellow
    } else {
        Apply-EnvVarsToCurrentProcess $mathEnv
        $env:PYTHONPATH = "$HiveDir;$MathDir\src"
        Write-Host "[3/3] Starting MathWhiz (:8765)..." -ForegroundColor Yellow
        $mwProc = Start-Process -FilePath $pythonExe -WorkingDirectory $MathDir `
            -ArgumentList @("-u", "-m", "math_whiz.cli", "--db", (Join-Path $MathDir "data\math_whiz.db"), "--checkpoints", (Join-Path $MathDir "checkpoints"), "web", "--host", "0.0.0.0", "--port", "8765", "--workers", "2") `
            -WindowStyle Hidden -PassThru `
            -RedirectStandardOutput (Join-Path $LogsDir "mathwhiz.out.log") `
            -RedirectStandardError (Join-Path $LogsDir "mathwhiz.err.log")
        try { if ($mwProc) { $mwProc.PriorityClass = "BelowNormal" } } catch {}
    }
}

if (-not $DryRun) {
    Start-Sleep -Seconds 3
    Write-Host "`n[OK] Bots started:" -ForegroundColor Green
    Write-Host "     Classroom UI : http://127.0.0.1:8000/classroom" -ForegroundColor White
    Write-Host "     ScienceBot   : http://127.0.0.1:8000/science" -ForegroundColor White
    Write-Host "     MathWhiz UI  : http://127.0.0.1:8765/" -ForegroundColor White
    Write-Host "     Logs folder  : $LogsDir" -ForegroundColor DarkGray
}
