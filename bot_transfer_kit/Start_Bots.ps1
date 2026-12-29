<#
.SYNOPSIS
    Resumes the full 4-Brain Cluster after gaming:
      1. Tuned Ollama (:11434, 4 co-resident models, flash attn, q8_0 KV cache)
      2. Lawrence + ScienceBot Mk8 + CodeBot 3.0 (:8000, MOLTBOOK_AUTO_POST=0)
      3. MathBot Arena (:8765 with 24/7 auto-reload watchdog & 8 workers / 2x4W)
      4. HorizonBot 24/7 Black Hole FP64 Lab (CPU 0-VRAM)
      5. LocalGravity (:8420) if not already running
#>
[CmdletBinding()]
param(
    [string]$RootDir = "",
    [switch]$SkipOllama,
    [switch]$SkipMathWhiz,
    [switch]$SkipHorizon,
    [switch]$DryRun
)

$ErrorActionPreference = "Continue"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $RootDir) { $RootDir = Split-Path -Parent $ScriptDir }

$HiveDir = Join-Path $RootDir "hive_mind"
$MathDir = Join-Path $RootDir "mathwhiz"
$LogsDir = Join-Path $RootDir "logs"
$AgDir   = "C:\AG clone"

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

# Resolve Python 3.12 explicitly
$py312 = "C:\Users\Administrator\AppData\Local\Programs\Python\Python312\python.exe"
$venvPy = Join-Path $RootDir ".venv\Scripts\python.exe"
$pythonExe = if (Test-Path $py312) { $py312 } elseif (Test-Path $venvPy) { $venvPy } else { (Get-Command python -ErrorAction Stop).Source }

Write-Host "=== Resuming Full 4-Brain Cluster ===" -ForegroundColor Cyan

# 1. Start Tuned Ollama (:11434)
if (-not $SkipOllama) {
    $ollamaUp = $false
    try {
        Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -Method Get -TimeoutSec 2 | Out-Null
        $ollamaUp = $true
    } catch {}

    if ($ollamaUp) {
        Write-Host "[1/5] Ollama already running on :11434." -ForegroundColor DarkGray
    } else {
        $ollamaCmd = Get-Command ollama -ErrorAction SilentlyContinue
        if (-not $ollamaCmd) {
            Write-Host "[1/5] WARNING: 'ollama' not found on PATH." -ForegroundColor Yellow
        } elseif ($DryRun) {
            Write-Host "[DRY-RUN] Would start tuned Ollama (:11434, 4 co-resident models, q8_0 KV, flash attn)" -ForegroundColor Yellow
        } else {
            $env:OLLAMA_HOST = "0.0.0.0:11434"
            $env:OLLAMA_MAX_LOADED_MODELS = "4"
            $env:OLLAMA_NUM_PARALLEL = "2"
            $env:OLLAMA_FLASH_ATTENTION = "1"
            $env:OLLAMA_KV_CACHE_TYPE = "q8_0"
            $env:OLLAMA_KEEP_ALIVE = "24h"
            Write-Host "[1/5] Starting tuned Ollama server on :11434..." -ForegroundColor Yellow
            Start-Process -FilePath $ollamaCmd.Source -ArgumentList "serve" -WindowStyle Hidden `
                -RedirectStandardOutput (Join-Path $LogsDir "ollama.out.log") `
                -RedirectStandardError (Join-Path $LogsDir "ollama.err.log") | Out-Null
            for ($i = 0; $i -lt 20; $i++) {
                Start-Sleep -Milliseconds 400
                try {
                    Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -Method Get -TimeoutSec 1 | Out-Null
                    $ollamaUp = $true
                    break
                } catch {}
            }
            if ($ollamaUp) { Write-Host "      Ollama ready on :11434." -ForegroundColor Green }
            else { Write-Host "      Ollama still warming up." -ForegroundColor Yellow }
        }
    }
}

# 2. Start Lawrence + ScienceBot Mk8 + CodeBot 3.0 (:8000, MOLTBOOK_AUTO_POST=0)
$already8000 = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
    $_.CommandLine -and $_.CommandLine -match "api_server:app"
}
if ($already8000) {
    Write-Host "[2/5] Lawrence + ScienceBot already running on :8000." -ForegroundColor DarkGray
} elseif ($DryRun) {
    Write-Host "[DRY-RUN] Would start Lawrence/ScienceBot (:8000, MOLTBOOK_AUTO_POST=0)" -ForegroundColor Yellow
} else {
    Apply-EnvVarsToCurrentProcess $hiveEnv
    $env:SCIENCE_ENABLED = "1"
    $env:LAWRENCE_ENABLED = "1"
    $env:CODEBOT_ENABLED = "1"
    $env:MOLTBOOK_AUTO_POST = "0"
    $env:MATHWHIZ_BRIDGE_URL = "http://127.0.0.1:8765"
    $env:CODEBOT_FORGE_MODEL = "codebot-3.0-8b"
    $env:CODEBOT_REPAIR_MODEL = "codebot-3.0-8b"
    $env:MOLTBOOK_CRITIC_MODEL = "codebot-3.0-8b"
    $env:OLLAMA_NUM_CTX = "4096"
    Write-Host "[2/5] Starting Lawrence + ScienceBot Mk8 + CodeBot 3.0 (:8000)..." -ForegroundColor Yellow
    Start-Process -FilePath $pythonExe -WorkingDirectory $HiveDir `
        -ArgumentList @("-u", "-m", "uvicorn", "api_server:app", "--host", "0.0.0.0", "--port", "8000") `
        -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $LogsDir "sciencebot.out.log") `
        -RedirectStandardError (Join-Path $LogsDir "sciencebot.err.log") | Out-Null
}

# 3. Start MathBot Arena (:8765) via 24/7 watchdog + start_arena.ps1
if (-not $SkipMathWhiz -and (Test-Path $MathDir)) {
    $already8765 = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
        $_.CommandLine -and $_.CommandLine -match "math_whiz\.cli|MATH_WHIZ_WATCHDOG_ACTIVE"
    }
    if ($already8765) {
        Write-Host "[3/5] MathBot Arena already running on :8765." -ForegroundColor DarkGray
    } elseif ($DryRun) {
        Write-Host "[DRY-RUN] Would start MathBot Arena (:8765) 24/7 watchdog loop" -ForegroundColor Yellow
    } else {
        Apply-EnvVarsToCurrentProcess $mathEnv
        Write-Host "[3/5] Starting MathBot Arena (:8765) with 24/7 watchdog..." -ForegroundColor Yellow
        $wdCmd = "Set-Location '$MathDir'; while (`$true) { `$env:MATH_WHIZ_WATCHDOG_ACTIVE='1'; & powershell.exe -NoProfile -ExecutionPolicy Bypass -File '$MathDir\start_arena.ps1'; Start-Sleep -Seconds 2 }"
        Start-Process -FilePath "powershell.exe" -WorkingDirectory $MathDir `
            -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", $wdCmd) `
            -WindowStyle Hidden | Out-Null
    }
}

# 4. Start HorizonBot 24/7 Black Hole FP64 Lab (CPU 0-VRAM)
if (-not $SkipHorizon -and (Test-Path (Join-Path $HiveDir "blackhole_v100_platform.py"))) {
    $alreadyBH = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
        $_.CommandLine -and $_.CommandLine -match "blackhole_v100_platform\.py"
    }
    if ($alreadyBH) {
        Write-Host "[4/5] HorizonBot Black Hole Lab already running." -ForegroundColor DarkGray
    } elseif ($DryRun) {
        Write-Host "[DRY-RUN] Would start HorizonBot FP64 CPU daemon" -ForegroundColor Yellow
    } else {
        Write-Host "[4/5] Starting HorizonBot 24/7 Black Hole FP64 daemon (CPU 0-VRAM)..." -ForegroundColor Yellow
        Start-Process -FilePath $pythonExe -WorkingDirectory $HiveDir `
            -ArgumentList @("-u", "blackhole_v100_platform.py", "--daemon", "--device", "cpu") `
            -WindowStyle Hidden `
            -RedirectStandardOutput (Join-Path $LogsDir "horizonbot.out.log") `
            -RedirectStandardError (Join-Path $LogsDir "horizonbot.err.log") | Out-Null
    }
}

# 5. Ensure LocalGravity (:8420) is up
if (Test-Path (Join-Path $AgDir "run.py")) {
    $already8420 = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
        $_.CommandLine -and $_.CommandLine -match "run\.py.*8420"
    }
    if ($already8420) {
        Write-Host "[5/5] LocalGravity already running on :8420." -ForegroundColor DarkGray
    } elseif ($DryRun) {
        Write-Host "[DRY-RUN] Would start LocalGravity (:8420)" -ForegroundColor Yellow
    } else {
        Write-Host "[5/5] Starting LocalGravity (:8420)..." -ForegroundColor Yellow
        Start-Process -FilePath $pythonExe -WorkingDirectory $AgDir `
            -ArgumentList @("-u", "run.py", "--host", "0.0.0.0", "--port", "8420") `
            -WindowStyle Hidden `
            -RedirectStandardOutput (Join-Path $LogsDir "localgravity.out.log") `
            -RedirectStandardError (Join-Path $LogsDir "localgravity.err.log") | Out-Null
    }
}

if (-not $DryRun) {
    Start-Sleep -Seconds 2
    Write-Host "`n[OK] 4-Brain Cluster Resumed!" -ForegroundColor Green
}
