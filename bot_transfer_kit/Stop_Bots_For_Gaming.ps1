<#
.SYNOPSIS
    Stops ScienceBot / Lawrence Classroom (:8000), MathWhiz (:8765), and unloads/stops Ollama
    so GPU VRAM, CPU, and RAM are completely free for gaming.
#>
[CmdletBinding()]
param(
    [switch]$KeepOllamaDaemon,
    [switch]$DryRun,
    [string]$OllamaUrl = "http://127.0.0.1:11434"
)

$ErrorActionPreference = "Continue"

function Get-BotProcesses {
    $patterns = @(
        "api_server:app",
        "uvicorn.*hive_mind",
        "science_bot\.py",
        "math_whiz\.cli",
        "math_whiz"
    )
    Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
        $cmd = $_.CommandLine
        $name = $_.Name
        if (-not $cmd -and $name -notin @("ollama.exe", "ollama app.exe", "ollama_llama_server.exe", "llama-server.exe")) {
            return $false
        }
        foreach ($pat in $patterns) {
            if ($cmd -match $pat -and $cmd -notmatch "Stop_Bots_For_Gaming|Toggle_Gaming_Mode|pytest") {
                return $true
            }
        }
        return $false
    }
}

Write-Host "=== Gaming Mode: Stopping Bots & Freeing GPU VRAM ===" -ForegroundColor Cyan

# 1. Stop ScienceBot / Classroom & MathWhiz worker processes
$botProcs = @(Get-BotProcesses)
if ($botProcs.Count -eq 0) {
    Write-Host "[1/3] No active ScienceBot or MathWhiz processes found." -ForegroundColor DarkGray
} else {
    foreach ($p in $botProcs) {
        $snip = if ($p.CommandLine) { $p.CommandLine.Substring(0, [Math]::Min(90, $p.CommandLine.Length)) } else { $p.Name }
        if ($DryRun) {
            Write-Host "[DRY-RUN] Would stop PID $($p.ProcessId) ($($p.Name)): $snip" -ForegroundColor Yellow
        } else {
            Write-Host "[1/3] Stopping PID $($p.ProcessId) ($($p.Name)): $snip" -ForegroundColor Yellow
            Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue
        }
    }
}

# 2. Gracefully unload all loaded Ollama models from VRAM immediately (keep_alive = 0)
$psUrl = "$($OllamaUrl.TrimEnd('/'))/api/ps"
$genUrl = "$($OllamaUrl.TrimEnd('/'))/api/generate"
try {
    $psResp = Invoke-RestMethod -Uri $psUrl -Method Get -TimeoutSec 3 -ErrorAction Stop
    $models = @($psResp.models)
    if ($models.Count -eq 0) {
        Write-Host "[2/3] Ollama reports 0 models loaded in VRAM." -ForegroundColor DarkGray
    } else {
        foreach ($m in $models) {
            $mName = $m.name
            if ($DryRun) {
                Write-Host "[DRY-RUN] Would unload Ollama model '$mName' from VRAM." -ForegroundColor Yellow
            } else {
                Write-Host "[2/3] Unloading '$mName' from VRAM..." -ForegroundColor Yellow
                $body = (@{ model = $mName; prompt = ""; keep_alive = 0 } | ConvertTo-Json -Compress)
                try {
                    Invoke-RestMethod -Uri $genUrl -Method Post -ContentType "application/json" -Body $body -TimeoutSec 5 | Out-Null
                } catch {
                    Write-Host "      (Note: unload call returned $_)" -ForegroundColor DarkGray
                }
            }
        }
    }
} catch {
    Write-Host "[2/3] Ollama API not reachable on $OllamaUrl (already stopped)." -ForegroundColor DarkGray
}

# 3. Stop Ollama daemon / tray / llama-server runners unless -KeepOllamaDaemon is set
if ($KeepOllamaDaemon) {
    Write-Host "[3/3] Keeping Ollama daemon running (-KeepOllamaDaemon)." -ForegroundColor DarkGray
} else {
    $ollamaNames = @("ollama_llama_server", "llama-server", "ollama app", "ollama")
    $oProcs = @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $ollamaNames -contains $_.ProcessName })
    if ($oProcs.Count -eq 0) {
        Write-Host "[3/3] Ollama daemon already stopped." -ForegroundColor DarkGray
    } else {
        foreach ($op in $oProcs) {
            if ($DryRun) {
                Write-Host "[DRY-RUN] Would stop $($op.ProcessName) (PID $($op.Id))" -ForegroundColor Yellow
            } else {
                Write-Host "[3/3] Stopping $($op.ProcessName) (PID $($op.Id))..." -ForegroundColor Yellow
                Stop-Process -Id $op.Id -Force -ErrorAction SilentlyContinue
            }
        }
    }
}

if (-not $DryRun) {
    Start-Sleep -Milliseconds 700
    Write-Host "`n[OK] Gaming Mode ACTIVE - bots paused & GPU VRAM freed. Launch your game!" -ForegroundColor Green
}
