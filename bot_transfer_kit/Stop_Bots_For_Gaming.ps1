<#
.SYNOPSIS
    Stops Lawrence/ScienceBot (:8000), MathBot Arena (:8765 + watchdog + Lean workers),
    HorizonBot (CPU FP64), and unloads/stops Ollama so 100% of RX 9060 XT 16GB VRAM
    and all CPU cores are completely free for gaming.
    Keeps LocalGravity (:8420) lightweight unless -StopLocalGravity is passed.
#>
[CmdletBinding()]
param(
    [switch]$KeepOllamaDaemon,
    [switch]$StopLocalGravity,
    [switch]$DryRun,
    [string]$OllamaUrl = "http://127.0.0.1:11434"
)

$ErrorActionPreference = "Continue"

function Get-WatchdogAndBotProcesses {
    $patterns = @(
        "MATH_WHIZ_WATCHDOG_ACTIVE",
        "start_arena\.ps1",
        "math_whiz\.cli",
        "math_whiz",
        "api_server:app",
        "uvicorn.*hive_mind",
        "science_bot\.py",
        "blackhole_v100_platform\.py"
    )
    if ($StopLocalGravity) {
        $patterns += "run\.py.*8420"
    }
    # Kill watchdogs FIRST so they cannot respawn MathBot while we stop it!
    $all = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
        $cmd = $_.CommandLine
        if (-not $cmd) { return $false }
        if ($cmd -match "Stop_Bots_For_Gaming|Toggle_Gaming_Mode|Gaming_Mode_Button|Start_Bots|pytest") { return $false }
        foreach ($pat in $patterns) {
            if ($cmd -match $pat) { return $true }
        }
        return $false
    }
    return @($all | Sort-Object { if ($_.CommandLine -match "WATCHDOG|start_arena") { 0 } else { 1 } })
}

Write-Host "=== Gaming Mode: Stopping Cluster & Freeing RX 9060 XT VRAM + CPU ===" -ForegroundColor Cyan

# 1. Stop Watchdogs, Lawrence (:8000), MathBot (:8765), and HorizonBot
$botProcs = @(Get-WatchdogAndBotProcesses)
if ($botProcs.Count -eq 0) {
    Write-Host "[1/4] No active cluster bot processes found." -ForegroundColor DarkGray
} else {
    foreach ($p in $botProcs) {
        $snip = if ($p.CommandLine) { $p.CommandLine.Substring(0, [Math]::Min(90, $p.CommandLine.Length)) } else { $p.Name }
        if ($DryRun) {
            Write-Host "[DRY-RUN] Would stop PID $($p.ProcessId) ($($p.Name)): $snip" -ForegroundColor Yellow
        } else {
            Write-Host "[1/4] Stopping PID $($p.ProcessId) ($($p.Name)): $snip" -ForegroundColor Yellow
            Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue
        }
    }
}

# 2. Stop any stray Lean 4 / Lake solver workers spawned by MathBot
$leanProcs = @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -in @("lean", "lake") })
if ($leanProcs.Count -eq 0) {
    Write-Host "[2/4] No active Lean/Lake prover workers." -ForegroundColor DarkGray
} else {
    foreach ($lp in $leanProcs) {
        if ($DryRun) {
            Write-Host "[DRY-RUN] Would stop $($lp.ProcessName) (PID $($lp.Id))" -ForegroundColor Yellow
        } else {
            Write-Host "[2/4] Stopping $($lp.ProcessName) (PID $($lp.Id))..." -ForegroundColor Yellow
            Stop-Process -Id $lp.Id -Force -ErrorAction SilentlyContinue
        }
    }
}

# 3. Gracefully unload all loaded Ollama models from RX 9060 XT VRAM immediately (keep_alive = 0)
$psUrl = "$($OllamaUrl.TrimEnd('/'))/api/ps"
$genUrl = "$($OllamaUrl.TrimEnd('/'))/api/generate"
try {
    $psResp = Invoke-RestMethod -Uri $psUrl -Method Get -TimeoutSec 3 -ErrorAction Stop
    $models = @($psResp.models)
    if ($models.Count -eq 0) {
        Write-Host "[3/4] Ollama reports 0 models loaded in VRAM." -ForegroundColor DarkGray
    } else {
        foreach ($m in $models) {
            $mName = $m.name
            if ($DryRun) {
                Write-Host "[DRY-RUN] Would unload Ollama model '$mName' from VRAM." -ForegroundColor Yellow
            } else {
                Write-Host "[3/4] Unloading '$mName' from VRAM..." -ForegroundColor Yellow
                $body = (@{ model = $mName; prompt = ""; keep_alive = 0 } | ConvertTo-Json -Compress)
                try {
                    Invoke-RestMethod -Uri $genUrl -Method Post -ContentType "application/json" -Body $body -TimeoutSec 5 | Out-Null
                } catch {}
            }
        }
    }
} catch {
    Write-Host "[3/4] Ollama API not reachable on $OllamaUrl (already stopped)." -ForegroundColor DarkGray
}

# 4. Stop Ollama daemon / tray / llama-server runners unless -KeepOllamaDaemon is set
if ($KeepOllamaDaemon) {
    Write-Host "[4/4] Keeping Ollama daemon running (-KeepOllamaDaemon)." -ForegroundColor DarkGray
} else {
    $ollamaNames = @("ollama_llama_server", "llama-server", "ollama app", "ollama")
    $oProcs = @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $ollamaNames -contains $_.ProcessName })
    if ($oProcs.Count -eq 0) {
        Write-Host "[4/4] Ollama daemon already stopped." -ForegroundColor DarkGray
    } else {
        foreach ($op in $oProcs) {
            if ($DryRun) {
                Write-Host "[DRY-RUN] Would stop $($op.ProcessName) (PID $($op.Id))" -ForegroundColor Yellow
            } else {
                Write-Host "[4/4] Stopping $($op.ProcessName) (PID $($op.Id))..." -ForegroundColor Yellow
                Stop-Process -Id $op.Id -Force -ErrorAction SilentlyContinue
            }
        }
    }
}

if (-not $DryRun) {
    Start-Sleep -Milliseconds 600
    Write-Host "`n[OK] GAMING MODE ACTIVE - bots paused & RX 9060 XT VRAM + CPU freed. Have fun!" -ForegroundColor Green
}
