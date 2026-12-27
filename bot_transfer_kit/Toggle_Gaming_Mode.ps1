<#
.SYNOPSIS
    One-click toggle between Gaming Mode (bots stopped, VRAM + CPU free) and Active Bots Mode.
#>
[CmdletBinding()]
param([switch]$DryRun)

$active = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
    ($_.CommandLine -and ($_.CommandLine -match "api_server:app|math_whiz\.cli|MATH_WHIZ_WATCHDOG_ACTIVE|blackhole_v100_platform\.py") -and ($_.CommandLine -notmatch "Toggle_Gaming_Mode|Gaming_Mode_Button|Stop_Bots_For_Gaming|Start_Bots")) -or
    ($_.Name -in @("ollama.exe", "ollama app.exe", "ollama_llama_server.exe", "llama-server.exe"))
}

if ($active) {
    Write-Host "Detected active cluster -> switching to GAMING MODE (freeing GPU VRAM & CPU)..." -ForegroundColor Yellow
    & (Join-Path $PSScriptRoot "Stop_Bots_For_Gaming.ps1") -DryRun:$DryRun
} else {
    Write-Host "Cluster paused -> RESUMING ALL BOTS..." -ForegroundColor Green
    & (Join-Path $PSScriptRoot "Start_Bots.ps1") -DryRun:$DryRun
}
