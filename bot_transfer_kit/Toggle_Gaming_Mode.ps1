<#
.SYNOPSIS
    One-click toggle between Gaming Mode (bots stopped, VRAM free) and Active Bots Mode.
#>
[CmdletBinding()]
param([switch]$DryRun)

$active = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
    ($_.CommandLine -and ($_.CommandLine -match "api_server:app|math_whiz\.cli")) -or
    ($_.Name -in @("ollama.exe", "ollama app.exe", "ollama_llama_server.exe", "llama-server.exe"))
}

if ($active) {
    Write-Host "Detected active bots/Ollama -> switching to GAMING MODE (stopping bots)..." -ForegroundColor Yellow
    & (Join-Path $PSScriptRoot "Stop_Bots_For_Gaming.ps1") -DryRun:$DryRun
} else {
    Write-Host "No active bots detected -> RESUMING BOTS..." -ForegroundColor Green
    & (Join-Path $PSScriptRoot "Start_Bots.ps1") -DryRun:$DryRun
}
