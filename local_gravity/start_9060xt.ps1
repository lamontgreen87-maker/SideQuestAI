<#
.SYNOPSIS
    Starts LocalGravity tuned for RX 9060 XT (16GB) + Tailscale phone remote control.
.PARAMETER Port
    TCP port to bind (default 8420).
.PARAMETER StartOllama
    Starts `ollama serve` minimized with Flash Attention + Q8_0 KV Cache if not already running.
.PARAMETER TailscaleServe
    Exposes LocalGravity over HTTPS on your Tailnet (`tailscale serve --bg <Port>`) for phone PWA install.
.PARAMETER OpenFirewall
    Adds a Windows Firewall inbound rule allowing TCP <Port> (requires Administrator PowerShell).
.PARAMETER Passcode
    Optional custom passcode (otherwise uses/creates the saved passcode in data\auth.json).
#>
param(
    [int]$Port = 8420,
    [switch]$StartOllama,
    [switch]$TailscaleServe,
    [switch]$OpenFirewall,
    [string]$Passcode = ""
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# Optimal Ollama VRAM tuning for AMD Radeon RX 9060 XT 16GB (single-user parallel=1 avoids 4x KV bloat)
$env:OLLAMA_FLASH_ATTENTION = "1"
$env:OLLAMA_KV_CACHE_TYPE   = "q8_0"
$env:OLLAMA_NUM_PARALLEL    = "1"

if ($Passcode) {
    $env:LOCALGRAVITY_PASSCODE = $Passcode
}

if ($OpenFirewall) {
    $ruleName = "LocalGravity TCP $Port"
    $existing = Get-NetFirewallRule -DisplayName $ruleName -ErrorAction SilentlyContinue
    if (-not $existing) {
        Write-Host "Creating Windows Firewall inbound rule for TCP $Port..." -ForegroundColor Yellow
        New-NetFirewallRule -DisplayName $ruleName -Direction Inbound -Protocol TCP -LocalPort $Port -Action Allow | Out-Null
    } else {
        Write-Host "Firewall rule '$ruleName' already exists." -ForegroundColor DarkGray
    }
}

if ($StartOllama) {
    $running = Get-Process -Name "ollama" -ErrorAction SilentlyContinue
    if (-not $running) {
        Write-Host "Starting Ollama server with Flash Attention + Q8 KV Cache..." -ForegroundColor Cyan
        Start-Process -FilePath "ollama" -ArgumentList "serve" -WindowStyle Minimized
        Start-Sleep -Seconds 2
    }
}

if ($TailscaleServe) {
    $tsExe = Get-Command tailscale -ErrorAction SilentlyContinue
    if (-not $tsExe -and (Test-Path "C:\Program Files\Tailscale\tailscale.exe")) {
        $tsExe = "C:\Program Files\Tailscale\tailscale.exe"
    }
    if ($tsExe) {
        Write-Host "Enabling Tailscale HTTPS Serve for port $Port..." -ForegroundColor Cyan
        & $tsExe serve --bg $Port
    } else {
        Write-Host "Tailscale CLI not found; continuing on 0.0.0.0:$Port." -ForegroundColor Yellow
    }
}

Write-Host "Launching LocalGravity on http://0.0.0.0:$Port ..." -ForegroundColor Green
python run.py --host 0.0.0.0 --port $Port
