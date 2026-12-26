<#
.SYNOPSIS
    Installs ViGEmBus virtual Xbox 360 driver + Python vgamepad so your phone's Backbone One
    appears as a real Xbox 360 XInput controller in Steam, Epic, Xbox, and Windows games.
#>
$ErrorActionPreference = "Stop"

Write-Host "1/2 Installing Python vgamepad package..." -ForegroundColor Cyan
python -m pip install --upgrade vgamepad

Write-Host "`n2/2 Installing ViGEmBus virtual controller driver (if not already present)..." -ForegroundColor Cyan
if (Test-Path "C:\Windows\System32\drivers\ViGEmBus.sys") {
    Write-Host "ViGEmBus driver is already installed!" -ForegroundColor Green
} else {
    $winget = Get-Command winget -ErrorAction SilentlyContinue
    if ($winget) {
        winget install --id Nefarius.ViGEmBus -e --accept-package-agreements --accept-source-agreements
    } else {
        Write-Host "winget not found. Download ViGEmBus_1.22.0_x64_x86_arm64.exe from:" -ForegroundColor Yellow
        Write-Host "https://github.com/nefarius/ViGEmBus/releases/latest" -ForegroundColor Yellow
    }
}

Write-Host "`nDone! Restart LocalGravity and plug your Backbone One into your phone." -ForegroundColor Green
