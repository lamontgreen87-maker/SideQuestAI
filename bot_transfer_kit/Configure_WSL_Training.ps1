<#
.SYNOPSIS
    Configures Windows 11 WSL2 memory/swap (.wslconfig) so 32 GB RAM hosts can merge 8B QLoRA weights,
    verifies Ubuntu 24.04 WSL2 installation, and optionally runs setup_wsl_rocm_training.sh inside WSL2.
#>
[CmdletBinding()]
param(
    [int]$MemoryGB = 24,
    [int]$SwapGB = 16,
    [string]$Distro = "Ubuntu-24.04",
    [switch]$InstallDistro,
    [switch]$InstallRocm,
    [switch]$RunSetup,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$SetupSh = Join-Path $ScriptDir "setup_wsl_rocm_training.sh"
$WslCfgPath = Join-Path $env:USERPROFILE ".wslconfig"

function Convert-ToWslPath([string]$WinPath) {
    $full = [System.IO.Path]::GetFullPath($WinPath)
    if ($full -match '^([A-Za-z]):\\(.*)$') {
        $drv = $Matches[1].ToLowerInvariant()
        $rest = $Matches[2].Replace('\', '/')
        return "/mnt/$drv/$rest"
    }
    return $full.Replace('\', '/')
}

Write-Host "=== WSL2 16 GB GPU / 32 GB RAM Training Config ($Distro) ===" -ForegroundColor Cyan

# 1. Configure %USERPROFILE%\.wslconfig so WSL2 can hold ~16.5 GB CPU bf16 merge (default WSL2 caps at 50% host RAM = 16 GB)
$desiredBlock = @(
    "[wsl2]",
    "memory=${MemoryGB}GB",
    "swap=${SwapGB}GB"
)

if (Test-Path $WslCfgPath) {
    $existing = Get-Content -Path $WslCfgPath -Encoding UTF8
    $lines = [System.Collections.Generic.List[string]]::new()
    $inWsl2 = $false
    $sawWsl2 = $false
    $sawMem = $false
    $sawSwap = $false
    foreach ($ln in $existing) {
        $trim = $ln.Trim()
        if ($trim -match '^\[(.+)\]$') {
            if ($inWsl2 -and -not $sawMem) { $lines.Add("memory=${MemoryGB}GB"); $sawMem = $true }
            if ($inWsl2 -and -not $sawSwap) { $lines.Add("swap=${SwapGB}GB"); $sawSwap = $true }
            $inWsl2 = ($Matches[1].ToLowerInvariant() -eq "wsl2")
            if ($inWsl2) { $sawWsl2 = $true }
            $lines.Add($ln)
            continue
        }
        if ($inWsl2 -and $trim -match '^memory\s*=') {
            $lines.Add("memory=${MemoryGB}GB")
            $sawMem = $true
            continue
        }
        if ($inWsl2 -and $trim -match '^swap\s*=') {
            $lines.Add("swap=${SwapGB}GB")
            $sawSwap = $true
            continue
        }
        $lines.Add($ln)
    }
    if ($inWsl2) {
        if (-not $sawMem) { $lines.Add("memory=${MemoryGB}GB") }
        if (-not $sawSwap) { $lines.Add("swap=${SwapGB}GB") }
    } elseif (-not $sawWsl2) {
        if ($lines.Count -gt 0 -and $lines[$lines.Count - 1].Trim() -ne "") { $lines.Add("") }
        foreach ($d in $desiredBlock) { $lines.Add($d) }
    }
    $newText = ($lines -join "`n") + "`n"
} else {
    $newText = ($desiredBlock -join "`n") + "`n"
}

if ($DryRun) {
    Write-Host "[DRY-RUN] Would ensure $WslCfgPath contains:`n$newText" -ForegroundColor Yellow
} else {
    if (Test-Path $WslCfgPath) {
        Copy-Item -Path $WslCfgPath -Destination "$WslCfgPath.bak" -Force
    }
    [System.IO.File]::WriteAllText($WslCfgPath, $newText, (New-Object System.Text.UTF8Encoding($false)))
    Write-Host "[1/3] Updated $WslCfgPath (memory=${MemoryGB}GB, swap=${SwapGB}GB)." -ForegroundColor Green
}

# 2. Check WSL & distro status
$wslCmd = Get-Command wsl.exe -ErrorAction SilentlyContinue
if (-not $wslCmd) {
    Write-Host "[2/3] wsl.exe not found yet. Enable 'Windows Subsystem for Linux' / run 'wsl --install -d $Distro' as Admin." -ForegroundColor Yellow
    if ($DryRun) { exit 0 }
    exit 1
}

$distrosRaw = ""
try {
    $distrosRaw = (& $wslCmd.Source -l -q 2>$null | Out-String) -replace "`0", ""
} catch {}
$installedList = @($distrosRaw -split "`r?`n" | ForEach-Object { $_.Trim() } | Where-Object { $_ })
$hasDistro = $installedList -contains $Distro

if (-not $hasDistro) {
    Write-Host "[2/3] WSL distro '$Distro' is not installed yet. Installed: $($installedList -join ', ')" -ForegroundColor Yellow
    if ($InstallDistro -and -not $DryRun) {
        Write-Host "      Installing $Distro via wsl --install -d $Distro..." -ForegroundColor Yellow
        & $wslCmd.Source --install -d $Distro
    } elseif ($DryRun) {
        Write-Host "[DRY-RUN] Would prompt/install distro: wsl --install -d $Distro" -ForegroundColor Yellow
    } else {
        Write-Host "      Run in Administrator PowerShell: wsl --install -d $Distro" -ForegroundColor Cyan
    }
} else {
    Write-Host "[2/3] WSL distro '$Distro' is present." -ForegroundColor Green
}

# 3. Optionally execute setup_wsl_rocm_training.sh inside WSL
$wslSetupPath = Convert-ToWslPath $SetupSh
$rocmFlag = if ($InstallRocm) { "--install-rocm" } else { "" }
$bashCmd = "tr -d '\r' < '$wslSetupPath' | bash -s -- $rocmFlag".Trim()

if ($RunSetup -and $hasDistro) {
    if ($DryRun) {
        Write-Host "[DRY-RUN] Would run in ${Distro}: $bashCmd" -ForegroundColor Yellow
    } else {
        Write-Host "[3/3] Restarting WSL cleanly so new .wslconfig takes effect, then running ROCm setup..." -ForegroundColor Yellow
        & $wslCmd.Source --shutdown 2>$null
        & $wslCmd.Source -d $Distro -- bash -lc $bashCmd
    }
} else {
    Write-Host "[3/3] Next command inside $Distro (after installing AMD Adrenalin WSL driver on Windows):" -ForegroundColor Cyan
    Write-Host "      wsl -d $Distro -- bash -lc `"$bashCmd`"" -ForegroundColor White
    if (-not $InstallRocm) {
        Write-Host "      (Add -InstallRocm or '--install-rocm' on first setup if /opt/rocm is not installed yet.)" -ForegroundColor DarkGray
    }
}
