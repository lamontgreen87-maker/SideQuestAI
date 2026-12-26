<#
.SYNOPSIS
Manual console launcher for the Math Whiz multi-week autonomous watchdog.
For hidden reboot-persistent execution via Windows Task Scheduler, run `scripts\install_autostart.ps1`.
#>
param(
    [string]$BindHost = "0.0.0.0",
    [int]$Port = 8765,
    [int]$Workers = 2,
    [int]$RestartDelaySec = 5
)

$RootDir = Split-Path -Parent $PSScriptRoot
$RunnerPy = Join-Path $PSScriptRoot "run_autonomous.py"
$PyExe = (Get-Command python -ErrorAction SilentlyContinue).Source
if (-not $PyExe) { $PyExe = "python" }

Set-Location $RootDir
& $PyExe $RunnerPy --host $BindHost --port $Port --workers $Workers --restart-delay $RestartDelaySec
