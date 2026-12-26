<#
.SYNOPSIS
Register or remove the Windows Scheduled Task `MathWhizAutoPilot` so Math Whiz
automatically resumes after Windows reboots / shutdowns using `pythonw.exe` (windowless).

- Default: registers `-AtLogOn` for the current user (no Admin required).
- `-PreLogin`: registers `-AtStartup` (starts before Windows login; requires elevated Admin shell).
- `-Uninstall`: removes the Scheduled Task.
#>
param(
    [switch]$PreLogin,
    [switch]$Uninstall,
    [switch]$NoStart,
    [string]$BindHost = "0.0.0.0",
    [int]$Port = 8765,
    [int]$Workers = 2
)

$ErrorActionPreference = "Stop"
$TaskName = "MathWhizAutoPilot"
$RootDir = Split-Path -Parent $PSScriptRoot
$RunnerPy = Join-Path $PSScriptRoot "run_autonomous.py"

if ($Uninstall) {
    $existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    if ($existing) {
        Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
        Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
        Write-Host "Removed Scheduled Task '$TaskName'."
    } else {
        Write-Host "Scheduled Task '$TaskName' is not installed."
    }
    exit 0
}

$pyCmd = Get-Command python -ErrorAction SilentlyContinue
$pythonw = if ($pyCmd -and $pyCmd.Source) { Join-Path (Split-Path -Parent $pyCmd.Source) "pythonw.exe" } else { "" }
if (-not $pythonw -or -not (Test-Path $pythonw)) {
    $fallbackPyw = Join-Path $env:LOCALAPPDATA "Programs\Python\Python313\pythonw.exe"
    $pythonw = if (Test-Path $fallbackPyw) { $fallbackPyw } else { "pythonw.exe" }
}

$argLine = "`"$RunnerPy`" --host $BindHost --port $Port --workers $Workers"
$action = New-ScheduledTaskAction -Execute $pythonw -Argument $argLine -WorkingDirectory $RootDir

if ($PreLogin) {
    $isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
    if (-not $isAdmin) {
        throw "-PreLogin requires an elevated Administrator PowerShell prompt. Omit -PreLogin for AtLogOn without Admin."
    }
    $trigger = New-ScheduledTaskTrigger -AtStartup
} else {
    $userAccount = "$env:USERDOMAIN\$env:USERNAME"
    $trigger = New-ScheduledTaskTrigger -AtLogOn -User $userAccount
}

$settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -MultipleInstances IgnoreNew `
    -RestartCount 999 `
    -RestartInterval (New-TimeSpan -Minutes 1)

if ($PreLogin) {
    $principal = New-ScheduledTaskPrincipal -UserId "NT AUTHORITY\SYSTEM" -LogonType ServiceAccount -RunLevel Highest
    Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings -Principal $principal -Force | Out-Null
} else {
    Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings -Force | Out-Null
}

$info = Get-ScheduledTask -TaskName $TaskName
Write-Host "Registered Scheduled Task '$TaskName' (Exec=$pythonw, State=$($info.State), PreLogin=$PreLogin, ExecutionTimeLimit=Unlimited)."

if (-not $NoStart) {
    Start-ScheduledTask -TaskName $TaskName
    Start-Sleep -Seconds 3
    $after = Get-ScheduledTask -TaskName $TaskName
    Write-Host "Started Scheduled Task '$TaskName' (State=$($after.State))."
}
