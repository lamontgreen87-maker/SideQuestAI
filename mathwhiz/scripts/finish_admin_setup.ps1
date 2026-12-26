#Requires -RunAsAdministrator
<#
.SYNOPSIS
Completes the elevated Windows configuration for a bare-bones MathWhiz host:
1. Disables Admin-protected startup Scheduled Tasks (OpenClaw, Clawdbot, Opera GX, AMD).
2. Sets Remote Desktop Services (TermService) to Automatic startup.
3. Unlocks Windows Auto-Sign-In (DevicePasswordLessBuildVersion=0) and optionally sets
   Lamont's Windows password + AutoAdminLogon (required for Phone RDP at boot).
4. Optionally stops and disables third-party background services (RAV/Reason, McAfee, etc.).
#>
$ErrorActionPreference = "Continue"

function Disable-ElevatedTasks {
    $tasks = @(
        "OpenClaw Gateway",
        "Clawdbot Gateway",
        "Opera GX scheduled assistant Autoupdate 1787871889",
        "Opera GX scheduled Autoupdate 1787871885",
        "AMDInstallLauncher",
        "AMDLinkUpdate"
    )
    foreach ($name in $tasks) {
        try {
            $t = Get-ScheduledTask -TaskName $name -ErrorAction Stop
            Disable-ScheduledTask -InputObject $t -ErrorAction Stop | Out-Null
            Write-Host "[OK] Disabled task: $name"
        } catch {
            Write-Host "[SKIP] $name : $($_.Exception.Message)"
        }
    }
}

function Enable-RemoteDesktopAtBoot {
    try {
        Set-Service -Name "TermService" -StartupType Automatic -ErrorAction Stop
        Start-Service -Name "TermService" -ErrorAction SilentlyContinue
        Write-Host "[OK] TermService set to Automatic and running."
    } catch {
        Write-Host "[WARN] TermService update failed: $($_.Exception.Message)"
    }
}

function Configure-AutoSignIn {
    $pwLessKey = "HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion\PasswordLess\Device"
    if (Test-Path $pwLessKey) {
        Set-ItemProperty -Path $pwLessKey -Name "DevicePasswordLessBuildVersion" -Value 0 -Type DWord
        Write-Host "[OK] Set DevicePasswordLessBuildVersion = 0."
    }

    $answer = Read-Host "Set/update Windows password for 'Lamont' and enable Auto-Sign-In now? (y/N)"
    if ($answer -notmatch '^(y|yes)$') {
        Write-Host "[INFO] Skipped password/AutoAdminLogon. You can run 'netplwiz' manually anytime."
        return
    }

    $sec1 = Read-Host "Enter Windows password for Lamont (cannot be blank for Phone RDP)" -AsSecureString
    $sec2 = Read-Host "Confirm Windows password" -AsSecureString
    $b1 = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($sec1)
    $b2 = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($sec2)
    try {
        $p1 = [Runtime.InteropServices.Marshal]::PtrToStringAuto($b1)
        $p2 = [Runtime.InteropServices.Marshal]::PtrToStringAuto($b2)
        if ([string]::IsNullOrEmpty($p1)) {
            Write-Host "[ERR] Password cannot be empty; RDP blocks blank passwords (LimitBlankPasswordUse=1)."
            return
        }
        if ($p1 -cne $p2) {
            Write-Host "[ERR] Passwords did not match; Auto-Sign-In not updated."
            return
        }

        Set-LocalUser -Name "Lamont" -Password $sec1 -ErrorAction Stop
        $winlogon = "HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion\Winlogon"
        Set-ItemProperty -Path $winlogon -Name "AutoAdminLogon" -Value "1"
        Set-ItemProperty -Path $winlogon -Name "DefaultDomainName" -Value $env:COMPUTERNAME
        Set-ItemProperty -Path $winlogon -Name "DefaultUserName" -Value "Lamont"
        Set-ItemProperty -Path $winlogon -Name "DefaultPassword" -Value $p1
        Write-Host "[OK] Password updated for Lamont and Auto-Sign-In enabled for next reboot."
        Write-Host "     (Note: To encrypt DefaultPassword via LSA instead of Winlogon registry, run Microsoft Sysinternals Autologon or 'netplwiz' after reboot.)"
    } finally {
        [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($b1)
        [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($b2)
        Remove-Variable p1, p2 -ErrorAction SilentlyContinue
    }
}

function Disable-BloatServices {
    $answer = Read-Host "Stop and disable third-party services (RAV/Reason Security+VPN, McAfee WebAdvisor, Hasleo, Lenovo Smart, PostgreSQL 18)? (y/N)"
    if ($answer -notmatch '^(y|yes)$') {
        Write-Host "[INFO] Left third-party services untouched."
        return
    }

    $services = @(
        "McAfee WebAdvisor",
        "rsClientSvc", "rsDNSResolver", "rsDNSSvc", "rsEDRSvc",
        "rsEngineSvc", "rsWSC", "rsSyncSvc", "rsVPNSvc",
        "HasleoBackupSuiteService", "HasleoDiskCloneService",
        "LmsaWindowsService",
        "postgresql-x64-18"
    )
    foreach ($svc in $services) {
        $found = Get-Service -Name $svc -ErrorAction SilentlyContinue
        if (-not $found) { continue }
        try {
            Stop-Service -Name $svc -Force -ErrorAction SilentlyContinue
            Set-Service -Name $svc -StartupType Disabled -ErrorAction Stop
            Write-Host "[OK] Disabled service: $svc"
        } catch {
            Write-Host "[SKIP] $svc : $($_.Exception.Message)"
        }
    }
}

Write-Host "=== MathWhiz Bare-Bones Windows Admin Setup ==="
Disable-ElevatedTasks
Enable-RemoteDesktopAtBoot
Disable-BloatServices
Configure-AutoSignIn
Write-Host "=== Done. ==="
