param(
    [ValidateSet("gui", "on", "off", "toggle", "status")]
    [string]$Action = "gui"
)

$ErrorActionPreference = "SilentlyContinue"
$StateFile = Join-Path $PSScriptRoot "memory\focus_mode_state.json"
$StartScript = Join-Path $PSScriptRoot "start_local_ai.ps1"

# Heavy user apps to close in Dedicated Mode (never touches Windows core, Tailscale, Ollama, or ScienceBot)
$AppsToClose = @(
    "chrome", "msedge", "firefox", "brave", "opera",
    "Discord", "Spotify", "steam", "steamwebhelper", "EpicGamesLauncher",
    "obs64", "vlc", "Teams", "ms-teams", "Slack", "OneDrive", "PhoneExperienceHost"
)

function Get-FocusState {
    if (Test-Path $StateFile) {
        try {
            return (Get-Content $StateFile -Raw | ConvertFrom-Json)
        } catch {}
    }
    return [PSCustomObject]@{ active = $false; prev_plan = "" }
}

function Save-FocusState($obj) {
    $dir = Split-Path $StateFile -Parent
    if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    $obj | ConvertTo-Json | Set-Content -Path $StateFile -Encoding UTF8
}

function Set-SciencePriority([string]$Level) {
    Get-Process ollama -ErrorAction SilentlyContinue | ForEach-Object {
        try { $_.PriorityClass = $Level } catch {}
    }
    Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
        Where-Object { $_.CommandLine -like "*uvicorn*api_server*" } |
        ForEach-Object {
            $p = Get-Process -Id $_.ProcessId -ErrorAction SilentlyContinue
            if ($p) { try { $p.PriorityClass = $Level } catch {} }
        }
}

function Enable-DedicatedMode {
    $cur = Get-FocusState
    $activeLine = (powercfg /getactivescheme) 2>$null
    $prevGuid = ""
    if ($activeLine -match "([0-9a-fA-F-]{36})") { $prevGuid = $Matches[1] }

    # High Performance power plan + prevent AC sleep
    powercfg /setactive 8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c 2>$null | Out-Null
    powercfg /change standby-timeout-ac 0 2>$null | Out-Null
    powercfg /change hibernate-timeout-ac 0 2>$null | Out-Null

    # Close heavy non-essential user programs cleanly
    $closed = @()
    foreach ($name in $AppsToClose) {
        $procs = Get-Process -Name $name -ErrorAction SilentlyContinue
        if ($procs) {
            $procs | Stop-Process -Force -ErrorAction SilentlyContinue
            $closed += $name
        }
    }

    # Ensure Ollama + ScienceBot are running and boost priority
    if (Test-Path $StartScript) {
        & $StartScript
    }
    Start-Sleep -Seconds 1
    Set-SciencePriority "AboveNormal"

    Save-FocusState ([PSCustomObject]@{
        active = $true
        prev_plan = if ($cur.prev_plan) { $cur.prev_plan } else { $prevGuid }
        closed_apps = $closed
        updated_at = (Get-Date).ToString("o")
    })
    return "Dedicated Mode ON (closed: $(if ($closed.Count) { ($closed | Select-Object -Unique) -join ', ' } else { 'none' }))"
}

function Disable-DedicatedMode([bool]$StopBot = $false) {
    $cur = Get-FocusState
    if ($cur.prev_plan) {
        powercfg /setactive $cur.prev_plan 2>$null | Out-Null
    } else {
        # Balanced fallback
        powercfg /setactive 381b4222-f694-41f0-9685-ff5bb260df2e 2>$null | Out-Null
    }
    Set-SciencePriority "Normal"

    if ($StopBot) {
        Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
            Where-Object { $_.CommandLine -like "*uvicorn*api_server*" } |
            ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
        Get-Process ollama -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    }

    Save-FocusState ([PSCustomObject]@{
        active = $false
        prev_plan = ""
        updated_at = (Get-Date).ToString("o")
    })
    return $(if ($StopBot) { "Returned to Normal Windows (ScienceBot + Ollama stopped)" } else { "Normal Windows Mode restored (ScienceBot still running in background)" })
}

switch ($Action) {
    "status" {
        $st = Get-FocusState
        Write-Output "DEDICATED_MODE=$($st.active)"
        exit 0
    }
    "on" {
        Write-Output (Enable-DedicatedMode)
        exit 0
    }
    "off" {
        Write-Output (Disable-DedicatedMode $false)
        exit 0
    }
    "toggle" {
        $st = Get-FocusState
        if ($st.active) { Write-Output (Disable-DedicatedMode $false) }
        else { Write-Output (Enable-DedicatedMode) }
        exit 0
    }
}

# GUI button mode
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing

$form = New-Object System.Windows.Forms.Form
$form.Text = "ScienceBot Mode"
$form.Size = New-Object System.Drawing.Size(360, 235)
$form.StartPosition = "CenterScreen"
$form.FormBorderStyle = "FixedDialog"
$form.MaximizeBox = $false
$form.BackColor = [System.Drawing.Color]::FromArgb(15, 23, 42)
$form.ForeColor = [System.Drawing.Color]::FromArgb(226, 232, 240)

$lbl = New-Object System.Windows.Forms.Label
$lbl.Location = New-Object System.Drawing.Point(18, 16)
$lbl.Size = New-Object System.Drawing.Size(310, 42)
$lbl.Font = New-Object System.Drawing.Font("Segoe UI", 9.5)
$form.Controls.Add($lbl)

$btnToggle = New-Object System.Windows.Forms.Button
$btnToggle.Location = New-Object System.Drawing.Point(18, 66)
$btnToggle.Size = New-Object System.Drawing.Size(310, 44)
$btnToggle.FlatStyle = "Flat"
$btnToggle.Font = New-Object System.Drawing.Font("Segoe UI", 10, [System.Drawing.FontStyle]::Bold)
$form.Controls.Add($btnToggle)

$btnStop = New-Object System.Windows.Forms.Button
$btnStop.Text = "Stop ScienceBot & Return to Windows"
$btnStop.Location = New-Object System.Drawing.Point(18, 122)
$btnStop.Size = New-Object System.Drawing.Size(310, 38)
$btnStop.FlatStyle = "Flat"
$btnStop.BackColor = [System.Drawing.Color]::FromArgb(51, 65, 85)
$btnStop.ForeColor = [System.Drawing.Color]::White
$btnStop.Font = New-Object System.Drawing.Font("Segoe UI", 9.5)
$form.Controls.Add($btnStop)

function Refresh-Ui {
    $st = Get-FocusState
    if ($st.active) {
        $lbl.Text = "Status: DEDICATED MODE ACTIVE`nOther apps closed, High Performance & AboveNormal priority."
        $btnToggle.Text = "Exit Dedicated Mode (Keep Bot Running)"
        $btnToggle.BackColor = [System.Drawing.Color]::FromArgb(234, 179, 8)
        $btnToggle.ForeColor = [System.Drawing.Color]::Black
    } else {
        $lbl.Text = "Status: NORMAL WINDOWS MODE`nClick below to close background apps for ScienceBot."
        $btnToggle.Text = "Enter ScienceBot Dedicated Mode"
        $btnToggle.BackColor = [System.Drawing.Color]::FromArgb(34, 197, 94)
        $btnToggle.ForeColor = [System.Drawing.Color]::Black
    }
}

$btnToggle.Add_Click({
    $st = Get-FocusState
    if ($st.active) { $msg = Disable-DedicatedMode $false }
    else { $msg = Enable-DedicatedMode }
    Refresh-Ui
    [System.Windows.Forms.MessageBox]::Show($msg, "ScienceBot Mode") | Out-Null
})

$btnStop.Add_Click({
    $msg = Disable-DedicatedMode $true
    Refresh-Ui
    [System.Windows.Forms.MessageBox]::Show($msg, "ScienceBot Mode") | Out-Null
})

Refresh-Ui
[void]$form.ShowDialog()

