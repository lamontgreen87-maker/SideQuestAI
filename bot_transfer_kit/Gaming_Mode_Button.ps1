<#
.SYNOPSIS
    Desktop Gaming Mode Button Widget — sleek dark WinForms one-click toggle for the 4-Brain Cluster.
    Shows live status for Ollama (VRAM), Lawrence (:8000), MathBot (:8765), HorizonBot, and LocalGravity (:8420).
#>
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
[System.Windows.Forms.Application]::EnableVisualStyles()

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$StopScript = Join-Path $ScriptDir "Stop_Bots_For_Gaming.ps1"
$StartScript = Join-Path $ScriptDir "Start_Bots.ps1"

function Get-ClusterState {
    $procs = @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue)
    $ollama = @($procs | Where-Object { $_.Name -in @("ollama.exe", "ollama app.exe", "ollama_llama_server.exe", "llama-server.exe") }).Count -gt 0
    $lawrence = @($procs | Where-Object { $_.CommandLine -and $_.CommandLine -match "api_server:app" -and $_.CommandLine -notmatch "Gaming_Mode|Start_Bots|Stop_Bots" }).Count -gt 0
    $mathbot = @($procs | Where-Object { $_.CommandLine -and $_.CommandLine -match "math_whiz\.cli|MATH_WHIZ_WATCHDOG_ACTIVE" -and $_.CommandLine -notmatch "Gaming_Mode|Start_Bots|Stop_Bots" }).Count -gt 0
    $horizon = @($procs | Where-Object { $_.CommandLine -and $_.CommandLine -match "blackhole_v100_platform\.py" -and $_.CommandLine -notmatch "Gaming_Mode|Start_Bots|Stop_Bots" }).Count -gt 0
    $localg = @($procs | Where-Object { $_.CommandLine -and $_.CommandLine -match "run\.py.*8420" -and $_.CommandLine -notmatch "Gaming_Mode|Start_Bots|Stop_Bots" }).Count -gt 0
    $anyHeavy = ($ollama -or $lawrence -or $mathbot -or $horizon)
    return @{
        Ollama = $ollama
        Lawrence = $lawrence
        MathBot = $mathbot
        Horizon = $horizon
        LocalGravity = $localg
        GamingMode = (-not $anyHeavy)
    }
}

# Build dark floating desktop widget
$form = New-Object System.Windows.Forms.Form
$form.Text = "Gaming Mode Control"
$form.Size = New-Object System.Drawing.Size(340, 250)
$form.FormBorderStyle = "FixedDialog"
$form.MaximizeBox = $false
$form.StartPosition = "Manual"
$wa = [System.Windows.Forms.Screen]::PrimaryScreen.WorkingArea
$form.Location = New-Object System.Drawing.Point(($wa.Right - 360), ($wa.Bottom - 270))
$form.BackColor = [System.Drawing.Color]::FromArgb(13, 19, 34)
$form.ForeColor = [System.Drawing.Color]::FromArgb(226, 232, 240)
$form.TopMost = $true

$titleLbl = New-Object System.Windows.Forms.Label
$titleLbl.Text = "SideQuestAI Cluster · Gaming Mode"
$titleLbl.Font = New-Object System.Drawing.Font("Segoe UI", 10.5, [System.Drawing.FontStyle]::Bold)
$titleLbl.ForeColor = [System.Drawing.Color]::FromArgb(186, 230, 253)
$titleLbl.Location = New-Object System.Drawing.Point(16, 12)
$titleLbl.Size = New-Object System.Drawing.Size(300, 22)
$form.Controls.Add($titleLbl)

$statusLbl = New-Object System.Windows.Forms.Label
$statusLbl.Text = "Checking cluster status..."
$statusLbl.Font = New-Object System.Drawing.Font("Segoe UI", 8.5)
$statusLbl.ForeColor = [System.Drawing.Color]::FromArgb(148, 163, 184)
$statusLbl.Location = New-Object System.Drawing.Point(16, 36)
$statusLbl.Size = New-Object System.Drawing.Size(300, 20)
$form.Controls.Add($statusLbl)

$toggleBtn = New-Object System.Windows.Forms.Button
$toggleBtn.Location = New-Object System.Drawing.Point(16, 66)
$toggleBtn.Size = New-Object System.Drawing.Size(294, 56)
$toggleBtn.Font = New-Object System.Drawing.Font("Segoe UI", 12, [System.Drawing.FontStyle]::Bold)
$toggleBtn.FlatStyle = "Flat"
$toggleBtn.FlatAppearance.BorderSize = 2
$toggleBtn.Cursor = [System.Windows.Forms.Cursors]::Hand
$form.Controls.Add($toggleBtn)

$detailsLbl = New-Object System.Windows.Forms.Label
$detailsLbl.Font = New-Object System.Drawing.Font("Consolas", 8.5)
$detailsLbl.ForeColor = [System.Drawing.Color]::FromArgb(203, 213, 225)
$detailsLbl.Location = New-Object System.Drawing.Point(16, 132)
$detailsLbl.Size = New-Object System.Drawing.Size(300, 52)
$form.Controls.Add($detailsLbl)

$topCheck = New-Object System.Windows.Forms.CheckBox
$topCheck.Text = "Keep window on top"
$topCheck.Checked = $true
$topCheck.Font = New-Object System.Drawing.Font("Segoe UI", 8.5)
$topCheck.ForeColor = [System.Drawing.Color]::FromArgb(148, 163, 184)
$topCheck.Location = New-Object System.Drawing.Point(16, 188)
$topCheck.Size = New-Object System.Drawing.Size(160, 22)
$topCheck.Add_CheckedChanged({ $form.TopMost = $topCheck.Checked })
$form.Controls.Add($topCheck)

$refreshBtn = New-Object System.Windows.Forms.Button
$refreshBtn.Text = "Refresh"
$refreshBtn.Font = New-Object System.Drawing.Font("Segoe UI", 8.5)
$refreshBtn.FlatStyle = "Flat"
$refreshBtn.BackColor = [System.Drawing.Color]::FromArgb(30, 41, 59)
$refreshBtn.ForeColor = [System.Drawing.Color]::FromArgb(226, 232, 240)
$refreshBtn.FlatAppearance.BorderColor = [System.Drawing.Color]::FromArgb(71, 85, 105)
$refreshBtn.Location = New-Object System.Drawing.Point(230, 185)
$refreshBtn.Size = New-Object System.Drawing.Size(80, 26)
$form.Controls.Add($refreshBtn)

$script:isBusy = $false
$script:currentGamingMode = $false

function Update-UI {
    if ($script:isBusy) { return }
    $st = Get-ClusterState
    $script:currentGamingMode = $st.GamingMode
    $mark = { param($on) if ($on) { "ON " } else { "OFF" } }
    $detailsLbl.Text = (
        "Ollama VRAM : $(& $mark $st.Ollama)   |  Lawrence :8000 : $(& $mark $st.Lawrence)`r`n" +
        "MathBot 8W  : $(& $mark $st.MathBot)   |  HorizonBot    : $(& $mark $st.Horizon)`r`n" +
        "LocalGravity: $(& $mark $st.LocalGravity)   |  RX 9060 XT 16GB"
    )
    if ($st.GamingMode) {
        $statusLbl.Text = "GAMING MODE ON — GPU VRAM & CPU are 100% free!"
        $statusLbl.ForeColor = [System.Drawing.Color]::FromArgb(74, 222, 128)
        $toggleBtn.Text = "RESUME ALL BOTS"
        $toggleBtn.BackColor = [System.Drawing.Color]::FromArgb(21, 128, 61)
        $toggleBtn.ForeColor = [System.Drawing.Color]::White
        $toggleBtn.FlatAppearance.BorderColor = [System.Drawing.Color]::FromArgb(74, 222, 128)
    } else {
        $statusLbl.Text = "BOTS ACTIVE — click below to free GPU & CPU for gaming."
        $statusLbl.ForeColor = [System.Drawing.Color]::FromArgb(251, 191, 36)
        $toggleBtn.Text = "ENABLE GAMING MODE"
        $toggleBtn.BackColor = [System.Drawing.Color]::FromArgb(124, 58, 237)
        $toggleBtn.ForeColor = [System.Drawing.Color]::White
        $toggleBtn.FlatAppearance.BorderColor = [System.Drawing.Color]::FromArgb(192, 132, 252)
    }
}

$toggleBtn.Add_Click({
    if ($script:isBusy) { return }
    $script:isBusy = $true
    $toggleBtn.Enabled = $false
    if ($script:currentGamingMode) {
        $toggleBtn.Text = "Starting Cluster..."
        $statusLbl.Text = "Launching Ollama, Lawrence, MathBot & HorizonBot..."
        $form.Refresh()
        try { & $StartScript | Out-Null } catch {}
    } else {
        $toggleBtn.Text = "Freeing GPU & CPU..."
        $statusLbl.Text = "Stopping bots & unloading Ollama VRAM..."
        $form.Refresh()
        try { & $StopScript | Out-Null } catch {}
    }
    $script:isBusy = $false
    $toggleBtn.Enabled = $true
    Update-UI
})

$refreshBtn.Add_Click({ Update-UI })

$timer = New-Object System.Windows.Forms.Timer
$timer.Interval = 4000
$timer.Add_Tick({ Update-UI })
$timer.Start()

Update-UI
[void]$form.ShowDialog()
