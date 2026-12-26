<#
.SYNOPSIS
    Installs Node.js + Wrangler, signs into Cloudflare, deploys sidequestai.org,
    and restarts Lawrence/ScienceBot (:8000) so auto-deploy runs on every new discovery.
#>
$ErrorActionPreference = "Stop"

Write-Host "=== SideQuestAI.org Online Deploy Setup ===" -ForegroundColor Cyan

# 1. Install Node.js LTS if missing
$nodeExe = "C:\Program Files\nodejs\node.exe"
if (-not (Get-Command node -ErrorAction SilentlyContinue) -and -not (Test-Path $nodeExe)) {
    Write-Host "[1/5] Installing Node.js LTS via winget..." -ForegroundColor Yellow
    winget install --id OpenJS.NodeJS.LTS -e --source winget --accept-package-agreements --accept-source-agreements
} else {
    Write-Host "[1/5] Node.js already installed." -ForegroundColor Green
}

# Ensure nodejs & npm global bin are on User PATH and current Process PATH
$npmBin = Join-Path $env:APPDATA "npm"
$nodeDir = "C:\Program Files\nodejs"
$userPath = [System.Environment]::GetEnvironmentVariable("Path", "User")
if (-not $userPath) { $userPath = "" }
$changed = $false
foreach ($dir in @($nodeDir, $npmBin)) {
    if ($userPath -notlike "*$dir*") {
        $userPath = "$dir;$userPath"
        $changed = $true
    }
    if ($env:PATH -notlike "*$dir*") {
        $env:PATH = "$dir;$env:PATH"
    }
}
if ($changed) {
    [System.Environment]::SetEnvironmentVariable("Path", $userPath, "User")
}

$npmCmd = Get-Command npm.cmd -ErrorAction SilentlyContinue
if (-not $npmCmd) { $npmCmd = Get-Command npm -ErrorAction Stop }
Write-Host "      Node: $(node --version) | npm: $(& $npmCmd.Source --version)" -ForegroundColor DarkGray

# 2. Install Wrangler globally if missing
$wranglerCmd = Get-Command wrangler.cmd -ErrorAction SilentlyContinue
if (-not $wranglerCmd) { $wranglerCmd = Get-Command wrangler -ErrorAction SilentlyContinue }
if (-not $wranglerCmd) {
    Write-Host "[2/5] Installing Cloudflare Wrangler globally..." -ForegroundColor Yellow
    & $npmCmd.Source install -g wrangler
    $wranglerCmd = Get-Command wrangler.cmd -ErrorAction SilentlyContinue
    if (-not $wranglerCmd) { $wranglerCmd = Get-Command wrangler -ErrorAction Stop }
} else {
    Write-Host "[2/5] Wrangler already installed ($($wranglerCmd.Source))." -ForegroundColor Green
}

# 3. Sign into Cloudflare if not already authenticated
Write-Host "[3/5] Checking Cloudflare authentication..." -ForegroundColor Yellow
$authed = $false
try {
    $who = & $wranglerCmd.Source whoami 2>&1 | Out-String
    if ($LASTEXITCODE -eq 0 -and $who -notmatch "not authenticated|login") {
        $authed = $true
        Write-Host "      Already signed in to Cloudflare." -ForegroundColor Green
    }
} catch {}
if (-not $authed) {
    Write-Host "      Opening browser for Cloudflare Wrangler sign-in (click Allow)..." -ForegroundColor Cyan
    & $wranglerCmd.Source login
    if ($LASTEXITCODE -ne 0) {
        throw "Cloudflare login did not complete. Please re-run and approve login in the browser."
    }
}

# 4. Run an immediate deploy to sidequestai.org
Write-Host "[4/5] Exporting & deploying sidequestai.org now..." -ForegroundColor Yellow
$py = "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe"
if (-not (Test-Path $py)) { $py = (Get-Command python -ErrorAction Stop).Source }
& $py -c "import sys, json; sys.path.insert(0, r'C:\dt\hive_mind'); import export_site; res = export_site.deploy_site(); print(json.dumps({k: v for k, v in res.items() if k != 'stdout'}, indent=2)); print('DEPLOYED=' + str(res.get('deployed')))"
if ($LASTEXITCODE -ne 0) {
    throw "export_site.deploy_site() exited with error code $LASTEXITCODE"
}

# 5. Restart Lawrence/ScienceBot (:8000) so it inherits wrangler/node on PATH
Write-Host "[5/5] Restarting Lawrence / ScienceBot (:8000) with Wrangler on PATH..." -ForegroundColor Yellow
$procs = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
    $_.CommandLine -and $_.CommandLine -match "api_server:app"
}
foreach ($p in $procs) {
    Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue
}
Start-Sleep -Seconds 2
& "C:\dt\bot_transfer_kit\Start_Bots.ps1" -SkipOllama -SkipMathWhiz

Write-Host "`n[OK] Online UI auto-deploy is active!" -ForegroundColor Green
Write-Host "     Live Online UI : https://sidequestai.org" -ForegroundColor White
Write-Host "     Local Bridge   : http://127.0.0.1:8000/science" -ForegroundColor White
