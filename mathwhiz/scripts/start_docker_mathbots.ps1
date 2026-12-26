<#
.SYNOPSIS
Ensures Ollama, Docker Desktop, and the MathWhiz Docker Compose stack are running on Windows logon.
#>
$ErrorActionPreference = "Continue"

$RootDir = Split-Path -Parent $PSScriptRoot
$ComposeFile = Join-Path $RootDir "docker-compose.yml"
$LogDir = Join-Path $RootDir "data"
$LogFile = Join-Path $LogDir "docker_autostart.log"

function Write-BootLog {
    param([string]$Message)
    if (-not (Test-Path $LogDir)) {
        New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
    }
    $stamp = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
    Add-Content -Path $LogFile -Value "[$stamp] $Message"
}

function Trim-BootLog {
    if (Test-Path $LogFile) {
        $lines = Get-Content -Path $LogFile -ErrorAction SilentlyContinue
        if ($lines -and $lines.Count -gt 300) {
            $lines | Select-Object -Last 200 | Set-Content -Path $LogFile
        }
    }
}

function Test-OllamaReady {
    try {
        $resp = Invoke-WebRequest -Uri "http://127.0.0.1:11434/api/tags" -UseBasicParsing -TimeoutSec 2
        return ($resp.StatusCode -eq 200)
    } catch {
        return $false
    }
}

function Ensure-Ollama {
    if (Test-OllamaReady) {
        Write-BootLog "Ollama already responding on :11434."
        return $true
    }

    $ollamaApp = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama app.exe"
    $ollamaCli = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"
    if (Test-Path $ollamaApp) {
        Write-BootLog "Starting Ollama app..."
        Start-Process -FilePath $ollamaApp -WindowStyle Hidden
    } elseif (Test-Path $ollamaCli) {
        Write-BootLog "Starting Ollama serve..."
        Start-Process -FilePath $ollamaCli -ArgumentList "serve" -WindowStyle Hidden
    } else {
        Write-BootLog "Ollama binary not found; skipping."
        return $false
    }

    for ($i = 0; $i -lt 30; $i++) {
        Start-Sleep -Seconds 2
        if (Test-OllamaReady) {
            Write-BootLog "Ollama became ready on :11434."
            return $true
        }
    }
    Write-BootLog "Timed out waiting for Ollama on :11434."
    return $false
}

function Test-DockerDaemon {
    if (-not (Test-Path "\\.\pipe\docker_engine")) {
        return $false
    }
    docker info *> $null
    return ($LASTEXITCODE -eq 0)
}

function Ensure-Docker {
    if (Test-DockerDaemon) {
        Write-BootLog "Docker daemon already ready."
        return $true
    }

    $dockerDesktop = "C:\Program Files\Docker\Docker\Docker Desktop.exe"
    if (-not (Get-Process -Name "Docker Desktop" -ErrorAction SilentlyContinue) -and (Test-Path $dockerDesktop)) {
        Write-BootLog "Launching Docker Desktop..."
        Start-Process -FilePath $dockerDesktop
    }

    for ($i = 0; $i -lt 48; $i++) {
        Start-Sleep -Seconds 5
        if (Test-DockerDaemon) {
            Write-BootLog "Docker daemon became ready."
            return $true
        }
    }
    Write-BootLog "Timed out waiting for Docker daemon."
    return $false
}

Trim-BootLog
Write-BootLog "Starting MathWhiz Docker logon check..."
[void](Ensure-Ollama)

if (-not (Ensure-Docker)) {
    Write-BootLog "Aborting compose startup because Docker daemon is unavailable."
    exit 1
}

Push-Location $RootDir
try {
    $composeOut = docker compose -f $ComposeFile up -d --no-build 2>&1
    $code = $LASTEXITCODE
    foreach ($line in $composeOut) {
        Write-BootLog "compose: $line"
    }
    Write-BootLog "docker compose up exited with code $code."
    exit $code
} finally {
    Pop-Location
}
