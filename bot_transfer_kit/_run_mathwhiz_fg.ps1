$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RootDir = Split-Path -Parent $ScriptDir
$HiveDir = Join-Path $RootDir "hive_mind"
$MathDir = Join-Path $RootDir "mathwhiz"

$mathEnvPath = Join-Path $MathDir ".env"
if (Test-Path $mathEnvPath) {
    foreach ($rawLine in (Get-Content -Path $mathEnvPath -Encoding UTF8)) {
        $line = $rawLine.Trim()
        if (-not $line -or $line.StartsWith("#") -or -not $line.Contains("=")) { continue }
        $idx = $line.IndexOf("=")
        $k = $line.Substring(0, $idx).Trim()
        $v = $line.Substring($idx + 1).Trim().Trim('"').Trim("'")
        if ($k) { [System.Environment]::SetEnvironmentVariable($k, $v, "Process") }
    }
}

$env:PYTHONPATH = "$HiveDir;$MathDir\src"
$venvPy = Join-Path $RootDir ".venv\Scripts\python.exe"
$pythonExe = if (Test-Path $venvPy) { $venvPy } else { (Get-Command python -ErrorAction Stop).Source }
Set-Location $MathDir
& $pythonExe -u -m math_whiz.cli --db (Join-Path $MathDir "data\math_whiz.db") --checkpoints (Join-Path $MathDir "checkpoints") web --host 0.0.0.0 --port 8765 --workers 2
