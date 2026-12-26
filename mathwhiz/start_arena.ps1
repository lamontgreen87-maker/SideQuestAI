# Loads MATH_WHIZ_TOKEN from .env (if present) and launches Math Whiz Web Arena on 0.0.0.0:8765
$envFile = Join-Path $PSScriptRoot ".env"
if (Test-Path $envFile) {
    Get-Content $envFile | ForEach-Object {
        if ($_ -match '^\s*([^#=]+?)\s*=\s*(.+?)\s*$') {
            [System.Environment]::SetEnvironmentVariable($matches[1], $matches[2], "Process")
        }
    }
}
python -m math_whiz.cli web --host 0.0.0.0 --port 8765
