$ErrorActionPreference = "Continue"
$env:PATH = "$env:LOCALAPPDATA\Programs\Python\Python312;$env:LOCALAPPDATA\Programs\Python\Python312\Scripts;$env:LOCALAPPDATA\Programs\Ollama;$env:USERPROFILE\.elan\bin;C:\Program Files\Git\cmd;C:\Program Files\nodejs;$env:APPDATA\npm;$env:PATH"

Write-Host "=== Pausing live bots (keeping Ollama on GPU) for dedicated benchmarking ===" -ForegroundColor Yellow
Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
    $_.CommandLine -and ($_.CommandLine -match "api_server:app|math_whiz\.cli")
} | ForEach-Object {
    Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
}
Start-Sleep -Seconds 2

try {
    & "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -u C:\dt\hive_mind\benchmark_hf_models.py --models sciencebot-mk6-8b qwen3:8b sciencebot-mk3 --workers 4
    Write-Host "BENCH_EXIT=$LASTEXITCODE" -ForegroundColor Cyan
} finally {
    Write-Host "=== Resuming Lawrence/ScienceBot and MathWhiz ===" -ForegroundColor Green
    & powershell -NoProfile -ExecutionPolicy Bypass -File C:\dt\bot_transfer_kit\Start_Bots.ps1 -SkipOllama
}
