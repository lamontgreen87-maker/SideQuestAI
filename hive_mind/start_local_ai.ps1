$ErrorActionPreference = "SilentlyContinue"
$env:OLLAMA_HOST = "0.0.0.0:11434"
$env:OLLAMA_MAX_LOADED_MODELS = "1"
$env:OLLAMA_FLASH_ATTENTION = "1"
$env:OLLAMA_KV_CACHE_TYPE = "q8_0"
Remove-Item Env:OLLAMA_NUM_GPU, Env:CUDA_VISIBLE_DEVICES, Env:HIP_VISIBLE_DEVICES -ErrorAction SilentlyContinue

if (-not (Get-Process ollama -ErrorAction SilentlyContinue)) {
    Start-Process -FilePath "C:\Users\Lamont\AppData\Local\Programs\Ollama\ollama.exe" `
        -ArgumentList "serve" `
        -WindowStyle Hidden
}

Start-Sleep -Seconds 2

$uvicornRunning = Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
    Where-Object { $_.CommandLine -like "*uvicorn*api_server*" }
if (-not $uvicornRunning) {
    Start-Process -FilePath "C:\Users\Lamont\AppData\Local\Programs\Python\Python313\python.exe" `
        -ArgumentList "-m uvicorn api_server:app --app-dir c:\dt\hive_mind --host 0.0.0.0 --port 8000" `
        -WorkingDirectory "c:\dt\hive_mind" `
        -WindowStyle Hidden
}
