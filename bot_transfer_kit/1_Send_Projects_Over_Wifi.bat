@echo off
setlocal
echo === Bot Projects Wi-Fi Transfer ===
echo 1) Fast Core (~350-450 MB zipped: hive_mind + mathwhiz code/DBs/checkpoints + gaming scripts)
echo 2) Core + Custom GGUF Models (~10.0 GB: also transfers sciencebot-mk6-8b, codebot-8b, mathwhiz-distill:1.5b)
echo 3) Full Bundle + All Models (~30 GB: also includes finetune, bounty_repos, lean_workspace, mk5)
echo 4) Fast Core ZIP ONLY (no server - copy to USB or shared folder)
echo.
set /p CHOICE=Choose [1/2/3/4] (default 1): 

if "%CHOICE%"=="2" (
  python "%~dp0wifi_transfer.py" --include-models
) else if "%CHOICE%"=="3" (
  python "%~dp0wifi_transfer.py" --full --include-models
) else if "%CHOICE%"=="4" (
  python "%~dp0wifi_transfer.py" --export-only
) else (
  python "%~dp0wifi_transfer.py"
)
echo.
pause
