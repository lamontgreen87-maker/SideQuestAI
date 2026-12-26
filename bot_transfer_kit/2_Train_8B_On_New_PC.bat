@echo off
setlocal
cd /d "%~dp0"
echo ====================================================================
echo   New Gaming PC (RX 9060 XT 16 GB) - Local 8B QLoRA Trainer
echo ====================================================================
echo.
echo   [1] Train CodeBot 2.0/3.0 (codebot-8b)        -- QLoRA 16 GB (~hours)
echo   [2] Train ScienceBot Mk7 (sciencebot-mk7-8b)  -- QLoRA 16 GB (~hours)
echo   [3] Configure WSL2 + ROCm Training Environment (First-Time Setup)
echo.
set /p CHOICE="Enter 1, 2, or 3 [default 1]: "
if "%CHOICE%"=="" set CHOICE=1

if "%CHOICE%"=="3" (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0Configure_WSL_Training.ps1" -RunSetup -InstallRocm
    goto :done
)
if "%CHOICE%"=="2" (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0Train_8B_Local_Win_ROCm.ps1" -Target sciencebot -ModelName sciencebot-mk7-8b -ResumeBotsAfter
    goto :done
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0Train_8B_Local_Win_ROCm.ps1" -Target codebot -ResumeBotsAfter

:done
echo.
pause
