@echo off
chcp 65001 >nul
REM ============================================================================
REM Kịch bản khởi động Ollama Portable (Qwen2.5-3B ~1.9GB lưu trong models\ollama_models)
REM ============================================================================

set "SCRIPT_DIR=%~dp0"
for %%I in ("%SCRIPT_DIR%..") do set "PROJECT_ROOT=%%~fI"
set "OLLAMA_MODELS=%PROJECT_ROOT%\models\ollama_models"
set "OLLAMA_HOST=127.0.0.1:11434"
set "OLLAMA_FLASH_ATTENTION=1"
set "OLLAMA_KV_CACHE_TYPE=q8_0"

if not exist "%OLLAMA_MODELS%" mkdir "%OLLAMA_MODELS%"
if not exist "%PROJECT_ROOT%\local_cache" mkdir "%PROJECT_ROOT%\local_cache"

echo ======================================================================
echo   OLLAMA PORTABLE LAUNCHER - PHISHING TIERED AI (QWEN2.5-3B OFFLINE)
echo   Thu muc luu trong so: %OLLAMA_MODELS%
echo ======================================================================

where ollama >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    if exist "%LOCALAPPDATA%\Programs\Ollama\ollama.exe" (
        set "PATH=%LOCALAPPDATA%\Programs\Ollama;%PATH%"
    ) else (
        echo [!] Chua cai dat phan mem Ollama tren may!
        echo     Hay chay lenh: winget install Ollama.Ollama
        pause
        exit /b 1
    )
)

echo [1/3] Dung tien trinh Ollama cu...
taskkill /F /IM "ollama app.exe" >nul 2>&1
taskkill /F /IM "ollama.exe" >nul 2>&1
timeout /t 2 /nobreak >nul

powershell -NoProfile -Command "[Environment]::SetEnvironmentVariable('OLLAMA_MODELS', '%OLLAMA_MODELS%', 'User')" >nul 2>&1

echo [2/3] Khoi dong may chu Ollama cuc bo voi Flash Attention + KV Cache Q8...
start "Ollama Portable Server (Drive D)" /MIN cmd /c "set OLLAMA_MODELS=%OLLAMA_MODELS%&& set OLLAMA_HOST=127.0.0.1:11434&& set OLLAMA_FLASH_ATTENTION=1&& set OLLAMA_KV_CACHE_TYPE=q8_0&& ollama serve"
timeout /t 5 /nobreak >nul

echo [3/3] Kiem tra va tai mo hinh qwen2.5:3b (~1.9 GB) vao thu muc do an...
ollama pull qwen2.5:3b

echo.
ollama list
echo ======================================================================
echo   SAN SANG! Qwen2.5-3B Local dang hoat dong tai http://127.0.0.1:11434
echo ======================================================================
pause
