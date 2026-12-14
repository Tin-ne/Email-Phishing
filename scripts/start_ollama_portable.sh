#!/usr/bin/env bash
# ==============================================================================
# Kịch bản khởi động Ollama Portable (100% lưu trên ổ D: trong models/ollama_models)
# Sử dụng PowerShell Start-Process để tiến trình ollama.exe chạy bền bỉ không bị tắt trên Git Bash Windows
# ==============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

mkdir -p "$PROJECT_ROOT/models/ollama_models"
mkdir -p "$PROJECT_ROOT/local_cache"

echo "======================================================================"
echo "  OLLAMA PORTABLE LAUNCHER - PHISHING TIERED AI (QWEN2.5-3B OFFLINE)"
echo "  Thu muc luu trong so (~1.9GB): $PROJECT_ROOT/models/ollama_models"
echo "======================================================================"

if ! command -v ollama >/dev/null 2>&1; then
    if command -v cygpath >/dev/null 2>&1; then
        POSIX_LOCALAPPDATA="$(cygpath -u "$LOCALAPPDATA")"
    else
        POSIX_LOCALAPPDATA="/c/Users/$USERNAME/AppData/Local"
    fi
    if [ -f "/d/Ollama/ollama.exe" ]; then
        export PATH="/d/Ollama:$PATH"
    elif [ -f "$POSIX_LOCALAPPDATA/Programs/Ollama/ollama.exe" ]; then
        export PATH="$POSIX_LOCALAPPDATA/Programs/Ollama:$PATH"
    else
        echo "[!] Chua tim thay phan mem Ollama tren may tinh!"
        echo "    Cai nhanh: winget install Ollama.Ollama"
        exit 1
    fi
fi

echo "[1/3] Khoi dong lai dich vu Ollama tro sang models/ollama_models (chay ben bi tren Windows)..."
taskkill //F //IM "ollama app.exe" >/dev/null 2>&1 || true
taskkill //F //IM "ollama.exe" >/dev/null 2>&1 || true
sleep 1

# PowerShell tự kế thừa đúng thư mục hiện tại chuẩn Unicode của Windows (không bị lỗi dấu tiếng Việt)
powershell.exe -NoProfile -Command "
    \$modelsDir = (Resolve-Path 'models\ollama_models').Path;
    [Environment]::SetEnvironmentVariable('OLLAMA_MODELS', \$modelsDir, 'User');
    \$env:OLLAMA_MODELS = \$modelsDir;
    \$env:OLLAMA_HOST = '127.0.0.1:11434';
    \$env:OLLAMA_FLASH_ATTENTION = '1';
    \$env:OLLAMA_KV_CACHE_TYPE = 'q8_0';
    Start-Process -FilePath 'ollama' -ArgumentList 'serve' -WindowStyle Hidden
"
sleep 5

export OLLAMA_HOST="127.0.0.1:11434"
echo "[2/3] Kiem tra va tai mo hinh qwen2.5:3b (~1.9 GB) vao models/ollama_models..."
ollama pull qwen2.5:3b

echo "[3/3] Danh sach mo hinh san sang trong thu muc do an:"
ollama list
echo "======================================================================"
echo "  HOAN TAT! Dich vu Qwen2.5-3B Local dang chay ben bi tai http://127.0.0.1:11434"
echo "======================================================================"
