#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
echo "Starting Speech to Text Automation on http://127.0.0.1:${PORT} (LAN/Android: http://<your-ip>:${PORT})"

if [ -x ".venv/bin/uvicorn" ]; then
  exec .venv/bin/uvicorn app:app --host "$HOST" --port "$PORT"
elif python3 -c "import fastapi, uvicorn, faster_whisper, rapidocr_onnxruntime" >/dev/null 2>&1; then
  exec python3 -m uvicorn app:app --host "$HOST" --port "$PORT"
else
  echo "Creating Python virtual environment and installing dependencies..."
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install --default-timeout=180 --retries=10 -r requirements.txt
  exec .venv/bin/uvicorn app:app --host "$HOST" --port "$PORT"
fi
