#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
  echo "Creating Python virtual environment and installing dependencies..."
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -r requirements.txt
fi

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
echo "Starting Speech to Text Automation on http://127.0.0.1:${PORT} (LAN/Android: http://<your-ip>:${PORT})"
exec .venv/bin/uvicorn app:app --host "$HOST" --port "$PORT"
