@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv" (
  echo Creating Python virtual environment and installing dependencies...
  python -m venv .venv
  .venv\Scripts\python.exe -m pip install --upgrade pip
  .venv\Scripts\pip.exe install -r requirements.txt
)

echo Starting Speech to Text Automation on http://127.0.0.1:8000
.venv\Scripts\uvicorn.exe app:app --host 0.0.0.0 --port 8000
