#!/usr/bin/env python3
"""Cross-platform zero-setup launcher for VS Code, macOS, Linux, and Windows.

When opened or run via VS Code (F5 / Run Python File / Folder Open task):
1. Ensures `.venv` exists and `requirements.txt` dependencies are installed.
2. Re-launches inside `.venv` Python if invoked with a system interpreter.
3. Checks if port 8000 is already serving; if not, starts FastAPI/Uvicorn.
4. Opens http://127.0.0.1:8000 in the default web browser once healthy.
"""

from __future__ import annotations

# OS, PLATFORM, SOCKET, SUBPROCESS, SYS, TIME, URLLIB, WEBBROWSER, AND PATHLIB ARE STANDARD PYTHON LIBRARIES USED TO CHECK ENVIRONMENT, RUN COMMANDS, AND OPEN THE BROWSER
import os
import platform
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

# THIS BLOCK SETS FOLDER PATHS AND SERVER PORT 8000
ROOT = Path(__file__).resolve().parent
VENV_DIR = ROOT / ".venv"
REQ_FILE = ROOT / "requirements.txt"
HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "8000"))
LOCAL_URL = f"http://127.0.0.1:{PORT}"


# THIS FUNCTION RETURNS THE PYTHON FILE PATH INSIDE .VENV FOR WINDOWS, MAC, OR LINUX
def _venv_python() -> Path:
    if platform.system() == "Windows":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


# THIS FUNCTION CREATES .VENV AND INSTALLS REQUIRED LIBRARIES AUTOMATICALLY ON FIRST RUN
def _ensure_venv_and_deps() -> Path:
    vpy = _venv_python()
    if vpy.exists():
        # Quick sanity check that core packages are installed
        chk = subprocess.run(
            [str(vpy), "-c", "import fastapi, uvicorn, faster_whisper, rapidocr_onnxruntime, pymupdf, pptx"],
            capture_output=True,
        )
        if chk.returncode != 0:
            print("[Setup] Installing missing packages from requirements.txt...")
            subprocess.run([str(vpy), "-m", "pip", "install", "--default-timeout=180", "--retries=10", "-r", str(REQ_FILE)], check=True)
        return vpy

    # Inside Docker / GitHub Codespaces, dependencies may already be installed in active Python
    sys_chk = subprocess.run(
        [sys.executable, "-c", "import fastapi, uvicorn, faster_whisper, rapidocr_onnxruntime, pymupdf, pptx"],
        capture_output=True,
    )
    if sys_chk.returncode == 0:
        return Path(sys.executable)

    print("[Setup] Creating virtual environment (.venv)...")
    subprocess.run([sys.executable, "-m", "venv", str(VENV_DIR)], check=True)
    print("[Setup] Installing required Python packages (first run only)...")
    subprocess.run([str(vpy), "-m", "pip", "install", "--upgrade", "pip"], check=True)
    subprocess.run([str(vpy), "-m", "pip", "install", "--default-timeout=180", "--retries=10", "-r", str(REQ_FILE)], check=True)
    return vpy


def _is_port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _wait_for_health(timeout_sec: float = 25.0) -> bool:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{LOCAL_URL}/api/health", timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.25)
    return False


def main() -> None:
    os.chdir(ROOT)
    vpy = _ensure_venv_and_deps()

    # Re-exec inside .venv if currently running from global python
    if Path(sys.executable).resolve() != vpy.resolve():
        os.execv(str(vpy), [str(vpy), str(Path(__file__).resolve()), *sys.argv[1:]])

    if _is_port_open(PORT):
        print(f"Server already running at {LOCAL_URL}")
        webbrowser.open(LOCAL_URL)
        return

    print(f"Starting Speech to Text Automation at {LOCAL_URL} ...")
    proc = subprocess.Popen(
        [str(vpy), "-m", "uvicorn", "app:app", "--host", HOST, "--port", str(PORT)],
        cwd=str(ROOT),
    )

    if _wait_for_health():
        print(f"Ready! Opening {LOCAL_URL}")
        webbrowser.open(LOCAL_URL)
    else:
        print(f"Server starting... visit {LOCAL_URL}")

    try:
        proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        proc.wait()


if __name__ == "__main__":
    main()
