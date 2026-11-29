# Speech to Text Automation

> **Quick Links**
> - **GitHub Repository:** https://github.com/abhaymalik977/speech-to-text-automation
> - **Demo Video:** https://drive.google.com/file/d/1pfZiHSKWp5037dm79N72fpmaoC2cfidk/view?usp=drivesdk
> - **Live Web App:** https://expert-rotary-phone-974579v6p5rqcxg6-8000.app.github.dev/

An end-to-end automated annotation pipeline and mobile-ready web application that turns **question slides (images, PDFs, or PowerPoint/ODP decks)** and **teacher audio narrations** into audio-synced hand-drawn educational videos—running **100% locally and offline** across **Linux, Windows, macOS, and Android browsers (PWA)**.

---

## Key Capabilities

### 1. Clean Two-Mode Switcher (`Handwritten` & `Captions`)
Switch smoothly mid-playback without losing audio sync:
- **Handwritten (Default):** Progressive single-line stylus handwriting on the slide (key-phrase underlines, temporary option-reading highlights, step-by-step math derivations, branching arrows, boxed final answer, and option checkmark).
- **Captions:** Keeps the full handwritten board derivations on the slide and shows a live-typing, word-synced transcript block at the bottom beneath the slide.

### 2. Universal Format & Multi-Slide Presentation Support
- **Slides / Documents (`pipeline/slide_ingestor.py`):** Supports `.jpg`, `.png`, `.webp`, `.bmp`, `.tiff`, `.gif`, `.heic`, multi-page `.pdf` (`PyMuPDF`), `.pptx` (`python-pptx` + `Pillow`), `.odp` (LibreOffice or built-in OpenDocument XML renderer), `.docx`, and legacy `.ppt`/`.doc` (via LibreOffice).
- **Audio (`pipeline/audio_align.py`):** Supports `.mpeg`, `.mp3`, `.wav`, `.m4a`, `.aac`, `.ogg`, `.flac`, `.webm`, `.mp4`, `.mov`, etc. via FFmpeg.
- **Multi-Slide Decks:** Uploading multiple photos, a multi-page PDF, or a multi-slide PPTX automatically processes each slide sequentially, advances slide-by-slide during playback, and concatenates all slides into one continuous MP4 export.

### 3. Fast Cross-Platform 5-Stage Pipeline
1. **Stage 1 — Parallel Whisper Audio Alignment (`pipeline/audio_align.py`):** Decodes audio to 16 kHz mono PCM via `imageio-ffmpeg` and runs local `faster-whisper` (`base.en`, `beam_size=1`, `int8`, VAD filter, offline-first cache).
2. **Stage 2 — Cross-Platform OCR & Safe-Zone Layout (`pipeline/ocr_layout.py`):** Runs `RapidOCR` (bundled ONNX models) + OpenCV vertical ink-gap word segmentation (`text_recognizer`) identically on Linux, Windows, and macOS, filtering out faint background watermarks (`gray > 215`) and finding the maximal empty canvas via an $O(H \cdot W)$ histogram solver.
3. **Stage 3 & 4 — Timeline Planner & Vector Stroke Engine (`pipeline/timeline_planner.py`, `pipeline/stroke_engine.py`):** Maps spoken math steps to Catmull-Rom smoothed single-line strokes (`data/stroke_glyphs.json`) with seeded hand jitter and dynamic radical/fraction layouts.
4. **Stage 5 — Fast Incremental Video Renderer (`pipeline/video_exporter.py`):** Settles finished annotations once onto a cached slide canvas at 2× ROI supersampling, skips static idle frames, and encodes H.264/AAC MP4 via FFmpeg (`libx264 -preset ultrafast -tune stillimage`).

---

## Setup & Running

### Option A: Drag & Drop into VS Code (Easiest — Windows, macOS, Linux)
1. Drag and drop this project folder onto **Visual Studio Code**.
2. VS Code automatically detects the `.venv` Python environment and `.vscode/` launch setup:
   - Allow the automatic folder task when prompted (or press **`F5`** / run `launch_app.py`).
   - On first run on a new computer, `launch_app.py` automatically creates `.venv`, installs `requirements.txt`, starts the backend, and opens **`http://127.0.0.1:8000`** in your browser.

### Option B: Terminal Launchers
#### Linux / macOS
```bash
./start_studio.sh
```
*(Automatically creates `.venv`, installs `requirements.txt`, and starts the server on `0.0.0.0:8000`.)*

### Windows
Double-click `start_studio.bat` or run in Command Prompt:
```bat
start_studio.bat
```

### Android (Mobile Browser / Installable PWA)
1. Start the server on your computer (`start_studio.sh` / `start_studio.bat` binds to `0.0.0.0:8000`).
2. On your Android phone (on the same Wi-Fi), open Chrome to `http://<your-computer-ip>:8000`.
3. Tap **Install App / Add to Home Screen** to use it as a full-screen mobile app with touch-friendly controls and Android file/camera/audio upload support.

### CLI Pipeline
```bash
.venv/bin/python run_pipeline.py \
  --image path/to/your_slide.jpg \
  --audio path/to/your_audio.mp3 \
  --mode board \
  --video-out output.mp4
```

---

### Option C: Run in the Cloud or Deploy from GitHub
> **Important:** GitHub Pages and Hugging Face **Static** Spaces only host static HTML/JS files and cannot run Python AI servers (`faster-whisper`, `RapidOCR`, `FFmpeg`), while Hugging Face Docker/Gradio Spaces require a paid PRO plan. Below are the working free and cloud options:

#### 1. Free Browser Launch via GitHub Codespaces (Recommended — Zero Setup, No Card)
*(Includes free monthly quota for personal GitHub accounts via [`.devcontainer/devcontainer.json`](.devcontainer/devcontainer.json).)*
1. Open **https://github.com/abhaymalik977/speech-to-text-automation** -> click **`<> Code`** -> **`Codespaces`** -> **`Create codespace on main`**.
2. Wait for the environment to start — port **`8000`** forwards automatically and opens the live web app in your browser (under the **Ports** tab, set port `8000` visibility to **Public** to share the temporary URL).

#### 2. 24/7 Public Web Hosting (Docker / Cloud)
- **Memory note:** Running `RapidOCR` + `faster-whisper` (`base.en`) peaks around **~786 MB RAM** (~624 MB even with `tiny.en`), so 512 MB free containers (like Render's free tier) are prone to out-of-memory errors. Use a **>= 1 GB RAM** instance:
  - **Always-Free VPS:** **Oracle Cloud Always Free** (Arm Ampere VM with >= 12 GB RAM) -> `git clone https://github.com/abhaymalik977/speech-to-text-automation.git && cd speech-to-text-automation && docker compose up -d`.
  - **Paid 1-Click Cloud:** **Render** ([`render.yaml`](render.yaml) Docker blueprint, `standard`/1 GB+ plan), **Railway**, or **Hugging Face PRO**.

#### 3. Local Docker (1 Command After Cloning)
```bash
git clone https://github.com/abhaymalik977/speech-to-text-automation.git
cd speech-to-text-automation
docker compose up --build
```
Then open **`http://localhost:8000`**.

---

## Project Structure

```text
.
├── pipeline/
│   ├── slide_ingestor.py               # Photo / PDF / PPTX / ODP / DOCX slide normalizer
│   ├── audio_align.py                  # Stage 1: FFmpeg + faster-whisper alignment
│   ├── ocr_layout.py                   # Stage 2: RapidOCR + OpenCV word & safe-zone layout
│   ├── timeline_planner.py             # Stage 3: Unified timeline planner
│   ├── glyph_builder.py                # Single-line vector stroke glyph table builder
│   ├── stroke_engine.py                # Stage 4: Math AST compiler & vector stroke engine
│   └── video_exporter.py               # Stage 5: Incremental ROI renderer & FFmpeg muxer
├── web/
│   ├── index.html                      # Minimal mobile-ready player & upload bar
│   ├── styles.css                      # Light paper theme + Android responsive styles
│   ├── manifest.json                   # Android PWA manifest
│   ├── sw.js                           # PWA service worker
│   ├── icon.svg                        # App icon
│   └── js/
│       ├── stroke_fonts.js             # Client-side Catmull-Rom / jitter helpers
│       ├── stroke_renderer.js          # HTML5 Canvas progressive stroke renderer
│       └── app.js                      # Audio-synced player & multi-slide deck controller
├── data/
│   ├── projects/                       # Runtime upload workspace (ignored by Git)
│   └── stroke_glyphs.json              # Single-line vector glyph library
├── app.py                              # FastAPI server with startup model prewarming
├── launch_app.py                       # Cross-platform launcher (.venv setup + open browser)
├── run_pipeline.py                     # Parallel CLI pipeline runner & MP4 generator
├── start_studio.sh                     # Linux / macOS one-command launcher
├── start_studio.bat                    # Windows one-command launcher
├── Dockerfile                          # Production container with LibreOffice + prewarmed AI
├── docker-compose.yml                  # One-command Docker launcher
├── render.yaml                         # Render blueprint configuration
├── Procfile                            # Process start command for cloud hosts
└── requirements.txt
```
