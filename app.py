"""FastAPI backend for Speech to Text Automation."""

from __future__ import annotations

# JSON, SHUTIL, THREADING, UUID, THREADPOOLEXECUTOR, AND PATHLIB ARE USED FOR FILE HANDLING, UNIQUE PROJECT IDS, AND BACKGROUND MODEL LOADING
import json
import shutil
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

# FASTAPI IS USED TO CREATE THE WEB SERVER, HANDLE PHOTO AND AUDIO UPLOADS, AND SEND JSON OR MP4 RESPONSES
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# THESE MODULES HANDLE AUDIO ALIGNMENT, PEN FONT GLYPHS, OCR SAFE ZONE, PDF/PPT CONVERSION, PEN STROKES, MATH PLANNING, AND MP4 EXPORT
from pipeline.audio_align import (
    align_audio,
    concat_audio_files,
    get_whisper_model,
    slice_audio_and_alignment,
)
from pipeline.glyph_builder import save_glyph_table
from pipeline.ocr_layout import analyze_slide, get_ocr
from pipeline.slide_ingestor import ingest_slide_files
from pipeline.stroke_engine import compile_timeline
from pipeline.timeline_planner import plan_timeline
from pipeline.video_exporter import export_deck_video

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
WEB_DIR = ROOT / "web"
PROJECTS_DIR = DATA_DIR / "projects"
PROJECTS_DIR.mkdir(parents=True, exist_ok=True)

GLYPHS_FILE = DATA_DIR / "stroke_glyphs.json"


# THIS FUNCTION PRELOADS OCR AND WHISPER AI MODELS AT STARTUP SO UPLOADS PROCESS FASTER
def _prewarm_models() -> None:
    """Warm OCR and Whisper models in background so first user upload is fast."""
    try:
        get_ocr()
        get_whisper_model()
    except Exception:
        pass


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _ensure_glyphs()
    threading.Thread(target=_prewarm_models, daemon=True).start()
    yield


app = FastAPI(title="Speech to Text Automation", version="2.1.0", lifespan=lifespan)
app.add_middleware(GZipMiddleware, minimum_size=500)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# THIS MIDDLEWARE KEEPS INDEX FRESH WHILE CACHING STATIC ASSETS FOR FAST RELOADS OVER TUNNELS
@app.middleware("http")
async def cache_control_headers(request, call_next):
    response = await call_next(request)
    p = request.url.path
    if p == "/" or p == "/sw.js":
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    elif p.startswith("/static/") or p == "/api/glyphs":
        response.headers["Cache-Control"] = "public, max-age=300"
    return response


def _ensure_glyphs() -> None:
    if not GLYPHS_FILE.exists():
        save_glyph_table(GLYPHS_FILE)


# THIS FUNCTION MATCHES MULTIPLE UPLOADED SLIDES WITH ONE OR MULTIPLE UPLOADED AUDIO FILES
def _pair_slides_and_audios(
    slide_items: List[Dict[str, Any]],
    audio_paths: List[Path],
    work_dir: Path,
) -> List[Dict[str, Any]]:
    """Normalize arbitrary counts of slides (K) and audio tracks (M) into ordered pairs."""
    k = len(slide_items)
    m = len(audio_paths)
    if k == 0 or m == 0:
        raise ValueError("At least one slide/image and one audio file are required.")

    pairs: List[Dict[str, Any]] = []
    if k == m:
        for idx, (s_item, a_path) in enumerate(zip(slide_items, audio_paths)):
            pairs.append({
                "index": idx + 1,
                "title": s_item["title"],
                "image_path": s_item["image_path"],
                "audio_path": a_path,
                "prealigned_audio": None,
            })
    elif m == 1 and k > 1:
        full_audio_data = align_audio(audio_paths[0])
        slices = slice_audio_and_alignment(audio_paths[0], full_audio_data, k, work_dir)
        for idx, (s_item, (clip_path, clip_data)) in enumerate(zip(slide_items, slices)):
            pairs.append({
                "index": idx + 1,
                "title": s_item["title"],
                "image_path": s_item["image_path"],
                "audio_path": clip_path,
                "prealigned_audio": clip_data,
            })
    elif k == 1 and m > 1:
        merged_audio = concat_audio_files(audio_paths, work_dir / "merged_audio.m4a")
        pairs.append({
            "index": 1,
            "title": slide_items[0]["title"],
            "image_path": slide_items[0]["image_path"],
            "audio_path": merged_audio,
            "prealigned_audio": None,
        })
    else:
        merged_audio = concat_audio_files(audio_paths, work_dir / "merged_audio.m4a")
        full_audio_data = align_audio(merged_audio)
        slices = slice_audio_and_alignment(merged_audio, full_audio_data, k, work_dir)
        for idx, (s_item, (clip_path, clip_data)) in enumerate(zip(slide_items, slices)):
            pairs.append({
                "index": idx + 1,
                "title": s_item["title"],
                "image_path": s_item["image_path"],
                "audio_path": clip_path,
                "prealigned_audio": clip_data,
            })
    return pairs


def _process_single_pair(
    pair: Dict[str, Any],
    pdir: Path,
    api_key: Optional[str],
    provider: str,
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    img_p: Path = pair["image_path"]
    aud_p: Path = pair["audio_path"]

    if pair["prealigned_audio"] is not None:
        ocr_data = analyze_slide(img_p)
        audio_data = pair["prealigned_audio"]
    else:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_ocr = pool.submit(analyze_slide, img_p)
            f_aud = pool.submit(align_audio, aud_p)
            ocr_data = f_ocr.result()
            audio_data = f_aud.result()

    timeline = plan_timeline(
        ocr_data,
        audio_data,
        api_key=api_key.strip() if api_key else None,
        provider=provider,
    )
    tl_file = pdir / f"timeline_{pair['index']:02d}.json"
    tl_file.write_text(json.dumps(timeline, indent=2), encoding="utf-8")

    img_rel = img_p.relative_to(pdir).as_posix()
    aud_rel = aud_p.relative_to(pdir).as_posix()
    slide_dto = {
        "index": pair["index"],
        "title": pair["title"],
        "image_url": f"/projects/{pdir.name}/{img_rel}",
        "audio_url": f"/projects/{pdir.name}/{aud_rel}",
        "timeline": timeline,
    }
    manifest_dto = {
        "index": pair["index"],
        "image_path": str(img_p),
        "audio_path": str(aud_p),
        "timeline_path": str(tl_file),
    }
    return slide_dto, manifest_dto


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/sw.js")
def service_worker() -> FileResponse:
    return FileResponse(WEB_DIR / "sw.js", media_type="application/javascript")


@app.get("/favicon.ico")
def favicon() -> FileResponse:
    return FileResponse(WEB_DIR / "icon.svg", media_type="image/svg+xml")


@app.get("/api/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/api/glyphs")
def get_glyphs() -> FileResponse:
    _ensure_glyphs()
    return FileResponse(GLYPHS_FILE, media_type="application/json")


# THIS API ENDPOINT RECEIVES UPLOADED PHOTOS, PDF, OR PPTX AND AUDIO FILES, THEN GENERATES THE ANNOTATED SLIDES
@app.post("/api/process")
async def process_upload(
    slides: Optional[List[UploadFile]] = File(default=None),
    audios: Optional[List[UploadFile]] = File(default=None),
    image: Optional[UploadFile] = File(default=None),
    audio: Optional[UploadFile] = File(default=None),
    api_key: Optional[str] = Form(default=None),
    provider: str = Form(default="openai"),
) -> JSONResponse:
    """Ingest 1 or more slides (Photo, PPT/PPTX, PDF, HEIC) + 1 or more audio files."""
    _ensure_glyphs()
    slide_uploads = [f for f in (slides or []) if f and f.filename]
    if not slide_uploads and image and image.filename:
        slide_uploads = [image]
    audio_uploads = [f for f in (audios or []) if f and f.filename]
    if not audio_uploads and audio and audio.filename:
        audio_uploads = [audio]

    if not slide_uploads or not audio_uploads:
        raise HTTPException(status_code=400, detail="Please upload both slide/image file(s) and audio file(s).")

    pid = uuid.uuid4().hex[:10]
    pdir = PROJECTS_DIR / pid
    raw_dir = pdir / "raw"
    slides_dir = pdir / "slides"
    raw_dir.mkdir(parents=True, exist_ok=True)
    slides_dir.mkdir(parents=True, exist_ok=True)

    raw_slide_paths: List[Path] = []
    for idx, uf in enumerate(slide_uploads):
        ext = Path(uf.filename or f"slide_{idx}.png").suffix or ".png"
        dst = raw_dir / f"up_slide_{idx+1:02d}_{Path(uf.filename or 'slide').stem}{ext}"
        with dst.open("wb") as out_f:
            shutil.copyfileobj(uf.file, out_f)
        raw_slide_paths.append(dst)

    raw_audio_paths: List[Path] = []
    for idx, af in enumerate(audio_uploads):
        ext = Path(af.filename or f"audio_{idx}.mp3").suffix or ".mp3"
        dst = raw_dir / f"up_audio_{idx+1:02d}{ext}"
        with dst.open("wb") as out_f:
            shutil.copyfileobj(af.file, out_f)
        raw_audio_paths.append(dst)

    try:
        ingested_slides = ingest_slide_files(raw_slide_paths, slides_dir)
        pairs = _pair_slides_and_audios(ingested_slides, raw_audio_paths, pdir)

        processed_slides: List[Dict[str, Any]] = []
        manifest_items: List[Dict[str, Any]] = []
        for pair in pairs:
            slide_dto, manifest_dto = _process_single_pair(pair, pdir, api_key, provider)
            processed_slides.append(slide_dto)
            manifest_items.append(manifest_dto)

        (pdir / "deck.json").write_text(
            json.dumps({"project_id": pid, "slides": manifest_items}, indent=2),
            encoding="utf-8",
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Pipeline failed: {exc}") from exc

    return JSONResponse({
        "project_id": pid,
        "slide_count": len(processed_slides),
        "slides": processed_slides,
    })


# THIS API ENDPOINT RENDERS AND SENDS THE FINAL MP4 VIDEO FILE WITH MERGED AUDIO
@app.post("/api/export")
async def export_project_video(
    project_id: str = Form(...),
    mode: str = Form(default="board"),
    fps: int = Form(default=30),
) -> FileResponse:
    if mode not in ("board", "caption", "hybrid"):
        raise HTTPException(status_code=400, detail="Invalid mode")
    fps = max(15, min(60, int(fps)))

    pdir = PROJECTS_DIR / project_id
    if not pdir.exists():
        raise HTTPException(status_code=404, detail="Project not found")

    deck_file = pdir / "deck.json"
    if deck_file.exists():
        deck = json.loads(deck_file.read_text(encoding="utf-8"))
        deck_items = []
        for it in deck["slides"]:
            tl = json.loads(Path(it["timeline_path"]).read_text(encoding="utf-8"))
            if any("strokes" not in a for a in tl.get("annotations", [])):
                tl = compile_timeline(tl)
            deck_items.append({
                "image_path": it["image_path"],
                "audio_path": it["audio_path"],
                "timeline": tl,
            })
        out_path = pdir / f"export_{mode}.mp4"
        export_deck_video(deck_items, out_path, mode=mode, fps=fps)
        return FileResponse(out_path, media_type="video/mp4", filename=f"annotated_{mode}_{project_id}.mp4")

    raise HTTPException(status_code=404, detail="Project deck metadata missing")


app.mount("/projects", StaticFiles(directory=str(PROJECTS_DIR)), name="projects")
app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
