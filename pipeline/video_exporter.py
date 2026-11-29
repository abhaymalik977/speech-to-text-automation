"""Stage 5: High-Speed Incremental Video Renderer & FFmpeg Audio Muxer.

Uses incremental settled-stroke caching (drawing completed annotations once at
2x ROI supersampled quality and only updating active stroke segments per frame)
paired with libx264 ultrafast stillimage tuning for ~10x faster MP4 generation
across Linux, Windows, and macOS.
"""

from __future__ import annotations

# SUBPROCESS AND TEXTWRAP ARE USED TO RUN FFMPEG VIDEO ENCODING AND WRAP LONG CAPTION LINES
import subprocess
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# CV2 (OPENCV), IMAGEIO_FFMPEG, NUMPY, AND PILLOW ARE USED TO DRAW PROGRESSIVE PEN FRAMES AND SAVE THE MP4 VIDEO WITH AUDIO
import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# STROKE_ENGINE HELPERS CONVERT HEX PEN COLORS AND SLICE PARTIALLY DRAWN PEN LINES AT EACH FRAME TIME
from pipeline.stroke_engine import _hex_to_bgr, _slice_polyline


def _load_ui_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNS.ttf",
        "/Library/Fonts/Arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _get_caption_text_at(timeline: Dict[str, Any], t_sec: float) -> str:
    """Return live-typed caption string up to time t_sec."""
    for cap in timeline.get("captions", []):
        if float(cap["start"]) <= t_sec <= float(cap["end"]):
            visible_words = []
            for wd in cap.get("words", []):
                ws, we = float(wd["start"]), float(wd["end"])
                disp = wd["display"]
                if t_sec >= we:
                    visible_words.append(disp)
                elif t_sec >= ws:
                    frac = (t_sec - ws) / max(0.05, we - ws)
                    chars = max(1, int(round(len(disp) * frac)))
                    visible_words.append(disp[:chars])
                    break
                else:
                    break
            return " ".join(visible_words)
    return ""


def _render_caption_card_bgr(w: int, card_h: int, caption_text: str) -> np.ndarray:
    """Render the clean teleprompter caption strip below the slide."""
    pil_img = Image.new("RGB", (w, card_h), (255, 255, 255))
    draw = ImageDraw.Draw(pil_img)

    pad_x = max(16, int(w * 0.02))
    pad_y = max(10, int(card_h * 0.08))
    card_box = [pad_x, pad_y, w - pad_x, card_h - pad_y]
    draw.rounded_rectangle(card_box, radius=14, fill=(244, 246, 249), outline=(224, 229, 236), width=2)

    if caption_text:
        font_sz = max(16, min(26, int(w * 0.024)))
        font = _load_ui_font(font_sz)
        wrap_chars = max(24, int((w - pad_x * 2 - 44) / max(8.0, font_sz * 0.54)))
        wrapped = textwrap.wrap(caption_text, width=wrap_chars)
        ty = pad_y + max(16, int((card_h - pad_y * 2) * 0.18))
        for line in wrapped[:3]:
            draw.text((pad_x + 22, ty), line, font=font, fill=(37, 99, 235))
            ty += int(font_sz * 1.38)

    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


# THIS FUNCTION PERMANENTLY DRAWS A FINISHED PEN STROKE ONCE AT HIGH QUALITY ONTO THE BACKGROUND IMAGE FOR FAST EXPORT
def _draw_ann_roi_2x(canvas: np.ndarray, ann: Dict[str, Any], mode: str) -> None:
    """Settle a completed annotation permanently onto canvas using tight 2x ROI supersampling."""
    strokes = ann.get("strokes", [])
    if not strokes:
        return
    xs = [p[0] for st in strokes for p in st["points"]]
    ys = [p[1] for st in strokes for p in st["points"]]
    if not xs or not ys:
        return

    h, w = canvas.shape[:2]
    pad = 10
    x0 = max(0, int(min(xs)) - pad)
    y0 = max(0, int(min(ys)) - pad)
    x1 = min(w, int(np.ceil(max(xs))) + pad)
    y1 = min(h, int(np.ceil(max(ys))) + pad)
    rw, rh = x1 - x0, y1 - y0
    if rw <= 0 or rh <= 0:
        return

    style_override = ann.get("mode_styles", {}).get(mode, {})
    color_hex = style_override.get("color", ann.get("color", "#1e2430"))
    bgr = _hex_to_bgr(color_hex)
    base_w = float(style_override.get("stroke_width", ann.get("stroke_width", 2.3)))
    ss = 2
    thickness = max(1, int(round(base_w * ss)))

    ov = np.zeros((rh * ss, rw * ss, 3), dtype=np.uint8)
    al = np.zeros((rh * ss, rw * ss), dtype=np.uint8)
    for st in strokes:
        pts = st["points"]
        if len(pts) >= 2:
            poly = np.array(
                [[int(round((px - x0) * ss)), int(round((py - y0) * ss))] for px, py in pts],
                dtype=np.int32,
            ).reshape((-1, 1, 2))
            cv2.polylines(ov, [poly], False, bgr, thickness, cv2.LINE_AA)
            cv2.polylines(al, [poly], False, 240, thickness, cv2.LINE_AA)

    ov_down = cv2.resize(ov, (rw, rh), interpolation=cv2.INTER_AREA).astype(np.float32)
    al_down = (cv2.resize(al, (rw, rh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0)[..., None]
    roi = canvas[y0:y1, x0:x1].astype(np.float32)
    canvas[y0:y1, x0:x1] = (roi * (1.0 - al_down) + ov_down * al_down).clip(0, 255).astype(np.uint8)


def _draw_ann_active(canvas: np.ndarray, ann: Dict[str, Any], t_sec: float, mode: str) -> Optional[Tuple[float, float]]:
    """Draw a currently animating annotation up to t_sec with anti-aliased strokes."""
    style_override = ann.get("mode_styles", {}).get(mode, {})
    color_hex = style_override.get("color", ann.get("color", "#1e2430"))
    bgr = _hex_to_bgr(color_hex)
    base_w = float(style_override.get("stroke_width", ann.get("stroke_width", 2.3)))
    thickness = max(1, int(round(base_w)))
    active_tip: Optional[Tuple[float, float]] = None

    for st in ann.get("strokes", []):
        st_s, st_e = float(st["t_start"]), float(st["t_end"])
        if t_sec < st_s:
            continue
        u = 1.0 if st_e <= st_s else min(1.0, (t_sec - st_s) / (st_e - st_s))
        pts, tip = _slice_polyline(st["points"], u)
        if len(pts) >= 2:
            poly = np.array([[int(round(px)), int(round(py))] for px, py in pts], dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(canvas, [poly], False, bgr, thickness, cv2.LINE_AA)
        if 0.0 < u < 1.0:
            active_tip = tip
    return active_tip


# THIS FUNCTION RENDERS ALL VIDEO FRAMES AT 30 FPS AND MERGES THE TEACHER AUDIO USING FFMPEG TO CREATE THE MP4 FILE
def export_video(
    image_path: str | Path,
    audio_path: str | Path,
    timeline: Dict[str, Any],
    output_path: str | Path,
    mode: str = "board",
    fps: int = 30,
) -> Path:
    """Render annotated video frames incrementally and mux with audio into an H.264 MP4."""
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        raise FileNotFoundError(f"Cannot read slide image: {image_path}")

    h, w = img_bgr.shape[:2]
    w_even = w if w % 2 == 0 else w - 1
    h_even = h if h % 2 == 0 else h - 1
    if (w_even, h_even) != (w, h):
        img_bgr = cv2.resize(img_bgr, (w_even, h_even))
        w, h = w_even, h_even

    include_caption = mode in ("caption", "hybrid")
    card_h = max(130, min(220, (int(round(h * 0.34)) // 2) * 2)) if include_caption else 0
    out_w, out_h = w, h + card_h

    duration = float(timeline.get("meta", {}).get("duration") or timeline.get("audio", {}).get("duration") or 10.0)
    total_frames = max(1, int(round(duration * fps)))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{out_w}x{out_h}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-i",
        str(audio_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-tune",
        "stillimage",
        "-crf",
        "20",
        "-threads",
        "0",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(out),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    all_anns = sorted(
        [a for a in timeline.get("annotations", []) if mode in a.get("modes", ["board", "hybrid"])],
        key=lambda a: float(a["t_start"]),
    )
    anns = [a for a in all_anns if a.get("t_hide") is None]
    temp_anns = [a for a in all_anns if a.get("t_hide") is not None]

    settled_slide = img_bgr.copy()
    settled_idx = 0
    settled_dirty = True

    full_canvas = np.full((out_h, out_w, 3), 255, dtype=np.uint8)
    full_canvas[:h, :] = settled_slide
    last_cap_txt: Optional[str] = None
    last_cap_img: Optional[np.ndarray] = None
    cached_idle_bytes: Optional[bytes] = None
    prev_temp_sig: Tuple[str, ...] = ()

    try:
        for f_idx in range(total_frames):
            t_sec = f_idx / float(fps)

            while settled_idx < len(anns) and t_sec >= float(anns[settled_idx]["t_end"]):
                _draw_ann_roi_2x(settled_slide, anns[settled_idx], mode)
                settled_idx += 1
                settled_dirty = True

            active = [a for a in anns[settled_idx:] if float(a["t_start"]) <= t_sec < float(a["t_end"])]
            vis_temp = [a for a in temp_anns if float(a["t_start"]) <= t_sec < float(a["t_hide"])]
            temp_animating = any(t_sec < float(a["t_end"]) for a in vis_temp)
            cur_temp_sig = tuple(str(a["id"]) for a in vis_temp)
            temp_changed = cur_temp_sig != prev_temp_sig
            prev_temp_sig = cur_temp_sig

            cap_changed = False
            if include_caption:
                cap_txt = _get_caption_text_at(timeline, t_sec)
                if cap_txt != last_cap_txt:
                    last_cap_txt = cap_txt
                    last_cap_img = _render_caption_card_bgr(out_w, card_h, cap_txt)
                    cap_changed = True

            if not active and not temp_animating and not settled_dirty and not temp_changed and not cap_changed and cached_idle_bytes is not None:
                proc.stdin.write(cached_idle_bytes)
                continue

            if not active and not vis_temp:
                full_canvas[:h, :] = settled_slide
                if include_caption and last_cap_img is not None:
                    full_canvas[h:, :] = last_cap_img
                cached_idle_bytes = full_canvas.tobytes()
                settled_dirty = False
                proc.stdin.write(cached_idle_bytes)
            else:
                slide_buf = settled_slide.copy()
                tip_pt: Optional[Tuple[float, float]] = None
                for a in vis_temp:
                    t_res = _draw_ann_active(slide_buf, a, t_sec, mode)
                    if t_res is not None:
                        tip_pt = t_res
                for a in active:
                    t_res = _draw_ann_active(slide_buf, a, t_sec, mode)
                    if t_res is not None:
                        tip_pt = t_res
                if tip_pt is not None:
                    tx, ty = int(round(tip_pt[0])), int(round(tip_pt[1]))
                    if 0 <= tx < w and 0 <= ty < h:
                        cv2.circle(slide_buf, (tx, ty), 3, (45, 95, 235), -1, cv2.LINE_AA)
                        cv2.circle(slide_buf, (tx, ty), 6, (180, 200, 255), 1, cv2.LINE_AA)

                full_canvas[:h, :] = slide_buf
                if include_caption and last_cap_img is not None:
                    full_canvas[h:, :] = last_cap_img
                frame_bytes = full_canvas.tobytes()
                proc.stdin.write(frame_bytes)
                if not active and not temp_animating:
                    cached_idle_bytes = frame_bytes
                    settled_dirty = False
                else:
                    settled_dirty = True  # force idle buffer refresh once active stroke completes

        proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg video export failed (exit {ret}): {stderr_out[-600:]}")
    finally:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()

    return out


def export_deck_video(
    slide_items: List[Dict[str, Any]],
    output_path: str | Path,
    mode: str = "board",
    fps: int = 30,
) -> Path:
    """Render 1 or more slides and concatenate them into a single continuous MP4."""
    if len(slide_items) == 1:
        item = slide_items[0]
        return export_video(item["image_path"], item["audio_path"], item["timeline"], output_path, mode=mode, fps=fps)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out.parent / f".tmp_concat_{out.stem}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    part_paths: List[Path] = []
    target_w, target_h = None, None
    for idx, item in enumerate(slide_items):
        part = tmp_dir / f"part_{idx+1:02d}.mp4"
        export_video(item["image_path"], item["audio_path"], item["timeline"], part, mode=mode, fps=fps)
        part_paths.append(part)
        if target_w is None:
            img0 = cv2.imread(str(item["image_path"]))
            if img0 is not None:
                ih, iw = img0.shape[:2]
                iw = iw if iw % 2 == 0 else iw - 1
                ih = ih if ih % 2 == 0 else ih - 1
                card_h = (int(round(ih * 0.34)) // 2) * 2 if mode in ("caption", "hybrid") else 0
                target_w, target_h = iw, ih + card_h

    target_w = target_w or 1024
    target_h = target_h or (576 + (196 if mode in ("caption", "hybrid") else 0))

    inputs: List[str] = []
    filters: List[str] = []
    pairs: List[str] = []
    for idx, p in enumerate(part_paths):
        inputs.extend(["-i", str(p)])
        filters.append(
            f"[{idx}:v:0]scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,"
            f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2:white,setsar=1[v{idx}]"
        )
        filters.append(f"[{idx}:a:0]aformat=sample_rates=44100:channel_layouts=stereo[a{idx}]")
        pairs.append(f"[v{idx}][a{idx}]")

    filter_complex = ";".join(filters) + f";{''.join(pairs)}concat=n={len(part_paths)}:v=1:a=1[outv][outa]"
    subprocess.run(
        [
            ffmpeg, "-y", *inputs,
            "-filter_complex", filter_complex,
            "-map", "[outv]", "-map", "[outa]",
            "-c:v", "libx264", "-preset", "ultrafast", "-tune", "stillimage", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
            str(out),
        ],
        capture_output=True,
        check=True,
    )
    for p in part_paths:
        p.unlink(missing_ok=True)
    try:
        tmp_dir.rmdir()
    except OSError:
        pass
    return out
