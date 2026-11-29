#!/usr/bin/env python3
"""High-speed CLI entry point for Speech to Text Automation."""

from __future__ import annotations

# ARGPARSE, JSON, TIME, THREADPOOLEXECUTOR, AND PATHLIB ARE USED FOR COMMAND LINE INPUTS, SAVING JSON DATA, TIMING, AND RUNNING TASKS IN PARALLEL
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# THESE ARE OUR OWN PROJECT MODULES FOR AUDIO TIMESTAMPS, PEN GLYPHS, OCR LAYOUT, MATH TIMELINE PLANNING, AND MP4 VIDEO RENDERING
from pipeline.audio_align import align_audio
from pipeline.glyph_builder import save_glyph_table
from pipeline.ocr_layout import analyze_slide
from pipeline.timeline_planner import plan_timeline
from pipeline.video_exporter import export_video


# THIS MAIN FUNCTION RUNS ALL STAGES FROM SLIDE IMAGE AND AUDIO TO THE FINAL ANNOTATED MP4 VIDEO
def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Speech to Text Automation Pipeline")
    parser.add_argument("--image", required=True, help="Slide image path")
    parser.add_argument("--audio", required=True, help="Teacher audio path")
    parser.add_argument("--mode", default="board", choices=["board", "caption", "hybrid"], help="Annotation mode")
    parser.add_argument("--fps", type=int, default=30, help="Output video framerate")
    parser.add_argument("--timeline-out", default=None, help="Optional path to save compiled JSON timeline")
    parser.add_argument("--video-out", default=str(root / "output.mp4"), help="Output MP4 file path")
    parser.add_argument("--skip-video", action="store_true", help="Only run stages 1-4 without exporting video")
    parser.add_argument("--whisper-model", default="base.en", help="faster-whisper model size")
    args = parser.parse_args()

    t0 = time.perf_counter()
    save_glyph_table(root / "data" / "stroke_glyphs.json")

    print(f"[Stage 1 & 2] Running OCR layout + Whisper alignment in parallel...")
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_ocr = pool.submit(analyze_slide, args.image)
        f_aud = pool.submit(align_audio, args.audio, args.whisper_model)
        ocr_data = f_ocr.result()
        audio_data = f_aud.result()

    print(f"  -> OCR={ocr_data['engine']}, lines={len(ocr_data['lines'])}, safe_zone={ocr_data['safe_zone']}")
    print(f"  -> Audio={audio_data['duration']}s, words={len(audio_data['words'])}, captions={len(audio_data['captions'])}")

    print("[Stage 3 & 4] Planning unified timeline and compiling single-line vector strokes...")
    timeline = plan_timeline(ocr_data, audio_data)
    print(f"  -> Planner={timeline['meta']['planner']}, annotations={len(timeline['annotations'])}")

    if args.timeline_out:
        tl_path = Path(args.timeline_out)
        tl_path.parent.mkdir(parents=True, exist_ok=True)
        tl_path.write_text(json.dumps(timeline, indent=2), encoding="utf-8")
        print(f"  -> Saved timeline JSON: {tl_path}")

    if not args.skip_video:
        print(f"[Stage 5] Exporting {args.mode} mode video @ {args.fps} FPS -> {args.video_out}")
        export_video(args.image, args.audio, timeline, args.video_out, mode=args.mode, fps=args.fps)
        print(f"  -> Exported MP4: {args.video_out}")

    print(f"Pipeline finished in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
