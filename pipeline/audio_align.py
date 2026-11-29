"""Stage 1: Audio Transcription & Word-Level Forced Alignment.

Uses FFmpeg (via imageio-ffmpeg) to decode arbitrary audio containers (.mpeg, .mp3,
.wav, .m4a, .ogg) into 16 kHz mono PCM float32, then runs faster-whisper with
word-level timestamps and VAD filtering. Also emits clean, clause-aware caption
chunks for Caption / Hybrid playback modes.
"""

from __future__ import annotations

# OS, RE, SUBPROCESS, AND PATHLIB ARE USED FOR SYSTEM THREADS, TEXT CLEANING, AND RUNNING FFMPEG
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

# IMAGEIO_FFMPEG IS USED TO DECODE ANY AUDIO FORMAT INTO CLEAN RAW AUDIO SAMPLES
import imageio_ffmpeg
# NUMPY IS USED TO STORE AUDIO WAVEFORM NUMBERS FOR WHISPER
import numpy as np
# FASTER_WHISPER IS USED FOR OFFLINE SPEECH TO TEXT AND WORD BY WORD TIMESTAMPS
from faster_whisper import WhisperModel

_MODEL_CACHE: Dict[str, WhisperModel] = {}


def default_whisper_model() -> str:
    """Use tiny.en automatically on <=2 core cloud VMs for 3x faster processing; base.en on desktop."""
    env_model = os.environ.get("WHISPER_MODEL", "").strip()
    if env_model:
        return env_model
    return "tiny.en" if (os.cpu_count() or 4) <= 2 else "base.en"


# THIS FUNCTION LOADS THE WHISPER SPEECH RECOGNITION MODEL OFFLINE FROM LOCAL CACHE
def get_whisper_model(model_size: Optional[str] = None) -> WhisperModel:
    """Load WhisperModel from local cache offline first, downloading only if missing."""
    model_size = model_size or default_whisper_model()
    if model_size not in _MODEL_CACHE:
        threads = min(8, os.cpu_count() or 4)
        try:
            _MODEL_CACHE[model_size] = WhisperModel(
                model_size,
                device="cpu",
                compute_type="int8",
                cpu_threads=threads,
                local_files_only=True,
            )
        except Exception:
            _MODEL_CACHE[model_size] = WhisperModel(
                model_size,
                device="cpu",
                compute_type="int8",
                cpu_threads=threads,
            )
    return _MODEL_CACHE[model_size]


# THIS FUNCTION CONVERTS MP3, MPEG, WAV, M4A, OR ANY AUDIO FILE INTO 16KHZ MONO AUDIO NUMBERS
def decode_audio_pcm16k(audio_path: str | Path) -> tuple[np.ndarray, float]:
    """Decode any audio/video file to 16kHz mono float32 waveform and exact duration."""
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    proc = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-i",
            str(audio_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "f32le",
            "pipe:1",
        ],
        capture_output=True,
        check=True,
    )
    samples = np.frombuffer(proc.stdout, dtype=np.float32)
    duration = round(len(samples) / 16000.0, 3)
    return samples, duration


# THIS FUNCTION FIXES COMMON SPOKEN MATH WORD MISTAKES LIKE UNDER ROUTE TO UNDER ROOT OR X2 TO X SUBSCRIPT 2
def normalize_math_asr_text(text: str) -> str:
    """Fix frequent Whisper homophones in Indian STEM lectures for clean captions."""
    replacements = [
        (r"\bWe do that\b", "We know that"),
        (r"\bunder route\b", "under root"),
        (r"\bunder-route\b", "under root"),
        (r"\bx2\b", "x₂"),
        (r"\bx1\b", "x₁"),
        (r"\by2\b", "y₂"),
        (r"\by1\b", "y₁"),
        (r"\bz2\b", "z₂"),
        (r"\bz1\b", "z₁"),
    ]
    out = text
    for pat, repl in replacements:
        out = re.sub(pat, repl, out, flags=re.IGNORECASE)
    return out


def _normalize_word_sequence(words: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Normalize single-word and adjacent multi-word ASR homophones."""
    out = [dict(w) for w in words]
    for i in range(len(out)):
        low = out[i]["word"].strip().lower()
        # "We do that" -> "We know that"
        if (
            i + 2 < len(out)
            and low == "we"
            and out[i + 1]["word"].strip().lower() == "do"
            and out[i + 2]["word"].strip().lower().startswith("that")
        ):
            out[i + 1]["word"] = "know"
        # "under route" -> "under root"
        if (
            i + 1 < len(out)
            and low == "under"
            and re.sub(r"[^a-z]", "", out[i + 1]["word"].lower()) == "route"
        ):
            out[i + 1]["word"] = re.sub(r"route", "root", out[i + 1]["word"], flags=re.IGNORECASE)
    return out


def build_caption_chunks(words: List[Dict[str, Any]], max_chars: int = 86) -> List[Dict[str, Any]]:
    """Group word-level tokens into natural 1-2 line teleprompter caption chunks."""
    if not words:
        return []

    words = _normalize_word_sequence(words)
    chunks: List[Dict[str, Any]] = []
    cur_words: List[Dict[str, Any]] = []
    cur_len = 0

    for i, w in enumerate(words):
        token = normalize_math_asr_text(w["word"])
        gap = (w["start"] - cur_words[-1]["end"]) if cur_words else 0.0
        ends_sentence = bool(cur_words and re.search(r"[.?!]$", cur_words[-1]["display"]))
        ends_clause = bool(cur_words and re.search(r"[,;:]$", cur_words[-1]["display"]) and cur_len > 42)

        should_split = (
            cur_words
            and (
                ends_sentence
                or ends_clause
                or gap > 0.65
                or (cur_len + 1 + len(token) > max_chars)
            )
        )
        if should_split:
            chunks.append(_finalize_chunk(len(chunks) + 1, cur_words, next_start=w["start"]))
            cur_words = []
            cur_len = 0

        entry = {
            "word": w["word"],
            "display": token,
            "start": w["start"],
            "end": w["end"],
        }
        cur_words.append(entry)
        cur_len += len(token) + (1 if len(cur_words) > 1 else 0)

    if cur_words:
        chunks.append(_finalize_chunk(len(chunks) + 1, cur_words, next_start=None))

    return chunks


def _finalize_chunk(
    idx: int, chunk_words: List[Dict[str, Any]], next_start: Optional[float]
) -> Dict[str, Any]:
    start = chunk_words[0]["start"]
    last_end = chunk_words[-1]["end"]
    # Hold caption card briefly until the next chunk starts (capped at +0.7s)
    hold_end = last_end + 0.45
    if next_start is not None:
        hold_end = min(max(last_end + 0.05, next_start - 0.04), last_end + 0.85)
    return {
        "id": f"cap_{idx}",
        "start": round(start, 3),
        "end": round(hold_end, 3),
        "speech_end": round(last_end, 3),
        "text": " ".join(w["display"] for w in chunk_words),
        "words": chunk_words,
    }


def align_audio(audio_path: str | Path, model_size: Optional[str] = None) -> Dict[str, Any]:
    """Transcribe audio and extract word-level timestamps."""
    model_size = model_size or default_whisper_model()
    path = Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    samples, duration = decode_audio_pcm16k(path)
    model = get_whisper_model(model_size)
    segments_gen, info = model.transcribe(
        samples,
        beam_size=1,
        word_timestamps=True,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 350},
    )

    segments: List[Dict[str, Any]] = []
    words: List[Dict[str, Any]] = []
    transcript_parts: List[str] = []

    for seg in segments_gen:
        seg_text = seg.text.strip()
        transcript_parts.append(seg_text)
        seg_words = []
        for wd in (seg.words or []):
            tok = wd.word.strip()
            if not tok:
                continue
            item = {
                "word": tok,
                "start": round(float(wd.start), 3),
                "end": round(float(wd.end), 3),
                "prob": round(float(getattr(wd, "probability", 1.0)), 3),
            }
            words.append(item)
            seg_words.append(item)
        segments.append(
            {
                "start": round(float(seg.start), 3),
                "end": round(float(seg.end), 3),
                "text": seg_text,
                "words": seg_words,
            }
        )

    raw_transcript = " ".join(transcript_parts).strip()
    captions = build_caption_chunks(words)

    return {
        "duration": duration,
        "language": getattr(info, "language", "en"),
        "model": f"faster-whisper-{model_size}",
        "raw_transcript": raw_transcript,
        "clean_transcript": normalize_math_asr_text(raw_transcript),
        "segments": segments,
        "words": words,
        "captions": captions,
    }


def concat_audio_files(audio_paths: List[Path], out_path: Path) -> Path:
    """Normalize and concatenate multiple audio clips of any format into one M4A."""
    if len(audio_paths) == 1:
        return audio_paths[0]
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    inputs: List[str] = []
    filter_parts: List[str] = []
    for idx, p in enumerate(audio_paths):
        inputs.extend(["-i", str(p)])
        filter_parts.append(f"[{idx}:a:0]aformat=sample_rates=44100:channel_layouts=stereo[a{idx}]")
    concat_inputs = "".join(f"[a{i}]" for i in range(len(audio_paths)))
    filter_complex = ";".join(filter_parts) + f";{concat_inputs}concat=n={len(audio_paths)}:v=0:a=1[outa]"
    subprocess.run(
        [ffmpeg, "-y", *inputs, "-filter_complex", filter_complex, "-map", "[outa]", "-c:a", "aac", "-b:a", "192k", str(out_path)],
        capture_output=True,
        check=True,
    )
    return out_path


def slice_audio_and_alignment(
    audio_path: Path,
    audio_data: Dict[str, Any],
    slide_count: int,
    out_dir: Path,
    slide_hints: Optional[List[str]] = None,
) -> List[tuple[Path, Dict[str, Any]]]:
    """Split a single narration track across N slides at natural slide-cue/sentence boundaries."""
    if slide_count <= 1:
        return [(audio_path, audio_data)]

    total_dur = float(audio_data["duration"])
    words = audio_data.get("words", [])
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    out_dir.mkdir(parents=True, exist_ok=True)

    # First check for explicit spoken slide transitions ("slide 2", "second slide", "next slide", etc.)
    explicit_splits: Dict[int, float] = {}
    num_words = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}
    ord_words = {2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth"}
    for idx in range(len(words) - 1):
        w0 = re.sub(r"[^a-z0-9]", "", words[idx]["word"].lower())
        w1 = re.sub(r"[^a-z0-9]", "", words[idx + 1]["word"].lower())
        for s_num in range(2, slide_count + 1):
            if s_num in explicit_splits:
                continue
            if (w0 == "slide" and w1 in (str(s_num), num_words.get(s_num, ""))) or (
                w0 == ord_words.get(s_num, "") and w1 == "slide"
            ):
                explicit_splits[s_num] = float(words[idx]["start"])

    # Determine N-1 split boundaries
    boundaries = [0.0]
    for i in range(1, slide_count):
        s_num = i + 1
        if s_num in explicit_splits and explicit_splits[s_num] > boundaries[-1] + 0.4:
            boundaries.append(round(max(0.0, explicit_splits[s_num] - 0.05), 3))
            continue

        target_t = total_dur * (i / slide_count)
        best_t = target_t
        if words:
            best_score = float("inf")
            for w in words:
                t_cand = float(w["end"])
                if t_cand <= boundaries[-1] + 0.5 or t_cand >= total_dur - 0.5:
                    continue
                dist = abs(t_cand - target_t)
                punct_bonus = -1.2 if re.search(r"[.?!]$", w["word"]) else 0.0
                score = dist + punct_bonus
                if score < best_score:
                    best_score = score
                    best_t = t_cand
        boundaries.append(round(best_t, 3))
    boundaries.append(total_dur)

    sliced: List[tuple[Path, Dict[str, Any]]] = []
    for idx in range(slide_count):
        s0, s1 = boundaries[idx], boundaries[idx + 1]
        clip_dur = max(0.5, round(s1 - s0, 3))
        clip_path = out_dir / f"audio_slide_{idx+1:02d}.m4a"
        subprocess.run(
            [ffmpeg, "-y", "-i", str(audio_path), "-vn", "-ss", f"{s0:.3f}", "-to", f"{s1:.3f}", "-c:a", "aac", "-b:a", "192k", str(clip_path)],
            capture_output=True,
            check=True,
        )
        sub_words = []
        for w in words:
            if w["end"] > s0 and w["start"] < s1:
                sub_words.append({
                    "word": w["word"],
                    "start": round(max(0.0, w["start"] - s0), 3),
                    "end": round(min(clip_dur, max(0.05, w["end"] - s0)), 3),
                    "prob": w.get("prob", 1.0),
                })
        raw_txt = " ".join(w["word"] for w in sub_words).strip()
        sub_segs = []
        for seg in audio_data.get("segments", []):
            if seg["end"] > s0 and seg["start"] < s1:
                sub_segs.append({
                    "start": round(max(0.0, seg["start"] - s0), 3),
                    "end": round(min(clip_dur, seg["end"] - s0), 3),
                    "text": seg["text"],
                    "words": [w for w in sub_words if w["start"] >= seg["start"] - s0 - 0.1 and w["end"] <= seg["end"] - s0 + 0.1],
                })
        sliced.append(
            (
                clip_path,
                {
                    "duration": clip_dur,
                    "language": audio_data.get("language", "en"),
                    "model": audio_data.get("model", "faster-whisper-base.en"),
                    "raw_transcript": raw_txt,
                    "clean_transcript": normalize_math_asr_text(raw_txt),
                    "segments": sub_segs,
                    "words": sub_words,
                    "captions": build_caption_chunks(sub_words),
                },
            )
        )
    return sliced
