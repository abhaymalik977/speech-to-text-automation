"""Stage 2: Cross-Platform Slide OCR & Safe-Zone Spatial Layout Detection.

Runs RapidOCR (ONNX) + OpenCV vertical ink-projection word splitting and batch
word recognition (`text_recognizer`) for fast (~0.3s), identical word-level
localization across Linux, Windows, and macOS. Uses OpenCV contrast filtering
and an O(H*W) maximal empty rectangle solver to locate the open solution canvas.
"""

from __future__ import annotations

# RE, DATACLASSES, AND PATHLIB ARE USED FOR TEXT PATTERN MATCHING AND DATA STRUCTURES
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# CV2 (OPENCV) IS USED FOR IMAGE READING, DARK/LIGHT PIXEL DETECTION, AND FINDING OPEN WHITE SPACE
import cv2
# NUMPY IS USED FOR FAST PIXEL MATRIX CALCULATIONS
import numpy as np
# RAPIDOCR IS USED TO DETECT AND READ PRINTED QUESTION TEXT AND OPTIONS ON THE SLIDE
from rapidocr_onnxruntime import RapidOCR

_OCR_INSTANCE: Optional[RapidOCR] = None


# THIS FUNCTION LOADS AND REUSES THE RAPIDOCR MODEL IN MEMORY
def get_ocr() -> RapidOCR:
    global _OCR_INSTANCE
    if _OCR_INSTANCE is None:
        _OCR_INSTANCE = RapidOCR()
    return _OCR_INSTANCE


@dataclass
class BBox:
    x: float
    y: float
    w: float
    h: float
    text: str = ""
    confidence: float = 1.0
    kind: str = "line"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @property
    def x2(self) -> float:
        return self.x + self.w

    @property
    def y2(self) -> float:
        return self.y + self.h


def _recognize_word_crops(ocr: RapidOCR, crops: List[np.ndarray]) -> List[Tuple[str, float]]:
    """Run word-crop text recognition compatibly across RapidOCR 1.2/1.3/1.4+ APIs."""
    rec = getattr(ocr, "text_recognizer", None) or getattr(ocr, "text_rec", None)
    if rec is not None:
        try:
            out = rec(crops)
            if isinstance(out, tuple) and len(out) >= 1:
                items = out[0]
            elif hasattr(out, "txts"):
                txts = list(getattr(out, "txts") or [])
                scores = list(getattr(out, "scores", None) or [1.0] * len(txts))
                items = list(zip(txts, scores))
            else:
                items = out
            parsed: List[Tuple[str, float]] = []
            for item in items or []:
                if isinstance(item, (list, tuple)) and len(item) >= 1:
                    parsed.append((str(item[0]).strip(), float(item[1]) if len(item) > 1 and item[1] is not None else 1.0))
                else:
                    parsed.append((str(item).strip(), 1.0))
            if len(parsed) == len(crops):
                return parsed
        except Exception:
            pass

    # Fallback: invoke RapidOCR directly on each word crop with detection disabled
    parsed_fb: List[Tuple[str, float]] = []
    for crop in crops:
        try:
            res, _ = ocr(crop, use_det=False, use_cls=False, use_rec=True)
            if res and isinstance(res[0], (list, tuple)):
                parsed_fb.append((str(res[0][0]).strip(), float(res[0][1]) if len(res[0]) > 1 else 1.0))
            else:
                parsed_fb.append(("", 0.0))
        except Exception:
            parsed_fb.append(("", 0.0))
    return parsed_fb


# THIS FUNCTION SPLITS SENTENCE LINES INTO INDIVIDUAL WORDS USING BLANK INK GAPS SO UNDERLINES HIT EXACT WORDS
def _extract_word_tokens_cross_platform(
    img: np.ndarray, gray: np.ndarray, ocr: RapidOCR, raw_lines: List[BBox], is_dark_bg: bool = False
) -> Tuple[List[BBox], List[BBox]]:
    """Split OCR lines by visual ink gaps and recognize individual word tokens cleanly."""
    h_img, w_img = gray.shape
    crops: List[np.ndarray] = []
    crop_meta: List[Tuple[int, float, float, float, float, float]] = []  # (line_idx, x, y, w, h, conf)
    bg_luma = float(np.median(gray))

    for l_idx, line in enumerate(raw_lines):
        x0 = max(0, int(line.x))
        y0 = max(0, int(line.y))
        x1 = min(w_img, int(np.ceil(line.x2)))
        y1 = min(h_img, int(np.ceil(line.y2)))
        if x1 <= x0 or y1 <= y0:
            continue

        line_gray = gray[y0:y1, x0:x1]
        if is_dark_bg:
            ink = (line_gray > min(210.0, bg_luma + 42.0)).sum(axis=0) > 0
        else:
            ink = (line_gray < 190).sum(axis=0) > 0
        min_gap = max(4, int((y1 - y0) * 0.16))

        in_blob = False
        gap = 0
        b_start = 0
        spans: List[Tuple[int, int]] = []
        for c, has_ink in enumerate(ink):
            if has_ink:
                if not in_blob:
                    in_blob = True
                    b_start = c
                gap = 0
            elif in_blob:
                gap += 1
                if gap >= min_gap:
                    spans.append((b_start, c - gap + 1))
                    in_blob = False
        if in_blob:
            spans.append((b_start, len(ink) - gap))

        for bs, be in spans:
            if be <= bs:
                continue
            bx0 = max(0, x0 + bs - 2)
            bx1 = min(w_img, x0 + be + 2)
            by0 = max(0, y0 - 2)
            by1 = min(h_img, y1 + 2)
            crops.append(img[by0:by1, bx0:bx1])
            crop_meta.append((l_idx, float(x0 + bs), float(y0), float(be - bs), float(y1 - y0), line.confidence))

    tokens: List[BBox] = []
    if not crops:
        return list(raw_lines), tokens

    rec_res = _recognize_word_crops(ocr, crops)
    line_words: Dict[int, List[BBox]] = {i: [] for i in range(len(raw_lines))}

    for (l_idx, bx, by, bw, bh, lconf), (wtxt, wconf_raw) in zip(crop_meta, rec_res):
        wtxt = str(wtxt).strip()
        wconf = float(wconf_raw) if wconf_raw else lconf
        if not wtxt:
            continue
        tok = BBox(round(bx, 1), round(by, 1), round(bw, 1), round(bh, 1), wtxt, round(wconf, 3), "token")
        tokens.append(tok)
        line_words[l_idx].append(tok)

    # Reconstruct cleanly spaced lines and merge multi-token phrases like "(1, 2)" or "A (1, 2)"
    spaced_lines: List[BBox] = []
    merged_phrases: List[BBox] = []
    for i, ln in enumerate(raw_lines):
        wlist = line_words.get(i, [])
        if wlist:
            spaced_txt = " ".join(w.text for w in wlist)
            spaced_lines.append(BBox(ln.x, ln.y, ln.w, ln.h, spaced_txt, ln.confidence, "line"))
            # Merge parenthesized spans like "(1," + "2)" and optional leading variable "A"
            j = 0
            while j < len(wlist):
                if "(" in wlist[j].text and ")" not in wlist[j].text:
                    k = j + 1
                    while k < len(wlist) and ")" not in wlist[k].text and (k - j) <= 4:
                        k += 1
                    if k < len(wlist) and ")" in wlist[k].text:
                        grp = wlist[j : k + 1]
                        gx0 = grp[0].x
                        gx1 = grp[-1].x2
                        merged_phrases.append(
                            BBox(round(gx0, 1), ln.y, round(gx1 - gx0, 1), ln.h, " ".join(g.text for g in grp).rstrip(".,"), ln.confidence, "token")
                        )
                        if j > 0 and re.match(r"^[A-Za-z]$", wlist[j - 1].text):
                            agx0 = wlist[j - 1].x
                            merged_phrases.append(
                                BBox(round(agx0, 1), ln.y, round(gx1 - agx0, 1), ln.h, f"{wlist[j-1].text} " + " ".join(g.text for g in grp).rstrip(".,"), ln.confidence, "token")
                            )
                        j = k + 1
                        continue
                # Merge inline equation spans containing '=' (e.g. 's = 6t^2 - t^3', 't = 0')
                if wlist[j].text.strip() == "=" or ("=" in wlist[j].text and len(wlist[j].text) <= 3):
                    left_i = max(0, j - 1)
                    while left_i > 0 and re.match(r"^[A-Za-z0-9_+\-*/^()]+$", wlist[left_i - 1].text) and len(wlist[left_i - 1].text) <= 6:
                        left_i -= 1
                    right_i = min(len(wlist) - 1, j + 1)
                    while right_i + 1 < len(wlist) and re.match(r"^[A-Za-z0-9_+\-*/^().,]+$", wlist[right_i + 1].text) and not re.match(r"^(Find|the|and|or|is|at)$", wlist[right_i + 1].text, re.I):
                        right_i += 1
                    grp = wlist[left_i : right_i + 1]
                    if len(grp) >= 2:
                        ex0 = grp[0].x
                        ex1 = grp[-1].x2
                        merged_phrases.append(
                            BBox(round(ex0, 1), ln.y, round(ex1 - ex0, 1), ln.h, " ".join(g.text for g in grp).rstrip(".,"), ln.confidence, "token")
                        )
                        j = right_i + 1
                        continue
                j += 1
        else:
            spaced_lines.append(ln)

    tokens.extend(merged_phrases)
    return spaced_lines, tokens


# THIS FUNCTION FINDS MULTIPLE CHOICE OPTIONS LIKE (A), (B), (C), (D) ON THE SLIDE
def _detect_mcq_options(lines: List[BBox]) -> List[Dict[str, Any]]:
    """Identify MCQ option lines such as '(A) 3 units' or 'A. 5'."""
    options: List[Dict[str, Any]] = []
    pat = re.compile(r"^\s*\(?([A-Da-d])[\)\.\:]\s*(.+)$")
    for line in lines:
        m = pat.match(line.text.strip())
        if m:
            options.append(
                {
                    "label": m.group(1).upper(),
                    "value": m.group(2).strip(),
                    "raw": line.text.strip(),
                    "bbox": {"x": line.x, "y": line.y, "w": line.w, "h": line.h},
                }
            )
    return options


# THIS FUNCTION CALCULATES THE LARGEST EMPTY RECTANGLE AREA FOR WRITING MATH STEPS WITHOUT OVERLAPPING TEXT
def _largest_empty_rectangle(free_mask: np.ndarray) -> Tuple[int, int, int, int]:
    """Exact O(H*W) maximal-rectangle-in-binary-matrix algorithm on a grid."""
    h, w = free_mask.shape
    heights = np.zeros(w, dtype=np.int32)
    best_area = 0
    best_rect = (int(w * 0.2), int(h * 0.2), int(w * 0.7), int(h * 0.7))

    for r in range(h):
        row = free_mask[r]
        heights = np.where(row > 0, heights + 1, 0)
        stack: List[Tuple[int, int]] = []
        for c in range(w + 1):
            cur_h = int(heights[c]) if c < w else 0
            start = c
            while stack and stack[-1][1] > cur_h:
                idx, prev_h = stack.pop()
                area = prev_h * (c - idx)
                if area > best_area:
                    best_area = area
                    best_rect = (idx, r - prev_h + 1, c - idx, prev_h)
                start = idx
            if cur_h > 0 and (not stack or stack[-1][1] < cur_h):
                stack.append((start, cur_h))
    return best_rect


# THIS FUNCTION DETECTS DARK OR LIGHT BACKGROUND, IGNORES FAINT WATERMARKS, AND MARKS THE SAFE WRITING AREA
def detect_safe_zone(
    img: np.ndarray,
    ocr_lines: List[BBox],
    margin_px: int = 18,
    is_dark_bg: Optional[bool] = None,
) -> Dict[str, Any]:
    """Detect the largest open whitespace safe-zone avoiding foreground ink and logos."""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bg_luma = float(np.median(gray))
    if is_dark_bg is None:
        is_dark_bg = bg_luma < 128.0

    if is_dark_bg:
        fg_raw = (gray > min(215.0, bg_luma + 45.0)).astype(np.uint8) * 255
    else:
        fg_raw = (gray < 175).astype(np.uint8) * 255
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    fg_mask = cv2.morphologyEx(fg_raw, cv2.MORPH_CLOSE, kernel_close)

    for box in ocr_lines:
        x1 = max(0, int(box.x) - 10)
        y1 = max(0, int(box.y) - 8)
        x2 = min(w, int(np.ceil(box.x2)) + 16)
        y2 = min(h, int(np.ceil(box.y2)) + 10)
        cv2.rectangle(fg_mask, (x1, y1), (x2, y2), 255, -1)

    pad_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (35, 25))
    occupied = cv2.dilate(fg_mask, pad_kernel, iterations=1)

    occupied[:margin_px, :] = 255
    occupied[h - margin_px :, :] = 255
    occupied[:, :margin_px] = 255
    occupied[:, w - margin_px :] = 255

    scale = 4
    sw, sh = max(1, w // scale), max(1, h // scale)
    occ_small = cv2.resize(occupied, (sw, sh), interpolation=cv2.INTER_NEAREST)
    free_small = (occ_small == 0).astype(np.uint8)

    rx, ry, rw, rh = _largest_empty_rectangle(free_small)
    safe_rect = {
        "x": int(rx * scale),
        "y": int(ry * scale),
        "w": int(rw * scale),
        "h": int(rh * scale),
    }

    contours, _ = cv2.findContours(occupied, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    obstacles = []
    for cnt in contours:
        cx, cy, cw, ch = cv2.boundingRect(cnt)
        if cw * ch > 400:
            obstacles.append({"x": int(cx), "y": int(cy), "w": int(cw), "h": int(ch)})

    return {
        "safe_zone": safe_rect,
        "obstacles": obstacles,
        "watermark_ignored": True,
    }


def analyze_slide(image_path: str | Path) -> Dict[str, Any]:
    """Run fast cross-platform OCR + token localization + safe-zone analysis on a slide."""
    path = Path(image_path)
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Could not load slide image: {path}")
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    is_dark_bg = float(np.median(gray)) < 128.0

    ocr = get_ocr()
    raw_res, _ = ocr(img)
    rapid_lines: List[BBox] = []
    for box_pts, text, conf in (raw_res or []):
        xs = [float(p[0]) for p in box_pts]
        ys = [float(p[1]) for p in box_pts]
        rapid_lines.append(
            BBox(
                x=round(min(xs), 1),
                y=round(min(ys), 1),
                w=round(max(xs) - min(xs), 1),
                h=round(max(ys) - min(ys), 1),
                text=str(text).strip(),
                confidence=round(float(conf), 3),
                kind="line",
            )
        )

    lines, tokens = _extract_word_tokens_cross_platform(img, gray, ocr, rapid_lines, is_dark_bg=is_dark_bg)
    options = _detect_mcq_options(lines)
    layout = detect_safe_zone(img, lines, is_dark_bg=is_dark_bg)

    # THIS EXTRACTS GENERIC KEY TERMS (NUMBERS, COORDINATES, EQUATIONS, AND MAIN QUESTION WORDS ABOVE OPTIONS) TO UNDERLINE WHEN SPOKEN
    stopwords = {
        "between", "points", "which", "where", "there", "these", "those",
        "their", "about", "given", "units", "following", "correct", "answer",
        "option", "value", "equal", "equals", "would", "could", "should", "questions",
    }
    option_y_min = min((o["bbox"]["y"] for o in options), default=float(h)) - 6.0
    raw_terms: List[BBox] = []
    for tok in tokens:
        if tok.y >= option_y_min:
            continue
        t = tok.text.strip()
        clean = t.lower().rstrip(".,?:")
        if re.match(r"^\(.*\)$", t) or re.match(r"^[A-Za-z]\s+\(.*\)$", t) or "=" in t or re.search(r"\d", t) or (
            len(clean) >= 6 and clean not in stopwords
        ):
            raw_terms.append(tok)

    # Prefer longer composite phrases (e.g. 'A (1, 2)', 's = 6t^2 - t^3') and drop narrower overlapping child tokens
    raw_terms.sort(key=lambda b: (len(b.text), b.w), reverse=True)
    selected_terms: List[BBox] = []
    for tok in raw_terms:
        overlaps_existing = any(
            abs(tok.y - ex.y) < max(tok.h, ex.h) * 0.6
            and tok.x >= ex.x - 4.0
            and tok.x2 <= ex.x2 + 4.0
            for ex in selected_terms
        )
        if not overlaps_existing:
            selected_terms.append(tok)
    selected_terms.sort(key=lambda b: (round(b.y / 20.0), b.x))
    key_terms: List[Dict[str, Any]] = [b.to_dict() for b in selected_terms]

    return {
        "image_width": w,
        "image_height": h,
        "is_dark_bg": is_dark_bg,
        "engine": "rapidocr+opencv_tokens",
        "lines": [b.to_dict() for b in lines],
        "tokens": [b.to_dict() for b in tokens],
        "options": options,
        "key_terms": key_terms,
        "safe_zone": layout["safe_zone"],
        "obstacles": layout["obstacles"],
    }
