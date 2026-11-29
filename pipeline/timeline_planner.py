"""Stage 3: Generic Annotation Timeline Planner.

Generates a single shared timestamped JSON timeline combining:
1. OCR bounding boxes & OpenCV safe-zone coordinates (Stage 2)
2. Whisper word-level timestamps & clean caption chunks (Stage 1)
3. Handwriting annotation primitives (underline, circle, arrow, math_expr, box, checkmark)

Supports two completely general-purpose planning paths:
- Optional Live LLM Planner (OpenAI / Gemini API structured JSON generation)
- Zero-API Local Heuristic Planner (general spoken-math & key-term parser)
"""

from __future__ import annotations

# JSON, OS, RE, AND URLLIB ARE USED FOR FORMATTING TIMELINE DATA, CHECKING OPTIONAL API KEYS, AND TEXT PARSING
import json
import os
import re
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

# STROKE_ENGINE IS USED HERE TO MEASURE FORMULA WIDTHS AND COMPILE PEN STROKES FOR MATH STEPS
from pipeline.stroke_engine import (
    _measure_ast,
    _parse_math_ast,
    compile_annotation_strokes,
    compile_timeline,
    load_glyphs,
)


_NUM_WORD_MAP = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
}


def _norm_spoken_tok(tok: str) -> str:
    c = re.sub(r"[^a-z0-9]", "", tok.lower())
    return _NUM_WORD_MAP.get(c, c)


# THIS HELPER FINDS THE EXACT SECOND WHEN A SPECIFIC SPOKEN WORD APPEARS IN THE AUDIO
def _find_word_time(words: List[Dict[str, Any]], query: str, after_sec: float = 0.0) -> Optional[Tuple[float, float]]:
    q_clean = _norm_spoken_tok(query)
    if not q_clean:
        return None
    for w in words:
        if w["start"] < after_sec:
            continue
        cleaned = _norm_spoken_tok(w["word"])
        if cleaned == q_clean or (len(q_clean) >= 3 and q_clean in cleaned):
            return float(w["start"]), float(w["end"])
    return None


# THIS HELPER MATCHES MULTI-WORD KEY PHRASES (SUCH AS "A (1, 2)" OR "(4, 6)" OR OPTIONS LIKE "3 UNITS") TO AUDIO TIMESTAMPS
def _find_phrase_time(
    words: List[Dict[str, Any]],
    phrase: str,
    after_sec: float = 0.0,
    max_sec: Optional[float] = None,
) -> Optional[Tuple[float, float]]:
    raw_parts = re.findall(r"[A-Za-z0-9]+", phrase.lower())
    q_toks = [_norm_spoken_tok(p) for p in raw_parts if _norm_spoken_tok(p)]
    if not q_toks:
        return None

    # Expand compact joined tokens (e.g. "x2" -> ["x", "2"]) into a flat token stream from spoken words
    stream: List[Tuple[str, float, float]] = []
    for w in words:
        ws, we = float(w["start"]), float(w["end"])
        if ws < after_sec:
            continue
        if max_sec is not None and ws > max_sec:
            break
        parts = re.findall(r"[a-z]+|[0-9]+", w["word"].lower())
        if len(parts) > 1:
            for p in parts:
                np_tok = _norm_spoken_tok(p)
                if np_tok:
                    stream.append((np_tok, ws, we))
        else:
            np_tok = _norm_spoken_tok(w["word"])
            if np_tok:
                stream.append((np_tok, ws, we))

    if len(q_toks) == 1:
        qt = q_toks[0]
        for tok, ws, we in stream:
            if tok == qt or tok.rstrip("s") == qt.rstrip("s") or (len(qt) >= 4 and qt in tok):
                return ws, we
        return None

    skip_fillers = {"comma", "and", "of", "at", "equals", "equal", "is", "to"}
    for i, (tok, ts0, _) in enumerate(stream):
        if tok != q_toks[0] and tok.rstrip("s") != q_toks[0].rstrip("s"):
            continue
        qi = 1
        j = i + 1
        te_last = stream[i][2]
        while qi < len(q_toks) and j < len(stream) and (j - i) <= len(q_toks) + 5:
            cand, c_s, c_e = stream[j]
            if c_s - te_last > 1.8:
                break
            target = q_toks[qi]
            if cand == target or cand.rstrip("s") == target.rstrip("s") or (len(target) >= 4 and target in cand):
                te_last = c_e
                qi += 1
            elif cand not in skip_fillers and target not in cand:
                # Allow 1 stray bridge token inside equations ("squared", "cubed", etc.)
                if (j - i) > len(q_toks) + 2:
                    break
            j += 1
        if qi == len(q_toks):
            return ts0, te_last
    return None


# THIS FUNCTION SPLITS SPOKEN WORDS INTO NATURAL PHRASES AT PUNCTUATION, PAUSES, AND STEP CONNECTORS
def _split_words_into_clauses(words: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Split word stream into crisp sentence/clause steps at punctuation or pauses."""
    if not words:
        return []
    clauses: List[Dict[str, Any]] = []
    cur: List[Dict[str, Any]] = []
    connectors = {"therefore", "hence", "thus", "then", "next", "which"}

    for idx, w in enumerate(words):
        tok = w["word"].strip()
        low = re.sub(r"[^a-z]", "", tok.lower())
        prev_end = cur[-1]["end"] if cur else w["start"]
        gap = w["start"] - prev_end
        prev_punct = bool(cur and re.search(r"[.?!;]$", cur[-1]["word"]))
        prev_comma = bool(cur and re.search(r",$", cur[-1]["word"]) and len(cur) >= 3)
        next_low = re.sub(r"[^a-z]", "", words[idx + 1]["word"].lower()) if idx + 1 < len(words) else ""
        is_step_phrase = (low == "so" and next_low in {"we", "the", "option", "d", "x", "t"})

        if cur and (
            prev_punct
            or prev_comma
            or gap > 0.30
            or (low in connectors and len(cur) >= 3)
            or (is_step_phrase and len(cur) >= 4)
        ):
            clauses.append({
                "start": cur[0]["start"],
                "end": cur[-1]["end"],
                "text": " ".join(x["word"] for x in cur),
            })
            cur = []
        cur.append(w)

    if cur:
        clauses.append({
            "start": cur[0]["start"],
            "end": cur[-1]["end"],
            "text": " ".join(x["word"] for x in cur),
        })
    return clauses


# THIS FUNCTION CONVERTS SPOKEN TEACHER MATH PHRASES INTO WRITTEN SYMBOLS LIKE FRACTIONS, SQUARE ROOTS, AND POWERS
def _spoken_to_math_expr(text: str) -> str:
    """Convert natural spoken math phrasing into concise symbolic math notation."""
    s = " " + text.lower() + " "
    # Strip trailing polite filler or conversational pauses before math parsing
    s = re.sub(r"\b(?:okay|thank you|hello students|hello everyone)\b", " ", s)

    # Variable subscripts & derivatives/fractions
    s = re.sub(r"\b([xyz])\s*([123])\b", r"\1_\2", s)
    s = re.sub(r"\bd\s*([a-z])\s*(?:by|over|divided\s+by)\s*d\s*([a-z])\b", r"\\frac{d\1}{d\2}", s)
    s = re.sub(r"\b(\d+|[a-z])\s+divided\s+by\s+(\d+|[a-z])\b", r"\\frac{\1}{\2}", s)

    # Operators & symbols
    s = re.sub(r"\b(?:is\s+equal\s+to|equals|is\s+given\s+as|is\s+given\s+by|given\s+as|comes\s+out\s+to\s+be|will\s+be\s+equal\s+to|will\s+be|we\s+get)\b", " = ", s)
    s = re.sub(r"\bplus\s+or\s+minus\b", " ± ", s)
    s = re.sub(r"\bplus\b", " + ", s)
    s = re.sub(r"\bminus\b", " - ", s)
    s = re.sub(r"\btimes\b|\bmultiplied\s+by\b|\binto\b", " × ", s)
    s = re.sub(r"\bdegrees?\b", "°", s)
    s = re.sub(r"\btheta\b", "θ", s)
    s = re.sub(r"\balpha\b", "α", s)
    s = re.sub(r"\bbeta\b", "β", s)
    s = re.sub(r"\bpi\b", "π", s)
    s = re.sub(r"\bcine\b", "sin", s)
    s = re.sub(r"\b(?:first|second|third|fourth|fifth|next)\s+slide\b", " ", s)
    s = re.sub(r"\bslide\s+(?:\d+|one|two|three|four|five)\b", " ", s)

    # Powers & grouped "whole square" expressions like (x_2 - x_1)^2 or (4 - 1)^2
    s = re.sub(r"([a-z0-9_]+\s*[+-]\s*[a-z0-9_]+)\s+whole\s+square", r"(\1)^2", s)
    s = re.sub(r"\bwhole\s+square\b", "^2", s)
    s = re.sub(r"\bsquared?\b", "^2", s)
    s = re.sub(r"\bcubed?\b", "^3", s)
    s = re.sub(r"\b(\d+)\s+([a-z])\b", r"\1\2", s)

    # Radicals (applied after grouped whole-square terms so inner parens stay intact)
    s = re.sub(r"\bunder\s+(?:root|route)\s+(?:of\s+)?([^,.]+)", lambda m: f"\\sqrt{{{m.group(1).strip()}}}", s)
    s = re.sub(r"\bsquare\s+root\s+(?:of\s+)?([^,.]+)", lambda m: f"\\sqrt{{{m.group(1).strip()}}}", s)

    # Strip conversational filler words to keep handwritten formula concise
    fillers = [
        "so", "the", "question", "reads", "as", "we know that", "we do that",
        "doing this calculation", "we will get", "we will also write", "we will write",
        "which will be", "which", "comes out to", "therefore", "hence",
        "let us", "let's", "solve", "for", "from", "here", "now", "we have",
        "subtracting", "adding", "multiplying", "dividing", "in", "by",
        "answer", "option", "number", "and", "value", "of", "is", "to", "be",
        "that", "this", "find", "write", "also",
    ]
    for f in fillers:
        s = re.sub(rf"\b{re.escape(f)}\b", " ", s)
    s = re.sub(r"\s+\^", "^", s)
    s = re.sub(r"[.,;:!?]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()

    # Keep long prose left-hand sides concise (e.g. "distance between 2 points = ..." -> "= ...")
    if "=" in s:
        lhs, rhs = s.split("=", 1)
        lhs_words = [w for w in lhs.strip().split(" ") if w]
        if len(lhs_words) >= 3 and not re.search(r"[+\-×\\^_]", lhs):
            s = f"= {rhs.strip()}"
    s = re.sub(r"^\s*=\s*", "⇒ ", s)
    if s.count("{") > s.count("}"):
        s += "}" * (s.count("{") - s.count("}"))
    return s


# THIS FUNCTION SCALES DOWN FONT SIZE IF AN EQUATION IS WIDER THAN THE SAFE WRITING ZONE
def _fit_expr_to_width(expr: str, max_width: float, desired_size: float) -> Tuple[str, float]:
    """Scale or trim an expression so its vector stroke width stays inside safe_zone."""
    glyphs = load_glyphs()
    size = desired_size
    while size >= 15.0:
        w, _, _ = _measure_ast(_parse_math_ast(expr), size, glyphs)
        if w <= max_width:
            return expr, round(size, 1)
        size -= 1.5
    words = expr.split(" ")
    while len(words) > 2:
        words.pop()
        cand = " ".join(words)
        w, _, _ = _measure_ast(_parse_math_ast(cand), 16.0, glyphs)
        if w <= max_width:
            return cand, 16.0
    return expr[:44], 15.0


# THIS HELPER DETECTS WHETHER A SPOKEN CLAUSE IS JUST READING THE PRINTED QUESTION OR OPTIONS ALOUD
def _is_reading_printed_text(clause_text: str, ocr_data: Dict[str, Any]) -> bool:
    txt_l = clause_text.lower()
    if any(p in txt_l for p in ("question reads", "options are", "option number")):
        return True
    if any(k in txt_l for k in ("=", "equal", "plus", "minus", "root", "square", "cube", "divided", "multiplied", "times")):
        return False

    q_words = set()
    for ln in ocr_data.get("lines", []):
        for wd in re.findall(r"[a-z0-9]+", ln["text"].lower()):
            q_words.add(wd)
    c_words = re.findall(r"[a-z0-9]+", txt_l)
    if not c_words or not q_words:
        return False
    overlap = sum(1 for w in c_words if w in q_words) / len(c_words)
    return overlap >= 0.65


# THIS OFFLINE PLANNER CREATES HANDWRITTEN STEPS, ARROWS, ANSWER BOX, AND OPTION TICK FOR ANY NEW UPLOADED QUESTION
def plan_heuristic_timeline(ocr_data: Dict[str, Any], audio_data: Dict[str, Any]) -> Dict[str, Any]:
    """Zero-API generic planner for any uploaded question slide + narration."""
    img_w = float(ocr_data.get("image_width", 1024))
    img_h = float(ocr_data.get("image_height", 576))
    is_dark = bool(ocr_data.get("is_dark_bg", False))
    ink_color = "#f8fafc" if is_dark else "#1e2430"
    accent_color = "#f87171" if is_dark else "#b91c1c"
    tick_color = "#4ade80" if is_dark else "#15803d"

    safe = dict(ocr_data.get("safe_zone") or {"x": img_w * 0.2, "y": img_h * 0.25, "w": img_w * 0.72, "h": img_h * 0.65})
    if safe["w"] < 140 or safe["h"] < 80:
        safe = {
            "x": round(img_w * 0.12),
            "y": round(img_h * 0.55),
            "w": round(img_w * 0.80),
            "h": round(img_h * 0.38),
        }

    words = audio_data.get("words", [])
    segments = audio_data.get("segments", [])
    key_terms = ocr_data.get("key_terms", [])
    options = ocr_data.get("options", [])
    duration = max(0.8, float(audio_data.get("duration") or 1.0))

    annotations: List[Dict[str, Any]] = []
    steps: List[Dict[str, Any]] = []

    # 1. Match OCR key phrases/terms (such as "distance", "A (1, 2)", "(4, 6)", equations) to spoken timestamps
    used_terms = set()
    option_y_min = min((o["bbox"]["y"] for o in options), default=img_h) - 6.0
    placed_u: List[Tuple[float, float, float]] = []
    for term in key_terms[:12]:
        if float(term["y"]) >= option_y_min:
            continue
        txt = term["text"].strip()
        clean_t = re.sub(r"[^a-z0-9]", "", txt.lower())
        if len(clean_t) < 2 or clean_t in used_terms:
            continue
        wt = _find_phrase_time(words, txt, 0.0, max_sec=min(duration * 0.75, 25.0)) or _find_phrase_time(words, txt, 0.0)
        if wt:
            tx1 = round(max(2.0, float(term["x"]) - 2.0), 1)
            tx2 = round(min(img_w - 2.0, float(term["x"]) + float(term["w"]) + 2.0), 1)
            uy = round(min(img_h - 4.0, float(term["y"]) + float(term["h"]) + 2.0), 1)
            if any(abs(uy - py) < 10.0 and not (tx2 <= px1 or tx1 >= px2) for px1, py, px2 in placed_u):
                continue
            used_terms.add(clean_t)
            placed_u.append((tx1, uy, tx2))
            ann_id = f"ann_u_{len(annotations) + 1}"
            is_first = len(annotations) == 0
            annotations.append(
                {
                    "id": ann_id,
                    "type": "underline",
                    "t_start": round(max(0.05, wt[0] - 0.1), 2),
                    "t_end": round(min(duration, max(wt[0] + 0.35, wt[1] + 0.15)), 2),
                    "x1": tx1,
                    "y1": uy,
                    "x2": tx2,
                    "y2": uy,
                    "color": accent_color if is_first else ink_color,
                    "stroke_width": 2.3,
                    "modes": ["board", "caption", "hybrid"],
                    "mode_styles": {"caption": {"color": "#2563eb", "style": "double"}} if is_first else {},
                }
            )

    # 1b. Temporary underlines while reading MCQ options aloud (each disappears as the next option begins)
    if options and words:
        opt_intro = _find_phrase_time(words, "options", 0.0, max_sec=duration * 0.65)
        ans_t_hint = (_find_word_time(words, "option", max(0.0, duration - 15.0)) or (duration * 0.78, duration))[0]
        read_start = max(0.0, opt_intro[0] - 0.3) if opt_intro else 0.0
        read_limit = max(read_start + 2.0, min(duration * 0.72, ans_t_hint - 1.5))
        cursor_t = read_start
        opt_reads: List[Tuple[Dict[str, Any], float, float]] = []
        for opt in options:
            wt = (
                _find_phrase_time(words, f"{opt['label']} {opt['value']}", after_sec=cursor_t, max_sec=read_limit)
                or _find_phrase_time(words, opt["value"], after_sec=cursor_t, max_sec=read_limit)
            )
            if wt:
                if opt_reads and (wt[0] - opt_reads[-1][2]) > 8.0:
                    continue
                opt_reads.append((opt, wt[0], wt[1]))
                cursor_t = wt[1]

        if len(opt_reads) >= 2:
            for o_idx, (opt, ts, te) in enumerate(opt_reads):
                ob = opt["bbox"]
                if o_idx + 1 < len(opt_reads):
                    t_hide = round(max(ts + 0.25, opt_reads[o_idx + 1][1]), 2)
                else:
                    t_hide = round(min(duration - 0.1, te + 0.55), 2)
                t_s = round(max(0.05, ts - 0.04), 2)
                t_e = round(min(t_hide - 0.04, max(t_s + 0.22, min(te, t_s + 0.55))), 2)
                uy_opt = round(min(img_h - 4.0, float(ob["y"]) + float(ob["h"]) + 2.0), 1)
                annotations.append(
                    {
                        "id": f"ann_u_read_opt_{opt['label'].lower()}",
                        "type": "underline",
                        "t_start": t_s,
                        "t_end": max(t_s + 0.16, t_e),
                        "t_hide": t_hide,
                        "x1": round(max(2.0, float(ob["x"]) - 2.0), 1),
                        "y1": uy_opt,
                        "x2": round(min(img_w - 2.0, float(ob["x"]) + float(ob["w"]) + 2.0), 1),
                        "y2": uy_opt,
                        "color": accent_color,
                        "stroke_width": 2.2,
                        "modes": ["board", "caption", "hybrid"],
                    }
                )

    # 2. Extract math-bearing derivation clauses (skipping mere reading of question/options)
    clauses = _split_words_into_clauses(words) if words else segments
    math_segs = []
    for seg in clauses:
        txt_l = seg["text"].lower()
        if re.search(r"\boption\s+(?:number\s+)?[a-d]\b", txt_l):
            continue
        if _is_reading_printed_text(seg["text"], ocr_data):
            continue
        if any(k in txt_l for k in ("=", "equal", "plus", "minus", "root", "square", "cube", "derivative", "divided", "multiplied", "times", "degree", "theta")) or re.search(r"\d", txt_l):
            expr = _spoken_to_math_expr(seg["text"])
            if 2 <= len(expr) <= 84:
                math_segs.append((seg["start"], seg["end"], expr))

    if not math_segs and clauses:
        for seg in clauses[:5]:
            txt_l = seg["text"].lower()
            if re.search(r"\boption\s+(?:number\s+)?[a-d]\b", txt_l) or _is_reading_printed_text(seg["text"], ocr_data):
                continue
            short = re.sub(r"\b(?:so it is called|it is called|therefore|so)\b", "", seg["text"], flags=re.IGNORECASE)
            short = re.sub(r"[^A-Za-z0-9\s+\-=().,]", "", short).strip()
            if len(short) >= 4:
                math_segs.append((seg["start"], seg["end"], short[:42]))

    max_lines = max(1, min(8, int(safe["h"] // 44)))
    chosen_segs = math_segs[:max_lines]
    base_size = max(16.0, min(26.0, min(safe["w"] / 23.0, safe["h"] / max(2.8, len(chosen_segs) * 1.85))))
    line_step = min(68.0, max(36.0, (safe["h"] - 20.0) / max(1, len(chosen_segs))))
    start_x = min(img_w - 80.0, float(safe["x"]) + 18.0)
    max_expr_w = max(80.0, min(img_w - start_x - 16.0, float(safe["w"]) - 36.0))
    cur_y = min(img_h - 32.0, float(safe["y"]) + 24.0)

    last_math_ann: Optional[Dict[str, Any]] = None
    for idx, (ts, te, raw_expr) in enumerate(chosen_segs):
        if cur_y > img_h - 24.0:
            break
        expr, fitted_sz = _fit_expr_to_width(raw_expr, max_expr_w, base_size)
        ann = compile_annotation_strokes(
            {
                "id": f"ann_math_{idx + 1}",
                "type": "math_expr",
                "t_start": round(min(duration - 0.3, ts), 2),
                "t_end": round(min(duration - 0.05, max(ts + 0.6, te)), 2),
                "x": round(start_x, 1),
                "y": round(cur_y, 1),
                "size": fitted_sz,
                "expr": expr,
                "color": ink_color,
                "stroke_width": 2.3,
                "modes": ["board", "hybrid"],
            },
            seed_offset=idx * 77,
        )
        annotations.append(ann)
        steps.append({"id": f"step_{idx + 1}", "title": f"Step {idx + 1}: {expr[:22]}", "t": round(ts, 2)})
        if idx > 0 and last_math_ann and "computed_bbox" in last_math_ann and "computed_bbox" in ann:
            pb = last_math_ann["computed_bbox"]
            cb = ann["computed_bbox"]
            annotations.append(
                {
                    "id": f"ann_arr_{idx}",
                    "type": "arrow",
                    "t_start": round(max(last_math_ann["t_end"], ts - 0.4), 2),
                    "t_end": round(min(duration, ts + 0.1), 2),
                    "x1": round(max(4.0, pb["x"] + 6), 1),
                    "y1": round(min(img_h - 6.0, pb["y"] + pb["h"] + 3), 1),
                    "x2": round(max(4.0, cb["x"] - 6), 1),
                    "y2": round(min(img_h - 6.0, cb["y"] + cb["h"] * 0.45), 1),
                    "curve": 10.0,
                    "color": ink_color,
                    "stroke_width": 2.0,
                    "modes": ["board", "hybrid"],
                }
            )
        last_math_ann = ann
        cur_y += line_step

    if last_math_ann and "computed_bbox" in last_math_ann:
        fb = last_math_ann["computed_bbox"]
        bx = max(2.0, fb["x"] - 10)
        by = max(2.0, fb["y"] - 8)
        bw = min(img_w - bx - 4.0, fb["w"] + 20)
        bh = min(img_h - by - 4.0, fb["h"] + 16)
        annotations.append(
            {
                "id": "ann_box_final",
                "type": "box",
                "t_start": round(min(duration - 0.25, last_math_ann["t_end"] + 0.1), 2),
                "t_end": round(min(duration - 0.05, last_math_ann["t_end"] + 0.9), 2),
                "x": round(bx, 1),
                "y": round(by, 1),
                "w": round(max(12.0, bw), 1),
                "h": round(max(12.0, bh), 1),
                "color": ink_color,
                "stroke_width": 2.3,
                "modes": ["board", "hybrid"],
            }
        )

    # 3. Detect final spoken MCQ option A/B/C/D and add underline + checkmark
    full_tail = " ".join(w["word"] for w in words[-30:]).lower()
    m_opt = re.search(r"option\s+(?:number\s+)?([a-d])\b", full_tail)
    if m_opt and options:
        lbl = m_opt.group(1).upper()
        matched_opt = next((o for o in options if o["label"] == lbl), None)
        if matched_opt:
            ob = matched_opt["bbox"]
            t_opt = (_find_word_time(words, "option", max(0.0, duration - 14.0)) or (max(0.2, duration - 3.0), max(0.5, duration - 1.2)))[0]
            annotations.append(
                {
                    "id": "ann_u_opt",
                    "type": "underline",
                    "t_start": round(min(duration - 0.4, t_opt + 0.2), 2),
                    "t_end": round(min(duration - 0.2, t_opt + 0.8), 2),
                    "x1": round(max(2.0, ob["x"] - 2), 1),
                    "y1": round(min(img_h - 4.0, ob["y"] + ob["h"] + 3), 1),
                    "x2": round(min(img_w - 30.0, ob["x"] + ob["w"] + 4), 1),
                    "y2": round(min(img_h - 4.0, ob["y"] + ob["h"] + 3), 1),
                    "color": tick_color,
                    "stroke_width": 2.3,
                    "modes": ["board", "hybrid"],
                }
            )
            annotations.append(
                {
                    "id": "ann_tick_opt",
                    "type": "checkmark",
                    "t_start": round(min(duration - 0.2, t_opt + 0.8), 2),
                    "t_end": round(min(duration - 0.05, t_opt + 1.5), 2),
                    "x": round(min(img_w - 30.0, ob["x"] + ob["w"] + 8), 1),
                    "y": round(max(2.0, ob["y"] - 2), 1),
                    "size": 26.0,
                    "color": tick_color,
                    "stroke_width": 2.8,
                    "modes": ["board", "hybrid"],
                }
            )

    if not steps:
        steps = [{"id": "step_1", "title": "Start Lesson", "t": 0.0}]

    timeline = {
        "version": "1.0",
        "meta": {
            "width": ocr_data["image_width"],
            "height": ocr_data["image_height"],
            "duration": audio_data["duration"],
            "planner": "local_heuristic_pipeline",
            "ocr_engine": ocr_data["engine"],
            "asr_model": audio_data["model"],
        },
        "ocr": ocr_data,
        "audio": {
            "duration": audio_data["duration"],
            "raw_transcript": audio_data["raw_transcript"],
            "clean_transcript": audio_data["clean_transcript"],
            "words": audio_data["words"],
        },
        "captions": audio_data["captions"],
        "steps": steps,
        "annotations": annotations,
    }
    return compile_timeline(timeline)


# THIS OPTIONAL FUNCTION CALLS OPENAI OR GEMINI IF THE USER PROVIDES AN API KEY
def _call_llm_planner(
    ocr_data: Dict[str, Any],
    audio_data: Dict[str, Any],
    api_key: str,
    provider: str = "openai",
) -> Optional[Dict[str, Any]]:
    """Optional live LLM planner via OpenAI or Gemini REST API returning structured JSON."""
    prompt = {
        "task": "Plan natural teacher whiteboard annotations synced to audio narration.",
        "slide_size": [ocr_data["image_width"], ocr_data["image_height"]],
        "safe_zone": ocr_data["safe_zone"],
        "ocr_lines": ocr_data["lines"],
        "ocr_tokens": ocr_data["tokens"][:30],
        "options": ocr_data["options"],
        "transcript_words": audio_data["words"],
        "instructions": (
            "Return valid JSON with keys 'steps' ([{id,title,t}]) and 'annotations' "
            "([{id,type,t_start,t_end,modes,color,stroke_width,...}]). "
            "Allowed types: underline(x1,y1,x2,y2), circle(cx,cy,rx,ry), arrow(x1,y1,x2,y2,curve), "
            "math_expr(x,y,size,expr), box(x,y,w,h), checkmark(x,y,size). "
            "Keep all math_expr inside safe_zone without overlapping printed OCR text."
        ),
    }

    try:
        if provider == "gemini":
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
            body = {
                "contents": [{"parts": [{"text": json.dumps(prompt)}]}],
                "generationConfig": {"responseMimeType": "application/json"},
            }
            req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                txt = data["candidates"][0]["content"]["parts"][0]["text"]
                return json.loads(txt)
        else:
            url = "https://api.openai.com/v1/chat/completions"
            body = {
                "model": "gpt-4o-mini",
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": "You are an EdTech visual annotation planner. Output strict JSON only."},
                    {"role": "user", "content": json.dumps(prompt)},
                ],
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                txt = data["choices"][0]["message"]["content"]
                return json.loads(txt)
    except Exception:
        return None


# THIS MAIN PLANNER FUNCTION USES OPTIONAL LLM IF API KEY EXISTS, OTHERWISE RUNS THE OFFLINE HEURISTIC PLANNER
def plan_timeline(
    ocr_data: Dict[str, Any],
    audio_data: Dict[str, Any],
    api_key: Optional[str] = None,
    provider: str = "openai",
) -> Dict[str, Any]:
    """Main Stage 3 dispatcher: Optional Live LLM (if key) -> Local Heuristic."""
    resolved_key = api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("GEMINI_API_KEY")
    resolved_provider = provider if api_key else ("gemini" if os.environ.get("GEMINI_API_KEY") and not os.environ.get("OPENAI_API_KEY") else "openai")

    if resolved_key:
        llm_out = _call_llm_planner(ocr_data, audio_data, resolved_key, provider=resolved_provider)
        if llm_out and isinstance(llm_out.get("annotations"), list) and llm_out["annotations"]:
            timeline = {
                "version": "1.0",
                "meta": {
                    "width": ocr_data["image_width"],
                    "height": ocr_data["image_height"],
                    "duration": audio_data["duration"],
                    "planner": f"llm_{resolved_provider}",
                    "ocr_engine": ocr_data["engine"],
                    "asr_model": audio_data["model"],
                },
                "ocr": ocr_data,
                "audio": {
                    "duration": audio_data["duration"],
                    "raw_transcript": audio_data["raw_transcript"],
                    "clean_transcript": audio_data["clean_transcript"],
                    "words": audio_data["words"],
                },
                "captions": audio_data["captions"],
                "steps": llm_out.get("steps", [{"id": "step_1", "title": "Solution", "t": 0.0}]),
                "annotations": llm_out["annotations"],
            }
            return compile_timeline(timeline)

    return plan_heuristic_timeline(ocr_data, audio_data)
