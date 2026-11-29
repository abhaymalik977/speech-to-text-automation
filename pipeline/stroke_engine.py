"""Stage 4: Single-Line Vector Stroke Engine & Progressive Video Frame Renderer.

Compiles high-level annotation primitives (underline, circle, arrow, box, checkmark,
math_expr / handwritten_text) into arc-length-parameterized vector polylines using
data/stroke_glyphs.json, Catmull-Rom curve smoothing, and subtle Rough.js-style
deterministic hand jitter. Also renders crisp anti-aliased frames with PIL/OpenCV
for server-side MP4 video export.
"""

from __future__ import annotations

# JSON, MATH, RE, AND PATHLIB ARE USED FOR READING FONT GLYPHS AND CALCULATING PEN CURVE GEOMETRY
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# CV2 (OPENCV) AND NUMPY ARE USED FOR SMOOTH PEN LINE DRAWING AND ARRAY CALCULATIONS
import cv2
import numpy as np

GLYPH_PATH = Path(__file__).resolve().parent.parent / "data" / "stroke_glyphs.json"
_GLYPHS_CACHE: Optional[Dict[str, Any]] = None


def load_glyphs() -> Dict[str, Any]:
    global _GLYPHS_CACHE
    if _GLYPHS_CACHE is None:
        if not GLYPH_PATH.exists():
            from pipeline.glyph_builder import save_glyph_table
            save_glyph_table(GLYPH_PATH)
        _GLYPHS_CACHE = json.loads(GLYPH_PATH.read_text(encoding="utf-8"))
    return _GLYPHS_CACHE


def _hash_noise(seed: int, idx: int) -> float:
    x = math.sin(seed * 12.9898 + idx * 78.233) * 43758.5453
    return (x - math.floor(x)) * 2.0 - 1.0


# THIS FUNCTION SMOOTHS SHARP CORNERS INTO NATURAL FLOWING HANDWRITING CURVES USING CATMULL-ROM SPLINE MATH
def catmull_rom_subdivide(pts: List[Tuple[float, float]], samples_per_seg: int = 8) -> List[Tuple[float, float]]:
    """Smooth polyline control points via centripetal-like Catmull-Rom interpolation."""
    if len(pts) <= 2:
        if len(pts) == 2:
            out = []
            for i in range(samples_per_seg + 1):
                t = i / samples_per_seg
                out.append((pts[0][0] + (pts[1][0] - pts[0][0]) * t, pts[0][1] + (pts[1][1] - pts[0][1]) * t))
            return out
        return list(pts)

    padded = [pts[0]] + list(pts) + [pts[-1]]
    out: List[Tuple[float, float]] = []
    for i in range(1, len(padded) - 2):
        p0, p1, p2, p3 = padded[i - 1], padded[i], padded[i + 1], padded[i + 2]
        for s in range(samples_per_seg):
            t = s / samples_per_seg
            t2 = t * t
            t3 = t2 * t
            x = 0.5 * (
                (2 * p1[0])
                + (-p0[0] + p2[0]) * t
                + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2
                + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3
            )
            y = 0.5 * (
                (2 * p1[1])
                + (-p0[1] + p2[1]) * t
                + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2
                + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3
            )
            out.append((x, y))
    out.append(pts[-1])
    return out


# THIS FUNCTION ADDS TINY HUMAN HAND TREMOR SO STROKES LOOK REAL LIKE A STYLUS PEN INSTEAD OF A COMPUTER LINE
def add_hand_jitter(
    pts: List[Tuple[float, float]], seed: int, amplitude: float = 0.65
) -> List[Tuple[float, float]]:
    """Apply subtle low-frequency stylus hand tremor along a smoothed stroke."""
    if len(pts) < 2 or amplitude <= 0:
        return pts
    phase = (_hash_noise(seed, 1) + 1.0) * math.pi
    freq = 0.22 + 0.08 * abs(_hash_noise(seed, 2))
    out: List[Tuple[float, float]] = []
    n = len(pts)
    for i, (x, y) in enumerate(pts):
        envelope = math.sin(math.pi * (i / max(1, n - 1)))
        dx = math.sin(i * freq + phase) * amplitude * 0.45 * envelope
        dy = math.cos(i * freq * 1.17 + phase) * amplitude * 0.75 * envelope
        out.append((x + dx, y + dy))
    return out


def _polyline_length(pts: List[Tuple[float, float]]) -> float:
    total = 0.0
    for i in range(1, len(pts)):
        total += math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1])
    return total


# ---------------------------------------------------------------------------
# Math Expression Parser & Layout Compiler
# ---------------------------------------------------------------------------

UNICODE_SUB_MAP = {"₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4", "₅": "5", "₆": "6", "₇": "7", "₈": "8", "₉": "9"}
UNICODE_SUP_MAP = {"²": "2", "³": "3", "¹": "1", "⁰": "0"}


def _preprocess_unicode_math(expr: str) -> str:
    for k, v in UNICODE_SUB_MAP.items():
        expr = expr.replace(k, f"_{v}")
    for k, v in UNICODE_SUP_MAP.items():
        expr = expr.replace(k, f"^{v}")
    expr = (
        expr.replace("–", "-")
        .replace("—", "-")
        .replace("−", "-")
        .replace("’", "'")
        .replace("‘", "'")
        .replace("“", '"')
        .replace("”", '"')
    )
    expr = expr.replace("√(", r"\sqrt{")
    return expr


def _read_braced(s: str, idx: int) -> Tuple[str, int]:
    if idx >= len(s) or s[idx] != "{":
        return "", idx
    depth = 0
    start = idx + 1
    i = idx
    while i < len(s):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return s[start:i], i + 1
        i += 1
    return s[start:], len(s)


# THIS FUNCTION PARSES MATH FORMULAS LIKE SQUARE ROOTS (\SQRT), FRACTIONS (\FRAC), SUBSCRIPTS (_), AND POWERS (^)
def _parse_math_ast(expr: str) -> List[Dict[str, Any]]:
    r"""Parse lightweight math notation (\sqrt{}, \frac{}{}, _sub, ^sup) into AST."""
    expr = _preprocess_unicode_math(expr)
    nodes: List[Dict[str, Any]] = []
    i = 0
    while i < len(expr):
        if expr.startswith(r"\sqrt{", i):
            inner, ni = _read_braced(expr, i + 5)
            nodes.append({"type": "sqrt", "children": _parse_math_ast(inner)})
            i = ni
        elif expr.startswith(r"\frac{", i):
            num, ni = _read_braced(expr, i + 5)
            den, ni2 = _read_braced(expr, ni)
            nodes.append({"type": "frac", "num": _parse_math_ast(num), "den": _parse_math_ast(den)})
            i = ni2
        elif expr[i] in ("_", "^") and i + 1 < len(expr):
            kind = "sub" if expr[i] == "_" else "sup"
            if expr[i + 1] == "{":
                inner, ni = _read_braced(expr, i + 1)
                nodes.append({"type": kind, "children": _parse_math_ast(inner)})
                i = ni
            else:
                nodes.append({"type": kind, "children": [{"type": "char", "ch": expr[i + 1]}]})
                i += 2
        else:
            nodes.append({"type": "char", "ch": expr[i]})
            i += 1
    return nodes


def _measure_ast(nodes: List[Dict[str, Any]], size: float, glyphs: Dict[str, Any]) -> Tuple[float, float, float]:
    """Return (width, top_extent_above_y0, bottom_extent_below_y0) in pixels."""
    w = 0.0
    top = 0.0
    bot = size
    for node in nodes:
        nt = node["type"]
        if nt == "char":
            g = glyphs.get(node["ch"], glyphs.get(" "))
            w += g["advance"] * size
            if node["ch"] in ("g", "j", "p", "q", "y", ",", ";"):
                bot = max(bot, size * 1.25)
        elif nt == "sub":
            cw, _, _ = _measure_ast(node["children"], size * 0.56, glyphs)
            w += cw + size * 0.04
            bot = max(bot, size * 1.18)
        elif nt == "sup":
            cw, _, _ = _measure_ast(node["children"], size * 0.56, glyphs)
            w += cw + size * 0.04
            top = min(top, -size * 0.24)
        elif nt == "sqrt":
            cw, ctop, cbot = _measure_ast(node["children"], size, glyphs)
            rad_w = glyphs["√"]["advance"] * size * 0.88
            w += rad_w + cw + size * 0.24
            top = min(top, ctop - size * 0.18)
            bot = max(bot, cbot)
        elif nt == "frac":
            nw, _, _ = _measure_ast(node["num"], size * 0.72, glyphs)
            dw, _, _ = _measure_ast(node["den"], size * 0.72, glyphs)
            w += max(nw, dw) + size * 0.28
            top = min(top, -size * 0.42)
            bot = max(bot, size * 1.35)
    return w, top, bot


def _emit_ast_strokes(
    nodes: List[Dict[str, Any]],
    x0: float,
    y0: float,
    size: float,
    glyphs: Dict[str, Any],
    seed_base: int,
    t_range: Optional[Tuple[float, float]] = None,
) -> Tuple[List[Dict[str, Any]], float]:
    """Compile AST nodes into un-timed or timed stroke polylines; return (strokes, end_x)."""
    strokes: List[Dict[str, Any]] = []
    cx = x0
    slant = -0.075  # subtle natural forward italic lean

    for idx, node in enumerate(nodes):
        nt = node["type"]
        nt_t = node.get("_t_range") or t_range
        seed = seed_base + idx * 31

        if nt == "char":
            ch = node["ch"]
            g = glyphs.get(ch, glyphs.get(" "))
            char_jitter_y = _hash_noise(seed, 5) * (size * 0.018)
            char_scale = 1.0 + _hash_noise(seed, 9) * 0.025
            s_px = size * char_scale
            for s_idx, raw_pts in enumerate(g["strokes"]):
                world_pts = [
                    (cx + (p[0] + (1.0 - p[1]) * (-slant)) * s_px, y0 + p[1] * s_px + char_jitter_y)
                    for p in raw_pts
                ]
                smooth = catmull_rom_subdivide(world_pts, samples_per_seg=7)
                jittered = add_hand_jitter(smooth, seed + s_idx * 17, amplitude=max(0.3, size * 0.016))
                strokes.append({"points": jittered, "_t_range": nt_t})
            cx += g["advance"] * size

        elif nt == "sub":
            sub_size = size * 0.56
            sub_y = y0 + size * 0.52
            sub_strokes, end_x = _emit_ast_strokes(node["children"], cx, sub_y, sub_size, glyphs, seed + 101, nt_t)
            strokes.extend(sub_strokes)
            cx = end_x + size * 0.04

        elif nt == "sup":
            sup_size = size * 0.56
            sup_y = y0 - size * 0.24
            sup_strokes, end_x = _emit_ast_strokes(node["children"], cx, sup_y, sup_size, glyphs, seed + 203, nt_t)
            strokes.extend(sup_strokes)
            cx = end_x + size * 0.04

        elif nt == "sqrt":
            cw, ctop, _ = _measure_ast(node["children"], size, glyphs)
            rad_g = glyphs["√"]
            rad_w = rad_g["advance"] * size * 0.88
            top_y = y0 + ctop - size * 0.16
            bar_end_x = cx + rad_w + cw + size * 0.14

            # Radical hook + continuous vinculum bar (natural one-stroke radical!)
            raw_rad = [
                (cx + 0.02 * size, y0 + 0.58 * size),
                (cx + 0.14 * size, y0 + 0.50 * size),
                (cx + 0.27 * size, y0 + 0.98 * size),
                (cx + rad_w * 0.92, top_y),
            ]
            hook_smooth = catmull_rom_subdivide(raw_rad, samples_per_seg=6)
            bar_pts = catmull_rom_subdivide([(cx + rad_w * 0.92, top_y), (bar_end_x, top_y - size * 0.01)], samples_per_seg=10)
            rad_full = add_hand_jitter(hook_smooth[:-1] + bar_pts, seed + 7, amplitude=max(0.35, size * 0.015))
            bar_t = node.get("_bar_t_range") or nt_t
            strokes.append({"points": rad_full, "_t_range": bar_t})

            inner_strokes, end_x = _emit_ast_strokes(
                node["children"], cx + rad_w, y0, size, glyphs, seed + 307, nt_t
            )
            strokes.extend(inner_strokes)
            cx = bar_end_x + size * 0.10

        elif nt == "frac":
            sub_size = size * 0.72
            nw, _, _ = _measure_ast(node["num"], sub_size, glyphs)
            dw, _, _ = _measure_ast(node["den"], sub_size, glyphs)
            fw = max(nw, dw) + size * 0.24
            bar_y = y0 + size * 0.50
            # Numerator centered
            ns, _ = _emit_ast_strokes(node["num"], cx + (fw - nw) * 0.5, y0 - size * 0.34, sub_size, glyphs, seed + 401, nt_t)
            strokes.extend(ns)
            # Vinculum bar
            bar = add_hand_jitter(
                catmull_rom_subdivide([(cx + size * 0.04, bar_y), (cx + fw - size * 0.04, bar_y)], 8),
                seed + 411,
                amplitude=max(0.3, size * 0.014),
            )
            strokes.append({"points": bar, "_t_range": nt_t})
            # Denominator centered
            ds, _ = _emit_ast_strokes(node["den"], cx + (fw - dw) * 0.5, y0 + size * 0.62, sub_size, glyphs, seed + 431, nt_t)
            strokes.extend(ds)
            cx += fw + size * 0.06

    return strokes, cx


def _assign_stroke_timings(strokes: List[Dict[str, Any]], default_start: float, default_end: float) -> List[Dict[str, Any]]:
    """Assign [t_start, t_end] per stroke grouped by shared _t_range proportional to arc length."""
    if not strokes:
        return []

    groups: List[Tuple[Tuple[float, float], List[Dict[str, Any]]]] = []
    for st in strokes:
        tr = st.pop("_t_range", None) or (default_start, default_end)
        if groups and groups[-1][0] == tr:
            groups[-1][1].append(st)
        else:
            groups.append((tr, [st]))

    final_strokes: List[Dict[str, Any]] = []
    for (ts, te), grp in groups:
        dur = max(0.08, te - ts)
        lengths = [max(2.0, _polyline_length(s["points"])) for s in grp]
        total_len = max(1.0, sum(lengths))
        cur_t = ts
        for s, slen in zip(grp, lengths):
            sdur = dur * (slen / total_len)
            pts = [[round(p[0], 2), round(p[1], 2)] for p in s["points"]]
            final_strokes.append({
                "points": pts,
                "t_start": round(cur_t, 3),
                "t_end": round(cur_t + sdur, 3),
                "length": round(slen, 2),
            })
            cur_t += sdur
    return final_strokes


# THIS FUNCTION CONVERTS UNDERLINES, CIRCLES, ARROWS, BOXES, CHECKMARKS, AND MATH FORMULAS INTO TIMED PEN STROKE COORDINATES
def compile_annotation_strokes(ann: Dict[str, Any], seed_offset: int = 0) -> Dict[str, Any]:
    """Compile a high-level annotation primitive into vector stroke polylines."""
    glyphs = load_glyphs()
    atype = ann["type"]
    t_start = float(ann["t_start"])
    t_end = float(ann["t_end"])
    seed = abs(hash(ann.get("id", atype))) % 10000 + seed_offset

    raw_strokes: List[Dict[str, Any]] = []
    bbox: Dict[str, float] = {}

    if atype == "underline":
        x1, y1 = float(ann["x1"]), float(ann["y1"])
        x2, y2 = float(ann.get("x2", x1 + 80)), float(ann.get("y2", y1))
        style = ann.get("style", "single")
        mid_x = (x1 + x2) * 0.5
        sag = 2.4
        pts1 = add_hand_jitter(
            catmull_rom_subdivide([(x1, y1), (mid_x, (y1 + y2) * 0.5 + sag), (x2, y2)], 12),
            seed + 1,
            amplitude=0.85,
        )
        raw_strokes.append({"points": pts1, "_t_range": (t_start, t_end)})
        if style == "double":
            pts2 = add_hand_jitter(
                catmull_rom_subdivide([(x1 + 3, y1 + 4.5), (mid_x, (y1 + y2) * 0.5 + 6.0), (x2 - 2, y2 + 4.0)], 12),
                seed + 9,
                amplitude=0.75,
            )
            mid_t = t_start + (t_end - t_start) * 0.55
            raw_strokes[0]["_t_range"] = (t_start, mid_t)
            raw_strokes.append({"points": pts2, "_t_range": (mid_t, t_end)})

    elif atype == "circle":
        cx, cy = float(ann["cx"]), float(ann["cy"])
        rx, ry = float(ann["rx"]), float(ann["ry"])
        pts: List[Tuple[float, float]] = []
        n = 28
        for i in range(n + 3):
            ang = -math.pi * 0.35 + (i / n) * (2.0 * math.pi)
            wobble_r = 1.0 + 0.045 * math.sin(ang * 3 + seed)
            pts.append((cx + rx * wobble_r * math.cos(ang), cy + ry * wobble_r * math.sin(ang)))
        raw_strokes.append({"points": add_hand_jitter(pts, seed, amplitude=0.7), "_t_range": (t_start, t_end)})

    elif atype == "arrow":
        x1, y1 = float(ann["x1"]), float(ann["y1"])
        x2, y2 = float(ann["x2"]), float(ann["y2"])
        curve = float(ann.get("curve", 18.0))
        dx, dy = x2 - x1, y2 - y1
        dist = max(1.0, math.hypot(dx, dy))
        nx, ny = -dy / dist, dx / dist
        mx, my = (x1 + x2) * 0.5 + nx * curve, (y1 + y2) * 0.5 + ny * curve
        stem = add_hand_jitter(catmull_rom_subdivide([(x1, y1), (mx, my), (x2, y2)], 12), seed, amplitude=0.75)

        # Arrowhead orientation from final stem tangent
        tx, ty = x2 - mx, y2 - my
        ang = math.atan2(ty, tx)
        head_len = float(ann.get("head_size", 11.0))
        spread = 0.52
        h1 = (x2 - head_len * math.cos(ang - spread), y2 - head_len * math.sin(ang - spread))
        h2 = (x2 - head_len * math.cos(ang + spread), y2 - head_len * math.sin(ang + spread))
        t_stem_end = t_start + (t_end - t_start) * 0.72
        t_h1_end = t_start + (t_end - t_start) * 0.86
        raw_strokes.append({"points": stem, "_t_range": (t_start, t_stem_end)})
        raw_strokes.append({"points": catmull_rom_subdivide([h1, (x2, y2)], 5), "_t_range": (t_stem_end, t_h1_end)})
        raw_strokes.append({"points": catmull_rom_subdivide([(x2, y2), h2], 5), "_t_range": (t_h1_end, t_end)})

    elif atype == "box":
        bx, by, bw, bh = float(ann["x"]), float(ann["y"]), float(ann["w"]), float(ann["h"])
        # Continuous slightly hand-drawn rectangle with mild corner rounding
        corners = [
            (bx, by + 2),
            (bx + bw, by),
            (bx + bw - 1, by + bh),
            (bx + 1, by + bh - 1),
            (bx - 1, by + 1),
        ]
        # Build 4 natural strokes so corners feel crisp like stylus strokes in 1.mov
        dur = max(0.2, t_end - t_start)
        segs = [
            [(bx - 2, by + 1), ((bx + bx + bw) * 0.5, by - 1), (bx + bw + 2, by + 1)],
            [(bx + bw, by - 1), (bx + bw + 1, (by + by + bh) * 0.5), (bx + bw - 1, by + bh + 2)],
            [(bx + bw + 2, by + bh), ((bx + bx + bw) * 0.5, by + bh + 1.5), (bx - 2, by + bh - 1)],
            [(bx, by + bh + 2), (bx - 1.5, (by + by + bh) * 0.5), (bx + 1, by - 1)],
        ]
        for k, seg in enumerate(segs):
            st = t_start + dur * (k / 4.0)
            en = t_start + dur * ((k + 1) / 4.0)
            pts = add_hand_jitter(catmull_rom_subdivide(seg, 10), seed + k * 13, amplitude=0.75)
            raw_strokes.append({"points": pts, "_t_range": (st, en)})
        bbox = {"x": bx, "y": by, "w": bw, "h": bh}

    elif atype == "checkmark":
        cx, cy = float(ann["x"]), float(ann["y"])
        sz = float(ann.get("size", 28.0))
        pts = add_hand_jitter(
            catmull_rom_subdivide(
                [(cx, cy + sz * 0.54), (cx + sz * 0.30, cy + sz * 0.90), (cx + sz * 0.96, cy + sz * 0.08)],
                9,
            ),
            seed,
            amplitude=0.7,
        )
        raw_strokes.append({"points": pts, "_t_range": (t_start, t_end)})

    elif atype in ("math_expr", "handwritten_text"):
        x0, y0 = float(ann["x"]), float(ann["y"])
        size = float(ann.get("size", 28.0))
        if "parts" in ann and ann["parts"]:
            # Build combined AST preserving per-part timing tags
            ast = _parts_to_ast(ann["parts"])
        else:
            ast = _parse_math_ast(str(ann.get("expr", ann.get("text", ""))))
        mw, mtop, mbot = _measure_ast(ast, size, glyphs)
        raw_strokes, end_x = _emit_ast_strokes(ast, x0, y0, size, glyphs, seed)
        bbox = {
            "x": round(x0, 1),
            "y": round(y0 + mtop, 1),
            "w": round(max(1.0, end_x - x0), 1),
            "h": round(max(size, mbot - mtop), 1),
        }

    compiled_strokes = _assign_stroke_timings(raw_strokes, t_start, t_end)
    if not bbox and compiled_strokes:
        xs = [p[0] for st in compiled_strokes for p in st["points"]]
        ys = [p[1] for st in compiled_strokes for p in st["points"]]
        if xs and ys:
            bbox = {
                "x": round(min(xs), 1),
                "y": round(min(ys), 1),
                "w": round(max(xs) - min(xs), 1),
                "h": round(max(ys) - min(ys), 1),
            }

    out = dict(ann)
    out["strokes"] = compiled_strokes
    if bbox:
        out["computed_bbox"] = bbox
    return out


def _parts_to_ast(parts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert structured timed parts into AST nodes carrying _t_range."""
    nodes: List[Dict[str, Any]] = []
    for part in parts:
        ptype = part.get("type", "expr")
        if ptype == "sqrt":
            bar_tr = (float(part["bar_t_start"]), float(part["bar_t_end"])) if "bar_t_start" in part else None
            children = _parts_to_ast(part.get("children", []))
            nodes.append({"type": "sqrt", "children": children, "_bar_t_range": bar_tr})
        elif ptype == "frac":
            num = _parts_to_ast(part.get("num", []))
            den = _parts_to_ast(part.get("den", []))
            tr = (float(part["t_start"]), float(part["t_end"])) if "t_start" in part else None
            nodes.append({"type": "frac", "num": num, "den": den, "_t_range": tr})
        else:
            tr = (float(part["t_start"]), float(part["t_end"])) if "t_start" in part else None
            sub_nodes = _parse_math_ast(str(part.get("expr", "")))
            for sn in sub_nodes:
                _tag_ast_timing(sn, tr)
            nodes.extend(sub_nodes)
    return nodes


def _tag_ast_timing(node: Dict[str, Any], tr: Optional[Tuple[float, float]]) -> None:
    if tr is None:
        return
    node["_t_range"] = tr
    for child in node.get("children", []):
        _tag_ast_timing(child, tr)
    for child in node.get("num", []):
        _tag_ast_timing(child, tr)
    for child in node.get("den", []):
        _tag_ast_timing(child, tr)


def compile_timeline(timeline: Dict[str, Any]) -> Dict[str, Any]:
    """Compile all annotations in a timeline into ready-to-render stroke vectors."""
    out = dict(timeline)
    compiled = []
    for idx, ann in enumerate(timeline.get("annotations", [])):
        compiled.append(compile_annotation_strokes(ann, seed_offset=idx * 100))
    out["annotations"] = compiled
    return out


# ---------------------------------------------------------------------------
# Headless Frame Renderer (Python / OpenCV anti-aliased) for MP4 Export
# ---------------------------------------------------------------------------

def _hex_to_bgr(color: str) -> Tuple[int, int, int]:
    c = color.lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    r, g, b = int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)
    return (b, g, r)


def _ease_in_out(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def _slice_polyline(pts: List[List[float]], u: float) -> Tuple[List[Tuple[float, float]], Tuple[float, float]]:
    if not pts:
        return [], (0.0, 0.0)
    if u >= 1.0:
        return [(p[0], p[1]) for p in pts], (pts[-1][0], pts[-1][1])
    if u <= 0.0:
        return [], (pts[0][0], pts[0][1])

    seg_lens = [math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]) for i in range(1, len(pts))]
    total = sum(seg_lens)
    if total <= 1e-6:
        return [(pts[0][0], pts[0][1])], (pts[0][0], pts[0][1])

    target = total * _ease_in_out(u)
    acc = 0.0
    out: List[Tuple[float, float]] = [(pts[0][0], pts[0][1])]
    for i, slen in enumerate(seg_lens):
        p0, p1 = pts[i], pts[i + 1]
        if acc + slen >= target:
            frac = (target - acc) / max(1e-6, slen)
            tip = (p0[0] + (p1[0] - p0[0]) * frac, p0[1] + (p1[1] - p0[1]) * frac)
            out.append(tip)
            return out, tip
        out.append((p1[0], p1[1]))
        acc += slen
    return out, (pts[-1][0], pts[-1][1])


def render_annotations_onto_frame(
    base_bgr: np.ndarray,
    timeline: Dict[str, Any],
    t_sec: float,
    mode: str = "board",
    scale: float = 1.0,
) -> np.ndarray:
    """Draw all active annotations up to time t_sec cleanly onto a copy of base_bgr."""
    frame = base_bgr.copy()
    active_tip: Optional[Tuple[float, float]] = None
    active_color: Tuple[int, int, int] = (30, 36, 48)

    # Render at 2x supersampled overlay for crisp anti-aliased stylus edges
    h, w = frame.shape[:2]
    ss = 2
    overlay = np.zeros((h * ss, w * ss, 3), dtype=np.uint8)
    alpha_mask = np.zeros((h * ss, w * ss), dtype=np.uint8)

    for ann in timeline.get("annotations", []):
        modes = ann.get("modes", ["board", "hybrid"])
        if mode not in modes:
            continue
        if t_sec < float(ann["t_start"]):
            continue
        if ann.get("t_hide") is not None and t_sec >= float(ann["t_hide"]):
            continue

        style_override = ann.get("mode_styles", {}).get(mode, {})
        color_hex = style_override.get("color", ann.get("color", "#1e2430"))
        bgr = _hex_to_bgr(color_hex)
        base_w = float(style_override.get("stroke_width", ann.get("stroke_width", 2.3)))
        thickness = max(1, int(round(base_w * scale * ss)))

        for st in ann.get("strokes", []):
            st_start = float(st["t_start"])
            st_end = float(st["t_end"])
            if t_sec < st_start:
                continue
            u = 1.0 if st_end <= st_start else min(1.0, (t_sec - st_start) / (st_end - st_start))
            pts, tip = _slice_polyline(st["points"], u)
            if len(pts) >= 2:
                poly = np.array(
                    [[int(round(px * scale * ss)), int(round(py * scale * ss))] for px, py in pts],
                    dtype=np.int32,
                ).reshape((-1, 1, 2))
                cv2.polylines(overlay, [poly], False, bgr, thickness, cv2.LINE_AA)
                cv2.polylines(alpha_mask, [poly], False, 240, thickness, cv2.LINE_AA)
            if 0.0 < u < 1.0:
                active_tip = tip
                active_color = bgr

    # Composite supersampled strokes cleanly onto frame
    if alpha_mask.any():
        ov_down = cv2.resize(overlay, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
        al_down = (cv2.resize(alpha_mask, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0)[..., None]
        frame = (frame.astype(np.float32) * (1.0 - al_down) + ov_down * al_down).clip(0, 255).astype(np.uint8)

    # Subtle active stylus nib dot while writing
    if active_tip is not None:
        tx, ty = int(round(active_tip[0] * scale)), int(round(active_tip[1] * scale))
        if 0 <= tx < w and 0 <= ty < h:
            cv2.circle(frame, (tx, ty), max(3, int(round(3.5 * scale))), (45, 95, 235), -1, cv2.LINE_AA)
            cv2.circle(frame, (tx, ty), max(5, int(round(6.5 * scale))), (180, 200, 255), 1, cv2.LINE_AA)

    return frame
