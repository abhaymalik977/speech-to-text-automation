"""Universal Slide Ingestor: converts Photos, PDFs, PPTX/PPT/ODP/DOCX decks into ordered PNG slides."""

from __future__ import annotations

import io
import re
import shutil
import subprocess
import textwrap
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# PYMUPDF IS USED TO CONVERT MULTI PAGE PDF FILES INTO INDIVIDUAL SLIDE PICTURES
import pymupdf  # PyMuPDF
# PILLOW (PIL) IS USED TO OPEN PHOTOS, FIX PHONE ROTATION, RESIZE, AND DRAW POWERPOINT TEXT ONTO SLIDE PICTURES
from PIL import Image, ImageDraw, ImageFont, ImageOps
# PYTHON-PPTX IS USED TO READ SLIDES, TEXT, AND IMAGES FROM POWERPOINT (.PPTX) FILES
from pptx import Presentation

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif", ".gif", ".ico"}
HEIC_EXTS = {".heic", ".heif"}


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/Library/Fonts/Arial Bold.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "C:/Windows/Fonts/segoeuib.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/SFNS.ttf",
            "/Library/Fonts/Arial.ttf",
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


# THIS FUNCTION CONVERTS ANY PHOTO FORMAT (JPG, PNG, WEBP, HEIC) INTO AN EVEN-SIZED PNG IMAGE
def _normalize_image_to_png(src: Path, dest: Path, max_w: int = 1280) -> Path:
    """Load any image (including HEIC via macOS sips when available) and write a crisp RGB PNG."""
    tmp_src = src
    if src.suffix.lower() in HEIC_EXTS and shutil.which("sips"):
        converted = dest.with_suffix(".tmp.png")
        subprocess.run(["sips", "-s", "format", "png", str(src), "--out", str(converted)], check=True, capture_output=True)
        tmp_src = converted

    with Image.open(tmp_src) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            bg = Image.new("RGB", im.size, (255, 255, 255))
            rgba = im.convert("RGBA")
            bg.paste(rgba, mask=rgba.split()[3])
            im = bg
        else:
            im = im.convert("RGB")

        w, h = im.size
        if w > max_w:
            nh = int(round(h * (max_w / w)))
            im = im.resize((max_w, nh), Image.Resampling.LANCZOS)
        # Ensure even dimensions for H.264 video export
        w, h = im.size
        ew = w if w % 2 == 0 else max(2, w - 1)
        eh = h if h % 2 == 0 else max(2, h - 1)
        if (ew, eh) != (w, h):
            im = im.resize((ew, eh), Image.Resampling.LANCZOS)
        im.save(dest, format="PNG")

    if tmp_src != src and tmp_src.exists():
        tmp_src.unlink(missing_ok=True)
    return dest


def _clean_stem(p: Path) -> str:
    return re.sub(r"^up_slide_\d+_", "", p.stem)


# THIS FUNCTION TURNS EVERY PAGE OF A PDF INTO SEPARATE SLIDE IMAGES
def _extract_pdf_slides(pdf_path: Path, out_dir: Path, prefix: str) -> List[Dict[str, Any]]:
    slides: List[Dict[str, Any]] = []
    doc = pymupdf.open(str(pdf_path))
    stem = _clean_stem(pdf_path)
    for i, page in enumerate(doc):
        # Target ~1280px wide crisp PNG
        zoom = max(1.5, 1280.0 / max(1.0, page.rect.width))
        pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
        raw_png = out_dir / f"{prefix}_p{i+1}_raw.png"
        final_png = out_dir / f"{prefix}_p{i+1}.png"
        pix.save(str(raw_png))
        _normalize_image_to_png(raw_png, final_png, max_w=1280)
        raw_png.unlink(missing_ok=True)
        slides.append({
            "title": f"{stem} · Slide {i+1}",
            "image_path": final_png,
        })
    doc.close()
    return slides


# THIS FUNCTION DRAWS EACH POWERPOINT (.PPTX) SLIDE'S TEXT AND PICTURES ONTO A CLEAN WHITE SLIDE IMAGE
def _extract_pptx_slides(pptx_path: Path, out_dir: Path, prefix: str) -> List[Dict[str, Any]]:
    """Render each PPTX slide cleanly onto a 1024x576 slide canvas preserving shapes & images."""
    prs = Presentation(str(pptx_path))
    emu_w = float(prs.slide_width or 9144000)
    emu_h = float(prs.slide_height or 6858000)
    out_w = 1024
    out_h = max(480, int(round(out_w * (emu_h / emu_w))))
    if out_h % 2 == 1:
        out_h += 1

    slides: List[Dict[str, Any]] = []
    for idx, slide in enumerate(prs.slides):
        canvas = Image.new("RGB", (out_w, out_h), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        sx = out_w / emu_w
        sy = out_h / emu_h

        for shape in slide.shapes:
            left = int(round((shape.left or 0) * sx))
            top = int(round((shape.top or 0) * sy))
            width = max(10, int(round((shape.width or 0) * sx)))
            height = max(10, int(round((shape.height or 0) * sy)))

            # Embedded image shapes
            if shape.shape_type == 13 and hasattr(shape, "image"):
                try:
                    tmp_img = out_dir / f"{prefix}_s{idx+1}_img.bin"
                    tmp_img.write_bytes(shape.image.blob)
                    with Image.open(tmp_img) as sim:
                        sim = sim.convert("RGBA")
                        sim = sim.resize((width, height), Image.Resampling.LANCZOS)
                        canvas.paste(sim, (left, top), sim)
                    tmp_img.unlink(missing_ok=True)
                except Exception:
                    pass

            # Text frames (questions, headings, MCQ options)
            if getattr(shape, "has_text_frame", False) and shape.text_frame:
                cur_y = top + 4
                is_title = bool(shape.is_placeholder and getattr(shape.placeholder_format, "type", None) in (1, 3))
                font_sz = 28 if is_title else 22
                font = _load_font(font_sz, bold=is_title)
                max_chars = max(18, int(width / max(8, font_sz * 0.54)))
                for para in shape.text_frame.paragraphs:
                    txt = para.text.strip()
                    if not txt:
                        cur_y += int(font_sz * 0.6)
                        continue
                    for line in textwrap.wrap(txt, width=max_chars):
                        draw.text((left + 4, cur_y), line, font=font, fill=(24, 28, 36))
                        cur_y += int(font_sz * 1.38)
                    cur_y += int(font_sz * 0.25)

        out_png = out_dir / f"{prefix}_s{idx+1}.png"
        canvas.save(out_png, format="PNG")
        slides.append({
            "title": f"{_clean_stem(pptx_path)} · Slide {idx+1}",
            "image_path": out_png,
        })
    return slides


def _extract_with_office_or_ql(doc_path: Path, out_dir: Path, prefix: str) -> List[Dict[str, Any]]:
    """Cross-platform converter via LibreOffice (Linux/Windows/macOS) or macOS QuickLook."""
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if soffice:
        subprocess.run(
            [soffice, "--headless", "--convert-to", "pdf", "--outdir", str(out_dir), str(doc_path)],
            capture_output=True,
            check=True,
        )
        pdf_out = out_dir / f"{doc_path.stem}.pdf"
        if pdf_out.exists():
            slides = _extract_pdf_slides(pdf_out, out_dir, prefix)
            pdf_out.unlink(missing_ok=True)
            return slides

    if shutil.which("qlmanage"):
        res = subprocess.run(
            ["qlmanage", "-t", "-s", "1280", "-o", str(out_dir), str(doc_path)],
            capture_output=True,
            text=True,
        )
        ql_png = out_dir / f"{doc_path.name}.png"
        if res.returncode == 0 and ql_png.exists():
            final_png = out_dir / f"{prefix}_ql.png"
            _normalize_image_to_png(ql_png, final_png)
            ql_png.unlink(missing_ok=True)
            return [{"title": _clean_stem(doc_path), "image_path": final_png}]

    raise ValueError(f"Unsupported slide file format (install LibreOffice for legacy .ppt/.doc): {doc_path.name}")


def _parse_odp_len_cm(val: Optional[str], default_cm: float = 0.0) -> float:
    """Convert OpenDocument length strings (cm, mm, in, pt, px) to centimeters."""
    if not val:
        return default_cm
    m = re.match(r"^\s*([+-]?\d+(?:\.\d+)?)\s*([a-zA-Z]*)\s*$", str(val))
    if not m:
        return default_cm
    num = float(m.group(1))
    unit = m.group(2).lower()
    factors = {
        "cm": 1.0,
        "": 1.0,
        "mm": 0.1,
        "in": 2.54,
        "pt": 2.54 / 72.0,
        "pc": 2.54 / 6.0,
        "px": 2.54 / 96.0,
    }
    return num * factors.get(unit, 1.0)


def _parse_hex_rgb(val: Optional[str], default: Tuple[int, int, int] = (255, 255, 255)) -> Tuple[int, int, int]:
    if not val:
        return default
    s = str(val).strip().lstrip("#")
    if len(s) == 6:
        try:
            return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
        except ValueError:
            return default
    return default


def _draw_odp_element(
    elem: ET.Element,
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    zf: zipfile.ZipFile,
    px_per_cm: float,
    styles_map: Dict[str, Dict[str, Any]],
) -> None:
    """Render an OpenDocument draw:frame or nested shape onto canvas."""
    ns_draw = "urn:oasis:names:tc:opendocument:xmlns:drawing:1.0"
    ns_svg = "urn:oasis:names:tc:opendocument:xmlns:svg-compatible:1.0"
    ns_pres = "urn:oasis:names:tc:opendocument:xmlns:presentation:1.0"
    ns_xlink = "http://www.w3.org/1999/xlink"

    tag_local = elem.tag.split("}")[-1]
    if tag_local == "notes":
        return

    pres_class = elem.get(f"{{{ns_pres}}}class", "")
    if pres_class in ("footer", "date-time", "page-number", "header"):
        return

    x = int(round(_parse_odp_len_cm(elem.get(f"{{{ns_svg}}}x"), 0.0) * px_per_cm))
    y = int(round(_parse_odp_len_cm(elem.get(f"{{{ns_svg}}}y"), 0.0) * px_per_cm))
    w = max(12, int(round(_parse_odp_len_cm(elem.get(f"{{{ns_svg}}}width"), 20.0) * px_per_cm)))
    h = max(12, int(round(_parse_odp_len_cm(elem.get(f"{{{ns_svg}}}height"), 4.0) * px_per_cm)))

    # Embedded image frames inside ODP archive
    for img_el in elem.findall(f"{{{ns_draw}}}image"):
        href = (img_el.get(f"{{{ns_xlink}}}href") or "").lstrip("./")
        if href and href in zf.namelist():
            try:
                blob = zf.read(href)
                with Image.open(io.BytesIO(blob)) as im:
                    im_rgba = im.convert("RGBA").resize((w, h), Image.Resampling.LANCZOS)
                    canvas.paste(im_rgba, (x, y), im_rgba)
            except Exception:
                pass

    # Text frames (questions, titles, options)
    text_style_name = elem.get(f"{{{ns_draw}}}text-style-name") or elem.get(f"{{{ns_draw}}}style-name") or ""
    st = styles_map.get(text_style_name, {})
    font_pt = float(st.get("font_pt") or 20.0)
    font_sz = max(14, min(42, int(round(font_pt * 1.15))))
    color = st.get("color", (24, 28, 36))
    font = _load_font(font_sz, bold=bool(st.get("bold", False)))

    lines_out: List[str] = []
    for p_el in elem.iter():
        if p_el.tag.split("}")[-1] == "p":
            txt = "".join(p_el.itertext()).strip()
            if txt and txt != "<number>":
                lines_out.append(txt)

    if lines_out:
        cur_y = y + 4
        max_chars = max(16, int(w / max(8.0, font_sz * 0.54)))
        for para_txt in lines_out:
            for wrapped in textwrap.wrap(para_txt, width=max_chars):
                if cur_y < canvas.height - 8:
                    draw.text((x + 4, cur_y), wrapped, font=font, fill=color)
                cur_y += int(font_sz * 1.38)
            cur_y += int(font_sz * 0.2)


# THIS FUNCTION CONVERTS OPENDOCUMENT PRESENTATION (.ODP) FILES INTO SLIDE IMAGES WITH OR WITHOUT LIBREOFFICE
def _extract_odp_slides(odp_path: Path, out_dir: Path, prefix: str) -> List[Dict[str, Any]]:
    """Render each .odp slide via LibreOffice when installed, or pure-Python ODP XML renderer."""
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if soffice:
        try:
            return _extract_with_office_or_ql(odp_path, out_dir, prefix)
        except Exception:
            pass

    ns_draw = "urn:oasis:names:tc:opendocument:xmlns:drawing:1.0"
    ns_style = "urn:oasis:names:tc:opendocument:xmlns:style:1.0"
    ns_fo = "urn:oasis:names:tc:opendocument:xmlns:xsl-fo-compatible:1.0"
    out_w = 1280

    with zipfile.ZipFile(odp_path, "r") as zf:
        names = set(zf.namelist())
        if "content.xml" not in names:
            raise ValueError(f"Invalid ODP presentation: {odp_path.name}")

        content_root = ET.fromstring(zf.read("content.xml"))
        styles_root = ET.fromstring(zf.read("styles.xml")) if "styles.xml" in names else None

        # Determine slide physical size (cm) -> compute even canvas pixel height
        page_w_cm, page_h_cm = 33.867, 19.05
        page_layouts: Dict[str, Tuple[float, float]] = {}
        styles_map: Dict[str, Dict[str, Any]] = {}
        master_pages: Dict[str, Dict[str, Any]] = {}

        def _collect_styles(root_el: Optional[ET.Element]) -> None:
            if root_el is None:
                return
            for pl in root_el.iter(f"{{{ns_style}}}page-layout"):
                pname = pl.get(f"{{{ns_style}}}name", "")
                props = pl.find(f"{{{ns_style}}}page-layout-properties")
                if props is not None:
                    pw = _parse_odp_len_cm(props.get(f"{{{ns_fo}}}page-width"), 0.0)
                    ph = _parse_odp_len_cm(props.get(f"{{{ns_fo}}}page-height"), 0.0)
                    if pw > 1.0 and ph > 1.0:
                        page_layouts[pname] = (pw, ph)
            for st_el in root_el.iter(f"{{{ns_style}}}style"):
                sname = st_el.get(f"{{{ns_style}}}name", "")
                if not sname:
                    continue
                entry: Dict[str, Any] = {}
                dpp = st_el.find(f"{{{ns_style}}}drawing-page-properties")
                if dpp is not None and dpp.get(f"{{{ns_draw}}}fill") == "solid":
                    entry["bg_color"] = _parse_hex_rgb(dpp.get(f"{{{ns_draw}}}fill-color"))
                tp = st_el.find(f"{{{ns_style}}}text-properties")
                if tp is not None:
                    fs = tp.get(f"{{{ns_fo}}}font-size")
                    if fs and "pt" in fs:
                        try:
                            entry["font_pt"] = float(fs.replace("pt", "").strip())
                        except ValueError:
                            pass
                    if tp.get(f"{{{ns_fo}}}font-weight") == "bold":
                        entry["bold"] = True
                    col = tp.get(f"{{{ns_fo}}}color")
                    if col:
                        entry["color"] = _parse_hex_rgb(col, (24, 28, 36))
                styles_map[sname] = entry

        _collect_styles(styles_root)
        _collect_styles(content_root)

        if styles_root is not None:
            for mp in styles_root.iter(f"{{{ns_style}}}master-page"):
                mname = mp.get(f"{{{ns_style}}}name", "")
                master_pages[mname] = {
                    "layout": mp.get(f"{{{ns_style}}}page-layout-name", ""),
                    "style": mp.get(f"{{{ns_draw}}}style-name", ""),
                    "elements": list(mp),
                }

        pages = list(content_root.findall(f".//{{{ns_draw}}}page"))
        if not pages:
            raise ValueError(f"No slides found inside ODP file: {odp_path.name}")

        slides: List[Dict[str, Any]] = []
        for idx, page in enumerate(pages):
            mname = page.get(f"{{{ns_draw}}}master-page-name", "")
            mp_info = master_pages.get(mname, {})
            pw_cm, ph_cm = page_layouts.get(mp_info.get("layout", ""), (page_w_cm, page_h_cm))
            if pw_cm <= 0:
                pw_cm, ph_cm = page_w_cm, page_h_cm
            px_per_cm = out_w / pw_cm
            out_h = max(480, int(round(ph_cm * px_per_cm)))
            if out_h % 2 == 1:
                out_h += 1

            pstyle = page.get(f"{{{ns_draw}}}style-name", "")
            bg_col = styles_map.get(pstyle, {}).get("bg_color") or styles_map.get(mp_info.get("style", ""), {}).get("bg_color") or (255, 255, 255)
            canvas = Image.new("RGB", (out_w, out_h), bg_col)
            draw = ImageDraw.Draw(canvas)

            for m_el in mp_info.get("elements", []):
                _draw_odp_element(m_el, canvas, draw, zf, px_per_cm, styles_map)
            for p_el in list(page):
                _draw_odp_element(p_el, canvas, draw, zf, px_per_cm, styles_map)

            out_png = out_dir / f"{prefix}_odp_{idx+1}.png"
            canvas.save(out_png, format="PNG")
            slides.append({
                "title": f"{_clean_stem(odp_path)} · Slide {idx+1}",
                "image_path": out_png,
            })
        return slides


# THIS FUNCTION CONVERTS WORD (.DOCX) DOCUMENTS INTO SLIDE IMAGES WITH OR WITHOUT LIBREOFFICE
def _extract_docx_slides(docx_path: Path, out_dir: Path, prefix: str) -> List[Dict[str, Any]]:
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if soffice:
        try:
            return _extract_with_office_or_ql(docx_path, out_dir, prefix)
        except Exception:
            pass

    w_ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    out_w, out_h = 1024, 576
    canvas = Image.new("RGB", (out_w, out_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font = _load_font(22, bold=False)

    with zipfile.ZipFile(docx_path, "r") as zf:
        xml_bytes = zf.read("word/document.xml")
        root = ET.fromstring(xml_bytes)
        cur_y = 32
        for para in root.iter(f"{{{w_ns}}}p"):
            txt = "".join(t.text or "" for t in para.iter(f"{{{w_ns}}}t")).strip()
            if not txt:
                cur_y += 14
                continue
            for line in textwrap.wrap(txt, width=68):
                if cur_y > out_h - 32:
                    break
                draw.text((36, cur_y), line, font=font, fill=(24, 28, 36))
                cur_y += 30

    out_png = out_dir / f"{prefix}_docx_1.png"
    canvas.save(out_png, format="PNG")
    return [{"title": _clean_stem(docx_path), "image_path": out_png}]


def ingest_slide_files(file_paths: List[Path], out_dir: Path) -> List[Dict[str, Any]]:
    """Convert arbitrary uploaded slide inputs (images, PDFs, PPTX/PPT/ODP/DOCX/decks) into ordered PNGs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    results: List[Dict[str, Any]] = []
    for idx, src in enumerate(file_paths):
        ext = src.suffix.lower()
        prefix = f"slide_{idx+1:02d}"
        if ext in IMAGE_EXTS or ext in HEIC_EXTS:
            dest = out_dir / f"{prefix}.png"
            _normalize_image_to_png(src, dest)
            results.append({"title": _clean_stem(src), "image_path": dest})
        elif ext == ".pdf":
            results.extend(_extract_pdf_slides(src, out_dir, prefix))
        elif ext == ".pptx":
            results.extend(_extract_pptx_slides(src, out_dir, prefix))
        elif ext == ".odp":
            results.extend(_extract_odp_slides(src, out_dir, prefix))
        elif ext == ".docx":
            results.extend(_extract_docx_slides(src, out_dir, prefix))
        else:
            if zipfile.is_zipfile(src):
                with zipfile.ZipFile(src, "r") as zf:
                    znames = set(zf.namelist())
                if "content.xml" in znames:
                    results.extend(_extract_odp_slides(src, out_dir, prefix))
                    continue
                if "ppt/presentation.xml" in znames:
                    results.extend(_extract_pptx_slides(src, out_dir, prefix))
                    continue
                if "word/document.xml" in znames:
                    results.extend(_extract_docx_slides(src, out_dir, prefix))
                    continue
            try:
                dest = out_dir / f"{prefix}.png"
                _normalize_image_to_png(src, dest)
                results.append({"title": _clean_stem(src), "image_path": dest})
            except Exception:
                results.extend(_extract_with_office_or_ql(src, out_dir, prefix))
    return results
