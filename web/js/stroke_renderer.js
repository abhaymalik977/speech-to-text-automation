/**
 * Stage 4 Canvas Renderer: Progressive Stylus Handwriting & Debug Safe-Zone Overlay.
 */
// THIS FILE DRAWS PROGRESSIVE STYLUS PEN STROKES ON TOP OF THE SLIDE IMAGE IN SYNC WITH THE AUDIO TIME
window.StrokeRenderer = (() => {
  // THIS SMOOTHS PEN SPEED AT START AND END OF EACH STROKE
  function easeInOut(u) {
    const c = Math.max(0, Math.min(1, u));
    return c * c * (3 - 2 * c);
  }

  // THIS CALCULATES EXACTLY HOW MUCH OF A PEN LINE SHOULD BE VISIBLE AT THE CURRENT SECOND
  function slicePolyline(pts, u) {
    if (!pts || pts.length === 0) return { points: [], tip: null };
    if (u >= 1) return { points: pts, tip: pts[pts.length - 1] };
    if (u <= 0) return { points: [], tip: pts[0] };

    const segLens = [];
    let total = 0;
    for (let i = 1; i < pts.length; i++) {
      const len = Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
      segLens.push(len);
      total += len;
    }
    if (total <= 1e-6) return { points: [pts[0]], tip: pts[0] };

    const target = total * easeInOut(u);
    let acc = 0;
    const out = [pts[0]];
    for (let i = 0; i < segLens.length; i++) {
      const slen = segLens[i];
      const p0 = pts[i];
      const p1 = pts[i + 1];
      if (acc + slen >= target) {
        const frac = (target - acc) / Math.max(1e-6, slen);
        const tip = [p0[0] + (p1[0] - p0[0]) * frac, p0[1] + (p1[1] - p0[1]) * frac];
        out.push(tip);
        return { points: out, tip };
      }
      out.push(p1);
      acc += slen;
    }
    return { points: out, tip: pts[pts.length - 1] };
  }

  function drawPolyline(ctx, pts, scale) {
    if (pts.length < 2) return;
    ctx.beginPath();
    ctx.moveTo(pts[0][0] * scale, pts[0][1] * scale);
    for (let i = 1; i < pts.length; i++) {
      ctx.lineTo(pts[i][0] * scale, pts[i][1] * scale);
    }
    ctx.stroke();
  }

  function getDoubleUnderlineStrokes(ann) {
    // Dynamically derive secondary stroke if mode_styles asks for double underline
    const s0 = ann.strokes && ann.strokes[0];
    if (!s0) return [];
    const pts1 = s0.points;
    const pts2 = pts1.map(([x, y], idx) => [
      x + (idx === 0 ? 3 : 0),
      y + 4.4 + Math.sin(idx * 0.4) * 0.4,
    ]);
    const midT = ann.t_start + (ann.t_end - ann.t_start) * 0.55;
    return [
      { points: pts1, t_start: ann.t_start, t_end: midT },
      { points: pts2, t_start: midT, t_end: ann.t_end },
    ];
  }

  // THIS DRAWS EVERY ACTIVE PEN STROKE AND THE GLOWING PEN TIP ONTO THE HTML5 CANVAS
  function renderAnnotations(ctx, timeline, tSec, mode = "board", scale = 1.0, showTip = true) {
    if (!timeline || !timeline.annotations) return;
    ctx.save();
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    let activeTip = null;
    let activeColor = "#2563eb";

    for (const ann of timeline.annotations) {
      const modes = ann.modes || ["board", "hybrid"];
      if (!modes.includes(mode)) continue;
      if (tSec < ann.t_start) continue;
      if (ann.t_hide != null && tSec >= ann.t_hide) continue;

      const styleOverride = (ann.mode_styles && ann.mode_styles[mode]) || {};
      const color = styleOverride.color || ann.color || "#1e2430";
      const lineWidth = (styleOverride.stroke_width || ann.stroke_width || 2.3) * scale;

      ctx.strokeStyle = color;
      ctx.lineWidth = lineWidth;
      ctx.shadowColor = "rgba(15, 23, 42, 0.14)";
      ctx.shadowBlur = 0.8 * scale;

      let strokes = ann.strokes;
      if ((!strokes || strokes.length === 0) && ann.type === "underline") {
        strokes = window.StrokeFonts.compileFallbackUnderline(ann);
      }
      if (styleOverride.style === "double" && ann.type === "underline" && strokes && strokes.length === 1) {
        strokes = getDoubleUnderlineStrokes(ann);
      }

      if (!strokes) continue;
      for (const st of strokes) {
        if (tSec < st.t_start) continue;
        const dur = st.t_end - st.t_start;
        const u = dur <= 0 ? 1 : Math.min(1, (tSec - st.t_start) / dur);
        const sliced = slicePolyline(st.points, u);
        drawPolyline(ctx, sliced.points, scale);
        if (u > 0 && u < 1 && sliced.tip) {
          activeTip = sliced.tip;
          activeColor = color;
        }
      }
    }

    if (showTip && activeTip) {
      const tx = activeTip[0] * scale;
      const ty = activeTip[1] * scale;
      ctx.shadowBlur = 0;
      ctx.fillStyle = "rgba(59, 130, 246, 0.22)";
      ctx.beginPath();
      ctx.arc(tx, ty, 7.5 * scale, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = activeColor === "#b91c1c" ? "#dc2626" : "#2563eb";
      ctx.beginPath();
      ctx.arc(tx, ty, 3.2 * scale, 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.restore();
  }

  function renderDebugOverlay(ctx, ocrData, scale = 1.0) {
    if (!ocrData) return;
    ctx.save();

    // 1. OpenCV Safe-Zone Rectangle
    if (ocrData.safe_zone) {
      const sz = ocrData.safe_zone;
      ctx.fillStyle = "rgba(6, 182, 212, 0.08)";
      ctx.fillRect(sz.x * scale, sz.y * scale, sz.w * scale, sz.h * scale);
      ctx.strokeStyle = "#0891b2";
      ctx.lineWidth = 2 * scale;
      ctx.setLineDash([7 * scale, 5 * scale]);
      ctx.strokeRect(sz.x * scale, sz.y * scale, sz.w * scale, sz.h * scale);
      ctx.setLineDash([]);
      ctx.fillStyle = "#0e7490";
      ctx.font = `600 ${Math.round(12 * scale)}px sans-serif`;
      ctx.fillText(
        `OpenCV Safe-Zone (${sz.w}×${sz.h})`,
        (sz.x + sz.w - 178) * scale,
        (sz.y + sz.h - 10) * scale
      );
    }

    // 2. OCR Printed Line Boxes
    ctx.lineWidth = 1.4 * scale;
    for (const line of ocrData.lines || []) {
      ctx.strokeStyle = "rgba(245, 158, 11, 0.85)";
      ctx.strokeRect(line.x * scale, line.y * scale, line.w * scale, line.h * scale);
    }

    // 3. Key Term Tokens
    for (const tok of ocrData.key_terms || []) {
      ctx.strokeStyle = "rgba(239, 68, 68, 0.7)";
      ctx.strokeRect(tok.x * scale, tok.y * scale, tok.w * scale, tok.h * scale);
    }

    // 4. MCQ Options
    for (const opt of ocrData.options || []) {
      const b = opt.bbox;
      ctx.strokeStyle = "rgba(22, 163, 74, 0.9)";
      ctx.strokeRect(b.x * scale, b.y * scale, b.w * scale, b.h * scale);
    }

    ctx.restore();
  }

  return { renderAnnotations, renderDebugOverlay };
})();
