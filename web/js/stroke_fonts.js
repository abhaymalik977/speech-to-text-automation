/**
 * Client-side Single-Line Vector Stroke Font & Math Compiler.
 * Mirrors pipeline/stroke_engine.py so primitives can be compiled dynamically
 * in the browser whenever needed, while using pre-compiled strokes by default.
 */
// THIS FILE LOADS THE PEN STROKE GLYPH SHAPES AND CONVERTS STRAIGHT LINES INTO SMOOTH HANDWRITTEN CURVES
window.StrokeFonts = (() => {
  let glyphTable = null;

  // THIS FETCHES THE SINGLE-LINE HANDWRITING LETTER SHAPES FROM THE BACKEND
  async function ensureLoaded() {
    if (glyphTable) return glyphTable;
    const res = await fetch("/api/glyphs");
    glyphTable = await res.json();
    return glyphTable;
  }

  // THIS DOES CATMULL-ROM CURVE MATHEMATICS SO LETTERS AND NUMBERS LOOK SMOOTH INSTEAD OF SHARP CORNERS
  function catmullRom(pts, samplesPerSeg = 7) {
    if (pts.length <= 2) {
      if (pts.length === 2) {
        const out = [];
        for (let i = 0; i <= samplesPerSeg; i++) {
          const t = i / samplesPerSeg;
          out.push([
            pts[0][0] + (pts[1][0] - pts[0][0]) * t,
            pts[0][1] + (pts[1][1] - pts[0][1]) * t,
          ]);
        }
        return out;
      }
      return pts.slice();
    }
    const padded = [pts[0], ...pts, pts[pts.length - 1]];
    const out = [];
    for (let i = 1; i < padded.length - 2; i++) {
      const [p0, p1, p2, p3] = [padded[i - 1], padded[i], padded[i + 1], padded[i + 2]];
      for (let s = 0; s < samplesPerSeg; s++) {
        const t = s / samplesPerSeg;
        const t2 = t * t;
        const t3 = t2 * t;
        const x = 0.5 * (
          2 * p1[0] +
          (-p0[0] + p2[0]) * t +
          (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 +
          (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3
        );
        const y = 0.5 * (
          2 * p1[1] +
          (-p0[1] + p2[1]) * t +
          (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 +
          (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3
        );
        out.push([x, y]);
      }
    }
    out.push(pts[pts.length - 1]);
    return out;
  }

  // THIS ADDS TINY NATURAL HAND MOVEMENT SO PEN LINES LOOK LIKE A REAL TEACHER WRITING
  function addHandJitter(pts, seed = 1, amp = 0.65) {
    if (pts.length < 2 || amp <= 0) return pts;
    const n = pts.length;
    const phase = (Math.sin(seed * 12.9898) * 43758.5453) % (Math.PI * 2);
    const freq = 0.24;
    return pts.map(([x, y], i) => {
      const env = Math.sin((Math.PI * i) / Math.max(1, n - 1));
      return [
        x + Math.sin(i * freq + phase) * amp * 0.45 * env,
        y + Math.cos(i * freq * 1.17 + phase) * amp * 0.75 * env,
      ];
    });
  }

  function compileFallbackUnderline(ann) {
    const x1 = ann.x1;
    const y1 = ann.y1;
    const x2 = ann.x2 ?? x1 + 80;
    const y2 = ann.y2 ?? y1;
    const midX = (x1 + x2) * 0.5;
    const midY = (y1 + y2) * 0.5 + 2.4;
    const pts = addHandJitter(catmullRom([[x1, y1], [midX, midY], [x2, y2]], 10), 7, 0.8);
    return [{ points: pts, t_start: ann.t_start, t_end: ann.t_end }];
  }

  return { ensureLoaded, catmullRom, addHandJitter, compileFallbackUnderline };
})();
