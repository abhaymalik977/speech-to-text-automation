/**
 * Clean Minimal Player: Handwritten & Handwritten + Captions, Multi-Slide Presentation,
 * Two-Button Upload + Generate Flow, and Bottom Interactive Dashboard.
 */
// THIS MAIN JAVASCRIPT FILE CONNECTS UPLOAD BUTTONS, AUDIO PLAYBACK, PEN STROKES, CAPTIONS, AND MP4 EXPORT
(() => {
  const state = {
    projectId: null,
    slides: [],
    currentSlideIdx: 0,
    timeline: null,
    mode: "board", // "board" | "hybrid"
    rafId: null,
    isSeeking: false,
    autoPlayNext: false,
  };

  const slideStage = document.getElementById("slide-stage");
  const emptyStage = document.getElementById("empty-stage");
  const slideImg = document.getElementById("slide-image");
  const strokeCanvas = document.getElementById("stroke-canvas");
  const audioEl = document.getElementById("narration-audio");
  const captionCard = document.getElementById("caption-card");
  const captionTextEl = document.getElementById("caption-text");

  const deckBar = document.getElementById("deck-bar");
  const deckPills = document.getElementById("deck-pills");
  const btnPrevSlide = document.getElementById("btn-prev-slide");
  const btnNextSlide = document.getElementById("btn-next-slide");

  const inputImage = document.getElementById("input-image");
  const inputAudio = document.getElementById("input-audio");
  const imageLabel = document.getElementById("image-label");
  const audioLabel = document.getElementById("audio-label");
  const uploadForm = document.getElementById("upload-form");
  const btnGenerate = document.getElementById("btn-generate");
  const statusBanner = document.getElementById("status-banner");

  const btnPlay = document.getElementById("btn-play");
  const iconPlay = document.getElementById("icon-play");
  const iconPause = document.getElementById("icon-pause");
  const timeDisplay = document.getElementById("time-display");
  const scrubberInput = document.getElementById("scrubber-input");
  const scrubberFill = document.getElementById("scrubber-fill");
  const stepMarkersEl = document.getElementById("step-markers");
  const stepChipsEl = document.getElementById("step-chips");
  const speedSelect = document.getElementById("speed-select");

  const segBtns = document.querySelectorAll(".seg-btn");
  const btnExportMp4 = document.getElementById("btn-export-mp4");
  const btnTranscriptToggle = document.getElementById("btn-transcript-toggle");
  const transcriptPanel = document.getElementById("transcript-panel");
  const toastEl = document.getElementById("toast");

  function fmtTime(sec) {
    if (!Number.isFinite(sec) || sec < 0) sec = 0;
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  }

  let toastTimer = null;
  function showToast(msg, ms = 3500) {
    toastEl.textContent = msg;
    toastEl.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.add("hidden"), ms);
  }

  function escapeHtml(str) {
    return str
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  function getDuration() {
    if (Number.isFinite(audioEl.duration) && audioEl.duration > 0) return audioEl.duration;
    return state.timeline?.meta?.duration || 0;
  }

  function resizeCanvas() {
    if (!state.timeline || !slideImg.clientWidth) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    strokeCanvas.width = Math.round(slideImg.clientWidth * dpr);
    strokeCanvas.height = Math.round(slideImg.clientHeight * dpr);
    renderAtTime(audioEl.currentTime || 0);
  }

  // THIS FUNCTION TYPES OUT CAPTIONS WORD BY WORD IN SYNC WITH THE TEACHER'S VOICE
  function getLiveCaptionAt(tSec) {
    const caps = state.timeline?.captions || [];
    for (const cap of caps) {
      if (tSec >= cap.start && tSec <= cap.end) {
        const words = [];
        for (const wd of cap.words || []) {
          if (tSec >= wd.end) {
            words.push(wd.display);
          } else if (tSec >= wd.start) {
            const frac = (tSec - wd.start) / Math.max(0.05, wd.end - wd.start);
            const chars = Math.max(1, Math.round(wd.display.length * frac));
            words.push(wd.display.slice(0, chars));
            break;
          } else {
            break;
          }
        }
        return words.join(" ");
      }
    }
    return "";
  }

  function updateCaptionUI(tSec) {
    if (state.mode !== "hybrid") {
      captionCard.classList.add("hidden");
      return;
    }
    captionCard.classList.remove("hidden");
    if (!state.timeline) {
      captionTextEl.innerHTML = '<span class="caption-placeholder">Captions appear here during playback...</span>';
      return;
    }
    const txt = getLiveCaptionAt(tSec);
    if (txt) {
      captionTextEl.innerHTML = `${escapeHtml(txt)}<span class="caption-cursor"></span>`;
    } else if (tSec < 0.4) {
      captionTextEl.innerHTML = '<span class="caption-placeholder">Press Play to start...</span>';
    } else {
      captionTextEl.innerHTML = "";
    }
  }

  function updateChaptersAndTranscript(tSec) {
    const steps = state.timeline?.steps || [];
    let activeIdx = -1;
    for (let i = 0; i < steps.length; i++) {
      if (tSec >= steps[i].t) activeIdx = i;
    }
    document.querySelectorAll(".step-chip").forEach((el, idx) => {
      el.classList.toggle("active", idx === activeIdx);
    });

    if (!transcriptPanel.classList.contains("hidden")) {
      document.querySelectorAll(".word-chip").forEach((chip) => {
        const s = Number(chip.dataset.s);
        const e = Number(chip.dataset.e);
        chip.classList.toggle("active", tSec >= s && tSec <= e + 0.06);
      });
    }
  }

  // THIS FUNCTION REDRAWS THE PEN STROKES, PROGRESS BAR, CAPTIONS, AND ACTIVE CHAPTER EVERY FRAME
  function renderAtTime(tSec) {
    if (!state.timeline) {
      updateCaptionUI(0);
      return;
    }
    const dur = getDuration();
    const pct = dur > 0 ? Math.min(100, (tSec / dur) * 100) : 0;

    if (!state.isSeeking) {
      scrubberInput.value = String(tSec);
      scrubberFill.style.width = `${pct}%`;
    }
    timeDisplay.textContent = `${fmtTime(tSec)} / ${fmtTime(dur)}`;

    const ctx = strokeCanvas.getContext("2d");
    ctx.clearRect(0, 0, strokeCanvas.width, strokeCanvas.height);
    const scale = strokeCanvas.width / (state.timeline.meta.width || 1024);
    window.StrokeRenderer.renderAnnotations(ctx, state.timeline, tSec, state.mode, scale, true);

    updateCaptionUI(tSec);
    updateChaptersAndTranscript(tSec);
  }

  function tickLoop() {
    renderAtTime(audioEl.currentTime || 0);
    if (!audioEl.paused && !audioEl.ended) {
      state.rafId = requestAnimationFrame(tickLoop);
    }
  }

  function setPlayingUI(isPlaying) {
    iconPlay.classList.toggle("hidden", isPlaying);
    iconPause.classList.toggle("hidden", !isPlaying);
  }

  function togglePlay() {
    if (!state.timeline || !audioEl.src) {
      showToast("Please upload photo(s) or slides and audio first.");
      return;
    }
    if (audioEl.paused || audioEl.ended) {
      if (audioEl.ended) audioEl.currentTime = 0;
      audioEl.play();
    } else {
      audioEl.pause();
    }
  }

  function seekTo(sec) {
    if (!state.timeline) return;
    const dur = getDuration();
    audioEl.currentTime = Math.max(0, Math.min(dur, sec));
    renderAtTime(audioEl.currentTime);
  }

  function setMode(newMode) {
    state.mode = newMode === "hybrid" ? "hybrid" : "board";
    segBtns.forEach((btn) => btn.classList.toggle("active", btn.dataset.mode === state.mode));
    renderAtTime(audioEl.currentTime || 0);
  }

  function populateTranscript(tl) {
    const wordContainer = document.getElementById("word-tokens");
    wordContainer.innerHTML = "";
    for (const w of tl.audio?.words || []) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "word-chip";
      btn.dataset.s = w.start;
      btn.dataset.e = w.end;
      btn.textContent = w.word;
      btn.addEventListener("click", () => seekTo(w.start));
      wordContainer.appendChild(btn);
    }
  }

  function populateSteps(tl) {
    const dur = tl.meta?.duration || 0;
    const steps = tl.steps || [];
    stepMarkersEl.innerHTML = "";
    stepChipsEl.innerHTML = "";

    steps.forEach((st, idx) => {
      const pct = Math.min(98, Math.max(2, (st.t / dur) * 100));
      const dot = document.createElement("div");
      dot.className = "step-marker-dot";
      dot.style.left = `${pct}%`;
      stepMarkersEl.appendChild(dot);

      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "step-chip";
      chip.textContent = `${idx + 1}. ${st.title} (${fmtTime(st.t)})`;
      chip.addEventListener("click", () => seekTo(st.t));
      stepChipsEl.appendChild(chip);
    });
  }

  function renderDeckBar() {
    if (state.slides.length <= 1) {
      deckBar.classList.add("hidden");
      return;
    }
    deckBar.classList.remove("hidden");
    deckPills.innerHTML = "";
    state.slides.forEach((sl, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `deck-pill ${idx === state.currentSlideIdx ? "active" : ""}`;
      btn.textContent = `Slide ${idx + 1} / ${state.slides.length}`;
      btn.addEventListener("click", () => selectSlide(idx, false));
      deckPills.appendChild(btn);
    });
    btnPrevSlide.disabled = state.currentSlideIdx <= 0;
    btnNextSlide.disabled = state.currentSlideIdx >= state.slides.length - 1;
  }

  function showEmptyState() {
    state.projectId = null;
    state.slides = [];
    state.currentSlideIdx = 0;
    state.timeline = null;
    slideStage.classList.add("is-empty");
    emptyStage.classList.remove("hidden");
    slideImg.classList.add("hidden");
    slideImg.removeAttribute("src");
    strokeCanvas.classList.add("hidden");
    scrubberInput.max = "0";
    scrubberInput.value = "0";
    scrubberFill.style.width = "0%";
    timeDisplay.textContent = "00:00 / 00:00";
    stepMarkersEl.innerHTML = "";
    stepChipsEl.innerHTML = "";
    document.getElementById("word-tokens").innerHTML = "";
    deckBar.classList.add("hidden");
    updateCaptionUI(0);
  }

  function selectSlide(idx, autoPlay = false) {
    if (idx < 0 || idx >= state.slides.length) return;
    state.currentSlideIdx = idx;
    const sl = state.slides[idx];
    state.timeline = sl.timeline;

    slideStage.classList.remove("is-empty");
    emptyStage.classList.add("hidden");
    slideImg.classList.remove("hidden");
    strokeCanvas.classList.remove("hidden");

    const dur = sl.timeline.meta.duration || 0;
    scrubberInput.max = String(dur);
    scrubberInput.value = "0";

    slideImg.onload = () => {
      resizeCanvas();
      renderAtTime(0);
    };
    slideImg.src = sl.image_url;
    audioEl.src = sl.audio_url;
    audioEl.playbackRate = Number(speedSelect.value || 1);
    audioEl.load();

    populateSteps(sl.timeline);
    populateTranscript(sl.timeline);
    renderDeckBar();

    if (autoPlay) {
      audioEl.play().catch(() => {});
    }
  }

  function loadProject(payload, autoPlay = false) {
    state.projectId = payload.project_id;
    state.slides = payload.slides || [];
    if (state.slides.length > 0) {
      selectSlide(0, autoPlay);
    }
  }

  // THIS FUNCTION ASKS THE PYTHON BACKEND TO CREATE AND DOWNLOAD THE FINAL MP4 VIDEO FILE
  async function downloadMp4() {
    if (!state.timeline || !state.projectId) {
      showToast("Please upload photo(s) or slides and audio first.");
      return;
    }
    btnExportMp4.disabled = true;
    showToast("Generating MP4 video...", 6000);

    try {
      const fd = new FormData();
      fd.append("project_id", state.projectId);
      fd.append("mode", state.mode);
      fd.append("fps", "30");

      const res = await fetch("/api/export", { method: "POST", body: fd });
      if (!res.ok) throw new Error(await res.text());
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `annotated_${state.mode}_${state.projectId}.mp4`;
      a.click();
      URL.revokeObjectURL(url);
      showToast("Video saved!");
    } catch (err) {
      showToast(`Export failed: ${err.message}`, 5000);
    } finally {
      btnExportMp4.disabled = false;
    }
  }

  // Upload Pickers (support multi-file & all slide/audio formats without clutter)
  inputImage.addEventListener("change", () => {
    const files = Array.from(inputImage.files || []);
    if (files.length === 0) {
      imageLabel.textContent = "Upload Photo";
    } else if (files.length === 1) {
      imageLabel.textContent = files[0].name;
    } else {
      imageLabel.textContent = `${files.length} files selected`;
    }
    imageLabel.parentElement.classList.toggle("has-file", files.length > 0);
  });

  inputAudio.addEventListener("change", () => {
    const files = Array.from(inputAudio.files || []);
    if (files.length === 0) {
      audioLabel.textContent = "Upload Audio";
    } else if (files.length === 1) {
      audioLabel.textContent = files[0].name;
    } else {
      audioLabel.textContent = `${files.length} audio files`;
    }
    audioLabel.parentElement.classList.toggle("has-file", files.length > 0);
  });

  // THIS HANDLES CLICKING GENERATE TO UPLOAD SLIDES/PHOTOS/PDF/PPT AND AUDIO TO THE PYTHON BACKEND
  uploadForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const slideFiles = Array.from(inputImage.files || []);
    const audioFiles = Array.from(inputAudio.files || []);

    if (slideFiles.length === 0 && audioFiles.length === 0) {
      if (state.timeline) {
        togglePlay();
      } else {
        showToast("Please upload both a slide/photo and an audio file.");
      }
      return;
    }
    if (slideFiles.length === 0 || audioFiles.length === 0) {
      showToast("Please upload both a slide/photo and an audio file.");
      return;
    }

    btnGenerate.disabled = true;
    btnGenerate.textContent = "Generating...";
    statusBanner.textContent = "Processing slides and syncing audio one by one...";
    statusBanner.classList.remove("hidden");

    try {
      const fd = new FormData();
      for (const f of slideFiles) fd.append("slides", f);
      for (const a of audioFiles) fd.append("audios", a);

      const res = await fetch("/api/process", { method: "POST", body: fd });
      if (!res.ok) throw new Error(await res.text());
      const payload = await res.json();
      loadProject(payload, true);
      statusBanner.textContent = payload.slide_count > 1
        ? `Ready! Presenting ${payload.slide_count} slides one by one.`
        : "Ready!";
      setTimeout(() => statusBanner.classList.add("hidden"), 4000);
    } catch (err) {
      statusBanner.textContent = `Could not process files: ${err.message}`;
    } finally {
      btnGenerate.disabled = false;
      btnGenerate.textContent = "Generate";
    }
  });

  // Playback & Auto-Advance Across Multiple Slides
  btnPlay.addEventListener("click", togglePlay);
  btnPrevSlide.addEventListener("click", () => selectSlide(state.currentSlideIdx - 1, !audioEl.paused));
  btnNextSlide.addEventListener("click", () => selectSlide(state.currentSlideIdx + 1, !audioEl.paused));

  audioEl.addEventListener("play", () => {
    setPlayingUI(true);
    cancelAnimationFrame(state.rafId);
    state.rafId = requestAnimationFrame(tickLoop);
  });

  audioEl.addEventListener("pause", () => {
    setPlayingUI(false);
    cancelAnimationFrame(state.rafId);
    renderAtTime(audioEl.currentTime || 0);
  });

  audioEl.addEventListener("ended", () => {
    setPlayingUI(false);
    cancelAnimationFrame(state.rafId);
    renderAtTime(getDuration());
    if (state.currentSlideIdx + 1 < state.slides.length) {
      setTimeout(() => selectSlide(state.currentSlideIdx + 1, true), 650);
    }
  });

  audioEl.addEventListener("loadedmetadata", () => {
    scrubberInput.max = String(getDuration());
    renderAtTime(audioEl.currentTime || 0);
  });

  scrubberInput.addEventListener("input", () => {
    state.isSeeking = true;
    const t = Number(scrubberInput.value);
    const pct = (t / Math.max(0.1, getDuration())) * 100;
    scrubberFill.style.width = `${pct}%`;
    audioEl.currentTime = t;
    renderAtTime(t);
  });

  scrubberInput.addEventListener("change", () => {
    state.isSeeking = false;
  });

  speedSelect.addEventListener("change", () => {
    audioEl.playbackRate = Number(speedSelect.value);
  });

  segBtns.forEach((btn) => {
    btn.addEventListener("click", () => setMode(btn.dataset.mode));
  });

  btnExportMp4.addEventListener("click", downloadMp4);

  btnTranscriptToggle.addEventListener("click", () => {
    transcriptPanel.classList.toggle("hidden");
    btnTranscriptToggle.classList.toggle("active", !transcriptPanel.classList.contains("hidden"));
    updateChaptersAndTranscript(audioEl.currentTime || 0);
  });

  window.addEventListener("keydown", (e) => {
    if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;
    if (e.code === "Space") {
      e.preventDefault();
      togglePlay();
    } else if (e.code === "ArrowLeft") {
      seekTo((audioEl.currentTime || 0) - 2);
    } else if (e.code === "ArrowRight") {
      seekTo((audioEl.currentTime || 0) + 2);
    }
  });

  window.addEventListener("resize", resizeCanvas);

  (async function init() {
    await window.StrokeFonts.ensureLoaded();
    showEmptyState();
  })();
})();
