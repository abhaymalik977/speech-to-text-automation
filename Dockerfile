FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface \
    PORT=8000

WORKDIR /app

# Install OpenCV runtime libs, Unicode fonts, and LibreOffice Impress (.ppt/.odp/.docx support)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    fonts-dejavu-core \
    fonts-liberation \
    libreoffice-impress \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --default-timeout=180 --retries=10 -r requirements.txt

COPY . .

# Prewarm glyph table, RapidOCR, and faster-whisper base.en model in image for instant cold start
RUN mkdir -p data/projects /app/.cache/huggingface \
    && python -c "from pipeline.glyph_builder import save_glyph_table; save_glyph_table('data/stroke_glyphs.json')" \
    && (python -c "from pipeline.ocr_layout import get_ocr; get_ocr()" || true) \
    && (python -c "from pipeline.audio_align import get_whisper_model; get_whisper_model('base.en')" || true)

EXPOSE 8000

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"]
