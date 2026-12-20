FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    ONNXRUNTIME_NUM_THREADS=1 \
    PIPER_MODEL_DIR=/app/piper_models \
    PORT=10000

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    espeak-ng \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /app/requirements.txt

# Pre-download 4 compact Piper ONNX voices (US/UK female+male) as guaranteed offline-model fallback
RUN mkdir -p /app/piper_models && \
    for item in \
      "en/en_US/lessac/medium/en_US-lessac-medium" \
      "en/en_US/ryan/medium/en_US-ryan-medium" \
      "en/en_GB/alba/medium/en_GB-alba-medium" \
      "en/en_GB/alan/medium/en_GB-alan-medium"; do \
      name=$(basename "$item"); \
      curl -fL --retry 3 --retry-delay 2 "https://huggingface.co/rhasspy/piper-voices/resolve/main/${item}.onnx" -o "/app/piper_models/${name}.onnx"; \
      curl -fL --retry 3 --retry-delay 2 "https://huggingface.co/rhasspy/piper-voices/resolve/main/${item}.onnx.json" -o "/app/piper_models/${name}.onnx.json"; \
    done

COPY app.py /app/app.py

EXPOSE 10000

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1 --timeout-keep-alive 30"]
