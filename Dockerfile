# Multi-stage build: installs deps in a builder, copies only runtime into the
# final image so the deployed container stays slim.
FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

# System deps required by xgboost / scikit-learn wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --prefix=/install -r requirements.txt

# ---------------------------------------------------------------------------
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/install/bin:$PATH" \
    PYTHONPATH="/app"

WORKDIR /app

# libgomp is needed at runtime too (xgboost).
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --shell /bin/bash appuser

COPY --from=builder /install /install
COPY ripplpredict ./ripplpredict
COPY app ./app
COPY models ./models
COPY data ./data

# Uncomment to train inside the image (HF Spaces without Git LFS):
# RUN python -m ripplpredict.train --synthetic

USER appuser

# PORT is respected by HF Spaces (7860), Render (10000), Fly (8080), etc.
# Defaults to 8000 for local Docker runs.
ENV PORT=8000
EXPOSE 8000
EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os, urllib.request; \
urllib.request.urlopen(f'http://localhost:{os.environ.get(\"PORT\", 8000)}/health', timeout=3)" || exit 1

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
