# syntax=docker/dockerfile:1

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    LANG=C.UTF-8 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/home/appuser/.cache/huggingface

WORKDIR /app

# Optimize Docker layer caching (rag-perf-optimizer):
# Install Python runtime dependencies before copying application source code so
# code-only edits reuse the cached dependency layer.
COPY pyproject.toml README.md ./
RUN python -c "import pathlib, tomllib; deps = tomllib.loads(pathlib.Path('pyproject.toml').read_text(encoding='utf-8'))['project']['dependencies']; pathlib.Path('/tmp/requirements.txt').write_text('\n'.join(deps) + '\n', encoding='utf-8')" \
    && pip install --no-cache-dir -r /tmp/requirements.txt \
    && rm -f /tmp/requirements.txt

# Copy application source and install the package without re-resolving dependencies.
COPY src/ ./src/
RUN pip install --no-cache-dir --no-deps .

# Run as a dedicated non-root user with writable data and model cache directories
# (rag-security-audit). Never bake `.env`, API keys, or local ChromaDB files into the image.
RUN addgroup --system appgroup \
    && adduser --system --ingroup appgroup --home /home/appuser --shell /sbin/nologin appuser \
    && mkdir -p /app/data/chroma /app/data/uploads /home/appuser/.cache/huggingface \
    && chown -R appuser:appgroup /app /home/appuser

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import sys, urllib.request; resp = urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=3); sys.exit(0 if resp.status == 200 else 1)"

CMD ["uvicorn", "rag_assistant.main:app", "--host", "0.0.0.0", "--port", "8000"]
