# Inference/serving image for TransferLab Banking77 intents classifier.
# Training is NOT performed here. Artifacts and data are mounted as volumes at runtime.

FROM python:3.12-slim

WORKDIR /app

# ── System dependencies ───────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# ── Python dependencies ───────────────────────────────────────────────────────
# Copy only dependency manifests first to leverage layer caching.
COPY pyproject.toml requirements.txt ./

RUN pip install --upgrade pip --no-cache-dir \
    && pip install -r requirements.txt --no-cache-dir

# ── Application source ────────────────────────────────────────────────────────
# Artifacts, data, tests, and docs are intentionally excluded via .dockerignore.
COPY transferlab/ ./transferlab/
COPY scripts/ ./scripts/
COPY configs/ ./configs/
COPY README.md ./

# Install the package itself after source is present (deps already cached above).
RUN pip install -e . --no-cache-dir --no-deps

# ── Non-root user ─────────────────────────────────────────────────────────────
RUN useradd -m appuser
USER appuser

EXPOSE 8000

CMD ["python", "scripts/serve.py", \
    "--config", "configs/full_finetune.yaml", \
    "--host", "0.0.0.0", \
    "--port", "8000"]
