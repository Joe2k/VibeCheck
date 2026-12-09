# VibeCheck web app: one container, CPU only. Build from the repo root with data/processed and data/eval filled in.
# data/ must be a real folder, not a symlink (builders don't follow links out of the build context).
# fly deploy   (or any Docker host; listens on $PORT, default 8080)
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app/src HF_HOME=/app/hf HF_HUB_DISABLE_TELEMETRY=1 PORT=8080
WORKDIR /app
COPY --from=ghcr.io/astral-sh/uv:0.11.6 /uv /usr/local/bin/uv

# Locked deps, minus the CUDA wheels: torch comes from the CPU index instead (~2 GB smaller).
COPY pyproject.toml uv.lock ./
RUN uv export --frozen --no-dev --no-emit-project --no-hashes \
      | grep -vE '^(nvidia-|cuda-|triton|torch==)' > /tmp/req.txt \
 && uv pip install --system --no-cache --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 \
 && uv pip install --system --no-cache -r /tmp/req.txt

# The two models search runs at query time, baked in so startup needs no network.
COPY src/vibecheck/config.py /tmp/cfg/src/vibecheck/config.py
RUN python -c "import sys; sys.path.insert(0, '/tmp/cfg/src/vibecheck'); from config import MODELS; \
from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer(MODELS['encoder']); CrossEncoder(MODELS['reranker'])"
ENV HF_HUB_OFFLINE=1

# Index files (~950 MB) and the eval results for the scores panel.
COPY data/processed/ ./data/processed/
COPY data/eval/ ./data/eval/
# The Explore map is built once ahead of time (t-SNE needs ~2 GB extra): fail the build if it's missing.
RUN ls data/processed/web_cache/places_*.json

COPY src ./src
COPY web ./web
EXPOSE 8080
CMD ["sh", "-c", "exec uvicorn vibecheck.app.api:create_app --factory --host 0.0.0.0 --port ${PORT}"]
