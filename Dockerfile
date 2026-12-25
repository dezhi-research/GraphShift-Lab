# syntax=docker/dockerfile:1
# GraphShift-Lab CPU-only container image.
# Installs the pinned CPU PyTorch wheel first, runs as a non-root user, and
# serves Streamlit on PORT (default 8501).
FROM python:3.11-slim-bookworm

LABEL org.opencontainers.image.title="GraphShift-Lab" \
      org.opencontainers.image.description="An interactive, bilingual laboratory for graph distribution shift, GNN adaptation, and temporal link prediction" \
      org.opencontainers.image.source="https://github.com/dezhi-research/GraphShift-Lab" \
      org.opencontainers.image.url="https://github.com/dezhi-research/GraphShift-Lab" \
      org.opencontainers.image.licenses="MIT"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    PORT=8501

WORKDIR /app

# Install a CPU-only PyTorch wheel first; requirements.txt then resolves the
# remaining pinned dependencies without pulling a large CUDA runtime.
RUN python -m pip install --upgrade pip "setuptools>=77" wheel \
    && python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.7.1"

COPY requirements.txt ./
RUN python -m pip install -r requirements.txt

# Copy only the runtime application surface (see .dockerignore).
COPY pyproject.toml README.md LICENSE ./
COPY app.py ./
COPY graphshift ./graphshift
COPY pages ./pages
COPY assets ./assets
COPY configs ./configs
COPY .streamlit ./.streamlit
COPY scripts/docker_healthcheck.py ./scripts/docker_healthcheck.py
RUN python -m pip install --no-deps --no-build-isolation -e .

# Writable cache/results locations for offline synthetic or optional Planetoid data.
RUN mkdir -p data/raw data/cache experiments/results \
    && useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python scripts/docker_healthcheck.py

CMD ["sh", "-c", "streamlit run app.py --server.address 0.0.0.0 --server.port ${PORT:-8501} --server.headless true --server.fileWatcherType none --browser.gatherUsageStats false"]
