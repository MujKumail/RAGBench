# RAGBench API: FastAPI + PyTorch (CPU) + FAISS.
# Patch version pinned to the image the stack was verified with.
FROM python:3.13.18-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # Hugging Face models are downloaded here on first use (a named volume keeps them).
    HF_HOME=/models

WORKDIR /app/backend

# CPU-only PyTorch first, from PyTorch's own index: the default PyPI wheel for Linux bundles
# several GB of CUDA libraries that a CPU container never uses. "2.16.0+cpu" satisfies the
# "torch==2.16.0" pin in requirements.txt, so pip keeps it.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0+cpu

COPY requirements.txt .
RUN pip install -r requirements.txt

# Run as an unprivileged user. Paths match the project layout, so the default settings
# (PROJECT_ROOT/data/documents and PROJECT_ROOT/vector_store) need no overrides.
RUN useradd --create-home --uid 1000 ragbench \
    && mkdir -p /models /app/data/documents /app/vector_store \
    && chown -R ragbench:ragbench /models /app

COPY --chown=ragbench:ragbench alembic.ini pyproject.toml docker-entrypoint.sh ./
COPY --chown=ragbench:ragbench alembic ./alembic
COPY --chown=ragbench:ragbench app ./app
RUN chmod +x docker-entrypoint.sh

USER ragbench
EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --retries=5 \
    CMD python -c "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4).status == 200 else 1)"

ENTRYPOINT ["./docker-entrypoint.sh"]
