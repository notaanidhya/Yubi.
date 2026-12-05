# Production multi-stage container for Yubi PS2: Illiquid Bond Valuation & Mondrian CQR
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# libgomp1 is required by LightGBM's OpenMP runtime on Debian slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install pinned dependencies first for optimal Docker layer caching
COPY pyproject.toml ./
RUN pip install --upgrade pip && \
    pip install \
      "fastapi==0.136.1" \
      "httpx==0.28.1" \
      "lightgbm==4.6.0" \
      "numba==0.67.0" \
      "numpy==2.2.4" \
      "orjson==3.11.9" \
      "pandas==2.3.3" \
      "pyarrow==24.0.0" \
      "pydantic==2.13.4" \
      "rich==15.0.0" \
      "scikit-learn==1.8.0" \
      "scipy==1.17.0" \
      "uvicorn==0.51.0" \
      "pytest==9.1.1" \
      "hypothesis==6.170.28"

COPY src/ ./src/
COPY tests/ ./tests/
COPY Makefile ./

RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

# Default one-command execution: runs full pipeline + benchmarks (< 30s)
CMD ["python", "-m", "src.pipeline.run", "--benchmark"]
