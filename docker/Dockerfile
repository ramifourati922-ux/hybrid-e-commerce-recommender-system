# syntax=docker/dockerfile:1
# One slim CPU image, two targets: `api` (default) and `app`.
# The model bundle is mounted at run time, never baked in.
FROM python:3.11-slim AS base
COPY --from=ghcr.io/astral-sh/uv:0.9.13 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_HTTP_TIMEOUT=300 PATH="/srv/.venv/bin:$PATH" RECSYS_ROOT=/srv
# LightGBM needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /srv
COPY pyproject.toml uv.lock ./

# Shared by both images: downloaded and stored once
FROM base AS deps
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-install-project --no-default-groups

FROM deps AS app
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-install-project --no-default-groups --group app
ENV OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
COPY src ./src
COPY app ./app
COPY reports ./reports
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-default-groups --group app && useradd -m runner && mkdir -p artifacts && chown runner artifacts
USER runner
EXPOSE 8501
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.headless=true"]

FROM deps AS api
# More threads than this fight each other on small matrix products: p95 was about twice as high
ENV OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-default-groups && useradd -m runner && mkdir -p artifacts && chown runner artifacts
USER runner
EXPOSE 8000
HEALTHCHECK --start-period=180s CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "recsys.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
