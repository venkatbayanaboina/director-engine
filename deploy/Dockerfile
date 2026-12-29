# Director Engine API + web UI — production image (FR-PLT-09). Build from the repository root:
#   docker build -f deploy/Dockerfile -t director-engine:dev .
# Multi-stage: (1) build the React frontend, (2) resolve Python deps with uv, (3) slim non-root runtime.
# GPU workers (Modal) and Blender are NOT in this image: video renders run on the configured executor.

# ---------- 1. frontend ----------
FROM node:22-bookworm-slim AS web
WORKDIR /src/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ---------- 2. python dependencies ----------
FROM python:3.12-slim-bookworm AS deps
COPY --from=ghcr.io/astral-sh/uv:0.5 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /src/backend
COPY backend/pyproject.toml backend/uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY backend/app ./app
RUN uv sync --frozen --no-dev

# ---------- 3. runtime ----------
FROM python:3.12-slim-bookworm AS runtime
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 tini \
 && rm -rf /var/lib/apt/lists/* \
 && groupadd --system --gid 10001 director \
 && useradd --system --uid 10001 --gid director --home-dir /app --shell /usr/sbin/nologin director
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    DE_WORKSPACE=/data/workspace \
    DE_WEB_DIST=/app/web \
    DE_LOG_JSON=true \
    DE_AUTH_ENABLED=true
WORKDIR /app/backend
COPY --from=deps /opt/venv /opt/venv
COPY --from=deps /src/backend/app ./app
COPY --from=web /src/frontend/dist /app/web
COPY licenses /app/licenses
RUN mkdir -p /data/workspace && chown -R director:director /data
USER 10001:10001
VOLUME ["/data"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=4).status == 200 else 1)"
ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips", "*", "--no-server-header"]
