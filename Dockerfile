# syntax=docker/dockerfile:1.7
# ---------------------------------------------------------------------------
# llmmllab-api — FastAPI inference service (no CUDA, no llama.cpp)
# ---------------------------------------------------------------------------
FROM python:3.12-slim

# Pull the uv binary from the official image (pinned)
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /uvx /usr/local/bin/

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH="/app" \
    SHARED_VENV="/opt/venv/shared" \
    UV_PROJECT_ENVIRONMENT="/opt/venv/shared" \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_NO_CACHE=1 \
    DEBIAN_FRONTEND=noninteractive \
    HF_HOME=/root/.cache/huggingface \
    PORT=9999 \
    IMAGE_DIR="/root/images" \
    IMAGE_GENERATION_ENABLED="true" \
    MAX_IMAGE_SIZE="2048" \
    IMAGE_RETENTION_HOURS="24"

# Runtime-only apt deps. The browser's own OS libraries are installed in their
# own layer further down, after the venv exists.
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Create the shared venv
RUN uv venv --python 3.12 ${SHARED_VENV}

# Copy dep manifests first (cached layer)
COPY pyproject.toml uv.lock .python-version ./

# Install dependencies
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

# Install Playwright Chromium browser (headless_shell for WebReader).
#
# The browser needs a long tail of shared libraries that python:3.12-slim does
# not ship (libnss3, libnspr4, libatk, libgbm, libasound, the X11 set, ...).
# Without them the browser binary downloads cleanly and then dies on first
# launch, which surfaces at runtime as a generic "Playwright rendering failed"
# from tools/static/web_reader_tool.py rather than as a build error.
#
# The libraries are listed explicitly rather than via `playwright install
# --with-deps`. --with-deps is unusable here: Playwright 1.52 hardcodes its
# dependency list for ubuntu20.04 (see the driver's nativeDeps.js) and asks for
# `ttf-unifont` and `ttf-ubuntu-font-family`, neither of which has an
# installation candidate on Debian trixie, so the build fails outright. Only
# the two font packages are Ubuntu-specific; every library in the list resolves
# on trixie, so we take the libraries and pick our own fonts.
#
# Fonts matter here: without them Chromium renders CJK and other non-Latin text
# as tofu boxes, which would silently corrupt read_web_content output for
# non-English pages.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libnss3 libnspr4 libdbus-1-3 \
    libatk1.0-0t64 libatk-bridge2.0-0t64 libatspi2.0-0t64 \
    libcups2t64 libexpat1 \
    libxkbcommon0 libgbm1 libasound2t64 \
    libx11-6 libx11-xcb1 libxcb1 libxcomposite1 libxdamage1 \
    libxext6 libxfixes3 libxrandr2 libxshmfence1 libdrm2 libegl1 \
    libpango-1.0-0 libcairo2 libfontconfig1 libfreetype6 \
    fonts-liberation fonts-freefont-ttf fonts-unifont \
    fonts-noto-color-emoji fonts-ipafont-gothic fonts-wqy-zenhei \
    && rm -rf /var/lib/apt/lists/*

RUN ${SHARED_VENV}/bin/playwright install chromium

# Copy application source
COPY . .

# Trim venv weight
RUN find ${SHARED_VENV} -type d -name "__pycache__" -prune -exec rm -rf {} + \
    && find ${SHARED_VENV} -type d \( -name "tests" -o -name "test" \) -prune -exec rm -rf {} + \
    && find ${SHARED_VENV} \( -name "*.pyc" -o -name "*.pyo" \) -delete \
    && rm -rf /tmp/* /var/tmp/*

EXPOSE 9999

CMD ["uv", "run", "python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "9999", "--timeout-graceful-shutdown", "30"]
