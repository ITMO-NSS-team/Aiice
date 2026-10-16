FROM python:3.12.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:${PATH}"

WORKDIR /app

RUN pip install --no-cache-dir uv==0.7.13

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --group scripts --no-install-project --no-cache

COPY src ./src
COPY scripts ./scripts
COPY docker/run.sh ./docker/run.sh
RUN chmod 0755 docker/run.sh \
    && uv sync --locked --no-dev --group scripts --no-cache

ENTRYPOINT ["/app/docker/run.sh"]
