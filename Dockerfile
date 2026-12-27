FROM ghcr.io/astral-sh/uv:python3.12-trixie-slim

RUN useradd --system app
WORKDIR /app
ENV PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_NO_DEV=1

COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked
COPY idsearch ./idsearch

ENV PATH="/app/.venv/bin:$PATH"
ENTRYPOINT []
USER app
EXPOSE 8000
CMD ["uvicorn", "idsearch.api:app", "--host", "0.0.0.0"]
