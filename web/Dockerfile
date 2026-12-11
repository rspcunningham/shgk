FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

# The extension DuckDB reads Hugging Face with, so that starting up does not
# depend on downloading it.
RUN .venv/bin/python -c "import duckdb; duckdb.connect().execute('INSTALL httpfs')"

COPY app.py ./

CMD ["sh", "-c", "exec .venv/bin/uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"]
