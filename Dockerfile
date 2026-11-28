FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock README.md models.yaml ./
COPY src/ src/
COPY prompts/ prompts/
COPY demos/ demos/

RUN uv sync --frozen --no-dev

EXPOSE 8000

CMD ["sh", "-c", "uv run uvicorn forgeai.server:app --host 0.0.0.0 --port ${PORT:-8000}"]
