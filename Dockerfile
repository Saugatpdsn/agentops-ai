FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/backend

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY backend ./backend

RUN python -m pip install --no-cache-dir .

EXPOSE 8000

HEALTHCHECK --interval=20s --timeout=5s --start-period=40s --retries=6 \
    CMD curl -fsS http://localhost:8000/health || exit 1

# Alembic is idempotent. In local mode without DATABASE_URL it is skipped by the
# entrypoint script; in Docker Compose PostgreSQL is always configured.
CMD ["sh", "-c", "if [ -n \"$DATABASE_URL\" ]; then alembic -c backend/alembic.ini upgrade head; fi && uvicorn app.main:app --host 0.0.0.0 --port 8000 --proxy-headers"]
