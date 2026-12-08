# Render Docker image for the LogPulse FastAPI backend.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    LOGPULSE_LLM_MODE=off LOGPULSE_REDACT_API=1 LOGPULSE_READONLY=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY deploy/hf-space/requirements.txt ./requirements.txt
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml logpulse_sample_H1.zip ./
COPY logpulse/ ./logpulse/
COPY scripts/prepare_render.py ./scripts/prepare_render.py
RUN python -m pip install --no-cache-dir --no-deps -e . \
    && python scripts/prepare_render.py

EXPOSE 8000
CMD ["sh", "-c", "python -m uvicorn logpulse.api.server:app --host 0.0.0.0 --port ${PORT:-8000}"]
