# LogPulse API for a Hugging Face Docker Space (built by scripts/build_hf_space.py).
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    LOGPULSE_LLM_MODE=off LOGPULSE_REDACT_API=1 LOGPULSE_READONLY=1 \
    LOGPULSE_DATA_DIR=/app/data LOGPULSE_OUTPUT_DIR=/app/outputs

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Spaces run the container as uid 1000
RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml ./
COPY logpulse/ ./logpulse/
RUN python -m pip install --no-cache-dir --no-deps -e .

# Processed sample data and the agents' saved results (outputs stays writable for /run, /ask, /replay)
COPY --chown=user data/ ./data/
COPY --chown=user outputs/ ./outputs/

USER user
EXPOSE 7860
CMD ["python", "-m", "uvicorn", "logpulse.api.server:app", "--host", "0.0.0.0", "--port", "7860"]
