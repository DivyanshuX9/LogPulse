FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 LOGPULSE_LLM_MODE=off
WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Optional offline install, for networks where the Docker VM cannot reach PyPI reliably:
#   pip download the Linux wheels on the host, serve them (python -m http.server 8765), then
#   docker compose build --build-arg PIP_NO_INDEX=1 --build-arg PIP_FIND_LINKS=http://host.docker.internal:8765/ \
#                        --build-arg PIP_TRUSTED_HOST=host.docker.internal
# Unset by default, so a normal build uses PyPI.
ARG PIP_NO_INDEX
ARG PIP_FIND_LINKS
ARG PIP_TRUSTED_HOST

COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml ./
COPY logpulse/ ./logpulse/
COPY dashboard/ ./dashboard/
RUN python -m pip install --no-cache-dir --no-deps -e .

EXPOSE 8000 8501
CMD ["python", "-m", "uvicorn", "logpulse.api.server:app", "--host", "0.0.0.0", "--port", "8000"]
