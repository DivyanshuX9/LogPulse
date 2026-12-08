---
title: LogPulse API
emoji: 📈
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
short_description: Predictive incident intelligence API (4 log agents)
---

# LogPulse API

Backend for the LogPulse dashboard: four agents (Sentinel, Skeptic, Oracle, Advisor) over the Loghub BGL and
OpenStack sample datasets. Every JSON response is redacted (IPs, tokens, request ids).

- `GET /api/health`
- `GET /api/{dataset}/{artifact}?source=sample` (anomalies, trials, incidents, predictions, recommendations,
  health, evidence_graphs, replay, scorecard, ...)
- `POST /api/{dataset}/ask`, `POST /api/{dataset}/replay`, `POST /api/{dataset}/run`
- `GET /api/{dataset}/report?download=true`

LLM is off by default. To enable Gemini, add a Space secret `GEMINI_API_KEY` and a variable
`LOGPULSE_LLM_MODE=live`.
