# Deploying LogPulse

Two pieces, one website:

| Piece | Host | What it serves |
|---|---|---|
| API (FastAPI + agents + sample data + saved results) | **Hugging Face Space** (Docker, free, 16 GB RAM) | `https://<hf-user>-<space>.hf.space/api/...` |
| Dashboard (React build) | **Vercel** (free) | `https://<project>.vercel.app` |

The dashboard calls the Space directly (`VITE_API_URL`); the API allows any origin and redacts every JSON
response (IPs, tokens, request ids), so it is safe to be public.

## 1. API on Hugging Face (about 10 minutes, first build ~5 minutes)

1. Create a free account at https://huggingface.co (or sign in).
2. Create a **write** access token: avatar → Settings → Access Tokens → New token → type *Write*.
3. Log in from this repo (paste the token when asked; it is stored by the Hugging Face CLI, never in the repo):
   ```powershell
   .venv\Scripts\pip install huggingface_hub
   .venv\Scripts\hf auth login
   ```
4. Make sure `outputs/sample/` is current (run the pipeline: `analyze`, `replay`, `scorecard`, `report`). If the
   Space will use recorded Gemini answers, record them now, after the outputs are final, and check them:
   ```powershell
   .venv\Scripts\python scripts\p4_check_recorded.py --record     # needs GEMINI_API_KEY in .env
   ```
   Then build and upload the Space (replace `YOUR_HF_USER`):
   ```powershell
   .venv\Scripts\python scripts\build_hf_space.py --upload YOUR_HF_USER/logpulse-api
   ```
   This creates the Space if needed and uploads `build/hf-space/` (code, sample data, results, recorded answers in
   `outputs/llm_cache`; no `.env`). The Space is read-only (`LOGPULSE_READONLY=1`): `POST /run` and `POST /replay`
   return 403, so nobody can overwrite the frozen results.
5. Open `https://huggingface.co/spaces/YOUR_HF_USER/logpulse-api`, wait for **Running**, then check
   `https://YOUR_HF_USER-logpulse-api.hf.space/api/health` returns `{"status": "ok"}`.
6. Optional, Gemini answers: Space → Settings → *Variables and secrets*: variable `LOGPULSE_LLM_MODE=recorded`
   (recommended: no key needed, no quota, same answers every time). `live` also needs the secret `GEMINI_API_KEY`
   and lets any visitor spend that key's quota. Without either the API uses deterministic text. Recorded answers
   only replay for the exact same outputs, question text and `GEMINI_MODEL`; anything else falls back to
   deterministic text, and `answer_source` in the `/ask` response says which one you got.

Free Spaces sleep after ~48 h without visits; the first request wakes them (about a minute). Open the site a few
minutes before demoing.

## 2. Dashboard on Vercel (about 5 minutes)

1. Sign in at https://vercel.com with GitHub and allow access to `Harshio1/LogPulse`.
2. *Add New → Project* → import `Harshio1/LogPulse`.
3. **Root Directory:** `web` (framework Vite is detected; `web/vercel.json` sets build and SPA routing).
4. **Environment Variables:**
   - `VITE_API_URL` = `https://YOUR_HF_USER-logpulse-api.hf.space`
   - `VITE_DEFAULT_MODE` = `live`
5. Deploy. Vercel builds the **production branch** (default `main`). Until `integration_branch` is merged into
   `main`, set Settings → Git → Production Branch to `integration_branch`.

Every push to that branch redeploys the dashboard automatically. Changing `VITE_*` variables needs a redeploy.

## Updating

- New results or API code → re-run step 1.4 (the Space rebuilds).
- Dashboard code → push to the production branch.

## Local equivalents

- `python -m logpulse.cli dashboard` (API :8000 + dev dashboard :5173)
- `docker compose up` (API :8000 + nginx dashboard :8080)
