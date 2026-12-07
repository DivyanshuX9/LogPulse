# Person 4 — Day 1 Plan: Advisor (Supervisor/Router), LLM, LangGraph, API, Dashboard

**Branch:** `person4` (+ the scaffold commit on `main`) · **You own:** repo root config files, `logpulse/config.py`, `logpulse/contracts.py`, `logpulse/io.py` (on `main` only), `logpulse/llm/`, `logpulse/graph/`, `logpulse/agents/advisor/`, `logpulse/api/`, `dashboard/`, `tests/advisor/`, `scripts/p4_*`
**Milestone:** Day 1 M2 (multi-agent workflow running: Sentinel → Skeptic → Advisor router) plus the dashboard for the Day 1 checkpoint
**Your agent:** **Advisor**, the supervisor. It decides what runs next (router), answers natural-language questions with citations, and (Day 2) writes recommendations. You are also the **integration owner**: shared contracts, merges, smoke tests.

Read first: [architecture.md](architecture.md) (all of it; you maintain it) and [implementation.md](implementation.md) §3, §5.

---

## Your contracts at a glance

| You consume | From | When |
|---|---|---|
| `store.*`, `profile.json` | P1 | H1 (~2:00), H3 (~4:00), profile ~5:30 |
| `run_sentinel`, `anomalies.json`, `early_warnings.json` | P2 | H4 (~5:00), H6 (~6:30) |
| `run_skeptic`, `trials.json` | P3 | H5 (~6:30) |

| You produce | For | When |
|---|---|---|
| **H0** scaffold on `main` | everyone | 0:30 |
| **H2** `logpulse/llm/client.py` (`get_llm_client`, `complete_json`, `complete_text`) + `redact.py` | P2, P3 | 2:30 |
| Graph, router, API, dashboard | demo | through the day |
| **H7** `integration` branch merged + smoke test | everyone | 8:00–9:00 |

---

## Phase 1 — Scaffold on `main` → H0 (0:00–0:30)

Commit directly to `main` (the only commit anyone makes to `main` today):

```
pyproject.toml            # package "logpulse", python >=3.11, pytest config (testpaths=["tests"])
requirements.txt
.gitignore                # data/, outputs/, .env, __pycache__/, .venv/, *.pkl, .ipynb_checkpoints/
.env.example              # architecture.md §11
README.md                 # 10 lines: what it is, setup, links to the docs
logpulse/__init__.py      # empty
logpulse/config.py        # verbatim from architecture.md §5
logpulse/contracts.py     # verbatim from architecture.md §6.2
logpulse/io.py            # verbatim from architecture.md §7
logpulse/{data,agents,agents/sentinel,agents/skeptic,agents/oracle,agents/advisor,llm,graph,api}/__init__.py   # empty
dashboard/.gitkeep, scripts/.gitkeep, notebooks/.gitkeep
tests/{data,sentinel,skeptic,oracle,advisor}/__init__.py                                              # empty
tests/test_contracts.py   # imports contracts, builds one instance of every model
```

`requirements.txt`:

```
pandas>=2.2
pyarrow>=15
numpy>=1.26
scipy>=1.12
scikit-learn>=1.4
statsmodels>=0.14
networkx>=3.2
drain3>=0.9.11
lightgbm>=4.3
pydantic>=2.6
httpx>=0.27
python-dotenv>=1.0
langgraph>=1.0
fastapi>=0.115
uvicorn>=0.30
streamlit>=1.38
plotly>=5.22
pytest>=8.0
```

Check: `pip install -r requirements.txt && pytest` passes on a clean venv. Push `main`, then `git checkout -b person4`. Post in chat: *"H0 done. Everyone: `git pull` on main, then `git checkout -b personN`."*

**From now on, a change to a shared file = commit on `main` + tell everyone to `git merge main`.** Keep a list in `docs/contract-changes.md` (on `main`).

---

## Phase 2 — Gemini client ported from RecoverIT → H2 (0:30–1:45)

Source to port (RecoverIT, branch `remediation-integration`): `reasoning/provider/clients.py` (`GeminiClient`), `reasoning/provider/llm_provider.py` (`LLMClient`, `LLMResponse`), `reasoning/provider/recorded_provider.py` (replay idea). Keep a credit line in each docstring.

**`logpulse/llm/gemini.py`**

```python
@dataclass(frozen=True)
class LLMResponse:
    content: str
    input_tokens: int = 0
    output_tokens: int = 0

class LLMClient(Protocol):
    def complete(self, prompt: str, system_instruction: str | None = None,
                 json_mode: bool = False, temperature: float = 0.0) -> LLMResponse: ...

class GeminiClient:
    def __init__(self, api_key: str | None = None, model: str = GEMINI_MODEL, timeout: float = 60.0): ...
    def complete(...) -> LLMResponse
        # POST https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent
        # body: contents, systemInstruction, generationConfig{temperature, responseMimeType}
        # use httpx.Client (sync), NOT async: LangGraph nodes and Streamlit are sync
        # retry 2x with backoff on 429/5xx
```

**`logpulse/llm/recorded.py`**: `RecordedLLMClient(cache_dir)`. `complete()` returns the cached response for the prompt hash, or raises `KeyError` (caught by `client.py`, which then returns `None`).

**`logpulse/llm/client.py`**: the only module other people import:

```python
def get_llm_client() -> LLMClient | None
    # LLM_MODE "live" + GEMINI_API_KEY → GeminiClient; "recorded" → RecordedLLMClient; "off"/no key → None
def prompt_hash(system: str | None, prompt: str, model: str) -> str       # sha256
def complete_text(prompt: str, system: str | None = None) -> str | None
def complete_json(prompt: str, schema: type[BaseModel], system: str | None = None) -> BaseModel | None
    # appends the JSON schema (schema.model_json_schema()) to the system text, json_mode=True,
    # parses with schema.model_validate_json; one repair retry; returns None on any failure
    # live mode writes every successful response to LLM_CACHE_DIR/{hash}.json (so recorded mode can replay the demo)
```

Tests (`tests/advisor/test_llm_client.py`): with `LOGPULSE_LLM_MODE=off` both functions return `None`; recorded mode replays a fixture; schema validation failure → `None`.

**H2:** push, post usage example:

```python
from logpulse.llm.client import complete_json
class Out(BaseModel): rationale: str
out = complete_json("...", Out, system="...")   # None if LLM unavailable: always handle it
```

---

## Phase 3 — Redaction (1:45–2:30)

**`logpulse/llm/redact.py`**, ported from RecoverIT `evidence/security/redaction.py` (patterns only) plus log-specific ones:

```python
def redact_text(text: str) -> str
    # IPv4 → <IP>, UUID → <UUID>, req-… → <REQ>, 32-hex tenant/user ids → <ID>,
    # bearer/JWT/AWS keys/password=… → <SECRET>, long hex addresses kept (useful for BGL)
def redact_evidence(refs: list[EvidenceRef]) -> list[EvidenceRef]
```

Rule: every prompt that contains log text goes through `redact_text`. Test on real OpenStack lines (IPs and tenant ids disappear, message stays readable).

---

## Phase 4 — LangGraph state, stubs, monitoring graph (2:30–4:00)

**`logpulse/graph/state.py`**: re-export `PipelineState` from contracts; `def initial_state(dataset, source, start, end, mode="monitor", question=None) -> PipelineState` (sets `retry_count=0`, `lookback_minutes=LOOKBACK_MINUTES[dataset]`, empty lists).

**`logpulse/graph/stubs.py`**: same signatures as the real nodes; they read existing outputs so the graph runs before integration:

```python
def stub_run_sentinel(state) -> dict    # load_models(output_path(..., "anomalies.json"), Anomaly) filtered to window
def stub_run_skeptic(state) -> dict     # trials.json → split into confirmed / needs_evidence
def stub_run_oracle(state) -> dict      # {"incidents": [], "predictions": []}
def stub_advisor_recommend(state) -> dict   # {"recommendations": []}
```

**`logpulse/graph/nodes.py`**: `try: from real module import X / except ImportError: from stubs import stub_X as X` for `run_sentinel`, `run_skeptic`, `run_oracle`; your own `advisor_route` (Phase 5) and `advisor_recommend` (Day 2; stub today).

**`logpulse/graph/builder.py`** (pattern from RecoverIT `investigation/graph/builder.py`):

```python
def build_monitoring_graph() -> CompiledStateGraph
    # nodes: sentinel, skeptic, advisor_route, oracle, advisor_recommend
    # START→sentinel→skeptic→advisor_route
    # advisor_route --route_after_skeptic--> {"sentinel": sentinel, "oracle": oracle, "end": END}
    # oracle→advisor_recommend→END
def build_qa_graph() -> CompiledStateGraph       # Day 2; today a 1-node placeholder
```

**`logpulse/graph/run.py`**:

```python
def run_monitoring(dataset: str, source: str, start: datetime | None = None, end: datetime | None = None) -> PipelineState
    # default window: the test period from split.json (or last 24h of it for speed)
    # writes route_log.json + anything nodes produced via io.save_models
def main() -> None   # python -m logpulse.graph.run --dataset bgl --source sample
```

Check with stubs and a hand-made `anomalies.json`: the graph runs end to end and `route_log.json` shows the path taken.

---

## Phase 5 — Advisor router (4:00–5:00)

**`logpulse/agents/advisor/router.py`**

```python
def decide_after_skeptic(state: PipelineState) -> dict
    # node "advisor_route". Rules (architecture §9.1):
    #   needs_evidence and retry_count < MAX_EVIDENCE_RETRIES → "sentinel", retry_count + 1
    #   elif confirmed → "oracle"
    #   else → "end"
    # returns {"route_log": [RouteDecision(at_node="advisor_route", next_node=..., reason=...)],
    #          "retry_count": ...}
    # reason examples: "2 alerts need more evidence → asking Sentinel to widen the window by 60 min"
    #                  "3 alerts confirmed by Skeptic → sending to Oracle for correlation and prediction"
def route_after_skeptic(state: PipelineState) -> Literal["oracle", "sentinel", "end"]
    # return state["route_log"][-1].next_node

class QuestionRoute(BaseModel):
    agents: list[AgentName]
    reason: str

def route_question(question: str) -> QuestionRoute
    # Gemini via complete_json; fallback keyword rules:
    #   why/root/cause/source → ORACLE; predict/when/risk/fail/next → ORACLE;
    #   spike/anomal/error/unusual → SENTINEL; real/false/noise/normal → SKEPTIC; default → all three
```

Tests: each routing branch with hand-built states; `route_question` with LLM off uses keywords.

---

## Phase 6 — Advisor tools, citations, safety (ported) (5:00–6:15)

**`logpulse/agents/advisor/tools.py`**: thin, read-only, return Pydantic objects or small dicts (these become the Q&A graph's tools on Day 2):

```python
def get_anomalies(dataset, source, component=None, start=None, end=None) -> list[Anomaly]
def get_trials(dataset, source, verdict: Verdict | None = None) -> list[TrialResult]
def get_early_warnings(dataset, source) -> list[EarlyWarning]
def get_incidents(dataset, source) -> list[CorrelatedIncident]       # empty until Day 2
def get_predictions(dataset, source) -> list[Prediction]              # empty until Day 2
def get_events(event_ids: list[str], source) -> list[EvidenceRef]     # via store.get_events_by_ids + to_evidence
def get_component_metrics(dataset, source, component, start, end) -> list[dict]
```

**`logpulse/agents/advisor/citations.py`**: port of RecoverIT `citation_validator.py` rules:

```python
CITATION_RE = r"\[((?:bgl|openstack):[^\]]+)\]"
def extract_citations(text: str) -> list[str]
def validate_answer(answer_text: str, known_event_ids: set[str]) -> tuple[str, list[str], int]
    # drops sentences that make a factual claim with no valid citation;
    # returns (clean_text, valid_cited_ids, removed_count)
```

**`logpulse/agents/advisor/safety.py`**: port of RecoverIT `remediation/policies.py`:

```python
COMMAND_SYNTAX_PATTERNS = [...]   # kubectl, docker, systemctl, rm -rf, curl|sh, sudo, DROP TABLE, …
SECRET_PATTERNS = [...]
def sanitize_recommendation(rec: Recommendation, min_confidence: float = 0.5) -> Recommendation
    # shell commands or secrets in steps → blocked=True + blocked_reason
    # confidence < min_confidence or no evidence → blocked=True, "escalate to on-call" step
```

Tests for both on crafted inputs.

---

## Phase 7 — FastAPI (6:15–7:00)

**`logpulse/api/server.py`**

```python
app = FastAPI(title="LogPulse")
GET  /api/health
GET  /api/{dataset}/profile?source=full                 -> profile.json
GET  /api/{dataset}/anomalies?source=&component=        -> list[Anomaly]
GET  /api/{dataset}/early_warnings?source=              -> list[EarlyWarning]
GET  /api/{dataset}/trials?source=&verdict=             -> list[TrialResult]
GET  /api/{dataset}/incidents | /predictions | /recommendations | /route_log
POST /api/{dataset}/run      {source, start?, end?}     -> runs run_monitoring, returns summary counts
POST /api/{dataset}/ask      {source, question}         -> AdvisorAnswer (Day 2; today returns route_question result)
```

Run: `uvicorn logpulse.api.server:app --reload --port 8000`.

---

## Phase 8 — Day 1 dashboard and integration → H7 (7:00–9:00)

**`dashboard/app.py`** (Streamlit; reads output files through `logpulse.io`, so it works even if the API is down):

| Tab | Shows | Source |
|---|---|---|
| **Overview** | dataset selector, events/day chart, levels, top components, top templates, incident counts | `profile.json` |
| **Anomalies** | table (severity, component, detector, summary), click → evidence lines | `anomalies.json` |
| **On Trial** | verdict cards: verdict badge, score bar, prosecution vs defense columns, rationale, evidence | `trials.json` |
| **Early Warnings** | signal, support, precision, median lead time, examples | `early_warnings.json` |
| **Agent Flow** | the route log as a step list (Sentinel → Skeptic → Advisor → …) with reasons | `route_log.json` |

Keep it clean: one accent colour per verdict (green dismissed, amber needs-evidence, red confirmed).

**Integration (H7, 8:00–9:00):**

```powershell
git checkout -b integration main
git merge origin/person1
git merge origin/person2
git merge origin/person3
git merge origin/person4
pytest
python -m logpulse.graph.run --dataset bgl --source sample
python -m logpulse.graph.run --dataset openstack --source sample
streamlit run dashboard/app.py
```

Conflicts should not happen if folder ownership was respected. If one does, fix it on `integration` and tell the owner. Then rehearse the checkpoint story with the team (implementation.md §5).

---

## Day 1 definition of done

- [ ] H0 scaffold on `main`; everyone branched from it
- [ ] Gemini client + recorded mode + `off` mode; redaction applied to every prompt
- [ ] Monitoring graph runs with real Sentinel + Skeptic nodes; route log shows a retry when applicable
- [ ] Router, tools, citations, safety modules with tests
- [ ] FastAPI serving all Day 1 outputs
- [ ] Dashboard with 5 tabs for the checkpoint
- [ ] `integration` branch merged, smoke tests pass for both datasets

## Looking ahead to Day 2 (`person4_plan_day2.md`)

`qa.answer_question` + Q&A graph (plan → gather via tools → cited answer), `recommend.recommend_actions` (grounded in incidents/predictions, sanitized), replay dashboard (weather-style risk tiles, timeline slider, correlation graph, chat), Docker (`docker compose up`), final integration and pitch.
