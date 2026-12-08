# Person 4 — Day 2 Plan: Advisor (Recommendations + NL Q&A), Shared Contracts, API, Report, Docker, Integration

**Branch:** `person4` · **You own:** `logpulse/agents/advisor/`, `logpulse/llm/`, `logpulse/graph/`, `logpulse/api/`, `tests/advisor/`, `tests/api/`, `Dockerfile`, `docker-compose.yml`, `.dockerignore`, `scripts/p4_*`, and (on `integration_branch` only) the shared files `contracts.py`, `config.py`, `io.py`, `requirements.txt`, `pyproject.toml`, `.env.example`.
**Changed from Day 1:** the **dashboard (`dashboard/`) and the CLI (`logpulse/cli.py`) move to Person 1**. You keep the API they read from.
**Milestones:** M3 (actionable and explainable recommendations), M4 (complete multi-agent workflow). **Stretch:** natural-language query, LangGraph Q&A graph, downloadable final report (`report.md`).

Read first: [architecture.md](architecture.md) §8.5 and §9, [implementation.md](implementation.md) §6. The **Day 2 shared contracts in Phase 1 below are the single source of truth** for all four Day 2 plans.

---

## Day 2 at a glance (all four people)

| Person | Day 2 build | Writes |
|---|---|---|
| **P1** (data → **web UI**) | Dashboard (`dashboard/`), API client, replay engine, evaluation scorecard, demo scenario, CLI commands, chaos test (stretch) | `demo_scenario.json`, `replay.json`, `scorecard.json` |
| **P2** (Sentinel → Oracle prediction) | Failure DNA mining + matching, time-to-failure model with conformal ranges, `predict_failures`, `component_health`, backtest | `failure_patterns.json`, `ttf_model.pkl`, `predictions.json`, `health.json`, `backtest_predictions.json` |
| **P3** (Skeptic → Oracle correlation) | Skeptic retry fix, incident grouping, correlation graph, root-cause ranking, evidence graph, `run_oracle` | `incidents.json`, `evidence_graphs.json` |
| **P4** (you) | Shared contracts (D0), `save_outputs`, API, recommendations, NL Q&A graph, report, Docker, integration | `recommendations.json`, `report.md` |

### Day 2 handoffs (same table in every plan)

| ID | From → To | What | When |
|---|---|---|---|
| **D0** | **P4 → all** | Day 2 contracts, config, state keys, stubs, `graph.run.save_outputs` pushed to `integration_branch` | **0:45** |
| **D1** | **P4 → P1** | API serves every Day 2 artifact (empty lists until files exist) + `/ask` stub | **1:45** |
| D2 | P1 → P2, P3 | `evaluate.py` + `demo_scenario.json` (demo incident id) | 2:15 |
| D3 | P2 → P3 | `patterns.py`, `failure_patterns.json`, `predict_failures` v0 (risk only) | 2:45 |
| D4 | P3 → P1, P4 | `oracle/agent.py` `run_oracle`, `incidents.json`, `evidence_graphs.json` | 4:15 |
| D5 | P2 → P1, P3, P4 | `predict_failures` v1 (TTF ranges), `component_health`, `predictions.json`, `health.json` | 5:15 |
| **D6** | **P4 → P1** | `recommendations.json`, `qa.answer_question` behind `POST /ask`, `report.md` | **5:30** |
| D7 | P2 → P1 | `backtest_predictions.json` | 6:30 |
| **D8** | **all → P4** | Final pushes; **you** merge `person1 → person2 → person3 → person4` into `integration_branch`, `pytest`, `docker compose up`, smoke test | **7:30** |
| D9 | all | Demo rehearsal twice | 8:30 |

**Never wait idle:** everything you build runs on the Day 1 outputs already in `outputs/sample/bgl/` and on stubs until D3/D4/D5 arrive.

---

## Phase 1 — Day 2 shared contracts on `integration_branch` → D0 (0:00–0:45)

**Goal:** everyone codes against the same new models from minute 45. Nobody else edits these files.

Steps:
1. `git fetch origin && git checkout person4 && git merge origin/integration_branch` (Day 1 integrated code).
2. On `integration_branch`, apply the additions below, run `pytest`, push, and post the commit hash. Everyone then runs `git merge origin/integration_branch` into their branch.

### 1a. `logpulse/config.py` (append)

```python
# Day 2
PREDICTION_HORIZON_MINUTES = {"bgl": 60, "openstack": 10}   # a prediction "hits" if an incident starts within this
RISK_THRESHOLDS = {"HIGH": 0.66, "MEDIUM": 0.33}           # risk_score -> RiskLevel
TTF_ALPHA = 0.1                                              # conformal miscoverage: 90% ranges
REPLAY_STEP = {"bgl": "5min", "openstack": "1min"}
API_URL = os.environ.get("LOGPULSE_API_URL", "http://127.0.0.1:8000")


def risk_level_for(score: float) -> "RiskLevel":
    from logpulse.contracts import RiskLevel
    if score >= RISK_THRESHOLDS["HIGH"]:
        return RiskLevel.HIGH
    return RiskLevel.MEDIUM if score >= RISK_THRESHOLDS["MEDIUM"] else RiskLevel.LOW
```

`.env.example`: add `LOGPULSE_API_URL=http://127.0.0.1:8000`.

### 1b. `logpulse/contracts.py` (append; existing models unchanged)

```python
class FailurePattern(BaseModel):
    """Produced by Oracle prediction (P2): an ordered precursor sequence ("Failure DNA")."""
    pattern_id: str                      # f"{dataset}:fp:{n:03d}"
    dataset: str
    steps: list[str]                     # template_ids in order, 2..5 steps
    step_labels: list[str]               # template text per step, <= 80 chars each
    support: int                         # train incidents preceded by the full pattern
    failure_rate: float = Field(ge=0, le=1)   # P(incident within lookback | full pattern seen)
    median_lead_minutes: float           # last step -> incident start
    components: list[str] = []
    examples: list[EvidenceRef] = []


class ComponentHealth(BaseModel):
    """Produced by P2 `prediction.component_health`: one tile on the dashboard."""
    dataset: str
    component: str
    as_of: datetime
    status: Literal["healthy", "watch", "at_risk", "critical"]
    risk_score: float = Field(ge=0, le=1)
    risk_level: RiskLevel
    anomalies: int = 0                   # anomalies in the last lookback window
    confirmed: int = 0
    dismissed: int = 0
    prediction_id: Optional[str] = None
    ttf_lower_minutes: Optional[float] = None
    ttf_upper_minutes: Optional[float] = None
    summary: str


class GraphNode(BaseModel):
    node_id: str                         # component name, anomaly_id, event_id or prediction_id
    kind: Literal["component", "anomaly", "event", "prediction"]
    label: str
    component: Optional[str] = None
    severity: Optional[str] = None
    is_root: bool = False


class GraphEdge(BaseModel):
    source: str
    target: str
    kind: Literal["correlates", "evidence", "precedes", "predicts", "observed_on"]
    weight: float = 1.0
    label: str = ""


class EvidenceGraph(BaseModel):
    """Produced by P3 `root_cause.build_evidence_graph`: incident -> components -> anomalies -> log lines."""
    incident_id: str
    dataset: str
    nodes: list[GraphNode]
    edges: list[GraphEdge]


class ReplayFrame(BaseModel):
    """Produced by P1 `replay.run_replay`: one step of the time-travel demo."""
    dataset: str
    incident_id: str
    as_of: datetime
    minutes_to_incident: float           # negative before the incident starts
    anomaly_ids: list[str] = []
    confirmed_ids: list[str] = []
    dismissed_ids: list[str] = []
    predictions: list[Prediction] = []
    top_component: Optional[str] = None
    top_risk: float = 0.0
    risk_level: RiskLevel = RiskLevel.LOW
    incident_started: bool = False
    headline: str                        # e.g. "T-15: R03 risk 72%, failure in 8-19 min"


class DemoScenario(BaseModel):
    """Produced by P1 `replay.select_demo_incident`."""
    dataset: str
    source: str
    incident_id: str                     # ground-truth incident id from incidents.parquet
    component: str
    incident_start: datetime
    replay_start: datetime
    replay_end: datetime
    reason: str


class Scorecard(BaseModel):
    """Produced by P1 `evaluate.build_scorecard`."""
    dataset: str
    source: str
    incidents_in_test: int
    predictions: int
    precision: float
    recall: float
    median_lead_minutes: Optional[float] = None
    warned_share: float                  # incidents with >= 1 correct prior prediction
    baseline_median_lead_minutes: Optional[float] = None
    baseline_warned_share: Optional[float] = None
    false_alarms_sentinel_only: int
    false_alarms_after_skeptic: int
    false_alarm_reduction: float         # 1 - after / sentinel_only
    real_alerts_dismissed: int
    interval_coverage: Optional[float] = None
    chaos_injected: int = 0
    chaos_caught: int = 0
    notes: list[str] = []
```

Add two keys to `PipelineState` (both optional, `total=False` already):

```python
    evidence_graphs: list[EvidenceGraph]   # written by run_oracle (P3)
    context: dict[str, Any]                # Q&A graph scratch space (P4)
```

### 1c. Output files (add to architecture §7 table)

| File (`outputs/{source}/{dataset}/…`) | Writer | Model |
|---|---|---|
| `failure_patterns.json` | P2 `patterns.save_patterns` | `list[FailurePattern]` |
| `ttf_model.pkl` | P2 `forecast.save_ttf_model` | `TTFModel` (pickle) |
| `predictions.json` | `graph.run.save_outputs` (from `run_oracle` → P2) | `list[Prediction]` |
| `backtest_predictions.json` | P2 `prediction.backtest` | `list[Prediction]` |
| `health.json` | `graph.run.save_outputs` (calls P2 `component_health`) | `list[ComponentHealth]` |
| `incidents.json` | `graph.run.save_outputs` (from `run_oracle`, P3) | `list[CorrelatedIncident]` |
| `evidence_graphs.json` | `graph.run.save_outputs` (from `run_oracle`, P3) | `list[EvidenceGraph]` |
| `recommendations.json` | `graph.run.save_outputs` (from `advisor_recommend`) | `list[Recommendation]` |
| `demo_scenario.json` | P1 `replay.select_demo_incident` | `DemoScenario` (`save_json(model.model_dump(mode="json"))`) |
| `replay.json` | P1 `replay.run_replay` | `list[ReplayFrame]` |
| `scorecard.json` | P1 `evaluate.build_scorecard` | `Scorecard` (single object) |
| `report.md` | P4 `advisor.report.write_report` | Markdown |

### 1d. Graph plumbing

- `graph/state.py` `initial_state(...)`: also set `evidence_graphs=[]`, `context={}`.
- `graph/stubs.py`: `stub_run_oracle` returns `{"incidents": [], "predictions": [], "evidence_graphs": []}`.
- `graph/nodes.py`: bind `advisor_recommend` with `_agent("advisor.agent", "advisor_recommend", stubs.stub_advisor_recommend)` and wrap it in `_as_agent("advisor", …)` exactly like the other nodes. `run_oracle` already binds automatically once P3 creates `logpulse/agents/oracle/agent.py`.
- `graph/run.py`: add **the single writer every UI uses**:

```python
def save_outputs(dataset: str, source: str, state: PipelineState, *, write_health: bool = True) -> list[Path]:
    """Write every artifact present in ``state`` (skip keys produced by stubs) and health.json.
    Health = P2's ``prediction.component_health(dataset, source, state["window_end"], state["anomalies"],
    state["trials"], state["predictions"])`` if importable, else skipped. Returns the paths written."""
```

`run_monitoring` calls `save_outputs`; P1's CLI and API `/run` call it too. Keys → files: `anomalies`, `trials`, `route_log`, `incidents`, `predictions`, `evidence_graphs`, `recommendations`, plus `health.json`.

Tests: `tests/test_contracts.py` round-trips every new model; `pytest` all green before pushing D0.

Done when: D0 commit hash posted; P1–P3 have merged it.

---

## Phase 2 — API for every Day 2 artifact → D1 (0:45–1:45)

**File:** `logpulse/api/server.py` (extend Day 1). P1's dashboard calls only these routes.

```python
ARTIFACTS: dict[str, tuple[str, type[BaseModel] | None]] = {
    "anomalies": ("anomalies.json", Anomaly), "early_warnings": ("early_warnings.json", EarlyWarning),
    "trials": ("trials.json", TrialResult), "incidents": ("incidents.json", CorrelatedIncident),
    "predictions": ("predictions.json", Prediction), "recommendations": ("recommendations.json", Recommendation),
    "route_log": ("route_log.json", RouteDecision), "health": ("health.json", ComponentHealth),
    "failure_patterns": ("failure_patterns.json", FailurePattern),
    "evidence_graphs": ("evidence_graphs.json", EvidenceGraph), "replay": ("replay.json", ReplayFrame),
    "backtest_predictions": ("backtest_predictions.json", Prediction),
}
SINGLE_ARTIFACTS = {"scorecard": ("scorecard.json", Scorecard), "demo_scenario": ("demo_scenario.json", DemoScenario),
                    "profile": ("profile.json", None)}
```

| Route | Input | Output |
|---|---|---|
| `GET /api/health` | | `{"status": "ok"}` |
| `GET /api/{dataset}/{artifact}?source=sample` | artifact ∈ `ARTIFACTS` | JSON list (`[]` if the file is missing) |
| `GET /api/{dataset}/{artifact}?source=` | artifact ∈ `SINGLE_ARTIFACTS` | JSON object, `404` if missing |
| `GET /api/{dataset}/summary?source=` | | `RunSummary` counts from the files on disk + `health_at_risk: int` |
| `GET /api/events?ids=bgl:1,bgl:2&source=` | event ids | `list[EvidenceRef]` (redacted, via `advisor.tools.get_events`) |
| `POST /api/{dataset}/run` | `RunRequest{source, start?, end?}` | `RunSummary`; runs the graph and `save_outputs` |
| `POST /api/{dataset}/ask` | `AskRequest{source, question}` | **`AdvisorAnswer`** (Phase 5; until then a deterministic answer built from `route_question`) |
| `POST /api/{dataset}/replay` | `ReplayRequest{source, incident_id: str \| None}` | `list[ReplayFrame]` via P1's `replay.run_replay` (import inside the handler; `501` if not merged yet) |
| `GET /api/{dataset}/report?source=&download=false` | | `text/markdown`; `download=true` adds `Content-Disposition: attachment; filename=logpulse_{dataset}_{source}_report.md` |

Keep the existing specific routes working (they are a subset). Add CORS (`CORSMiddleware`, allow `*`) so a browser UI can call the API.

Tests (`tests/api/test_server.py`, `fastapi.testclient`): every artifact returns `[]` on an empty `LOGPULSE_OUTPUT_DIR`; a saved `Prediction` round-trips; `/report?download=true` sets the header.

Done when: D1 posted; P1 sets `LOGPULSE_API_URL` and sees `[]` instead of errors.

---

## Phase 3 — Playbooks and deterministic recommendations (1:45–3:00)

**Files:** `logpulse/agents/advisor/playbooks.py`, `logpulse/agents/advisor/recommend.py`

```python
# playbooks.py
@dataclass(frozen=True)
class Playbook:
    key: str                      # e.g. "bgl.memory_hardware"
    dataset: str
    match_keywords: tuple[str, ...]   # matched (lowercase) against template text of evidence + root cause
    match_detectors: tuple[DetectorType, ...]
    title: str
    steps: tuple[str, ...]        # human actions, never shell commands
    expected_impact: str
    expected_recovery_minutes: float
    risk: RiskLevel

PLAYBOOKS: tuple[Playbook, ...]
GENERIC_PLAYBOOK: Playbook        # used when nothing matches
def match_playbooks(dataset: str, texts: list[str], detectors: list[DetectorType]) -> list[tuple[Playbook, float]]
```

Minimum playbook set (write the steps in plain operator language):

| Key | Matches | Title |
|---|---|---|
| `bgl.memory_hardware` | `ddr`, `ce sym`, `parity`, `corrected`, `CORRECTED_ERROR_TREND` | Drain and replace the node card showing rising correctable memory errors |
| `bgl.kernel_tlb_storage` | `tlb`, `data storage interrupt`, `machine check` | Isolate the failing compute nodes and re-run the job elsewhere |
| `bgl.io_daemon` | `ciod`, `control stream`, `message prefix` | Restart the I/O node daemon on the affected rack, check I/O node links |
| `bgl.control_system` | `idoproxy`, `mmcs`, `assert` | Escalate to the control-system on-call, capture MMCS logs |
| `openstack.spawn_slow` | `LATENCY_SPIKE`, `took`, `spawn`, `duration` | Check compute host load and image cache, move new builds off the host |
| `openstack.api_errors` | `status: 5`, `ERROR_BURST` on `nova-api` | Check nova-api workers and the database connection pool |
| `openstack.instance_lifecycle` | `instance`, `lifecycle`, `terminate`, `sync` | Inspect the failing VM's host, re-schedule the instance |

```python
# recommend.py
def recommend_actions(incident: CorrelatedIncident | None, prediction: Prediction | None,
                      dataset: str, anomalies: list[Anomaly] | None = None) -> list[Recommendation]
def recommend_for_state(state: PipelineState) -> list[Recommendation]
```

| Input | Output |
|---|---|
| one incident and/or the prediction for its root component | 1–3 `Recommendation`s, best first |

Rules:
- `recommendation_id = f"rec:{target_id}:{playbook.key}"`; `target_id` = `prediction.prediction_id` if there is a prediction, else `incident.incident_id`.
- `title`/`steps`/`expected_impact`/`expected_recovery_minutes` from the playbook, with the component filled in (`"… on R03"`).
- `rationale`: deterministic, cites evidence: `"R03 risk 72% (HIGH), failure expected in 8–19 min; root cause R03 (score 0.81). Evidence: [bgl:4295527] [bgl:4295526]"`.
- `risk` = prediction risk level (else playbook risk); `confidence` = `0.5 * playbook_match + 0.5 * (prediction.risk_score or root_cause.score)`.
- `evidence` = up to 5 `EvidenceRef`s from the root cause, then the prediction.
- Always pass through `safety.sanitize_recommendation` (blocks shell syntax/secrets; `confidence < 0.5` → `blocked=True`).
- `recommend_for_state`: for each incident (ranked by top root-cause score) take the prediction whose `incident_id` matches or whose component is the incident's top root cause; also every HIGH prediction without an incident. Max 5.

Tests (`tests/advisor/test_recommend.py`): toy incident with `ddr` template → `bgl.memory_hardware`; no steps contain backticks, `sudo`, `rm `; every recommendation has evidence; blocked when confidence is low.

---

## Phase 4 — LLM enrichment and the `advisor_recommend` node (3:00–3:45)

**Files:** `logpulse/agents/advisor/prompts.py`, `logpulse/agents/advisor/agent.py`

```python
# prompts.py
RECOMMEND_SYSTEM: str   # "Rewrite rationale/expected_impact for an operator. Use only the evidence given. Cite [event_id]."
QA_SYSTEM: str          # "Answer only from the context. Every sentence ends with [event_id] citations."
def evidence_packet(refs: list[EvidenceRef], limit: int = 8) -> str   # redacted bullet list
class RecommendationText(BaseModel): rationale: str; expected_impact: str

# agent.py
def enrich_with_llm(rec: Recommendation, incident: CorrelatedIncident | None, prediction: Prediction | None) -> Recommendation
def advisor_recommend(state: PipelineState) -> dict      # LangGraph node -> {"recommendations": [...]}
```

- `enrich_with_llm` calls `complete_json(prompt, RecommendationText, system=RECOMMEND_SYSTEM)`; validate the new rationale with `citations.validate_answer(text, known_ids)`; keep the deterministic text if the LLM is off, fails, or drops all citations. Never let the LLM change `steps`, `risk` or `blocked`.
- At most 5 LLM calls per run. Runs under `llm_agent("advisor")` (the node wrapper does this), so `GEMINI_API_KEY_ADVISOR` applies.

Done when: `python -m logpulse.graph.run --dataset bgl --source sample` writes a non-empty `recommendations.json` once `run_oracle` exists (with the stub: `[]`, no crash).

---

## Phase 5 — Natural-language Q&A graph (3:45–5:00)

**File:** `logpulse/agents/advisor/qa.py`; graph in `logpulse/graph/builder.py`

```python
def plan_question(state: PipelineState) -> dict      # node "advisor_plan": route_question -> context["agents"], context["reason"], route_log entry
def gather_context(state: PipelineState) -> dict     # node "advisor_gather": calls tools for the chosen agents -> context["facts"], context["known_ids"]
def compose_answer(state: PipelineState) -> dict     # node "advisor_answer": LLM or template answer -> {"answer": AdvisorAnswer}
def answer_question(question: str, dataset: str, source: str) -> AdvisorAnswer   # invokes build_qa_graph()
```

```
START → advisor_plan → advisor_gather → advisor_answer → END        (build_qa_graph, nodes wrapped in llm_agent("advisor"))
```

`gather_context` uses `advisor.tools` (add `get_health`, `get_recommendations`, `get_failure_patterns`, `get_scorecard`). Component names in the question (`R03`, `nova-compute`) filter every tool result. Facts are compact lines, each ending in `[event_id]` citations.

`compose_answer`:
- LLM on: `complete_text(prompt, system=QA_SYSTEM)` with the facts only (never raw logs), then `citations.validate_answer(text, known_ids)` → `(answer, cited_ids, removed)`.
- LLM off / failed: deterministic template — "Risk", "Why" (top confirmed anomalies + root cause), "What next" (top recommendation steps), each sentence cited.
- `AdvisorAnswer.recommendations` = recommendations whose component is mentioned (max 2).

Must handle the demo questions: *"Why is R03 at risk and what should I do?"*, *"Which alerts were false alarms?"*, *"What will fail next?"*, *"What caused the nova-compute incident?"*

Wire `POST /api/{dataset}/ask` to `answer_question`. Tests (`tests/advisor/test_qa.py`): with `LOGPULSE_LLM_MODE=off` every answer sentence has a known citation; unknown citations are removed and counted.

---

## Phase 6 — Final report (`report.md`) → D6 (5:00–5:30)

**File:** `logpulse/agents/advisor/report.py`

```python
def build_report(dataset: str, source: str, *, top: int = 10) -> str
def write_report(dataset: str, source: str) -> Path        # outputs/{source}/{dataset}/report.md
```

Reads only output files (works with any subset present). Sections, in order:
1. **Summary**: window, counts, route taken, LLM mode, generated-at timestamp.
2. **Service health**: table from `health.json` (status, risk, TTF range).
3. **Predicted incidents**: per prediction: risk, `ttf_lower–ttf_upper` min, matched Failure DNA `steps_matched/len(steps)`, explanation, cited lines.
4. **Root cause**: per incident: components, top 3 root causes with score and explanation, correlation edges.
5. **Recommended actions**: title, steps, expected impact, recovery time, confidence, approval required, blocked reason.
6. **Detected anomalies**: top `top` with Skeptic verdict; false alarms removed.
7. **Early-warning signals**.
8. **Scorecard** (if `scorecard.json` exists).
9. **Agent workflow**: route log.
10. **Evidence appendix**: every cited `event_id` with time, component, level, redacted snippet.

CLI hook for P1: `python -m logpulse.agents.advisor.report --dataset bgl --source sample`. API: `GET /report` (Phase 2) calls `build_report`.

Done when: D6 posted (`recommendations.json`, `/ask` answering, `report.md`).

---

## Phase 7 — Docker (5:30–6:45)

**Files:** `Dockerfile`, `docker-compose.yml`, `.dockerignore`

```yaml
services:
  api:
    build: .
    command: uvicorn logpulse.api.server:app --host 0.0.0.0 --port 8000
    ports: ["8000:8000"]
    env_file: [.env]
    volumes: ["./data:/app/data", "./outputs:/app/outputs"]
  dashboard:
    build: .
    command: streamlit run dashboard/app.py --server.address 0.0.0.0 --server.port 8501
    ports: ["8501:8501"]
    environment: {LOGPULSE_API_URL: "http://api:8000"}
    env_file: [.env]
    volumes: ["./data:/app/data", "./outputs:/app/outputs"]
    depends_on: [api]
```

`Dockerfile`: `python:3.11-slim`, `pip install -r requirements.txt`, `COPY logpulse dashboard pyproject.toml ./`, `pip install -e .`. `.dockerignore`: `data/`, `outputs/`, `.env`, `.venv/`, `*.zip`. `.env` is optional: if missing, document `LOGPULSE_LLM_MODE=off` in the README run steps.

Done when: `docker compose up --build` serves the dashboard on http://localhost:8501 and the API on http://localhost:8000/api/health with the sample data mounted.

---

## Phase 8 — Integration, smoke test, pitch → D8 (6:45–9:00)

1. **7:30 merge** into `integration_branch` in order `person1 → person2 → person3 → person4`. Expected conflicts: none in code (folder ownership); `requirements.txt` only if someone asked you for a dependency (you add it, not them).
2. `pytest` all green.
3. Smoke test, both datasets:
   ```powershell
   python -m logpulse.graph.run --dataset bgl --source sample
   python -m logpulse.graph.run --dataset openstack --source sample
   python -m logpulse.agents.advisor.report --dataset bgl --source sample
   ```
   Every file in the Phase 1c table exists (replay/scorecard after P1 runs them). `LOGPULSE_LLM_MODE=off` and `live` both work.
4. `docker compose up --build`; walk the dashboard pages; ask the 4 demo questions.
5. Record LLM answers for the demo: run the demo questions once with `live`, then switch to `LOGPULSE_LLM_MODE=recorded` so the demo never depends on Wi-Fi.
6. Pitch script with P1 (who drives the dashboard): replay → verdict card → risk rising → root cause + recommendation → T-0 "predicted N minutes early" → live question → scorecard → download report.

---

## Day 2 definition of done (Person 4)

- [ ] D0 contracts merged by everyone; `save_outputs` is the only writer of graph artifacts
- [ ] API serves every artifact, `/ask` returns a cited `AdvisorAnswer`, `/report` downloads `report.md`
- [ ] `recommendations.json` grounded in incidents/predictions, sanitized, each with evidence
- [ ] Q&A graph (plan → gather → answer) runs with LLM `off`, `live`, `recorded`
- [ ] `docker compose up` runs API + dashboard
- [ ] `integration_branch` merged, tests green, smoke test passes on both datasets
