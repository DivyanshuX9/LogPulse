# Person 3 — Day 2 Plan: Oracle Correlation (Incidents, Correlation Graph, Root Cause, Evidence Graph, `run_oracle`)

**Branch:** `person3` · **You own:** `logpulse/agents/skeptic/` (Day 1, keep), `logpulse/agents/oracle/correlation.py`, `logpulse/agents/oracle/root_cause.py`, `logpulse/agents/oracle/timeline.py`, `logpulse/agents/oracle/agent.py`, `tests/skeptic/`, `tests/oracle/test_correlation.py`, `tests/oracle/test_root_cause.py`, `tests/oracle/test_oracle_agent.py`, `scripts/p3_*`, `notebooks/p3_*`
**Same role as Day 1:** you judged single alerts; now you connect confirmed alerts into **incidents**, find **which component started it** and how the failure spread, and run the Oracle node that also calls Person 2's predictions.
**Milestone:** M3 (correlation agent). **Stretch:** root-cause analysis with an evidence graph.

Read first: [architecture.md](architecture.md) §8.4 and §9.1, [person4_plan_day2.md](person4_plan_day2.md) **Phase 1 (Day 2 shared contracts)**.

---

## Your contracts at a glance

| You produce | Path (`outputs/{source}/{dataset}/…`) | Schema |
|---|---|---|
| Correlated incidents (with edges, ranked root causes, timeline) | `incidents.json` (written by `graph.run.save_outputs` from your node) | `list[CorrelatedIncident]` |
| Evidence graphs | `evidence_graphs.json` (same) | `list[EvidenceGraph]` (new, D0) |
| Oracle LangGraph node | `logpulse/agents/oracle/agent.py` `run_oracle` | returns `{"incidents", "predictions", "evidence_graphs"}` |

| You call | Owner | Available |
|---|---|---|
| `prediction.predict_failures(dataset, source, as_of, confirmed, incidents=None) -> list[Prediction]` | P2 | D3 (2:45); import with a fallback until then |
| `store.load_events / load_metrics` | P1 | now |
| `timeline.build_timeline`, `correlation.trace_requests` | you (Day 1) | now |

### Day 2 handoffs (same table in every plan)

| ID | From → To | What | When |
|---|---|---|---|
| D0 | P4 → all | Day 2 contracts, config, state keys, stubs, `graph.run.save_outputs` on `integration_branch` | 0:45 |
| D1 | P4 → P1 | API serves every Day 2 artifact | 1:45 |
| D2 | P1 → P2, P3 | `evaluate.py` + `demo_scenario.json` | 2:15 |
| D3 | P2 → P3 | `patterns.py`, `failure_patterns.json`, `predict_failures` v0 | 2:45 |
| **D4** | **P3 → P1, P4** | `run_oracle`, `incidents.json`, `evidence_graphs.json` | **4:15** |
| D5 | P2 → P1, P3, P4 | `predict_failures` v1, `component_health`, `predictions.json`, `health.json` | 5:15 |
| D6 | P4 → P1 | `recommendations.json`, `/ask`, `report.md` | 5:30 |
| D7 | P2 → P1 | `backtest_predictions.json` | 6:30 |
| D8 | all → P4 | Final pushes, merge into `integration_branch` | 7:30 |
| D9 | all | Demo rehearsal | 8:30 |

Rules: no leaky columns (`is_alert`, `alert_type`, `alert_count`); every `RootCause` and incident timeline cites real `event_id`s; works with `LOGPULSE_LLM_MODE=off`.

---

## Phase 1 — Setup and the Skeptic retry fix (0:00–0:45)

1. `git fetch origin && git checkout person3 && git merge origin/integration_branch`. After D0: merge again.
2. **Fix found during Day 1 integration:** on the retry pass, `run_skeptic` re-tries only the previous `NEEDS_MORE_EVIDENCE` anomalies. Anomalies that are **new** in the widened Sentinel scan never get a trial (full BGL: 261 anomalies found, 234 tried). In `skeptic/agent.py` retry path, add:

```python
new_ids = {a.anomaly_id for a in anomalies} - set(prior_by_id) - prev_needs_ids
target_anomalies += [anom_by_id[aid] for aid in sorted(new_ids)]
```

   New anomalies get a normal trial: apply `_dismiss_after_retry` only to ids in `prev_needs_ids` (a new anomaly that comes back `NEEDS_MORE_EVIDENCE` keeps that verdict).
3. Test (`tests/skeptic/test_agent.py`): retry state with one previous `NEEDS_MORE_EVIDENCE` and one brand-new anomaly → both have a `TrialResult`; `len(trials) == len(set(anomaly ids))`.

Done when: `python -m logpulse analyze --dataset bgl --source sample --no-llm` shows the same number of anomalies and trials. Push (P1's scorecard counts false alarms from these trials).

---

## Phase 2 — Group confirmed anomalies into incidents (0:45–1:30)

**File:** `logpulse/agents/oracle/correlation.py`

```python
def group_into_incidents(confirmed: list[Anomaly], gap_minutes: int | None = None,
                         dataset: str | None = None) -> list[CorrelatedIncident]
```

| Input | Output |
|---|---|
| CONFIRMED anomalies (any components) | `CorrelatedIncident`s with `incident_id`, `start`, `end`, `components`, `anomaly_ids`; `edges`, `root_causes`, `timeline` still empty |

Rules:
- Default `gap_minutes` = `INCIDENT_GAP[dataset]` in minutes (`bgl` 10, `openstack` 5). Sort by `window_start`; start a new group when the next anomaly begins more than `gap_minutes` after the group's current `end`. **Cross-component on purpose**: failures that spread across racks or services stay in one incident.
- `start` = min `window_start`, `end` = max `window_end`, `components` ordered by first appearance.
- `incident_id = f"inc:{dataset}:{start:%Y%m%dT%H%M}:{n}"` with `n` = 0, 1, … for incidents starting in the same minute.
- Split a group if it exceeds 6 hours (avoid one giant incident on noisy days).

Tests (`tests/oracle/test_correlation.py`): two anomalies 3 min apart on R01 and R02 → one incident with both components; 30 min apart → two incidents; ids are unique and deterministic.

---

## Phase 3 — Correlation graph (1:30–2:30)

**File:** `correlation.py` (extend)

```python
CORR_METRICS = {"bgl": "error_count", "openstack": "event_count"}

def build_correlation_graph(metrics: pd.DataFrame, components: list[str], max_lag_minutes: int,
                            metric: str | None = None, min_strength: float = 0.3) -> nx.DiGraph
def graph_to_edges(graph: nx.DiGraph) -> list[CorrelationEdge]
def incident_edges(incident: CorrelatedIncident, dataset: str, source: str) -> tuple[nx.DiGraph, list[CorrelationEdge]]
```

| Function | Input | Output |
|---|---|---|
| `build_correlation_graph` | `df[metrics]` for the incident window ± `max_lag_minutes`, components | `nx.DiGraph`: edge `a → b` when `a`'s series leads `b`'s; attrs `lag_seconds`, `strength` (abs Pearson r at the best lag, 0..1), `method="lagged_xcorr"` |
| `incident_edges` | one incident | (graph, edges) using the best available method |

Method choice in `incident_edges`:
1. **OpenStack:** `trace_requests(events, instance_ids, id_column="instance_id")` (your Day 1 function) for instance ids in the incident's events → `request_trace` edges (`nova-api → nova-compute` etc.).
2. **BGL** (≥ 2 components): `build_correlation_graph` with lags 0..`max_lag_minutes` in window steps (`LOOKBACK_MINUTES[dataset]`, cap 30 for BGL); keep the best positive lag per pair; drop edges below `min_strength`.
3. Fallback (series too short, < 4 windows): `co_occurrence` edges from earlier-first to later-first component, `strength` = share of windows where both are anomalous, `lag_seconds` = first-seen difference.

Tests: synthetic metrics where `R01` leads `R02` by 2 windows → edge `R01 → R02`, `lag_seconds == 600`, strength > 0.8; unrelated series → no edge.

---

## Phase 4 — Root-cause ranking (2:30–3:15)

**File:** `logpulse/agents/oracle/root_cause.py`

```python
ROOT_WEIGHTS = {"earliest": 0.4, "pagerank": 0.35, "severity": 0.25}

def rank_root_causes(incident: CorrelatedIncident, graph: nx.DiGraph, events: pd.DataFrame,
                     anomalies: list[Anomaly], top_k: int = 3) -> list[RootCause]
```

| Input | Output |
|---|---|
| incident + its graph + events in the incident window + its anomalies | `RootCause`s, best first, `score` in 0..1 |

Score per component (explain every term in the `explanation`):
- `earliest` = 1 for the component whose first anomaly comes first, decaying linearly to 0 for the last.
- `pagerank` = PageRank on the **reversed** graph (a component that many others depend on ranks high), normalized to 0..1; 0 if no edges.
- `severity` = max anomaly severity on that component (`CRITICAL` 1, `HIGH` 0.7, `MEDIUM` 0.4).
- `template_id` = the template with the most ERROR/FATAL lines on that component in the incident window.
- `explanation`, e.g. `"R03 shows the first anomaly (02:50, 10 min before R06), leads R06 and R20 in error counts (lag 5 min, r=0.82), and has CRITICAL FATAL bursts (template bgl_T199)."`
- `evidence` = first 5 ERROR/FATAL lines of that component in the window (`store.to_evidence`), else its anomaly evidence.

Tests (`tests/oracle/test_root_cause.py`): the component that is first and leads the others ranks #1; scores sorted descending; every root cause has evidence.

---

## Phase 5 — `run_oracle` node with predictions → D4 (3:15–4:15)

**File:** `logpulse/agents/oracle/agent.py`

```python
def oracle_correlate(dataset: str, source: str, confirmed: list[Anomaly],
                     all_anomalies: list[Anomaly] | None = None) -> list[CorrelatedIncident]
def oracle_analyze(dataset: str, source: str, confirmed: list[Anomaly], as_of: datetime,
                   all_anomalies: list[Anomaly] | None = None
                   ) -> tuple[list[CorrelatedIncident], list[Prediction], list[EvidenceGraph]]
def run_oracle(state: PipelineState) -> dict    # {"incidents": [...], "predictions": [...], "evidence_graphs": [...]}
def main() -> None                               # CLI: python -m logpulse.agents.oracle.agent --dataset bgl --source sample
```

`oracle_analyze` steps:
1. `incidents = group_into_incidents(confirmed, dataset=dataset)`.
2. Per incident: `graph, edges = incident_edges(...)`; `root_causes = rank_root_causes(...)`.
3. `predictions = predict_failures(dataset, source, as_of, confirmed, incidents)` (P2). Import it like the graph does for agents, so you are never blocked:

```python
try:
    from logpulse.agents.oracle.prediction import predict_failures
except ImportError:            # before D3 is merged
    def predict_failures(*args, **kwargs): return []
```

4. Per incident: `timeline = build_timeline(incident_anomalies, events, predictions_for_its_components, max_log_items=20)`.
5. `evidence_graphs = [build_evidence_graph(...)]` (Phase 6; return `[]` until then).
6. Return all three, incidents sorted by top root-cause score.

`run_oracle(state)`: `as_of = state["window_end"]`, `confirmed = state["confirmed"]`, `all_anomalies = state["anomalies"]`. Never raise: on error return empty lists plus `{"errors": [f"oracle: {exc}"]}`.

Creating this file switches the graph from `stub_run_oracle` to your node automatically (`graph/nodes.py`). Check: `python -m logpulse.graph.run --dataset bgl --source sample` writes `incidents.json` (via P4's `save_outputs`). Push, post **D4**.

---

## Phase 6 — Evidence graph for root-cause analysis (stretch) (4:15–5:00)

**File:** `root_cause.py` (extend)

```python
def build_evidence_graph(incident: CorrelatedIncident, anomalies: list[Anomaly],
                         predictions: list[Prediction] | None = None,
                         max_events_per_anomaly: int = 3) -> EvidenceGraph
```

Nodes and edges (P1 draws exactly this with plotly):

| Node `kind` | `node_id` | label |
|---|---|---|
| `component` | component name; `is_root=True` for the top root cause | `"R03 (root, 0.81)"` |
| `anomaly` | `anomaly_id` | `"error spike 155 vs 0"`; `severity` set |
| `event` | `event_id` | `"FATAL bgl_T199 02:50:41"` |
| `prediction` | `prediction_id` | `"risk 72%, 8–19 min"` |

| Edge `kind` | from → to |
|---|---|
| `correlates` | component → component (from incident `edges`, `weight=strength`, label `"lag 5 min"`) |
| `observed_on` | anomaly → component |
| `evidence` | event → anomaly |
| `predicts` | prediction → component |
| `precedes` | earlier anomaly → later anomaly on a different component, within the incident (max 10) |

Keep it small: top 10 anomalies by score, ≤ 3 events each. Test: every edge endpoint is a node; exactly one `is_root` node.

---

## Phase 7 — LLM explanation and the OpenStack scenario (5:00–6:00)

```python
class RootCauseText(BaseModel): explanation: str
def explain_root_cause_with_llm(incident: CorrelatedIncident, root: RootCause) -> RootCause
```

- `complete_json(prompt, RootCauseText, system=...)` with only the evidence packet (redacted snippets, edges, anomaly summaries). Keep the deterministic explanation if the LLM is off/fails. Only the top root cause of the top 3 incidents (≤ 3 calls per run). The node wrapper already runs you under `llm_agent("oracle")`, so `GEMINI_API_KEY_ORACLE` applies.
- **OpenStack scenario** (the cross-service story): run `python -m logpulse.agents.oracle.agent --dataset openstack --source full`; confirm one incident shows `nova-api → nova-compute` request-trace edges with the failed instance ids from `incidents.parquet`, and the root cause is the service with the earliest abnormal event. Write the one-sentence story for the pitch in `notebooks/p3_openstack_trace.ipynb`.
- Recompute on P2's D5 (`predict_failures` v1) so incident timelines include predictions.

---

## Phase 8 — Tune on the demo incident, tests, final push → D8 (6:00–7:30)

- Read `demo_scenario.json` (P1, D2). Run the graph on its replay window; check the incident containing it has the right component as root #1 and a readable explanation. Tune only `ROOT_WEIGHTS`, `min_strength`, `gap_minutes`.
- `tests/oracle/test_oracle_agent.py`: `run_oracle` on a toy state returns the three keys; outputs load with `load_models(path, CorrelatedIncident)` / `EvidenceGraph`; empty `confirmed` → empty lists, no error.
- `pytest tests/skeptic tests/oracle` → push → post the hash for D8.

---

## Day 2 definition of done (Person 3)

- [ ] Skeptic tries every anomaly after the retry (anomalies == trials)
- [ ] `incidents.json`: grouped incidents with correlation edges, ranked root causes (with evidence) and timelines
- [ ] `evidence_graphs.json` drawable by the dashboard
- [ ] `run_oracle` returns incidents + P2's predictions + evidence graphs; never crashes the graph
- [ ] OpenStack cross-service root-cause story verified
- [ ] Works with the LLM off; LLM rewrites at most 3 explanations
