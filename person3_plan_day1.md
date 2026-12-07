# Person 3 — Day 1 Plan: Skeptic Agent

**Branch:** `person3` · **You own:** `logpulse/agents/skeptic/`, `tests/skeptic/`, `scripts/p3_*`, `notebooks/p3_*`; also `logpulse/agents/oracle/timeline.py`, `correlation.py`, `root_cause.py`, `agent.py` and `tests/oracle/test_p3_*.py`
**Milestone:** Day 1 M2 (detect unusual patterns, identify early warning signals **with evidence**), plus the false-alarm filter that makes us different
**Your agent:** **Skeptic**. Every anomaly from the Sentinel goes "on trial". You argue both sides (prosecution: it's real; defense: it's normal) with 5 checks and return a verdict: `CONFIRMED`, `DISMISSED` or `NEEDS_MORE_EVIDENCE`. Day 2 you build the correlation and root-cause half of the Oracle.

Read first: [architecture.md](architecture.md) §1 design rules, §6 contracts, §8.3, §9.1, §10 and [implementation.md](implementation.md) §4.

---

## Your contracts at a glance

| You consume | From | When |
|---|---|---|
| `list[Anomaly]` (`anomalies.json`, `sentinel_scan`) | P2 | H4 (~5:00); before that use your own toy anomalies |
| `load_metrics`, `load_templates`, `load_incidents`, `load_split`, `load_events`, `to_evidence` | P1 store | sample H1 (~2:00), full H3 (~4:00) |
| `complete_json`, `complete_text` (Gemini) | P4 `logpulse.llm.client` | H2 (~2:30) |

| You produce | Path | Consumer |
|---|---|---|
| `list[TrialResult]` | `outputs/{source}/{dataset}/trials.json` | P4 router, dashboard |
| `run_skeptic(state) -> dict` → `{"trials", "confirmed", "needs_evidence"}` | `logpulse/agents/skeptic/agent.py` | P4 graph (node `skeptic`) |
| `benign_templates.json` | `outputs/{source}/{dataset}/` | your `check_known_benign`, P4 dashboard |

| Handoff | To | When |
|---|---|---|
| **H5** `trials.json` (both datasets, full + sample) + agent code pushed | P4 | ~6:30 |
| **H7** final push | P4 | ~8:00 |

**Rules:** never read `is_alert`/`alert_type`/`alert_count` from events or metrics. Ground-truth `incidents` may be used **only from the train period** (`start_ts < split.train_end`) in `check_historical_precedent` and the benign list. Using test-period incidents would be cheating, and a judge will ask.

---

## Phase 1 — Setup, toy anomalies, port the scoring idea (0:00–0:45)

1. After H0: `git checkout main && git pull && git checkout -b person3`, install requirements.
2. **File:** `tests/skeptic/fixtures.py`

```python
def make_toy_metrics(days: int = 7) -> pd.DataFrame                 # METRIC_COLUMNS, 2 racks, daily rhythm
def make_toy_anomalies() -> list[Anomaly]                           # 1 real spike, 1 daily-recurring spike, 1 one-window blip
def make_toy_incidents() -> pd.DataFrame                            # INCIDENT_COLUMNS, train period only
```

3. Read RecoverIT `reasoning/ranking/ranking_engine.py` and `default_weights.json` (support weights vs contradiction penalty). You port the *idea* (weighted, explainable scoring), not the code.

---

## Phase 2 — Seasonality and persistence checks (0:45–1:45)

**File:** `logpulse/agents/skeptic/checks.py`

```python
def check_seasonality(anomaly: Anomaly, metrics: pd.DataFrame) -> CheckResult
def check_persistence(anomaly: Anomaly, metrics: pd.DataFrame, window_count: int = 3) -> CheckResult
```

| Check | Question it answers | `points_to_real=True` when |
|---|---|---|
| `seasonality` | "Does this happen every day at this hour?" | the same metric on the same component at the same hour-of-day on previous days (BGL: up to 14 days; OpenStack: the whole train period) was below the observed value in ≥ 80% of days |
| `persistence` | "Is it a trend or a one-window blip?" | the metric stays above the baseline for ≥ 2 of the next/previous `window_count` windows |

Fill `detail` with a sentence that reads well on a verdict card: `"Similar error spikes at 02:00 on 11 of the last 14 days → looks like a scheduled job"`. Put the numeric evidence in `value`.

Default weights (`weights.json`, Phase 5): seasonality 0.20, persistence 0.20.

---

## Phase 3 — Historical precedent and corroboration (1:45–3:00)

```python
def check_historical_precedent(anomaly: Anomaly, metrics: pd.DataFrame,
                               incidents_train: pd.DataFrame, lookback_minutes: int) -> CheckResult
def check_corroboration(anomaly: Anomaly, all_anomalies: list[Anomaly], window_minutes: int = 15) -> CheckResult
```

| Check | Question | `points_to_real=True` when |
|---|---|---|
| `historical_precedent` | "When we saw something like this before, did anything break?" | In the train period, find past windows on any component where the same metric had a z-score ≥ the anomaly's score × 0.7 (for `NEW_TEMPLATE`/`SEQUENCE_SURPRISE`: the same template id). If ≥ 30% of those were followed by an incident within `lookback_minutes`, it points to real. `value` = that fraction. If there were no past occurrences, `points_to_real=True` with a lower weight note ("never seen before"). |
| `corroboration` | "Does any other signal agree?" | another anomaly with a different detector on the same component, or the same detector on another component, within ±`window_minutes` |

`historical_precedent` is the strongest check (weight 0.30). It is what lets us say *"this exact spike happened 40 times last month and never caused an incident"*.

After **H1**, run the checks on sample data to catch schema mismatches.

---

## Phase 4 — Known-benign list (3:00–3:45)

```python
def build_benign_templates(events_train: pd.DataFrame, templates: pd.DataFrame,
                           incidents_train: pd.DataFrame, lookback_minutes: int) -> list[str]
def check_known_benign(anomaly: Anomaly, benign_templates: set[str]) -> CheckResult
```

A template is benign if it is frequent (top 20% by count), its `dominant_level` is INFO or WARNING, and it appears before incidents no more often than its base rate. Typical candidates: BGL `… double-hummer alignment exceptions`, OpenStack `Unknown base file: …`. Save the list to `benign_templates.json` with each template's text so it can be reviewed by eye.

`check_known_benign` → `points_to_real=False` if all of the anomaly's `template_ids` are benign (weight 0.15); otherwise `True`.

---

## Phase 5 — Scoring and the trial → first verdicts (3:45–4:45)

**Files:** `logpulse/agents/skeptic/scoring.py`, `logpulse/agents/skeptic/weights.json`, `logpulse/agents/skeptic/trial.py`

```json
{
  "weights": {"seasonality": 0.20, "historical_precedent": 0.30, "persistence": 0.20,
              "corroboration": 0.15, "known_benign": 0.15},
  "thresholds": {"confirmed": 0.60, "dismissed": 0.35},
  "severity_bonus": {"CRITICAL": 0.10, "HIGH": 0.05, "MEDIUM": 0.0, "LOW": 0.0}
}
```

```python
# scoring.py
def load_weights(path: Path | None = None) -> dict
def score_checks(checks: list[CheckResult], severity: Severity, weights: dict | None = None
                 ) -> tuple[float, Verdict, float]
    # real_score = Σ w·[points_to_real] / Σ w  + severity_bonus  (clip 0..1)
    # verdict: >= confirmed → CONFIRMED; <= dismissed → DISMISSED; else NEEDS_MORE_EVIDENCE
    # confidence = distance from the nearest threshold, scaled to 0..1

# trial.py
@dataclass
class TrialContext:
    metrics: pd.DataFrame
    templates: pd.DataFrame
    incidents_train: pd.DataFrame
    all_anomalies: list[Anomaly]
    benign_templates: set[str]
    lookback_minutes: int

def build_trial_context(dataset: str, source: str, anomalies: list[Anomaly]) -> TrialContext
def put_on_trial(anomaly: Anomaly, ctx: TrialContext) -> TrialResult
    # runs the 5 checks; prosecution = details of checks with points_to_real=True,
    # defense = details of the others; rationale = deterministic 1–2 sentence summary;
    # evidence = anomaly.evidence (pass through)
```

Rationale template: `"CONFIRMED (0.74): not a daily pattern, persisted 3 windows, and similar spikes preceded incidents 45% of the time. Defense: no other signal corroborates."`

Test on toy anomalies: the daily-recurring spike → `DISMISSED`; the real spike → `CONFIRMED`; the one-window blip with mixed checks → `NEEDS_MORE_EVIDENCE`.

---

## Phase 6 — Agent node, CLI, real data → H5 (4:45–6:00)

**File:** `logpulse/agents/skeptic/agent.py`

```python
def skeptic_review(anomalies: list[Anomaly], dataset: str, source: str,
                   use_llm: bool = True) -> list[TrialResult]
def split_by_verdict(anomalies: list[Anomaly], trials: list[TrialResult]
                     ) -> tuple[list[Anomaly], list[Anomaly], list[Anomaly]]   # confirmed, needs_evidence, dismissed
def run_skeptic(state: PipelineState) -> dict
    # returns {"trials": [...], "confirmed": [...], "needs_evidence": [...]}
    # on retry (state["retry_count"] > 0) only re-try anomalies previously NEEDS_MORE_EVIDENCE;
    # if still undecided after retry, treat as DISMISSED with defense "insufficient evidence after widening"
def main() -> None
    # CLI: python -m logpulse.agents.skeptic.agent --dataset bgl --source full
    # reads anomalies.json, writes trials.json, prints verdict counts
```

When **H4** arrives: run on both datasets (sample + full). Report verdict counts. Sanity check (reporting only, may use test-period ground truth): what share of DISMISSED anomalies had **no** incident in the next lookback? That number goes on the Day 1 checkpoint: *"The Skeptic dismissed X% of alerts, and Y% of those were indeed false alarms."*

**H5:** push `person3`, upload `trials.json` files, post the verdict counts.

---

## Phase 7 — LLM explanation (6:00–6:45)

**File:** `logpulse/agents/skeptic/trial.py` (add)

```python
class LLMVerdictText(BaseModel):
    rationale: str            # ≤ 2 sentences, plain English, cites event ids in [brackets]
    prosecution: list[str]    # ≤ 3 bullets
    defense: list[str]        # ≤ 3 bullets

def explain_with_llm(result: TrialResult, anomaly: Anomaly) -> TrialResult
```

- Prompt gets **only**: anomaly summary, check details/values, verdict, up to 5 `EvidenceRef` (already truncated; pass snippets through `logpulse.llm.redact.redact_text`). Never raw logs.
- Use `complete_json(prompt, LLMVerdictText, system=...)` from P4 (H2). If it returns `None` (LLM off, error, rate limit) → return `result` unchanged.
- The LLM **never changes the verdict or score**, only the wording. Set `llm_used=True` when applied.
- Only call it for `CONFIRMED` and `NEEDS_MORE_EVIDENCE` and the top 20 by severity, to save Gemini quota.

---

## Phase 8 — Day 2 groundwork: timeline and OpenStack request tracing (6:45–8:00)

**Files:** `logpulse/agents/oracle/timeline.py`, `logpulse/agents/oracle/correlation.py` (first function only)

```python
def build_timeline(anomalies: list[Anomaly], events: pd.DataFrame | None = None,
                   predictions: list[Prediction] | None = None, max_log_items: int = 20) -> list[TimelineEvent]

def trace_requests(events: pd.DataFrame, ids: list[str], id_column: str = "request_id") -> list[CorrelationEdge]
    # for each id: ordered services that logged it → edges service_i → service_{i+1},
    # lag_seconds = time between first appearances, strength = share of ids showing that hop,
    # method = "request_trace"; works with id_column="instance_id" too
```

Use P1's Phase 1 link-check result. In `notebooks/p3_openstack_trace.ipynb`, run `trace_requests` on 5 labelled instances in the full OpenStack data and sketch the service graph. **If linking does not work**, say so in team chat today; Day 2 root cause then uses lagged correlation between BGL racks instead.

Tests: `tests/oracle/test_p3_timeline.py`, `tests/oracle/test_p3_trace.py` on toy data.

**H7:** push by 8:00.

---

## Day 1 definition of done

- [ ] 5 checks + scoring + `weights.json`, all explainable in one sentence each
- [ ] `trials.json` for both datasets; verdict counts posted
- [ ] `run_skeptic` works as a LangGraph node, including the retry path
- [ ] LLM explanation works and falls back cleanly with `LOGPULSE_LLM_MODE=off`
- [ ] "False alarms removed" number for the checkpoint
- [ ] `build_timeline` + `trace_requests` prototypes; OpenStack linking verdict posted
- [ ] H5, H7 delivered

## Looking ahead to Day 2 (`person3_plan_day2.md`)

Oracle correlation: `group_into_incidents`, `build_correlation_graph` (lagged cross-correlation), `rank_root_causes` (earliest anomaly + PageRank on the reversed graph), `run_oracle` that also calls P2's `predict_failures`.
