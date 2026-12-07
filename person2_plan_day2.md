# Person 2 — Day 2 Plan: Oracle Prediction (Failure DNA, Time to Failure, Risk, Service Health)

**Branch:** `person2` · **You own:** `logpulse/agents/sentinel/` (Day 1, keep), `logpulse/agents/oracle/patterns.py`, `logpulse/agents/oracle/forecast.py`, `logpulse/agents/oracle/prediction.py`, `tests/oracle/test_patterns.py`, `tests/oracle/test_forecast.py`, `tests/oracle/test_prediction.py`, `scripts/p2_*`, `notebooks/p2_*`
**Same role as Day 1:** you found the anomalies and early warnings; now you turn them into **predictions**: which component will fail, how likely, and in how many minutes (with a guaranteed range).
**Milestone:** M3 (predict potential incidents or service failures). **Stretch:** trend forecasting (time to failure), service health and risk.

Read first: [architecture.md](architecture.md) §8.4, [person4_plan_day2.md](person4_plan_day2.md) **Phase 1 (Day 2 shared contracts)**.

---

## Your contracts at a glance

| You produce | Path (`outputs/{source}/{dataset}/…`) | Schema |
|---|---|---|
| Failure DNA patterns | `failure_patterns.json` | `list[FailurePattern]` (new, D0) |
| Time-to-failure model | `ttf_model.pkl` | `TTFModel` (your dataclass) |
| Predictions for the current window | `predictions.json` (written by `graph.run.save_outputs` from `run_oracle`) | `list[Prediction]` |
| Service health tiles | `health.json` (written by `save_outputs`, which calls your `component_health`) | `list[ComponentHealth]` (new, D0) |
| Backtest over the whole test period | `backtest_predictions.json` | `list[Prediction]` |

| Function others call | Caller |
|---|---|
| `prediction.predict_failures(dataset, source, as_of, confirmed, incidents=None) -> list[Prediction]` | P3 `run_oracle`, P1 `replay.run_replay` (through the graph) |
| `prediction.component_health(dataset, source, as_of, anomalies, trials, predictions) -> list[ComponentHealth]` | P4 `graph.run.save_outputs` |
| `patterns.load_patterns(dataset, source) -> list[FailurePattern]` | P4 Q&A tools, P1 dashboard (via API) |

### Day 2 handoffs (same table in every plan)

| ID | From → To | What | When |
|---|---|---|---|
| D0 | P4 → all | Day 2 contracts, config, state keys, stubs, `graph.run.save_outputs` on `integration_branch` | 0:45 |
| D1 | P4 → P1 | API serves every Day 2 artifact | 1:45 |
| D2 | P1 → P2, P3 | `evaluate.py` + `demo_scenario.json` | 2:15 |
| **D3** | **P2 → P3** | `patterns.py`, `failure_patterns.json`, `predict_failures` v0 (risk only) | **2:45** |
| D4 | P3 → P1, P4 | `run_oracle`, `incidents.json`, `evidence_graphs.json` | 4:15 |
| **D5** | **P2 → P1, P3, P4** | `predict_failures` v1 (TTF ranges), `component_health`, `predictions.json`, `health.json` | **5:15** |
| D6 | P4 → P1 | `recommendations.json`, `/ask`, `report.md` | 5:30 |
| **D7** | **P2 → P1** | `backtest_predictions.json` | **6:30** |
| D8 | all → P4 | Final pushes, merge into `integration_branch` | 7:30 |
| D9 | all | Demo rehearsal | 8:30 |

**Rules that still apply:** never read `is_alert`, `alert_type`, `alert_count` as features (incidents are used **only as training targets**, and only from the train period); fit on data before `split.train_end`; every `Prediction` carries `evidence` with real `event_id`s; works with `LOGPULSE_LLM_MODE=off` (you don't call the LLM at all).

---

## Phase 1 — Setup and training data views (0:00–0:45)

1. `git fetch origin && git checkout person2 && git merge origin/integration_branch`. After D0 (0:45): merge again.
2. Read your Day 1 `early_warning.py` (it already measures "signal X precedes incidents") and `sequence_model.py`: Failure DNA reuses both ideas.
3. In `notebooks/p2_failure_dna.ipynb` on `bgl/sample`: list train-period incidents (`store.load_incidents`, `start_ts < train_end`) and print the template sequence on the incident's component in the `LOOKBACK_MINUTES["bgl"]` (60 min) before each start. Note how often the same 2–3 templates repeat.

Done when: you know how many train incidents exist on sample and full, and roughly what precursor sequences look like.

---

## Phase 2 — Failure DNA mining (0:45–2:00)

**File:** `logpulse/agents/oracle/patterns.py`

```python
MAX_STEPS = 5
MIN_SUPPORT = 3

def precursor_sequences(events: pd.DataFrame, incidents: pd.DataFrame, lookback_minutes: int,
                        dedupe: bool = True) -> list[tuple[str, list[str], list[str]]]
def mine_failure_patterns(events: pd.DataFrame, incidents: pd.DataFrame, lookback_minutes: int,
                          max_len: int = MAX_STEPS, min_support: int = MIN_SUPPORT,
                          train_end: datetime | None = None) -> list[FailurePattern]
def save_patterns(dataset: str, source: str, patterns: list[FailurePattern]) -> Path
def load_patterns(dataset: str, source: str) -> list[FailurePattern]
def build_patterns(dataset: str, source: str) -> list[FailurePattern]          # load data, mine, save
```

| Function | Input | Output |
|---|---|---|
| `precursor_sequences` | `df[events]`, `df[incidents]` (train only), lookback | per incident: `(incident_id, template_ids_in_order, event_ids)` from the incident's component in `[start - lookback, start)`; consecutive duplicates collapsed when `dedupe` |
| `mine_failure_patterns` | train events + train incidents | `FailurePattern`s sorted by `failure_rate * support`, best first |

Algorithm (keep it simple and explainable):
1. Candidate patterns = ordered **subsequences** (not necessarily contiguous) of length 2..`max_len` that appear in ≥ `min_support` precursor sequences. Grow from length-2 pairs (Apriori-style); drop templates that are in > 50% of *all* train windows on that component (too common to mean anything).
2. `failure_rate` = (times the full pattern completed and an incident on the same component started within `lookback_minutes`) / (times the full pattern completed anywhere in train). Count "completions" by scanning each component's train events once.
3. `median_lead_minutes` = median minutes from the pattern's last step to incident start.
4. `step_labels` from `store.load_templates` (truncate to 80 chars), `components` = where it was seen, `examples` = `store.to_evidence` of one occurrence's step events.
5. Keep patterns with `failure_rate >= 0.2`; cap at 50; `pattern_id = f"{dataset}:fp:{n:03d}"`.

Fallback if fewer than 3 patterns survive (sample data can be thin): add length-1 "patterns" from your `early_warnings.json` signals with `template_id` (`steps=[template_id]`, `failure_rate=precision`, `support=support`). Note it in the explanation.

CLI: `python -m logpulse.agents.oracle.patterns --dataset bgl --source sample` → writes `failure_patterns.json`, prints the top 5.

Tests (`tests/oracle/test_patterns.py`): toy events where `A → B → C` precedes 3 of 3 toy incidents → one pattern `[A, B, C]` with `failure_rate == 1.0`; a template present everywhere is not a step; nothing after `train_end` is used.

---

## Phase 3 — Pattern matching and `predict_failures` v0 → D3 (2:00–2:45)

**Files:** `patterns.py` (match), `prediction.py` (v0)

```python
# patterns.py
def match_patterns(recent_events: pd.DataFrame, patterns: list[FailurePattern],
                   min_steps: int = 2) -> list[tuple[str, PatternMatch, list[str]]]
# -> (component, PatternMatch, matched_event_ids) per component, best match per component first

# prediction.py
SEVERITY_WEIGHT = {Severity.CRITICAL: 0.30, Severity.HIGH: 0.20, Severity.MEDIUM: 0.10, Severity.LOW: 0.05}

def risk_from_signals(match: PatternMatch | None, confirmed: list[Anomaly],
                      warnings: list[EarlyWarning]) -> tuple[float, list[str]]
def predict_failures(dataset: str, source: str, as_of: datetime, confirmed: list[Anomaly],
                     incidents: list[CorrelatedIncident] | None = None,
                     *, min_risk: float = 0.2, max_predictions: int = 10) -> list[Prediction]
```

`match_patterns`: per component, the longest in-order prefix of each pattern found in `recent_events` (the last `LOOKBACK_MINUTES` before `as_of`). `PatternMatch(pattern_id, steps, steps_matched, historical_failure_rate=pattern.failure_rate, support)`.

`risk_from_signals` (deterministic, explainable; returns score + reason strings):
```
p_pattern = failure_rate * steps_matched / len(steps)                       (0 if no match)
p_warning = max(precision of early warnings whose template_id/metric fired in the window)
p_anomaly = min(0.6, sum(SEVERITY_WEIGHT[a.severity] for a in confirmed on this component))
risk      = 1 - (1 - p_pattern) * (1 - p_warning) * (1 - p_anomaly)
```

`predict_failures` v0:
- Components considered = components of `confirmed` ∪ components with a pattern match ∪ components in `incidents`.
- Read events with `store.load_events(dataset, source, start=as_of - lookback, end=as_of)`; warnings from `early_warnings.json` (`load_models`); patterns via `load_patterns`.
- One `Prediction` per component with `risk >= min_risk`: `prediction_id = f"pred:{dataset}:{component}:{as_of:%Y%m%dT%H%M}"`, `risk_level = config.risk_level_for(risk)`, `matched_pattern`, `incident_id` = the incident whose `components` contains this component (latest start), `explanation` = reasons joined, `evidence` = matched step events (`store.get_events_by_ids` → `store.to_evidence`) then the top confirmed anomaly's evidence, max 5.
- TTF fields stay `None` in v0.

Push and post **D3**: P3's `run_oracle` imports `predict_failures`.

---

## Phase 4 — Time-to-failure features and training set (2:45–3:45)

**File:** `logpulse/agents/oracle/forecast.py`

```python
FEATURE_NAMES = (
    "pattern_steps_matched", "pattern_progress", "pattern_failure_rate", "pattern_median_lead",
    "event_count", "error_count", "fatal_count", "error_count_z", "new_template_count",
    "corrected_error_count", "corrected_error_slope", "active_warning_count", "latency_p95_s",
)

def build_features(component: str, as_of: datetime, metrics: pd.DataFrame, match: PatternMatch | None,
                   pattern: FailurePattern | None, active_warnings: int, baseline: Baseline) -> dict[str, float]
def build_training_set(dataset: str, source: str, step: str | None = None,
                       ) -> tuple[pd.DataFrame, np.ndarray, pd.Series]
```

| Function | Input | Output |
|---|---|---|
| `build_features` | one component at one time | dict with **exactly** `FEATURE_NAMES` (NaN → 0); metrics summed over the last lookback window; `error_count_z` from your Day 1 `Baseline` (`expected(...)`); `corrected_error_slope` = least-squares slope over the window |
| `build_training_set` | train period | `X` (`FEATURE_NAMES` columns), `y` = minutes until incident start, `t` = sample timestamps (for the time-ordered calibration split) |

Training rows: for every train incident, sample `as_of` every `REPLAY_STEP[dataset]` in `[start - lookback, start)` on the incident's component; target = `(start - as_of)` minutes. (TTF is conditional on a failure coming; risk decides *whether*, TTF decides *when*.)

Tests (`tests/oracle/test_forecast.py`): feature dict keys == `FEATURE_NAMES`; no feature reads a `LEAKY_COLUMNS` column; targets are within `(0, lookback]`.

---

## Phase 5 — TTF model with conformal ranges (3:45–4:30)

```python
@dataclass
class TTFModel:
    model: Any                  # GradientBoostingRegressor (sklearn) or LGBMRegressor
    feature_names: tuple[str, ...]
    q_hat: float                # conformal residual quantile (minutes)
    alpha: float
    calibration_coverage: float
    n_train: int
    fallback_quantiles: tuple[float, float, float] | None = None   # (p10, p50, p90) of leads if too few rows

def fit_ttf_model(features: pd.DataFrame, targets: np.ndarray, alpha: float = TTF_ALPHA,
                  times: pd.Series | None = None) -> TTFModel
def predict_ttf(model: TTFModel, features: pd.DataFrame | dict[str, float],
                alpha: float | None = None) -> tuple[float, float, float]     # (point, lower, upper) minutes
def save_ttf_model(dataset: str, source: str, model: TTFModel) -> Path       # ttf_model.pkl
def load_ttf_model(dataset: str, source: str) -> TTFModel | None
def build_ttf_model(dataset: str, source: str) -> TTFModel                   # training set -> fit -> save
```

Split conformal (explainable in one sentence: *"the range is wide enough that 90% of past calibration cases fell inside it"*):
1. Sort rows by time; first 80% → fit, last 20% → calibration.
2. Residuals `r = |y_cal - ŷ_cal|`; `q_hat = quantile(r, ceil((n+1)(1-alpha))/n)`.
3. `predict_ttf`: `(ŷ, max(0, ŷ - q_hat), ŷ + q_hat)`; `calibration_coverage` = share of calibration rows inside their range.
4. **Fallback** (fewer than 20 rows, e.g. `openstack`): `fallback_quantiles` = 10/50/90th percentiles of observed lead times → `(p50, p10, p90)`.

CLI: `python -m logpulse.agents.oracle.forecast --dataset bgl --source sample` → trains, saves, prints `n_train`, `q_hat`, coverage.

Tests: on synthetic data `y = 30 - 5*x + noise`, coverage of a held-out set is 0.8–1.0; lower ≥ 0.

---

## Phase 6 — `predict_failures` v1 and service health → D5 (4:30–5:15)

**File:** `prediction.py` (extend)

```python
def predict_failures(...)   # same signature; now fills ttf_minutes / ttf_lower_minutes / ttf_upper_minutes,
                            # interval_confidence = 1 - TTF_ALPHA, and adds "failure in 8–19 min (90% range)" to explanation
def component_health(dataset: str, source: str, as_of: datetime, anomalies: list[Anomaly],
                     trials: list[TrialResult], predictions: list[Prediction]) -> list[ComponentHealth]
```

`predict_failures` v1: build features per predicted component, `predict_ttf` (load `ttf_model.pkl`; if missing, build it once). Explanation format (deterministic, reused by P4's report and P1's UI):
> `R03: risk 72% (HIGH). Failure DNA fp:004 3/5 steps matched (historically 80% ended in failure). 2 confirmed CRITICAL error spikes. Expected failure in 8–19 min (90% range).`

`component_health` — one tile per component that has any anomaly or prediction in the last lookback window (plus components with neither, as `healthy`, if fewer than 12 tiles):

| status | rule |
|---|---|
| `critical` | prediction risk ≥ 0.66 **and** TTF upper ≤ horizon |
| `at_risk` | prediction risk ≥ 0.33 |
| `watch` | any CONFIRMED anomaly, or risk ≥ 0.2 |
| `healthy` | otherwise |

`summary`: one sentence, e.g. `"2 confirmed spikes, failure DNA 3/5, failure in 8–19 min"`.

Push and post **D5**. Check with P4 that `python -m logpulse.graph.run --dataset bgl --source sample` writes `predictions.json` and `health.json`.

---

## Phase 7 — Backtest and tuning on the demo incident → D7 (5:15–6:30)

```python
def backtest(dataset: str, source: str, start: datetime | None = None, end: datetime | None = None,
             step: str = "15min", chunk: str = "1D") -> list[Prediction]      # writes backtest_predictions.json
```

1. Default range = the test period from `split.json`.
2. Run `sentinel_scan` per `chunk` (avoids the 300-anomaly cap on long ranges), then P3's `skeptic_review(..., use_llm=False)` once per chunk, keep CONFIRMED.
3. For each `as_of` every `step`, call `predict_failures(dataset, source, as_of, confirmed_up_to_as_of)`.
4. Save; P1's `evaluate.build_scorecard` reads it (precision, recall, lead time, interval coverage).
5. Tune with P1's `evaluate.evaluate_predictions` (D2): `min_risk`, `failure_rate` cut-off, `SEVERITY_WEIGHT`. Target: the **demo incident** in `demo_scenario.json` gets a prediction ≥ 15 min before its start, and precision ≥ the Day 1 baseline (`outputs/baselines.json`).

Never tune on the incident's own ground truth columns. Tune only the thresholds above, and say so in the pitch.

---

## Phase 8 — Tests, OpenStack check, final push → D8 (6:30–7:30)

- `tests/oracle/test_prediction.py`: `predict_failures` returns valid `Prediction`s (load with `load_models`), each with evidence; risk in 0..1; `lower ≤ point ≤ upper`; empty confirmed + no matches → `[]`; `component_health` statuses follow the table.
- OpenStack: run `patterns`, `forecast`, `prediction` CLIs on `openstack/sample` (expect few incidents → fallback quantiles; that's fine, say so).
- Run `pytest tests/oracle tests/sentinel` → push → post the hash for D8.

---

## Day 2 definition of done (Person 2)

- [ ] `failure_patterns.json` with ≥ 3 patterns on `bgl` (sample and full), each with examples
- [ ] `ttf_model.pkl` with calibration coverage reported (target ~90%)
- [ ] `predict_failures` returns risk + TTF range + matched pattern + evidence; used by P3's `run_oracle`
- [ ] `component_health` feeds `health.json` through `save_outputs`
- [ ] `backtest_predictions.json` for P1's scorecard; the demo incident is predicted early
- [ ] No leaky columns; everything runs with the LLM off
