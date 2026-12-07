# Person 2 — Day 1 Plan: Sentinel Agent

**Branch:** `person2` · **You own:** `logpulse/agents/sentinel/`, `tests/sentinel/`, `scripts/p2_*`, `notebooks/p2_*` (Day 2 also `logpulse/agents/oracle/patterns.py`, `forecast.py`, `prediction.py`)
**Milestone:** Day 1 M2 (build the log analysis agent, detect unusual patterns and error spikes, identify early warning signals with evidence)
**Your agent:** **Sentinel**, the first agent in the graph. It turns metrics and events into `Anomaly` objects with evidence, and finds `EarlyWarning` signals that precede incidents. Day 2 you build the prediction half of the Oracle on top of this.

Read first: [architecture.md](architecture.md) §1 design rules, §6 contracts, §8.2, §9.1 and [implementation.md](implementation.md) §4.

---

## Your contracts at a glance

| You consume | From | When |
|---|---|---|
| `load_metrics`, `load_events`, `load_templates`, `load_split`, `load_incidents`, `to_evidence` | P1 `logpulse.data.store` | sample at H1 (~2:00), full at H3 (~4:00) |
| `PipelineState`, `Anomaly`, `EarlyWarning`, `DetectorType`, `Severity`, `EvidenceRef` | `logpulse/contracts.py` (scaffold) | H0 (~0:30) |

| You produce | Path | Consumer |
|---|---|---|
| `list[Anomaly]` | `outputs/{source}/{dataset}/anomalies.json` | P3 Skeptic, P4 dashboard/graph |
| `list[EarlyWarning]` | `outputs/{source}/{dataset}/early_warnings.json` | P4 dashboard; Day 2 you (prediction) |
| `run_sentinel(state) -> dict` | `logpulse/agents/sentinel/agent.py` | P4 graph (node `sentinel`) |
| `sentinel_scan(...)` | same | P3 tests, P4 tools |

| Handoff | To | When |
|---|---|---|
| **H4** `anomalies.json` (sample + full, both datasets) + agent code pushed | P3, P4 | ~5:00 |
| **H6** `early_warnings.json` | P4 | ~6:30 |
| **H7** final push | P4 | ~8:00 |

**Hard rule:** never read `is_alert`, `alert_type` or `alert_count` in detection code (`LEAKY_COLUMNS`). Only `early_warning.py` may read ground-truth `incidents` (train period only) because it measures which signals precede incidents.

---

## Phase 1 — Setup and toy fixtures (0:00–0:45)

**Goal:** you can develop before P1's data arrives.

1. After H0: `git checkout main && git pull && git checkout -b person2`, `pip install -r requirements.txt`.
2. **File:** `tests/sentinel/fixtures.py`

```python
def make_toy_metrics(dataset: str = "bgl", days: int = 3, spike_at: str | None = "2005-06-02 10:00") -> pd.DataFrame
def make_toy_events(dataset: str = "bgl", n: int = 2000, new_template_at: str | None = None) -> pd.DataFrame
```

Both must return frames with exactly `METRIC_COLUMNS` / `EVENT_COLUMNS` (from contracts): two components, a daily rhythm (busier at certain hours), one injected spike, one never-seen template. Every later test uses these.

---

## Phase 2 — Baselines (0:45–1:30)

**File:** `logpulse/agents/sentinel/baseline.py`

```python
BASELINE_METRICS = ["event_count", "error_count", "fatal_count", "error_rate",
                    "corrected_error_count", "latency_p95_s", "duration_p95_s",
                    "http_5xx_count", "new_template_count"]

@dataclass
class Baseline:
    dataset: str
    train_end: datetime
    stats: dict[tuple[str, str, int], tuple[float, float]]   # (component, metric, hour_of_day) -> (median, mad)
    global_stats: dict[tuple[str, str], tuple[float, float]] # (component, metric) -> (median, mad) fallback
    known_templates: set[str]                                 # template_ids seen before train_end

def fit_baseline(metrics: pd.DataFrame, train_end: datetime, templates: pd.DataFrame | None = None) -> Baseline
def robust_z(value: float, median: float, mad: float) -> float      # (value - median) / (1.4826 * mad + 1e-6)
def expected(baseline: Baseline, component: str, metric: str, ts: datetime) -> tuple[float, float]
def save_baseline(b: Baseline, path: Path) -> None                  # pickle
def load_baseline(path: Path) -> Baseline
```

| Input | Output |
|---|---|
| `df[metrics]` rows with `window_start < train_end` | `Baseline` (hour-of-day median/MAD per component and metric; global fallback when an hour has < 5 points) |

Why hour-of-day: busy hours are normal; a spike at 3 am is not. This is the first defence against false alarms (the Skeptic is the second).

Tests: on toy metrics, `robust_z` of the injected spike > 5; a normal busy hour < 3.

---

## Phase 3 — Rate spikes and error bursts (1:30–2:30)

**File:** `logpulse/agents/sentinel/detectors.py`

```python
def score_to_severity(score: float) -> Severity | None   # >=8 CRITICAL, >=5 HIGH, >=3.5 MEDIUM, else None (not emitted)
def make_anomaly_id(dataset: str, detector: DetectorType, component: str, window_start: datetime) -> str
    # f"{dataset}:{detector.value}:{component}:{window_start:%Y%m%dT%H%M}"
def detect_rate_spikes(metrics: pd.DataFrame, baseline: Baseline) -> list[Anomaly]
```

| Input | Output |
|---|---|
| metrics rows in the scan window | `RATE_SPIKE` anomalies for `event_count`, `error_count`, `fatal_count` above baseline; `ERROR_BURST` for `error_rate` jumps (z ≥ 3.5 **and** `error_count >= 3` to avoid divide-by-small noise) |

Each anomaly: `metric_name`, `observed`, `expected` (= baseline median), `score` (= robust z), `severity`, `summary` like `"R02 error_count 47 vs typical 3 (z=9.1) at 03:15"`. `evidence` is filled later (Phase 6).

Once **H1** lands, run on BGL/OpenStack sample metrics to check nothing crashes. (Remember the BGL sample is spread over 7 months: counts are tiny. Real tuning happens on full data after H3.)

---

## Phase 4 — New templates, corrected-error trend, latency (2:30–3:30)

Same file, `detectors.py`:

```python
def detect_new_templates(events: pd.DataFrame, baseline: Baseline) -> list[Anomaly]
def detect_corrected_error_trend(metrics: pd.DataFrame, baseline: Baseline, min_windows: int = 3) -> list[Anomaly]
def detect_latency_spikes(metrics: pd.DataFrame, baseline: Baseline) -> list[Anomaly]
```

| Detector | Dataset | Rule |
|---|---|---|
| `NEW_TEMPLATE` | both | template_id not in `baseline.known_templates`; one anomaly per (component, template, window); score = 6 if level ERROR/FATAL else 4 |
| `CORRECTED_ERROR_TREND` | BGL | `corrected_error_count` z ≥ 3.5 for ≥ `min_windows` consecutive windows on a rack; score = mean z |
| `LATENCY_SPIKE` | OpenStack | `latency_p95_s` or `duration_p95_s` z ≥ 3.5; also `http_5xx_count` > 0 when baseline median is 0 |

`CORRECTED_ERROR_TREND` is our headline precursor ("correctable memory errors climbing before a fatal failure"), so give it care.

---

## Phase 5 — Sequence surprise (3:30–4:15)

**File:** `logpulse/agents/sentinel/sequence_model.py`

```python
class NGramModel:
    def __init__(self, n: int = 3, smoothing: float = 0.01): ...
    def fit(self, sequences: list[list[str]]) -> "NGramModel": ...
    def next_prob(self, context: tuple[str, ...], token: str) -> float: ...
    def surprise(self, seq: list[str]) -> float: ...      # mean -log P over the sequence
    def save(self, path: Path) -> None: ...
    @classmethod
    def load(cls, path: Path) -> "NGramModel": ...

def build_sequences(events: pd.DataFrame, by: str = "component", max_len: int = 50) -> dict[str, list[str]]
```

Detector in `detectors.py`:

```python
def detect_sequence_surprise(events: pd.DataFrame, model: NGramModel, threshold: float) -> list[Anomaly]
```

Train on train-period sequences per component (BGL: per rack; OpenStack: per `instance_id`, falling back to component). `threshold` = 99th percentile of surprise on train sequences. `score = surprise / threshold * 4`.

Keep it simple: no LSTM. The AIT study shows n-grams are already strong on these datasets.

---

## Phase 6 — Evidence, scan, LangGraph node → H4 (4:15–5:15)

**Files:** `logpulse/agents/sentinel/evidence.py`, `logpulse/agents/sentinel/agent.py`

```python
# evidence.py
def attach_evidence(anomaly: Anomaly, events: pd.DataFrame, k: int = 5) -> Anomaly
    # pick lines from anomaly.component within [window_start, window_end]:
    # priority FATAL > ERROR > WARNING; prefer anomaly.template_ids; then most recent
    # use store.to_evidence(rows, max_items=k)

# agent.py
def load_or_fit_models(dataset: str, source: str) -> tuple[Baseline, NGramModel]
    # cached in outputs/{source}/{dataset}/baseline.pkl and ngram.pkl
def sentinel_scan(dataset: str, source: str, start: datetime, end: datetime,
                  widen_minutes: int = 0) -> list[Anomaly]
    # runs all detectors, attaches evidence, dedupes (same component+window: keep highest score,
    # merge template_ids), sorts by severity then score
def run_sentinel(state: PipelineState) -> dict
    # start = state["window_start"] - retry_count * lookback_minutes (widen on retry)
    # returns {"anomalies": [...]}; on exception returns {"anomalies": [], "errors": [msg]}
def main() -> None
    # CLI: python -m logpulse.agents.sentinel.agent --dataset bgl --source full [--start ISO --end ISO]
    # default window = the test period from split.json; writes anomalies.json via io.save_models
```

**H4:** after H3, run the CLI for `bgl` and `openstack` on `sample` and `full`. Check that every anomaly has ≥1 evidence item and that `load_models(path, Anomaly)` loads it. Push `person2`, upload `outputs/` zip, post counts per detector and severity.

If the full BGL test period gives thousands of anomalies, raise thresholds or keep top-N per day per rack. **Target: dozens to low hundreds of anomalies**, not thousands. The Skeptic and the dashboard both need a readable list.

---

## Phase 7 — Early-warning signals → H6 (5:15–6:30)

**File:** `logpulse/agents/sentinel/early_warning.py`

```python
def find_early_warnings(dataset: str, source: str, lookback_minutes: int | None = None,
                        min_support: int = 3) -> list[EarlyWarning]
def main() -> None   # CLI writes early_warnings.json
```

Method (train period only):
1. Run detectors over the train period → candidate signals keyed by `(detector, template_id or metric_name)`.
2. For each ground-truth incident (`load_incidents`, `start_ts < train_end`), look at the `LOOKBACK_MINUTES[dataset]` before `start_ts` on the same component.
3. For each signal: `support` = incidents preceded by it; `precision` = fraction of its occurrences followed by an incident within the lookback; `median_lead_minutes` = median gap from signal to incident start.
4. Keep signals with `support >= min_support` and precision clearly above the base rate; sort by precision × support.
5. `description` example: `"Rising corrected memory errors on a rack preceded 14 incidents; 62% of the time an incident followed, median 23 min later."`
6. `examples` = evidence from 2–3 real occurrences.

This is the Day 1 "early warning signals with evidence" deliverable, and the seed for Day 2 Failure DNA.

---

## Phase 8 — Tuning, tests, checkpoint numbers (6:30–8:00)

1. Tests in `tests/sentinel/`: each detector on toy fixtures; `run_sentinel` returns the right keys; output loads with `load_models`; **leak test**: drop `LEAKY_COLUMNS` from the inputs and confirm results are identical.
2. Checkpoint numbers in `outputs/full/{dataset}/sentinel_summary.json` (reporting only, may use ground truth): anomalies per detector, % of test incidents with ≥1 anomaly in the preceding lookback, median lead time of the first anomaly before each incident.
3. **H7:** push by 8:00.

---

## Day 1 definition of done

- [ ] 6 detectors implemented, no label leakage (leak test passes)
- [ ] `anomalies.json` for both datasets (sample + full), every anomaly has evidence
- [ ] `early_warnings.json` for BGL (and OpenStack if signals exist)
- [ ] `run_sentinel` works as a LangGraph node, including widening on retry
- [ ] `sentinel_summary.json` numbers posted for the checkpoint
- [ ] H4, H6, H7 delivered

## Looking ahead to Day 2 (`person2_plan_day2.md`)

Oracle prediction: `patterns.mine_failure_patterns` (ordered template sequences before incidents = "Failure DNA"), `patterns.match_patterns`, `forecast.fit_ttf_model` + `predict_ttf` with conformal intervals, `prediction.predict_failures` returning `Prediction` objects. Your early warnings and n-gram model feed straight into this.
