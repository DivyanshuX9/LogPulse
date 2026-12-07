# Person 1 — Day 1 Plan: Data Layer

**Branch:** `person1` · **You own:** `logpulse/data/`, `tests/data/`, `scripts/p1_*`, `notebooks/p1_*`
**Milestone:** Day 1 M1 (load and explore the datasets, understand formats and structure, identify key services, events and metrics)
**You are the foundation:** every other agent reads data through your `logpulse.data.store`. Ship the sample build early (H1), then the full build (H3).

Read first: [architecture.md](architecture.md) §5–§8.1 and [implementation.md](implementation.md) §4 (dataset field guide).

---

## Your contracts at a glance

| You produce | Path | Schema |
|---|---|---|
| Events | `data/processed/{source}/{dataset}/events.parquet` | `EVENT_COLUMNS` |
| Templates | `…/templates.parquet` | `TEMPLATE_COLUMNS` |
| Metrics | `…/metrics.parquet` | `METRIC_COLUMNS` |
| Ground-truth incidents | `…/incidents.parquet` | `INCIDENT_COLUMNS` |
| Split | `…/split.json` | `{dataset, source, start, train_end, end}` |
| Profile | `outputs/{source}/{dataset}/profile.json` | dict (Phase 7) |
| Read API | `logpulse/data/store.py` | architecture §8.1 |

| Handoff | To | When |
|---|---|---|
| **H1** sample build + `store.py` pushed | P2, P3, P4 | ~2:00 |
| **H3** full build zip on team drive + `split.json` + `incidents.parquet` | everyone | ~4:00 |
| **H7** final push for integration | P4 | ~8:00 |

You receive **H0** (scaffold on `main`) from P4 at ~0:30. Until then, download and explore.

---

## Phase 1 — Download and explore raw data (0:00–0:30)

**Goal:** raw files in place; you understand both formats; OpenStack cross-service linking verified.

Steps:
1. Create `data/raw/bgl/` and `data/raw/openstack/` (gitignored).
2. Download the 2k samples from Loghub (`BGL/BGL_2k.log`, `OpenStack/OpenStack_2k.log` and their `_structured.csv`, `_templates.csv`) and start the full downloads in the background (see implementation.md §4.1).
3. Unzip: `BGL.log`; OpenStack archive → confirm the file names (`openstack_normal1.log`, `openstack_normal2.log`, `openstack_abnormal.log`, `anomaly_labels.txt`). **Post the real names in team chat** if they differ.
4. In `notebooks/p1_explore.ipynb`:
   - BGL: count labels (`-` vs tags), facilities, levels, racks (`R00`…), lines with `NULL`/`UNKNOWN_LOCATION`.
   - OpenStack: count lines per service file, levels, loggers; extract `req-…` and `[instance: …]`.
   - **OpenStack link check:** pick 3 labelled instance ids from `anomaly_labels.txt`; for each, list the services where the instance id or its request ids appear. If ≥2 services share ids → linking works. Post the result in team chat (P3 depends on it).

Done when: raw files exist, link check result is posted.

---

## Phase 2 — BGL parser (0:30–1:00)

**File:** `logpulse/data/bgl_parser.py`

```python
LEVEL_MAP = {"INFO": "INFO", "WARNING": "WARNING", "WARN": "WARNING", "ERROR": "ERROR",
             "SEVERE": "ERROR", "FATAL": "FATAL", "FAILURE": "FATAL", "CRITICAL": "FATAL"}

def parse_bgl_line(line: str, line_no: int) -> dict | None
def parse_bgl_file(path: Path, limit: int | None = None) -> pd.DataFrame
def rack_from_location(location: str) -> str          # "R02-M1-N0-C:J12-U11" -> "R02"; else "UNKNOWN"
```

| Input | Output |
|---|---|
| raw line: `label unix_ts date node full_time node type facility level message…` (split on first 9 spaces) | dict: `event_id="bgl:{line_no}"`, `dataset="bgl"`, `line_no`, `timestamp` (UTC from field 5, format `%Y-%m-%d-%H.%M.%S.%f`; fall back to field 2 unix seconds), `component=rack_from_location(field 6)`, `location=field 6`, `source=field 8`, `raw_level=field 9`, `level=LEVEL_MAP.get(raw, "INFO")`, `message`, `is_alert = label != "-"`, `alert_type = None if "-" else label`, `request_id/instance_id=None`, `latency_s/status_code/duration_s=NaN` |
| malformed line | `None` (count and log how many were skipped) |

Steps: implement → read the file in chunks (generator) so the 709 MB file fits in memory → return DataFrame with correct dtypes (`timestamp` as `datetime64[ns, UTC]`).

Tests (`tests/data/test_bgl_parser.py`): the 5 example lines from implementation.md §4.2 parse correctly; `APPREAD` line → `is_alert=True`, `level="FATAL"`, `component="R04"`; `NULL` location → `component="UNKNOWN"`; all 2000 sample lines parse.

---

## Phase 3 — OpenStack parser (1:00–1:30)

**File:** `logpulse/data/openstack_parser.py`

```python
LINE_RE      # file_name date time pid level logger [context] message
REQ_RE       = r"\[(req-[0-9a-f-]+)"
INSTANCE_RE  = r"\[instance: ([0-9a-f-]{36})\]"
LATENCY_RE   = r"time: ([0-9.]+)"
STATUS_RE    = r"status: (\d{3})"
DURATION_RE  = r"Took ([0-9.]+) seconds"

def service_from_filename(name: str) -> str          # "nova-compute.log.1.2017-…" -> "nova-compute"
def parse_openstack_line(line: str, line_no: int, file_tag: str) -> dict | None
def parse_openstack_files(paths: list[Path]) -> pd.DataFrame
def load_openstack_labels(path: Path) -> set[str]
def apply_openstack_labels(df: pd.DataFrame, labels: set[str]) -> pd.DataFrame
```

| Input | Output |
|---|---|
| line from `openstack_*.log` / `OpenStack_2k.log`; `file_tag` = `normal1`, `normal2`, `abnormal` or `2k` | `event_id="openstack:{file_tag}:{line_no}"`, `component=service`, `location=service`, `source=logger`, `level`, `raw_level`, `request_id`, `instance_id`, `latency_s`, `status_code`, `duration_s`, `message` = text after the context block |
| `anomaly_labels.txt` | set of instance uuids (skip header/blank lines) |

`apply_openstack_labels`: `is_alert = instance_id in labels`, `alert_type = "injected_failure"` where true. Sort the final frame by `timestamp`.

Tests: sample line from implementation.md §4.3 → `component="nova-compute"`, correct instance id; API line → `status_code=200`, `latency_s≈0.2478`; `Took 19.05 seconds` → `duration_s=19.05`.

---

## Phase 4 — Templates (1:30–1:50)

**File:** `logpulse/data/templates.py`

```python
def build_template_miner(dataset: str) -> TemplateMiner           # drain3 with masking config
def assign_templates(df: pd.DataFrame, dataset: str) -> tuple[pd.DataFrame, pd.DataFrame]
```

| Input | Output |
|---|---|
| events without `template_id/template` | (events with `template_id`, `template`), templates table (`TEMPLATE_COLUMNS`) |

Steps:
1. Drain3 masking: IPs, hex (`0x…`), UUIDs, `req-…`, numbers, file paths → `<*>`. Similarity threshold 0.5, depth 4 (tune by eye on the sample).
2. Template ids must be **stable**: number them by order of first appearance → `bgl_T1`, `bgl_T2`, … / `openstack_T1`, …
3. Templates table: `count`, `first_seen`, `last_seen`, `dominant_level` (most common level).
4. Sanity check against Loghub `*_2k.log_templates.csv`: our template count on the sample should be in the same range (BGL sample ~120, OpenStack sample ~43). If far off, adjust masking.
5. Optional speed-up for full BGL: the AIT repo's `bgl_parse.py` templates (regex list). Only switch if Drain3 is too slow (>10 min) or too noisy.

---

## Phase 5 — Metrics, store, sample build → H1 (1:50–2:30)

**Files:** `logpulse/data/metrics.py`, `logpulse/data/store.py`, `logpulse/data/build.py`

```python
def build_window_metrics(events: pd.DataFrame, dataset: str, window: str | None = None) -> pd.DataFrame
def build_dataset(dataset: str, source: str) -> None
# CLI: python -m logpulse.data.build --dataset bgl --source sample
```

Metrics: group by `pd.Grouper(key="timestamp", freq=WINDOW_BY_DATASET[dataset])` and `component`. Compute every column in `METRIC_COLUMNS` (architecture §6.1). Fill missing windows for each component with zero counts (`reindex` on the full window range) so detectors see quiet periods. `new_template_count` uses templates' `first_seen`. `corrected_error_count`: `message` contains `corrected` or starts with `CE sym`. `alert_count` = count of `is_alert` (ground truth only).

Store (`store.py`): implement every function in architecture §8.1. Use `functools.lru_cache` on file loads; filter with boolean masks. `to_evidence(rows, max_items=5)` builds `EvidenceRef` with `snippet = message[:240]` (P4's `redact_text` is applied later by the Advisor; you just truncate).

`build_dataset(dataset, source)`:
1. parse → 2. templates → 3. labels (OpenStack) → 4. metrics → 5. (Phase 6) incidents + split → write Parquet into `processed_path(...)`.

**H1:** run the sample build for both datasets, zip `data/processed/sample/`, upload to the team drive, push `person1`, post the commit hash. Message: *"H1 ready: sample events/templates/metrics + store.py. Use `load_events('bgl','sample')`."*

Tests: `tests/data/test_metrics.py`: error_rate in [0,1]; zero-filled windows exist; schema columns exactly `METRIC_COLUMNS`.

---

## Phase 6 — Ground-truth incidents, time split, full build → H3 (2:30–4:00)

**Files:** `logpulse/data/incidents.py`, `logpulse/data/split.py`

```python
def build_ground_truth_incidents(events: pd.DataFrame, dataset: str) -> pd.DataFrame
def compute_split(events: pd.DataFrame, dataset: str, source: str) -> dict
```

BGL incidents: take `is_alert` rows, sort by (`component`, `timestamp`), start a new incident when the gap to the previous alert on the same rack is > `INCIDENT_GAP["bgl"]`. Columns per `INCIDENT_COLUMNS`; `incident_id = f"gt:bgl:{component}:{start:%Y%m%dT%H%M}"`.

OpenStack incidents: one per labelled `instance_id`: `start_ts` = first line, `end_ts` = last line, `component` = service of its first WARNING/ERROR line (else `nova-compute`).

Split: `train_end = start + TRAIN_FRACTION * (end - start)`; write `split.json`. Print how many incidents fall in train vs test; if test has < 10 BGL incidents, tell the team (we may lower `TRAIN_FRACTION`).

Full build: run `python -m logpulse.data.build --dataset bgl --source full` and `--dataset openstack --source full`. Time it. If BGL > 15 min, profile and optimise (chunked parsing, categorical dtypes for `component`, `level`, `source`, `template_id`).

**H3:** zip `data/processed/full/`, upload, push, post the hash plus key numbers: events, templates, incidents (train/test), time range.

---

## Phase 7 — Dataset profile and baseline numbers (4:00–5:30)

**File:** `logpulse/data/profile.py`

```python
def dataset_profile(dataset: str, source: str) -> dict
# CLI: python -m logpulse.data.profile --dataset bgl --source full  -> writes outputs/{source}/{dataset}/profile.json
```

Output keys (P4's dashboard reads exactly these):

```json
{
  "dataset": "bgl", "source": "full",
  "n_events": 4747963, "start": "...", "end": "...", "days": 214.7,
  "components": [{"component": "R02", "events": 123, "errors": 4, "alerts": 1}],
  "levels": {"INFO": 0, "WARNING": 0, "ERROR": 0, "FATAL": 0},
  "sources": {"KERNEL": 0, "APP": 0},
  "top_templates": [{"template_id": "bgl_T3", "template": "...", "count": 0, "dominant_level": "INFO"}],
  "alert_share": 0.073,
  "alert_types": {"KERNDTLB": 0},
  "incidents": {"total": 0, "train": 0, "test": 0, "median_duration_min": 0},
  "events_per_day": [{"date": "2005-06-03", "events": 0, "alerts": 0}],
  "notes": ["2k sample spans 7 months; use full for time series"]
}
```

Baseline numbers for the scorecard: clone the AIT repo into `scripts/` (or a scratch folder, **not committed**), run `evaluate.py` on its bundled BGL / OpenStack samples, and record the F1 of "new event detection" and "count vector clustering" in `outputs/baselines.json`. These become the "existing methods" row on Day 2.

---

## Phase 8 — Validation, tests, integration support (5:30–8:00)

**File:** `logpulse/data/validate.py`

```python
def validate_events(df: pd.DataFrame) -> list[str]     # returns problems; empty list = OK
def validate_metrics(df: pd.DataFrame) -> list[str]
```

Checks: exact columns, UTC timestamps, no null `event_id`/`template_id`, unique `event_id`, `error_rate` in [0,1].

Then:
1. Run validators on all 4 builds; fix anything they find.
2. Help P3 with the OpenStack request tracing check (Phase 1 result).
3. Write a short "Data notes" section in your PR description: dataset sizes, time ranges, incident counts, known quirks.
4. **H7:** final push by 8:00. Be available while P4 merges `person1` first into `integration`.

---

## Day 1 definition of done

- [ ] `python -m logpulse.data.build --dataset {bgl,openstack} --source {sample,full}` works
- [ ] All Parquet files match the schemas; validators pass
- [ ] `store.py` functions work for both datasets
- [ ] `profile.json` for both datasets (full)
- [ ] `incidents.parquet` + `split.json` with train/test incident counts posted
- [ ] AIT baseline numbers in `outputs/baselines.json`
- [ ] Tests in `tests/data/` pass
- [ ] H1, H3, H7 delivered

## Looking ahead to Day 2 (your `person1_plan_day2.md` will detail this)

`replay.iter_windows`, `evaluate.evaluate_predictions`, `evaluate.evaluate_trials`, `chaos.inject_precursor`, and picking the demo incident (a BGL incident in the test period with a visible precursor).
