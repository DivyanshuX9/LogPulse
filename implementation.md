# LogPulse — Implementation Plan

Read [architecture.md](architecture.md) first. It fixes every shared name, file and data shape. This document covers **what** gets built, **who** builds it, **when**, and **how to read the two datasets**.

Per-person Day 1 plans: [person1_plan_day1.md](person1_plan_day1.md) · [person2_plan_day1.md](person2_plan_day1.md) · [person3_plan_day1.md](person3_plan_day1.md) · [person4_plan_day1.md](person4_plan_day1.md)

---

## 1. Goal and pitch

Build a 4-agent LangGraph system that turns historical logs into predictive reliability insights:

> *We don't just detect failures. We forecast them, put every alert on trial before it reaches a human, and prove it by replaying a real outage and calling it minutes early.*

**Why we compete on lead time, not detection:** Landauer et al. (2024, the study behind the AIT repo the organisers shared) show that on BGL a trivial "never-seen event type" rule already reaches about 99% F1. Everyone will claim high detection accuracy. We measure **how many minutes before a failure we warn**, and **how many false alarms the Skeptic removes**.

---

## 2. Milestones mapped to agents

| Day | Milestone | What "done" looks like | Agents / layer |
|---|---|---|---|
| 1 | **M1: Setup & exploration.** Load and explore the datasets, understand formats and structure, identify key services, events and metrics | Both datasets parsed into `events.parquet`, `metrics.parquet`, `templates.parquet`, `incidents.parquet`; profile shown on the dashboard | Data layer (P1), dashboard (P4) |
| 1 | **M2: Anomaly detection.** Build the log analysis agent, detect unusual patterns and error spikes, identify early warning signals with evidence | `anomalies.json`, `early_warnings.json`, `trials.json` for both datasets; Sentinel → Skeptic → Advisor router running in LangGraph | Sentinel (P2), Skeptic (P3), Advisor router + graph (P4) |
| 2 | **M3: Predict & recommend.** Correlation and prediction agents, predict incidents or service failures, actionable and explainable recommendations | `incidents.json` with root causes, `predictions.json` with risk + time-to-failure range, `recommendations.json` with evidence | Oracle (P3 + P2), Advisor (P4), evaluation (P1) |
| 2 | **M4: End-to-end demo.** Full multi-agent workflow, anomalies, predicted incident and risk, evidence and actions, simple dashboard | Time-travel replay of a real BGL failure, OpenStack root-cause view, NL Q&A, scorecard | All |

---

## 3. Work division

| Person | Area | Day 1 | Day 2 |
|---|---|---|---|
| **Person 1** | Data & evaluation | Parsers, templates, metrics, ground-truth incidents, time split, store API, dataset profile | Replay engine, evaluation scorecard (lead time, precision/recall, false alarms removed), chaos injection, demo-scenario selection |
| **Person 2** | Sentinel → Oracle prediction | Baselines, 6 detectors, evidence attachment, early-warning signals, `run_sentinel` node | Failure-pattern mining ("Failure DNA"), pattern matching, time-to-failure with conformal intervals, `predict_failures` |
| **Person 3** | Skeptic → Oracle correlation | 5 trial checks, scoring, verdicts, LLM explanation hook, `run_skeptic` node; OpenStack request tracing groundwork | Incident grouping, correlation graph, root-cause ranking, timeline, `run_oracle` node |
| **Person 4** | Advisor, LLM, LangGraph, API, dashboard (integration owner) | Repo scaffold on `main`, Gemini client (ported from RecoverIT), redaction, LangGraph state + graph with stubs, Advisor router, safety/citation modules, FastAPI, Day 1 dashboard | Advisor Q&A + recommendations, replay dashboard, Docker, integration and pitch |

### Who depends on whom (Day 1 handoffs)

| ID | From → To | What | When (from start) |
|---|---|---|---|
| **H0** | P4 → all | Scaffold on `main` (`config.py`, `contracts.py`, `io.py`, `requirements.txt`, folders, `.gitignore`) | 0:30 |
| **H1** | P1 → P2, P3, P4 | Sample (2k) processed data for both datasets + `store.py` pushed on `person1` | 2:00 |
| **H2** | P4 → P2, P3 | `logpulse/llm/client.py` with `get_llm_client`, `complete_json`, `complete_text` (works in `off` mode) | 2:30 |
| **H3** | P1 → all | Full BGL + OpenStack processed data (zip on team drive) + `split.json` + `incidents.parquet` | 4:00 |
| **H4** | P2 → P3, P4 | `anomalies.json` (sample + full) + `sentinel_scan` / `run_sentinel` pushed | 5:00 |
| **H5** | P3 → P4 | `trials.json` + `skeptic_review` / `run_skeptic` pushed | 6:30 |
| **H6** | P2 → P3, P4 | `early_warnings.json` | 6:30 |
| **H7** | all → P4 | Final Day 1 pushes; P4 merges into `integration` and runs the smoke test | 8:00 |

Times assume an ~9-hour day; scale proportionally. **Never wait idle on a handoff:** each plan tells you what to build against the sample data or stubs until it arrives.

---

## 4. Understanding the datasets

### 4.1 Where the data comes from

| Link | What it is |
|---|---|
| [logpai/loghub](https://github.com/logpai/loghub) | **The data.** 16 real system log datasets. GitHub holds 2k-line samples (`*_2k.log`, `*_2k.log_structured.csv`, `*_2k.log_templates.csv`); full files are on Zenodo. |
| [ait-aecid/anomaly-detection-log-datasets](https://github.com/ait-aecid/anomaly-detection-log-datasets) | **A toolkit and study** on top of the same datasets: download instructions, parsers with cleaned templates (`bgl_parse.py`), time-based sampling (`--sort chronological`), baseline detectors (`evaluate.py`) and the finding that simple methods already score very high. |

We use **BGL** (main: detection, early warnings, prediction, replay) and **OpenStack** (multi-service correlation and root cause).

Downloads (Person 1, Day 1):

```powershell
# into data/raw/bgl and data/raw/openstack
curl -L -o data/raw/bgl/BGL.zip "https://zenodo.org/records/8196385/files/BGL.zip?download=1"
curl -L -o data/raw/openstack/OpenStack.tar.gz "https://zenodo.org/records/8196385/files/OpenStack.tar.gz?download=1"
```

### 4.2 BGL (Blue Gene/L supercomputer, Lawrence Livermore National Lab)

**Size:** 4,747,963 lines · 214.7 days (June 2005 – January 2006) · ~709 MB raw · every line labelled.

**One line, field by field:**

```
APPREAD 1117869872 2005.06.04 R04-M1-N4-I:J18-U11 2005-06-04-00.24.32.432192 R04-M1-N4-I:J18-U11 RAS APP FATAL ciod: failed to read message prefix on control stream (CioStream socket to 172.16.96.116:…
```

| # | Field | Example | Meaning | How we use it |
|---|---|---|---|---|
| 1 | Label | `-` or `APPREAD` | `-` = normal line. Anything else = **alert category tag** set by the system admins (e.g. `KERNDTLB`, `KERNSTOR`, `APPSEV`, `KERNMNTF`, `APPREAD`) | `is_alert`, `alert_type`; **ground truth only** |
| 2 | Unix timestamp | `1117869872` | seconds since epoch | fallback timestamp |
| 3 | Date | `2005.06.04` | day | — |
| 4 | Node | `R04-M1-N4-I:J18-U11` | where it happened | — |
| 5 | Full time | `2005-06-04-00.24.32.432192` | microsecond timestamp | `timestamp` |
| 6 | Node (repeat) | `R04-M1-N4-I:J18-U11` | same as 4 | `location` |
| 7 | Type | `RAS` | Reliability/Availability/Serviceability event (occasionally `NULL`) | ignored |
| 8 | Facility | `KERNEL`, `APP`, `MMCS`, `DISCOVERY`, `HARDWARE`, `LINKCARD`, `MONITOR`, `BGLMASTER` | which subsystem reported it | `source` |
| 9 | Severity | `INFO`, `WARNING`, `SEVERE`, `ERROR`, `FATAL`, `FAILURE` | reported level | `raw_level` → normalized `level` |
| 10+ | Message | `ciod: failed to read message prefix…` | free text | `message` → `template_id` |

**Reading the location code** `R04-M1-N4-I:J18-U11`:

| Part | Meaning |
|---|---|
| `R04` | **Rack** 04 → our `component` (a natural "service" unit for correlation and blast radius) |
| `M1` | Midplane 1 inside the rack |
| `N4` | Node card 4 |
| `I:` / `C:` | **I**/O node or **C**ompute node |
| `J18-U11` | Slot / chip position |

Some lines have `NULL` or `UNKNOWN_LOCATION` → `component = "UNKNOWN"`.

**What the messages tell us (signals worth watching):**

| Pattern | Typical level | Meaning | Why it matters |
|---|---|---|---|
| `instruction cache parity error corrected`, `CE sym …` | INFO | **correctable** hardware (memory/cache) errors | Rising counts can precede **uncorrectable** failures → our `CORRECTED_ERROR_TREND` signal and a candidate "Failure DNA" step |
| `generating core.NNNN` | INFO | a process crashed and dumped core | bursts indicate failing jobs |
| `ciod: failed to read message prefix on control stream` | FATAL | I/O daemon lost its connection to compute nodes | classic multi-node failure; often many racks at once |
| `data TLB error interrupt`, `data storage interrupt` | FATAL | kernel memory-management faults (`KERNDTLB`, `KERNSTOR`) | most frequent alert types |
| `idoproxydb hit ASSERT condition` | ERROR (MMCS) | control-system software assertion | control-plane problem |
| `… double-hummer alignment exceptions` | INFO | floating-point alignment exceptions (noisy) | usually benign → Skeptic's known-benign list candidate |

**Ground truth:** we group alert lines (`is_alert`) on the same rack less than `INCIDENT_GAP["bgl"]` (10 min) apart into one **incident**. Incidents are what we predict and what lead time is measured against.

**Gotchas:**
- The 2k sample is **randomly spread over 7 months** (171 distinct days), so it is only good for parser development, not for time-series work. Use the full file for metrics, baselines and prediction.
- Loghub and the original CFDR release label some lines differently (noted in the AIT README). We use Loghub labels and say so.
- Alert lines are ~7% of all lines, but they cluster heavily into bursts. Incident counts are much smaller than alert-line counts.
- There are **no CPU/memory metrics**. We derive metrics from logs (event rate, error rate, corrected-error rate, new-template rate per rack).

### 4.3 OpenStack (cloud platform logs, generated on CloudLab with injected failures)

**Size:** ~207,820 lines · ~58.6 MB · labels are **per VM instance** (failures injected into specific VMs).

Expected archive contents (verify after download): `openstack_normal1.log`, `openstack_normal2.log`, `openstack_abnormal.log`, `anomaly_labels.txt` (instance UUIDs with injected failures).

**One line, field by field:**

```
nova-compute.log.1.2017-05-16_13:55:31 2017-05-16 00:00:04.500 2931 INFO nova.compute.manager [req-3ea4052c-… - - - - -] [instance: b9000564-fe1a-409b-b8cc-1e88b294cd1d] VM Started (Lifecycle Event)
```

| # | Field | Example | Meaning | How we use it |
|---|---|---|---|---|
| 1 | Log file name | `nova-compute.log.1.2017-05-16_13:55:31` | which **service** wrote it | prefix before `.log` → `component` (`nova-api`, `nova-compute`, `nova-scheduler`) |
| 2–3 | Date + time | `2017-05-16 00:00:04.500` | millisecond timestamp | `timestamp` |
| 4 | PID | `2931` | process id | ignored |
| 5 | Level | `INFO`, `WARNING`, `ERROR` | log level | `level` |
| 6 | Logger | `nova.compute.manager` | module inside the service | `source` |
| 7 | Request context | `[req-3ea4… <user> <tenant> - - -]` | **request id** (+ user and tenant ids) | `request_id` → links lines **across services** |
| 8+ | Message | `[instance: b900…] VM Started (Lifecycle Event)` | free text, often with an **instance id** | `instance_id`, `message` → `template_id` |

**The three services and how a VM request flows:**

```
user ──► nova-api ──(schedule)──► nova-scheduler ──(pick host)──► nova-compute ──(libvirt)──► VM
         HTTP API, status +         chooses a host                 claims resources, creates image,
         latency per request                                       spawns, lifecycle events
```

**Built-in metrics we extract:**

| From line | Example | Column | Signal |
|---|---|---|---|
| API access log | `"GET /v2/…/servers/detail HTTP/1.1" status: 200 len: 1893 time: 0.2477829` | `status_code`, `latency_s` | latency spike, 4xx/5xx bursts |
| Compute manager | `Took 19.05 seconds to spawn the instance` | `duration_s` | slow builds / spawns |
| Resource tracker | `Total usable vcpus: 16, total allocated vcpus: 1` | (message) | resource pressure (stretch) |
| Image cache | `WARNING … Unknown base file: …` | (template) | frequent and usually benign → Skeptic known-benign candidate |

**Ground truth:** every line whose `instance_id` is in `anomaly_labels.txt` gets `is_alert = True`, `alert_type = "injected_failure"`. An incident = one labelled instance, spanning its first to last line, with `component` = the service of its first WARNING/ERROR line (else `nova-compute`).

**Why OpenStack for root cause:** the same `request_id` / `instance_id` appears in several services, so we can draw real **service → service** edges and show "errors surfaced in nova-api, but the earliest abnormal event was in nova-compute".

**Gotchas:**
- The 2k sample covers only **15 minutes** and contains **no labelled failures**. Use it for parser development only.
- The AIT README notes the Loghub OpenStack version is known to be hard for anomaly detection. **First 30 minutes of exploration (P1, Phase 1): confirm that request/instance ids link services.** If they don't, root-cause demo falls back to BGL racks (Section 8).
- Contains IPs and tenant ids → always redact before anything goes to Gemini.

### 4.4 From raw lines to what agents see

```
raw line ─► parser ─► event row (event_id, timestamp, component, level, template_id, …)
                         │
                         ├─► metrics per component per window (5 min BGL, 1 min OpenStack)
                         ├─► templates table (first_seen, count)
                         └─► incidents (ground truth, evaluation only)

agents read via logpulse.data.store and cite lines via EvidenceRef(event_id, …)
```

---

## 5. Day 1 schedule (all four in parallel)

| Time | Person 1 (Data) | Person 2 (Sentinel) | Person 3 (Skeptic) | Person 4 (Advisor/Graph/UI) |
|---|---|---|---|---|
| 0:00–0:30 | Download data, read samples | Read architecture, set up env | Read architecture, set up env | **H0: scaffold on `main`** |
| 0:30–1:30 | BGL + OpenStack parsers on 2k samples | Baseline module on toy metrics | Check functions on toy anomalies | Gemini client port |
| 1:30–2:30 | Templates + metrics + store → **H1** (2:00) | Rate/error detectors on sample | Seasonality + precedent checks | **H2: LLM client**, redaction |
| 2:30–4:00 | Full build, incidents, split → **H3** | New-template + sequence detectors | Persistence, corroboration, benign | LangGraph state, stubs, graph |
| 4:00–5:00 | Store API polish, profile | Evidence + `sentinel_scan` on full → **H4** | Scoring + verdicts on real anomalies | Advisor router + route log |
| 5:00–6:30 | Profile JSON, AIT baseline numbers | Early warnings → **H6** | LLM explanation, `run_skeptic` → **H5** | Safety + citations (ported), FastAPI |
| 6:30–8:00 | Help integration, OpenStack id check | Tuning thresholds, tests | OpenStack request tracing groundwork | Day 1 dashboard |
| 8:00–9:00 | **H7: merge to `integration`, smoke test, checkpoint rehearsal** | | | |

**Day 1 checkpoint story:** "Here's how we explored the logs (profile), the anomalies we detected with evidence, which signals warn early, and how the Skeptic cut false alarms."

---

## 6. Day 2 plan (summary; detailed `personN_plan_day2.md` files follow)

| Person | Day 2 build | Output |
|---|---|---|
| P1 | `replay.iter_windows`, `evaluate.evaluate_predictions`, `evaluate.evaluate_trials`, `chaos.inject_precursor`; pick the demo failure (a BGL incident with a clear precursor) | `scorecard.json`, demo scenario |
| P2 | `patterns.mine_failure_patterns`, `match_patterns`, `forecast.fit_ttf_model`, `predict_ttf` (conformal), `prediction.predict_failures` | `predictions.json` |
| P3 | `correlation.group_into_incidents`, `build_correlation_graph`, `trace_requests`, `root_cause.rank_root_causes`, `timeline.build_timeline`, `run_oracle` | `incidents.json` |
| P4 | `recommend.recommend_actions`, `qa.answer_question`, Q&A graph, replay dashboard (forecast tiles, verdict cards, graph, timeline, chat), Docker | `recommendations.json`, demo |

**Demo (≤5 min):** replay a real BGL failure. T-40 clear → T-32 spike dismissed by Skeptic (verdict card) → T-22 pattern 2/5 matched, risk 40% → T-15 pattern 4/5, "failure in 8–19 min", root cause + recommendation with citations → T-0 real failure arrives: "predicted 15 minutes early" → live NL question → scorecard.

---

## 7. Scorecard (Day 2, Person 1)

| Metric | Compared against |
|---|---|
| Median lead time (minutes warned before incident start) | Simple threshold baseline |
| Incident prediction precision / recall | AIT `evaluate.py` baselines |
| False alarms with vs without Skeptic | Sentinel alone |
| Conformal interval coverage (target ~90%) | 90% |
| Injected precursors caught (chaos test) | number injected |

---

## 8. Risks and fallbacks

| Risk | Fallback |
|---|---|
| OpenStack ids don't link services | Root cause across BGL racks (lagged correlation between racks) |
| Failure patterns too weak | Predict from early-warning signals + corrected-error trend only; still report lead time |
| Gemini rate limits / no network | `LOGPULSE_LLM_MODE=recorded` (replay cached answers) or `off` (deterministic text) |
| Full BGL too slow on a laptop | Parse once to Parquet; work on a 30-day slice around the demo incident |
| Merge conflicts | Folder ownership (architecture §3); shared files only via P4 on `main` |
| Time runs out | Cut chaos injection first, then OpenStack root cause. Never cut the replay demo. |

---

## 9. Rules for everyone

1. Only edit folders you own. Shared files change only on `main` via Person 4.
2. Never use `is_alert`, `alert_type`, `alert_count` in detection, trial or prediction.
3. Split by time using `split.json`.
4. Every output object carries `evidence` with real `event_id`s.
5. Everything must run with `LOGPULSE_LLM_MODE=off`.
6. Push your branch at every handoff and post the commit hash in the team chat.
