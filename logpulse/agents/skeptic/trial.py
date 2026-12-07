"""Skeptic trial execution: TrialContext, put_on_trial, and deterministic rationale (Person 3).

Every Sentinel anomaly goes on trial against the five checks in ``checks.py``:
prosecution argues it is a real problem (``points_to_real=True``), defense argues it is
normal/benign (``points_to_real=False``), and ``scoring.score_checks`` renders the
deterministic verdict. Phase 7 adds the optional LLM explanation rewrite on top.
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from typing import Any, Optional

import pandas as pd

from logpulse.agents.skeptic.checks import (
    DEFAULT_CHECK_WEIGHTS,
    build_benign_templates,
    check_corroboration,
    check_historical_precedent,
    check_known_benign,
    check_persistence,
    check_seasonality,
)
from logpulse.agents.skeptic.scoring import load_weights, score_checks
from logpulse.config import LOOKBACK_MINUTES, TRAIN_FRACTION, output_path, processed_path
from logpulse.contracts import (
    EVENT_COLUMNS,
    INCIDENT_COLUMNS,
    LEAKY_COLUMNS,
    METRIC_COLUMNS,
    TEMPLATE_COLUMNS,
    Anomaly,
    CheckResult,
    TrialResult,
    Verdict,
)
from logpulse.io import load_json


@dataclass
class TrialContext:
    """Shared training/history context reused across a batch of anomaly trials."""
    metrics: pd.DataFrame
    templates: pd.DataFrame
    incidents_train: pd.DataFrame
    all_anomalies: list[Anomaly]
    benign_templates: set[str]
    lookback_minutes: int
    train_end: Optional[pd.Timestamp] = None
    events_train: Optional[pd.DataFrame] = None
    weights: Optional[dict[str, Any]] = None


# --------------------------------------------------------------------------------------
# Store / disk loading helpers
# --------------------------------------------------------------------------------------

def _utc_ts(value: Any) -> pd.Timestamp:
    t = pd.Timestamp(value)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _strip_leaky(df: pd.DataFrame) -> pd.DataFrame:
    present = [col for col in LEAKY_COLUMNS if col in df.columns]
    return df.drop(columns=present) if present else df


def _try_store():
    try:
        return import_module("logpulse.data.store")
    except ModuleNotFoundError:
        return None


def _load_parquet_fallback(dataset: str, source: str, filename: str, columns: list[str]) -> pd.DataFrame:
    path = processed_path(dataset, source, filename)
    if path.exists():
        return pd.read_parquet(path)
    return pd.DataFrame(columns=columns)


def build_trial_context(dataset: str, source: str, anomalies: list[Anomaly]) -> TrialContext:
    """Load processed tables for ``(dataset, source)``, enforce train-only split, and mine benign templates."""
    store = _try_store()

    if store is not None:
        split = store.load_split(dataset, source)
        metrics = store.load_metrics(dataset, source)
        templates = store.load_templates(dataset, source)
        incidents = store.load_incidents(dataset, source)
    else:
        split_file = processed_path(dataset, source, "split.json")
        split = load_json(split_file) if split_file.exists() else {}
        metrics = _load_parquet_fallback(dataset, source, "metrics.parquet", METRIC_COLUMNS)
        templates = _load_parquet_fallback(dataset, source, "templates.parquet", TEMPLATE_COLUMNS)
        incidents = _load_parquet_fallback(dataset, source, "incidents.parquet", INCIDENT_COLUMNS)

    train_end: Optional[pd.Timestamp] = None
    if isinstance(split, dict) and split.get("train_end"):
        train_end = _utc_ts(split["train_end"])
    elif not metrics.empty and "window_start" in metrics.columns:
        ws = pd.to_datetime(metrics["window_start"], utc=True)
        train_end = ws.min() + TRAIN_FRACTION * (ws.max() - ws.min())

    if store is not None:
        end_dt = train_end.to_pydatetime() if train_end is not None else None
        events_train = store.load_events(dataset, source, end=end_dt)
    else:
        events_train = _load_parquet_fallback(dataset, source, "events.parquet", EVENT_COLUMNS)

    # Strictly filter ground-truth incidents and training events to < train_end,
    # and strip leaky columns from metrics and events_train.
    metrics_clean = _strip_leaky(metrics)
    events_clean = _strip_leaky(events_train)
    if train_end is not None and not events_clean.empty and "timestamp" in events_clean.columns:
        ev_ts = pd.to_datetime(events_clean["timestamp"], utc=True)
        events_clean = events_clean.loc[ev_ts < train_end].copy()

    incidents_train = incidents
    if not incidents_train.empty and "start_ts" in incidents_train.columns and train_end is not None:
        inc_ts = pd.to_datetime(incidents_train["start_ts"], utc=True)
        incidents_train = incidents_train.loc[inc_ts < train_end].copy()
    if "alert_count" in incidents_train.columns:
        incidents_train = incidents_train.drop(columns=["alert_count"])

    lookback = int(LOOKBACK_MINUTES.get(dataset, 60))
    benign_out = output_path(dataset, source, "benign_templates.json")
    benign_ids = build_benign_templates(
        events_clean,
        templates,
        incidents_train,
        lookback,
        save_path=benign_out,
        train_end=train_end,
    )

    return TrialContext(
        metrics=metrics_clean,
        templates=templates,
        incidents_train=incidents_train,
        all_anomalies=list(anomalies),
        benign_templates=set(benign_ids),
        lookback_minutes=lookback,
        train_end=train_end,
        events_train=events_clean,
        weights=load_weights(),
    )


# --------------------------------------------------------------------------------------
# Deterministic rationale formatting
# --------------------------------------------------------------------------------------

def _join_clauses(clauses: list[str]) -> str:
    if not clauses:
        return "none"
    if len(clauses) == 1:
        return clauses[0]
    if len(clauses) == 2:
        return f"{clauses[0]} and {clauses[1]}"
    return f"{', '.join(clauses[:-1])}, and {clauses[-1]}"


def _short_clause(check: CheckResult) -> str:
    name = check.name
    val = check.value
    real = check.points_to_real

    if name == "seasonality":
        if real:
            return "not a daily pattern" if val is not None else "insufficient daily history"
        pct = f" ({val:.0%} of prior days)" if val is not None else ""
        return f"recurs at this hour{pct}"

    if name == "historical_precedent":
        if real:
            if val is None:
                return "never seen before in training"
            return f"similar spikes preceded incidents {val:.0%} of the time"
        if val == 0.0:
            return "similar spikes never preceded an incident in training"
        pct = f" ({val:.0%})" if val is not None else ""
        return f"weak historical precedent{pct}"

    if name == "persistence":
        span = int(round(val or 0.0)) + 1
        if real:
            return f"persisted {span} windows"
        return "one-window blip" if span <= 1 else f"short {span}-window blip"

    if name == "corroboration":
        if real:
            n = int(round(val or 1.0))
            noun = "signal" if n == 1 else "signals"
            return f"corroborated by {n} nearby {noun}"
        return "no other signal corroborates"

    if name == "known_benign":
        return "non-benign template" if real else "matches known-benign template"

    return check.detail


def _build_rationale(verdict: Verdict, real_score: float, checks: list[CheckResult]) -> str:
    pros = [_short_clause(c) for c in checks if c.points_to_real]
    defs = [_short_clause(c) for c in checks if not c.points_to_real]
    header = f"{verdict.value} ({real_score:.2f})"

    if verdict == Verdict.CONFIRMED:
        text = f"{header}: {_join_clauses(pros)}."
        if defs:
            text += f" Defense: {_join_clauses(defs)}."
        return text

    if verdict == Verdict.DISMISSED:
        text = f"{header}: {_join_clauses(defs)}."
        if pros:
            text += f" Prosecution: {_join_clauses(pros)}."
        return text

    # NEEDS_MORE_EVIDENCE
    return (
        f"{header}: mixed signals — prosecution: {_join_clauses(pros)}; "
        f"defense: {_join_clauses(defs)}."
    )


# --------------------------------------------------------------------------------------
# Trial execution
# --------------------------------------------------------------------------------------

def put_on_trial(anomaly: Anomaly, ctx: TrialContext) -> TrialResult:
    """Run all five Skeptic checks on ``anomaly`` and render a deterministic ``TrialResult``."""
    cfg = ctx.weights if ctx.weights is not None else load_weights()
    w_map = cfg.get("weights", DEFAULT_CHECK_WEIGHTS)

    checks: list[CheckResult] = [
        check_seasonality(
            anomaly,
            ctx.metrics,
            weight=w_map.get("seasonality", DEFAULT_CHECK_WEIGHTS["seasonality"]),
        ),
        check_historical_precedent(
            anomaly,
            ctx.metrics,
            ctx.incidents_train,
            ctx.lookback_minutes,
            train_end=ctx.train_end,
            events_train=ctx.events_train,
            weight=w_map.get("historical_precedent", DEFAULT_CHECK_WEIGHTS["historical_precedent"]),
        ),
        check_persistence(
            anomaly,
            ctx.metrics,
            weight=w_map.get("persistence", DEFAULT_CHECK_WEIGHTS["persistence"]),
        ),
        check_corroboration(
            anomaly,
            ctx.all_anomalies,
            weight=w_map.get("corroboration", DEFAULT_CHECK_WEIGHTS["corroboration"]),
        ),
        check_known_benign(
            anomaly,
            ctx.benign_templates,
            weight=w_map.get("known_benign", DEFAULT_CHECK_WEIGHTS["known_benign"]),
        ),
    ]

    # Pass threshold/severity config while letting each CheckResult carry its effective weight
    # (so novel historical_precedent keeps its halved weight).
    threshold_cfg = {
        "thresholds": cfg.get("thresholds", {"confirmed": 0.60, "dismissed": 0.35}),
        "severity_bonus": cfg.get("severity_bonus", {}),
    }
    real_score, verdict, confidence = score_checks(checks, anomaly.severity, weights=threshold_cfg)

    prosecution = [c.detail for c in checks if c.points_to_real]
    defense = [c.detail for c in checks if not c.points_to_real]
    rationale = _build_rationale(verdict, real_score, checks)

    return TrialResult(
        anomaly_id=anomaly.anomaly_id,
        verdict=verdict,
        confidence=confidence,
        real_score=real_score,
        checks=checks,
        prosecution=prosecution,
        defense=defense,
        rationale=rationale,
        evidence=list(anomaly.evidence),
        llm_used=False,
    )
