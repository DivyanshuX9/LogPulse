"""Failure prediction v0 (risk scoring + Failure DNA matching) for Oracle (Person 2, Day 2 Phase 3)."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timedelta

import pandas as pd

from logpulse import config
from logpulse.agents.oracle.patterns import load_patterns, match_patterns
from logpulse.config import DEFAULT_SOURCE, LOOKBACK_MINUTES, output_path
from logpulse.contracts import (
    Anomaly,
    CorrelatedIncident,
    EarlyWarning,
    EvidenceRef,
    PatternMatch,
    Prediction,
    RiskLevel,
    Severity,
)
from logpulse.data import store
from logpulse.io import load_models

SEVERITY_WEIGHT: dict[Severity, float] = {
    Severity.CRITICAL: 0.30,
    Severity.HIGH: 0.20,
    Severity.MEDIUM: 0.10,
    Severity.LOW: 0.05,
}


def _to_utc_datetime(ts: object) -> datetime:
    parsed = pd.Timestamp(ts)
    if parsed.tzinfo is None:
        parsed = parsed.tz_localize("UTC")
    else:
        parsed = parsed.tz_convert("UTC")
    return parsed.to_pydatetime()


def _risk_level_for(score: float) -> RiskLevel:
    fn = getattr(config, "risk_level_for", None)
    if callable(fn):
        return fn(score)
    if score >= 0.66:
        return RiskLevel.HIGH
    return RiskLevel.MEDIUM if score >= 0.33 else RiskLevel.LOW


def _warning_matches(warning: EarlyWarning, anomalies: list[Anomaly]) -> bool:
    for anom in anomalies:
        if warning.template_id is not None and warning.template_id in anom.template_ids:
            return True
        if (
            warning.metric_name is not None
            and anom.metric_name == warning.metric_name
            and anom.detector == warning.detector
        ):
            return True
    return False


def risk_from_signals(
    match: PatternMatch | None,
    confirmed: list[Anomaly],
    warnings: list[EarlyWarning],
) -> tuple[float, list[str]]:
    """Combine Failure DNA match, active early warnings, and confirmed anomalies via noisy-OR."""
    reasons: list[str] = []

    if match is not None and len(match.steps) > 0:
        p_pattern = max(
            0.0,
            min(1.0, float(match.historical_failure_rate) * match.steps_matched / len(match.steps)),
        )
        reasons.append(
            f"Failure DNA {match.pattern_id} {match.steps_matched}/{len(match.steps)} steps matched "
            f"(historically {match.historical_failure_rate:.0%} ended in failure)"
        )
    else:
        p_pattern = 0.0

    active_warnings = [w for w in warnings if _warning_matches(w, confirmed)]
    if active_warnings:
        best_w = max(active_warnings, key=lambda w: w.precision)
        p_warning = max(0.0, min(1.0, float(best_w.precision)))
        reasons.append(f"Early warning {best_w.signal_id} active ({p_warning:.0%} precision)")
    else:
        p_warning = 0.0

    p_anomaly = min(0.6, sum(SEVERITY_WEIGHT.get(a.severity, 0.05) for a in confirmed))
    if confirmed:
        sev_counts = Counter(a.severity.value for a in confirmed)
        top_sev = max(
            confirmed,
            key=lambda a: SEVERITY_WEIGHT.get(a.severity, 0.0),
        ).severity.value
        noun = "anomaly" if len(confirmed) == 1 else "anomalies"
        reasons.append(f"{len(confirmed)} confirmed {noun} (max {top_sev}, {dict(sev_counts)})")

    risk = 1.0 - (1.0 - p_pattern) * (1.0 - p_warning) * (1.0 - p_anomaly)
    risk = round(max(0.0, min(1.0, risk)), 4)
    return risk, reasons


def _collect_evidence(
    recent_events: pd.DataFrame,
    matched_eids: list[str],
    comp_confirmed: list[Anomaly],
    source: str,
    max_items: int = 5,
) -> list[EvidenceRef]:
    refs: list[EvidenceRef] = []
    seen_ids: set[str] = set()

    if matched_eids:
        matched_rows = (
            recent_events.loc[recent_events["event_id"].isin(matched_eids)]
            if not recent_events.empty and "event_id" in recent_events.columns
            else pd.DataFrame()
        )
        if matched_rows.empty:
            matched_rows = store.get_events_by_ids(matched_eids, source=source)
        if not matched_rows.empty:
            for ref in store.to_evidence(matched_rows, max_items=max_items):
                if ref.event_id not in seen_ids:
                    refs.append(ref)
                    seen_ids.add(ref.event_id)

    if len(refs) < max_items and comp_confirmed:
        for anom in sorted(comp_confirmed, key=lambda a: -a.score):
            for ref in anom.evidence:
                if ref.event_id not in seen_ids:
                    refs.append(ref)
                    seen_ids.add(ref.event_id)
                if len(refs) >= max_items:
                    break
            if len(refs) >= max_items:
                break

    return refs[:max_items]


def predict_failures(
    dataset: str,
    source: str,
    as_of: datetime,
    confirmed: list[Anomaly],
    incidents: list[CorrelatedIncident] | None = None,
    *,
    min_risk: float = 0.2,
    max_predictions: int = 10,
) -> list[Prediction]:
    """Predict component failures at ``as_of`` from recent Failure DNA matches, warnings, and anomalies."""
    as_of_utc = _to_utc_datetime(as_of)
    lookback = LOOKBACK_MINUTES[dataset]
    win_start = as_of_utc - timedelta(minutes=lookback)

    recent_events = store.load_events(dataset, source, start=win_start, end=as_of_utc)
    patterns = load_patterns(dataset, source)
    warnings = load_models(output_path(dataset, source, "early_warnings.json"), EarlyWarning)

    matches = match_patterns(recent_events, patterns)
    match_map: dict[str, tuple[PatternMatch, list[str]]] = {
        comp: (pm, eids) for comp, pm, eids in matches
    }

    candidate_components: set[str] = {a.component for a in confirmed} | set(match_map.keys())
    if incidents:
        for inc in incidents:
            candidate_components.update(inc.components)

    if not candidate_components:
        return []

    predictions: list[Prediction] = []
    for comp in sorted(candidate_components):
        comp_confirmed = [a for a in confirmed if a.component == comp]
        match, matched_eids = match_map.get(comp, (None, []))

        risk, reasons = risk_from_signals(match, comp_confirmed, warnings)
        if risk < min_risk:
            continue

        risk_level = _risk_level_for(risk)
        inc_id: str | None = None
        if incidents:
            matching_incs = [inc for inc in incidents if comp in inc.components]
            if matching_incs:
                inc_id = max(matching_incs, key=lambda inc: _to_utc_datetime(inc.start)).incident_id

        evidence = _collect_evidence(
            recent_events=recent_events,
            matched_eids=matched_eids,
            comp_confirmed=comp_confirmed,
            source=source,
            max_items=5,
        )
        reason_str = ". ".join(reasons)
        explanation = (
            f"{comp}: risk {risk:.0%} ({risk_level.value}). {reason_str}."
            if reason_str
            else f"{comp}: risk {risk:.0%} ({risk_level.value})."
        )

        predictions.append(
            Prediction(
                prediction_id=f"pred:{dataset}:{comp}:{as_of_utc:%Y%m%dT%H%M}",
                dataset=dataset,
                component=comp,
                as_of=as_of_utc,
                risk_score=risk,
                risk_level=risk_level,
                ttf_minutes=None,
                ttf_lower_minutes=None,
                ttf_upper_minutes=None,
                matched_pattern=match,
                incident_id=inc_id,
                explanation=explanation,
                evidence=evidence,
            )
        )

    predictions.sort(key=lambda p: (-p.risk_score, p.component))
    return predictions[:max_predictions]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Oracle failure predictions (v0).")
    parser.add_argument("--dataset", required=True, choices=["bgl", "openstack"])
    parser.add_argument("--source", default=DEFAULT_SOURCE, choices=["sample", "full"])
    parser.add_argument("--as-of", default=None, help="ISO timestamp (defaults to split end)")
    args = parser.parse_args()

    split = store.load_split(args.dataset, args.source)
    as_of = _to_utc_datetime(args.as_of or split["end"])
    anoms = load_models(output_path(args.dataset, args.source, "anomalies.json"), Anomaly)
    recent_anoms = [
        a for a in anoms
        if (as_of - timedelta(minutes=LOOKBACK_MINUTES[args.dataset])) <= _to_utc_datetime(a.window_start) <= as_of
    ]
    preds = predict_failures(args.dataset, args.source, as_of=as_of, confirmed=recent_anoms)
    print(f"Predicted {len(preds)} component failure risks at {as_of.isoformat()}:")
    for p in preds:
        print(f"  {p.prediction_id}: {p.risk_level.value} ({p.risk_score:.2f}) -> {p.explanation}")


if __name__ == "__main__":
    main()
