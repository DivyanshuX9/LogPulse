"""Smoke tests for shared contracts."""
from __future__ import annotations

from datetime import datetime, timezone

from logpulse.contracts import (
    AdvisorAnswer,
    AgentName,
    Anomaly,
    CheckResult,
    CorrelatedIncident,
    CorrelationEdge,
    DetectorType,
    EarlyWarning,
    EvidenceRef,
    PatternMatch,
    Prediction,
    Recommendation,
    RiskLevel,
    RootCause,
    RouteDecision,
    Severity,
    TimelineEvent,
    TrialResult,
    Verdict,
)


def test_contracts_instantiate() -> None:
    now = datetime(2005, 6, 3, 12, 0, tzinfo=timezone.utc)
    ev = EvidenceRef(
        event_id="bgl:1",
        timestamp=now,
        component="R02",
        template_id="bgl_T1",
        level="INFO",
        snippet="instruction cache parity error corrected",
    )
    anom = Anomaly(
        anomaly_id="bgl:rate_spike:R02:20050603T1200",
        dataset="bgl",
        component="R02",
        detector=DetectorType.RATE_SPIKE,
        window_start=now,
        window_end=now,
        metric_name="error_count",
        observed=47.0,
        expected=3.0,
        score=9.1,
        severity=Severity.CRITICAL,
        template_ids=["bgl_T1"],
        summary="R02 error_count 47 vs typical 3 (z=9.1) at 12:00",
        evidence=[ev],
    )
    ew = EarlyWarning(
        signal_id="bgl:corrected_error_trend:corrected_error_count",
        dataset="bgl",
        detector=DetectorType.CORRECTED_ERROR_TREND,
        metric_name="corrected_error_count",
        support=5,
        precision=0.6,
        median_lead_minutes=20.0,
        description="Rising corrected errors",
        examples=[ev],
    )
    chk = CheckResult(
        name="seasonality",
        points_to_real=True,
        weight=0.2,
        detail="Unusual for this hour",
        value=0.95,
    )
    tr = TrialResult(
        anomaly_id=anom.anomaly_id,
        verdict=Verdict.CONFIRMED,
        confidence=0.8,
        real_score=0.8,
        checks=[chk],
        prosecution=["Unusual hour"],
        defense=[],
        rationale="Confirmed",
        evidence=[ev],
    )
    inc = CorrelatedIncident(
        incident_id="inc:bgl:20050603T1200:1",
        dataset="bgl",
        start=now,
        end=now,
        components=["R02"],
        anomaly_ids=[anom.anomaly_id],
        edges=[CorrelationEdge(source="R02", target="R04", lag_seconds=60.0, strength=0.8, method="lagged_xcorr")],
        root_causes=[RootCause(component="R02", score=0.9, explanation="First to fail", evidence=[ev])],
        timeline=[TimelineEvent(timestamp=now, component="R02", kind="anomaly", ref_id=anom.anomaly_id, label="spike")],
    )
    pred = Prediction(
        prediction_id="pred:bgl:R02:20050603T1200",
        dataset="bgl",
        component="R02",
        as_of=now,
        risk_score=0.8,
        risk_level=RiskLevel.HIGH,
        ttf_minutes=15.0,
        ttf_lower_minutes=8.0,
        ttf_upper_minutes=22.0,
        matched_pattern=PatternMatch(
            pattern_id="pat:1",
            steps=["bgl_T1"],
            steps_matched=1,
            historical_failure_rate=0.7,
            support=4,
        ),
        explanation="Pattern matched",
        evidence=[ev],
    )
    rec = Recommendation(
        recommendation_id="rec:1",
        target_id=inc.incident_id,
        title="Inspect R02",
        steps=["Check node hardware logs"],
        rationale="Parity errors rising",
        expected_impact="Prevent crash",
        risk=RiskLevel.MEDIUM,
        confidence=0.75,
        evidence=[ev],
    )
    rd = RouteDecision(at_node="advisor_route", next_node="oracle", reason="Confirmed anomalies")
    ans = AdvisorAnswer(
        question="What happened?",
        answer="R02 had an error spike.",
        agents_consulted=[AgentName.SENTINEL],
        cited_event_ids=["bgl:1"],
        recommendations=[rec],
    )
    assert anom.severity == Severity.CRITICAL
    assert ew.support == 5
    assert tr.verdict == Verdict.CONFIRMED
    assert pred.risk_level == RiskLevel.HIGH
    assert rd.next_node == "oracle"
    assert ans.cited_event_ids == ["bgl:1"]
