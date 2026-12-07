from datetime import datetime, timezone

from pydantic import BaseModel

from logpulse import contracts as c
from logpulse.io import load_models, save_models


def test_shared_models_round_trip(tmp_path):
    timestamp = datetime(2005, 6, 3, tzinfo=timezone.utc)
    evidence = c.EvidenceRef(event_id="bgl:1", timestamp=timestamp, component="R02",
                             template_id="bgl_T1", level="INFO", snippet="Corrected error")
    anomaly = c.Anomaly(
        anomaly_id="a1", dataset="bgl", component="R02", detector=c.DetectorType.RATE_SPIKE,
        window_start=timestamp, window_end=timestamp, metric_name="event_count",
        observed=10, expected=2, score=5, severity=c.Severity.HIGH,
        summary="Event count rose", evidence=[evidence],
    )
    warning = c.EarlyWarning(signal_id="w1", dataset="bgl", detector=anomaly.detector,
                             support=2, precision=0.5, median_lead_minutes=5,
                             description="Event count rises", examples=[evidence])
    check = c.CheckResult(name="persistence", points_to_real=True, weight=1, detail="Repeated")
    trial = c.TrialResult(anomaly_id="a1", verdict=c.Verdict.CONFIRMED, confidence=0.8,
                          real_score=0.8, checks=[check], prosecution=["Repeated"],
                          defense=[], rationale="Persistent", evidence=[evidence])
    timeline = c.TimelineEvent(timestamp=timestamp, component="R02", kind="log",
                                ref_id=evidence.event_id, label="Corrected error")
    edge = c.CorrelationEdge(source="R02", target="R03", lag_seconds=10, strength=0.8,
                             method="co_occurrence")
    cause = c.RootCause(component="R02", score=0.8, explanation="Earliest signal",
                        evidence=[evidence])
    incident = c.CorrelatedIncident(incident_id="i1", dataset="bgl", start=timestamp,
                                    end=timestamp, components=["R02"], anomaly_ids=["a1"],
                                    edges=[edge], root_causes=[cause], timeline=[timeline])
    match = c.PatternMatch(pattern_id="m1", steps=["bgl_T1"], steps_matched=1,
                           historical_failure_rate=0.8, support=2)
    prediction = c.Prediction(prediction_id="p1", dataset="bgl", component="R02",
                              as_of=timestamp, risk_score=0.8, risk_level=c.RiskLevel.HIGH,
                              matched_pattern=match, incident_id="i1",
                              explanation="Pattern matched", evidence=[evidence])
    recommendation = c.Recommendation(
        recommendation_id="r1", target_id="p1", title="Review rack health",
        steps=["Inspect rack diagnostics"], rationale="Repeated corrected errors",
        expected_impact="Confirm hardware health", risk=c.RiskLevel.LOW, confidence=0.8,
        evidence=[evidence],
    )
    route = c.RouteDecision(at_node="advisor_route", next_node="oracle", reason="Confirmed")
    answer = c.AdvisorAnswer(question="Where is the risk?", answer="R02 [bgl:1]",
                             agents_consulted=[c.AgentName.ORACLE], cited_event_ids=["bgl:1"],
                             recommendations=[recommendation])

    models = [evidence, anomaly, warning, check, trial, timeline, edge, cause, incident,
              match, prediction, recommendation, route, answer]
    assert {type(model) for model in models} == {
        value for value in vars(c).values()
        if isinstance(value, type) and issubclass(value, BaseModel) and value is not BaseModel
    }
    for model in models:
        path = tmp_path / f"{type(model).__name__}.json"
        assert save_models(path, [model]) == path
        assert load_models(path, type(model)) == [model]
