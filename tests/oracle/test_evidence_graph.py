"""Day 2 Phases 6-7 (Person 3): build_evidence_graph and explain_root_cause_with_llm."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from logpulse.agents.oracle import root_cause as rc
from logpulse.contracts import (
    Anomaly,
    CorrelatedIncident,
    CorrelationEdge,
    DetectorType,
    EvidenceGraph,
    EvidenceRef,
    Prediction,
    RiskLevel,
    RootCause,
    Severity,
)

BASE = datetime(2005, 11, 27, 2, 50, tzinfo=timezone.utc)


def ref(eid: str, comp: str, minute: float) -> EvidenceRef:
    return EvidenceRef(event_id=eid, timestamp=BASE + timedelta(minutes=minute), component=comp,
                       template_id="bgl_T199", level="FATAL", snippet="node 10.0.0.1 failed")


def anom(comp: str, minute: float, score: float = 6.0, n_events: int = 4) -> Anomaly:
    ws = BASE + timedelta(minutes=minute)
    return Anomaly(
        anomaly_id=f"bgl:rate_spike:{comp}:{ws:%Y%m%dT%H%M}", dataset="bgl", component=comp,
        detector=DetectorType.RATE_SPIKE, window_start=ws, window_end=ws + timedelta(minutes=5),
        metric_name="error_count", observed=155.0, expected=0.0, score=score, severity=Severity.HIGH,
        summary=f"spike on {comp}",
        evidence=[ref(f"bgl:{comp}:{minute}:{i}", comp, minute + i / 10) for i in range(n_events)],
    )


def incident(anoms: list[Anomaly], roots: list[tuple[str, float]]) -> CorrelatedIncident:
    return CorrelatedIncident(
        incident_id="inc:bgl:20051127T0250:0", dataset="bgl", start=BASE, end=BASE + timedelta(minutes=30),
        components=sorted({a.component for a in anoms}), anomaly_ids=[a.anomaly_id for a in anoms],
        edges=[CorrelationEdge(source="R03", target="R05", lag_seconds=300, strength=0.8, method="lagged_xcorr")],
        root_causes=[RootCause(component=c, score=s, explanation=f"{c} first", evidence=[ref("bgl:1", c, 0)])
                     for c, s in roots],
    )


def pred(comp: str) -> Prediction:
    return Prediction(prediction_id=f"pred:bgl:{comp}:x", dataset="bgl", component=comp, as_of=BASE,
                      risk_score=0.72, risk_level=RiskLevel.HIGH, ttf_lower_minutes=8, ttf_upper_minutes=19,
                      explanation="x")


def test_evidence_graph_is_well_formed():
    anoms = [anom("R03", 0, 9.0), anom("R05", 5, 7.0), anom("R03", 10, 5.0)]
    inc = incident(anoms, [("R03", 0.81), ("R05", 0.42)])
    g = rc.build_evidence_graph(inc, anoms + [anom("R99", 0)], predictions=[pred("R05")])
    EvidenceGraph.model_validate(g.model_dump())
    ids = {n.node_id for n in g.nodes}
    assert all(e.source in ids and e.target in ids for e in g.edges)
    roots = [n for n in g.nodes if n.is_root]
    assert [n.node_id for n in roots] == ["R03"] and roots[0].label == "R03 (root, 0.81)"
    assert "R99" not in ids                                         # anomalies outside the incident ignored
    kinds = {e.kind for e in g.edges}
    assert kinds == {"correlates", "observed_on", "evidence", "predicts", "precedes"}
    corr = next(e for e in g.edges if e.kind == "correlates")
    assert (corr.source, corr.target, corr.label, corr.weight) == ("R03", "R05", "lag 5 min", 0.8)
    assert next(n for n in g.nodes if n.kind == "prediction").label == "risk 72%, 8–19 min"
    # at most 3 events per anomaly, and event labels never carry the raw message
    per_anom = {}
    for e in g.edges:
        if e.kind == "evidence":
            per_anom[e.target] = per_anom.get(e.target, 0) + 1
    assert max(per_anom.values()) == 3
    assert all("10.0.0.1" not in n.label for n in g.nodes)
    # precedes always goes forward in time to a different component
    by_id = {a.anomaly_id: a for a in anoms}
    for e in (e for e in g.edges if e.kind == "precedes"):
        a, b = by_id[e.source], by_id[e.target]
        assert a.component != b.component and a.window_start < b.window_start


def test_evidence_graph_caps_anomalies_and_handles_no_root_causes():
    anoms = [anom("R03" if i % 2 else "R05", i, score=float(i)) for i in range(15)]
    inc = incident(anoms, [])
    g = rc.build_evidence_graph(inc, anoms)
    assert sum(n.kind == "anomaly" for n in g.nodes) == rc.MAX_GRAPH_ANOMALIES
    assert sum(n.is_root for n in g.nodes) == 1
    assert sum(e.kind == "precedes" for e in g.edges) <= rc.MAX_PRECEDES_EDGES


def test_llm_explanation_off_returns_root(monkeypatch):
    monkeypatch.setenv("LOGPULSE_LLM_MODE", "off")
    inc = incident([anom("R03", 0)], [("R03", 0.8)])
    assert rc.explain_root_cause_with_llm(inc, inc.root_causes[0]) is inc.root_causes[0]


@pytest.mark.parametrize("text, expected", [
    ("R03 failed first and R05 followed [bgl:1] [bgl:999].", "R03 failed first and R05 followed [bgl:1]."),
    ("R03 failed first.", "R03 failed first. [bgl:1]"),
    ("R05 is the real cause [bgl:1].", None),                     # changed the root -> rejected
])
def test_llm_explanation_guards(monkeypatch, text, expected):
    monkeypatch.setenv("LOGPULSE_LLM_MODE", "live")
    seen = {}

    def fake_complete_json(prompt, schema, system=None):
        seen["prompt"] = prompt
        return schema(explanation=text)

    import logpulse.llm.client as client
    monkeypatch.setattr(client, "complete_json", fake_complete_json)
    inc = incident([anom("R03", 0)], [("R03", 0.8)])
    root = inc.root_causes[0]
    out = rc.explain_root_cause_with_llm(inc, root)
    assert "10.0.0.1" not in seen["prompt"] and "<IP>" in seen["prompt"]   # snippets redacted
    if expected is None:
        assert out is root
    else:
        assert out.explanation == expected
        assert (out.component, out.score, out.evidence) == (root.component, root.score, root.evidence)
