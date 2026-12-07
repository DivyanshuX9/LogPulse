from datetime import datetime, timedelta, timezone

import pytest

from logpulse.contracts import Anomaly, DetectorType, RouteDecision, Severity, TrialResult, Verdict
from logpulse.graph import nodes, run, stubs
from logpulse.io import load_models, save_json, save_models


@pytest.mark.parametrize("dataset", ["bgl", "openstack"])
def test_monitoring_replays_evidence_and_logs_retry(tmp_path, monkeypatch, dataset):
    def path(dataset, source, name):
        return tmp_path / dataset / source / name

    monkeypatch.setattr(run, "output_path", path)
    monkeypatch.setattr(run, "processed_path", path)
    monkeypatch.setattr(stubs, "output_path", path)
    for name in ("run_sentinel", "run_skeptic", "run_oracle", "advisor_recommend", "advisor_route",
                 "route_after_skeptic"):
        monkeypatch.setattr(nodes, name, getattr(stubs, f"stub_{name}"))

    start = datetime(2017, 5, 16, tzinfo=timezone.utc)
    end = start + timedelta(hours=1)
    anomaly = Anomaly(
        anomaly_id="inside", dataset=dataset, component="test",
        detector=DetectorType.RATE_SPIKE, window_start=start, window_end=end,
        metric_name="event_count", observed=10, expected=2, score=5,
        severity=Severity.HIGH, summary="Event count rose",
    )
    earlier = anomaly.model_copy(update={
        "anomaly_id": "earlier",
        "window_start": start - timedelta(minutes=2),
        "window_end": start - timedelta(minutes=1),
    })
    later = anomaly.model_copy(update={
        "anomaly_id": "later", "window_start": end, "window_end": end + timedelta(minutes=1),
    })
    confirmed = TrialResult(
        anomaly_id="earlier", verdict=Verdict.CONFIRMED, confidence=0.8, real_score=0.8,
        checks=[], prosecution=[], defense=[], rationale="Fixture verdict",
    )
    anomalies_json = path(dataset, "sample", "anomalies.json")
    save_models(anomalies_json, [anomaly, earlier, later])
    save_models(path(dataset, "sample", "trials.json"), [confirmed])
    save_json(path(dataset, "sample", "split.json"), {"train_end": start, "end": end})

    result = run.run_monitoring(dataset, "sample")
    route_log = load_models(path(dataset, "sample", "route_log.json"), RouteDecision)
    assert [decision.next_node for decision in route_log] == ["sentinel", "oracle"]
    assert result["retry_count"] == 1
    assert result["confirmed"] == [earlier]
    assert result["incidents"] == []
    assert load_models(anomalies_json, Anomaly) == [anomaly, earlier, later]
