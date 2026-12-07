"""Unit tests for Oracle prediction v0 (Day 2 Phase 3)."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from logpulse import config
from logpulse.agents.oracle.patterns import FailurePattern, save_patterns
from logpulse.agents.oracle.prediction import (
    ComponentHealth,
    SEVERITY_WEIGHT,
    component_health,
    predict_failures,
    risk_from_signals,
)
from logpulse.contracts import (
    Anomaly,
    CorrelatedIncident,
    DetectorType,
    EarlyWarning,
    EVENT_COLUMNS,
    EvidenceRef,
    PatternMatch,
    Prediction,
    RiskLevel,
    Severity,
    TrialResult,
    Verdict,
)
from logpulse.data import store
from logpulse.io import load_models, save_models


def test_risk_from_signals_noisy_or() -> None:
    match = PatternMatch(
        pattern_id="bgl:fp:001",
        steps=["A", "B", "C"],
        steps_matched=2,
        historical_failure_rate=0.75,
        support=5,
    )
    anom = Anomaly(
        anomaly_id="bgl:rate_spike:R02:20050602T1000",
        dataset="bgl",
        component="R02",
        detector=DetectorType.RATE_SPIKE,
        window_start=datetime(2005, 6, 2, 10, 0, tzinfo=timezone.utc),
        window_end=datetime(2005, 6, 2, 10, 5, tzinfo=timezone.utc),
        metric_name="fatal_count",
        observed=5.0,
        expected=0.0,
        score=5.0,
        severity=Severity.CRITICAL,
        summary="R02 fatal_count spike",
    )
    warning = EarlyWarning(
        signal_id="bgl:rate_spike:fatal_count",
        dataset="bgl",
        detector=DetectorType.RATE_SPIKE,
        metric_name="fatal_count",
        support=10,
        precision=0.60,
        median_lead_minutes=15.0,
        description="Fatal spikes precede failures",
    )

    risk, reasons = risk_from_signals(match, [anom], [warning])
    p_pat = 0.75 * 2 / 3
    p_warn = 0.60
    p_anom = SEVERITY_WEIGHT[Severity.CRITICAL]
    expected = round(1.0 - (1.0 - p_pat) * (1.0 - p_warn) * (1.0 - p_anom), 4)
    assert risk == pytest.approx(expected)
    assert len(reasons) == 3


def test_predict_failures_v0_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proc_dir = tmp_path / "data" / "processed"
    out_dir = tmp_path / "outputs"
    ds_dir = proc_dir / "sample" / "bgl"
    ds_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(config, "PROCESSED_DIR", proc_dir)
    monkeypatch.setattr(config, "OUTPUT_DIR", out_dir)
    store.clear_cache()

    as_of = datetime(2005, 6, 2, 10, 30, tzinfo=timezone.utc)
    events = pd.DataFrame(
        [
            {
                "event_id": "bgl:101",
                "dataset": "bgl",
                "line_no": 101,
                "timestamp": pd.Timestamp("2005-06-02 10:05+00:00"),
                "component": "R02",
                "location": "R02-M1-N0-C:J12-U11",
                "source": "KERNEL",
                "level": "WARNING",
                "raw_level": "WARNING",
                "template_id": "A",
                "template": "parity warning",
                "message": "parity warning",
                "request_id": None,
                "instance_id": None,
                "latency_s": float("nan"),
                "status_code": float("nan"),
                "duration_s": float("nan"),
                "is_alert": False,
                "alert_type": None,
            },
            {
                "event_id": "bgl:102",
                "dataset": "bgl",
                "line_no": 102,
                "timestamp": pd.Timestamp("2005-06-02 10:15+00:00"),
                "component": "R02",
                "location": "R02-M1-N0-C:J12-U11",
                "source": "KERNEL",
                "level": "ERROR",
                "raw_level": "ERROR",
                "template_id": "B",
                "template": "cache error",
                "message": "cache error",
                "request_id": None,
                "instance_id": None,
                "latency_s": float("nan"),
                "status_code": float("nan"),
                "duration_s": float("nan"),
                "is_alert": False,
                "alert_type": None,
            },
        ],
        columns=EVENT_COLUMNS,
    )
    events.to_parquet(ds_dir / "events.parquet", index=False)

    patterns = [
        FailurePattern(
            pattern_id="bgl:fp:001",
            dataset="bgl",
            steps=["A", "B", "C"],
            step_labels=["parity", "cache", "crash"],
            support=6,
            failure_rate=0.90,
            median_lead_minutes=15.0,
        )
    ]
    save_patterns("bgl", "sample", patterns)
    save_models(config.output_path("bgl", "sample", "early_warnings.json"), [])

    # Empty confirmed + no recent events on R99 -> []
    assert predict_failures(
        "bgl", "sample",
        as_of=datetime(2005, 6, 2, 15, 0, tzinfo=timezone.utc),
        confirmed=[],
    ) == []

    confirmed = [
        Anomaly(
            anomaly_id="bgl:rate_spike:R02:20050602T1015",
            dataset="bgl",
            component="R02",
            detector=DetectorType.RATE_SPIKE,
            window_start=datetime(2005, 6, 2, 10, 15, tzinfo=timezone.utc),
            window_end=datetime(2005, 6, 2, 10, 20, tzinfo=timezone.utc),
            metric_name="error_count",
            observed=12.0,
            expected=1.0,
            score=7.5,
            severity=Severity.HIGH,
            summary="R02 error spike",
            evidence=[
                EvidenceRef(
                    event_id="bgl:103",
                    timestamp=datetime(2005, 6, 2, 10, 18, tzinfo=timezone.utc),
                    component="R02",
                    template_id="B",
                    level="ERROR",
                    snippet="error burst",
                )
            ],
        )
    ]
    incidents = [
        CorrelatedIncident(
            incident_id="inc:bgl:20050602T1015:1",
            dataset="bgl",
            start=datetime(2005, 6, 2, 10, 15, tzinfo=timezone.utc),
            end=datetime(2005, 6, 2, 10, 20, tzinfo=timezone.utc),
            components=["R02"],
            anomaly_ids=["bgl:rate_spike:R02:20050602T1015"],
        )
    ]

    preds = predict_failures("bgl", "sample", as_of=as_of, confirmed=confirmed, incidents=incidents)
    assert len(preds) == 1
    p = preds[0]
    assert isinstance(p, Prediction)
    assert p.component == "R02"
    assert p.risk_score >= 0.66
    assert p.risk_level == RiskLevel.HIGH
    assert p.matched_pattern is not None
    assert p.matched_pattern.steps_matched == 2
    assert p.incident_id == "inc:bgl:20050602T1015:1"
    assert p.ttf_minutes is not None
    assert p.ttf_lower_minutes is not None
    assert p.ttf_upper_minutes is not None
    assert 0.0 <= p.ttf_lower_minutes <= p.ttf_minutes <= p.ttf_upper_minutes
    assert p.interval_confidence == pytest.approx(0.9)
    assert "range)" in p.explanation
    assert [e.event_id for e in p.evidence] == ["bgl:101", "bgl:102", "bgl:103"]

    out_p = save_models(config.output_path("bgl", "sample", "predictions.json"), preds)
    assert len(load_models(out_p, Prediction)) == 1


def test_component_health_status_rules_and_roundtrip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proc_dir = tmp_path / "data" / "processed"
    out_dir = tmp_path / "outputs"
    ds_dir = proc_dir / "sample" / "bgl"
    ds_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(config, "PROCESSED_DIR", proc_dir)
    monkeypatch.setattr(config, "OUTPUT_DIR", out_dir)
    store.clear_cache()

    pd.DataFrame(
        {
            "window_start": pd.Timestamp("2005-06-02 10:00+00:00"),
            "component": ["R01", "R02", "R03", "R04", "R05"],
        }
    ).to_parquet(ds_dir / "metrics.parquet", index=False)

    as_of = datetime(2005, 6, 2, 10, 30, tzinfo=timezone.utc)
    anoms = [
        Anomaly(
            anomaly_id=f"bgl:rate_spike:{comp}:20050602T1015",
            dataset="bgl",
            component=comp,
            detector=DetectorType.RATE_SPIKE,
            window_start=datetime(2005, 6, 2, 10, 15, tzinfo=timezone.utc),
            window_end=datetime(2005, 6, 2, 10, 20, tzinfo=timezone.utc),
            metric_name="error_count",
            observed=10.0,
            expected=1.0,
            score=7.0,
            severity=Severity.HIGH,
            summary=f"{comp} spike",
        )
        for comp in ("R01", "R02", "R03", "R04")
    ]
    trials = [
        TrialResult(
            anomaly_id="bgl:rate_spike:R01:20050602T1015",
            verdict=Verdict.CONFIRMED, confidence=0.9, real_score=0.9, checks=[], prosecution=[], defense=[], rationale="ok"
        ),
        TrialResult(
            anomaly_id="bgl:rate_spike:R02:20050602T1015",
            verdict=Verdict.CONFIRMED, confidence=0.8, real_score=0.8, checks=[], prosecution=[], defense=[], rationale="ok"
        ),
        TrialResult(
            anomaly_id="bgl:rate_spike:R03:20050602T1015",
            verdict=Verdict.CONFIRMED, confidence=0.7, real_score=0.7, checks=[], prosecution=[], defense=[], rationale="ok"
        ),
        TrialResult(
            anomaly_id="bgl:rate_spike:R04:20050602T1015",
            verdict=Verdict.DISMISSED, confidence=0.8, real_score=0.2, checks=[], prosecution=[], defense=[], rationale="ok"
        ),
    ]
    preds = [
        Prediction(
            prediction_id="pred:bgl:R01:20050602T1030",
            dataset="bgl", component="R01", as_of=as_of,
            risk_score=0.75, risk_level=RiskLevel.HIGH,
            ttf_minutes=15.0, ttf_lower_minutes=5.0, ttf_upper_minutes=30.0,
            explanation="R01 high risk within horizon",
        ),
        Prediction(
            prediction_id="pred:bgl:R02:20050602T1030",
            dataset="bgl", component="R02", as_of=as_of,
            risk_score=0.45, risk_level=RiskLevel.MEDIUM,
            ttf_minutes=20.0, ttf_lower_minutes=10.0, ttf_upper_minutes=35.0,
            explanation="R02 medium risk",
        ),
    ]

    tiles = component_health("bgl", "sample", as_of=as_of, anomalies=anoms, trials=trials, predictions=preds)
    by_comp = {t.component: t for t in tiles}
    assert by_comp["R01"].status == "critical"   # risk >= 0.66 and ttf_upper <= 60
    assert by_comp["R02"].status == "at_risk"    # risk >= 0.33
    assert by_comp["R03"].status == "watch"      # confirmed anomaly, no pred
    assert by_comp["R04"].status == "healthy"    # dismissed, no pred
    assert by_comp["R05"].status == "healthy"    # quiet padding (< 12 tiles)

    out_h = save_models(config.output_path("bgl", "sample", "health.json"), tiles)
    assert len(load_models(out_h, ComponentHealth)) == 5
