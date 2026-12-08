"""The web dashboard's Demo mode reads web/public/demo/{source}/{dataset}/*.json when the API is down.

Every fixture must parse as the same contract model the API serves, so the UI behaves identically in Live and
Demo mode, and no fixture may leak a raw IP address (evidence is always redacted).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from logpulse.contracts import (Anomaly, CorrelatedIncident, EarlyWarning, Prediction, Recommendation, RouteDecision,
                                TrialResult)
from logpulse.data.day2_contracts import DemoScenario, ReplayFrame, Scorecard

DEMO = Path(__file__).resolve().parents[2] / "web" / "public" / "demo"
SCOPES = sorted(p for p in DEMO.glob("*/*") if p.is_dir())
LISTS = {"anomalies": Anomaly, "trials": TrialResult, "early_warnings": EarlyWarning, "route_log": RouteDecision,
         "incidents": CorrelatedIncident, "predictions": Prediction, "recommendations": Recommendation,
         "replay": ReplayFrame, "backtest_predictions": Prediction}
SINGLES = {"demo_scenario": DemoScenario, "scorecard": Scorecard}
# Day 2 models P4 adds in D0 (not in contracts.py on this branch yet): check the keys the UI reads.
KEYS = {"health": {"component", "status", "risk_score", "risk_level", "summary"},
        "failure_patterns": {"pattern_id", "steps", "step_labels", "support", "failure_rate", "median_lead_minutes"},
        "evidence_graphs": {"nodes", "edges"}}
IPV4 = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")

pytestmark = pytest.mark.skipif(not SCOPES, reason="no demo fixtures (run scripts/p1_make_demo_data.py)")


@pytest.mark.parametrize("scope", SCOPES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_fixtures_match_contracts(scope: Path):
    for name, model in LISTS.items():
        path = scope / f"{name}.json"
        assert path.exists(), f"missing {path.name}"
        for item in json.loads(path.read_text(encoding="utf-8")):
            model.model_validate(item)
    for name, model in SINGLES.items():
        model.model_validate(json.loads((scope / f"{name}.json").read_text(encoding="utf-8")))
    for name, keys in KEYS.items():
        for item in json.loads((scope / f"{name}.json").read_text(encoding="utf-8")):
            assert keys <= set(item), f"{name}.json item missing {keys - set(item)}"
    assert (scope / "report.md").read_text(encoding="utf-8").startswith("# ")


@pytest.mark.parametrize("scope", SCOPES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_no_raw_ip_addresses(scope: Path):
    leaks = {}
    for path in scope.iterdir():
        found = {ip for ip in IPV4.findall(path.read_text(encoding="utf-8"))
                 if all(0 <= int(part) <= 255 for part in ip.split("."))}
        if found:
            leaks[path.name] = sorted(found)[:5]
    assert not leaks, f"raw IPs in demo fixtures: {leaks}"
