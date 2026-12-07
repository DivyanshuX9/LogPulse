"""Run the monitoring graph and write its output artifacts."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from typing import cast

from logpulse.config import DATASETS, DEFAULT_SOURCE, SOURCES, output_path, processed_path
from logpulse.contracts import (
    Anomaly, CorrelatedIncident, PipelineState, Prediction, Recommendation, TrialResult,
)
from logpulse.graph import nodes, stubs
from logpulse.graph.builder import build_monitoring_graph
from logpulse.graph.state import initial_state
from logpulse.io import load_json, save_models


def run_monitoring(
    dataset: str, source: str, start: datetime | None = None, end: datetime | None = None,
) -> PipelineState:
    if dataset not in DATASETS or source not in SOURCES:
        raise ValueError(f"Unsupported dataset/source: {dataset}/{source}")
    if start is None or end is None:
        split_path = processed_path(dataset, source, "split.json")
        split = load_json(split_path)
        if not isinstance(split, dict):
            raise ValueError(f"Expected a split object in {split_path}")
        if end is None:
            end = datetime.fromisoformat(split["end"])
        if start is None:
            train_end = datetime.fromisoformat(split["train_end"])
            start = max(train_end, end - timedelta(hours=24))

    initial = initial_state(dataset, source, start, end)
    result = cast(PipelineState, build_monitoring_graph().invoke(initial))
    save_models(output_path(dataset, source, "route_log.json"), result["route_log"])

    # Replay inputs can contain events outside this invocation's window.
    if nodes.run_sentinel is not stubs.stub_run_sentinel:
        anomalies: list[Anomaly] = result["anomalies"]
        save_models(output_path(dataset, source, "anomalies.json"), anomalies)
    if nodes.run_skeptic is not stubs.stub_run_skeptic:
        trials: list[TrialResult] = result["trials"]
        save_models(output_path(dataset, source, "trials.json"), trials)
    if nodes.run_oracle is not stubs.stub_run_oracle:
        incidents: list[CorrelatedIncident] = result["incidents"]
        predictions: list[Prediction] = result["predictions"]
        save_models(output_path(dataset, source, "incidents.json"), incidents)
        save_models(output_path(dataset, source, "predictions.json"), predictions)
    if nodes.advisor_recommend is not stubs.stub_advisor_recommend:
        recommendations: list[Recommendation] = result["recommendations"]
        save_models(output_path(dataset, source, "recommendations.json"), recommendations)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--source", choices=SOURCES, default=DEFAULT_SOURCE)
    parser.add_argument("--start", type=datetime.fromisoformat, help="ISO timestamp with timezone")
    parser.add_argument("--end", type=datetime.fromisoformat, help="ISO timestamp with timezone")
    args = parser.parse_args()
    try:
        result = run_monitoring(args.dataset, args.source, args.start, args.end)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    path = " -> ".join(decision.next_node for decision in result["route_log"])
    print(f"{len(result['anomalies'])} anomalies, {len(result['confirmed'])} confirmed; route: {path}")


if __name__ == "__main__":
    main()
