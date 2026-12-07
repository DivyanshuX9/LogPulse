"""Replay agent output from disk while teammates' implementations are pending."""
from datetime import timedelta

from logpulse.config import MAX_EVIDENCE_RETRIES, output_path
from logpulse.contracts import Anomaly, PipelineState, RouteDecision, TrialResult, Verdict
from logpulse.io import load_models


def stub_run_sentinel(state: PipelineState) -> dict:
    widen = timedelta(minutes=state["retry_count"] * state["lookback_minutes"])
    start = state["window_start"] - widen
    end = state["window_end"]
    path = output_path(state["dataset"], state["source"], "anomalies.json")
    return {"anomalies": [
        anomaly for anomaly in load_models(path, Anomaly)
        if anomaly.window_start < end and anomaly.window_end > start
    ]}


def stub_run_skeptic(state: PipelineState) -> dict:
    path = output_path(state["dataset"], state["source"], "trials.json")
    verdicts = {trial.anomaly_id: trial for trial in load_models(path, TrialResult)}
    anomalies = state["anomalies"]
    trials = [verdicts[a.anomaly_id] for a in anomalies if a.anomaly_id in verdicts]
    return {
        "trials": trials,
        "confirmed": [a for a in anomalies
                      if a.anomaly_id in verdicts and verdicts[a.anomaly_id].verdict == Verdict.CONFIRMED],
        "needs_evidence": [a for a in anomalies
                           if a.anomaly_id not in verdicts
                           or verdicts[a.anomaly_id].verdict == Verdict.NEEDS_MORE_EVIDENCE],
    }


def stub_run_oracle(state: PipelineState) -> dict:
    return {"incidents": [], "predictions": []}


def stub_advisor_recommend(state: PipelineState) -> dict:
    return {"recommendations": []}


def stub_advisor_route(state: PipelineState) -> dict:
    retries = state["retry_count"]
    if state["needs_evidence"] and retries < MAX_EVIDENCE_RETRIES:
        next_node, reason = "sentinel", "Alerts need more evidence; widen the window."
        retries += 1
    elif state["confirmed"]:
        next_node, reason = "oracle", "Confirmed alerts are ready for correlation."
    else:
        next_node, reason = "end", "No alerts were confirmed."
    return {
        "retry_count": retries,
        "route_log": [RouteDecision(at_node="advisor_route", next_node=next_node, reason=reason)],
    }


def stub_route_after_skeptic(state: PipelineState) -> str:
    return state["route_log"][-1].next_node
