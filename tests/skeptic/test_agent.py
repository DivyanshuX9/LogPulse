"""Phase 6 tests: skeptic_review, split_by_verdict, run_skeptic (including retries), and CLI."""
from __future__ import annotations

import pandas as pd
import pytest

import logpulse.agents.skeptic.agent as agent_mod
from logpulse.agents.skeptic.agent import (
    RETRY_DEFENSE_NOTE,
    main,
    run_skeptic,
    skeptic_review,
    split_by_verdict,
    summarize_false_alarms_removed,
)
from logpulse.agents.skeptic.checks import build_benign_templates
from logpulse.agents.skeptic.trial import TrialContext, put_on_trial
from logpulse.contracts import DetectorType, PipelineState, TrialResult, Verdict
from logpulse.io import load_models, save_json, save_models

from . import fixtures as fx


@pytest.fixture(scope="module")
def toy_ctx() -> TrialContext:
    metrics = fx.make_toy_metrics()
    templates = fx.make_toy_templates()
    incidents_train = fx.make_toy_incidents()
    events_train = fx.make_toy_events()
    anomalies = fx.make_toy_anomalies()
    benign = set(build_benign_templates(events_train, templates, incidents_train, fx.LOOKBACK))
    return TrialContext(
        metrics=metrics,
        templates=templates,
        incidents_train=incidents_train,
        all_anomalies=anomalies,
        benign_templates=benign,
        lookback_minutes=fx.LOOKBACK,
        train_end=fx.toy_train_end(),
        events_train=events_train,
    )


def test_skeptic_review_and_split_by_verdict(toy_ctx):
    assert skeptic_review([], "bgl", "sample", use_llm=False) == []

    anomalies = fx.make_toy_anomalies()
    roles = fx.toy_anomalies_by_role()
    trials = skeptic_review(anomalies, "bgl", "sample", use_llm=False, ctx=toy_ctx)
    assert [t.verdict for t in trials] == [
        Verdict.CONFIRMED,
        Verdict.DISMISSED,
        Verdict.NEEDS_MORE_EVIDENCE,
    ]

    confirmed, needs_evidence, dismissed = split_by_verdict(anomalies, trials)
    assert [a.anomaly_id for a in confirmed] == [roles["real_spike"].anomaly_id]
    assert [a.anomaly_id for a in needs_evidence] == [roles["blip"].anomaly_id]
    assert [a.anomaly_id for a in dismissed] == [roles["daily_spike"].anomaly_id]


def test_run_skeptic_first_pass_and_retry_dismisses_still_undecided(monkeypatch, toy_ctx):
    anomalies = fx.make_toy_anomalies()
    roles = fx.toy_anomalies_by_role()

    # Pass 1 (retry_count = 0)
    state_pass1: PipelineState = {
        "dataset": "bgl",
        "source": "sample",
        "anomalies": anomalies,
        "retry_count": 0,
    }
    out1 = run_skeptic(state_pass1, ctx=toy_ctx, use_llm=False)
    assert set(out1) == {"trials", "confirmed", "needs_evidence"}
    assert [a.anomaly_id for a in out1["confirmed"]] == [roles["real_spike"].anomaly_id]
    assert [a.anomaly_id for a in out1["needs_evidence"]] == [roles["blip"].anomaly_id]

    # Spy on put_on_trial to prove retry ONLY re-tries previously NEEDS_MORE_EVIDENCE anomalies
    retried_ids: list[str] = []
    real_put = put_on_trial

    def spy_put(anom, ctx):
        retried_ids.append(anom.anomaly_id)
        return real_put(anom, ctx)

    monkeypatch.setattr(agent_mod, "put_on_trial", spy_put)

    # Pass 2 (retry_count = 1, no new corroboration found after widening)
    state_pass2: PipelineState = {
        **state_pass1,
        **out1,
        "retry_count": 1,
    }
    out2 = run_skeptic(state_pass2, ctx=toy_ctx, use_llm=False)

    assert retried_ids == [roles["blip"].anomaly_id], "only NEEDS_MORE_EVIDENCE should be re-tried"
    assert out2["needs_evidence"] == []
    assert [a.anomaly_id for a in out2["confirmed"]] == [roles["real_spike"].anomaly_id]
    assert len(out2["trials"]) == 3

    trial_by_id = {t.anomaly_id: t for t in out2["trials"]}
    assert trial_by_id[roles["real_spike"].anomaly_id].verdict == Verdict.CONFIRMED
    assert trial_by_id[roles["daily_spike"].anomaly_id].verdict == Verdict.DISMISSED

    blip_trial = trial_by_id[roles["blip"].anomaly_id]
    assert blip_trial.verdict == Verdict.DISMISSED
    assert RETRY_DEFENSE_NOTE in blip_trial.defense
    assert RETRY_DEFENSE_NOTE in blip_trial.rationale


def test_run_skeptic_retry_confirms_when_widening_uncovers_corroboration(toy_ctx):
    anomalies = fx.make_toy_anomalies()
    roles = fx.toy_anomalies_by_role()

    state1: PipelineState = {
        "dataset": "bgl",
        "source": "sample",
        "anomalies": anomalies,
        "retry_count": 0,
    }
    out1 = run_skeptic(state1, ctx=toy_ctx, use_llm=False)
    assert [a.anomaly_id for a in out1["needs_evidence"]] == [roles["blip"].anomaly_id]

    # Simulate Sentinel widening its scan window and discovering an earlier anomaly on R00
    # 10 minutes before blip (within ±15 min corroboration window!)
    blip = roles["blip"]
    earlier_ts = pd.Timestamp(blip.window_start) - pd.Timedelta("10min")
    widened_neighbour = blip.model_copy(
        update={
            "anomaly_id": "bgl:new_template:R00:20050607T1950",
            "component": "R00",
            "detector": DetectorType.NEW_TEMPLATE,
            "window_start": earlier_ts.to_pydatetime(),
            "window_end": (earlier_ts + fx.WINDOW).to_pydatetime(),
        }
    )
    widened_anomalies = [widened_neighbour, *anomalies]

    state2: PipelineState = {
        **state1,
        **out1,
        "anomalies": widened_anomalies,
        "retry_count": 1,
    }
    out2 = run_skeptic(state2, ctx=toy_ctx, use_llm=False)

    assert out2["needs_evidence"] == []
    assert [a.anomaly_id for a in out2["confirmed"]] == [
        roles["real_spike"].anomaly_id,
        roles["blip"].anomaly_id,
    ]
    assert len(out2["trials"]) == 3  # background widened_neighbour was context, not a Pass-1 trial
    trial_by_id = {t.anomaly_id: t for t in out2["trials"]}
    assert trial_by_id[roles["blip"].anomaly_id].verdict == Verdict.CONFIRMED


def test_summarize_false_alarms_removed_and_cli_end_to_end(tmp_path, monkeypatch, capsys):
    import logpulse.config as cfg_mod
    import logpulse.agents.skeptic.trial as trial_mod

    proc_root = tmp_path / "processed"
    out_root = tmp_path / "outputs"
    monkeypatch.setattr(cfg_mod, "PROCESSED_DIR", proc_root)
    monkeypatch.setattr(cfg_mod, "OUTPUT_DIR", out_root)
    monkeypatch.setattr(trial_mod, "_try_store", lambda: None)

    ds_proc = proc_root / "sample" / "bgl"
    ds_out = out_root / "sample" / "bgl"
    ds_proc.mkdir(parents=True)
    ds_out.mkdir(parents=True)

    fx.make_toy_metrics().to_parquet(ds_proc / "metrics.parquet", index=False)
    fx.make_toy_templates().to_parquet(ds_proc / "templates.parquet", index=False)
    fx.make_toy_events().to_parquet(ds_proc / "events.parquet", index=False)
    fx.make_toy_incidents().to_parquet(ds_proc / "incidents.parquet", index=False)
    save_json(ds_proc / "split.json", fx.make_toy_split())

    anomalies = fx.make_toy_anomalies()
    save_models(ds_out / "anomalies.json", anomalies)

    main(["--dataset", "bgl", "--source", "sample", "--no-llm"])
    captured = capsys.readouterr().out

    trials_file = ds_out / "trials.json"
    assert trials_file.exists()
    trials = load_models(trials_file, TrialResult)
    assert len(trials) == 3
    assert "CONFIRMED=1" in captured
    assert "NEEDS_MORE_EVIDENCE=1" in captured
    assert "DISMISSED=1" in captured
    assert "100.0% of those were indeed false alarms" in captured

    stats = summarize_false_alarms_removed(
        anomalies, trials, fx.make_toy_incidents(), fx.LOOKBACK
    )
    assert stats["dismissed_count"] == 1
    assert stats["true_false_alarm_share"] == 1.0
