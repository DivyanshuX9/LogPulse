"""Time-travel replay (Person 1, Day 2). Phase 2: pick the demo incident; Phase 6 adds ``run_replay``.

    python -m logpulse.data.replay --dataset bgl --source sample --select-only   # -> demo_scenario.json

``select_demo_incident`` reads ground-truth incidents: allowed here because choosing *which* failure to replay is
evaluation, not detection. The agents never see this file's choice before they run.
"""
from __future__ import annotations

import argparse
import json
from datetime import timedelta
from typing import Optional

import pandas as pd

from logpulse import config
from logpulse.config import output_path
from logpulse.contracts import Anomaly, EarlyWarning, TrialResult, Verdict
from logpulse.data import store
from logpulse.data.day2_contracts import DemoScenario
from logpulse.data.evaluate import _ts, test_incidents
from logpulse.io import load_models, save_json

PRECURSOR_WINDOW = (45, 15)        # look for a precursor 45..15 min before the incident starts
QUIET_BEFORE_MINUTES = 60          # no other incident on the component in the hour before


def _confirmed_before(anoms: list[Anomaly], component: str, lo: pd.Timestamp, hi: pd.Timestamp) -> list[Anomaly]:
    return [a for a in anoms if str(a.component) == component and lo <= _ts(a.window_start) <= hi]


def _warning_lines(dataset: str, source: str, templates: set[str], component: str,
                   lo: pd.Timestamp, hi: pd.Timestamp) -> int:
    if not templates:
        return 0
    ev = store.load_events(dataset, source, start=lo, end=hi, components=[component])
    return int(ev["template_id"].astype(str).isin(templates).sum())


def select_demo_incident(dataset: str = "bgl", source: str = "sample", minutes_before: int = 60,
                         write: bool = True) -> Optional[DemoScenario]:
    """Choose the test-period incident that best shows an early prediction; writes ``demo_scenario.json``.

    Rules: (1) a CONFIRMED anomaly or an early-warning template on the same component 45–15 min before it starts,
    (2) no other incident on that component in the 60 min before; among those, the most ``alert_count``.
    Fallback: the largest test incident. Returns ``None`` if the test period has no incidents.
    """
    inc = test_incidents(dataset, source)
    if inc.empty:
        return None
    inc = inc.assign(start_utc=pd.to_datetime(inc["start_ts"], utc=True)).sort_values(
        ["alert_count", "start_utc"], ascending=[False, True])

    trials = {t.anomaly_id: t for t in load_models(output_path(dataset, source, "trials.json"), TrialResult)}
    anomalies = load_models(output_path(dataset, source, "anomalies.json"), Anomaly)
    covered = (min(_ts(a.window_start) for a in anomalies), max(_ts(a.window_end) for a in anomalies)) if anomalies else None
    confirmed = [a for a in anomalies
                 if (t := trials.get(a.anomaly_id)) is not None and Verdict(t.verdict) == Verdict.CONFIRMED]
    warn_templates = {w.template_id for w in load_models(output_path(dataset, source, "early_warnings.json"),
                                                         EarlyWarning) if w.template_id}
    all_inc = store.load_incidents(dataset, source)
    all_starts = pd.to_datetime(all_inc["start_ts"], utc=True)

    chosen, reason = None, ""
    far, near = PRECURSOR_WINDOW
    quiet_rows = []
    for r in inc.itertuples(index=False):
        comp, start = str(r.component), r.start_utc
        quiet_lo = start - pd.Timedelta(minutes=QUIET_BEFORE_MINUTES)
        others = (all_inc["component"].astype(str) == comp) & (all_starts >= quiet_lo) & (all_starts < start)
        if others.any():
            continue
        quiet_rows.append(r)
        lo, hi = start - pd.Timedelta(minutes=far), start - pd.Timedelta(minutes=near)
        pre = _confirmed_before(confirmed, comp, lo, hi)
        lines = 0 if pre else _warning_lines(dataset, source, warn_templates, comp, lo, hi)
        if pre or lines:
            chosen = r
            what = (f"{len(pre)} confirmed anomal{'y' if len(pre) == 1 else 'ies'}" if pre
                    else f"{lines} early-warning log line{'s' if lines != 1 else ''}")
            reason = (f"Test-period incident on {comp} ({int(r.alert_count)} alert lines) with {what} on the same "
                      f"component {near}–{far} min before it started and no other incident there in the hour "
                      f"before: a visible precursor the agents can forecast from.")
            break
    if chosen is None and covered:
        # Fallback 1: a quiet incident whose whole replay window the agents have analysed, so frames are not empty.
        lo_ok, hi_ok = covered
        inside = [r for r in quiet_rows if r.start_utc - pd.Timedelta(minutes=minutes_before) >= lo_ok
                  and r.start_utc <= hi_ok]
        if inside:
            chosen = inside[0]
            reason = (f"No test-period incident had a confirmed precursor {near}–{far} min ahead yet; showing the "
                      f"largest quiet incident inside the analysed span ({chosen.component}, "
                      f"{int(chosen.alert_count)} alert lines). Re-run after `logpulse analyze` covers the test period.")
    if chosen is None:
        # Fallback 2: the largest test incident.
        chosen = next(inc.iloc[[0]].itertuples(index=False))
        reason = (f"No test-period incident had a confirmed precursor {near}–{far} min ahead; showing the largest "
                  f"test incident ({chosen.component}, {int(chosen.alert_count)} alert lines).")

    start = chosen.start_utc.to_pydatetime()
    scen = DemoScenario(
        dataset=dataset, source=source, incident_id=str(chosen.incident_id), component=str(chosen.component),
        incident_start=start, replay_start=start - timedelta(minutes=minutes_before),
        replay_end=start + timedelta(minutes=10), reason=reason,
    )
    if write:
        save_json(output_path(dataset, source, "demo_scenario.json"), scen.model_dump(mode="json"))
    return scen


def main() -> None:
    ap = argparse.ArgumentParser(description="Pick the demo incident (and, from Phase 6, replay it)")
    ap.add_argument("--dataset", choices=config.DATASETS, default="bgl")
    ap.add_argument("--source", choices=config.SOURCES, default=config.DEFAULT_SOURCE)
    ap.add_argument("--minutes-before", type=int, default=60)
    ap.add_argument("--select-only", action="store_true", help="only write demo_scenario.json")
    args = ap.parse_args()
    scen = select_demo_incident(args.dataset, args.source, args.minutes_before)
    print(json.dumps(scen.model_dump(mode="json") if scen else None, indent=2))


if __name__ == "__main__":
    main()
