"""Time-to-failure feature engineering and conformal forecasting for Oracle (Person 2, Day 2)."""
from __future__ import annotations

from datetime import datetime, timedelta
import math

import numpy as np
import pandas as pd

from logpulse import config
from logpulse.agents.oracle.patterns import FailurePattern, load_patterns
from logpulse.agents.sentinel.agent import load_or_fit_models
from logpulse.agents.sentinel.baseline import Baseline, expected
from logpulse.agents.sentinel.detectors import (
    _effective_z,
    detect_corrected_error_trend,
    detect_latency_spikes,
    detect_rate_spikes,
    detect_sequence_surprise,
)
from logpulse.config import LOOKBACK_MINUTES, output_path
from logpulse.contracts import Anomaly, EarlyWarning, PatternMatch
from logpulse.data import store
from logpulse.io import load_models

FEATURE_NAMES: tuple[str, ...] = (
    "pattern_steps_matched",
    "pattern_progress",
    "pattern_failure_rate",
    "pattern_median_lead",
    "event_count",
    "error_count",
    "fatal_count",
    "error_count_z",
    "new_template_count",
    "corrected_error_count",
    "corrected_error_slope",
    "active_warning_count",
    "latency_p95_s",
)

_DEFAULT_REPLAY_STEP = {"bgl": "5min", "openstack": "1min"}
_NS_PER_MIN = 60 * 1_000_000_000


def _to_utc_datetime(ts: object) -> datetime:
    parsed = pd.Timestamp(ts)
    if parsed.tzinfo is None:
        parsed = parsed.tz_localize("UTC")
    else:
        parsed = parsed.tz_convert("UTC")
    return parsed.to_pydatetime()


def _replay_step(dataset: str) -> str:
    step_map = getattr(config, "REPLAY_STEP", _DEFAULT_REPLAY_STEP)
    return step_map.get(dataset, "5min")


def _clean_float(val: object) -> float:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return 0.0
    return 0.0 if (math.isnan(f) or math.isinf(f)) else f


def _least_squares_slope(ts_ns: np.ndarray, values: np.ndarray) -> float:
    if len(values) < 2:
        return 0.0
    if np.all(values == values[0]):
        return 0.0
    x = (ts_ns - ts_ns[0]).astype(float) / _NS_PER_MIN
    if np.all(x == x[0]):
        return 0.0
    slope = np.polyfit(x, values.astype(float), 1)[0]
    return _clean_float(slope)


def _features_from_slice(
    component: str,
    win_df: pd.DataFrame,
    match: PatternMatch | None,
    pattern: FailurePattern | None,
    active_warnings: int,
    baseline: Baseline,
) -> dict[str, float]:
    steps_matched = float(match.steps_matched) if match is not None else 0.0
    step_total = max(1, len(match.steps)) if match is not None else 1
    progress = float(steps_matched / step_total) if match is not None else 0.0
    fail_rate = float(match.historical_failure_rate) if match is not None else 0.0
    median_lead = float(pattern.median_lead_minutes) if pattern is not None else 0.0

    if win_df.empty:
        return {
            "pattern_steps_matched": steps_matched,
            "pattern_progress": progress,
            "pattern_failure_rate": fail_rate,
            "pattern_median_lead": median_lead,
            "event_count": 0.0,
            "error_count": 0.0,
            "fatal_count": 0.0,
            "error_count_z": 0.0,
            "new_template_count": 0.0,
            "corrected_error_count": 0.0,
            "corrected_error_slope": 0.0,
            "active_warning_count": float(active_warnings),
            "latency_p95_s": 0.0,
        }

    event_count = _clean_float(win_df["event_count"].sum()) if "event_count" in win_df else 0.0
    error_count = _clean_float(win_df["error_count"].sum()) if "error_count" in win_df else 0.0
    fatal_count = _clean_float(win_df["fatal_count"].sum()) if "fatal_count" in win_df else 0.0
    new_tpl_count = _clean_float(win_df["new_template_count"].sum()) if "new_template_count" in win_df else 0.0
    ce_count = _clean_float(win_df["corrected_error_count"].sum()) if "corrected_error_count" in win_df else 0.0

    err_z = 0.0
    if "error_count" in win_df and "window_start" in win_df:
        z_vals: list[float] = []
        for ws_val, ec_val in zip(win_df["window_start"], win_df["error_count"]):
            med, mad = expected(baseline, component, "error_count", _to_utc_datetime(ws_val))
            z_vals.append(_effective_z(_clean_float(ec_val), med, mad, "error_count"))
        if z_vals:
            err_z = max(z_vals)

    ce_slope = 0.0
    if "corrected_error_count" in win_df and "window_start" in win_df and len(win_df) >= 2:
        ws_sorted = win_df.sort_values("window_start")
        ts_ns = pd.to_datetime(ws_sorted["window_start"], utc=True).astype("int64").to_numpy()
        ce_vals = pd.to_numeric(ws_sorted["corrected_error_count"], errors="coerce").fillna(0.0).to_numpy()
        ce_slope = _least_squares_slope(ts_ns, ce_vals)

    lat_val = 0.0
    if "latency_p95_s" in win_df:
        valid_lat = pd.to_numeric(win_df["latency_p95_s"], errors="coerce").dropna()
        if not valid_lat.empty:
            lat_val = _clean_float(valid_lat.mean())

    return {
        "pattern_steps_matched": _clean_float(steps_matched),
        "pattern_progress": _clean_float(progress),
        "pattern_failure_rate": _clean_float(fail_rate),
        "pattern_median_lead": _clean_float(median_lead),
        "event_count": event_count,
        "error_count": error_count,
        "fatal_count": fatal_count,
        "error_count_z": _clean_float(err_z),
        "new_template_count": new_tpl_count,
        "corrected_error_count": ce_count,
        "corrected_error_slope": ce_slope,
        "active_warning_count": _clean_float(active_warnings),
        "latency_p95_s": lat_val,
    }


def build_features(
    component: str,
    as_of: datetime,
    metrics: pd.DataFrame,
    match: PatternMatch | None,
    pattern: FailurePattern | None,
    active_warnings: int,
    baseline: Baseline,
) -> dict[str, float]:
    """Build the feature dict with exactly ``FEATURE_NAMES`` for ``component`` at ``as_of``."""
    as_of_utc = _to_utc_datetime(as_of)
    lookback_min = LOOKBACK_MINUTES.get(baseline.dataset, 60)
    win_start = pd.Timestamp(as_of_utc - timedelta(minutes=lookback_min))
    win_end = pd.Timestamp(as_of_utc)

    if metrics.empty:
        win_df = metrics
    else:
        mask = pd.Series(True, index=metrics.index)
        if "component" in metrics.columns:
            mask &= metrics["component"].astype(str) == component
        if "window_start" in metrics.columns:
            ws = pd.to_datetime(metrics["window_start"], utc=True)
            mask &= (ws >= win_start) & (ws < win_end)
        win_df = metrics.loc[mask]

    return _features_from_slice(
        component=component,
        win_df=win_df,
        match=match,
        pattern=pattern,
        active_warnings=active_warnings,
        baseline=baseline,
    )


def _match_best_on_tids(
    tids: np.ndarray,
    patterns: list[FailurePattern],
    min_steps: int = 2,
) -> tuple[PatternMatch | None, FailurePattern | None]:
    if len(tids) == 0 or not patterns:
        return None, None

    best_rank: tuple[float, int, int] | None = None
    best_pm: PatternMatch | None = None
    best_pat: FailurePattern | None = None

    for pat in patterns:
        if not pat.steps:
            continue
        req = min_steps if len(pat.steps) >= 2 else 1
        if len(pat.steps) < req:
            continue
        stage = 0
        target_len = len(pat.steps)
        for tid in tids:
            if tid == pat.steps[stage]:
                stage += 1
                if stage == target_len:
                    break
        if stage < req:
            continue
        rank = (float(pat.failure_rate * stage / target_len), stage, pat.support)
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_pm = PatternMatch(
                pattern_id=pat.pattern_id,
                steps=list(pat.steps),
                steps_matched=stage,
                historical_failure_rate=pat.failure_rate,
                support=pat.support,
            )
            best_pat = pat

    return best_pm, best_pat


def _warning_anomaly_times_by_comp(
    dataset: str,
    metrics_train: pd.DataFrame,
    events_train: pd.DataFrame,
    baseline: Baseline,
    ngram_model,
    warnings: list[EarlyWarning],
) -> dict[str, np.ndarray]:
    cands: list[Anomaly] = []
    if not metrics_train.empty:
        cands.extend(detect_rate_spikes(metrics_train, baseline))
        if dataset == "bgl":
            cands.extend(detect_corrected_error_trend(metrics_train, baseline))
        elif dataset == "openstack":
            cands.extend(detect_latency_spikes(metrics_train, baseline))
    if not events_train.empty:
        cands.extend(detect_sequence_surprise(events_train, ngram_model, threshold=ngram_model.threshold))

    if warnings:
        sig_keys = {(w.detector, w.metric_name) for w in warnings if w.metric_name}
        tpl_keys = {w.template_id for w in warnings if w.template_id}
        filtered = [
            a for a in cands
            if (a.detector, a.metric_name) in sig_keys
            or any(t in tpl_keys for t in a.template_ids)
        ]
    else:
        filtered = cands

    by_comp: dict[str, list[int]] = {}
    for a in filtered:
        ts_ns = int(pd.Timestamp(_to_utc_datetime(a.window_start)).value)
        by_comp.setdefault(a.component, []).append(ts_ns)

    return {comp: np.sort(np.array(vals, dtype=np.int64)) for comp, vals in by_comp.items()}


def build_training_set(
    dataset: str,
    source: str,
    step: str | None = None,
) -> tuple[pd.DataFrame, np.ndarray, pd.Series]:
    """Build ``(X, y_minutes, sample_times)`` from train-period incidents for TTF modeling."""
    split = store.load_split(dataset, source)
    train_end = _to_utc_datetime(split["train_end"])

    incidents = store.load_incidents(dataset, source)
    if incidents.empty:
        return pd.DataFrame(columns=list(FEATURE_NAMES)), np.empty(0, dtype=float), pd.Series(dtype="datetime64[ns, UTC]")

    inc = incidents.copy()
    inc["start_ts"] = pd.to_datetime(inc["start_ts"], utc=True)
    inc_train = inc.loc[inc["start_ts"] < pd.Timestamp(train_end)].sort_values("start_ts")
    if inc_train.empty:
        return pd.DataFrame(columns=list(FEATURE_NAMES)), np.empty(0, dtype=float), pd.Series(dtype="datetime64[ns, UTC]")

    metrics_train = store.load_metrics(dataset, source, end=train_end)
    events_train = store.load_events(dataset, source, end=train_end)
    patterns = load_patterns(dataset, source)
    warnings = load_models(output_path(dataset, source, "early_warnings.json"), EarlyWarning)
    baseline, ngram = load_or_fit_models(dataset, source)

    lookback_min = LOOKBACK_MINUTES[dataset]
    lookback_ns = int(lookback_min * _NS_PER_MIN)
    step_td = pd.Timedelta(step or _replay_step(dataset))
    step_min = max(1.0, step_td.total_seconds() / 60.0)
    n_offsets = max(1, int(lookback_min // step_min))

    # Pre-index metrics and candidate-pattern events by component for fast slicing
    metrics_by_comp: dict[str, tuple[np.ndarray, pd.DataFrame]] = {}
    if not metrics_train.empty:
        m_sorted = metrics_train.copy()
        m_sorted["window_start"] = pd.to_datetime(m_sorted["window_start"], utc=True)
        m_sorted = m_sorted.sort_values("window_start")
        for comp, grp in m_sorted.groupby("component", sort=False):
            metrics_by_comp[str(comp)] = (
                grp["window_start"].astype("int64").to_numpy(),
                grp,
            )

    events_by_comp: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    pat_vocab = {t for p in patterns for t in p.steps}
    if not events_train.empty and pat_vocab:
        ev_sub = events_train.loc[events_train["template_id"].astype(str).isin(pat_vocab), ["component", "timestamp", "template_id"]].copy()
        if not ev_sub.empty:
            ev_sub["timestamp"] = pd.to_datetime(ev_sub["timestamp"], utc=True)
            ev_sub = ev_sub.sort_values("timestamp")
            for comp, grp in ev_sub.groupby("component", sort=False):
                events_by_comp[str(comp)] = (
                    grp["timestamp"].astype("int64").to_numpy(),
                    grp["template_id"].astype(str).to_numpy(),
                )

    warn_times_by_comp = _warning_anomaly_times_by_comp(
        dataset, metrics_train, events_train, baseline, ngram, warnings
    )

    feature_rows: list[dict[str, float]] = []
    targets: list[float] = []
    sample_times: list[pd.Timestamp] = []

    fallback_rows: list[tuple[dict[str, float], float, pd.Timestamp]] = []

    for row in inc_train.itertuples(index=False):
        comp = str(getattr(row, "component"))
        inc_start = pd.Timestamp(getattr(row, "start_ts"))
        inc_start_ns = int(inc_start.value)

        m_entry = metrics_by_comp.get(comp)
        e_entry = events_by_comp.get(comp)
        w_arr = warn_times_by_comp.get(comp)

        for k in range(1, n_offsets + 1):
            as_of_ts = inc_start - pd.Timedelta(minutes=k * step_min)
            as_of_ns = int(as_of_ts.value)
            lo_ns = as_of_ns - lookback_ns

            if m_entry is not None:
                m_ts_arr, m_df = m_entry
                m_lo = int(m_ts_arr.searchsorted(lo_ns, side="left"))
                m_hi = int(m_ts_arr.searchsorted(as_of_ns, side="left"))
                win_df = m_df.iloc[m_lo:m_hi]
            else:
                win_df = metrics_train.iloc[0:0]

            if e_entry is not None:
                e_ts_arr, e_tids = e_entry
                e_lo = int(e_ts_arr.searchsorted(lo_ns, side="left"))
                e_hi = int(e_ts_arr.searchsorted(as_of_ns, side="left"))
                tids_slice = e_tids[e_lo:e_hi]
            else:
                tids_slice = np.empty(0, dtype=str)

            match, pat = _match_best_on_tids(tids_slice, patterns)
            if w_arr is not None:
                w_lo = int(w_arr.searchsorted(lo_ns, side="left"))
                w_hi = int(w_arr.searchsorted(as_of_ns, side="left"))
                n_warn = int(w_hi - w_lo)
            else:
                n_warn = 0

            feats = _features_from_slice(
                component=comp,
                win_df=win_df,
                match=match,
                pattern=pat,
                active_warnings=n_warn,
                baseline=baseline,
            )
            lead_min = float((inc_start_ns - as_of_ns) / _NS_PER_MIN)
            fallback_rows.append((feats, lead_min, as_of_ts))
            if feats["event_count"] > 0 or feats["pattern_steps_matched"] > 0 or n_warn > 0:
                feature_rows.append(feats)
                targets.append(lead_min)
                sample_times.append(as_of_ts)

    if len(feature_rows) < 5 and fallback_rows:
        feature_rows = [r[0] for r in fallback_rows]
        targets = [r[1] for r in fallback_rows]
        sample_times = [r[2] for r in fallback_rows]

    if not feature_rows:
        return pd.DataFrame(columns=list(FEATURE_NAMES)), np.empty(0, dtype=float), pd.Series(dtype="datetime64[ns, UTC]")

    X = pd.DataFrame(feature_rows, columns=list(FEATURE_NAMES))
    y = np.array(targets, dtype=float)
    t = pd.Series(pd.to_datetime(sample_times, utc=True), name="timestamp")

    order = np.argsort(t.astype("int64").to_numpy())
    X = X.iloc[order].reset_index(drop=True)
    y = y[order]
    t = t.iloc[order].reset_index(drop=True)
    return X, y, t
