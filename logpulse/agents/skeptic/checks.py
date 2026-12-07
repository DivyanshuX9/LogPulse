"""Skeptic trial checks (Person 3).

Each check answers one question about a Sentinel anomaly and returns a ``CheckResult``.
``points_to_real=True`` means the check supports "this is a real problem";
``False`` means it supports the defence ("this is normal").

Phase 2 (this file so far):

* :func:`check_seasonality`: "Does this happen every day at this hour?"
* :func:`check_persistence`: "Is it a trend or a one-window blip?"

Rules (architecture section 1): checks only read ``metrics`` through the arguments they are
given, and never touch the ground-truth columns ``is_alert``, ``alert_type`` or
``alert_count`` (``LEAKY_COLUMNS``).

Both checks only look at the metric of the anomaly's own component. Weights below are the
defaults from the plan; Phase 5 moves them into ``weights.json``.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pandas as pd

from logpulse.config import WINDOW_BY_DATASET
from logpulse.contracts import LEAKY_COLUMNS, Anomaly, CheckResult

# --------------------------------------------------------------------------------------
# Defaults
# --------------------------------------------------------------------------------------

DEFAULT_CHECK_WEIGHTS = {
    "seasonality": 0.20,
    "historical_precedent": 0.30,
    "persistence": 0.20,
    "corroboration": 0.15,
    "known_benign": 0.15,
}

# Seasonality
SEASONALITY_MAX_DAYS = {"bgl": 14, "openstack": None}  # None = every earlier day available
SEASONALITY_MIN_DAYS = 3         # fewer comparable earlier days -> cannot judge seasonality
SEASONALITY_REAL_SHARE = 0.80    # real if the observed value beat the same hour on >= 80% of days

# Persistence
PERSISTENCE_WINDOW_COUNT = 3     # windows looked at on each side of the anomaly
PERSISTENCE_MIN_NEIGHBOURS = 2   # elevated neighbours (consecutive with the anomaly) needed
PERSISTENCE_Z = 3.0              # "above baseline" = at least this many robust sigmas above it

# Anomalies whose ``metric_name`` is not a metrics column are judged on a proxy column.
PROXY_METRICS = {"template": "new_template_count", "sequence": "event_count"}
DEFAULT_PROXY_METRIC = "event_count"


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------

def _ts(value) -> pd.Timestamp:
    """pandas UTC timestamp from a datetime (naive values are taken as UTC)."""
    t = pd.Timestamp(value)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _resolve_metric(anomaly: Anomaly, metrics: pd.DataFrame) -> tuple[str, bool]:
    """(column, is_proxy). Never returns a leaky column."""
    name = anomaly.metric_name
    if name in LEAKY_COLUMNS:
        raise ValueError(f"the Skeptic must not use ground-truth column {name!r}")
    if name in metrics.columns:
        return name, False
    column = PROXY_METRICS.get(name, DEFAULT_PROXY_METRIC)
    if column not in metrics.columns:
        raise KeyError(f"metrics has neither {name!r} nor the proxy column {column!r}")
    return column, True


def _component_series(metrics: pd.DataFrame, component: str, column: str) -> pd.Series:
    """Sorted float series of ``column`` for one component, indexed by ``window_start`` (UTC)."""
    m = metrics.loc[metrics["component"] == component, ["window_start", column]]
    s = pd.Series(m[column].astype(float).to_numpy(), index=pd.DatetimeIndex(m["window_start"]))
    if s.index.tz is None:
        s.index = s.index.tz_localize("UTC")
    s = s.sort_index()
    if s.index.has_duplicates:
        s = s.groupby(level=0).max()
    return s


def _window_step(anomaly: Anomaly) -> pd.Timedelta:
    step = _ts(anomaly.window_end) - _ts(anomaly.window_start)
    if step <= pd.Timedelta(0):
        step = pd.Timedelta(WINDOW_BY_DATASET.get(anomaly.dataset, "5min"))
    return step


def _robust_scale(values: np.ndarray) -> tuple[float, float]:
    """(median, 1.4826 * MAD) ignoring NaN; (nan, nan) when there is no data."""
    v = values[~np.isnan(values)]
    if v.size == 0:
        return math.nan, math.nan
    median = float(np.median(v))
    return median, 1.4826 * float(np.median(np.abs(v - median)))


def _elevation_threshold(anomaly: Anomaly, series: pd.Series, proxy: bool) -> float:
    """Value above which a window counts as "above baseline"."""
    start = _ts(anomaly.window_start)
    if not proxy and anomaly.score > 0 and anomaly.observed > anomaly.expected:
        # The Sentinel's own baseline: z = (observed - expected) / scale.
        scale = (anomaly.observed - anomaly.expected) / anomaly.score
        return anomaly.expected + PERSISTENCE_Z * scale
    median, scale = _robust_scale(series[series.index < start].to_numpy())
    if math.isnan(median):
        return math.inf
    return median + max(PERSISTENCE_Z * scale, 1.0)


def _fmt_metric(name: str) -> str:
    return name.replace("_", " ")


def _num(x: float) -> str:
    return f"{x:.0f}" if float(x).is_integer() else f"{x:.2f}"


# --------------------------------------------------------------------------------------
# Check 1: seasonality
# --------------------------------------------------------------------------------------

def check_seasonality(anomaly: Anomaly, metrics: pd.DataFrame, *,
                      max_days: Optional[int] = None,
                      min_days: int = SEASONALITY_MIN_DAYS,
                      weight: Optional[float] = None) -> CheckResult:
    """Does this happen every day at this hour?

    For each earlier day (BGL: up to 14, OpenStack: every earlier day in ``metrics``) take
    the highest value of the same metric, on the same component, in the same clock hour.
    The day is *similar* when that value reached the observed value.

    ``points_to_real=True`` when the observed value beat the same hour on at least 80% of the
    days (so it is **not** a daily pattern). ``value`` = share of earlier days that were
    similar (0..1). With fewer than ``min_days`` comparable days the check cannot rule
    seasonality out, so it points to real with ``value=None``.

    Only data before the anomaly's window is used.
    """
    w = DEFAULT_CHECK_WEIGHTS["seasonality"] if weight is None else weight
    column, proxy = _resolve_metric(anomaly, metrics)
    series = _component_series(metrics, anomaly.component, column)
    start = _ts(anomaly.window_start)
    label = _fmt_metric(column)

    observed = float(anomaly.observed)
    if proxy:  # anomaly.observed is not in the units of the proxy column
        observed = float(series.get(start, math.nan))

    if max_days is None:
        max_days = SEASONALITY_MAX_DAYS.get(anomaly.dataset)
    hour_start = start.floor("h")
    hour_label = f"{start.hour:02d}:00"

    similar = compared = 0
    if not math.isnan(observed) and len(series):
        index, values = series.index, series.to_numpy()
        first_seen = index[0]
        day = 1
        while max_days is None or day <= max_days:
            lo = hour_start - pd.Timedelta(days=day)
            if lo + pd.Timedelta("1h") <= first_seen:
                break  # no data this far back
            i0, i1 = index.searchsorted(lo), index.searchsorted(lo + pd.Timedelta("1h"))
            chunk = values[i0:i1]
            chunk = chunk[~np.isnan(chunk)]
            if chunk.size:
                compared += 1
                similar += int(chunk.max() >= observed)
            day += 1

    if compared < min_days:
        return CheckResult(
            name="seasonality", points_to_real=True, weight=w, value=None,
            detail=(f"Only {compared} earlier day(s) with data at {hour_label} (need {min_days}) "
                    f"→ a daily pattern cannot be ruled out, treated as not seasonal"),
        )

    share_similar = similar / compared
    real = (1.0 - share_similar) >= SEASONALITY_REAL_SHARE
    if real:
        reached = "None" if similar == 0 else f"Only {similar}"
        detail = (f"{reached} of the last {compared} days reached this {label} level at "
                  f"{hour_label} → not a daily pattern")
    else:
        detail = (f"Similar {label} levels at {hour_label} on {similar} of the last {compared} "
                  f"days → looks like a scheduled job")
    return CheckResult(name="seasonality", points_to_real=real, weight=w,
                       value=round(share_similar, 4), detail=detail)


# --------------------------------------------------------------------------------------
# Check 2: persistence
# --------------------------------------------------------------------------------------

def check_persistence(anomaly: Anomaly, metrics: pd.DataFrame,
                      window_count: int = PERSISTENCE_WINDOW_COUNT, *,
                      weight: Optional[float] = None) -> CheckResult:
    """Is it a trend or a one-window blip?

    Starting at the anomaly's window, walk up to ``window_count`` windows backwards and
    forwards while the metric stays above baseline (Sentinel baseline + 3 robust sigmas).
    The run must be consecutive with the anomaly's own window.

    ``points_to_real=True`` when at least 2 neighbouring windows are elevated, so the
    anomaly spans 3 or more consecutive windows. ``value`` = number of elevated
    neighbours. A window missing from ``metrics`` counts as not elevated.

    Windows after the anomaly are read from ``metrics``, so in replay mode pass metrics
    trimmed to the replay time.
    """
    w = DEFAULT_CHECK_WEIGHTS["persistence"] if weight is None else weight
    column, proxy = _resolve_metric(anomaly, metrics)
    series = _component_series(metrics, anomaly.component, column)
    start, step = _ts(anomaly.window_start), _window_step(anomaly)
    threshold = _elevation_threshold(anomaly, series, proxy)
    label = _fmt_metric(column)

    def elevated(ts: pd.Timestamp) -> bool:
        v = series.get(ts, math.nan)
        return bool(not math.isnan(v) and v >= threshold)

    def run(direction: int) -> int:
        n = 0
        for i in range(1, window_count + 1):
            if not elevated(start + direction * i * step):
                break
            n += 1
        return n

    before, after = run(-1), run(+1)
    neighbours = before + after
    real = neighbours >= PERSISTENCE_MIN_NEIGHBOURS
    span = neighbours + 1
    minutes = span * step / pd.Timedelta("1min")

    if real:
        detail = (f"{label.capitalize()} stayed above baseline for {span} consecutive windows "
                  f"(~{_num(minutes)} min; {before} before, {after} after) → sustained trend")
    elif neighbours == 0:
        detail = (f"{label.capitalize()} was above baseline in this window only; the neighbouring "
                  f"windows are back to normal → one-window blip")
    else:
        detail = (f"{label.capitalize()} stayed above baseline for only {span} consecutive windows "
                  f"({before} before, {after} after; need {PERSISTENCE_MIN_NEIGHBOURS + 1}) "
                  f"→ short blip")
    return CheckResult(name="persistence", points_to_real=real, weight=w,
                       value=float(neighbours), detail=detail)
