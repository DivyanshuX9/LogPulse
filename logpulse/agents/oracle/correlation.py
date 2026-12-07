"""Cross-service and cross-component correlation for the Oracle agent (Person 3).

* :func:`group_into_incidents`: groups confirmed anomalies across components into
  ``CorrelatedIncident`` bursts bounded by ``gap_minutes`` and a 6-hour duration cap.
* :func:`trace_requests`: builds service-to-service ``CorrelationEdge`` hops from shared
  ``request_id`` or ``instance_id`` identifiers (OpenStack request tracing).
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Optional

import numpy as np
import pandas as pd

from logpulse.config import INCIDENT_GAP
from logpulse.contracts import Anomaly, CorrelatedIncident, CorrelationEdge

MAX_INCIDENT_DURATION = timedelta(hours=6)


def _utc_dt(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _resolve_gap_timedelta(gap_minutes: Optional[int], dataset: str) -> timedelta:
    if gap_minutes is not None:
        return timedelta(minutes=float(gap_minutes))
    raw = INCIDENT_GAP.get(dataset, "10min")
    if isinstance(raw, (int, float)):
        return timedelta(minutes=float(raw))
    return pd.Timedelta(raw).to_pytimedelta()


def group_into_incidents(
    confirmed: list[Anomaly],
    gap_minutes: Optional[int] = None,
    dataset: Optional[str] = None,
) -> list[CorrelatedIncident]:
    """Group confirmed anomalies across components into time-contiguous ``CorrelatedIncident``s.

    Rules (person3_plan_day2.md Phase 2):
    - Default ``gap_minutes`` comes from ``INCIDENT_GAP[dataset]`` (``bgl``: 10, ``openstack``: 5).
    - Sort by ``window_start``; start a new group when the next anomaly begins strictly more
      than ``gap_minutes`` after the current group's ``end``, OR when adding the anomaly would
      cause the group's span (``end - start``) to exceed 6 hours.
    - Cross-component on purpose so failures propagating across racks or services stay unified.
    - ``components`` are ordered by first appearance; ``incident_id`` has the form
      ``inc:{dataset}:{start:%Y%m%dT%H%M}:{n}`` with ``n = 0, 1, ...`` per start minute.
    """
    if not confirmed:
        return []

    ds = dataset if dataset is not None else confirmed[0].dataset
    gap_td = _resolve_gap_timedelta(gap_minutes, ds)

    # Deduplicate by anomaly_id while normalizing timestamps and sorting deterministically
    unique_by_id: dict[str, Anomaly] = {}
    for anom in confirmed:
        unique_by_id.setdefault(anom.anomaly_id, anom)

    ordered = sorted(
        unique_by_id.values(),
        key=lambda a: (
            _utc_dt(a.window_start),
            _utc_dt(a.window_end),
            a.component,
            a.anomaly_id,
        ),
    )

    groups: list[list[Anomaly]] = []
    cur_group: list[Anomaly] = []
    cur_start: Optional[datetime] = None
    cur_end: Optional[datetime] = None

    for anom in ordered:
        a_start = _utc_dt(anom.window_start)
        a_end = max(a_start, _utc_dt(anom.window_end))

        if not cur_group or cur_start is None or cur_end is None:
            cur_group = [anom]
            cur_start = a_start
            cur_end = a_end
            continue

        prospective_end = max(cur_end, a_end)
        exceeds_gap = (a_start - cur_end) > gap_td
        exceeds_cap = (prospective_end - cur_start) > MAX_INCIDENT_DURATION

        if exceeds_gap or exceeds_cap:
            groups.append(cur_group)
            cur_group = [anom]
            cur_start = a_start
            cur_end = a_end
        else:
            cur_group.append(anom)
            cur_end = prospective_end

    if cur_group:
        groups.append(cur_group)

    minute_counts: dict[str, int] = defaultdict(int)
    incidents: list[CorrelatedIncident] = []
    for grp in groups:
        g_start = min(_utc_dt(a.window_start) for a in grp)
        g_end = max(max(_utc_dt(a.window_start), _utc_dt(a.window_end)) for a in grp)
        minute_key = f"{g_start:%Y%m%dT%H%M}"
        seq_n = minute_counts[minute_key]
        minute_counts[minute_key] += 1

        inc_id = f"inc:{ds}:{minute_key}:{seq_n}"
        components = list(dict.fromkeys(a.component for a in grp))
        anomaly_ids = [a.anomaly_id for a in grp]

        incidents.append(
            CorrelatedIncident(
                incident_id=inc_id,
                dataset=ds,
                start=g_start,
                end=g_end,
                components=components,
                anomaly_ids=anomaly_ids,
                edges=[],
                root_causes=[],
                timeline=[],
            )
        )

    return incidents


def trace_requests(
    events: pd.DataFrame,
    ids: list[str],
    id_column: str = "request_id",
) -> list[CorrelationEdge]:
    """Trace shared request or instance IDs across services into directed ``CorrelationEdge``s.

    For each ID in ``ids``:
    1. Locate all rows in ``events`` matching ``events[id_column] == id``.
       (When ``id_column == "instance_id"`` and an instance ID directly appears in only a
       single service — as in OpenStack where ``[instance: <uuid>]`` is logged by
       ``nova-compute`` while the co-occurring ``request_id`` links ``nova-api`` — this
       automatically bridges via those co-occurring ``request_id``s.)
    2. Order the distinct services (``component``) that logged the trace by their first
       appearance timestamp ``(t_0, service_0), (t_1, service_1), ...``.
    3. Emit consecutive hops ``service_i -> service_{i+1}`` with sample lag
       ``t_{i+1} - t_i`` in seconds.

    Aggregates across all queried ``ids``:
    * ``lag_seconds`` = median lag (seconds) between first appearances across traces showing the hop.
    * ``strength`` = fraction of unique queried ``ids`` showing that hop (``0..1``).
    * ``method`` = ``"request_trace"``.
    """
    required = {"timestamp", "component", id_column}
    if events.empty or not ids or not required.issubset(events.columns):
        return []

    target_ids = [
        str(val).strip()
        for val in dict.fromkeys(ids)
        if val is not None and str(val).strip()
    ]
    if not target_ids:
        return []

    cols = ["timestamp", "component", id_column]
    has_req_bridge = id_column == "instance_id" and "request_id" in events.columns
    if has_req_bridge:
        cols.append("request_id")

    work = events.loc[events["component"].notna() & events["timestamp"].notna(), cols].copy()
    if work.empty:
        return []
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True)

    target_set = set(target_ids)
    matched = work.loc[work[id_column].isin(target_set)]
    if matched.empty:
        return []

    grouped_direct = {
        str(key): grp for key, grp in matched.groupby(id_column, sort=False, observed=True)
    }

    # Pre-index request_id rows only if any instance needs the co-occurring request_id bridge
    req_lookup: dict[str, pd.DataFrame] = {}
    if has_req_bridge:
        bridged_reqs: set[str] = set()
        for tid, grp in grouped_direct.items():
            if grp["component"].nunique() < 2:
                reqs = grp["request_id"].dropna().astype(str)
                bridged_reqs.update(r for r in reqs if r.strip())
        if bridged_reqs:
            req_sub = work.loc[work["request_id"].isin(bridged_reqs)]
            req_lookup = {
                str(rk): rgrp for rk, rgrp in req_sub.groupby("request_id", sort=False, observed=True)
            }

    def _extract_hops(frame: pd.DataFrame) -> list[tuple[tuple[str, str], float]]:
        first_by_comp = (
            frame.groupby("component", sort=False, observed=True)["timestamp"]
            .min()
            .reset_index()
        )
        if len(first_by_comp) < 2:
            return []
        first_by_comp = first_by_comp.sort_values(
            by=["timestamp", "component"], kind="mergesort"
        ).reset_index(drop=True)
        comps = first_by_comp["component"].astype(str).tolist()
        times = first_by_comp["timestamp"].tolist()
        found: list[tuple[tuple[str, str], float]] = []
        for idx in range(len(comps) - 1):
            src, dst = comps[idx], comps[idx + 1]
            if src == dst:
                continue
            lag_s = max(0.0, float((times[idx + 1] - times[idx]).total_seconds()))
            found.append(((src, dst), lag_s))
        return found

    hop_lags: dict[tuple[str, str], list[float]] = defaultdict(list)
    hop_trace_ids: dict[tuple[str, str], set[str]] = defaultdict(set)

    for tid in target_ids:
        grp = grouped_direct.get(tid)
        if grp is None or grp.empty:
            continue

        if grp["component"].nunique() >= 2:
            for hop, lag_s in _extract_hops(grp):
                hop_lags[hop].append(lag_s)
                hop_trace_ids[hop].add(tid)
        elif has_req_bridge and req_lookup:
            # Trace each co-occurring request_id individually so long-lived VM background
            # contexts do not invert per-request causal hop direction or inflate lag.
            co_reqs = [
                r for r in dict.fromkeys(grp["request_id"].dropna().astype(str))
                if r in req_lookup
            ]
            per_tid_hops: dict[tuple[str, str], list[float]] = defaultdict(list)
            for req_id in co_reqs:
                for hop, lag_s in _extract_hops(req_lookup[req_id]):
                    per_tid_hops[hop].append(lag_s)
            for hop, lags in per_tid_hops.items():
                hop_lags[hop].append(float(np.median(lags)))
                hop_trace_ids[hop].add(tid)

    denom = float(len(target_ids))
    edges: list[CorrelationEdge] = []
    for hop, trace_set in hop_trace_ids.items():
        src, dst = hop
        strength = round(min(1.0, max(0.0, len(trace_set) / denom)), 4)
        median_lag = round(float(np.median(hop_lags[hop])), 4)
        edges.append(
            CorrelationEdge(
                source=src,
                target=dst,
                lag_seconds=median_lag,
                strength=strength,
                method="request_trace",
            )
        )

    edges.sort(key=lambda e: (-e.strength, e.lag_seconds, e.source, e.target))
    return edges
