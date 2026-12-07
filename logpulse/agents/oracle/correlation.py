"""Cross-service and cross-component correlation for the Oracle agent (Person 3).

Day 1 (Phase 8 groundwork):
* :func:`trace_requests`: builds service-to-service ``CorrelationEdge`` hops from shared
  ``request_id`` or ``instance_id`` identifiers (OpenStack request tracing).

Day 2 adds ``group_into_incidents`` and ``build_correlation_graph`` (lagged cross-correlation).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from logpulse.contracts import CorrelationEdge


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
