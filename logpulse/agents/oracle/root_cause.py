"""Root-cause ranking for correlated incidents in the Oracle agent (Person 3).

Combines three interpretable signals per candidate component:
* ``earliest`` (0.40): linear decay from 1.0 (first anomaly) to 0.0 (last anomaly).
* ``pagerank`` (0.35): PageRank on the reversed correlation graph, normalized to 0..1
  (0.0 when the graph has no edges).
* ``severity`` (0.25): peak anomaly severity on that component
  (``CRITICAL``=1.0, ``HIGH``=0.7, ``MEDIUM``=0.4, ``LOW``=0.2).

Every returned ``RootCause`` explains all three terms and carries real ``EvidenceRef``
citations (never reading ground-truth ``LEAKY_COLUMNS``).
"""
from __future__ import annotations

import os
import re
from datetime import datetime, timezone
from typing import Optional

import networkx as nx
import pandas as pd
from pydantic import BaseModel

from logpulse.contracts import (
    Anomaly,
    CorrelatedIncident,
    EvidenceGraph,
    EvidenceRef,
    GraphEdge,
    GraphNode,
    Prediction,
    RootCause,
    Severity,
)
from logpulse.data import store

ROOT_WEIGHTS: dict[str, float] = {
    "earliest": 0.40,
    "pagerank": 0.35,
    "severity": 0.25,
}

_SEVERITY_SCORE: dict[Severity, float] = {
    Severity.CRITICAL: 1.0,
    Severity.HIGH: 0.7,
    Severity.MEDIUM: 0.4,
    Severity.LOW: 0.2,
}

_ERROR_LEVELS = frozenset({"ERROR", "FATAL", "CRITICAL", "SEVERE", "FAILURE"})
_STORE_EVIDENCE_COLS = {"event_id", "timestamp", "component", "template_id", "level", "message"}


def _utc_dt(value) -> datetime:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return ts.to_pydatetime().astimezone(timezone.utc)


def _fmt_lag(seconds: float) -> str:
    sec = max(0.0, float(seconds))
    if sec < 60.0:
        return f"{sec:.1f}s" if sec < 10.0 else f"{sec:.0f}s"
    mins = sec / 60.0
    return f"{mins:.0f} min" if abs(mins - round(mins)) < 0.05 else f"{mins:.1f} min"


def _window_events_for_incident(
    events: pd.DataFrame,
    incident: CorrelatedIncident,
) -> pd.DataFrame:
    if events is None or events.empty or "timestamp" not in events.columns:
        return pd.DataFrame()
    ev_ts = pd.to_datetime(events["timestamp"], utc=True)
    start = pd.Timestamp(_utc_dt(incident.start))
    end = pd.Timestamp(_utc_dt(incident.end))
    mask = (ev_ts >= start) & (ev_ts <= end)
    sub = events.loc[mask].copy()
    if not sub.empty:
        sub["timestamp"] = ev_ts.loc[mask]
        sub = sub.sort_values("timestamp", kind="mergesort")
    return sub


def _rows_to_evidence(rows: pd.DataFrame, max_items: int = 5) -> list[EvidenceRef]:
    if rows.empty:
        return []
    if _STORE_EVIDENCE_COLS.issubset(rows.columns):
        return store.to_evidence(rows, max_items=max_items)

    out: list[EvidenceRef] = []
    for idx, row in enumerate(rows.head(max_items).itertuples(index=False), start=1):
        eid = str(getattr(row, "event_id", f"evt:{idx}"))
        ts = _utc_dt(getattr(row, "timestamp"))
        comp = str(getattr(row, "component", "UNKNOWN"))
        tid = str(getattr(row, "template_id", "unknown_T0") or "unknown_T0")
        lvl = str(getattr(row, "level", "ERROR") or "ERROR")
        msg = str(getattr(row, "message", getattr(row, "template", "")) or "")[:240]
        out.append(
            EvidenceRef(
                event_id=eid,
                timestamp=ts,
                component=comp,
                template_id=tid,
                level=lvl,
                snippet=msg,
            )
        )
    return out


def _reversed_pagerank(graph: nx.DiGraph, candidates: list[str]) -> dict[str, float]:
    """Compute PageRank on the reversed graph, normalized to 0..1 (0.0 if no edges)."""
    if graph is None or graph.number_of_edges() == 0:
        return {c: 0.0 for c in candidates}

    rev = nx.DiGraph()
    rev.add_nodes_from(candidates)
    for src, dst, attrs in graph.edges(data=True):
        raw_w = attrs.get("strength", attrs.get("weight", 1.0))
        w = float(raw_w) if raw_w is not None else 1.0
        rev.add_edge(str(dst), str(src), weight=max(w, 1e-6))

    if rev.number_of_edges() == 0:
        return {c: 0.0 for c in candidates}

    pr = nx.pagerank(rev, weight="weight")
    max_val = max((pr.get(c, 0.0) for c in candidates), default=0.0)
    if max_val <= 1e-12:
        return {c: 0.0 for c in candidates}
    return {c: min(1.0, max(0.0, pr.get(c, 0.0) / max_val)) for c in candidates}


def _dominant_error_template(
    comp_events: pd.DataFrame,
    comp_anomalies: list[Anomaly],
) -> Optional[str]:
    if not comp_events.empty and "template_id" in comp_events.columns:
        if "level" in comp_events.columns:
            err_sub = comp_events.loc[
                comp_events["level"].astype(str).str.upper().isin(_ERROR_LEVELS)
                & comp_events["template_id"].notna()
            ]
            if not err_sub.empty:
                counts = err_sub["template_id"].astype(str).value_counts()
                if not counts.empty:
                    return str(counts.index[0])
        non_null = comp_events.loc[comp_events["template_id"].notna(), "template_id"].astype(str)
        if not non_null.empty:
            return str(non_null.value_counts().index[0])

    for anom in comp_anomalies:
        if anom.template_ids:
            return str(anom.template_ids[0])
        for ref in anom.evidence:
            if ref.template_id:
                return str(ref.template_id)
    return None


def _component_evidence(
    comp_events: pd.DataFrame,
    comp_anomalies: list[Anomaly],
    max_items: int = 5,
) -> list[EvidenceRef]:
    if not comp_events.empty and "level" in comp_events.columns:
        err_rows = comp_events.loc[
            comp_events["level"].astype(str).str.upper().isin(_ERROR_LEVELS)
        ]
        if not err_rows.empty:
            refs = _rows_to_evidence(err_rows, max_items=max_items)
            if refs:
                return refs

    # Fallback 1: anomaly evidence on this component
    seen_ids: set[str] = set()
    anom_refs: list[EvidenceRef] = []
    for anom in sorted(comp_anomalies, key=lambda a: (-float(a.score), _utc_dt(a.window_start))):
        for ref in anom.evidence:
            if ref.event_id not in seen_ids:
                seen_ids.add(ref.event_id)
                anom_refs.append(ref)
                if len(anom_refs) >= max_items:
                    return anom_refs
    if anom_refs:
        return anom_refs

    # Fallback 2: any event rows for this component in the window
    if not comp_events.empty:
        return _rows_to_evidence(comp_events, max_items=max_items)
    return []


def _build_explanation(
    comp: str,
    first_ts: datetime,
    earliest_comp: str,
    earliest_ts: datetime,
    second_comp_ts: Optional[tuple[str, datetime]],
    earliest_score: float,
    pr_score: float,
    max_sev: Optional[Severity],
    template_id: Optional[str],
    graph: nx.DiGraph,
) -> str:
    # 1. Earliest-anomaly clause
    if comp == earliest_comp:
        if second_comp_ts is not None and second_comp_ts[1] > first_ts:
            nxt_c, nxt_ts = second_comp_ts
            lead_s = (nxt_ts - first_ts).total_seconds()
            timing_clause = (
                f"{comp} shows the earliest anomaly ({first_ts:%H:%M}, "
                f"{_fmt_lag(lead_s)} before {nxt_c}; earliest={earliest_score:.2f})"
            )
        else:
            timing_clause = (
                f"{comp} shows the earliest anomaly ({first_ts:%H:%M}; "
                f"earliest={earliest_score:.2f})"
            )
    else:
        delay_s = max(0.0, (first_ts - earliest_ts).total_seconds())
        timing_clause = (
            f"{comp} followed {_fmt_lag(delay_s)} after {earliest_comp} "
            f"({first_ts:%H:%M}; earliest={earliest_score:.2f})"
        )

    # 2. Correlation / PageRank clause
    out_edges = (
        sorted(
            graph.out_edges(comp, data=True),
            key=lambda e: -float(e[2].get("strength", 0.0) or 0.0),
        )
        if (graph is not None and comp in graph)
        else []
    )
    in_edges = (
        sorted(
            graph.in_edges(comp, data=True),
            key=lambda e: -float(e[2].get("strength", 0.0) or 0.0),
        )
        if (graph is not None and comp in graph)
        else []
    )

    if out_edges:
        targets = [str(dst) for _, dst, _ in out_edges[:3]]
        top_attr = out_edges[0][2]
        lag_s = float(top_attr.get("lag_seconds", 0.0) or 0.0)
        strength = float(top_attr.get("strength", 0.0) or 0.0)
        method = str(top_attr.get("method", "lagged_xcorr"))
        verb = "forwards traced requests to" if method == "request_trace" else "leads"
        graph_clause = (
            f"{verb} {', '.join(targets)} (lag {_fmt_lag(lag_s)}, "
            f"r={strength:.2f}, pagerank={pr_score:.2f})"
        )
    elif in_edges:
        sources = [str(src) for src, _, _ in in_edges[:3]]
        top_attr = in_edges[0][2]
        lag_s = float(top_attr.get("lag_seconds", 0.0) or 0.0)
        strength = float(top_attr.get("strength", 0.0) or 0.0)
        method = str(top_attr.get("method", "lagged_xcorr"))
        if method == "request_trace":
            graph_clause = (
                f"handles traced requests from {', '.join(sources)} "
                f"(lag {_fmt_lag(lag_s)}, strength={strength:.2f}, pagerank={pr_score:.2f})"
            )
        else:
            graph_clause = (
                f"trails {', '.join(sources)} in correlation "
                f"(lag {_fmt_lag(lag_s)}, r={strength:.2f}, pagerank={pr_score:.2f})"
            )
    else:
        graph_clause = f"has no cross-component correlation edges (pagerank={pr_score:.2f})"

    # 3. Severity + template clause
    sev_str = max_sev.value if max_sev is not None else "OBSERVED"
    tmpl_part = f" (template {template_id})" if template_id else ""
    sev_clause = f"and has {sev_str} anomalies{tmpl_part}."

    return f"{timing_clause}, {graph_clause}, {sev_clause}"


def rank_root_causes(
    incident: CorrelatedIncident,
    graph: nx.DiGraph,
    events: pd.DataFrame,
    anomalies: list[Anomaly],
    top_k: int = 3,
) -> list[RootCause]:
    """Rank candidate root-cause components for ``incident`` (best first, score in ``0..1``)."""
    graph_nodes = [str(n) for n in graph.nodes] if graph is not None else []
    candidates = list(dict.fromkeys([*(str(c) for c in incident.components), *graph_nodes]))
    if not candidates or top_k <= 0:
        return []

    inc_anom_ids = set(incident.anomaly_ids)
    matched_anoms = [a for a in anomalies if a.anomaly_id in inc_anom_ids]
    if not matched_anoms:
        matched_anoms = [a for a in anomalies if a.component in set(candidates)]

    anoms_by_comp: dict[str, list[Anomaly]] = {c: [] for c in candidates}
    for anom in matched_anoms:
        if anom.component in anoms_by_comp:
            anoms_by_comp[anom.component].append(anom)

    win_events = _window_events_for_incident(events, incident)
    events_by_comp: dict[str, pd.DataFrame] = {}
    if not win_events.empty and "component" in win_events.columns:
        for comp, grp in win_events.groupby(win_events["component"].astype(str), sort=False, observed=True):
            events_by_comp[str(comp)] = grp

    # Determine first abnormal timestamp per component (anomaly window_start, refined by
    # sub-window ERROR/FATAL event timestamp when multiple components tie on window_start)
    inc_end_dt = _utc_dt(incident.end)
    inc_start_dt = _utc_dt(incident.start)
    first_anom_ts: dict[str, datetime] = {}
    fine_ts: dict[str, datetime] = {}

    for comp in candidates:
        c_anoms = anoms_by_comp.get(comp, [])
        c_events = events_by_comp.get(comp, pd.DataFrame())

        earliest_err_dt: Optional[datetime] = None
        if not c_events.empty and "level" in c_events.columns:
            err_ev = c_events.loc[c_events["level"].astype(str).str.upper().isin(_ERROR_LEVELS)]
            if not err_ev.empty:
                earliest_err_dt = _utc_dt(err_ev["timestamp"].iloc[0])

        if c_anoms:
            min_ws = min(_utc_dt(a.window_start) for a in c_anoms)
            first_anom_ts[comp] = min_ws
            # Sub-window tie-breaker from evidence or error events inside that first window
            ev_refs_ts = [
                _utc_dt(ref.timestamp)
                for a in c_anoms
                if _utc_dt(a.window_start) == min_ws
                for ref in a.evidence
            ]
            if earliest_err_dt is not None and earliest_err_dt >= min_ws:
                ev_refs_ts.append(earliest_err_dt)
            fine_ts[comp] = min(ev_refs_ts) if ev_refs_ts else min_ws
        elif earliest_err_dt is not None:
            first_anom_ts[comp] = earliest_err_dt
            fine_ts[comp] = earliest_err_dt
        elif not c_events.empty:
            dt0 = _utc_dt(c_events["timestamp"].iloc[0])
            first_anom_ts[comp] = dt0
            fine_ts[comp] = dt0
        else:
            first_anom_ts[comp] = inc_end_dt
            fine_ts[comp] = inc_end_dt

    # Use window_start timestamps when distinct; fall back to sub-window fine_ts if tied
    t_min = min(first_anom_ts.values())
    t_max = max(first_anom_ts.values())
    if t_max > t_min:
        active_ts = first_anom_ts
    else:
        active_ts = fine_ts
        t_min = min(active_ts.values())
        t_max = max(active_ts.values())

    span_s = (t_max - t_min).total_seconds()
    earliest_scores: dict[str, float] = {}
    for comp in candidates:
        if len(candidates) == 1 or span_s <= 1e-9:
            earliest_scores[comp] = 1.0
        else:
            earliest_scores[comp] = max(
                0.0,
                min(1.0, 1.0 - ((active_ts[comp] - t_min).total_seconds() / span_s)),
            )

    pr_scores = _reversed_pagerank(graph, candidates)

    ordered_by_time = sorted(candidates, key=lambda c: (active_ts[c], candidates.index(c)))
    earliest_comp = ordered_by_time[0]
    earliest_ts = active_ts[earliest_comp]
    second_comp_ts = (
        (ordered_by_time[1], active_ts[ordered_by_time[1]])
        if len(ordered_by_time) >= 2
        else None
    )

    w_e = float(ROOT_WEIGHTS["earliest"])
    w_p = float(ROOT_WEIGHTS["pagerank"])
    w_s = float(ROOT_WEIGHTS["severity"])

    ranked_items: list[tuple[float, datetime, int, RootCause]] = []
    for idx, comp in enumerate(candidates):
        c_anoms = anoms_by_comp.get(comp, [])
        c_events = events_by_comp.get(comp, pd.DataFrame())

        max_sev: Optional[Severity] = None
        sev_score = 0.0
        for anom in c_anoms:
            s_val = _SEVERITY_SCORE.get(anom.severity, 0.2)
            if s_val > sev_score:
                sev_score = s_val
                max_sev = anom.severity
        if max_sev is None and not c_events.empty and "level" in c_events.columns:
            if c_events["level"].astype(str).str.upper().isin(_ERROR_LEVELS).any():
                sev_score = 0.2

        e_val = earliest_scores[comp]
        p_val = pr_scores.get(comp, 0.0)
        raw_total = w_e * e_val + w_p * p_val + w_s * sev_score
        total_score = round(min(1.0, max(0.0, raw_total)), 4)

        tmpl_id = _dominant_error_template(c_events, c_anoms)
        evidence = _component_evidence(c_events, c_anoms, max_items=5)
        explanation = _build_explanation(
            comp=comp,
            first_ts=active_ts[comp] if active_ts[comp] >= inc_start_dt else first_anom_ts[comp],
            earliest_comp=earliest_comp,
            earliest_ts=earliest_ts,
            second_comp_ts=second_comp_ts,
            earliest_score=e_val,
            pr_score=p_val,
            max_sev=max_sev,
            template_id=tmpl_id,
            graph=graph,
        )

        rc = RootCause(
            component=comp,
            template_id=tmpl_id,
            score=total_score,
            explanation=explanation,
            evidence=evidence,
        )
        ranked_items.append((total_score, active_ts[comp], idx, rc))

    ranked_items.sort(key=lambda item: (-item[0], item[1], item[2]))
    return [rc for _, _, _, rc in ranked_items[:top_k]]


# ---------------------------------------------------------------------------------------------------------------
# Phase 6: evidence graph (incident -> components -> anomalies -> log lines, plus forecasts)
# ---------------------------------------------------------------------------------------------------------------
MAX_GRAPH_ANOMALIES = 10
MAX_PRECEDES_EDGES = 10


def _short_minutes(value: Optional[float]) -> str:
    return "?" if value is None else f"{max(0.0, float(value)):.0f}"


def _anomaly_label(anom: Anomaly) -> str:
    metric = anom.metric_name.replace("_", " ")
    if anom.metric_name in ("template", "sequence"):
        return f"{anom.detector.value.replace('_', ' ')} (score {anom.score:.1f})"
    return f"{metric} {anom.observed:g} vs {anom.expected:g}"


def _prediction_label(pred: Prediction) -> str:
    label = f"risk {pred.risk_score * 100:.0f}%"
    if pred.ttf_lower_minutes is not None or pred.ttf_upper_minutes is not None:
        label += f", {_short_minutes(pred.ttf_lower_minutes)}\u2013{_short_minutes(pred.ttf_upper_minutes)} min"
    return label


def build_evidence_graph(
    incident: CorrelatedIncident,
    anomalies: list[Anomaly],
    predictions: Optional[list[Prediction]] = None,
    max_events_per_anomaly: int = 3,
) -> EvidenceGraph:
    """Drawable evidence graph for one incident (the dashboard's root-cause view).

    Nodes: the incident's components (exactly one ``is_root``: the top-ranked root cause), its top
    ``MAX_GRAPH_ANOMALIES`` anomalies by score, up to ``max_events_per_anomaly`` cited log lines each,
    and any forecasts on its components. Edges: ``correlates`` (component -> component, from
    ``incident.edges``), ``observed_on`` (anomaly -> component), ``evidence`` (event -> anomaly),
    ``predicts`` (prediction -> component) and ``precedes`` (earlier anomaly -> next later anomaly on a
    different component, at most ``MAX_PRECEDES_EDGES``). Every edge endpoint is a node.
    """
    nodes: dict[str, GraphNode] = {}
    edges: list[GraphEdge] = []
    root_scores = {rc.component: rc.score for rc in incident.root_causes}

    inc_ids = set(incident.anomaly_ids)
    inc_anoms = [a for a in anomalies if a.anomaly_id in inc_ids]
    kept = sorted(inc_anoms, key=lambda a: (-float(a.score), _utc_dt(a.window_start), a.anomaly_id))
    kept = kept[:MAX_GRAPH_ANOMALIES]

    components = list(dict.fromkeys([*(str(c) for c in incident.components), *(a.component for a in kept)]))
    if incident.root_causes:
        root = incident.root_causes[0].component
    elif kept:
        root = min(kept, key=lambda a: _utc_dt(a.window_start)).component
    else:
        root = components[0] if components else None
    if root is not None and root not in components:
        components.insert(0, root)

    def add_component(comp: str) -> None:
        if comp in nodes:
            return
        score = root_scores.get(comp)
        if comp == root:
            label = f"{comp} (root, {score:.2f})" if score is not None else f"{comp} (root)"
        else:
            label = f"{comp} ({score:.2f})" if score is not None else comp
        nodes[comp] = GraphNode(node_id=comp, kind="component", label=label, component=comp, is_root=comp == root)

    for comp in components:
        add_component(comp)

    for edge in incident.edges:
        src, dst = str(edge.source), str(edge.target)
        if src == dst:
            continue
        add_component(src)
        add_component(dst)
        lag = f"lag {_fmt_lag(float(edge.lag_seconds))}"
        label = f"traced, {lag}" if edge.method == "request_trace" else lag
        edges.append(GraphEdge(source=src, target=dst, kind="correlates",
                               weight=round(float(edge.strength), 4), label=label))

    for anom in kept:
        nodes[anom.anomaly_id] = GraphNode(
            node_id=anom.anomaly_id, kind="anomaly", label=_anomaly_label(anom),
            component=anom.component, severity=anom.severity.value,
        )
        edges.append(GraphEdge(source=anom.anomaly_id, target=anom.component, kind="observed_on",
                               weight=round(float(anom.score), 4)))
        for ref in anom.evidence[:max(0, max_events_per_anomaly)]:
            if ref.event_id not in nodes:
                nodes[ref.event_id] = GraphNode(
                    node_id=ref.event_id, kind="event",
                    label=f"{ref.level} {ref.template_id} {_utc_dt(ref.timestamp):%H:%M:%S}",
                    component=ref.component,
                )
            edges.append(GraphEdge(source=ref.event_id, target=anom.anomaly_id, kind="evidence"))

    # precedes: each anomaly -> the next anomaly (in time) on a different component
    by_time = sorted(kept, key=lambda a: (_utc_dt(a.window_start), a.anomaly_id))
    n_precedes = 0
    for i, earlier in enumerate(by_time):
        if n_precedes >= MAX_PRECEDES_EDGES:
            break
        t0 = _utc_dt(earlier.window_start)
        nxt = next((b for b in by_time[i + 1:]
                    if b.component != earlier.component and _utc_dt(b.window_start) > t0), None)
        if nxt is None:
            continue
        gap = (_utc_dt(nxt.window_start) - t0).total_seconds()
        edges.append(GraphEdge(source=earlier.anomaly_id, target=nxt.anomaly_id, kind="precedes",
                               label=f"{_fmt_lag(gap)} later"))
        n_precedes += 1

    for pred in predictions or []:
        if pred.prediction_id in nodes:
            continue
        add_component(str(pred.component))
        nodes[pred.prediction_id] = GraphNode(
            node_id=pred.prediction_id, kind="prediction", label=_prediction_label(pred),
            component=str(pred.component), severity=getattr(pred.risk_level, "value", str(pred.risk_level)),
        )
        edges.append(GraphEdge(source=pred.prediction_id, target=str(pred.component), kind="predicts",
                               weight=round(float(pred.risk_score), 4)))

    return EvidenceGraph(incident_id=incident.incident_id, dataset=incident.dataset,
                         nodes=list(nodes.values()), edges=edges)


# ---------------------------------------------------------------------------------------------------------------
# Phase 7: optional LLM rewrite of the top root-cause explanation
# ---------------------------------------------------------------------------------------------------------------
class RootCauseText(BaseModel):
    explanation: str


_RC_SYSTEM_PROMPT = (
    "You are the Oracle agent in a log-monitoring system. Rewrite the root-cause explanation for an operator "
    "in 2-3 plain sentences. Use ONLY the facts in the evidence packet: do not invent components, times, "
    "numbers or log lines. Keep the same root-cause component. Cite log lines by their event_id in square "
    "brackets, e.g. [bgl:4295527], using only event_ids listed in the packet."
)
_CITATION_RE = re.compile(r"\[([^\[\]\s]+)\]")
MAX_RC_EXPLANATION_CHARS = 600


def _root_cause_prompt(incident: CorrelatedIncident, root: RootCause) -> tuple[str, list[str]]:
    from logpulse.llm.redact import redact_text

    lines = [
        f"Incident {incident.incident_id} ({incident.dataset}), "
        f"{_utc_dt(incident.start):%Y-%m-%d %H:%M} to {_utc_dt(incident.end):%H:%M} UTC.",
        f"Components involved: {', '.join(incident.components)}.",
        f"Root cause: {root.component} (score {root.score:.2f}"
        + (f", template {root.template_id}" if root.template_id else "") + ").",
        f"Deterministic explanation: {root.explanation}",
    ]
    if incident.root_causes[1:]:
        others = ", ".join(f"{rc.component} ({rc.score:.2f})" for rc in incident.root_causes[1:4])
        lines.append(f"Other candidates: {others}.")
    if incident.edges:
        lines.append("Correlation edges:")
        for e in sorted(incident.edges, key=lambda e: -e.strength)[:6]:
            lines.append(f"- {e.source} -> {e.target}: {e.method}, lag {_fmt_lag(e.lag_seconds)}, "
                         f"strength {e.strength:.2f}")
    valid_ids = [ref.event_id for ref in root.evidence]
    if root.evidence:
        lines.append("Log lines (event_id | time | level | template | snippet):")
        for ref in root.evidence[:5]:
            lines.append(f"- {ref.event_id} | {_utc_dt(ref.timestamp):%H:%M:%S} | {ref.level} | "
                         f"{ref.template_id} | {redact_text(ref.snippet)}")
    return "\n".join(lines), valid_ids


def _guard_citations(text: str, valid_ids: list[str]) -> str:
    allowed = set(valid_ids)
    cleaned = _CITATION_RE.sub(lambda m: m.group(0) if m.group(1) in allowed else "", text)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    cleaned = re.sub(r"\s+([.,;:])", r"\1", cleaned)
    if valid_ids and not any(f"[{vid}]" in cleaned for vid in valid_ids):
        cleaned = f"{cleaned} [{valid_ids[0]}]"
    return cleaned


def explain_root_cause_with_llm(incident: CorrelatedIncident, root: RootCause) -> RootCause:
    """Gemini rewrite of ``root.explanation`` from the evidence packet only; ``root`` unchanged on any failure.

    The component, score, template and evidence are never changed. Citations to event_ids outside
    ``root.evidence`` are removed. Off when ``LOGPULSE_LLM_MODE=off`` or no client is available.
    """
    if os.environ.get("LOGPULSE_LLM_MODE", "").strip().lower() == "off":
        return root
    try:
        from logpulse.llm.client import complete_json
    except ImportError:
        return root
    prompt, valid_ids = _root_cause_prompt(incident, root)
    try:
        out = complete_json(prompt, RootCauseText, system=_RC_SYSTEM_PROMPT)
    except Exception:
        return root
    if not isinstance(out, RootCauseText) or not out.explanation.strip():
        return root
    text = _guard_citations(out.explanation.strip(), valid_ids)[:MAX_RC_EXPLANATION_CHARS]
    if root.component not in text:
        return root                      # the rewrite must still name the same root cause
    return root.model_copy(update={"explanation": text})
