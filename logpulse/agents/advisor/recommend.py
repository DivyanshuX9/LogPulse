"""Turn Oracle findings into deterministic, human-approved recommendations."""
from __future__ import annotations

from logpulse.agents.advisor.playbooks import match_playbooks
from logpulse.agents.advisor.safety import sanitize_recommendation
from logpulse.contracts import (
    Anomaly, CorrelatedIncident, DetectorType, EvidenceRef, PipelineState, Prediction,
    Recommendation, RiskLevel,
)
from logpulse.llm.redact import redact_text


def minutes_range(lower: float, upper: float) -> str:
    """'2–55' rather than '1.79–55.45': whole minutes read better and the range is approximate anyway."""
    return f"{max(0, round(lower))}–{max(0, round(upper))}"


def recommend_actions(
    incident: CorrelatedIncident | None, prediction: Prediction | None, dataset: str,
    anomalies: list[Anomaly] | None = None,
) -> list[Recommendation]:
    if incident is None and prediction is None:
        return []

    root = max(incident.root_causes, key=lambda cause: cause.score, default=None) if incident else None
    component = root.component if root else (
        prediction.component if prediction else next(iter(incident.components), "affected service")
    )
    target_id = prediction.prediction_id if prediction else incident.incident_id
    safe_component = redact_text(component)
    evidence_by_id: dict[str, EvidenceRef] = {}
    for ref in [*(root.evidence if root else []), *(prediction.evidence if prediction else [])]:
        if ref.event_id.strip():
            evidence_by_id.setdefault(ref.event_id, ref)
    evidence = list(evidence_by_id.values())[:5]

    incident_ids = set(incident.anomaly_ids) if incident else set()
    relevant = [
        item for item in anomalies or []
        if item.dataset == dataset and item.component == component
        and (item.anomaly_id in incident_ids if incident else item.window_end <= prediction.as_of)
    ]
    texts = [ref.snippet for ref in evidence]
    if root:
        texts.append(root.explanation)
    texts.extend(f"{item.metric_name} {item.summary}" for item in relevant)
    detectors = [
        item.detector for item in relevant
        if item.detector != DetectorType.ERROR_BURST or component == "nova-api" or dataset != "openstack"
    ]
    facts = []
    if prediction:
        facts.append(
            f"Estimated risk for {redact_text(prediction.component)} is "
            f"{prediction.risk_score:.0%} ({prediction.risk_level.value})."
        )
        lower, upper = prediction.ttf_lower_minutes, prediction.ttf_upper_minutes
        if lower is not None and upper is not None:
            facts.append(f"The model estimates {minutes_range(lower, upper)} minutes to failure.")
    if root:
        facts.append(f"Oracle ranked {safe_component} as a likely cause (score {root.score:.2f}).")
    if not facts:
        facts.append(f"Review the incident involving {safe_component}.")
    if evidence:
        facts.append("Evidence: " + " ".join(f"[{ref.event_id}]" for ref in evidence))
    rationale = " ".join(facts)

    signal_strength = prediction.risk_score if prediction else (root.score if root else 0.0)
    recommendations = []
    for playbook, match in match_playbooks(dataset, texts, detectors)[:3]:
        recommendations.append(sanitize_recommendation(Recommendation(
            recommendation_id=f"rec:{target_id}:{playbook.key}",
            target_id=target_id,
            title=playbook.title.format(component=safe_component),
            steps=list(playbook.steps),
            rationale=rationale,
            expected_impact=playbook.expected_impact,
            expected_recovery_minutes=playbook.expected_recovery_minutes,
            risk=prediction.risk_level if prediction else playbook.risk,
            confidence=(match + min(1.0, max(0.0, signal_strength))) / 2,
            evidence=evidence,
        )))
    return recommendations


def _dedupe_key(recommendation: Recommendation) -> str:
    """Same playbook on the same component is one action, however many incidents point at it.

    The title is ``playbook.title`` filled with the component, so it identifies (playbook, component).
    Blocked recommendations all share the "Escalate to on-call" title, so they stay keyed by id.
    """
    return recommendation.recommendation_id if recommendation.blocked else recommendation.title


def _add_unique(recommendations: dict[str, Recommendation], recommendation: Recommendation) -> None:
    key = _dedupe_key(recommendation)
    current = recommendations.get(key)
    if current is None or recommendation.confidence > current.confidence:
        recommendations[key] = recommendation       # dict keeps the first-seen position on replace


def recommend_for_state(state: PipelineState) -> list[Recommendation]:
    dataset = state["dataset"]
    anomalies = state.get("anomalies", [])
    predictions = sorted(state.get("predictions", []), key=lambda item: -item.risk_score)
    incidents = sorted(
        state.get("incidents", []),
        key=lambda item: -max((root.score for root in item.root_causes), default=0.0),
    )
    matched_predictions: set[str] = set()
    recommendations: dict[str, Recommendation] = {}

    for incident in incidents:
        root = max(incident.root_causes, key=lambda cause: cause.score, default=None)
        prediction = next((item for item in predictions if item.incident_id == incident.incident_id), None)
        if prediction is None and root:
            prediction = next((item for item in predictions if item.component == root.component
                               and item.incident_id is None), None)
        if prediction:
            matched_predictions.add(prediction.prediction_id)
        for recommendation in recommend_actions(incident, prediction, dataset, anomalies):
            _add_unique(recommendations, recommendation)
    incident_ids = {incident.incident_id for incident in incidents}
    for prediction in predictions:
        if (prediction.risk_level == RiskLevel.HIGH and prediction.prediction_id not in matched_predictions
                and prediction.incident_id not in incident_ids):
            for recommendation in recommend_actions(None, prediction, dataset, anomalies):
                _add_unique(recommendations, recommendation)
    return list(recommendations.values())[:5]
