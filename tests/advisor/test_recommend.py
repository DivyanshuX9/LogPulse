from datetime import datetime, timezone
import re

from logpulse.agents.advisor.playbooks import GENERIC_PLAYBOOK, match_playbooks
from logpulse.agents.advisor.recommend import recommend_actions, recommend_for_state
from logpulse.contracts import CorrelatedIncident, EvidenceRef, Prediction, RiskLevel, RootCause

NOW = datetime(2005, 11, 27, tzinfo=timezone.utc)
REF = EvidenceRef(event_id="bgl:17", timestamp=NOW, component="R06",
                  template_id="bgl_T1", level="WARNING", snippet="DDR parity error corrected")


def incident(score=0.8, evidence=(REF,)):
    return CorrelatedIncident(
        incident_id="inc:bgl:1", dataset="bgl", start=NOW, end=NOW, components=["R06"],
        anomaly_ids=[], root_causes=[
            RootCause(component="R06", score=score, explanation="DDR memory warnings", evidence=list(evidence)),
        ],
    )


def prediction(component="R06", identifier="p1", level=RiskLevel.HIGH):
    return Prediction(
        prediction_id=identifier, dataset="bgl", component=component, as_of=NOW,
        risk_score=0.8, risk_level=level, ttf_lower_minutes=8, ttf_upper_minutes=19,
        explanation="Memory warnings", evidence=[REF],
    )


def test_ddr_recommendation_merges_evidence_and_explains_risk():
    [rec] = recommend_actions(incident(), prediction(), "bgl")
    assert rec.recommendation_id == "rec:p1:bgl.memory_hardware"
    assert "R06" in rec.title
    assert "8–19 minutes" in rec.rationale
    assert "[bgl:17]" in rec.rationale
    assert rec.evidence == [REF]
    assert rec.requires_human_approval and not rec.blocked
    assert all(not re.search(r"`|\b(?:sudo|rm)\s", step) for step in rec.steps)


def test_low_confidence_and_missing_evidence_escalate():
    [weak] = recommend_actions(incident(score=0.01), None, "bgl")
    [unsupported] = recommend_actions(incident(evidence=()), None, "bgl")
    assert weak.blocked and unsupported.blocked
    assert weak.title == "Escalate to on-call"
    assert recommend_actions(None, None, "bgl") == []


def test_openstack_matching_and_generic_fallback():
    assert match_playbooks("openstack", ["HTTP status: 503"], [])[0][0].key == "openstack.api_errors"
    assert match_playbooks("openstack", ["HTTP status: 200"], [])[0][0] == GENERIC_PLAYBOOK
    assert match_playbooks("openstack", ["DDR parity"], [])[0][0] == GENERIC_PLAYBOOK


def test_state_links_prediction_to_incident_and_limits_output():
    predictions = [prediction(), prediction("R07", "low", RiskLevel.LOW)]
    predictions += [prediction(f"R{number}", f"p{number}") for number in range(10, 18)]
    result = recommend_for_state({"dataset": "bgl", "incidents": [incident()], "predictions": predictions})
    assert len(result) == 5
    assert result[0].target_id == "p1"
    assert len({rec.recommendation_id for rec in result}) == 5
    assert all(rec.target_id != "low" for rec in result)


def test_same_playbook_on_same_component_is_one_action():
    # Fleet-wide BGL events: several incidents share the same root rack, so the Actions page
    # must not show the same card once per incident.
    first = incident(score=0.9)
    second = first.model_copy(update={"incident_id": "inc:bgl:2"})
    third = first.model_copy(update={"incident_id": "inc:bgl:3"})
    result = recommend_for_state({"dataset": "bgl", "incidents": [first, second, third], "predictions": []})
    assert [rec.title for rec in result] == ["Investigate rising memory errors on R06"]
    assert result[0].target_id == "inc:bgl:1"


def test_time_to_failure_is_rounded_in_rationale():
    fuzzy = prediction().model_copy(update={"ttf_lower_minutes": 1.79, "ttf_upper_minutes": 55.45})
    [rec] = recommend_actions(None, fuzzy, "bgl")
    assert "2–55 minutes" in rec.rationale and "1.79" not in rec.rationale
