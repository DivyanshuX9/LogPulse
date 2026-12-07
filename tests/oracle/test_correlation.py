"""Day 2 tests (Person 3): incident grouping and correlation graph in oracle/correlation.py."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from logpulse.agents.oracle.correlation import group_into_incidents
from logpulse.contracts import Anomaly, CorrelatedIncident, DetectorType, Severity
from logpulse.io import load_models, save_models

BASE = datetime(2005, 11, 22, 10, 0, 0, tzinfo=timezone.utc)


def _anom(
    comp: str,
    offset_min: float,
    width_min: float = 5.0,
    *,
    dataset: str = "bgl",
    detector: DetectorType = DetectorType.ERROR_BURST,
    suffix: str = "",
) -> Anomaly:
    start = BASE + timedelta(minutes=offset_min)
    end = start + timedelta(minutes=width_min)
    aid = f"{dataset}:{detector.value}:{comp}:{start:%Y%m%dT%H%M%S}{suffix}"
    return Anomaly(
        anomaly_id=aid,
        dataset=dataset,
        component=comp,
        detector=detector,
        window_start=start,
        window_end=end,
        metric_name="error_count",
        observed=40.0,
        expected=2.0,
        score=8.5,
        severity=Severity.CRITICAL,
        template_ids=["bgl_T12"],
        summary=f"Error burst on {comp}",
        evidence=[],
    )


def test_group_into_incidents_empty():
    assert group_into_incidents([]) == []


def test_group_into_incidents_merges_nearby_cross_component_and_splits_distant():
    """3 min apart on R01 and R02 -> one incident; 30 min later on R03 -> second incident."""
    a1 = _anom("R01", offset_min=0, width_min=5)   # 10:00..10:05
    a2 = _anom("R02", offset_min=3, width_min=5)   # 10:03..10:08 (overlaps / 3 min after a1 start)
    a3 = _anom("R03", offset_min=38, width_min=5)  # 10:38..10:43 (30 min after 10:08 > 10 min gap)

    # Pass out of order to verify deterministic sorting & ID generation
    incidents = group_into_incidents([a3, a2, a1])
    assert len(incidents) == 2

    inc0, inc1 = incidents
    assert inc0.incident_id == "inc:bgl:20051122T1000:0"
    assert inc0.dataset == "bgl"
    assert inc0.start == a1.window_start
    assert inc0.end == a2.window_end
    assert inc0.components == ["R01", "R02"]  # ordered by first appearance
    assert inc0.anomaly_ids == [a1.anomaly_id, a2.anomaly_id]
    assert inc0.edges == [] and inc0.root_causes == [] and inc0.timeline == []

    assert inc1.incident_id == "inc:bgl:20051122T1038:0"
    assert inc1.components == ["R03"]
    assert inc1.anomaly_ids == [a3.anomaly_id]

    # Permutation invariance: exact same output regardless of input order
    assert group_into_incidents([a1, a2, a3]) == incidents


def test_group_into_incidents_respects_dataset_default_gaps_and_exact_boundary():
    # BGL default gap = 10 min: a2 starts at 10:15 (exact 10 min after a1.end=10:05) -> merged!
    # a3 starts at 10:31 (11 min after a2.end=10:20) -> split!
    b1 = _anom("R00", 0, 5, dataset="bgl")
    b2 = _anom("R01", 15, 5, dataset="bgl")
    b3 = _anom("R02", 31, 5, dataset="bgl")
    bgl_incs = group_into_incidents([b1, b2, b3])
    assert len(bgl_incs) == 2
    assert bgl_incs[0].components == ["R00", "R01"]

    # OpenStack default gap = 5 min: 6 min after end splits into 2 incidents
    o1 = _anom("nova-compute", 0, 1, dataset="openstack")
    o2 = _anom("nova-api", 7, 1, dataset="openstack")  # 6 min after o1.end=10:01 > 5 min
    os_incs = group_into_incidents([o1, o2])
    assert len(os_incs) == 2
    assert os_incs[0].dataset == "openstack"


def test_group_into_incidents_splits_groups_exceeding_six_hours():
    """Continuous 5-min bursts over 7 hours must split so no incident exceeds 6 hours."""
    # 84 back-to-back 5-min windows = 420 minutes = 7 hours (10:00 -> 17:00)
    chain = [_anom(f"R{i % 3:02d}", offset_min=5 * i, width_min=5) for i in range(84)]
    incidents = group_into_incidents(chain)
    assert len(incidents) == 2

    assert (incidents[0].end - incidents[0].start) == timedelta(hours=6)
    assert len(incidents[0].anomaly_ids) == 72  # 72 * 5 min = 360 min = 6 hours
    assert (incidents[1].end - incidents[1].start) == timedelta(hours=1)
    assert len(incidents[1].anomaly_ids) == 12


def test_group_into_incidents_unique_ids_in_same_minute_and_json_round_trip(tmp_path):
    """Two distinct groups starting inside the same minute get suffixes :0 and :1."""
    s1 = _anom("nova-api", offset_min=0.0, width_min=0.1, dataset="openstack", suffix="a")
    s2 = _anom("nova-compute", offset_min=0.5, width_min=0.1, dataset="openstack", suffix="b")

    incidents = group_into_incidents([s1, s2], gap_minutes=0)
    assert len(incidents) == 2
    assert incidents[0].incident_id == "inc:openstack:20051122T1000:0"
    assert incidents[1].incident_id == "inc:openstack:20051122T1000:1"
    assert len({inc.incident_id for inc in incidents}) == 2

    out_path = tmp_path / "incidents.json"
    save_models(out_path, incidents)
    assert load_models(out_path, CorrelatedIncident) == incidents
