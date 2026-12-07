"""Phase 2 & 3 tests: seasonality, persistence, historical precedent and corroboration checks."""
from __future__ import annotations

import pandas as pd
import pytest

from logpulse.agents.skeptic import checks
from logpulse.agents.skeptic.checks import (
    check_corroboration,
    check_historical_precedent,
    check_persistence,
    check_seasonality,
)
from logpulse.contracts import INCIDENT_COLUMNS, Anomaly, CheckResult, DetectorType

from . import fixtures as fx


@pytest.fixture(scope="module")
def metrics() -> pd.DataFrame:
    return fx.make_toy_metrics()


@pytest.fixture(scope="module")
def incidents_train() -> pd.DataFrame:
    return fx.make_toy_incidents()


@pytest.fixture(scope="module")
def roles() -> dict[str, Anomaly]:
    return fx.toy_anomalies_by_role()


def _edit(metrics: pd.DataFrame, component: str, column: str, ts: pd.Timestamp, value) -> pd.DataFrame:
    m = metrics.copy()
    m.loc[(m["component"] == component) & (m["window_start"] == ts), column] = value
    return m


# --------------------------------------------------------------- seasonality

def test_seasonality_real_spike_is_not_seasonal(metrics, roles):
    r = check_seasonality(roles["real_spike"], metrics)
    assert isinstance(r, CheckResult) and r.name == "seasonality"
    assert r.points_to_real is True
    assert r.value == 0.0
    assert r.weight == 0.20
    assert "not a daily pattern" in r.detail and "14:00" in r.detail


def test_seasonality_daily_job_is_seasonal(metrics, roles):
    r = check_seasonality(roles["daily_spike"], metrics)
    assert r.points_to_real is False
    assert r.value == 1.0  # all 6 earlier days reached 400+ events at 02:00
    assert "6 of the last 6 days" in r.detail and "scheduled job" in r.detail and "02:00" in r.detail


def test_seasonality_blip_is_not_seasonal(metrics, roles):
    r = check_seasonality(roles["blip"], metrics)
    assert r.points_to_real is True and r.value == 0.0


def test_seasonality_uses_only_earlier_data(metrics, roles):
    """Cutting the metrics at the anomaly changes nothing: later data is never read."""
    a = roles["daily_spike"]
    cut = metrics[metrics["window_start"] < pd.Timestamp(a.window_start)]
    assert check_seasonality(a, cut) == check_seasonality(a, metrics)


def test_seasonality_max_days_limits_the_lookback(metrics, roles):
    r = check_seasonality(roles["daily_spike"], metrics, max_days=4)
    assert r.value == 1.0 and "4 of the last 4 days" in r.detail


def test_seasonality_too_little_history_points_to_real(metrics, roles):
    a = roles["daily_spike"]
    two_days = metrics[metrics["window_start"] >= pd.Timestamp(a.window_start) - pd.Timedelta(days=2, hours=1)]
    r = check_seasonality(a, two_days)
    assert r.points_to_real is True and r.value is None
    assert "cannot be ruled out" in r.detail


def test_seasonality_threshold_is_eighty_percent(metrics, roles):
    """A day that matched the spike hour on 1 of 5 days (20%) is still real; 2 of 5 is not."""
    a = roles["real_spike"]
    t = pd.Timestamp(a.window_start)
    m = metrics
    # Make the same hour on earlier days reach the spike level on k days.
    for k, expected_real in ((1, True), (2, False)):
        m = metrics.copy()
        for d in range(1, k + 1):
            m = _edit(m, a.component, "error_rate", t - pd.Timedelta(days=d), a.observed + 0.01)
        r = check_seasonality(a, m, max_days=5)
        assert r.points_to_real is expected_real, (k, r)
        assert r.value == pytest.approx(k / 5)


def test_seasonality_ignores_other_components(metrics, roles):
    a = roles["real_spike"]
    t = pd.Timestamp(a.window_start)
    m = metrics.copy()
    for d in range(1, 7):  # R01 spikes at the same hour every day: irrelevant for R00
        m = _edit(m, "R01", "error_rate", t - pd.Timedelta(days=d), 0.9)
    assert check_seasonality(a, m).points_to_real is True


def test_seasonality_proxy_for_template_anomaly(metrics):
    """metric_name='template' falls back to new_template_count of the window."""
    t = fx.at(6, "14:00")
    m = _edit(metrics, "R00", "new_template_count", t, 6)
    a = Anomaly(anomaly_id="x", dataset="bgl", component="R00", detector=DetectorType.NEW_TEMPLATE,
                window_start=t.to_pydatetime(), window_end=(t + fx.WINDOW).to_pydatetime(),
                metric_name="template", observed=1, expected=0, score=9.0, severity="HIGH",
                template_ids=["bgl_T99"], summary="never seen template")
    r = check_seasonality(a, m)
    assert r.points_to_real is True and r.value == 0.0


def test_leaky_metric_is_refused(metrics, incidents_train, roles):
    for leaky in ("alert_count", "is_alert", "alert_type"):
        a = roles["real_spike"].model_copy(update={"metric_name": leaky})
        with pytest.raises(ValueError):
            check_seasonality(a, metrics)
        with pytest.raises(ValueError):
            check_persistence(a, metrics)
        with pytest.raises(ValueError):
            check_historical_precedent(a, metrics, incidents_train, fx.LOOKBACK)


def test_checks_do_not_need_ground_truth_columns(metrics, incidents_train, roles):
    clean = metrics.drop(columns=["alert_count"])
    poisoned = metrics.assign(alert_count=12345)
    inc_clean = incidents_train.drop(columns=["alert_count", "alert_types"])
    inc_poisoned = incidents_train.assign(alert_count=99999)
    for a in roles.values():
        assert check_seasonality(a, clean) == check_seasonality(a, metrics) == check_seasonality(a, poisoned)
        assert check_persistence(a, clean) == check_persistence(a, metrics) == check_persistence(a, poisoned)
        assert (
            check_historical_precedent(a, clean, inc_clean, fx.LOOKBACK)
            == check_historical_precedent(a, metrics, incidents_train, fx.LOOKBACK)
            == check_historical_precedent(a, poisoned, inc_poisoned, fx.LOOKBACK)
        )


# --------------------------------------------------------------- persistence

def test_persistence_real_spike_is_sustained(metrics, roles):
    r = check_persistence(roles["real_spike"], metrics)
    assert r.name == "persistence" and r.weight == 0.20
    assert r.points_to_real is True
    assert r.value == 3.0  # 4-window spike, anomaly at its first window
    assert "4 consecutive windows" in r.detail and "sustained trend" in r.detail


def test_persistence_scheduled_job_still_persists(metrics, roles):
    r = check_persistence(roles["daily_spike"], metrics)
    assert r.points_to_real is True and r.value == 2.0


def test_persistence_blip_is_single_window(metrics, roles):
    r = check_persistence(roles["blip"], metrics)
    assert r.points_to_real is False and r.value == 0.0
    assert "one-window blip" in r.detail


def test_persistence_two_window_run_is_not_enough(metrics, roles):
    a = roles["blip"]
    t = pd.Timestamp(a.window_start)
    m = _edit(metrics, a.component, "warning_count", t + fx.WINDOW, 19)  # one elevated neighbour
    r = check_persistence(a, m)
    assert r.points_to_real is False and r.value == 1.0
    assert "short blip" in r.detail


def test_persistence_counts_neighbours_before_the_anomaly(metrics, roles):
    """Anomaly detected in the middle of a run: windows before and after both count."""
    a = roles["real_spike"]
    mid = a.model_copy(update={
        "window_start": (pd.Timestamp(a.window_start) + fx.WINDOW).to_pydatetime(),
        "window_end": (pd.Timestamp(a.window_start) + 2 * fx.WINDOW).to_pydatetime(),
    })
    r = check_persistence(mid, metrics)
    assert r.points_to_real is True and r.value == 3.0
    assert "1 before, 2 after" in r.detail


def test_persistence_run_must_be_consecutive(metrics, roles):
    a = roles["real_spike"]
    t = pd.Timestamp(a.window_start)
    m = _edit(metrics, a.component, "error_count", t + fx.WINDOW, 2)  # gap right after the anomaly
    m = m.assign(error_rate=(m["error_count"] + m["fatal_count"]) / m["event_count"])
    r = check_persistence(a, m)
    assert r.points_to_real is False and r.value == 0.0


def test_persistence_window_count_limits_the_search(metrics, roles):
    r = check_persistence(roles["real_spike"], metrics, window_count=1)
    assert r.value == 1.0 and r.points_to_real is False
    r = check_persistence(roles["real_spike"], metrics, window_count=10)
    assert r.value == 3.0 and r.points_to_real is True


def test_persistence_missing_windows_are_not_elevated(metrics, roles):
    a = roles["real_spike"]
    t = pd.Timestamp(a.window_start)
    trimmed = metrics[~((metrics["component"] == a.component) & (metrics["window_start"] > t))]
    r = check_persistence(a, trimmed)  # replay mode: the future is not there
    assert r.points_to_real is False and r.value == 0.0


def test_persistence_proxy_for_template_anomaly(metrics):
    t = fx.at(6, "14:00")
    m = metrics
    for k in range(3):
        m = _edit(m, "R00", "new_template_count", t + k * fx.WINDOW, 5)
    a = Anomaly(anomaly_id="x", dataset="bgl", component="R00", detector=DetectorType.NEW_TEMPLATE,
                window_start=t.to_pydatetime(), window_end=(t + fx.WINDOW).to_pydatetime(),
                metric_name="template", observed=1, expected=0, score=9.0, severity="HIGH",
                template_ids=["bgl_T99"], summary="never seen template")
    r = check_persistence(a, m)
    assert r.points_to_real is True and r.value == 2.0


def test_custom_weight_is_passed_through(metrics, incidents_train, roles):
    assert check_seasonality(roles["blip"], metrics, weight=0.5).weight == 0.5
    assert check_persistence(roles["blip"], metrics, weight=0.5).weight == 0.5
    assert check_historical_precedent(roles["real_spike"], metrics, incidents_train, fx.LOOKBACK, weight=0.5).weight == 0.5
    assert check_historical_precedent(roles["blip"], metrics, incidents_train, fx.LOOKBACK, weight=0.5).weight == 0.25
    assert check_corroboration(roles["blip"], list(roles.values()), weight=0.5).weight == 0.5
    assert checks.DEFAULT_CHECK_WEIGHTS["seasonality"] == checks.DEFAULT_CHECK_WEIGHTS["persistence"] == 0.20
    assert checks.DEFAULT_CHECK_WEIGHTS["historical_precedent"] == 0.30
    assert checks.DEFAULT_CHECK_WEIGHTS["corroboration"] == 0.15


def test_results_round_trip_through_json(metrics, incidents_train, roles):
    all_anoms = list(roles.values())
    for a in all_anoms:
        results = (
            check_seasonality(a, metrics),
            check_persistence(a, metrics),
            check_historical_precedent(a, metrics, incidents_train, fx.LOOKBACK),
            check_corroboration(a, all_anoms),
        )
        for r in results:
            assert CheckResult.model_validate(r.model_dump(mode="json")) == r


# ------------------------------------------------------ historical_precedent

def test_precedent_real_spike_matches_train_incidents(metrics, incidents_train, roles):
    r = check_historical_precedent(roles["real_spike"], metrics, incidents_train, fx.LOOKBACK)
    assert isinstance(r, CheckResult) and r.name == "historical_precedent"
    assert r.points_to_real is True
    assert r.weight == 0.30
    assert r.value == 1.0  # all 8 train spike windows preceded an incident within 60 min
    assert "8 of 8" in r.detail and "100%" in r.detail and "precedent" in r.detail


def test_precedent_daily_spike_is_historically_benign(metrics, incidents_train, roles):
    r = check_historical_precedent(roles["daily_spike"], metrics, incidents_train, fx.LOOKBACK)
    assert r.points_to_real is False
    assert r.weight == 0.30
    assert r.value == 0.0  # 15 train windows at 02:00..02:10, 0 followed by an incident
    assert "15" in r.detail and "never preceded an incident" in r.detail


def test_precedent_blip_never_seen_before_gets_halved_weight(metrics, incidents_train, roles):
    r = check_historical_precedent(roles["blip"], metrics, incidents_train, fx.LOOKBACK)
    assert r.points_to_real is True
    assert r.weight == 0.15  # 0.30 * 0.50 ("never seen before" reduced weight)
    assert r.value is None
    assert "never seen before" in r.detail


def test_precedent_presliced_train_metrics_matches_full_metrics(metrics, incidents_train, roles):
    train_only = metrics[metrics["window_start"] < fx.toy_train_end()]
    for a in roles.values():
        assert (
            check_historical_precedent(a, train_only, incidents_train, fx.LOOKBACK)
            == check_historical_precedent(a, metrics, incidents_train, fx.LOOKBACK)
        )


def test_precedent_thirty_percent_threshold_boundary(metrics, roles):
    """daily_spike has 15 train windows (5 days x 3 windows). 5/15 (33%) -> real; 4/15 (27%) -> not real."""
    a = roles["daily_spike"]
    # Each incident placed 20 min after 02:00 covers all 3 windows (02:00, 02:05, 02:10) of that day.
    # For finer control, use lookback_minutes=3 so an incident at 02:02 only covers the 02:00 window (1 per day).
    def make_incs(n_days: int) -> pd.DataFrame:
        rows = [
            {
                "incident_id": f"gt:bgl:test{d}",
                "dataset": "bgl",
                "component": "R01",
                "start_ts": fx.at(d, "02:02"),
                "end_ts": fx.at(d, "02:12"),
                "alert_count": 3,
                "alert_types": ["KERNDTLB"],
                "first_event_id": f"bgl:{d}",
            }
            for d in range(n_days)
        ]
        return pd.DataFrame(rows, columns=INCIDENT_COLUMNS)

    # 5 days -> 5 of 15 windows = 33.3% >= 30% -> True
    r_high = check_historical_precedent(a, metrics, make_incs(5), lookback_minutes=3)
    assert r_high.points_to_real is True and r_high.value == pytest.approx(5 / 15, abs=1e-4)

    # 4 days -> 4 of 15 windows = 26.7% < 30% -> False ("weak precedent")
    r_low = check_historical_precedent(a, metrics, make_incs(4), lookback_minutes=3)
    assert r_low.points_to_real is False and r_low.value == pytest.approx(4 / 15, abs=1e-4)
    assert "weak precedent" in r_low.detail


def test_precedent_ignores_test_period_incidents_and_test_spikes(metrics, incidents_train, roles):
    """Test-period incidents passed by mistake must never be consulted (no label leakage)."""
    a = roles["daily_spike"]
    cheating_inc = pd.DataFrame(
        [
            {
                "incident_id": "gt:bgl:future_cheat",
                "dataset": "bgl",
                "component": "R01",
                "start_ts": pd.Timestamp(a.window_start) + pd.Timedelta("10min"),
                "end_ts": pd.Timestamp(a.window_start) + pd.Timedelta("20min"),
                "alert_count": 10,
                "alert_types": ["APPREAD"],
                "first_event_id": "bgl:999999",
            },
            # Also an incident right after day-5 02:00 (which is in the test period, >= toy_train_end)
            {
                "incident_id": "gt:bgl:test_day5",
                "dataset": "bgl",
                "component": "R01",
                "start_ts": fx.at(5, "02:15"),
                "end_ts": fx.at(5, "02:30"),
                "alert_count": 10,
                "alert_types": ["APPREAD"],
                "first_event_id": "bgl:999998",
            },
        ],
        columns=INCIDENT_COLUMNS,
    )
    combined = pd.concat([incidents_train, cheating_inc], ignore_index=True)
    assert check_historical_precedent(a, metrics, combined, fx.LOOKBACK) == check_historical_precedent(
        a, metrics, incidents_train, fx.LOOKBACK
    )


def test_precedent_finds_cross_component_precedents(metrics, incidents_train, roles):
    """real_spike's train precedents live on R00; an identical error_rate spike on R01 still finds them."""
    a_on_r01 = roles["real_spike"].model_copy(update={"component": "R01"})
    r = check_historical_precedent(a_on_r01, metrics, incidents_train, fx.LOOKBACK)
    assert r.points_to_real is True and r.value == 1.0


def test_precedent_empty_incidents_frame(metrics, roles):
    empty_inc = pd.DataFrame(columns=INCIDENT_COLUMNS)
    r_daily = check_historical_precedent(roles["daily_spike"], metrics, empty_inc, fx.LOOKBACK)
    assert r_daily.points_to_real is False and r_daily.value == 0.0
    r_blip = check_historical_precedent(roles["blip"], metrics, empty_inc, fx.LOOKBACK)
    assert r_blip.points_to_real is True and r_blip.value is None and r_blip.weight == 0.15


def test_precedent_new_template_and_sequence_surprise(metrics, incidents_train):
    t = fx.at(6, "14:00")
    new_tmpl = Anomaly(
        anomaly_id="bgl:new_template:R00:20050607T1400",
        dataset="bgl",
        component="R00",
        detector=DetectorType.NEW_TEMPLATE,
        window_start=t.to_pydatetime(),
        window_end=(t + fx.WINDOW).to_pydatetime(),
        metric_name="template",
        observed=1.0,
        expected=0.0,
        score=8.0,
        severity="CRITICAL",
        template_ids=["bgl_T999"],
        summary="Unseen template bgl_T999",
    )
    # Without events_train -> novel template, halved weight
    r0 = check_historical_precedent(new_tmpl, metrics, incidents_train, fx.LOOKBACK)
    assert r0.points_to_real is True and r0.value is None and r0.weight == 0.15
    assert "bgl_T999" in r0.detail and "never seen before" in r0.detail

    # With events_train showing a sequence template pair right before both R00 train incidents
    seq_anom = new_tmpl.model_copy(
        update={
            "anomaly_id": "bgl:sequence_surprise:R00:20050607T1400",
            "detector": DetectorType.SEQUENCE_SURPRISE,
            "metric_name": "sequence",
            "template_ids": ["bgl_T1", "bgl_T12"],
        }
    )
    events_train = pd.DataFrame(
        [
            {"timestamp": fx.at(1, "10:01"), "component": "R00", "template_id": "bgl_T1"},
            {"timestamp": fx.at(1, "10:02"), "component": "R00", "template_id": "bgl_T12"},
            {"timestamp": fx.at(3, "18:01"), "component": "R00", "template_id": "bgl_T1"},
            {"timestamp": fx.at(3, "18:03"), "component": "R00", "template_id": "bgl_T12"},
            # One isolated occurrence of bgl_T1 alone (not the full sequence pair) at a quiet time
            {"timestamp": fx.at(0, "12:01"), "component": "R01", "template_id": "bgl_T1"},
        ]
    )
    r_seq = check_historical_precedent(
        seq_anom, metrics, incidents_train, fx.LOOKBACK, events_train=events_train
    )
    assert r_seq.points_to_real is True and r_seq.value == 1.0 and r_seq.weight == 0.30


def test_precedent_sparse_zero_mad_metric_uses_std_fallback(metrics, incidents_train):
    """When >50% of train windows are 0 (MAD == 0), std fallback avoids matching every 1-event window."""
    m = metrics.copy()
    m["fatal_count"] = 0
    # Put tiny noise (1) in 10% of train windows, and huge spikes (50) right before the 2 train incidents
    m.loc[m.index[::10], "fatal_count"] = 1
    for day, hhmm in fx.PRECEDENT_SPIKES:
        m = _edit(m, "R00", "fatal_count", fx.at(day, hhmm), 50)
    t = fx.at(6, "14:00")
    a = Anomaly(
        anomaly_id="bgl:rate_spike:R00:20050607T1400",
        dataset="bgl",
        component="R00",
        detector=DetectorType.RATE_SPIKE,
        window_start=t.to_pydatetime(),
        window_end=(t + fx.WINDOW).to_pydatetime(),
        metric_name="fatal_count",
        observed=50.0,
        expected=0.0,
        score=20.0,
        severity="CRITICAL",
        summary="Fatal burst",
    )
    r = check_historical_precedent(a, m, incidents_train, fx.LOOKBACK)
    assert r.points_to_real is True and r.value == 1.0


# ------------------------------------------------------------ corroboration

def test_corroboration_toy_anomalies_are_isolated(roles):
    all_anoms = list(roles.values())
    for a in all_anoms:
        r = check_corroboration(a, all_anoms)
        assert isinstance(r, CheckResult) and r.name == "corroboration"
        assert r.points_to_real is False
        assert r.value == 0.0
        assert r.weight == 0.15
        assert "isolated signal" in r.detail


def test_corroboration_different_detector_same_component(roles):
    base = roles["real_spike"]
    t = pd.Timestamp(base.window_start) + pd.Timedelta("10min")
    other = base.model_copy(
        update={
            "anomaly_id": "bgl:corrected_error_trend:R00:20050607T1410",
            "detector": DetectorType.CORRECTED_ERROR_TREND,
            "window_start": t.to_pydatetime(),
            "window_end": (t + fx.WINDOW).to_pydatetime(),
        }
    )
    r = check_corroboration(base, [base, other])
    assert r.points_to_real is True and r.value == 1.0
    assert "corrected_error_trend on R00" in r.detail


def test_corroboration_same_detector_different_component(roles):
    base = roles["real_spike"]
    t = pd.Timestamp(base.window_start) - pd.Timedelta("15min")  # exact -15 min boundary
    other = base.model_copy(
        update={
            "anomaly_id": "bgl:error_burst:R01:20050607T1345",
            "component": "R01",
            "window_start": t.to_pydatetime(),
            "window_end": (t + fx.WINDOW).to_pydatetime(),
        }
    )
    r = check_corroboration(base, [base, other])
    assert r.points_to_real is True and r.value == 1.0
    assert "error_burst on R01" in r.detail


def test_corroboration_different_detector_different_component(roles):
    """Cross-service multi-signal case (e.g. OpenStack latency_spike + error_burst)."""
    base = roles["real_spike"]
    t = pd.Timestamp(base.window_start) + pd.Timedelta("15min")  # exact +15 min boundary
    other = base.model_copy(
        update={
            "anomaly_id": "bgl:new_template:R01:20050607T1415",
            "component": "R01",
            "detector": DetectorType.NEW_TEMPLATE,
            "window_start": t.to_pydatetime(),
            "window_end": (t + fx.WINDOW).to_pydatetime(),
        }
    )
    r = check_corroboration(base, [base, other])
    assert r.points_to_real is True and r.value == 1.0
    assert "new_template on R01" in r.detail


def test_corroboration_excludes_same_component_and_same_detector_persistence(roles):
    """Adjacent windows of the same detector on the same component are persistence, not corroboration."""
    base = roles["real_spike"]
    t = pd.Timestamp(base.window_start) + pd.Timedelta("5min")
    next_win = base.model_copy(
        update={
            "anomaly_id": "bgl:error_burst:R00:20050607T1405",
            "window_start": t.to_pydatetime(),
            "window_end": (t + fx.WINDOW).to_pydatetime(),
        }
    )
    r = check_corroboration(base, [base, next_win])
    assert r.points_to_real is False and r.value == 0.0


def test_corroboration_respects_window_minutes_and_dataset(roles):
    base = roles["real_spike"]
    t_outside = pd.Timestamp(base.window_start) + pd.Timedelta("20min")
    too_far = base.model_copy(
        update={
            "anomaly_id": "bgl:error_burst:R01:20050607T1420",
            "component": "R01",
            "window_start": t_outside.to_pydatetime(),
            "window_end": (t_outside + fx.WINDOW).to_pydatetime(),
        }
    )
    wrong_ds = base.model_copy(
        update={
            "anomaly_id": "openstack:error_burst:nova-api:20050607T1400",
            "dataset": "openstack",
            "component": "nova-api",
        }
    )
    assert check_corroboration(base, [base, too_far, wrong_ds], window_minutes=15).points_to_real is False
    assert check_corroboration(base, [base, too_far], window_minutes=20).points_to_real is True
