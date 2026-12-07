"""Phase 2 tests: seasonality and persistence checks."""
from __future__ import annotations

import pandas as pd
import pytest

from logpulse.agents.skeptic import checks
from logpulse.agents.skeptic.checks import check_persistence, check_seasonality
from logpulse.contracts import Anomaly, CheckResult, DetectorType

from . import fixtures as fx


@pytest.fixture(scope="module")
def metrics() -> pd.DataFrame:
    return fx.make_toy_metrics()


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


def test_leaky_metric_is_refused(metrics, roles):
    a = roles["real_spike"].model_copy(update={"metric_name": "alert_count"})
    with pytest.raises(ValueError):
        check_seasonality(a, metrics)
    with pytest.raises(ValueError):
        check_persistence(a, metrics)


def test_checks_do_not_need_ground_truth_columns(metrics, roles):
    clean = metrics.drop(columns=["alert_count"])
    poisoned = metrics.assign(alert_count=12345)
    for a in roles.values():
        assert check_seasonality(a, clean) == check_seasonality(a, metrics) == check_seasonality(a, poisoned)
        assert check_persistence(a, clean) == check_persistence(a, metrics) == check_persistence(a, poisoned)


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


def test_custom_weight_is_passed_through(metrics, roles):
    assert check_seasonality(roles["blip"], metrics, weight=0.5).weight == 0.5
    assert check_persistence(roles["blip"], metrics, weight=0.5).weight == 0.5
    assert checks.DEFAULT_CHECK_WEIGHTS["seasonality"] == checks.DEFAULT_CHECK_WEIGHTS["persistence"] == 0.20


def test_results_round_trip_through_json(metrics, roles):
    for a in roles.values():
        for r in (check_seasonality(a, metrics), check_persistence(a, metrics)):
            assert CheckResult.model_validate(r.model_dump(mode="json")) == r
