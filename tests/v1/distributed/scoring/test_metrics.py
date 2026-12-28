# SPDX-License-Identifier: Apache-2.0
"""Prometheus metrics for the state_aware selection algorithm.

26 metric definitions (6 scoring + 20 collection), 25 always-output
(the Counter only appears on failure). sub_score produces 15 time
series per disk via the metric label.
"""

# Standard
import socket

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.scoring import metrics

SUB_METRIC_NAMES = [
    "wear", "spare",
    "capacity", "disk_temp", "chassis_temp", "cpu_temp",
    "aqu_sz", "await", "util",
    "w_bw", "w_iops", "w_lat", "r_bw", "r_iops", "r_lat",
]

_TWO_LABEL_SCORING = [
    "ssd_score",
    "ssd_unknown",
    "ssd_coverage",
    "ssd_route_weight",
    "ssd_pick_weight",
]

_TWO_LABEL_RAW = [
    "ssd_raw_temp_c",
    "ssd_raw_available_spare_pct",
    "ssd_probe_w_bw_mbps",
    "ssd_probe_r_bw_mbps",
    "ssd_probe_w_iops",
    "ssd_probe_r_iops",
    "ssd_probe_w_lat_ms",
    "ssd_probe_r_lat_ms",
    "ssd_probe_age_seconds",
    "ssd_raw_write_latency_ms",
    "ssd_sys_chassis_temp_c",
    "ssd_sys_cpu_temp_c",
    "ssd_raw_cap_ratio",
    "ssd_raw_aqu_sz",
    "ssd_raw_util_pct",
    "ssd_allocated_gb",
    "ssd_total_cache_gb",
    "ssd_used_gb",
    "ssd_raw_pct_used",
]


@pytest.fixture(autouse=True)
def _reset_metrics_server():
    """Reset the server-started flag so each test gets a clean state."""
    metrics._metrics_server_started = False
    yield
    metrics._metrics_server_started = False


class TestScoringMetricDefinitions:
    """The 6 scoring metrics exist with the right name and labels."""

    @pytest.mark.parametrize("attr", _TWO_LABEL_SCORING)
    def test_two_label_scoring_gauge(self, attr: str) -> None:
        gauge = getattr(metrics, attr)
        assert gauge is not None
        assert set(gauge._labelnames) == {"path", "device"}

    def test_sub_score_has_three_labels(self) -> None:
        assert set(metrics.ssd_sub_score._labelnames) == {
            "path", "device", "metric"
        }


class TestRawMetricDefinitions:
    """The 19 raw gauges + 1 Counter exist with the right labels."""

    @pytest.mark.parametrize("attr", _TWO_LABEL_RAW)
    def test_two_label_raw_gauge(self, attr: str) -> None:
        gauge = getattr(metrics, attr)
        assert gauge is not None
        assert set(gauge._labelnames) == {"path", "device"}

    def test_probe_failed_is_counter(self) -> None:
        counter = metrics.ssd_probe_failed_total
        assert counter is not None
        assert set(counter._labelnames) == {"path", "device"}


class TestMetricValues:
    """Each metric can be set; -1 means unreadable."""

    @pytest.mark.parametrize("attr", _TWO_LABEL_SCORING)
    def test_scoring_gauge_accepts_value(self, attr: str) -> None:
        gauge = getattr(metrics, attr)
        gauge.labels(path="/mnt/d0", device="sda").set(8500.0)
        # no exception is the assertion

    def test_sub_score_accepts_all_15_metric_labels(self) -> None:
        for name in SUB_METRIC_NAMES:
            metrics.ssd_sub_score.labels(
                path="/mnt/d0", device="sda", metric=name
            ).set(0.5)

    @pytest.mark.parametrize("attr", _TWO_LABEL_RAW)
    def test_raw_gauge_accepts_negative_one(self, attr: str) -> None:
        gauge = getattr(metrics, attr)
        gauge.labels(path="/mnt/d0", device="sda").set(-1.0)

    def test_probe_counter_increments(self) -> None:
        metrics.ssd_probe_failed_total.labels(
            path="/mnt/d0", device="sda"
        ).inc()


class TestSubScoreMetricNames:
    """sub_score works with exactly the 15 sub-metric names."""

    def test_fifteen_names(self) -> None:
        assert len(SUB_METRIC_NAMES) == 15

    def test_names_match_global_weights(self) -> None:
        from lmcache.v1.distributed.scoring.scorer import GLOBAL_WEIGHTS
        assert set(SUB_METRIC_NAMES) == set(GLOBAL_WEIGHTS.keys())


class TestMetricsServer:
    """start_metrics_server is idempotent and failure-tolerant."""

    def test_start_is_idempotent(self) -> None:
        metrics.start_metrics_server(port=19091)
        metrics.start_metrics_server(port=19091)

    def test_port_in_use_does_not_raise(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 19092))
        sock.listen(1)
        try:
            metrics.start_metrics_server(port=19092)
        finally:
            sock.close()
