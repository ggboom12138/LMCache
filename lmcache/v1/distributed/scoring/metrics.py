# SPDX-License-Identifier: Apache-2.0
"""Prometheus metrics for the state_aware selection algorithm.

26 metric definitions (6 scoring + 19 raw gauges + 1 counter). The
metrics server serves /metrics on a configurable port (default :9091),
separate from the MP coordinator's :18081 endpoint.

Readings that cannot be obtained are reported as ``-1``, never ``0``
(zero is a valid measurement; ``-1`` means "we do not know").
"""

# Future
from __future__ import annotations

# Standard
from typing import Optional

# Third Party
from prometheus_client import Counter, Gauge, start_http_server

# First Party
from lmcache.v1.common.logging import init_logger

logger = init_logger(__name__)

# -----------------------------------------------------------------
# Module state
# -----------------------------------------------------------------

#: Whether the HTTP server has been successfully started (idempotence
#: guard: once started, subsequent calls to ``start_metrics_server``
#: are a no-op).  A failed attempt does not set this flag, so a later
#: call can retry on a different port.
_metrics_server_started = False


def start_metrics_server(port: int = 9091) -> None:
    """Start the metrics HTTP server on the given port.

    Idempotent: once successfully started, subsequent calls are a
    no-op.  A failure (port already in use, permissions) logs a
    warning and returns — the scoring pipeline works without the
    server; only observability is lost.

    Args:
        port: The TCP port to listen on (default 9091).
    """
    global _metrics_server_started
    if _metrics_server_started:
        return
    try:
        start_http_server(port)
        _metrics_server_started = True
        logger.info(
            "state_aware metrics server listening on :%d/metrics", port
        )
    except OSError as e:
        logger.warning(
            "state_aware metrics server failed to start on port %d: %s "
            "(scoring works without it; only observability is lost)",
            port,
            e,
        )


# -----------------------------------------------------------------
# Scoring metrics (6, labels: path, device)
# -----------------------------------------------------------------

#: Smoothed per-disk score in [0, 10000] after median -> EMA -> step.
ssd_score = Gauge(
    "lmcache_ssd_score",
    "Smoothed disk score [0, 10000]",
    ["path", "device"],
)

#: 1 = the disk is unknown (coverage < 0.5, routed to trickle weight);
#: 0 = normal.
ssd_unknown = Gauge(
    "lmcache_ssd_unknown",
    "1 = unknown (trickle weight); 0 = normal",
    ["path", "device"],
)

#: Fraction of sub-metric weight that was available in the last cycle.
ssd_coverage = Gauge(
    "lmcache_ssd_coverage",
    "Sub-metric coverage [0, 1]",
    ["path", "device"],
)

#: The raw (unsmoothed) aggregated score from the last cycle.
ssd_route_weight = Gauge(
    "lmcache_ssd_route_weight",
    "Raw score (unsmoothed) [0, 10000]",
    ["path", "device"],
)

#: The actual selection weight after the floor is applied.
ssd_pick_weight = Gauge(
    "lmcache_ssd_pick_weight",
    "Selection weight [0, 1]",
    ["path", "device"],
)

#: Per-sub-metric score in [0, 1]; -1 = not measured.
#: Labels: path, device, metric (one of the 15 sub-metric names).
ssd_sub_score = Gauge(
    "lmcache_ssd_sub_score",
    "Sub-metric score [0, 1]; -1 = not measured",
    ["path", "device", "metric"],
)


# -----------------------------------------------------------------
# Raw sensor gauges (19, labels: path, device)
# -----------------------------------------------------------------

ssd_raw_temp_c = Gauge(
    "lmcache_ssd_raw_temp_c",
    "Disk temperature in Celsius; -1 = unreadable",
    ["path", "device"],
)

ssd_raw_available_spare_pct = Gauge(
    "lmcache_ssd_raw_available_spare_pct",
    "Available spare blocks %; -1 = unreadable",
    ["path", "device"],
)

ssd_probe_w_bw_mbps = Gauge(
    "lmcache_ssd_probe_w_bw_mbps",
    "Probe write sequential bandwidth MB/s",
    ["path", "device"],
)

ssd_probe_r_bw_mbps = Gauge(
    "lmcache_ssd_probe_r_bw_mbps",
    "Probe read sequential bandwidth MB/s",
    ["path", "device"],
)

ssd_probe_w_iops = Gauge(
    "lmcache_ssd_probe_w_iops",
    "Probe write random IOPS",
    ["path", "device"],
)

ssd_probe_r_iops = Gauge(
    "lmcache_ssd_probe_r_iops",
    "Probe read random IOPS",
    ["path", "device"],
)

ssd_probe_w_lat_ms = Gauge(
    "lmcache_ssd_probe_w_lat_ms",
    "Probe write latency ms",
    ["path", "device"],
)

ssd_probe_r_lat_ms = Gauge(
    "lmcache_ssd_probe_r_lat_ms",
    "Probe read latency ms",
    ["path", "device"],
)

ssd_probe_age_seconds = Gauge(
    "lmcache_ssd_probe_age_seconds",
    "Seconds since last probe; -1 = never probed",
    ["path", "device"],
)

ssd_raw_write_latency_ms = Gauge(
    "lmcache_ssd_raw_write_latency_ms",
    "Average write latency ms",
    ["path", "device"],
)

ssd_sys_chassis_temp_c = Gauge(
    "lmcache_ssd_sys_chassis_temp_c",
    "Chassis temperature in Celsius; -1 = unreadable",
    ["path", "device"],
)

ssd_sys_cpu_temp_c = Gauge(
    "lmcache_ssd_sys_cpu_temp_c",
    "CPU temperature in Celsius; -1 = unreadable",
    ["path", "device"],
)

ssd_raw_cap_ratio = Gauge(
    "lmcache_ssd_raw_cap_ratio",
    "Disk used fraction [0, 1]",
    ["path", "device"],
)

ssd_raw_aqu_sz = Gauge(
    "lmcache_ssd_raw_aqu_sz",
    "Average I/O queue depth; -1 = unreadable",
    ["path", "device"],
)

ssd_raw_util_pct = Gauge(
    "lmcache_ssd_raw_util_pct",
    "Device busy time %; -1 = unreadable",
    ["path", "device"],
)

ssd_allocated_gb = Gauge(
    "lmcache_ssd_allocated_gb",
    "Per-disk declared capacity limit (GB)",
    ["path", "device"],
)

ssd_total_cache_gb = Gauge(
    "lmcache_ssd_total_cache_gb",
    "Total capacity limit across all paths (GB)",
    ["path", "device"],
)

ssd_used_gb = Gauge(
    "lmcache_ssd_used_gb",
    "Actual disk usage (GB)",
    ["path", "device"],
)

ssd_raw_pct_used = Gauge(
    "lmcache_ssd_raw_pct_used",
    "SMART percentage_used (0-100); -1 = unreadable",
    ["path", "device"],
)


# -----------------------------------------------------------------
# Counter (1, labels: path, device)
# -----------------------------------------------------------------

ssd_probe_failed_total = Counter(
    "lmcache_ssd_probe_failed_total",
    "Bandwidth probe failure count",
    ["path", "device"],
)
