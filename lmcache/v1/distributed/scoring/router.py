# SPDX-License-Identifier: Apache-2.0
"""Disk selection router for SSD-state-aware placement.

The router owns one ``MetricCollector`` and one ``Smoother`` per disk,
runs the collection/scoring cycle in a background thread, and picks a
disk for each new key with a beta-weighted random sample.
"""

# Future
from __future__ import annotations

# Standard
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Mapping, Optional
import os
import random
import threading
import time

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.scoring import curves
from lmcache.v1.distributed.scoring import device_utils
from lmcache.v1.distributed.scoring import metrics
from lmcache.v1.distributed.scoring.collector import MetricCollector
from lmcache.v1.distributed.scoring.scorer import (
    MIN_COVERAGE,
    Smoother,
    aggregate,
)

logger = init_logger(__name__)

# -----------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------


@dataclass(frozen=True)
class StateAwareConfig:
    """Tunables for the state_aware selection algorithm.

    Attributes:
        score_interval: Seconds between collection/scoring cycles.
        enable_temp: When ``False``, temperature metrics are not
            collected and the temperature gate is disabled.
        beta: The power applied to the normalized score when
            computing selection weights; higher values make the
            router more aggressively prefer high-scoring disks.
    """

    score_interval: float = 300.0
    enable_temp: bool = True
    beta: float = 2.0


# -----------------------------------------------------------------
# Constants
# -----------------------------------------------------------------

#: Default power applied to the normalized score.
BETA_DEFAULT = 2.0

#: All non-zero weights are lifted to at least this fraction of the
#: maximum weight, so a weak disk is never fully starved.
WEIGHT_FLOOR_RATIO = 0.03

#: Unknown disks (coverage < MIN_COVERAGE) get this trickle weight:
#: unknown means we cannot see the disk, not that it is broken.
#: A trickle keeps it receiving enough writes to eventually collect
#: enough data to become known.
STATE_MIN_WEIGHT = 0.05

#: A disk at or above this temperature is gated (never selected).
TEMP_REJECT_C = 75.0


def _next_probe_time() -> float:
    """Return the epoch timestamp of the next 02:00 local time.

    Probes run at startup and then daily at 02:00, avoiding
    competition with business I/O during peak hours.

    Returns:
        The Unix timestamp of the next 02:00 local time.
    """
    now = datetime.now()
    next_time = now.replace(hour=2, minute=0, second=0, microsecond=0)
    if next_time <= now:
        next_time += timedelta(days=1)
    return next_time.timestamp()


# -----------------------------------------------------------------
# The router
# -----------------------------------------------------------------


class StateRouter:
    """Beta-weighted random disk selection based on SSD state scores.

    The router is created by the ``fs_multi`` adapter when
    ``selection_algo == "state_aware"``.  It runs a background thread
    that periodically collects raw metrics from every disk, scores
    them through the curve/aggregation/smoothing pipeline, and then
    serves picks from the resulting weights.
    """

    def __init__(
        self,
        paths: list[str],
        collector: Optional[type] = None,
        score_interval: float = 300.0,
        enable_temp: bool = True,
        beta: float = 2.0,
        per_disk_capacity_gb: float = 0.0,
    ) -> None:
        """Build the router.

        Args:
            paths: The mount-point paths of the disks, in the same
                order as the adapter's ``paths`` list.
            collector: An optional MetricCollector class override (for
                testing).  When ``None``, the default
                ``MetricCollector`` is used.
            score_interval: Seconds between collection cycles.
            enable_temp: When ``False``, temperature metrics are not
                collected and the temperature gate is disabled.
            beta: The power applied to the normalized score when
                computing selection weights.
            per_disk_capacity_gb: The declared per-disk capacity limit,
                for the allocated_gb / total_cache_gb metrics.

        Raises:
            ValueError: If fewer than 2 paths are given.
        """
        if len(paths) < 2:
            raise ValueError(
                "state_aware selection requires at least 2 paths, "
                f"got {len(paths)}"
            )
        self._paths = list(paths)
        self._score_interval = score_interval
        self._enable_temp = enable_temp
        self._beta = beta
        self._per_disk_capacity_gb = per_disk_capacity_gb
        self._lock = threading.Lock()

        self._devices = [
            device_utils.find_block_device(p) or "unknown"
            for p in self._paths
        ]

        collector_cls = collector or MetricCollector
        self._collectors = [collector_cls(p) for p in self._paths]
        self._smoothers = [Smoother() for _ in self._paths]

        # Per-disk state, guarded by _lock
        self._scores: list[int] = [0] * len(paths)
        self._coverages: list[float] = [0.0] * len(paths)
        self._disk_temps: list[Optional[float]] = [None] * len(paths)

        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        # Probe state (updated by _run_probes, read by _publish_metrics)
        self._probe_results: list[Optional[dict[str, Optional[float]]]] = [
            None
        ] * len(paths)
        self._probe_times: list[Optional[float]] = [None] * len(paths)

        # Start the :9091 metrics server (idempotent, failure-tolerant)
        metrics.start_metrics_server()

    # -----------------------------------------------------------------
    # Public interface
    # -----------------------------------------------------------------

    def pick(self, rng: random.Random, num_disks: int, key: object) -> int:
        """Select a disk index for a new key.

        Args:
            rng: The adapter's random number generator.
            num_disks: The number of disks (must match construction).
            key: The object key (ignored; state is per-disk, not
                per-key).

        Returns:
            The selected disk index in [0, len(paths)).

        Raises:
            RuntimeError: When no disk is eligible (all gated or
                unknown).
        """
        with self._lock:
            weights = self._weights_unlocked()

        total = sum(weights)
        if total <= 0:
            # All disks gated (temperature >= 75C): fall back to random
            # rather than crash; the sensor readings might be wrong, and
            # writing to a hot disk is better than failing the adapter.
            return rng.randrange(len(self._paths))

        point = rng.random() * total
        cumulative = 0.0
        for i, w in enumerate(weights):
            cumulative += w
            if point < cumulative:
                return i
        return len(weights) - 1

    def weights(self) -> list[float]:
        """Return the current selection weight for each disk.

        Returns:
            A list of non-negative floats, one per disk.
        """
        with self._lock:
            return self._weights_unlocked()

    def scores(self) -> list[int]:
        """Return the current smoothed score for each disk."""
        with self._lock:
            return list(self._scores)

    def coverages(self) -> list[float]:
        """Return the current coverage for each disk."""
        with self._lock:
            return list(self._coverages)

    # -----------------------------------------------------------------
    # Test seams
    # -----------------------------------------------------------------

    def inject_scores(
        self, entries: list[tuple[int, float, float, Optional[float]]]
    ) -> None:
        """Directly set per-disk scores, bypassing curves and smoothing.

        Args:
            entries: A list of ``(disk_index, score, coverage,
                disk_temp)`` tuples.
        """
        with self._lock:
            for idx, score, coverage, temp in entries:
                self._scores[idx] = score
                self._coverages[idx] = coverage
                self._disk_temps[idx] = temp

    def refresh_from(self, raw_by_path: Mapping[str, Mapping]) -> None:
        """Run the scoring pipeline from injected raw metrics.

        Applies curves -> aggregation -> smoothing -> state update ->
        metrics publish for each disk, in the path order given at
        construction.

        Args:
            raw_by_path: A mapping from mount path to a dict of raw
                metric values (unreadable metrics as ``None``).
        """
        subscores_list: list[dict] = []
        for path in self._paths:
            raw = dict(raw_by_path.get(path, {}))
            if not self._enable_temp:
                for key in ("disk_temp_c", "chassis_temp_c", "cpu_temp_c"):
                    raw[key] = None
            subscores = self._apply_curves(raw)
            subscores_list.append(subscores)

        raw_scores: list[int] = []
        with self._lock:
            for i, subscores in enumerate(subscores_list):
                score, coverage = aggregate(subscores)
                raw_scores.append(score)
                smoothed = self._smoothers[i].push(score)
                self._scores[i] = smoothed
                self._coverages[i] = coverage
                raw = raw_by_path.get(self._paths[i], {})
                self._disk_temps[i] = raw.get("disk_temp_c")
            weights = self._weights_unlocked()

        self._publish_metrics(
            subscores_list, raw_by_path, raw_scores, weights
        )

    # -----------------------------------------------------------------
    # Background thread (used with a real collector)
    # -----------------------------------------------------------------

    def start(self) -> None:
        """Start the background collection thread."""
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="state-router"
        )
        self._thread.start()

    def close(self) -> None:
        """Stop the background thread."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def _run(self) -> None:
        """The background collection loop.

        Collection runs every ``score_interval``. Probes run once at
        startup and then daily at 02:00 local time (not on every
        cycle, to avoid competing with business I/O).
        """
        # Startup probe
        self._run_probes()
        next_probe = _next_probe_time()
        while not self._stop_event.is_set():
            try:
                raw_by_path = {}
                for i, collector in enumerate(self._collectors):
                    raw = collector.collect(enable_temp=self._enable_temp)
                    raw_by_path[self._paths[i]] = raw
                self.refresh_from(raw_by_path)
            except Exception:
                logger.exception("state_aware: collection cycle failed")
            if time.time() >= next_probe:
                self._run_probes()
                next_probe = _next_probe_time()
            self._stop_event.wait(self._score_interval)

    def _run_probes(self) -> None:
        """Run the active bandwidth probe on every disk.

        A probe failure increments the ``probe_failed_total`` counter
        for that disk and leaves the previous probe results (and the
        age timestamp) in place, so a single failed probe does not
        erase the last known performance.
        """
        for i, collector in enumerate(self._collectors):
            try:
                result = collector.probe_perf()
                self._probe_results[i] = result
                self._probe_times[i] = time.monotonic()
            except Exception:
                logger.exception(
                    "state_aware: probe failed for %s", self._paths[i]
                )
                metrics.ssd_probe_failed_total.labels(
                    path=self._paths[i], device=self._devices[i]
                ).inc()

    # -----------------------------------------------------------------
    # Metrics publishing
    # -----------------------------------------------------------------

    def _publish_metrics(
        self,
        subscores_list: list[dict],
        raw_by_path: Mapping[str, Mapping],
        raw_scores: list[int],
        weights: list[float],
    ) -> None:
        """Write the current cycle's state into every Prometheus gauge.

        Args:
            subscores_list: Per-disk sub-metric scores from curves.
            raw_by_path: The raw metric dict per disk.
            raw_scores: The raw (unsmoothed) aggregate scores.
            weights: The final selection weights after the floor.
        """
        for i, path in enumerate(self._paths):
            device = self._devices[i]
            labels = {"path": path, "device": device}
            raw = raw_by_path.get(path, {})

            # -- scoring gauges --
            metrics.ssd_score.labels(**labels).set(self._scores[i])
            metrics.ssd_unknown.labels(**labels).set(
                1 if self._coverages[i] < MIN_COVERAGE else 0
            )
            metrics.ssd_coverage.labels(**labels).set(self._coverages[i])
            metrics.ssd_route_weight.labels(**labels).set(raw_scores[i])
            metrics.ssd_pick_weight.labels(**labels).set(weights[i])

            # -- sub-metric scores (metric label = 15 names) --
            for name, value in subscores_list[i].items():
                metrics.ssd_sub_score.labels(
                    **labels, metric=name
                ).set(value if value is not None else -1.0)

            # -- raw sensor gauges (-1 = unreadable) --
            metrics.ssd_raw_temp_c.labels(**labels).set(
                raw.get("disk_temp_c") if raw.get("disk_temp_c") is not None else -1.0
            )
            metrics.ssd_raw_available_spare_pct.labels(**labels).set(
                raw.get("spare_pct") if raw.get("spare_pct") is not None else -1.0
            )
            metrics.ssd_raw_pct_used.labels(**labels).set(
                raw.get("wear_pct") if raw.get("wear_pct") is not None else -1.0
            )
            metrics.ssd_sys_chassis_temp_c.labels(**labels).set(
                raw.get("chassis_temp_c") if raw.get("chassis_temp_c") is not None else -1.0
            )
            metrics.ssd_sys_cpu_temp_c.labels(**labels).set(
                raw.get("cpu_temp_c") if raw.get("cpu_temp_c") is not None else -1.0
            )
            metrics.ssd_raw_cap_ratio.labels(**labels).set(
                raw.get("capacity_used_ratio") if raw.get("capacity_used_ratio") is not None else -1.0
            )
            metrics.ssd_raw_aqu_sz.labels(**labels).set(
                raw.get("aqu_sz") if raw.get("aqu_sz") is not None else -1.0
            )
            metrics.ssd_raw_write_latency_ms.labels(**labels).set(
                raw.get("await_ms") if raw.get("await_ms") is not None else -1.0
            )

            util_raw = raw.get("util")
            metrics.ssd_raw_util_pct.labels(**labels).set(
                util_raw * 100.0 if util_raw is not None else -1.0
            )

            # -- probe gauges (from probe_perf(), not sysfs; -1 = never probed) --
            probe = self._probe_results[i]
            if probe is not None:
                for raw_key, gauge in (
                    ("w_bw_mbps", metrics.ssd_probe_w_bw_mbps),
                    ("r_bw_mbps", metrics.ssd_probe_r_bw_mbps),
                    ("w_iops", metrics.ssd_probe_w_iops),
                    ("r_iops", metrics.ssd_probe_r_iops),
                    ("w_lat_ms", metrics.ssd_probe_w_lat_ms),
                    ("r_lat_ms", metrics.ssd_probe_r_lat_ms),
                ):
                    val = probe.get(raw_key)
                    gauge.labels(**labels).set(
                        val if val is not None else -1.0
                    )
                probe_time = self._probe_times[i]
                metrics.ssd_probe_age_seconds.labels(**labels).set(
                    time.monotonic() - probe_time
                    if probe_time is not None
                    else -1.0
                )
            else:
                for gauge in (
                    metrics.ssd_probe_w_bw_mbps,
                    metrics.ssd_probe_r_bw_mbps,
                    metrics.ssd_probe_w_iops,
                    metrics.ssd_probe_r_iops,
                    metrics.ssd_probe_w_lat_ms,
                    metrics.ssd_probe_r_lat_ms,
                    metrics.ssd_probe_age_seconds,
                ):
                    gauge.labels(**labels).set(-1.0)

            # -- capacity gauges --
            metrics.ssd_allocated_gb.labels(**labels).set(
                self._per_disk_capacity_gb
            )
            metrics.ssd_total_cache_gb.labels(**labels).set(
                self._per_disk_capacity_gb * len(self._paths)
            )
            used_gb = self._disk_used_gb(path)
            metrics.ssd_used_gb.labels(**labels).set(
                used_gb if used_gb is not None else -1.0
            )

    @staticmethod
    def _disk_used_gb(path: str) -> Optional[float]:
        """Compute the used capacity of a mount point in GiB."""
        try:
            vfs = os.statvfs(path)
            total = vfs.f_blocks * vfs.f_frsize
            available = vfs.f_bavail * vfs.f_frsize
            return (total - available) / (1024.0 ** 3)
        except (OSError, AttributeError):
            # AttributeError: os.statvfs does not exist on non-POSIX
            return None

    # -----------------------------------------------------------------
    # Internals
    # -----------------------------------------------------------------

    def _apply_curves(self, raw: Mapping) -> dict[str, Optional[float]]:
        """Apply curve functions to raw metric values."""
        return {
            "wear": curves.wear_curve(raw.get("wear_pct")),
            "spare": curves.spare_curve(raw.get("spare_pct")),
            "capacity": curves.capacity_curve(raw.get("capacity_used_ratio")),
            "disk_temp": curves.temp_curve(
                raw.get("disk_temp_c"),
                curves.DISK_TEMP_LOW_C,
                curves.DISK_TEMP_HIGH_C,
            ),
            "chassis_temp": curves.temp_curve(
                raw.get("chassis_temp_c"),
                curves.CHASSIS_TEMP_LOW_C,
                curves.CHASSIS_TEMP_HIGH_C,
            ),
            "cpu_temp": curves.temp_curve(
                raw.get("cpu_temp_c"),
                curves.CPU_TEMP_LOW_C,
                curves.CPU_TEMP_HIGH_C,
            ),
            "aqu_sz": curves.queue_curve(raw.get("aqu_sz")),
            "await": curves.latency_curve(raw.get("await_ms")),
            "util": curves.util_curve(raw.get("util")),
            "w_bw": curves.blend_perf(
                curves.tier_score(raw.get("w_bw_mbs"), curves.W_BW_TIERS),
                None,
            ),
            "w_iops": curves.blend_perf(
                curves.tier_score(raw.get("w_iops"), curves.W_IOPS_TIERS),
                None,
            ),
            "w_lat": curves.blend_perf(
                curves.tier_score(raw.get("w_lat_ms"), curves.W_LAT_TIERS),
                None,
            ),
            "r_bw": curves.blend_perf(
                curves.tier_score(raw.get("r_bw_mbs"), curves.R_BW_TIERS),
                None,
            ),
            "r_iops": curves.blend_perf(
                curves.tier_score(raw.get("r_iops"), curves.R_IOPS_TIERS),
                None,
            ),
            "r_lat": curves.blend_perf(
                curves.tier_score(raw.get("r_lat_ms"), curves.R_LAT_TIERS),
                None,
            ),
        }

    def _weights_unlocked(self) -> list[float]:
        """Compute selection weights (must hold ``self._lock``)."""
        raw_weights = []
        for i in range(len(self._paths)):
            # Temperature gate: a known-hot disk gets zero
            if (
                self._enable_temp
                and self._disk_temps[i] is not None
                and self._disk_temps[i] >= TEMP_REJECT_C
            ):
                raw_weights.append(0.0)
                continue
            # Unknown disk: cannot see it, not broken — trickle
            # weight so it keeps receiving enough writes to become
            # known
            if self._coverages[i] < MIN_COVERAGE:
                raw_weights.append(STATE_MIN_WEIGHT)
                continue
            # Known disk: score-based weight
            score = self._scores[i]
            if score <= 0:
                raw_weights.append(0.0)
                continue
            raw_weights.append((score / 10000.0) ** self._beta)

        max_weight = max(raw_weights) if raw_weights else 0.0
        if max_weight <= 0:
            return [0.0] * len(raw_weights)

        floor = max_weight * WEIGHT_FLOOR_RATIO
        return [w if w <= 0 else max(w, floor) for w in raw_weights]
