# SPDX-License-Identifier: Apache-2.0
"""System collector for SSD-state-aware disk placement.

Reads raw metrics from the filesystem per disk (SMART data via
smartctl, temperatures via hwmon, I/O and capacity statistics from
sysfs and statvfs).  A metric that cannot be read is reported as
``None`` — the aggregation drops it from both the numerator and the
denominator, so an unreadable disk gets lower coverage rather than a
wrong score.
"""

# Future
from __future__ import annotations

# Standard
from pathlib import Path
from typing import Mapping, Optional
import json
import os
import random as _probe_random
import subprocess
import time

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.scoring import device_utils

logger = init_logger(__name__)

#: smartctl binary name; must be on PATH for SMART metrics to work.
_SMARTCTL = "smartctl"

#: Timeout for a single smartctl invocation in seconds.
_SMART_TIMEOUT_S = 5.0

#: Probe file name (hidden, deleted after each probe).
_PROBE_FILE = ".lmcache_probe"

#: Sequential probe size in bytes (256 MB).
_PROBE_SEQ_BYTES = 256 * 1024 * 1024

#: Random I/O block size in bytes (4 KB).
_PROBE_BLOCK = 4096

#: Number of random I/O operations per probe.
_PROBE_RANDOM_OPS = 1000


class MetricCollector:
    """Collect one round of raw metrics for one disk.

    Each call returns a dict with the 15 sub-metric raw values; the
    caller (the router) applies the curves.  Metrics that cannot be
    read are ``None``.
    """

    def __init__(self, mount_path: str) -> None:
        """Bind the collector to one mount point.

        Args:
            mount_path: The filesystem path the disk is mounted at.
        """
        self._mount = Path(mount_path)
        self._prev_io: Optional[tuple[float, dict[str, int]]] = None

    # -----------------------------------------------------------------
    # Public interface
    # -----------------------------------------------------------------

    def collect(self, enable_temp: bool = True) -> dict[str, Optional[float]]:
        """Gather one round of raw metrics for this disk.

        Args:
            enable_temp: When ``False``, all temperature metrics are
                returned as ``None`` (and the router disables the
                temperature gate).

        Returns:
            A dict of the 15 sub-metric raw values; unreadable metrics
            are ``None``.
        """
        smart = self._read_smart()
        temps: dict[str, Optional[float]] = {}
        if enable_temp:
            temps = self._read_temps(smart)
        io = self._read_io_rates()
        capacity = self._read_capacity()

        return {
            "wear_pct": smart.get("wear_pct"),
            "spare_pct": smart.get("spare_pct"),
            "capacity_used_ratio": capacity,
            **temps,
            **io,
        }

    # -----------------------------------------------------------------
    # Active performance probe
    # -----------------------------------------------------------------

    def probe_perf(self) -> dict[str, Optional[float]]:
        """Run an active bandwidth probe on this disk.

        Writes and reads a 256 MB test file sequentially (bandwidth),
        then does 1000 random 4 KB writes and reads (IOPS, latency).
        The test file is deleted after the probe.

        Returns:
            A dict with ``w_bw_mbps``, ``r_bw_mbps``, ``w_iops``,
            ``r_iops``, ``w_lat_ms``, ``r_lat_ms``.

        Raises:
            OSError: When the probe file cannot be written or read.
        """
        test_path = self._mount / _PROBE_FILE
        result: dict[str, Optional[float]] = {}
        try:
            # --- sequential write ---
            buffer = b"\x00" * _PROBE_SEQ_BYTES
            start = time.perf_counter()
            with open(test_path, "wb") as f:
                f.write(buffer)
            elapsed = time.perf_counter() - start
            result["w_bw_mbps"] = _PROBE_SEQ_BYTES / (1024 * 1024) / elapsed
            result["w_lat_ms"] = elapsed * 1000.0

            # --- sequential read ---
            start = time.perf_counter()
            with open(test_path, "rb") as f:
                _ = f.read()
            elapsed = time.perf_counter() - start
            result["r_bw_mbps"] = _PROBE_SEQ_BYTES / (1024 * 1024) / elapsed
            result["r_lat_ms"] = elapsed * 1000.0

            # --- random write (4K) ---
            block = b"\x00" * _PROBE_BLOCK
            fd = os.open(test_path, os.O_WRONLY)
            try:
                start = time.perf_counter()
                for _ in range(_PROBE_RANDOM_OPS):
                    offset = _probe_random.randrange(
                        0, _PROBE_SEQ_BYTES - _PROBE_BLOCK
                    )
                    os.pwrite(fd, block, offset)
                elapsed = time.perf_counter() - start
            finally:
                os.close(fd)
            result["w_iops"] = _PROBE_RANDOM_OPS / elapsed

            # --- random read (4K) ---
            fd = os.open(test_path, os.O_RDONLY)
            try:
                start = time.perf_counter()
                for _ in range(_PROBE_RANDOM_OPS):
                    offset = _probe_random.randrange(
                        0, _PROBE_SEQ_BYTES - _PROBE_BLOCK
                    )
                    os.pread(fd, _PROBE_BLOCK, offset)
                elapsed = time.perf_counter() - start
            finally:
                os.close(fd)
            result["r_iops"] = _PROBE_RANDOM_OPS / elapsed

            return result
        finally:
            try:
                test_path.unlink()
            except OSError:
                pass

    # -----------------------------------------------------------------
    # SMART data
    # -----------------------------------------------------------------

    def _read_smart(self) -> dict[str, Optional[float]]:
        """Read wear, spare and temperature from smartctl JSON output."""
        device = device_utils.find_block_device(str(self._mount))
        if device is None:
            return {}
        try:
            result = subprocess.run(
                [_SMARTCTL, "-A", "--json", device],
                capture_output=True,
                text=True,
                timeout=_SMART_TIMEOUT_S,
            )
            # smartctl uses a bitmask exit code; bit 2 (value 4) means
            # "some warning" but the JSON payload is still valid.  Only
            # a JSON parse failure means we truly have no data.
            data = json.loads(result.stdout)
        except (
            FileNotFoundError,
            subprocess.TimeoutExpired,
            json.JSONDecodeError,
        ):
            return {}

        out: dict[str, Optional[float]] = {}
        wear = self._extract_nvme_wear(data)
        spare = self._extract_nvme_spare(data)
        temp = self._extract_nvme_temp(data)
        if wear is not None:
            out["wear_pct"] = wear
        if spare is not None:
            out["spare_pct"] = spare
        if temp is not None:
            out["nvme_temp_c"] = temp
        return out

    @staticmethod
    def _extract_nvme_wear(data: dict) -> Optional[float]:
        """Extract NVMe "Percentage Used" from smartctl JSON."""
        try:
            items = data["nvme_smart_health_information_log"]
            used = items.get("percentage_used")
            if used is not None:
                return float(used)
        except (KeyError, TypeError, ValueError):
            pass
        return None

    @staticmethod
    def _extract_nvme_spare(data: dict) -> Optional[float]:
        """Extract NVMe "Available Spare" from smartctl JSON."""
        try:
            items = data["nvme_smart_health_information_log"]
            spare = items.get("available_spare")
            if spare is not None:
                return float(spare)
        except (KeyError, TypeError, ValueError):
            pass
        return None

    @staticmethod
    def _extract_nvme_temp(data: dict) -> Optional[float]:
        """Extract NVMe temperature from smartctl JSON."""
        try:
            items = data["nvme_smart_health_information_log"]
            temp = items.get("temperature")
            if temp is not None:
                return float(temp)
        except (KeyError, TypeError, ValueError):
            pass
        # some smartctl versions expose it at the top level
        try:
            temp = data.get("temperature")
            if temp is not None:
                return float(temp)
        except (TypeError, ValueError):
            pass
        return None

    # -----------------------------------------------------------------
    # Temperature
    # -----------------------------------------------------------------

    def _read_temps(
        self, smart: Mapping[str, Optional[float]]
    ) -> dict[str, Optional[float]]:
        """Read disk/chassis/cpu temperatures."""
        return {
            "disk_temp_c": self._read_disk_temp(smart),
            "chassis_temp_c": self._read_chassis_temp(),
            "cpu_temp_c": self._read_cpu_temp(),
        }

    @staticmethod
    def _read_disk_temp(smart: Mapping[str, Optional[float]]) -> Optional[float]:
        """Disk temperature from smartctl NVMe data, or hwmon as fallback."""
        # NVMe temperature extracted by _read_smart
        nvme_temp = smart.get("nvme_temp_c")
        if nvme_temp is not None:
            return nvme_temp
        # hwmon fallback (SATA drives with hwmon sensors)
        return device_utils.find_disk_temp()

    def _read_chassis_temp(self) -> Optional[float]:
        """Chassis/ambient temperature from hwmon."""
        return device_utils.find_hwmon_temp("ambient")

    def _read_cpu_temp(self) -> Optional[float]:
        """CPU package temperature from hwmon."""
        return device_utils.find_hwmon_temp("package id 0")

    # -----------------------------------------------------------------
    # I/O rates
    # -----------------------------------------------------------------

    def _read_io_rates(self) -> dict[str, Optional[float]]:
        """Compute I/O rate metrics from two consecutive stat reads."""
        device = device_utils.find_block_device(str(self._mount))
        if device is None:
            return self._empty_io()

        try:
            stats = device_utils.read_block_stat(device)
        except OSError:
            return self._empty_io()

        now = time.monotonic()
        if self._prev_io is None:
            self._prev_io = (now, stats)
            return self._empty_io()

        prev_time, prev = self._prev_io
        elapsed = now - prev_time
        if elapsed <= 0:
            return self._empty_io()
        self._prev_io = (now, stats)

        delta = {k: stats.get(k, 0) - prev.get(k, 0) for k in stats}
        r_ios = delta.get("read_ios", 0) + delta.get("write_ios", 0)

        r_bw = delta.get("read_sectors", 0) * 512.0 / elapsed / 1e6
        w_bw = delta.get("write_sectors", 0) * 512.0 / elapsed / 1e6
        r_iops = delta.get("read_ios", 0) / elapsed
        w_iops = delta.get("write_ios", 0) / elapsed

        read_ms = delta.get("read_ms", 0)
        write_ms = delta.get("write_ms", 0)
        io_ms = delta.get("io_ms", 0)
        weighted_ms = delta.get("weighted_ms", 0)

        r_lat = read_ms / max(delta.get("read_ios", 0), 1)
        w_lat = write_ms / max(delta.get("write_ios", 0), 1)
        util = min(io_ms / (elapsed * 1000.0), 1.0)
        aqu_sz = weighted_ms / 1000.0 / elapsed
        await_ms = io_ms / max(r_ios, 1)

        return {
            "w_bw_mbs": w_bw,
            "w_iops": w_iops,
            "w_lat_ms": w_lat,
            "r_bw_mbs": r_bw,
            "r_iops": r_iops,
            "r_lat_ms": r_lat,
            "util": util,
            "aqu_sz": aqu_sz,
            "await_ms": await_ms,
        }

    @staticmethod
    def _empty_io() -> dict[str, Optional[float]]:
        return {
            "w_bw_mbs": None,
            "w_iops": None,
            "w_lat_ms": None,
            "r_bw_mbs": None,
            "r_iops": None,
            "r_lat_ms": None,
            "util": None,
            "aqu_sz": None,
            "await_ms": None,
        }

    # -----------------------------------------------------------------
    # Capacity
    # -----------------------------------------------------------------

    def _read_capacity(self) -> Optional[float]:
        """Read the used fraction of the filesystem containing the mount."""
        try:
            vfs = os.statvfs(self._mount)
            total = vfs.f_blocks * vfs.f_frsize
            if total <= 0:
                return None
            # f_bavail: blocks available to unprivileged users (excludes
            # reserved blocks, matching df reports)
            available = vfs.f_bavail * vfs.f_frsize
            return 1.0 - available / total
        except (OSError, AttributeError):
            # AttributeError: os.statvfs does not exist on non-POSIX
            return None
