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
from typing import Any, Mapping, Optional
import json
import mmap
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

#: Number of random write operations per probe (design: 200).
_PROBE_W_RANDOM_OPS = 200

#: Number of random read operations per probe (design: 1000).
_PROBE_R_RANDOM_OPS = 1000

#: Number of individual I/Os for the minimum-latency measurement.
_PROBE_LAT_OPS = 8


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

        Writes a 256 MB test file with O_DIRECT (falls back to
        buffered I/O + fsync when O_DIRECT is not supported), then
        measures sequential write/read bandwidth, random write IOPS
        (200 ops) and random read IOPS (1000 ops), and the minimum
        latency of 8 individual 4 KB writes and reads. The test file
        is deleted after the probe.

        Returns:
            A dict with ``w_bw_mbps``, ``r_bw_mbps``, ``w_iops``,
            ``r_iops``, ``w_lat_ms``, ``r_lat_ms``.

        Raises:
            OSError: When the probe file cannot be written or read.
        """
        test_path = self._mount / _PROBE_FILE
        result: dict[str, Optional[float]] = {}

        use_direct = self._try_o_direct()

        try:
            # === Phase 1: sequential write (256MB) + fsync ===
            w_flags = os.O_WRONLY | os.O_CREAT
            if use_direct:
                w_flags |= os.O_DIRECT
            fd = os.open(test_path, w_flags)
            try:
                buf = self._make_buffer(_PROBE_SEQ_BYTES, use_direct)
                start = time.perf_counter()
                if use_direct:
                    os.pwrite(fd, buf, 0)
                else:
                    os.write(fd, bytes(buf))
                os.fsync(fd)
                elapsed = time.perf_counter() - start
                result["w_bw_mbps"] = _PROBE_SEQ_BYTES / (1024**2) / elapsed
                if isinstance(buf, mmap.mmap):
                    buf.close()
            finally:
                os.close(fd)

            # === Phase 2: random write (200 × 4K) → w_iops ===
            fd = os.open(test_path, os.O_WRONLY | (os.O_DIRECT if use_direct else 0))
            try:
                block = self._make_buffer(_PROBE_BLOCK, use_direct)
                offsets = self._random_offsets(_PROBE_W_RANDOM_OPS)
                start = time.perf_counter()
                for offset in offsets:
                    os.pwrite(fd, block, offset)
                elapsed = time.perf_counter() - start
                result["w_iops"] = _PROBE_W_RANDOM_OPS / elapsed
            finally:
                os.close(fd)

            # === Phase 3: min write latency (8 individual 4K writes) ===
            fd = os.open(test_path, os.O_WRONLY | (os.O_DIRECT if use_direct else 0))
            try:
                block = self._make_buffer(_PROBE_BLOCK, use_direct)
                latencies: list[float] = []
                for offset in self._random_offsets(_PROBE_LAT_OPS):
                    start = time.perf_counter()
                    os.pwrite(fd, block, offset)
                    latencies.append(time.perf_counter() - start)
                result["w_lat_ms"] = min(latencies) * 1000.0
            finally:
                os.close(fd)

            # === Phase 4: evict page cache before reads ===
            # ensure the read measurements go to the disk, not cache
            fd = os.open(test_path, os.O_RDONLY)
            try:
                if hasattr(os, "posix_fadvise"):
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)

            # === Phase 5: random read (1000 × 4K) → r_iops ===
            # O_DIRECT reads require a page-aligned writable buffer;
            # os.pread allocates its own bytes which is not aligned, so
            # use os.preadv with an mmap buffer instead
            fd = os.open(test_path, os.O_RDONLY | (os.O_DIRECT if use_direct else 0))
            try:
                offsets = self._random_offsets(_PROBE_R_RANDOM_OPS)
                read_buf = self._make_read_buffer(use_direct)
                start = time.perf_counter()
                if use_direct:
                    for offset in offsets:
                        os.preadv(fd, [read_buf], offset)
                else:
                    for offset in offsets:
                        os.pread(fd, _PROBE_BLOCK, offset)
                elapsed = time.perf_counter() - start
                if read_buf is not None:
                    read_buf.close()
                result["r_iops"] = _PROBE_R_RANDOM_OPS / elapsed
            finally:
                os.close(fd)

            # === Phase 6: min read latency (8 individual 4K reads) ===
            fd = os.open(test_path, os.O_RDONLY | (os.O_DIRECT if use_direct else 0))
            try:
                latencies = []
                if use_direct:
                    read_buf = self._make_read_buffer(use_direct)
                    for offset in self._random_offsets(_PROBE_LAT_OPS):
                        start = time.perf_counter()
                        os.preadv(fd, [read_buf], offset)
                        latencies.append(time.perf_counter() - start)
                    read_buf.close()
                else:
                    for offset in self._random_offsets(_PROBE_LAT_OPS):
                        start = time.perf_counter()
                        os.pread(fd, _PROBE_BLOCK, offset)
                        latencies.append(time.perf_counter() - start)
                result["r_lat_ms"] = min(latencies) * 1000.0
            finally:
                os.close(fd)

            # === Phase 7: sequential read (256MB) → r_bw_mbps ===
            # page cache was evicted in phase 4 and O_DIRECT reads in
            # phases 5-6 did not repopulate it, so this reads from disk
            fd = os.open(test_path, os.O_RDONLY)
            try:
                start = time.perf_counter()
                total = 0
                while total < _PROBE_SEQ_BYTES:
                    data = os.pread(fd, 1024 * 1024, total)
                    if not data:
                        break
                    total += len(data)
                elapsed = time.perf_counter() - start
                result["r_bw_mbps"] = _PROBE_SEQ_BYTES / (1024**2) / elapsed
            finally:
                os.close(fd)

            return result
        finally:
            try:
                test_path.unlink()
            except OSError:
                pass

    # -----------------------------------------------------------------
    # Probe helpers
    # -----------------------------------------------------------------

    def _try_o_direct(self) -> bool:
        """Check whether O_DIRECT is available on this mount.

        Returns:
            ``True`` when ``os.O_DIRECT`` exists and a test file can
            be opened with it on this filesystem.
        """
        if not hasattr(os, "O_DIRECT"):
            return False
        test_path = self._mount / _PROBE_FILE
        try:
            fd = os.open(test_path, os.O_WRONLY | os.O_CREAT | os.O_DIRECT)
            os.close(fd)
            return True
        except OSError:
            return False

    @staticmethod
    def _make_read_buffer(use_direct: bool) -> Optional[mmap.mmap]:
        """Allocate a writable, page-aligned read buffer for preadv.

        ``os.pread`` allocates its own bytes object which is not
        page-aligned; O_DIRECT reads fail with EINVAL.  This buffer
        is used with ``os.preadv`` which reads into the provided
        writable buffer.

        Args:
            use_direct: When ``True``, return an mmap buffer
                (page-aligned, required for O_DIRECT); when ``False``,
                return ``None`` (the caller uses ``os.pread`` instead).

        Returns:
            An mmap buffer, or ``None`` when O_DIRECT is not in use.
        """
        if use_direct:
            return mmap.mmap(-1, _PROBE_BLOCK)
        return None

    @staticmethod
    def _make_buffer(size: int, aligned: bool) -> Any:
        """Allocate an I/O buffer, page-aligned when O_DIRECT is used.

        Args:
            size: The buffer size in bytes.
            aligned: When ``True``, use ``mmap`` (guaranteed
                page-aligned for O_DIRECT); otherwise plain bytes.

        Returns:
            A writable buffer object.
        """
        if aligned:
            return mmap.mmap(-1, size)
        return b"\x00" * size

    @staticmethod
    def _random_offsets(count: int) -> list[int]:
        """Generate block-aligned random offsets within the probe file.

        Args:
            count: Number of offsets to generate.

        Returns:
            A list of 4K-aligned offsets in [0, seq_bytes - block).
        """
        max_blocks = (_PROBE_SEQ_BYTES - _PROBE_BLOCK) // _PROBE_BLOCK
        return [
            _probe_random.randrange(max_blocks) * _PROBE_BLOCK
            for _ in range(count)
        ]

    # -----------------------------------------------------------------
    # SMART data
    # -----------------------------------------------------------------

    def _read_smart(self) -> dict[str, Optional[float]]:
        """Read wear, spare and temperature from smartctl JSON output."""
        device = device_utils.find_block_device(str(self._mount))
        if device is None:
            return {}
        # find_block_device returns the sysfs short name (nvme1n1);
        # smartctl needs the /dev path
        if not device.startswith("/dev/"):
            device = f"/dev/{device}"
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
