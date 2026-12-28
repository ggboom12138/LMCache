# SPDX-License-Identifier: Apache-2.0
"""Device and sensor discovery for SSD-state-aware disk placement.

Maps a mount path to its underlying block device, reads the sysfs
block statistics, and locates hwmon temperature sensors.
"""

# Future
from __future__ import annotations

# Standard
from pathlib import Path
from typing import Optional
import os

_SYS_BLOCK = Path("/sys/block")
_SYS_DEV_BLOCK = Path("/sys/dev/block")
_SYS_CLASS_THERMAL = Path("/sys/class/thermal")
_SYS_CLASS_HWMON = Path("/sys/class/hwmon")


def find_block_device(mount_path: str) -> Optional[str]:
    """Return the block device name serving a mount point.

    Resolves the mount's ``st_dev`` through the
    ``/sys/dev/block/<major>:<minor>`` symlink, which points directly
    at the device or partition's sysfs directory — so partitions
    (e.g. ``nvme1n1p3``) resolve to their parent disk correctly.

    Args:
        mount_path: A filesystem mount point.

    Returns:
        The short device name (e.g. ``"sda"``, ``"nvme0n1"``), or
        ``None`` when it cannot be determined (non-Linux, or a virtual
        filesystem with no backing device).
    """
    if not hasattr(os, "major") or not _SYS_DEV_BLOCK.is_dir():
        return None
    try:
        st = os.stat(mount_path)
        major_num, minor_num = os.major(st.st_dev), os.minor(st.st_dev)
    except (OSError, AttributeError):
        return None

    # /sys/dev/block/<major>:<minor> is a symlink to the device's
    # sysfs directory (or the partition's); realpath resolves it
    dev_link = _SYS_DEV_BLOCK / f"{major_num}:{minor_num}"
    try:
        real = os.path.realpath(str(dev_link))
        name = os.path.basename(real)
        if not name:
            return None
        return _resolve_partition(name)
    except (OSError, ValueError):
        return None


def _resolve_partition(name: str) -> str:
    """Map a partition name to its parent disk (e.g. sda1 -> sda)."""
    # NVMe: nvme0n1p3 -> nvme0n1
    if "nvme" in name and "p" in name:
        return name.rsplit("p", 1)[0]
    # SATA/SCSI: sda1 -> sda (strip trailing digits)
    stripped = name.rstrip("0123456789")
    if stripped and stripped != name:
        return stripped
    return name


def read_block_stat(device: str) -> dict[str, int]:
    """Read the sysfs block statistics for a device.

    Args:
        device: The short device name (e.g. ``"sda"``).

    Returns:
        A dict of the stat fields with human-readable names.

    Raises:
        OSError: If the stat file cannot be read.
    """
    stat_path = _SYS_BLOCK / device / "stat"
    fields = stat_path.read_text().split()
    if len(fields) < 11:
        raise OSError(f"unexpected stat format for {device}")

    return {
        "read_ios": int(fields[0]),
        "read_merged": int(fields[1]),
        "read_sectors": int(fields[2]),
        "read_ms": int(fields[3]),
        "write_ios": int(fields[4]),
        "write_merged": int(fields[5]),
        "write_sectors": int(fields[6]),
        "write_ms": int(fields[7]),
        "in_flight": int(fields[8]),
        "io_ms": int(fields[9]),
        "weighted_ms": int(fields[10]),
    }


def find_disk_temp() -> Optional[float]:
    """Read the first available disk temperature from hwmon.

    Returns:
        Temperature in Celsius, or ``None``.
    """
    for hwmon_dir in _hwmon_dirs():
        try:
            name = (hwmon_dir / "name").read_text().strip()
            if name.startswith(("nvme", "drive", "sata")):
                temp = _first_temp_in(hwmon_dir)
                if temp is not None:
                    return temp
        except OSError:
            continue
    return None


def find_hwmon_temp(label_hint: str) -> Optional[float]:
    """Read a temperature from hwmon matching a label hint.

    Args:
        label_hint: A substring to match against the sensor label
            (e.g. ``"package id 0"`` for the CPU, ``"ambient"`` for
            the chassis).

    Returns:
        Temperature in Celsius, or ``None``.
    """
    for hwmon_dir in _hwmon_dirs():
        try:
            for temp_file in sorted(hwmon_dir.glob("temp*_input")):
                label_file = temp_file.with_name(
                    temp_file.name.replace("_input", "_label")
                )
                try:
                    label = label_file.read_text().strip().lower()
                except OSError:
                    label = ""
                if label_hint.lower() in label:
                    return int(temp_file.read_text().strip()) / 1000.0
        except OSError:
            continue
    return None


def _hwmon_dirs() -> list[Path]:
    """All hwmon directory paths."""
    if not _SYS_CLASS_HWMON.is_dir():
        return []
    return [d for d in _SYS_CLASS_HWMON.iterdir() if d.is_dir()]


def _first_temp_in(hwmon_dir: Path) -> Optional[float]:
    """Read the first temp*_input file in an hwmon directory."""
    for temp_file in sorted(hwmon_dir.glob("temp*_input")):
        try:
            raw = int(temp_file.read_text().strip())
            return raw / 1000.0
        except (OSError, ValueError):
            continue
    return None
