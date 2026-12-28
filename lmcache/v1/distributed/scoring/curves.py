# SPDX-License-Identifier: Apache-2.0
"""Curve functions for SSD-state-aware disk placement.

Each curve maps one raw metric to a [0, 1] score, monotonically where
the spec says so, saturating at the boundaries.  A ``None`` reading
passes through as ``None`` — it is neither 0 nor 1, and the aggregation
drops it from both the numerator and the denominator.
"""

# Future
from __future__ import annotations

# Standard
from typing import Optional

# -----------------------------------------------------------------
# Wear (lifespan dimension, weight 0.70 of 0.30)
# -----------------------------------------------------------------

#: Percentage used above which the disk is considered dead.
WEAR_CLIFF_PCT = 95.0

#: Power applied to the normalized usage ratio.
WEAR_POWER = 1.5


def wear_curve(used_pct: Optional[float]) -> Optional[float]:
    """Score the remaining write endurance of an SSD.

    Args:
        used_pct: SMART "Percentage Used" (0-100), or ``None``.

    Returns:
        1.0 at zero wear, 0.0 at or above the cliff, or ``None``.
    """
    if used_pct is None:
        return None
    if used_pct >= WEAR_CLIFF_PCT:
        return 0.0
    return 1.0 - (used_pct / WEAR_CLIFF_PCT) ** WEAR_POWER


# -----------------------------------------------------------------
# Spare (lifespan dimension, weight 0.30 of 0.30)
# -----------------------------------------------------------------

#: Available spare percentage at or above which the score saturates to 1.
SPARE_FULL_PCT = 50.0

#: Available spare percentage at or below which the score is 0.
SPARE_FLOOR_PCT = 5.0


def spare_curve(spare_pct: Optional[float]) -> Optional[float]:
    """Score the available spare block capacity.

    Args:
        spare_pct: SMART "Available Spare" (0-100), or ``None``.

    Returns:
        1.0 at or above ``SPARE_FULL_PCT``, 0.0 at or below
        ``SPARE_FLOOR_PCT``, linear in between, or ``None``.
    """
    if spare_pct is None:
        return None
    if spare_pct >= SPARE_FULL_PCT:
        return 1.0
    if spare_pct <= SPARE_FLOOR_PCT:
        return 0.0
    return (spare_pct - SPARE_FLOOR_PCT) / (SPARE_FULL_PCT - SPARE_FLOOR_PCT)


# -----------------------------------------------------------------
# Temperature (health dimension, three sub-metrics)
# -----------------------------------------------------------------

#: Temperature bounds per sensor class (low, high) in Celsius.
DISK_TEMP_LOW_C = 40.0
DISK_TEMP_HIGH_C = 65.0
CHASSIS_TEMP_LOW_C = 30.0
CHASSIS_TEMP_HIGH_C = 50.0
CPU_TEMP_LOW_C = 50.0
CPU_TEMP_HIGH_C = 80.0


def temp_curve(
    temp_c: Optional[float],
    low: float,
    high: float,
) -> Optional[float]:
    """Score a temperature reading against its [low, high] comfort band.

    Args:
        temp_c: Temperature in Celsius, or ``None``.
        low: Below this the score saturates to 1.0.
        high: Above this the score is 0.0.

    Returns:
        1.0 at or below ``low``, 0.0 at or above ``high``,
        ``1 - ((t - low) / (high - low)) ** 1.5`` in between, or ``None``.
    """
    if temp_c is None:
        return None
    if temp_c <= low:
        return 1.0
    if temp_c >= high:
        return 0.0
    return 1.0 - ((temp_c - low) / (high - low)) ** 1.5


# -----------------------------------------------------------------
# Capacity (health dimension, weight 0.50 of 0.30)
# -----------------------------------------------------------------

#: Used-fraction at or below which the score is 1.0.
CAPACITY_FREE_UNTIL = 0.60

#: Used-fraction at or above which the score is 0.0 (the dead zone).
CAPACITY_DEAD_AT = 0.95

#: Power applied to the normalized free fraction.
CAPACITY_POWER = 0.6


def capacity_curve(used_ratio: Optional[float]) -> Optional[float]:
    """Score the used capacity fraction of a disk.

    Args:
        used_ratio: Fraction of the disk in use (0-1), or ``None``.

    Returns:
        1.0 at or below ``CAPACITY_FREE_UNTIL``, 0.0 at or above
        ``CAPACITY_DEAD_AT``,
        ``((1 - r) / (1 - FREE_UNTIL)) ** POWER`` in between, or ``None``.
    """
    if used_ratio is None:
        return None
    if used_ratio <= CAPACITY_FREE_UNTIL:
        return 1.0
    if used_ratio >= CAPACITY_DEAD_AT:
        return 0.0
    return (
        (1.0 - used_ratio) / (1.0 - CAPACITY_FREE_UNTIL)
    ) ** CAPACITY_POWER


# -----------------------------------------------------------------
# Queue depth (load dimension, weight 0.45 of 0.20)
# -----------------------------------------------------------------

#: Average queue depth at or below which the score is 1.0.
QUEUE_FREE_UNTIL = 2.0

#: Average queue depth at or above which the score is 0.0.
QUEUE_DEAD_AT = 16.0

#: Power applied to the normalized remaining headroom.
QUEUE_POWER = 1.5


def queue_curve(avg_queue_depth: Optional[float]) -> Optional[float]:
    """Score the average I/O queue depth of a disk.

    Args:
        avg_queue_depth: Average number of in-flight I/Os, or ``None``.

    Returns:
        1.0 at or below ``QUEUE_FREE_UNTIL``, 0.0 at or above
        ``QUEUE_DEAD_AT``,
        ``((DEAD_AT - d) / (DEAD_AT - FREE_UNTIL)) ** POWER`` in
        between, or ``None``.
    """
    if avg_queue_depth is None:
        return None
    if avg_queue_depth <= QUEUE_FREE_UNTIL:
        return 1.0
    if avg_queue_depth >= QUEUE_DEAD_AT:
        return 0.0
    return (
        (QUEUE_DEAD_AT - avg_queue_depth) / (QUEUE_DEAD_AT - QUEUE_FREE_UNTIL)
    ) ** QUEUE_POWER


# -----------------------------------------------------------------
# Utilization (load dimension, weight 0.20 of 0.20)
# -----------------------------------------------------------------

#: Utilization fraction at or below which the score is 1.0.
UTIL_FREE_UNTIL = 0.50

#: Utilization fraction at or above which the score is 0.0.
UTIL_DEAD_AT = 0.90

#: Power applied to the normalized busy fraction.
UTIL_POWER = 1.5


def util_curve(util: Optional[float]) -> Optional[float]:
    """Score the busy-time fraction of a disk.

    Args:
        util: Fraction of wall-clock time the disk was doing I/O
            (0-1), or ``None``.

    Returns:
        1.0 at or below ``UTIL_FREE_UNTIL``, 0.0 at or above
        ``UTIL_DEAD_AT``,
        ``1 - ((u - FREE) / (DEAD - FREE)) ** POWER`` in between,
        or ``None``.
    """
    if util is None:
        return None
    if util <= UTIL_FREE_UNTIL:
        return 1.0
    if util >= UTIL_DEAD_AT:
        return 0.0
    return 1.0 - (
        (util - UTIL_FREE_UNTIL) / (UTIL_DEAD_AT - UTIL_FREE_UNTIL)
    ) ** UTIL_POWER


# -----------------------------------------------------------------
# Latency (load dimension, weight 0.35 of 0.20)
# -----------------------------------------------------------------

#: The "good" write latency in milliseconds; scores 1.0 at or below.
AWAIT_REFERENCE_MS = 2.0


def latency_curve(
    await_ms: Optional[float],
    ref_ms: float = AWAIT_REFERENCE_MS,
) -> Optional[float]:
    """Score an average I/O latency against a reference.

    Args:
        await_ms: Average latency in milliseconds, or ``None``.
        ref_ms: The latency that scores 1.0 (default 2.0).

    Returns:
        ``min(ref / await, 1.0)`` — lower is better, saturating at
        1.0, or ``None``.
    """
    if await_ms is None:
        return None
    if await_ms <= 0:
        return 1.0
    return min(ref_ms / await_ms, 1.0)


# -----------------------------------------------------------------
# Tier tables for the perf dimension (6 sub-metrics)
# -----------------------------------------------------------------

#: (value, score) pairs, sorted descending by value; linear
#: interpolation between adjacent tiers, clamped outside.

W_BW_TIERS: list[tuple[float, float]] = [
    (5000.0, 1.00),
    (3000.0, 0.85),
    (1500.0, 0.60),
    (800.0, 0.35),
    (300.0, 0.15),
    (50.0, 0.00),
]

W_IOPS_TIERS: list[tuple[float, float]] = [
    (200000.0, 1.00),
    (100000.0, 0.85),
    (50000.0, 0.60),
    (20000.0, 0.35),
    (5000.0, 0.15),
    (500.0, 0.00),
]

W_LAT_TIERS: list[tuple[float, float]] = [
    (10.0, 0.00),
    (1.0, 0.15),
    (0.30, 0.35),
    (0.10, 0.60),
    (0.05, 0.85),
    (0.02, 1.00),
]

R_BW_TIERS: list[tuple[float, float]] = W_BW_TIERS

R_IOPS_TIERS: list[tuple[float, float]] = [
    (200000.0, 1.00),
    (50000.0, 0.85),
    (20000.0, 0.60),
    (10000.0, 0.35),
    (2000.0, 0.15),
    (200.0, 0.00),
]

R_LAT_TIERS: list[tuple[float, float]] = [
    (10.0, 0.00),
    (2.0, 0.15),
    (0.50, 0.35),
    (0.15, 0.60),
    (0.05, 0.85),
    (0.02, 1.00),
]


def tier_score(
    value: Optional[float],
    tiers: list[tuple[float, float]],
) -> Optional[float]:
    """Score a value against a descending (value, score) tier table.

    Linear interpolation between adjacent tiers; clamped to the top
    score above the highest tier and to the bottom score below the
    lowest tier.

    Args:
        value: The raw reading, or ``None``.
        tiers: A list of ``(value, score)`` pairs sorted by
            descending value.

    Returns:
        The interpolated score in [0, 1], or ``None``.
    """
    if value is None:
        return None
    if not tiers:
        return None
    if value >= tiers[0][0]:
        return tiers[0][1]
    if value <= tiers[-1][0]:
        return tiers[-1][1]
    for i in range(len(tiers) - 1):
        hi_val, hi_score = tiers[i]
        lo_val, lo_score = tiers[i + 1]
        if lo_val <= value <= hi_val:
            if hi_val == lo_val:
                return hi_score
            fraction = (value - lo_val) / (hi_val - lo_val)
            return lo_score + fraction * (hi_score - lo_score)
    return tiers[-1][1]


# -----------------------------------------------------------------
# Perf blending
# -----------------------------------------------------------------

#: Share of the absolute (tier-table) score in the blend.
PERF_ABS_SHARE = 0.8

#: Share of the relative score in the blend.  In the current pipeline
#: ``rel`` is always ``None`` (the parameter is retained for future
#: use), so ``blend_perf`` effectively returns ``abs``.
PERF_REL_SHARE = 0.2


def blend_perf(
    abs_score: Optional[float],
    rel_score: Optional[float],
) -> Optional[float]:
    """Blend an absolute tier score with a relative score.

    Args:
        abs_score: The tier-table score, or ``None``.
        rel_score: The relative score, or ``None``.  Currently the
            pipeline never assigns this parameter, so the blend
            always resolves to ``abs_score``.

    Returns:
        ``PERF_ABS_SHARE * abs + PERF_REL_SHARE * rel`` when both are
        present; whichever is present when only one is; ``None``
        when both are missing.
    """
    if abs_score is None and rel_score is None:
        return None
    if abs_score is None:
        return rel_score
    if rel_score is None:
        return abs_score
    return PERF_ABS_SHARE * abs_score + PERF_REL_SHARE * rel_score
