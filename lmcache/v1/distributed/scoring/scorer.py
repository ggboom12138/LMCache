# SPDX-License-Identifier: Apache-2.0
"""Aggregation and smoothing for SSD-state-aware disk placement.

Aggregation: a missing sub-metric drops from both the numerator and the
denominator (no reward, no penalty); coverage is the fraction of weight
still in play; the score lands in [0, 10000].  A disk whose coverage
falls under ``MIN_COVERAGE`` is "unknown" and does not participate in
selection.

Smoothing: per-disk chain of median(3) -> EMA(0.2) -> step limit(500).
"""

# Future
from __future__ import annotations

# Standard
from collections import deque
from typing import Mapping, Optional

# -----------------------------------------------------------------
# Global weights (dimension weight x sub-metric weight)
# -----------------------------------------------------------------

GLOBAL_WEIGHTS: dict[str, float] = {
    # lifespan (0.30)
    "wear": 0.21,        # 0.30 x 0.70
    "spare": 0.09,       # 0.30 x 0.30
    # health (0.30)
    "capacity": 0.15,    # 0.30 x 0.50
    "disk_temp": 0.09,   # 0.30 x 0.30
    "chassis_temp": 0.03,  # 0.30 x 0.10
    "cpu_temp": 0.03,    # 0.30 x 0.10
    # load (0.20)
    "aqu_sz": 0.09,      # 0.20 x 0.45
    "await": 0.07,       # 0.20 x 0.35
    "util": 0.04,        # 0.20 x 0.20
    # perf (0.20)
    "w_bw": 0.048,       # 0.20 x 0.24
    "w_iops": 0.036,     # 0.20 x 0.18
    "w_lat": 0.036,      # 0.20 x 0.18
    "r_bw": 0.032,       # 0.20 x 0.16
    "r_iops": 0.024,     # 0.20 x 0.12
    "r_lat": 0.024,      # 0.20 x 0.12
}

#: Coverage below this fraction makes a disk "unknown" (not selectable).
MIN_COVERAGE = 0.5

#: The score scale factor: [0,1] -> [0,10000].
SCORE_SCALE = 10000

# -----------------------------------------------------------------
# Smoothing constants
# -----------------------------------------------------------------

#: Number of most-recent raw scores the median filter sees.
MEDIAN_WINDOW = 3

#: EMA smoothing factor (0 = no change, 1 = jump to the new value).
ALPHA_EMA = 0.2

#: Maximum score change per cycle, in [0, 10000] units.
MAX_STEP = 500


# -----------------------------------------------------------------
# Aggregation
# -----------------------------------------------------------------


def aggregate(
    subscores: Mapping[str, Optional[float]],
) -> tuple[int, float]:
    """Aggregate per-sub-metric scores into a disk score and coverage.

    A ``None`` sub-metric drops from both the numerator and the
    denominator; a missing weight name is ignored.  The score is the
    weighted average of the available sub-metrics, scaled to
    [0, ``SCORE_SCALE``].

    Args:
        subscores: A mapping from sub-metric name to its [0, 1] score
            or ``None``.

    Returns:
        A ``(score, coverage)`` tuple: the score in [0, 10000] and the
        fraction of total weight that was available.
    """
    if not subscores:
        return 0, 0.0
    weighted_sum = 0.0
    weight_sum = 0.0
    for name, weight in GLOBAL_WEIGHTS.items():
        score = subscores.get(name)
        if score is None:
            continue
        weighted_sum += weight * score
        weight_sum += weight
    if weight_sum == 0.0:
        return 0, 0.0
    score = round(SCORE_SCALE * weighted_sum / weight_sum)
    return score, weight_sum


# -----------------------------------------------------------------
# Smoothing
# -----------------------------------------------------------------


class Smoother:
    """Per-disk smoothing chain: median(3) -> EMA(0.2) -> step(500).

    The median filter suppresses single-cycle spikes; the EMA smooths
    trends; the step limiter bounds how fast the smoothed output can
    move, preventing a sudden flip in selection preference.

    The first sample passes through (EMA initializes to the median,
    and the step limiter has no previous output to clamp against).
    """

    def __init__(self) -> None:
        self._window: deque[float] = deque(maxlen=MEDIAN_WINDOW)
        self._ema: Optional[float] = None
        self._output: Optional[float] = None

    def push(self, raw: float) -> float:
        """Feed one raw score and return the smoothed output.

        Args:
            raw: The raw score in [0, 10000] from this cycle.

        Returns:
            The smoothed score after the full chain.
        """
        # Stage 1: median of the last MEDIAN_WINDOW values
        self._window.append(raw)
        median = self._median(list(self._window))

        # Stage 2: EMA
        if self._ema is None:
            self._ema = median
        else:
            self._ema = ALPHA_EMA * median + (1.0 - ALPHA_EMA) * self._ema

        # Stage 3: step limit
        if self._output is None:
            self._output = self._ema
        else:
            lower = self._output - MAX_STEP
            upper = self._output + MAX_STEP
            self._output = min(max(self._ema, lower), upper)

        return self._output

    @staticmethod
    def _median(values: list[float]) -> float:
        """Median of a small list (sorted, middle element or average)."""
        if not values:
            raise ValueError("cannot take the median of an empty list")
        ordered = sorted(values)
        n = len(ordered)
        if n % 2 == 1:
            return ordered[n // 2]
        return (ordered[n // 2 - 1] + ordered[n // 2]) / 2.0
