# SPDX-License-Identifier: Apache-2.0
"""Curves for the state_aware selection algorithm.

Spec: the SSD-state selection design on the fs-multi-ssd-state branch.
Every curve is monotone where the spec says so, bounded to [0, 1], and
returns None for a missing reading — None is neither 0 nor 1.
"""

# Standard
import math

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.scoring import curves


class TestWearCurve:
    def test_fresh_disk_scores_one(self) -> None:
        assert curves.wear_curve(0.0) == pytest.approx(1.0)

    def test_at_cliff_is_zero(self) -> None:
        assert curves.wear_curve(curves.WEAR_CLIFF_PCT) == pytest.approx(0.0)

    def test_above_cliff_clamps_to_zero(self) -> None:
        assert curves.wear_curve(99.0) == 0.0

    def test_mid_value_matches_power_formula(self) -> None:
        used = 50.0
        expected = 1.0 - (used / curves.WEAR_CLIFF_PCT) ** curves.WEAR_POWER
        assert curves.wear_curve(used) == pytest.approx(expected)

    def test_missing_reading_is_none(self) -> None:
        assert curves.wear_curve(None) is None


class TestSpareCurve:
    def test_at_full_is_one(self) -> None:
        assert curves.spare_curve(curves.SPARE_FULL_PCT) == pytest.approx(1.0)

    def test_above_full_clamps_to_one(self) -> None:
        assert curves.spare_curve(80.0) == pytest.approx(1.0)

    def test_at_floor_is_zero(self) -> None:
        assert curves.spare_curve(curves.SPARE_FLOOR_PCT) == pytest.approx(0.0)

    def test_below_floor_clamps_to_zero(self) -> None:
        assert curves.spare_curve(3.0) == 0.0

    def test_middle_is_linear(self) -> None:
        spare = 20.0
        expected = (spare - curves.SPARE_FLOOR_PCT) / (
            curves.SPARE_FULL_PCT - curves.SPARE_FLOOR_PCT
        )
        assert curves.spare_curve(spare) == pytest.approx(expected)

    def test_missing_reading_is_none(self) -> None:
        assert curves.spare_curve(None) is None


class TestTempCurve:
    def test_at_low_is_one(self) -> None:
        assert curves.temp_curve(40.0, 40.0, 65.0) == pytest.approx(1.0)

    def test_below_low_clamps_to_one(self) -> None:
        assert curves.temp_curve(30.0, 40.0, 65.0) == pytest.approx(1.0)

    def test_at_high_is_zero(self) -> None:
        assert curves.temp_curve(65.0, 40.0, 65.0) == pytest.approx(0.0)

    def test_above_high_clamps_to_zero(self) -> None:
        assert curves.temp_curve(70.0, 40.0, 65.0) == pytest.approx(0.0)

    def test_middle_matches_power_formula(self) -> None:
        t = 52.5
        expected = 1.0 - ((t - 40.0) / (65.0 - 40.0)) ** 1.5
        assert curves.temp_curve(t, 40.0, 65.0) == pytest.approx(expected)

    def test_class_bounds_match_spec(self) -> None:
        assert (curves.DISK_TEMP_LOW_C, curves.DISK_TEMP_HIGH_C) == (40.0, 65.0)
        assert (curves.CHASSIS_TEMP_LOW_C, curves.CHASSIS_TEMP_HIGH_C) == (30.0, 50.0)
        assert (curves.CPU_TEMP_LOW_C, curves.CPU_TEMP_HIGH_C) == (50.0, 80.0)

    def test_missing_reading_is_none(self) -> None:
        assert curves.temp_curve(None, 40.0, 65.0) is None


class TestCapacityCurve:
    def test_free_zone_is_one(self) -> None:
        assert curves.capacity_curve(curves.CAPACITY_FREE_UNTIL) == pytest.approx(1.0)

    def test_below_free_zone_clamps_to_one(self) -> None:
        assert curves.capacity_curve(0.3) == pytest.approx(1.0)

    def test_dead_zone_is_zero(self) -> None:
        assert curves.capacity_curve(curves.CAPACITY_DEAD_AT) == 0.0

    def test_above_dead_zone_clamps_to_zero(self) -> None:
        assert curves.capacity_curve(0.99) == 0.0

    def test_middle_matches_power_formula(self) -> None:
        used = 0.7
        expected = ((1.0 - used) / (1.0 - curves.CAPACITY_FREE_UNTIL)) ** (
            curves.CAPACITY_POWER
        )
        assert curves.capacity_curve(used) == pytest.approx(expected)

    def test_missing_reading_is_none(self) -> None:
        assert curves.capacity_curve(None) is None


class TestQueueCurve:
    def test_free_until_is_one(self) -> None:
        assert curves.queue_curve(curves.QUEUE_FREE_UNTIL) == pytest.approx(1.0)

    def test_below_free_until_clamps_to_one(self) -> None:
        assert curves.queue_curve(0.5) == pytest.approx(1.0)

    def test_dead_at_is_zero(self) -> None:
        assert curves.queue_curve(curves.QUEUE_DEAD_AT) == pytest.approx(0.0)

    def test_above_dead_at_clamps_to_zero(self) -> None:
        assert curves.queue_curve(40.0) == 0.0

    def test_middle_matches_power_formula(self) -> None:
        depth = 9.0
        expected = (
            (curves.QUEUE_DEAD_AT - depth)
            / (curves.QUEUE_DEAD_AT - curves.QUEUE_FREE_UNTIL)
        ) ** curves.QUEUE_POWER
        assert curves.queue_curve(depth) == pytest.approx(expected)

    def test_missing_reading_is_none(self) -> None:
        assert curves.queue_curve(None) is None


class TestUtilCurve:
    def test_free_until_is_one(self) -> None:
        assert curves.util_curve(curves.UTIL_FREE_UNTIL) == pytest.approx(1.0)

    def test_dead_at_is_zero(self) -> None:
        assert curves.util_curve(curves.UTIL_DEAD_AT) == pytest.approx(0.0)

    def test_middle_matches_power_formula(self) -> None:
        util = 0.7
        expected = 1.0 - (
            (util - curves.UTIL_FREE_UNTIL)
            / (curves.UTIL_DEAD_AT - curves.UTIL_FREE_UNTIL)
        ) ** curves.UTIL_POWER
        assert curves.util_curve(util) == pytest.approx(expected)

    def test_missing_reading_is_none(self) -> None:
        assert curves.util_curve(None) is None


class TestLatencyCurve:
    def test_at_reference_is_one(self) -> None:
        assert curves.latency_curve(2.0) == pytest.approx(1.0)

    def test_double_reference_is_half(self) -> None:
        assert curves.latency_curve(4.0) == pytest.approx(0.5)

    def test_below_reference_clamps_to_one(self) -> None:
        assert curves.latency_curve(1.0) == pytest.approx(1.0)

    def test_scales_inversely(self) -> None:
        assert curves.latency_curve(10.0) == pytest.approx(0.2)

    def test_missing_reading_is_none(self) -> None:
        assert curves.latency_curve(None) is None


class TestTierTables:
    def test_exact_tier_points(self) -> None:
        for value, score in (
            (5000.0, 1.00),
            (3000.0, 0.85),
            (1500.0, 0.60),
            (800.0, 0.35),
            (300.0, 0.15),
            (50.0, 0.00),
        ):
            assert curves.tier_score(value, curves.W_BW_TIERS) == pytest.approx(score)

    def test_interpolates_between_tiers(self) -> None:
        assert curves.tier_score(4000.0, curves.W_BW_TIERS) == pytest.approx(0.925)

    def test_clamps_above_top_tier(self) -> None:
        assert curves.tier_score(6000.0, curves.W_BW_TIERS) == pytest.approx(1.0)

    def test_clamps_below_bottom_tier(self) -> None:
        assert curves.tier_score(25.0, curves.W_BW_TIERS) == pytest.approx(0.0)

    def test_missing_reading_is_none(self) -> None:
        assert curves.tier_score(None, curves.W_BW_TIERS) is None

    def test_write_latency_table(self) -> None:
        assert curves.tier_score(0.02, curves.W_LAT_TIERS) == pytest.approx(1.00)
        assert curves.tier_score(0.05, curves.W_LAT_TIERS) == pytest.approx(0.85)
        assert curves.tier_score(10.0, curves.W_LAT_TIERS) == pytest.approx(0.00)

    def test_read_iops_table_uses_its_own_tiers(self) -> None:
        assert curves.tier_score(200000.0, curves.R_IOPS_TIERS) == pytest.approx(1.00)
        assert curves.tier_score(50000.0, curves.R_IOPS_TIERS) == pytest.approx(0.85)
        assert curves.tier_score(200.0, curves.R_IOPS_TIERS) == pytest.approx(0.00)

    def test_read_bandwidth_shares_write_table(self) -> None:
        assert curves.R_BW_TIERS == curves.W_BW_TIERS

    @pytest.mark.parametrize(
        "tiers",
        [
            curves.W_BW_TIERS,
            curves.W_IOPS_TIERS,
            curves.W_LAT_TIERS,
            curves.R_IOPS_TIERS,
            curves.R_LAT_TIERS,
        ],
    )
    def test_tiers_values_sorted_descending(self, tiers: list) -> None:
        values = [v for v, _ in tiers]
        assert values == sorted(values, reverse=True)
        # scores are monotonically related to values: descending for
        # "higher is better" tables, ascending for latency tables
        scores = [s for _, s in tiers]
        assert scores == sorted(scores) or scores == sorted(
            scores, reverse=True
        )


class TestBlendPerf:
    # NOTE: in the scoring pipeline rel is always None (the parameter is
    # retained but never assigned), so blend_perf effectively returns abs.
    # These tests pin the pure function's formula; the pipeline behavior
    # (rel=None -> abs) is covered by the router tests.

    def test_blends_absolute_and_relative(self) -> None:
        assert curves.blend_perf(0.6, 1.0) == pytest.approx(
            curves.PERF_ABS_SHARE * 0.6 + curves.PERF_REL_SHARE * 1.0
        )

    def test_absolute_only_uses_absolute(self) -> None:
        assert curves.blend_perf(0.5, None) == pytest.approx(0.5)

    def test_relative_only_uses_relative(self) -> None:
        assert curves.blend_perf(None, 0.5) == pytest.approx(0.5)

    def test_both_missing_is_none(self) -> None:
        assert curves.blend_perf(None, None) is None

    def test_shares_sum_to_one(self) -> None:
        assert curves.PERF_ABS_SHARE + curves.PERF_REL_SHARE == pytest.approx(1.0)
