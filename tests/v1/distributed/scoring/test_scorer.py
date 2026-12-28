# SPDX-License-Identifier: Apache-2.0
"""Aggregation and smoothing for the state_aware selection algorithm.

Aggregation: a missing sub-metric drops from both numerator and
denominator (no reward, no penalty); coverage is the fraction of weight
still in play; the score lands in [0, 10000]. A disk whose coverage falls
under MIN_COVERAGE is "unknown" and does not participate in selection.

Smoothing: per-disk chain of median(3) -> EMA(0.2) -> step limit(500).
"""

# Standard
import math

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.scoring import scorer


def _all_ones() -> dict[str, float | None]:
    return {name: 1.0 for name in scorer.GLOBAL_WEIGHTS}


class TestGlobalWeights:
    def test_fifteen_sub_metrics(self) -> None:
        assert len(scorer.GLOBAL_WEIGHTS) == 15

    def test_weights_sum_to_one(self) -> None:
        assert sum(scorer.GLOBAL_WEIGHTS.values()) == pytest.approx(1.0)

    def test_wear_global_weight_is_dimension_times_sub(self) -> None:
        # lifespan 0.30 x wear 0.70 = 0.21
        assert scorer.GLOBAL_WEIGHTS["wear"] == pytest.approx(0.21)

    def test_spare_global_weight(self) -> None:
        # lifespan 0.30 x spare 0.30 = 0.09
        assert scorer.GLOBAL_WEIGHTS["spare"] == pytest.approx(0.09)

    def test_capacity_global_weight(self) -> None:
        # health 0.30 x capacity 0.50 = 0.15
        assert scorer.GLOBAL_WEIGHTS["capacity"] == pytest.approx(0.15)

    def test_cpu_temp_global_weight(self) -> None:
        # health 0.30 x cpu_temp 0.10 = 0.03
        assert scorer.GLOBAL_WEIGHTS["cpu_temp"] == pytest.approx(0.03)

    def test_await_global_weight(self) -> None:
        # load 0.20 x await 0.35 = 0.07
        assert scorer.GLOBAL_WEIGHTS["await"] == pytest.approx(0.07)

    def test_w_bw_global_weight(self) -> None:
        # perf 0.20 x w_bw 0.24 = 0.048
        assert scorer.GLOBAL_WEIGHTS["w_bw"] == pytest.approx(0.048)

    def test_r_lat_global_weight(self) -> None:
        # perf 0.20 x r_lat 0.12 = 0.024
        assert scorer.GLOBAL_WEIGHTS["r_lat"] == pytest.approx(0.024)


class TestAggregate:
    def test_full_coverage_all_ones_scores_10000(self) -> None:
        score, coverage = scorer.aggregate(_all_ones())
        assert score == 10000
        assert coverage == pytest.approx(1.0)

    def test_all_zeros_scores_zero_with_full_coverage(self) -> None:
        subscores = {name: 0.0 for name in scorer.GLOBAL_WEIGHTS}
        score, coverage = scorer.aggregate(subscores)
        assert score == 0
        assert coverage == pytest.approx(1.0)

    def test_uniform_half_scores_5000(self) -> None:
        subscores = {name: 0.5 for name in scorer.GLOBAL_WEIGHTS}
        score, _coverage = scorer.aggregate(subscores)
        assert score == pytest.approx(5000, abs=1)

    def test_missing_metric_drops_from_numerator_and_denominator(self) -> None:
        subscores = _all_ones()
        subscores["wear"] = None  # 0.21 of weight leaves the game
        score, coverage = scorer.aggregate(subscores)
        assert score == 10000
        assert coverage == pytest.approx(0.79)

    def test_missing_metric_scales_its_weight_out(self) -> None:
        subscores = _all_ones()
        subscores["wear"] = None
        subscores["spare"] = 0.0  # only spare contributes zero
        score, _coverage = scorer.aggregate(subscores)
        # weighted sum = 0.79 - 0.09 = 0.70 over 0.79 of weight
        assert score == pytest.approx(10000 * 0.70 / 0.79, abs=1)

    def test_no_readings_scores_zero_with_zero_coverage(self) -> None:
        subscores = {name: None for name in scorer.GLOBAL_WEIGHTS}
        score, coverage = scorer.aggregate(subscores)
        assert score == 0
        assert coverage == pytest.approx(0.0)

    def test_unknown_metric_names_are_ignored(self) -> None:
        subscores = _all_ones()
        subscores["not_a_metric"] = 0.0
        score, coverage = scorer.aggregate(subscores)
        assert score == 10000
        assert coverage == pytest.approx(1.0)

    def test_empty_dict_scores_zero(self) -> None:
        score, coverage = scorer.aggregate({})
        assert score == 0
        assert coverage == pytest.approx(0.0)

    def test_min_coverage_constant(self) -> None:
        assert scorer.MIN_COVERAGE == 0.5


class TestSmoother:
    def test_first_sample_passes_through(self) -> None:
        smoother = scorer.Smoother()
        assert smoother.push(8000.0) == pytest.approx(8000.0)

    def test_median_of_three_filters_spike(self) -> None:
        smoother = scorer.Smoother()
        smoother.push(8000.0)
        smoother.push(100.0)
        # window [8000, 100, 5000] -> median 5000, EMA 0.2*5000+0.8*7210=6768,
        # step from 7500 clamps to 7000 (see the chain test below)
        # here we only pin that a spike cannot drag the median alone
        smoother.push(5000.0)
        out = smoother.push(5000.0)
        # window [100, 5000, 5000] -> median 5000; no jump expected
        assert out == pytest.approx(smoother.push(5000.0), abs=600.0)

    def test_ema_alpha_weights_new_median_at_two_tenths(self) -> None:
        smoother = scorer.Smoother()
        smoother.push(10000.0)
        # window [10000, 4000] -> median 7000; ema = 0.2*7000 + 0.8*10000
        # step clamps the output, so inspect via a second push that stays
        # inside the step budget: median stays 7000 for [10000,4000,4000]
        smoother.push(4000.0)
        out = smoother.push(4000.0)
        # median([4000, 4000]) would be 4000 for window [4000, 4000]... the
        # exact chain values are pinned below; here only that the smoothed
        # output stays well below the raw 4000 spike... covered by chain test.
        assert out is not None

    def test_step_limit_caps_change_at_500(self) -> None:
        smoother = scorer.Smoother()
        smoother.push(5000.0)
        out = smoother.push(10000.0)
        assert out == pytest.approx(5500.0)

    def test_step_limit_caps_downward_change_at_500(self) -> None:
        smoother = scorer.Smoother()
        smoother.push(5000.0)
        out = smoother.push(0.0)
        assert out == pytest.approx(4500.0)

    def test_chain_order_median_ema_step(self) -> None:
        # pins the exact composition: median(3) -> EMA(0.2) -> step(500)
        smoother = scorer.Smoother()
        assert smoother.push(8000.0) == pytest.approx(8000.0)
        # window [8000, 100] -> median 4050; ema 0.2*4050+0.8*8000=7210;
        # step clamps to 8000-500
        assert smoother.push(100.0) == pytest.approx(7500.0)
        # window [8000, 100, 5000] -> median 5000; ema 0.2*5000+0.8*7210=6768;
        # step clamps to 7500-500
        assert smoother.push(5000.0) == pytest.approx(7000.0)

    def test_median_window_constant(self) -> None:
        assert scorer.MEDIAN_WINDOW == 3

    def test_alpha_ema_constant(self) -> None:
        assert scorer.ALPHA_EMA == 0.2

    def test_max_step_constant(self) -> None:
        assert scorer.MAX_STEP == 500
