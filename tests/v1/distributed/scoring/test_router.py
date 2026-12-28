# SPDX-License-Identifier: Apache-2.0
"""The StateRouter for the state_aware selection algorithm.

Weights: (score/10000) ** beta, with a floor lifting every non-zero
weight to max weight x WEIGHT_FLOOR_RATIO. A zero weight stays zero
(gated). Temperature >= TEMP_REJECT_C gates a disk outright. A disk
whose coverage is under MIN_COVERAGE is unknown and never selected.
"""

# Standard
from collections.abc import Iterator
from pathlib import Path
import random

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.scoring.router import StateRouter


def _key(i: int) -> str:
    # a stable stand-in for the mount path of disk i
    return f"/mnt/disk{i}"


def _two_disk_router(beta: float = 2.0) -> StateRouter:
    router = StateRouter(
        paths=[_key(0), _key(1)],
        collector=None,
        score_interval=300.0,
        enable_temp=True,
        beta=beta,
    )
    return router


def _inject(router: StateRouter, entries: list[tuple[int, float, float, float | None]]) -> None:
    """Directly set per-disk (score, coverage, disk_temp) bypassing curves."""
    router.inject_scores(entries)


class TestWeights:
    def test_beta_two_gives_ten_x_ratio_for_9600_vs_3000(self) -> None:
        # weight = (score/10000) ** beta; (0.96/0.3) ** 2 = 10.24
        router = _two_disk_router(beta=2.0)
        _inject(router, [(0, 9600, 1.0, None), (1, 3000, 1.0, None)])
        w = router.weights()
        assert w[0] / w[1] == pytest.approx((0.96 / 0.30) ** 2)

    def test_beta_four_gives_power_ratio_for_10000_vs_5000(self) -> None:
        # (1.0/0.5)**4 = 16; the floor does not trigger because
        # (0.5)**4 = 0.0625 > max_weight * 0.03 = 0.03
        router = _two_disk_router(beta=4.0)
        _inject(router, [(0, 10000, 1.0, None), (1, 5000, 1.0, None)])
        w = router.weights()
        assert w[0] / w[1] == pytest.approx((1.0 / 0.50) ** 4)

    def test_floor_lifts_small_nonzero_to_three_percent_of_max(self) -> None:
        router = _two_disk_router(beta=2.0)
        _inject(router, [(0, 10000, 1.0, None), (1, 100, 1.0, None)])
        w = router.weights()
        # (0.01)**2 = 0.0001 -> lifted to 1.0 * 0.03
        assert w[1] == pytest.approx(0.03 * w[0])

    def test_zero_weight_stays_zero(self) -> None:
        router = _two_disk_router(beta=2.0)
        _inject(router, [(0, 10000, 1.0, None), (1, 0, 1.0, None)])
        w = router.weights()
        assert w[1] == 0.0

    def test_temp_at_reject_threshold_gates_disk(self) -> None:
        router = _two_disk_router(beta=2.0)
        _inject(router, [(0, 10000, 1.0, 75.0), (1, 5000, 1.0, None)])
        w = router.weights()
        assert w[0] == 0.0
        assert w[1] > 0.0

    def test_temp_just_below_threshold_stays_eligible(self) -> None:
        router = _two_disk_router(beta=2.0)
        _inject(router, [(0, 10000, 1.0, 74.9), (1, 5000, 1.0, None)])
        w = router.weights()
        assert w[0] > 0.0

    def test_unknown_coverage_gets_trickle_weight(self) -> None:
        router = _two_disk_router(beta=2.0)
        _inject(router, [(0, 10000, 0.4, None), (1, 5000, 1.0, None)])
        w = router.weights()
        # unknown means we cannot see it, not that it is broken
        assert w[0] == pytest.approx(0.05)

    def test_coverage_at_min_boundary_is_selectable(self) -> None:
        router = _two_disk_router(beta=2.0)
        _inject(router, [(0, 10000, 0.5, None), (1, 5000, 1.0, None)])
        w = router.weights()
        assert w[0] > 0.0


class TestConstruction:
    def test_single_disk_raises(self) -> None:
        with pytest.raises(ValueError, match="state_aware"):
            StateRouter(
                paths=[_key(0)],
                collector=None,
                score_interval=300.0,
                enable_temp=True,
                beta=2.0,
            )

    def test_zero_disks_raises(self) -> None:
        with pytest.raises(ValueError, match="state_aware"):
            StateRouter(
                paths=[],
                collector=None,
                score_interval=300.0,
                enable_temp=True,
                beta=2.0,
            )


class TestPicking:
    def test_all_gated_falls_back_to_random(self) -> None:
        router = _two_disk_router(beta=2.0)
        _inject(router, [(0, 10000, 1.0, 80.0), (1, 8000, 1.0, 76.0)])
        # better to write to a hot disk than to crash the adapter
        idx = router.pick(random.Random(0), 2, None)
        assert idx in (0, 1)

    def test_no_scores_yet_picks_with_trickle_weight(self) -> None:
        router = _two_disk_router(beta=2.0)
        # all disks unknown (coverage 0.0) -> trickle weight -> pick works
        idx = router.pick(random.Random(0), 2, None)
        assert idx in (0, 1)

    def test_pick_returns_a_valid_disk_index(self) -> None:
        router = _two_disk_router(beta=2.0)
        _inject(router, [(0, 10000, 1.0, None), (1, 8000, 1.0, None)])
        idx = router.pick(random.Random(0), 2, None)
        assert idx in (0, 1)

    def test_healthier_disk_gets_the_majority(self) -> None:
        router = _two_disk_router(beta=2.0)
        _inject(router, [(0, 9600, 1.0, None), (1, 3000, 1.0, None)])
        rng = random.Random(42)
        counts = [0, 0]
        for _ in range(400):
            counts[router.pick(rng, 2, None)] += 1
        # p0 = 0.9216/(0.9216+0.09) = 0.911 -> ~364 of 400
        assert counts[0] > 300
        assert counts[1] > 0  # the floor keeps the weak disk reachable

    def test_gated_disk_is_never_picked(self) -> None:
        router = _two_disk_router(beta=2.0)
        _inject(router, [(0, 10000, 1.0, 80.0), (1, 5000, 1.0, None)])
        rng = random.Random(0)
        for _ in range(100):
            assert router.pick(rng, 2, None) == 1


class TestRefreshFromRaw:
    def test_worn_disk_scores_lower_than_fresh_disk(self) -> None:
        router = _two_disk_router(beta=2.0)
        fresh = {
            "wear_pct": 5.0, "spare_pct": 95.0,
            "capacity_used_ratio": 0.2,
            "disk_temp_c": 35.0, "chassis_temp_c": 28.0, "cpu_temp_c": 45.0,
        }
        worn = {
            "wear_pct": 90.0, "spare_pct": 10.0,
            "capacity_used_ratio": 0.9,
            "disk_temp_c": 60.0, "chassis_temp_c": 40.0, "cpu_temp_c": 70.0,
        }
        router.refresh_from({_key(0): fresh, _key(1): worn})
        s = router.scores()
        assert s[0] > s[1]

    def test_static_metrics_alone_cover_half(self) -> None:
        # wear+spare+capacity+3 temps = 0.21+0.09+0.15+0.09+0.03+0.03 = 0.60
        raw = {
            "wear_pct": 0.0, "spare_pct": 100.0,
            "capacity_used_ratio": 0.0,
            "disk_temp_c": 30.0, "chassis_temp_c": 25.0, "cpu_temp_c": 40.0,
        }
        router = StateRouter(
            paths=[_key(0), _key(1)],
            collector=None,
            score_interval=300.0,
            enable_temp=True,
            beta=2.0,
        )
        router.refresh_from({_key(0): raw, _key(1): raw})
        assert all(cov >= scorer_cov for cov, scorer_cov in zip(router.coverages(), [0.6, 0.6]))

    def test_empty_raw_makes_disks_unknown_with_trickle(self) -> None:
        router = _two_disk_router(beta=2.0)
        router.refresh_from({_key(0): {}, _key(1): {}})
        # unknown disks still get trickle weight, so all > 0
        assert all(w == pytest.approx(0.05) for w in router.weights())

    def test_enable_temp_false_drops_temp_metrics_and_gate(self) -> None:
        router = StateRouter(
            paths=[_key(0), _key(1)],
            collector=None,
            score_interval=300.0,
            enable_temp=False,
            beta=2.0,
        )
        # enough static + I/O metrics for coverage >= 0.5 without temps
        hot = {
            "wear_pct": 5.0, "spare_pct": 95.0, "capacity_used_ratio": 0.2,
            "aqu_sz": 1.0, "await_ms": 1.0, "util": 0.3,
            "disk_temp_c": 90.0,  # would gate if temps were enabled
        }
        cool = {
            "wear_pct": 5.0, "spare_pct": 95.0, "capacity_used_ratio": 0.2,
            "aqu_sz": 1.0, "await_ms": 1.0, "util": 0.3,
            "disk_temp_c": 30.0,
        }
        router.refresh_from({_key(0): hot, _key(1): cool})
        w = router.weights()
        assert w[0] > 0.0
        assert w[1] > 0.0

    def test_faster_disk_scores_higher_via_tier_tables(self) -> None:
        # rel is always None in the pipeline (retained but never assigned),
        # so perf sub-metrics use only their tier-table absolute scores
        router = _two_disk_router(beta=2.0)
        fast = {
            "wear_pct": 5.0, "spare_pct": 95.0, "capacity_used_ratio": 0.2,
            "w_bw_mbs": 5000.0, "w_iops": 200000.0, "w_lat_ms": 0.02,
            "r_bw_mbs": 5000.0, "r_iops": 200000.0, "r_lat_ms": 0.02,
        }
        slow = {
            "wear_pct": 5.0, "spare_pct": 95.0, "capacity_used_ratio": 0.2,
            "w_bw_mbs": 300.0, "w_iops": 5000.0, "w_lat_ms": 1.0,
            "r_bw_mbs": 300.0, "r_iops": 2000.0, "r_lat_ms": 2.0,
        }
        router.refresh_from({_key(0): fast, _key(1): slow})
        s = router.scores()
        assert s[0] > s[1]

    def test_no_temp_gate_below_threshold_via_refresh(self) -> None:
        router = _two_disk_router(beta=2.0)
        raw = {
            "wear_pct": 0.0, "spare_pct": 100.0, "disk_temp_c": 40.0,
            "aqu_sz": 1.0, "await_ms": 1.0, "util": 0.3,
        }
        router.refresh_from({_key(0): raw, _key(1): raw})
        assert all(w > 0.0 for w in router.weights())
