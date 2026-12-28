# SPDX-License-Identifier: Apache-2.0
"""state_aware config surface and adapter integration.

Config: "state_aware" is a new selection_algo value; a "state" block
tunes it (score_interval, enable_temp, beta) and is rejected with any
other algorithm; state_aware needs at least 2 paths.

Adapter: with scores injected through the router the store path works
end to end, picks follow the scores, and uniform_random is untouched.
"""

# Standard
from collections.abc import Iterator
from pathlib import Path
from typing import cast
import time

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.l2_adapters.fs_multi_l2_adapter import (
    FSMultiL2Adapter,
    FSMultiL2AdapterConfig,
)

NUM_DISKS = 2


class _Buf:
    """Minimal MemoryObj stand-in exposing ``get_size`` and ``byte_array``."""

    def __init__(self, data: bytes) -> None:
        self._data = bytearray(data)

    def get_size(self) -> int:
        return len(self._data)

    @property
    def byte_array(self) -> memoryview:
        return memoryview(self._data)


def _key(i: int) -> ObjectKey:
    return ObjectKey(
        chunk_hash=i.to_bytes(32, "little"),
        model_name="llama",
        kv_rank=0,
        cache_salt="tenant",
    )


def _bufs(payloads: list[bytes]) -> list:
    return cast("list", [_Buf(p) for p in payloads])


def _config(paths: list[Path], selection_algo: str = "uniform_random", state: dict | None = None) -> dict:
    spec = {
        "type": "fs_multi",
        "paths": [str(p) for p in paths],
        "selection_algo": selection_algo,
    }
    if state is not None:
        spec["state"] = state
    return spec


def _store_and_wait(adp: FSMultiL2Adapter, keys, payloads) -> None:
    task_id = adp.submit_store_task(keys, _bufs(payloads))
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        completed = adp.pop_completed_store_tasks()
        if task_id in completed:
            assert int(completed[task_id]) >= 0
            return
        time.sleep(0.01)
    pytest.fail("store task did not complete within 10s")


def _lookup_and_wait(adp: FSMultiL2Adapter, keys) -> list[bool]:
    task_id = adp.submit_lookup_and_lock_task(
        keys, {0: MemoryLayoutDesc(shapes=[], dtypes=[])}
    )
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        bitmap = adp.query_lookup_and_lock_result(task_id)
        if bitmap is not None:
            return [bitmap.test(i) for i in range(len(keys))]
        time.sleep(0.01)
    pytest.fail("lookup task did not complete within 5s")


def _load_and_wait(adp: FSMultiL2Adapter, keys, dsts: list[_Buf]) -> list[bool]:
    task_id = adp.submit_load_task(keys, cast("list", dsts))
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        bitmap = adp.query_load_result(task_id)
        if bitmap is not None:
            return [bitmap.test(i) for i in range(len(keys))]
        time.sleep(0.01)
    pytest.fail("load task did not complete within 5s")


def _data_files(disk: Path) -> list[Path]:
    return [p for p in disk.iterdir() if p.suffix == ".data"]


@pytest.fixture
def disk_dirs(tmp_path: Path) -> Iterator[list[Path]]:
    dirs = [tmp_path / f"d{i}" for i in range(NUM_DISKS)]
    for d in dirs:
        d.mkdir()
    yield dirs


class TestStateAwareConfig:
    def test_state_aware_accepted_with_defaults(self) -> None:
        cfg = FSMultiL2AdapterConfig.from_dict(_config(["/a", "/b"], selection_algo="state_aware"))
        assert cfg.selection_algo == "state_aware"
        assert cfg.state is not None
        assert cfg.state.score_interval == pytest.approx(300.0)
        assert cfg.state.enable_temp is True
        assert cfg.state.beta == pytest.approx(2.0)

    def test_state_block_fields_parsed(self) -> None:
        cfg = FSMultiL2AdapterConfig.from_dict(
            _config(
                ["/a", "/b"],
                selection_algo="state_aware",
                state={"score_interval": 60.0, "enable_temp": False, "beta": 4.0},
            )
        )
        assert cfg.state is not None
        assert cfg.state.score_interval == pytest.approx(60.0)
        assert cfg.state.enable_temp is False
        assert cfg.state.beta == pytest.approx(4.0)

    @pytest.mark.parametrize(
        "state",
        [
            {"score_interval": 0.0},
            {"score_interval": -1.0},
            {"beta": 0.0},
            {"beta": -0.5},
            {"enable_temp": "yes"},
            {"score_interval": "fast"},
        ],
    )
    def test_state_block_validation(self, state: dict) -> None:
        with pytest.raises(ValueError):
            FSMultiL2AdapterConfig.from_dict(
                _config(["/a", "/b"], selection_algo="state_aware", state=state)
            )

    def test_state_aware_requires_two_paths(self) -> None:
        with pytest.raises(ValueError, match="state_aware"):
            FSMultiL2AdapterConfig.from_dict(_config(["/a"], selection_algo="state_aware"))

    def test_state_block_with_other_algo_ignored(self) -> None:
        # state block is silently ignored (INFO log) when the algorithm
        # is not state_aware; only state_aware + <2 paths is an error
        cfg = FSMultiL2AdapterConfig.from_dict(
            _config(["/a", "/b"], selection_algo="uniform_random", state={"beta": 2.0})
        )
        assert cfg.selection_algo == "uniform_random"
        assert cfg.state is None

    def test_unknown_algo_lists_both_names(self) -> None:
        with pytest.raises(ValueError) as excinfo:
            FSMultiL2AdapterConfig.from_dict(_config(["/a", "/b"], selection_algo="round_robin"))
        message = str(excinfo.value)
        assert "uniform_random" in message
        assert "state_aware" in message


class TestStateAwareAdapter:
    def test_store_load_roundtrip_with_injected_scores(self, disk_dirs: list[Path]) -> None:
        adp = FSMultiL2Adapter(
            FSMultiL2AdapterConfig.from_dict(_config(disk_dirs, selection_algo="state_aware"))
        )
        try:
            adp._router.inject_scores(
                [(0, 9000, 1.0, None), (1, 5000, 1.0, None)]
            )
            keys = [_key(i) for i in range(8)]
            payloads = [bytes([i]) * 64 for i in range(8)]
            _store_and_wait(adp, keys, payloads)

            assert _lookup_and_wait(adp, keys) == [True] * 8
            dsts = [_Buf(b"\x00" * len(p)) for p in payloads]
            assert _load_and_wait(adp, keys, dsts) == [True] * 8
            assert [bytes(d.byte_array) for d in dsts] == payloads
        finally:
            adp.close()

        total = sum(len(_data_files(d)) for d in disk_dirs)
        assert total == 8

    def test_picks_follow_scores_statistically(self, disk_dirs: list[Path]) -> None:
        adp = FSMultiL2Adapter(
            FSMultiL2AdapterConfig.from_dict(_config(disk_dirs, selection_algo="state_aware"))
        )
        try:
            adp._router.inject_scores(
                [(0, 9600, 1.0, None), (1, 3000, 1.0, None)]
            )
            keys = [_key(i) for i in range(120)]
            payloads = [b"x" * 32 for _ in keys]
            _store_and_wait(adp, keys, payloads)
        finally:
            adp.close()

        counts = [len(_data_files(d)) for d in disk_dirs]
        # p(disk0) = 0.96**2 / (0.96**2 + 0.3**2) = 0.911
        assert counts[0] > 80
        assert counts[1] > 0  # the weight floor keeps disk1 reachable
        assert sum(counts) == 120

    def test_gated_disk_receives_no_writes(self, disk_dirs: list[Path]) -> None:
        adp = FSMultiL2Adapter(
            FSMultiL2AdapterConfig.from_dict(_config(disk_dirs, selection_algo="state_aware"))
        )
        try:
            adp._router.inject_scores(
                [(0, 10000, 1.0, 80.0), (1, 5000, 1.0, None)]
            )
            keys = [_key(i) for i in range(20)]
            payloads = [b"y" * 16 for _ in keys]
            _store_and_wait(adp, keys, payloads)
        finally:
            adp.close()

        assert len(_data_files(disk_dirs[0])) == 0
        assert len(_data_files(disk_dirs[1])) == 20

    def test_uniform_random_untouched(self, disk_dirs: list[Path]) -> None:
        # regression guard: the default algorithm still works unchanged
        adp = FSMultiL2Adapter(
            FSMultiL2AdapterConfig.from_dict(_config(disk_dirs))
        )
        try:
            keys = [_key(i) for i in range(4)]
            payloads = [b"z" * 16 for _ in keys]
            _store_and_wait(adp, keys, payloads)
            assert _lookup_and_wait(adp, keys) == [True] * 4
        finally:
            adp.close()
        assert sum(len(_data_files(d)) for d in disk_dirs) == 4
