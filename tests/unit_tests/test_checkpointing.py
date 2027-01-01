# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Dataloader sidecars used alongside native DCP training checkpoints."""

from types import SimpleNamespace
from unittest import mock

import pytest

from megatron.training.checkpointing import maybe_load_dataloader_state, maybe_save_dataloader_state


def test_maybe_save_dataloader_state_uses_explicit_process_groups(tmp_path):
    """Dataloader checkpoints use the supplied module groups and canonical model-parallel path.

    The data-parallel group here is the full data-distribution group (dp x gtp_remat), which is
    the axis the dataloader shards on; the replicate group would give gtp_remat peers one name.
    """
    groups = {
        "tp": SimpleNamespace(rank=0, size=2),
        "pp": SimpleNamespace(rank=0, size=2),
        "dp": SimpleNamespace(rank=3, size=4),
    }
    barriers = []
    saved = []
    iterator = SimpleNamespace(
        iterable=SimpleNamespace(save_state=lambda: {"global_sequence_id": 16})
    )

    with (
        mock.patch(
            "megatron.training.checkpointing.get_pg_rank", side_effect=lambda group: group.rank
        ),
        mock.patch(
            "megatron.training.checkpointing.mpu.get_context_parallel_group", return_value=None
        ),
        mock.patch(
            "megatron.training.checkpointing.torch.distributed.barrier",
            side_effect=lambda group: barriers.append(group),
        ),
        mock.patch(
            "megatron.training.checkpointing.torch.save",
            side_effect=lambda state, path: saved.append((state, path)),
        ),
    ):
        maybe_save_dataloader_state(
            iterator,
            2,
            tmp_path,
            tp_group=groups["tp"],
            pp_group=groups["pp"],
            dp_group=groups["dp"],
        )

    assert barriers == [groups["dp"], groups["dp"]]
    assert saved[0][0] == {"dataloader_state_dict": {"global_sequence_id": 16}}
    assert saved[0][1] == str(
        tmp_path / "iter_0000002" / "train_dataloader_dprank003.pt"
    )


@pytest.mark.parametrize("dp_rank", [0, 3])
@pytest.mark.parametrize("cp_rank", [None, 0, 1])
def test_maybe_save_dataloader_state_rank_independent_writes_one_file(tmp_path, dp_rank, cp_rank):
    """Rank-independent state is written only by data rank 0 on the first CP rank."""
    groups = {
        "tp": SimpleNamespace(rank=0, size=1),
        "pp": SimpleNamespace(rank=0, size=1),
        "dp": SimpleNamespace(rank=dp_rank, size=4),
    }
    barriers = []
    saved = []
    save_state_calls = []
    cp_group = None if cp_rank is None else SimpleNamespace(rank=cp_rank, size=2)

    def save_state():
        save_state_calls.append(True)
        return {"global_sequence_id": 16}

    iterator = SimpleNamespace(
        iterable=SimpleNamespace(save_state=save_state, is_save_state_rank_independent=True)
    )

    with (
        mock.patch(
            "megatron.training.checkpointing.get_pg_rank", side_effect=lambda group: group.rank
        ),
        mock.patch(
            "megatron.training.checkpointing.mpu.get_context_parallel_group", return_value=None
        ),
        mock.patch(
            "megatron.training.checkpointing.torch.distributed.barrier",
            side_effect=lambda group: barriers.append(group),
        ),
        mock.patch(
            "megatron.training.checkpointing.torch.save",
            side_effect=lambda state, path: saved.append((state, path)),
        ),
    ):
        maybe_save_dataloader_state(
            iterator,
            2,
            tmp_path,
            tp_group=groups["tp"],
            pp_group=groups["pp"],
            dp_group=groups["dp"],
            cp_group=cp_group,
        )

    if cp_rank == 1:
        assert barriers == []
        assert saved == []
        assert save_state_calls == []
        return

    # All DP ranks on the first CP rank join the barriers; only DP0 builds and writes state.
    assert barriers == [groups["dp"], groups["dp"]]
    if dp_rank == 0:
        assert saved[0][1] == str(
            tmp_path / "iter_0000002" / "train_dataloader_dprank000.pt"
        )
        assert save_state_calls == [True]
    else:
        assert saved == []
        assert save_state_calls == []


def test_maybe_save_dataloader_state_skips_empty_state_after_barriers(tmp_path):
    """Ranks without dataloader state participate in barriers but do not write a file."""
    group = SimpleNamespace(rank=0, size=1)
    iterator = SimpleNamespace(iterable=SimpleNamespace(save_state=lambda: None))
    barriers = []

    with (
        mock.patch(
            "megatron.training.checkpointing.get_pg_rank",
            side_effect=lambda process_group: process_group.rank,
        ),
        mock.patch(
            "megatron.training.checkpointing.mpu.get_context_parallel_group", return_value=None
        ),
        mock.patch(
            "megatron.training.checkpointing.torch.distributed.barrier",
            side_effect=lambda group: barriers.append(group),
        ),
        mock.patch("megatron.training.checkpointing.torch.save") as save,
    ):
        maybe_save_dataloader_state(
            iterator, 2, tmp_path, tp_group=group, pp_group=group, dp_group=group
        )

    assert barriers == [group, group]
    save.assert_not_called()


@pytest.mark.parametrize(
    "cp_rank,global_cp_rank,should_save",
    [
        (None, None, True),
        (None, 0, True),
        (None, 1, False),
        (0, None, True),
        (1, None, False),
        (0, 1, True),
        (1, 0, False),
    ],
)
def test_maybe_save_dataloader_state_context_parallel_groups(
    tmp_path, cp_rank, global_cp_rank, should_save
):
    """Explicit CP groups take precedence; an absent global group must not assert."""
    model_group = SimpleNamespace(rank=0, size=1)
    dp_group = SimpleNamespace(rank=1, size=2)
    cp_group = None if cp_rank is None else SimpleNamespace(rank=cp_rank, size=2)
    global_cp_group = (
        None if global_cp_rank is None else SimpleNamespace(rank=global_cp_rank, size=2)
    )
    iterator = SimpleNamespace(
        iterable=SimpleNamespace(save_state=mock.Mock(return_value={"position": 16}))
    )

    def get_context_parallel_group(check_initialized=True):
        if check_initialized and global_cp_group is None:
            raise AssertionError("context parallel group is not initialized")
        return global_cp_group

    with (
        mock.patch(
            "megatron.training.checkpointing.get_pg_rank",
            side_effect=lambda process_group: process_group.rank,
        ),
        mock.patch(
            "megatron.training.checkpointing.mpu.get_context_parallel_group",
            side_effect=get_context_parallel_group,
        ) as get_cp_group,
        mock.patch(
            "megatron.training.checkpointing.mpu.get_context_parallel_rank",
            side_effect=AssertionError("Must not require the global CP rank"),
        ),
        mock.patch("megatron.training.checkpointing.torch.distributed.barrier") as barrier,
        mock.patch("megatron.training.checkpointing.torch.save") as save,
    ):
        maybe_save_dataloader_state(
            iterator,
            2,
            tmp_path,
            tp_group=model_group,
            pp_group=model_group,
            dp_group=dp_group,
            cp_group=cp_group,
        )

    if cp_group is None:
        get_cp_group.assert_called_once_with(check_initialized=False)
    else:
        get_cp_group.assert_not_called()

    if should_save:
        iterator.iterable.save_state.assert_called_once_with()
        assert barrier.call_args_list == [mock.call(group=dp_group), mock.call(group=dp_group)]
        save.assert_called_once_with(
            {"dataloader_state_dict": {"position": 16}},
            str(tmp_path / "iter_0000002" / "train_dataloader_dprank001.pt"),
        )
    else:
        iterator.iterable.save_state.assert_not_called()
        barrier.assert_not_called()
        save.assert_not_called()


@pytest.mark.parametrize("save_path", [None, ""])
def test_maybe_save_dataloader_state_disabled_without_global_groups(save_path):
    """Text-only training without dataloader-state saving must not inspect CP groups."""
    with mock.patch(
        "megatron.training.checkpointing.mpu.get_context_parallel_group",
        side_effect=AssertionError("Must not inspect CP when dataloader saving is disabled"),
    ) as get_cp_group:
        maybe_save_dataloader_state(iter([1]), 2, save_path)
    get_cp_group.assert_not_called()


_LOAD_GROUPS = {"tp": SimpleNamespace(rank=0, size=1), "pp": SimpleNamespace(rank=0, size=1)}


def _dp_group(rank):
    return SimpleNamespace(rank=rank, size=4)


def _save_loader_state(path, iteration, dp_rank, iterable):
    with (
        mock.patch(
            "megatron.training.checkpointing.get_pg_rank", side_effect=lambda group: group.rank
        ),
        mock.patch(
            "megatron.training.checkpointing.mpu.get_context_parallel_group", return_value=None
        ),
        mock.patch("megatron.training.checkpointing.torch.distributed.barrier"),
    ):
        maybe_save_dataloader_state(
            SimpleNamespace(iterable=iterable),
            iteration,
            str(path),
            tp_group=_LOAD_GROUPS["tp"],
            pp_group=_LOAD_GROUPS["pp"],
            dp_group=_dp_group(dp_rank),
        )


def _load_loader_state(path, iteration, dp_rank, iterable, **kwargs):
    with (
        mock.patch(
            "megatron.training.checkpointing.get_pg_rank", side_effect=lambda group: group.rank
        ),
    ):
        maybe_load_dataloader_state(
            SimpleNamespace(iterable=iterable),
            iteration,
            None if path is None else str(path),
            pp_group=_LOAD_GROUPS["pp"],
            dp_group=_dp_group(dp_rank),
            **kwargs,
        )


class _StatefulLoader:
    def __init__(self, state=None, rank_independent=False):
        self.state = state
        self.restored = None
        if rank_independent:
            self.is_save_state_rank_independent = True

    def save_state(self):
        return self.state

    def restore_state(self, state):
        self.restored = state


def test_maybe_load_dataloader_state_round_trips_per_rank_state(tmp_path):
    for dp_rank in range(4):
        _save_loader_state(tmp_path, 7, dp_rank, _StatefulLoader({"cursor": 10 + dp_rank}))

    for dp_rank in range(4):
        loader = _StatefulLoader()
        _load_loader_state(tmp_path, 7, dp_rank, loader)
        assert loader.restored == {"cursor": 10 + dp_rank}


def test_maybe_load_dataloader_state_rank_independent_reads_single_file(tmp_path):
    _save_loader_state(tmp_path, 3, 0, _StatefulLoader({"cursor": 99}, rank_independent=True))
    assert [p.name for p in tmp_path.rglob("*.pt")] == ["train_dataloader_dprank000.pt"]

    for dp_rank in range(4):
        loader = _StatefulLoader(rank_independent=True)
        _load_loader_state(tmp_path, 3, dp_rank, loader)
        assert loader.restored == {"cursor": 99}


def test_maybe_load_dataloader_state_missing_state(tmp_path):
    loader = _StatefulLoader()
    _load_loader_state(tmp_path, 5, 0, loader)
    assert loader.restored is None

    with pytest.raises(FileNotFoundError):
        _load_loader_state(tmp_path, 5, 0, loader, strict=True)


def test_maybe_load_dataloader_state_unreadable_state(tmp_path):
    _save_loader_state(tmp_path, 5, 0, _StatefulLoader({"cursor": 1}))
    loader = _StatefulLoader()
    loader.restore_state = mock.Mock(side_effect=ValueError("bad state"))

    _load_loader_state(tmp_path, 5, 0, loader)  # tolerated by default
    with pytest.raises(RuntimeError, match="Failed to restore"):
        _load_loader_state(tmp_path, 5, 0, loader, strict=True)


def test_maybe_load_dataloader_state_disabled_cases(tmp_path):
    loader = _StatefulLoader()
    _load_loader_state(None, 5, 0, loader)  # no path
    _load_loader_state("", 5, 0, loader)
    maybe_load_dataloader_state(None, 5, str(tmp_path))  # no iterator
    _load_loader_state(tmp_path, 5, 0, SimpleNamespace())  # loader cannot restore
    assert loader.restored is None

    with pytest.raises(RuntimeError, match="restore_state"):
        _load_loader_state(tmp_path, 5, 0, SimpleNamespace(), strict=True)
