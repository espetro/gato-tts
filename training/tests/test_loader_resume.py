"""Resuming must continue the data stream, cheaply and reproducibly."""
import itertools
import json
from types import SimpleNamespace as NS

import pytest

from training.checkpoint import drop_restart_checkpoints
from training.resumable import make_resumable_loader_cls


class _Base:
    """The parts of the fork's DataLoader the subclass relies on."""

    def __init__(self, entries, seed, shuffle=True):
        import random

        self.entries, self.shuffle, self.rng = entries, shuffle, random.Random(seed)
        self.batch_size, self.num_bucket_batches, self.io_workers = 2, 3, 4
        self.jsonl, self.reads = "x", 0

    def get_entry(self, i):
        return NS(i=i)

    def _sample_or_none(self, entry):
        self.reads += 1
        return entry.i, self.rng.random()

    def _row_len(self, sample):
        return sample[0]

    def _collate(self, batch):
        return tuple(batch)

    def __iter__(self):
        return self._batches()


def _loader(seed=7):
    entries = [json.dumps({"path": str(i)}) for i in range(20)]  # 3 pools of 3 batches
    return make_resumable_loader_cls(_Base)(entries, seed=seed)


def test_stream_is_reproducible_across_loaders():
    first, second = (list(itertools.islice(_loader(), 25)) for _ in range(2))
    assert first == second
    assert first[:9] != first[9:18], "each epoch is a new shuffle"


@pytest.mark.parametrize("start", [1, 3, 4, 9, 14])
def test_seek_continues_the_stream_without_reading_the_past(start):
    whole = list(itertools.islice(_loader(), 25))
    resumed = _loader().seek(start)
    assert list(itertools.islice(resumed, 25 - start)) == whole[start:]
    far = _loader().seek(9000)
    next(iter(far))
    assert far.reads <= 6


def test_an_epoch_reads_no_clip_twice():
    ids = [i for batch in itertools.islice(_loader(), 9) for i, _ in batch]
    assert len(ids) == len(set(ids)) == 18


def test_restart_checkpoints_do_not_displace_regular_ones(tmp_path):
    for step in (500, 601, 702, 1000):
        (tmp_path / f"ckpt_step_{step:08d}.pt").touch()
        (tmp_path / f"ckpt_step_{step:08d}.pt.meta.json").touch()
    drop_restart_checkpoints(tmp_path, 500, 702)
    assert sorted(int(p.name[10:18]) for p in tmp_path.glob("*.pt")) == [500, 702, 1000]
    assert len(list(tmp_path.iterdir())) == 6
