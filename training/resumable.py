"""A data stream that resumes at any batch without replaying the ones before it.

Long MPS runs restart from a checkpoint about every 100 steps (Metal driver
memory). Upstream's loader can only be resumed by reading every consumed batch
again, 64 ms each on this Mac: 5 minutes per restart by step 5000. It also
cannot repeat a stream, because its worker threads share one random generator.
"""

from __future__ import annotations

import random
import threading
from concurrent.futures import ThreadPoolExecutor


def make_resumable_loader_cls(base_cls):
    """Subclass the fork's DataLoader, importable only once the fork is on
    sys.path. The first epoch visits clips in upstream's order for the seed."""

    class ResumableDataLoader(base_cls):
        def __init__(self, *args, **kwargs):
            self._local = threading.local()
            super().__init__(*args, **kwargs)
            self._seed = kwargs.get("seed", 0)
            self._start_batch = 0

        # Upstream's worker threads draw from one shared generator, so cuts and
        # prompts depend on thread timing. Here every clip gets its own,
        # seeded by what it is and when it is read.
        @property
        def rng(self):
            return self._local.rng

        @rng.setter
        def rng(self, value):
            self._local.rng = value

        def seek(self, batch_index):
            """The next iteration starts at this batch, without reading the
            clips before it (replaying cost 64 ms per batch on every resume)."""
            self._start_batch = batch_index
            return self

        def _batches(self):
            """Upstream's epoch, shuffle and length-bucket scheme, computed from
            the batch index alone. Exact while every clip is readable: an
            unreadable clip drops one batch from its pool, as upstream."""
            self._failures = 0
            size, start = self.batch_size, self._start_batch
            per_pool = max(1, self.num_bucket_batches)
            pools = len(self.entries) // (per_pool * size)
            if not pools:
                raise ValueError(
                    f"{len(self.entries)} entries in {self.jsonl}, but one shuffle pool "
                    f"needs num_bucket_batches x batch_size = {per_pool * size}")
            order_rng = random.Random(self._seed)
            epoch = 0

            def sample(job):
                key, entry = job
                self.rng = random.Random(key)
                return self._sample_or_none(entry)

            with ThreadPoolExecutor(max_workers=self.io_workers) as workers:
                while True:
                    order = list(range(len(self.entries)))
                    if self.shuffle:
                        order_rng.shuffle(order)
                    yielded = 0
                    for pool in range(pools):
                        skip = start - (epoch * pools + pool) * per_pool
                        if skip >= per_pool:
                            continue
                        ids = order[pool * per_pool * size : (pool + 1) * per_pool * size]
                        jobs = [(f"{self._seed}/{epoch}/{i}", self.get_entry(i)) for i in ids]
                        got = [s for s in workers.map(sample, jobs) if s is not None]
                        got.sort(key=self._row_len)
                        batches = [got[i : i + size] for i in range(0, len(got) - size + 1, size)]
                        if self.shuffle:
                            random.Random(f"{self._seed}/{epoch}/pool{pool}").shuffle(batches)
                        yielded += len(batches)
                        for batch in batches[max(0, skip):]:
                            yield self._collate(batch)
                    if not yielded and (epoch + 1) * pools * per_pool > start:
                        raise ValueError(
                            f"no readable samples in {self.jsonl}: {self._failures} failures")
                    epoch += 1

    return ResumableDataLoader
