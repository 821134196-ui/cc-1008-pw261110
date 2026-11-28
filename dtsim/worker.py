"""Workers: logical processes holding (possibly unequal) shards of the dataset.

A worker never averages. It streams one Contribution per chunk: the *sum* of
per-sample gradients over that chunk plus the chunk's sample count. The
scheduler is the only place where a denominator is chosen.
"""

from dataclasses import dataclass
from typing import List, Tuple

from .model import grad_sum


def chunk_bounds(n, chunk_size):
    """[(start, end), ...] covering range(n); empty shard -> no chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    return [(s, min(s + chunk_size, n)) for s in range(0, n, chunk_size)]


@dataclass
class Contribution:
    """One partial-gradient message. Identity for dedup: (round_id, worker_id, chunk_id)."""
    round_id: int
    worker_id: str
    chunk_id: int
    count: int          # number of samples in this chunk
    gw: List[float]     # sum of per-sample dL/dw over the chunk
    gb: float           # sum of per-sample dL/db over the chunk


class Worker:
    def __init__(self, worker_id, samples, chunk_size):
        self.id = worker_id
        self.samples = list(samples)
        self.bounds: List[Tuple[int, int]] = chunk_bounds(len(samples), chunk_size)

    def n_chunks(self):
        return len(self.bounds)

    def chunk_size_of(self, chunk_id):
        s, e = self.bounds[chunk_id]
        return e - s

    def compute(self, round_id, chunk_id, params):
        """Compute this chunk's gradient sum against the broadcast params."""
        w, b = params
        s, e = self.bounds[chunk_id]
        gw, gb, cnt = grad_sum(self.samples[s:e], w, b)
        return Contribution(round_id, self.id, chunk_id, cnt, gw, gb)


def build_workers(dataset, shard_sizes, chunk_sizes):
    """Shard `dataset` contiguously into unequal shards -> {worker_id: Worker}.

    The same builder is used by the simulator and by the single-process
    reference, so both agree on which samples live in which (worker, chunk).
    """
    if sum(shard_sizes) != len(dataset):
        raise ValueError("shard_sizes must sum to len(dataset)")
    if len(shard_sizes) != len(chunk_sizes):
        raise ValueError("need one chunk_size per shard")
    workers = {}
    off = 0
    for i, (sz, cs) in enumerate(zip(shard_sizes, chunk_sizes)):
        wid = "W%d" % i
        workers[wid] = Worker(wid, dataset[off:off + sz], cs)
        off += sz
    return workers
