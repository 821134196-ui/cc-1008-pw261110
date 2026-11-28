"""dtsim: a GPU-free, deterministic distributed-training simulator.

Pure standard library. Logical worker processes stream partial-gradient
contributions to a scheduler which deduplicates them, shrinks the round
when workers depart, and declares -- before every optimizer step -- exactly
which samples count and what denominator is used.
"""

from .model import LinearModel, grad_sum, make_dataset
from .optimizer import MomentumSGD
from .worker import Worker, Contribution, build_workers, chunk_bounds
from .scheduler import Scheduler, CommitRecord
from .simulator import Simulator, BeginRound, Send, Flush, Disconnect, Reconnect, Commit
from .reference import aggregate, replay, full_batch_reference
from .verify import verify_commit_log

__all__ = [
    "LinearModel", "grad_sum", "make_dataset",
    "MomentumSGD",
    "Worker", "Contribution", "build_workers", "chunk_bounds",
    "Scheduler", "CommitRecord",
    "Simulator", "BeginRound", "Send", "Flush", "Disconnect", "Reconnect", "Commit",
    "aggregate", "replay", "full_batch_reference",
    "verify_commit_log",
]
