"""The scheduler: dedup, shrink-on-departure, and pre-commit declaration.

Protocol per round:
  1. begin_round(planned_ids) opens a round with a fixed participant set.
  2. submit(contribution) is idempotent on (round, worker, chunk): retries
     and duplicate deliveries are acknowledged but never counted twice.
     Messages for closed rounds are stale; messages from workers outside the
     planned set are refused.
  3. worker_departed(worker_id) shrinks the round:
       - policy "accept_partial": chunks already received (or still arriving
         in-flight) from the departed worker stay eligible;
       - policy "all_or_nothing": the departed worker is dropped entirely,
         including contributions already received.
  4. commit() FIRST declares the CommitRecord -- exactly which (worker, chunk)
     contributions count, the denominator (total samples counted), and the
     resulting mean gradient -- and only THEN applies one optimizer step.
     A round produces at most one step; an empty round aborts with no step.
"""

from collections import Counter
from dataclasses import dataclass
from typing import List, Tuple

ACCEPTED = "accepted"
DUPLICATE = "duplicate"            # same (round, worker, chunk) seen again: not re-counted
STALE = "stale"                    # round already closed
NOT_PARTICIPATING = "not_participating"  # worker not in this round's planned set
DROPPED_DEPARTED = "dropped_departed"    # all_or_nothing: worker already dropped


@dataclass
class CommitRecord:
    """The pre-commit declaration: the single source of truth for a step."""
    round_id: int
    entries: Tuple[Tuple[str, int, int], ...]  # (worker_id, chunk_id, count), acceptance order
    denominator: int                           # total samples counted in this step
    gw: List[float]                            # mean gradient actually applied
    gb: float


def aggregate(contributions, dim):
    """Sum gradient-sums in iteration order, divide by total sample count.

    Shared by Scheduler.commit and reference.replay so both perform the
    identical sequence of float operations (bitwise-identical results).
    """
    gw = [0.0] * dim
    gb = 0.0
    denom = 0
    for c in contributions:
        denom += c.count
        for j in range(dim):
            gw[j] += c.gw[j]
        gb += c.gb
    if denom:
        gw = [g / denom for g in gw]
        gb /= denom
    return gw, gb, denom


class Scheduler:
    def __init__(self, model, optimizer, policy="accept_partial", on_declare=None):
        if policy not in ("accept_partial", "all_or_nothing"):
            raise ValueError("unknown policy: %r" % policy)
        self.model = model
        self.optimizer = optimizer
        self.policy = policy
        self.on_declare = on_declare  # optional hook, called with CommitRecord before the step
        self.dim = len(model.w)

        self.round_id = -1
        self.round_open = False
        self.planned = set()
        self.departed = set()
        self.accepted = {}            # (worker_id, chunk_id) -> Contribution, insertion-ordered

        self.records: List[CommitRecord] = []  # one per committed round, in order
        self.aborted: List[int] = []           # round ids aborted with zero samples
        self.stats = Counter()

    # -- round lifecycle -------------------------------------------------

    def begin_round(self, participant_ids):
        if self.round_open:
            raise RuntimeError("previous round not committed")
        self.round_id += 1
        self.round_open = True
        self.planned = set(participant_ids)
        self.departed = set()
        self.accepted = {}

    def submit(self, c):
        """Deliver one contribution. Idempotent on (round, worker, chunk)."""
        if not self.round_open or c.round_id != self.round_id:
            self.stats[STALE] += 1
            return STALE
        if c.worker_id not in self.planned:
            self.stats[NOT_PARTICIPATING] += 1
            return NOT_PARTICIPATING
        if self.policy == "all_or_nothing" and c.worker_id in self.departed:
            self.stats[DROPPED_DEPARTED] += 1
            return DROPPED_DEPARTED
        key = (c.worker_id, c.chunk_id)
        if key in self.accepted:
            self.stats[DUPLICATE] += 1
            return DUPLICATE
        self.accepted[key] = c
        self.stats[ACCEPTED] += 1
        return ACCEPTED

    def worker_departed(self, worker_id):
        """Shrink the round: `worker_id` is gone."""
        self.departed.add(worker_id)
        if self.round_open and self.policy == "all_or_nothing":
            self.accepted = {k: v for k, v in self.accepted.items()
                             if k[0] != worker_id}

    def _pending_contributions(self):
        """Contributions eligible for this round's commit, in acceptance order."""
        return list(self.accepted.values())

    def commit(self):
        """Declare what counts, then take exactly one optimizer step.

        Returns the CommitRecord, or None if the round is empty (aborted:
        no declaration, no step).
        """
        if not self.round_open:
            raise RuntimeError("no open round")
        self.round_open = False

        contribs = self._pending_contributions()
        gw, gb, denom = aggregate(contribs, self.dim)
        if denom == 0:
            self.aborted.append(self.round_id)
            return None

        entries = tuple((c.worker_id, c.chunk_id, c.count) for c in contribs)
        record = CommitRecord(self.round_id, entries, denom, gw, gb)

        # Declaration happens BEFORE the optimizer step.
        self.records.append(record)
        if self.on_declare is not None:
            self.on_declare(record)

        self.optimizer.step(self.model, gw, gb)
        return record
