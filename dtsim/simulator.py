"""Event-driven simulator: scripted interleavings of sends, duplicates,
departures, reconnects and commits, with an explicit in-flight network.

Events (in script order):
  BeginRound()                     open a round; planned set = currently alive workers
  Send(wid, chunk_id, copies=1)    worker computes the chunk NOW (current round,
                                   current params) and enqueues `copies` copies
                                   into the network (copies>1 models retries)
  Flush(wid=None)                  deliver queued messages FIFO (optionally only
                                   one sender's) to the scheduler
  Disconnect(wid, drop_inflight)   worker leaves; scheduler shrinks the round;
                                   in-flight copies survive unless drop_inflight
  Reconnect(wid)                   worker rejoins; eligible from the NEXT round
  Commit(flush=True)               optionally deliver everything still queued,
                                   then the scheduler declares and commits

Determinism: no threads, no clocks; the script fully determines every
interleaving, which is what makes the single-process replay exact.
"""

from dataclasses import dataclass

from .model import LinearModel
from .optimizer import MomentumSGD
from .scheduler import Scheduler
from .worker import build_workers


@dataclass
class BeginRound:
    pass


@dataclass
class Send:
    worker_id: str
    chunk_id: int
    copies: int = 1          # >1 simulates duplicate delivery (retry storms)


@dataclass
class Flush:
    worker_id: str = None    # None = deliver everyone's queued messages


@dataclass
class Disconnect:
    worker_id: str
    drop_inflight: bool = False


@dataclass
class Reconnect:
    worker_id: str


@dataclass
class Commit:
    flush: bool = True       # deliver queued messages before closing the round


class Simulator:
    def __init__(self, dataset, shard_sizes, chunk_sizes, dim,
                 policy="accept_partial", lr0=0.2, momentum=0.9, decay=0.05,
                 seed=0, on_declare=None):
        self.dataset = dataset
        self.workers = build_workers(dataset, shard_sizes, chunk_sizes)
        self.model = LinearModel(dim, seed)
        self.opt = MomentumSGD(dim, lr0, momentum, decay)
        self.scheduler = Scheduler(self.model, self.opt, policy, on_declare)
        self.alive = set(self.workers)
        self.network = []        # in-flight Contributions, FIFO
        self.delivery_log = []   # (round_id, worker_id, chunk_id, result)
        self.event_log = []      # human-readable trace of every event

    # -- helpers ----------------------------------------------------------

    def _log(self, msg):
        self.event_log.append(msg)

    def _flush(self, worker_id=None):
        remaining = []
        for c in self.network:
            if worker_id is None or c.worker_id == worker_id:
                result = self.scheduler.submit(c)
                self.delivery_log.append((c.round_id, c.worker_id, c.chunk_id, result))
            else:
                remaining.append(c)
        self.network = remaining

    # -- event dispatch ---------------------------------------------------

    def run(self, events):
        for ev in events:
            self.step(ev)
        return self

    def step(self, ev):
        if isinstance(ev, BeginRound):
            self.scheduler.begin_round(sorted(self.alive))
            self._log("round %d open; planned=%s" % (self.scheduler.round_id,
                                                     sorted(self.alive)))
        elif isinstance(ev, Send):
            w = self.workers[ev.worker_id]
            if ev.worker_id not in self.alive:
                self._log("send from dead worker %s ignored" % ev.worker_id)
            elif not self.scheduler.round_open:
                raise RuntimeError("Send outside an open round")
            else:
                c = w.compute(self.scheduler.round_id, ev.chunk_id, self.model.params())
                self.network.extend([c] * ev.copies)
                self._log("%s queued chunk %d x%d" % (ev.worker_id, ev.chunk_id, ev.copies))
        elif isinstance(ev, Flush):
            self._flush(ev.worker_id)
            self._log("flush(%s)" % (ev.worker_id or "all"))
        elif isinstance(ev, Disconnect):
            self.alive.discard(ev.worker_id)
            if self.scheduler.round_open:
                self.scheduler.worker_departed(ev.worker_id)
            if ev.drop_inflight:
                self.network = [m for m in self.network if m.worker_id != ev.worker_id]
            self._log("%s departed (drop_inflight=%s)" % (ev.worker_id, ev.drop_inflight))
        elif isinstance(ev, Reconnect):
            self.alive.add(ev.worker_id)
            self._log("%s reconnected" % ev.worker_id)
        elif isinstance(ev, Commit):
            if not self.scheduler.round_open:
                raise RuntimeError("Commit outside an open round")
            if ev.flush:
                self._flush(None)
            rec = self.scheduler.commit()
            self._log("round %d %s" % (rec.round_id if rec is not None else self.scheduler.round_id,
                                       "committed" if rec is not None else "ABORTED (no samples)"))
        else:
            raise TypeError("unknown event: %r" % (ev,))
