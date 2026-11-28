"""End-to-end checks: fault scripts vs. a single-process reference.

Covers the three things that must never be double-counted:
  * gradients        (bitwise replay of the commit log must match)
  * optimizer steps  (steps == committed rounds; lr schedule makes a doubled
                      step visible in the parameters)
  * sample weights   (verify_commit_log: unique contributions, declared
                      denominator == sum of counts, weights sum to 1 per round)
Plus negative controls proving the harness itself has teeth.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dtsim import (Simulator, BeginRound, Send, Flush, Disconnect, Reconnect,
                   Commit, replay, full_batch_reference, verify_commit_log,
                   make_dataset)
from dtsim.scheduler import (Scheduler, CommitRecord, aggregate, ACCEPTED,
                             DUPLICATE, STALE, NOT_PARTICIPATING, DROPPED_DEPARTED)

DIM = 5
N = 33
SHARDS = [7, 13, 4, 9]   # unequal shards on purpose
CHUNKS = [3, 5, 2, 4]    # W0: 3/3/1, W1: 5/5/3, W2: 2/2, W3: 4/4/1
OPT = dict(lr0=0.2, momentum=0.9, decay=0.05)
DATA = make_dataset(N, DIM, seed=7)


def make_sim(policy="accept_partial"):
    return Simulator(DATA, SHARDS, CHUNKS, DIM, policy=policy, seed=0, **OPT)


def send_all(sim, copies=1):
    evs = []
    for wid, w in sim.workers.items():
        for cid in range(w.n_chunks()):
            evs.append(Send(wid, cid, copies=copies))
    return evs


def clean_script(sim, rounds=3):
    evs = []
    for _ in range(rounds):
        evs.append(BeginRound())
        evs.extend(send_all(sim))
        evs.append(Commit())
    return evs


def replay_of(sim):
    return replay(sim.scheduler.records, sim.dataset, SHARDS, CHUNKS, DIM,
                  seed=0, **OPT)


class Base(unittest.TestCase):
    def assertParamsEqual(self, m1, m2):
        self.assertEqual(m1.w, m2.w)
        self.assertEqual(m1.b, m2.b)

    def assertParamsClose(self, m1, m2, tol=1e-9):
        for a, b in zip(m1.w, m2.w):
            self.assertAlmostEqual(a, b, delta=tol)
        self.assertAlmostEqual(m1.b, m2.b, delta=tol)

    def assertParamsDiffer(self, m1, m2, tol=1e-6):
        diff = max(abs(a - b) for a, b in zip(m1.w, m2.w))
        diff = max(diff, abs(m1.b - m2.b))
        self.assertGreater(diff, tol)

    def assertClean(self, sim, n_commits):
        """The full invariant bundle every healthy run must satisfy."""
        model_r, opt_r = replay_of(sim)
        self.assertParamsEqual(sim.model, model_r)          # bitwise
        self.assertEqual(sim.opt.steps, opt_r.steps)
        self.assertEqual(sim.opt.steps, n_commits)          # no double/missing steps
        self.assertEqual(len(sim.scheduler.records), n_commits)
        problems = verify_commit_log(sim.scheduler.records, sim.workers, sim.opt.steps)
        self.assertEqual(problems, [])


class TestFullParticipation(Base):
    def test_matches_single_process_full_batch(self):
        sim = make_sim()
        sim.run(clean_script(sim, rounds=3))
        ref, ref_opt = full_batch_reference(DATA, DIM, 3, seed=0, **OPT)
        # Chunked distributed summation order differs from one big sum, so
        # compare tightly but not bitwise.
        self.assertParamsClose(sim.model, ref)
        self.assertEqual(sim.opt.steps, 3)
        self.assertEqual(ref_opt.steps, 3)
        self.assertClean(sim, 3)

    def test_replay_is_bitwise_identical(self):
        sim = make_sim()
        sim.run(clean_script(sim, rounds=3))
        model_r, _ = replay_of(sim)
        self.assertParamsEqual(sim.model, model_r)

    def test_denominator_declared_before_step(self):
        declares = []
        sim = make_sim()
        sim.scheduler.on_declare = lambda rec: declares.append((rec.round_id, sim.opt.steps))
        sim.run(clean_script(sim, rounds=3))
        # At declaration time of round i the optimizer had done exactly i steps:
        # the step for round i happens strictly after its declaration.
        self.assertEqual(declares, [(0, 0), (1, 1), (2, 2)])


class TestDepartureShrinksRound(Base):
    SCRIPT_R0 = [
        BeginRound(),
        Send("W1", 0), Send("W1", 1), Flush(),   # W1 delivers 2 of its 3 chunks
        Disconnect("W1"),                        # then leaves mid-round
        Send("W0", 0), Send("W0", 1), Send("W0", 2),
        Send("W2", 0), Send("W2", 1),
        Send("W3", 0), Send("W3", 1), Send("W3", 2),
        Commit(),
    ]

    def _round1(self, sim):
        # W1 still down: planned set shrinks to the alive workers.
        evs = [BeginRound()]
        for wid in ("W0", "W2", "W3"):
            for cid in range(sim.workers[wid].n_chunks()):
                evs.append(Send(wid, cid))
        evs.append(Commit())
        return evs

    def test_accept_partial_counts_received_chunks(self):
        sim = make_sim(policy="accept_partial")
        sim.run(self.SCRIPT_R0 + self._round1(sim))
        rec0 = sim.scheduler.records[0]
        w1_entries = [e for e in rec0.entries if e[0] == "W1"]
        self.assertEqual(w1_entries, [("W1", 0, 5), ("W1", 1, 5)])  # chunk 2 excluded
        self.assertEqual(rec0.denominator, 33 - 3)                  # 30 samples
        self.assertEqual(sim.scheduler.records[1].denominator, 20)  # W1 absent
        self.assertClean(sim, 2)

    def test_all_or_nothing_drops_departed_worker(self):
        sim = make_sim(policy="all_or_nothing")
        sim.run(self.SCRIPT_R0 + self._round1(sim))
        rec0 = sim.scheduler.records[0]
        self.assertEqual([e for e in rec0.entries if e[0] == "W1"], [])
        self.assertEqual(rec0.denominator, 33 - 13)                 # 20 samples
        self.assertClean(sim, 2)


class TestDuplicates(Base):
    def test_duplicate_reports_never_double_counted(self):
        clean = make_sim()
        clean.run(clean_script(clean, rounds=3))

        noisy = make_sim()
        evs = []
        for _ in range(3):
            evs.append(BeginRound())
            evs.extend(send_all(noisy, copies=3))   # every chunk delivered 3x
            evs.append(Flush())                     # extra flushes interleaved
            evs.append(Commit())
            evs.append(Flush())                     # post-commit flush: nothing left
        noisy.run(evs)

        self.assertParamsEqual(noisy.model, clean.model)   # bitwise
        self.assertEqual(noisy.scheduler.stats[ACCEPTED], 33)       # 11 chunks x 3 rounds
        self.assertEqual(noisy.scheduler.stats[DUPLICATE], 66)      # 2 extra copies each
        self.assertClean(noisy, 3)


class TestLateAndStale(Base):
    def test_late_delivery_after_commit_is_rejected(self):
        sim = make_sim()
        sim.run([
            BeginRound(),
            Send("W0", 0), Send("W0", 1), Send("W0", 2), Flush(),
            Send("W1", 0), Send("W2", 0), Send("W3", 0),  # still in flight
            Commit(flush=False),                          # only W0 counts
            Flush(),                                      # too late now
        ])
        rec = sim.scheduler.records[0]
        self.assertEqual(rec.denominator, 7)              # W0's 7 samples only
        late = [r for r in sim.delivery_log if r[3] == STALE]
        self.assertEqual(len(late), 3)
        self.assertClean(sim, 1)

    def test_send_from_dead_worker_ignored(self):
        sim = make_sim()
        sim.run([Disconnect("W0"), BeginRound(), Send("W0", 0),
                 Send("W2", 0), Send("W2", 1), Commit()])
        rec = sim.scheduler.records[0]
        self.assertEqual([e for e in rec.entries if e[0] == "W0"], [])
        self.assertEqual(rec.denominator, 4)
        self.assertTrue(any("dead worker" in m for m in sim.event_log))
        self.assertClean(sim, 1)

    def test_empty_round_aborts_without_optimizer_step(self):
        for policy in ("accept_partial", "all_or_nothing"):
            sim = make_sim(policy=policy)
            sim.run([BeginRound(), Commit()])             # nobody sent anything
            self.assertEqual(sim.scheduler.records, [])
            self.assertEqual(sim.scheduler.aborted, [0])
            self.assertEqual(sim.opt.steps, 0)            # no step on an empty round

    def test_round_aborts_when_only_sender_departs_all_or_nothing(self):
        sim = make_sim(policy="all_or_nothing")
        sim.run([BeginRound(), Send("W0", 0), Flush(), Disconnect("W0"), Commit()])
        self.assertEqual(sim.scheduler.records, [])
        self.assertEqual(sim.opt.steps, 0)


class TestChaosMultiRound(Base):
    """Disconnections + duplicate storms + late joins + in-flight departures,
    over 4 rounds, under both shrink policies."""

    @staticmethod
    def script(sim):
        evs = [
            # round 0: W1 departs mid-round after 2 of 3 chunks; a retry of
            # W1#0 arrives after the departure and must be deduped.
            BeginRound(),
            Send("W1", 0), Send("W1", 1), Flush(),
            Send("W1", 0),
            Disconnect("W1"),
            Send("W0", 0, copies=2), Send("W0", 1), Send("W0", 2),
            Send("W2", 0), Send("W2", 1),
            Send("W3", 0), Send("W3", 1), Send("W3", 2),
            Commit(),
            # round 1: W1 still down; W0 sends one chunk then goes silent.
            BeginRound(),
            Send("W1", 0),                                # dead: ignored
            Send("W3", 0, copies=3), Send("W3", 1), Send("W3", 2),
            Send("W0", 0),
            Commit(),
            # round 2: W1 rejoins too late for the planned set; W2 departs
            # with all its messages still in flight.
            BeginRound(),
            Reconnect("W1"),
            Send("W1", 0), Flush(),                       # not planned: refused
            Send("W2", 0, copies=2), Send("W2", 1),
            Disconnect("W2"),                             # in-flight copies survive
            Send("W0", 0), Send("W0", 1), Send("W0", 2),
            Send("W3", 0), Send("W3", 1), Send("W3", 2),
            Commit(),
            # round 3: everyone back; clean full round.
            Reconnect("W2"),
            BeginRound(),
        ]
        evs.extend(send_all(sim))
        evs.append(Commit())
        return evs

    def test_chaos_accept_partial(self):
        sim = make_sim(policy="accept_partial")
        sim.run(self.script(sim))
        denoms = [r.denominator for r in sim.scheduler.records]
        self.assertEqual(denoms, [30, 12, 20, 33])
        # W1#0 retry (r0), W0#0 extra copy (r0), W3#0 two extra copies (r1),
        # W2#0 extra copy (r2): 5 duplicate deliveries, none counted twice.
        self.assertEqual(sim.scheduler.stats[DUPLICATE], 5)
        self.assertGreaterEqual(sim.scheduler.stats[NOT_PARTICIPATING], 1)
        self.assertClean(sim, 4)

    def test_chaos_all_or_nothing(self):
        sim = make_sim(policy="all_or_nothing")
        sim.run(self.script(sim))
        denoms = [r.denominator for r in sim.scheduler.records]
        self.assertEqual(denoms, [20, 12, 16, 33])
        self.assertGreaterEqual(sim.scheduler.stats[DROPPED_DEPARTED], 3)  # W2's in-flight copies
        self.assertClean(sim, 4)


class TestNegativeControls(Base):
    """The harness itself must catch the classic bugs."""

    def test_no_dedup_scheduler_is_caught(self):
        class NoDedupScheduler(Scheduler):
            def begin_round(self, ids):
                super().begin_round(ids)
                self._buggy = []

            def submit(self, c):
                if not self.round_open or c.round_id != self.round_id:
                    self.stats[STALE] += 1
                    return STALE
                self._buggy.append(c)          # BUG: never deduplicates
                self.stats[ACCEPTED] += 1
                return ACCEPTED

            def _pending_contributions(self):
                return list(self._buggy)

        clean = make_sim()
        clean.run(clean_script(clean, rounds=2))

        buggy = make_sim()
        buggy.scheduler = NoDedupScheduler(buggy.model, buggy.opt)
        # Non-uniform retries: W0/W1 chunks delivered twice, W2/W3 once.
        # (Uniform duplication would cancel out in the mean gradient yet STILL
        # be flagged by verify_commit_log; non-uniform also corrupts it.)
        evs = []
        for _ in range(2):
            evs.append(BeginRound())
            for wid in ("W0", "W1"):
                for cid in range(buggy.workers[wid].n_chunks()):
                    evs.append(Send(wid, cid, copies=2))
            for wid in ("W2", "W3"):
                for cid in range(buggy.workers[wid].n_chunks()):
                    evs.append(Send(wid, cid))
            evs.append(Commit())
        buggy.run(evs)

        # 1) gradients/weights were double-counted: params diverge from clean run
        self.assertParamsDiffer(buggy.model, clean.model)
        # 2) the independent checker names the duplicates in the declaration
        problems = verify_commit_log(buggy.scheduler.records, buggy.workers, buggy.opt.steps)
        self.assertTrue(any("counted twice" in p for p in problems), problems)

    def test_unweighted_worker_average_is_caught(self):
        """Averaging worker-means with equal weight per worker is wrong when
        shards are unequal; the declared denominator must be sample-weighted."""

        class UnweightedScheduler(Scheduler):
            def commit(self):
                if not self.round_open:
                    raise RuntimeError("no open round")
                self.round_open = False
                by_worker = {}
                for c in self.accepted.values():
                    by_worker.setdefault(c.worker_id, []).append(c)
                if not by_worker:
                    self.aborted.append(self.round_id)
                    return None
                gw = [0.0] * self.dim
                gb = 0.0
                for cs in by_worker.values():
                    wgw, wgb, _ = aggregate(cs, self.dim)   # mean within worker
                    for j in range(self.dim):
                        gw[j] += wgw[j]
                    gb += wgb
                gw = [g / len(by_worker) for g in gw]       # BUG: equal worker weight
                gb /= len(by_worker)
                contribs = list(self.accepted.values())
                entries = tuple((c.worker_id, c.chunk_id, c.count) for c in contribs)
                denom = sum(c.count for c in contribs)
                rec = CommitRecord(self.round_id, entries, denom, gw, gb)
                self.records.append(rec)
                self.optimizer.step(self.model, gw, gb)
                return rec

        sim = make_sim()
        sim.scheduler = UnweightedScheduler(sim.model, sim.opt)
        sim.run(clean_script(sim, rounds=3))

        ref, _ = full_batch_reference(DATA, DIM, 3, seed=0, **OPT)
        self.assertParamsDiffer(sim.model, ref)   # unequal shards expose the bug


if __name__ == "__main__":
    unittest.main()
