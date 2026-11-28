"""Single-process reference: replay the commit log with no distribution at all.

Given only the CommitRecords (the scheduler's pre-commit declarations), one
process recomputes every listed chunk's gradient sum from the raw dataset and
applies the same optimizer. Because `aggregate` and the per-chunk summation
order are shared with the scheduler, a correct distributed run matches this
replay *bitwise*; any double-counted gradient, sample weight or optimizer
step breaks equality immediately.
"""

from .model import LinearModel
from .optimizer import MomentumSGD
from .scheduler import aggregate
from .worker import build_workers


def replay(records, dataset, shard_sizes, chunk_sizes, dim,
           lr0=0.2, momentum=0.9, decay=0.05, seed=0):
    """Replay commit records single-process. Returns (model, optimizer)."""
    workers = build_workers(dataset, shard_sizes, chunk_sizes)
    model = LinearModel(dim, seed)
    opt = MomentumSGD(dim, lr0, momentum, decay)
    for rec in records:
        contribs = []
        for wid, cid, cnt in rec.entries:
            c = workers[wid].compute(rec.round_id, cid, model.params())
            if c.count != cnt:
                raise AssertionError("record lies about chunk size: %s#%d" % (wid, cid))
            contribs.append(c)
        gw, gb, denom = aggregate(contribs, dim)
        if denom != rec.denominator:
            raise AssertionError("denominator mismatch in round %d" % rec.round_id)
        opt.step(model, gw, gb)
    return model, opt


def full_batch_reference(dataset, dim, n_steps, lr0=0.2, momentum=0.9, decay=0.05, seed=0):
    """What a single process holding ALL the data would do each step.

    Sums per-sample gradients over the whole dataset in dataset order (a
    different float-summation order than the chunked distributed run, so
    compare with a tight tolerance, not bitwise).
    """
    from .model import grad_sum
    model = LinearModel(dim, seed)
    opt = MomentumSGD(dim, lr0, momentum, decay)
    for _ in range(n_steps):
        gw, gb, cnt = grad_sum(dataset, model.w, model.b)
        gw = [g / cnt for g in gw]
        gb /= cnt
        opt.step(model, gw, gb)
    return model, opt
