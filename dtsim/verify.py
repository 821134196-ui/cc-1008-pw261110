"""Independent invariant checker for commit logs.

Does not trust scheduler internals; re-derives everything from the records
plus the ground-truth worker sharding. Returns a list of problems (empty = OK).

Invariants per committed round:
  * no (worker, chunk) contribution appears twice   -> no double-counted gradients
  * every declared count equals the true chunk size -> no lying about weights
  * denominator == sum of declared counts           -> the declared denominator is real
  * per-sample weights (1/denominator each) sum to 1 -> samples neither lost nor double-weighted
Globally:
  * optimizer steps == number of committed rounds   -> no double/missing optimizer steps
  * round ids strictly increase
"""


def verify_commit_log(records, workers, optimizer_steps):
    problems = []
    prev_round = -1
    for rec in records:
        if rec.round_id <= prev_round:
            problems.append("round ids not increasing at round %d" % rec.round_id)
        prev_round = rec.round_id

        seen = set()
        total = 0
        weight_sum = 0.0
        for wid, cid, cnt in rec.entries:
            if (wid, cid) in seen:
                problems.append("round %d: contribution %s#%d counted twice"
                                % (rec.round_id, wid, cid))
            seen.add((wid, cid))
            true_size = workers[wid].chunk_size_of(cid)
            if cnt != true_size:
                problems.append("round %d: %s#%d declares count %d, true size %d"
                                % (rec.round_id, wid, cid, cnt, true_size))
            total += cnt
            weight_sum += cnt / rec.denominator
        if total != rec.denominator:
            problems.append("round %d: denominator %d != sum of counts %d"
                            % (rec.round_id, rec.denominator, total))
        if abs(weight_sum - 1.0) > 1e-9:
            problems.append("round %d: per-sample weights sum to %r, not 1"
                            % (rec.round_id, weight_sum))

    if optimizer_steps != len(records):
        problems.append("optimizer took %d steps but %d rounds committed"
                        % (optimizer_steps, len(records)))
    return problems
