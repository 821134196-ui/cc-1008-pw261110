#!/usr/bin/env python3
"""Demo: a 4-round chaos run with departures, duplicate storms and late
deliveries, printing the scheduler's pre-commit declaration for every round,
then checking the run against the single-process reference.

Run from the repo root:  python3 run_demo.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dtsim import (Simulator, BeginRound, Send, Flush, Disconnect, Reconnect,
                   Commit, replay, verify_commit_log, make_dataset)

DIM = 5
SHARDS = [7, 13, 4, 9]   # unequal shards: W0=7, W1=13, W2=4, W3=9 samples
CHUNKS = [3, 5, 2, 4]
OPT = dict(lr0=0.2, momentum=0.9, decay=0.05)
DATA = make_dataset(33, DIM, seed=7)


def declare(rec):
    what = " ".join("%s#%d(%d)" % (w, c, n) for w, c, n in rec.entries)
    print("[提交前声明] round %d" % rec.round_id)
    print("    计入的贡献 (worker#chunk(样本数)): %s" % what)
    print("    分母 = %d 个样本 (按样本数加权平均); 每个样本权重 = 1/%d"
          % (rec.denominator, rec.denominator))


def main():
    sim = Simulator(DATA, SHARDS, CHUNKS, DIM, policy="accept_partial",
                    seed=0, on_declare=declare, **OPT)
    w = sim.workers

    def send_all(copies=1):
        evs = []
        for wid, worker in w.items():
            for cid in range(worker.n_chunks()):
                evs.append(Send(wid, cid, copies=copies))
        return evs

    script = [
        # round 0: W1 发出 2/3 的梯度后掉线; 它的重试消息随后才到
        BeginRound(),
        Send("W1", 0), Send("W1", 1), Flush(),
        Send("W1", 0),                       # 重试的重复消息
        Disconnect("W1"),
        Send("W0", 0, copies=2), Send("W0", 1), Send("W0", 2),
        Send("W2", 0), Send("W2", 1),
        Send("W3", 0), Send("W3", 1), Send("W3", 2),
        Commit(),
        # round 1: W1 仍掉线; W0 只报了一个 chunk 就沉默
        BeginRound(),
        Send("W1", 0),                       # 已死进程: 忽略
        Send("W3", 0, copies=3), Send("W3", 1), Send("W3", 2),
        Send("W0", 0),
        Commit(),
        # round 2: W1 重连但错过本轮计划; W2 消息还在路上就掉线
        BeginRound(),
        Reconnect("W1"),
        Send("W1", 0), Flush(),              # 不在本轮计划内: 拒收
        Send("W2", 0, copies=2), Send("W2", 1),
        Disconnect("W2"),                    # 在途消息保留
        Send("W0", 0), Send("W0", 1), Send("W0", 2),
        Send("W3", 0), Send("W3", 1), Send("W3", 2),
        Commit(),
        # round 3: 全员恢复, 干净的一轮
        Reconnect("W2"),
        BeginRound(),
    ] + send_all() + [Commit()]

    sim.run(script)

    print("\n--- 事件日志 ---")
    for line in sim.event_log:
        print(" ", line)

    print("\n--- 投递结果统计 ---")
    for k, v in sorted(sim.scheduler.stats.items()):
        print("  %-18s %d" % (k, v))

    print("\n--- 对照单进程参考 ---")
    model_r, opt_r = replay(sim.scheduler.records, DATA, SHARDS, CHUNKS, DIM,
                            seed=0, **OPT)
    bitwise = (sim.model.w == model_r.w and sim.model.b == model_r.b)
    print("  最终参数与单进程回放位级一致:", bitwise)
    print("  优化器步数: %d (提交轮数: %d)" % (sim.opt.steps, len(sim.scheduler.records)))

    problems = verify_commit_log(sim.scheduler.records, sim.workers, sim.opt.steps)
    print("  不变量检查:", "通过 (无重复计入, 分母与样本权重均正确)" if not problems
          else "失败: %s" % problems)
    return 0 if bitwise and not problems else 1


if __name__ == "__main__":
    sys.exit(main())
