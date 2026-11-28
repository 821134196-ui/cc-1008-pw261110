# dtsim — 不用 GPU 的分布式训练模拟器

纯 Python 标准库实现（无 numpy / 无 GPU / 无线程），用确定性事件脚本模拟多进程
分布式训练，并与单进程参考结果对照，验证**梯度、优化器步数、样本权重**都没有被
重复计入。

## 语义约定

- **样本数可以不等**：数据集被切成不等大的 shard（如 7/13/4/9），每个 worker
  进程持有一个 shard，再按 chunk 流式上报。
- **上报的是梯度求和 + 样本数，不是均值**：worker 对每个 chunk 计算
  `Σ per-sample grad` 和 `count`，分母的选择权只在调度端。
- **进程可以在发出部分梯度后离开**：调度端按策略缩小本轮参与范围——
  - `accept_partial`：已收到（含在途）的 chunk 计入本轮；
  - `all_or_nothing`：掉线 worker 整体剔除，已收到的也丢弃。
- **提交前必须说清**：每轮 commit 先生成 `CommitRecord`——逐一列出计入的
  `(worker, chunk, count)`、**分母 = 计入样本总数**（按样本数加权平均）、
  实际应用的平均梯度——然后才允许优化器走一步。一轮至多一步；空轮 abort，
  不走步。
- **幂等去重**：以 `(round, worker, chunk)` 为键。重试、重复投递只确认不重复
  计入；轮次关闭后到达的消息一律按 stale 拒收；不在本轮计划内的 worker
  （如刚重连）拒收。

## 对照验证（两层）

1. **单进程回放**（`dtsim/reference.py`）：只读 commit 日志，由单进程从原始
   数据集重算每个声明的 chunk 梯度并重放优化器。聚合与求和顺序和调度端共用
   同一份代码，所以正确的分布式运行与回放**位级一致**；任何重复计入都会立刻
   破坏相等性。优化器用带动量 SGD + 随步数衰减的学习率，步数本身也在对照
   范围内（多走一步轨迹就分叉）。
2. **独立不变量检查**（`dtsim/verify.py`）：不信调度端内部状态，只根据
   commit 日志和真实分片重新推导——同一 `(worker, chunk)` 不得出现两次；
   声明的 count 必须等于真实 chunk 大小；分母必须等于 count 之和；每轮样本
   权重（每个样本 1/分母）之和必须为 1；优化器步数必须等于提交轮数。

负面测试证明检查器有牙：无去重的调度器、按 worker 等权平均的朴素聚合，
都会被上述对照抓出来。

## 运行

```bash
python3 -m unittest discover -s tests -v   # 14 个测试
python3 run_demo.py                        # 4 轮故障混沌演示，打印每轮提交前声明
```

## 文件结构

```
dtsim/
  model.py       线性回归 + MSE，per-sample 梯度求和；确定性合成数据
  optimizer.py   带动量 SGD，lr 随步数衰减（步数敏感）
  worker.py      worker 进程：不等 shard、chunk 切分、梯度求和上报
  scheduler.py   调度端：去重、缩圈、提交前声明、每轮至多一步
  simulator.py   事件驱动引擎：Send/Flush/Disconnect/Reconnect/Commit 脚本
  reference.py   单进程回放 + 全批量参考
  verify.py      独立不变量检查器
tests/test_dtsim.py
run_demo.py
```

## 说明

- 用事件脚本而非真实多进程：脚本完全决定消息交错顺序，故障场景（掉线、
  重复、迟到）可精确复现，回放才能位级对照。调度端与 worker 的接口
  （`submit`/`Contribution`）与真实 RPC 形态一致，换成真进程不需要改语义。
- 覆盖的故障序列：中途掉线（部分梯度已发出）、重复上报（重试风暴）、
  提交后迟到的在途消息、重连后抢跑本轮、空轮 abort、两种缩圈策略。
