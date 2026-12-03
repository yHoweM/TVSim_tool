# P32 — Qwen3.5 GDN共享QK/state bank端口反压

日期：2026-11-19  
状态：第一级共享bank端口模型已完成；off/1RW/1R1W扫描和20项测试通过。所有结果以cycles为主。

> **P33更新：**control最后使用已修正为solve与Qd/Kd scale都完成，本文off/shared峰值与cycles不变。job私有地址和读写端口已接入；全端口下五-bank/job以704 KiB预算复现六-bank cycles，详见[P33](p33_Qwen35_GDN_job私有bank地址与全端口_20261123.md)。

## 1. 本轮回答的问题

P31证明`last_use + QdS不门控 + 双job + 2 QK`能以832 KiB独立bank容量装入SP=4 MiB的剩余scratch预算，但当时只计算容量，没有计算共享bank端口服务。本轮在**不改变DAG、容量策略和FIFO规则**的前提下，回答：

1. 共享QK bank和每head state bank的1024 bit/cycle端口会改变多少cycles？
2. 1RW与1R1W的差别有多大？
3. P31的321 KiB/job、674 KiB逻辑scratch和832 KiB独立bank容量是否仍成立？

结论是：**容量账完全不变，但P31 cycles不能直接沿用；端口服务对高vector-lane配置尤其重要。**

## 2. 固定调度与端口模型

固定P31最优策略：

```text
Q/K/V按最后使用释放
QdS不等待solve
2个独立job＋2个raw-QK tile
job scratch = 321 KiB
每核每bank端口 = 1024 bit/cycle = 128 B/cycle
oldest-ready FIFO
```

端口映射和服务时间：

| 操作 | 映射bank | 计入端口的流量 | 1RW服务 | 1R1W服务 |
|---|---|---:|---:|---:|
| QK生成 | 一个共享QK bank | 16 KiB写 | 128 cycles | 128 cycles |
| A-decay | 同一个共享QK bank | 16 KiB读 | 128 cycles | 128 cycles |
| KcS/QdS | 对应V head的独立64 KiB state bank | 64 KiB state读 | 512 cycles | 512 cycles |
| state epilogue | 对应V head的state bank | 64 KiB读＋64 KiB写 | 1,024 cycles | 512 cycles |

发射条件同时要求：DAG依赖完成、计算资源空闲、job/QK credit可用、所需bank空闲。操作服务时间为：

```text
service = max(原计算cycles, bank服务cycles)
bank_busy_until = issue_cycle + service
```

这是保守宏模型：操作在整个service期间占用所映射bank。SA/vector busy也包含延长后的service。它不是逐beat SRAM时序，也没有把job内部scratch端口伪装成已建模。

### 本轮明确不建模的端口

- job私有工作区内的中间张量读写；
- Q/K/V输入、Yg、权重、projection及其他固定池端口；
- A-decay输出、KcS/QdS输出等写入job私有工作区的流量；
- DRAM、NoC、FIFO和跨bank布线冲突。

因此，1R1W结果也不是完整SRAM时序上界或下界，而是**只加入指定共享bank后的第一级敏感性结果**。

## 3. 容量不变性

三种端口模型在所有lane和job/QK配置下具有相同容量结果。双job＋2 QK保持：

```text
单job live peak = 321 KiB
逻辑scratch = 2×321＋2×16 = 674 KiB
独立bank = 2×384＋64 = 832 KiB
SP=4 MiB固定非scratch池 = 3,264 KiB
剩余scratch预算 = 4,096−3,264 = 832 KiB
```

端口服务只改变事件时间，不改变tensor首末使用语义，因此不改变live-range峰值。pairwise-decay的16 KiB/job生命周期已同时补齐：它在T-decay和A-decay都完成后释放，不与求解峰值重叠，所以P31的321/289 KiB峰值结论不变。

## 4. 双job＋2 QK的实测cycles

| FP32 lanes/cycle | 端口模型 | 单层GDN makespan cycles | 相对off | P24部分路径cycles |
|---:|---|---:|---:|---:|
| 128 | off | 2,747,394 | — | 531,312,610 |
| 128 | 1RW | 3,046,782 | +10.897% | 538,497,922 |
| 128 | 1R1W | 2,784,698 | +1.358% | 532,207,906 |
| 256 | off | 1,545,018 | — | 502,455,586 |
| 256 | 1RW | 2,054,340 | +32.965% | 514,679,314 |
| 256 | 1R1W | 1,792,098 | +15.992% | 508,385,506 |
| 512 | off | 1,032,986 | — | 490,166,818 |
| 512 | 1RW | 1,533,894 | +48.491% | 502,188,610 |
| 512 | 1R1W | 1,271,890 | +23.128% | 495,900,514 |

`off`的9个配置已逐项对照P31 v3，makespan、P24部分路径、SA/vector busy和容量字段全部一致。P31只应继续作为容量与无端口基线；加入本轮端口假设后，应使用v4对应行。

高lane配置并没有消除端口成本，反而使端口延长占原makespan的比例更大：512 lanes下，1RW和1R1W分别增加48.491%和23.128%。因此不能只用vector资源需求下界选择lane数量。

## 5. 周期增加来自哪里

### 5.1 SA服务

QK原服务254 cycles，大于128-cycle bank服务，因此不延长。KcS/QdS原服务318 cycles，但64 KiB state读需要512 cycles：

```text
每层KcS/QdS操作数 = 32 heads × 16 chunks × 2 = 1,024
SA busy增加 = 1,024 × (512−318) = 198,656 cycles
SA busy：813,568 → 1,012,224 cycles/layer
```

该恒等式在1RW和1R1W的所有lane配置下均成立。

### 5.2 Vector服务

| FP32 lanes/cycle | off vector busy | 1R1W vector busy | 1RW vector busy |
|---:|---:|---:|---:|
| 128 | 2,456,576 | 2,702,336 | 2,964,480 |
| 256 | 1,260,544 | 1,547,264 | 1,809,408 |
| 512 | 670,720 | 977,920 | 1,240,064 |

A-decay从`ceil(4096/lanes)`延长到至少128 cycles；state epilogue从`ceil(16384/lanes)`延长到512或1,024 cycles。1RW相对1R1W的vector busy都恰好多：

```text
512个state epilogue × 512 cycles = 262,144 cycles/layer
```

双job总makespan的1RW−1R1W差值分别为262,084、262,242和262,004 cycles，接近上述服务差；微小差异来自事件重排。

## 6. Port stall与服务延长的区别

在全部有限job/QK配置中：

```text
SA QK-port stall = 0
vector QK-port stall = 0
SA state-port stall = 0
vector state-port stall = 0
```

这不表示端口没有代价。本轮有限双job的周期增加主要来自**操作service被拉长及其后续依赖推迟**，而不是资源完全空闲等待bank。

作为端口冲突机制的定向检查，无限job/QK、512 lanes情景出现：

```text
vector QK-port backpressure = 24,064 cycles/layer（1RW和1R1W均为该值）
```

无限容量不是4 MiB候选，只用于验证共享QK冲突计数。state stall为0与当前映射一致：state bank按V head独立，chunk间有状态依赖，KcS/QdS又共享单SA；但仍需支付上述64 KiB读和state epilogue服务时间。

## 7. 双job是否仍值得

在两种端口模型下，双job＋2 QK相对单job＋1 QK仍减少makespan：

| FP32 lanes/cycle | 1RW双job节省 | 1R1W双job节省 |
|---:|---:|---:|
| 128 | 439,998 cycles（12.619%） | 439,938 cycles（13.643%） |
| 256 | 309,242 cycles（13.084%） | 309,340 cycles（14.720%） |
| 512 | 293,144 cycles（16.045%） | 293,004 cycles（18.724%） |

所以P31的双job容量策略在加入第一级端口后仍成立，且仍是当前4 MiB内的较优候选；但具体收益必须用v4 cycles，而不是P31的无端口cycles。

## 8. 结论边界

- 当前只证明指定共享QK/state bank下的容量—周期关系，尚未证明完整物理地址映射。
- job私有scratch和其他SRAM池仍未建模；实际完整端口模型可能进一步改变调度。
- 当前结果不包括projection、SFU、DRAM/NoC、norm/Z门控、output projection、FFN和热约束。
- FP32 SA实现、混合精度数值正确性和实际kernel路径仍未验证。
- P24部分路径只是替换六项GDN主GEMM后的阶段性指标，不是最终TTFT。

## 9. 可复算工件与验证

- Runner：`model_validation/runners/tvsim2_qwen35/run_qwen35_gdn_intermediate_backpressure.py`
- P32结果：`model_validation/evidence/tvsim2_qwen35/qwen35_gdn_intermediate_backpressure/qwen35_gdn_intermediate_backpressure_v4.json`
- P31历史结果保留：`qwen35_gdn_intermediate_backpressure_v3.json`
- 测试：`simulator_tests/tvsim2_qwen35/unit/test_qwen35_gdn_intermediate_backpressure.py`

```bash
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_gdn_intermediate_backpressure
python -m pytest simulator_tests/tvsim2_qwen35/unit/test_qwen35_gdn_intermediate_backpressure.py simulator_tests/tvsim2_qwen35/unit/test_qwen35_prefill_sram_dse.py -q
```

验证结果：**20项测试全部通过**。新增测试覆盖1RW/1R1W全部lane的makespan、容量不变性、SA busy、有限配置stall、无限容量QK端口冲突和非法端口参数。

## 10. 下一步

为两个job工作区建立具体bank/地址映射，把Q/K/V、solver staging、Vnew、QdS等私有读写加入端口服务；随后再接state/Yg固定池、DRAM/NoC和projection。只有这些共享与私有端口都进入同一事件时间线后，才适合重新讨论完整GDN层cycles和最终TTFT。
