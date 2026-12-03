# P27 — Qwen3.5 GDN chunk依赖离散事件重放

日期：2026-11-18  
状态：已实现单层GDN递归子图的SA/vector list scheduler；有限SRAM容量和bank服务尚未接入。

## 1. 目标与范围

P25/P26的资源需求界把每个head/chunk的服务时间相加或取`max(SA, vector)`，没有真正沿chunk状态依赖调度。本轮建立每P核、单GDN层的事件图：32个V head、每head 16个c=64 chunk、16个共享Q/K的head pair；每个资源只有一个128×128 SA和一个假设FP32 vector pipe。

所有Q/K/V/beta/decay投影都假设已就绪。D的exp/SFU生成也暂不计时。每个head自己的chunk严格按前一chunk写回后的状态推进；不同head之间可并行排队。QKᵀ在每个K-head/chunk只计算一次，两个V head分别做decay乘法。

## 2. 单head/chunk事件依赖

```mermaid
flowchart LR
  KV[FP32 Kβ/Vβ scale] --> T[Kβ Kᵀ on SA]
  T --> TD[T decay multiply]
  TD --> SOLVE[paired RHS unit-lower solve]
  KV --> KD[decayed Kβ]
  KD --> SOLVE
  QK[shared QKᵀ on SA] --> AD[A decay multiply]
  SOLVE --> KCS[Kc S on SA]
  SP[previous recurrent state] --> KCS
  SP --> QDS[Qd S on SA]
  QD[Qd/Kd scale] --> QDS
  SOLVE --> VN[Vnew]
  KCS --> VN
  VN --> INTRA[A Vnew on SA]
  AD --> INTRA
  VN --> STATE[Kdᵀ Vnew on SA]
  QD --> STATE
  STATE --> SEP[state decay/add]
  SEP --> NEXT[next chunk state]
  INTRA --> OUT[output add]
  QDS --> OUT
```

SA wavefront时长仍按`K+M+N−2`。对一个c=64 chunk：QK和T为254 cycles；KcS、QdS、state update为318 cycles；intra输出为254 cycles。FP32 vector工作包括Kβ/Vβ scale、T/A decay乘法、decayed Kβ、Qd/Kd scale、两组RHS求解、Vnew、state epilogue和输出add。这个精度路径是敏感性假设；当前架构没有确认SA可执行这些FP32 GEMM。

## 3. 离散事件结果

采用每行2周期依赖延迟；ready队列策略比较按DAG剩余关键路径优先与FIFO。结果只覆盖单层递归子图，随后用24层替换P24时间里的六项GDN主GEMM部分。

| FP32 vector lanes/cycle | FIFO调度：每层makespan | 资源需求下界 | SA忙碌率 | Vector忙碌率 | P24部分路径替换后 |
|---:|---:|---:|---:|---:|---:|
| 128 | 2,457,338 cycles | 2,456,576 | 33.1% | 100.0% | 1.048703 s |
| 256 | 1,262,202 cycles | 1,260,544 | 64.5% | 99.9% | 0.991336 s |
| 512 | 814,456 cycles | 813,568 | 99.9% | 82.4% | 0.969844 s |

FIFO调度接近资源需求界，调度空洞分别是762、1,658和888 cycles/layer。假设256 FP32 lanes时，完整递归子图比P25只算solver和A decay的模型更慢，主要增加来自Kβ/Vβ、Qd/Kd、Vnew、state epilogue和输出add这些vector服务。512 lanes时SA成为限制；共享QK使部分路径估计比P24基线降低约3.08 ms。

关键路径优先的简单list scheduler反而得到2,649,216/1,457,568/859,760 cycles/layer，慢于FIFO。原因是它可能让长期就绪的vector solve占用队列，而SA端未及时完成能推进状态链的KcS/state事件。这说明单纯静态关键路径优先级不是合适的硬件调度规则，后续应采用受buffer和数据ready约束的事件队列。

## 4. 结果解释

- 128 lanes情景中vector服务约束主要makespan；256 lanes下vector仍接近满载；512 lanes时SA工作量成为瓶颈。
- 对256 lanes，模型给出的0.991336 s是P24部分路径中的递归子图替换结果，不是最终TTFT。它仍假设输入预投影就绪，遗漏SFU exp、归一化/Z门控、SRAM/NoC/DRAM延迟和热约束。
- 当前调度器的操作队列和buffer容量无限。若SA持续生成QKᵀ而vector忙于求解，未消费的raw QK tile可能排队；因此FIFO结果还没有证明529 KiB head-pair scratch和4 MiB SRAM能同时承载该调度。
- 事件图把pairwise decay乘法和其它vector指令放入单vector管线；具体是否可用SFU独立并行需按最终微架构调整。

## 5. 可复算工件

- Runner：`model_validation/runners/tvsim2_qwen35/run_qwen35_gdn_recurrence_event_schedule.py`
- JSON：`model_validation/evidence/tvsim2_qwen35/qwen35_gdn_recurrence_event_schedule/qwen35_gdn_recurrence_event_schedule_v1.json`
- 运行命令：`python -m model_validation.runners.tvsim2_qwen35.run_qwen35_gdn_recurrence_event_schedule`

本轮运行该模型runner生成JSON；未运行测试套件。调度器操作和首批dispatch记录在JSON中，可用于复核队列行为。

## 6. 下一项实验

把无限队列改成有限资源：每个SA结果矩阵与solver RHS占用具体bank token；raw QK最多保留一个K-head/chunk tile；state pool按head分bank；scratch按P26的6/9-bank候选配置。若SA遇到满buffer则阻塞，之后记录每次backpressure的原因和持续时间。该实验能直接回答：4 MiB下单head顺序映射与head-pair预取哪个能保持高SA供数、可达到怎样的TTFT区间。
