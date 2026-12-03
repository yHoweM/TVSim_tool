# P29 — Qwen3.5 GDN静态job工作区、raw-QK credit与4 MiB反压

日期：2026-11-19  
状态：完成单P核/单GDN层的静态job-slot＋QK-credit离散事件重放；物理bank端口和完整scratch live range仍未闭合。

> **P30审计提示（2026-11-19）：**逐事件live-range审计发现337 KiB/job不足，实际保守峰值为417 KiB/job。本文的“双job在4 MiB内容量闭合”结论因此被取代；417 KiB下双job独立bank需960 KiB，超过832 KiB预算。本文周期仍可作为调度敏感性记录，但双job周期不再对应4 MiB可行点。见[P30](p30_Qwen35_GDN_417KiB生命周期与4MiB复核_20261119.md)。

## 1. 本轮目标

P28只限制raw QKᵀ，其他中间矩阵仍可无限积压。本轮为每个V-head/chunk引入P25的337 KiB静态工作区，并保留raw QKᵀ独立credit，检验4 MiB P核SRAM下能够容纳多少并发job，以及有限工作区对递归子图makespan的影响。

固定条件：

```text
一个P核、一个GDN层、1024 tokens
16个c=64 chunk、16个K head、32个V head
一个128×128 SA proxy、一个FP32 vector资源
FP32 lanes = 128/256/512；solver行依赖延迟=2 cycles
Q/K/V、beta/decay投影仍在cycle 0就绪
```

## 2. 为什么采用静态job slot

若只给每个tensor的输出分配credit，却不定义原地覆盖或job admission，纯FIFO会先启动大量上游scale操作并占满buffer，使后续操作因无输出空间而死锁。本轮不假设未经验证的原地覆盖，而采用更保守的静态工作区：

```text
一个job = 一个V head / 一个c=64 chunk
每个已接纳job预留337 KiB，来自P25单head/chunk FP32 live-set候选
job从首个非QK操作发射开始占用工作区
state_epilogue和output_add都结束后释放工作区

raw QK tile = 64×64 FP32 = 16 KiB
QK在SA发射时占用credit，两个配对A-decay都结束后释放
```

调度规则是确定性的“oldest-ready FIFO，跳过当前没有job/QK credit的操作”。静态slot覆盖T、paired-RHS、Vnew等job内部临时量，不再逐项追加容量。该规则避免无界中间结果，也不依赖尚未建模的原地覆盖。

## 3. 4 MiB容量账

沿用P28固定非scratch池3,264 KiB，因此SP=4 MiB留给job/QK scratch的逻辑预算为：

```text
4096 - 3264 = 832 KiB/core
```

扫描配置的逻辑容量与独立64 KiB bank取整如下。每个337 KiB job独立占6个bank＝384 KiB；QK tile共同打包。

| 配置 | 逻辑scratch容量 | 独立job/QK bank容量 | 占832 KiB预算后的余量 |
|---|---:|---:|---:|
| 1 job＋1 QK | 353 KiB | 448 KiB | 384 KiB |
| 1 job＋2 QK | 369 KiB | 448 KiB | 384 KiB |
| 2 job＋1 QK | 690 KiB | 832 KiB | **0 KiB** |
| 2 job＋2 QK | 706 KiB | 832 KiB | **0 KiB** |
| 2 job＋4 QK | 738 KiB | 832 KiB | **0 KiB** |

因此，**两个独立337 KiB job加最多4个QK tile可以在容量和该独立bank划分下装入4 MiB，但没有剩余bank给额外FIFO或新的未入账结构。** 若允许跨pool共存放，2 job＋2 QK的706 KiB需要12个64 KiB bank＝768 KiB，相对独立分配可省64 KiB；共存放仍需地址和端口证明。

这没有使用P26的529 KiB pair共享工作区；当前结果是“两份独立单head工作区”的保守方案，不能当作pair共享优化后的最低容量。

## 4. 离散事件结果

下表统一以cycles为第一口径。partial path仍以24层事件makespan替换P24的六项GDN主GEMM部分，不是最终TTFT；500 MHz下可另行换算为秒，但不作为主表口径。

| FP32 lanes | job/QK配置 | 层makespan cycles | scratch峰值 | P24部分路径cycles |
|---:|---|---:|---:|---:|
| 128 | 1/1 | 2,894,974 | 353 KiB | 534,854,530 |
| 128 | 2/1 | 2,748,002 | 690 KiB | 531,327,202 |
| 128 | 2/2 | 2,747,394 | 706 KiB | 531,312,610 |
| 256 | 1/1 | 1,772,734 | 353 KiB | 507,920,770 |
| 256 | 2/1 | 1,544,510 | 690 KiB | 502,443,394 |
| 256 | 2/2 | 1,545,018 | 706 KiB | 502,455,586 |
| 512 | 1/1 | 1,219,806 | 353 KiB | 494,650,498 |
| 512 | 2/1 | 1,032,478 | 690 KiB | 490,154,626 |
| 512 | 2/2 | 1,032,986 | 706 KiB | 490,166,818 |

无限job/QK的P27 FIFO参照分别为：

```text
128 lanes：2,457,338 cycles/layer，partial 524,351,266 cycles
256 lanes：1,262,202 cycles/layer，partial 495,668,002 cycles
512 lanes：  814,456 cycles/layer，partial 484,922,098 cycles
```

以2 job＋2 QK为例：

- 第二个job相对单job将层makespan降低约5.10%/12.81%/15.31%（128/256/512 lanes）；
- 相对无限缓冲，双job层makespan仍增加约11.81%/22.43%/26.89%；
- 增加QK深度的收益很小且非严格单调。256/512 lanes下2 QK比1 QK略慢，是事件次序变化，不应解释为小buffer提高硬件性能。

无限缓冲情景的静态job容量峰值达到65,306/126,163/172,576 KiB，说明“只限制raw QK而其他中间量无限”的模型与4 MiB容量并不等价。本轮有限job结果更接近给定容量约束，但337 KiB静态预留和整job生命周期仍偏保守。

## 5. 当前可以得出的结论

1. 4 MiB在当前固定池和独立64 KiB bank划分下，最多恰好容纳两个保守job工作区及少量QK tile；没有额外FIFO余量。
2. 双job相对单job确有重叠收益，但不能达到无限缓冲makespan，说明buffer admission已经成为关键调度约束。
3. 当前不能据此宣称4 MiB物理可行或最优：337 KiB是逻辑候选，bank端口、FIFO、地址映射和pair共享尚未完成。
4. 表中490,166,818–534,854,530 cycles仍是P24部分路径替换结果；projection、SFU、DRAM/NoC、归一化、Z门控和精度能耗均未闭合。

## 6. 可复算工件与验证

- Runner：`model_validation/runners/tvsim2_qwen35/run_qwen35_gdn_intermediate_backpressure.py`
- 结果：`model_validation/evidence/tvsim2_qwen35/qwen35_gdn_intermediate_backpressure/qwen35_gdn_intermediate_backpressure_v1.json`
- 新增测试：`simulator_tests/tvsim2_qwen35/unit/test_qwen35_gdn_intermediate_backpressure.py`
- 无限job/QK情景逐lane复现P27 FIFO makespan；有限情景检查峰值、bank容量及credit释放。

运行：

```bash
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_gdn_intermediate_backpressure
python -m pytest simulator_tests/tvsim2_qwen35/unit/test_qwen35_gdn_intermediate_backpressure.py simulator_tests/tvsim2_qwen35/unit/test_qwen35_prefill_sram_dse.py -q
```

结果：**14项测试全部通过**。

## 7. 下一步

1. 将337 KiB静态job替换为逐tensor事件live range，并显式定义可原地覆盖的buffer；与P26的529 KiB pair工作区做公平对照。
2. 为job scratch、state pool和QK配置实际bank地址映射及1RW/1R1W端口服务，记录read/write冲突而不仅是容量credit。
3. 加入projection/SFU和DRAM/NoC服务，避免将所有输入在cycle 0就绪作为最终TTFT假设。
4. 固定FP32/降精度求解路径并做数值验证，再补对应能耗。
