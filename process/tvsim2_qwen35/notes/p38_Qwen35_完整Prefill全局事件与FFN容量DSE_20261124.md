# P38 — Qwen3.5-9B完整32层Prefill全局事件模型与FFN联合容量DSE

> **P60审计提示（2026-12-01）：**本文`single_full_h`和`single_stream_downacc`案例沿用默认8P的LM Head N维切片，每核只有243个N tile且M=8，因此不是完整词表的P1/B1基线；8P主候选及其243 tiles/core、M=8映射不受影响。P60的P1/P2/P4新锚点已改为按实际核数重新划分1,940个逻辑词表tile，并令gathered batch等于微批大小，不再复用本文单核案例。

日期：2026-11-24  
状态：24层GDN＋8层Full-GQA＋32个FFN＋最终位置LM Head已进入同一全局事件图；完成7个配置回放及独立流量审计。GDN保留P35细粒度递归，GQA/FFN/LM Head为显式tile/head宏事件。

## 1. 本轮闭合的范围

P37只覆盖一个GDN层。P38扩展为：

```text
8 × [GDN, GDN, GDN, Full-GQA]
= 24层GDN + 8层Full-GQA
每层后接SwiGLU FFN
最后位置Hidden → LM Head → 第一个输出token
```

主负载仍为B=8、Lin=1024、8P、一核一个batch、每核一个128×128 SA、500 MHz、256 FP32 vector lanes、1R1W本地端口、32 KiB双槽leaf FIFO。

完整full-H图每核包含：

```text
328,960个事件
8P合计2,631,680个事件
```

stream-Downacc图每核包含1,107,200个事件，8P合计8,857,600个事件。事件数差异来自短K=128 Down调用，而不是模型shape改变。

## 2. 新进入全局时间线的内容

### 2.1 Full-GQA

每宏块：

```text
Q/Gate：64个N tile
K/V：16个N tile
O：32个N tile
共112次权重投影
```

16个Q head按4个KV group处理。宏块m只访问m+1个可见KV tile，包含：

- QK：K=256；
- online softmax与Oacc rescale proxy；
- 两个K=128 PV N tile；
- Gate sigmoid和Context收集；
- O projection及residual。

全Prefill共有4,608个QK、4,608个softmax和9,216个PV N tile事件/核。

每宏块新增K/V共256 KiB，写入本地2 MiB KV工作区，同时显式产生一次256 KiB DRAM KV handoff写。KV供后续宏块本地复用，不在每个宏块重新从DRAM读回。

### 2.2 FFN两种Down数据流

两种方案均有：

```text
Gate/Up：每宏块192个K=4096 N tile
H：96个tile
Down输出：32个N tile
权重：Gate 48 MiB + Up 48 MiB + Down 48 MiB = 144 MiB/宏块
```

区别为：

- `full_h`：完整H[128,12288]＝1.5 MiB驻留；32个K=12288连续Down调用；
- `stream_downacc`：96×32＝3,072个K=128短调用；32个BF16 Downacc反复读写。

两种方案的外部权重字节完全相同。

### 2.3 层间和Decode handoff流量

每宏块显式执行：

```text
XLoad 512 KiB
FFN + residual
XStore 512 KiB
```

每层保持宏块顺序和层间checkpoint依赖，不假定完整中间网络状态常驻片上。该checkpoint策略是当前保守基线，跨层X驻留优化尚未计入。

另外加入：

- 每个GDN层：2 MiB FP32 recurrent state＋24 KiB conv history写回；
- 每个GQA宏块：256 KiB KV写回；
- LM Head前全局barrier，保证所有核的body输出完成。

### 2.4 LM Head

逻辑计算：

```text
Hidden[8,4096] × W[4096,248320]
逻辑N tile = 1940
M = 8
```

采用8P沿N维切分，不广播不同N slice的权重。为均匀映射，物理padding到1,944 tiles＝243 tiles/core，对应248,832列；逻辑与物理工作分别记录。

LM Head不是body权重广播的一部分，其DRAM读取按每核私有权重流计入。

## 3. 关键容量修正：full-H不是4 MiB方案

历史宏模型把GDN和FFN分开估算，漏掉了FFN期间仍存活的attention状态。

### 3.1 full-H共同live set

GDN最后宏块和Full-GQA最大KV点均需要保留2 MiB状态/KV：

```text
attention persistent state/KV = 2048 KiB
FFN full-H live set            = 2240 KiB
合计                           = 4288 KiB
                              = 67 × 64-KiB banks
                              = 4.1875 MiB
```

因此full-H不能再标为SP=4 MiB。

### 3.2 stream-Downacc共同live set

```text
2048 + 1744 = 3792 KiB
```

单输入组4 MiB可容纳；双输入组4.125 MiB也可容纳。

### 3.3 双输入组在full-H下不增加总容量

物理复用为：

| 阶段 | Bank 0–31 | Bank 32–39 | Bank 40–63 | Bank 64–66 |
|---|---|---|---|---|
| GDN attention | 2 MiB state | X | Yg/权重/job/QK等 | 双输入组使用64/65 |
| FFN full-H | 同一state/KV | X/residual | 完整H 1.5 MiB | 权重、Gate/Up、FIFO/vector控制 |

GDN和FFN由事件依赖保证不会同时使用这些bank。于是：

```text
单输入组full-H：67 banks
双输入组full-H：仍为67 banks
```

相对P37的双输入组4.125 MiB，full-H只再增加64 KiB；相对单输入组4 MiB则增加192 KiB。

## 4. 完整Prefill事件结果

以下均为cycles；秒数仅在明确标注500 MHz时给出，是当前模型的first-token proxy，不是经验证的最终TTFT。

| 配置 | 总SRAM/core | 全局cycles | @500 MHz |
|---|---:|---:|---:|
| 单核full-H，64 GB/s | 4.1875 MiB | 523,689,899 | 1.047380 s |
| 8P full-H Broadcast，64 GB/s | 4.1875 MiB | 548,390,889 | 1.096782 s |
| 8P full-H Unicast，64 GB/s | 4.1875 MiB | 3,672,950,177 | 7.345900 s |
| 8P full-H Broadcast，128 GB/s | 4.1875 MiB | 538,343,401 | 1.076687 s |
| 8P full-H Broadcast，64 GB/s，双输入组 | **4.1875 MiB** | **527,554,089** | **1.055108 s** |
| 单核stream-Downacc，64 GB/s | 4 MiB | 720,576,427 | 1.441153 s |
| 8P stream-Downacc Broadcast，64 GB/s | 4 MiB | 745,277,417 | 1.490555 s |

所有8P配置的核间完成时间差均为29,610 cycles，主要来自LM Head私有N-slice流的round-robin调度。

## 5. FFN容量—周期—本地流量折中

### 5.1 同输入组公平比较

8P Broadcast 64 GB/s、单输入组：

| FFN | SRAM/core | cycles | 相对降低 |
|---|---:|---:|---:|
| stream-Downacc | 4 MiB | 745,277,417 | — |
| full-H | 4.1875 MiB | **548,390,889** | **26.42%** |

单核对照从720,576,427降至523,689,899 cycles，降低27.32%。

full-H增加的192 KiB物理容量换来：

- 消除短K Down调用的反复fill/drain；
- 避免32个BF16 Downacc在96个H tile间反复读写；
- 外部DRAM/NoC权重字节不变。

### 5.2 Downacc本地流量

每个FFN：

```text
96 H tiles × 32输出tile × (32 KiB读 + 32 KiB写)
= 192 MiB Downacc本地流量
```

全Prefill有32×8＝256个FFN/核：

```text
192 MiB × 256 = 48 GiB/P-core
```

full-H与stream都需要读取H，但full-H消除这48 GiB/P-core的Downacc读写。该流量收益尚未乘以经过校准的SRAM动态能耗系数，因此本轮不直接给出能效提升百分比。

## 6. 完整Prefill广播收益

8P、full-H、单输入组、64 GB/s：

| 指标 | Unicast | Broadcast |
|---|---:|---:|
| 全局cycles | 3,672,950,177 | **548,390,889** |
| DRAM总流量 | 425,808.75 MiB | **56,320.75 MiB** |
| NoC leaf流量 | **425,808.75 MiB** | **425,808.75 MiB** |
| DRAM利用率 | 约100% | 88.39% |

性能收益：

```text
3,672,950,177 / 548,390,889 = 6.6977×
```

DRAM总流量降低7.5604倍。两者不完全相等，因为广播后SA、vector、依赖和NoC/DMA服务仍限制makespan。

### 6.1 权重流量分解

```text
Body广播权重 = 52,784 MiB = 51.546875 GiB
LM Head 8P私有权重 = 972 MiB
Broadcast权重合计 = 53,756 MiB
Unicast权重合计 = 8×52,784 + 972 = 423,244 MiB
```

Body广播覆盖Broadcast权重读取的98.19%，但LM Head不能按当前N维划分去重。

NoC leaf仍需向每个核投递完整body权重和私有数据，因此不能因为DRAM减少7.56倍就声称NoC流量或能耗同步下降。

## 7. 双输入组与更高带宽

固定full-H Broadcast：

| 配置 | cycles | 相对64 GB/s单组 |
|---|---:|---:|
| 64 GB/s，单组 | 548,390,889 | — |
| 128 GB/s，单组 | 538,343,401 | −1.83% |
| 64 GB/s，双组 | **527,554,089** | **−3.80%** |

双输入组在不增加full-H总67-bank容量的前提下，收益高于把聚合DRAM翻倍。其全局cycles只比单核full-H单组高0.74%。

这不是说增加DRAM永远无效，而是当前数据流下先消除group生命周期串行化更直接。

## 8. 当前主候选

在完整Prefill当前模型下，优先候选变为：

```text
8P权重广播
32 KiB双槽leaf FIFO/core
1R1W权重流
full-H FFN
双QKVZ输入组
67 banks = 4.1875 MiB/core
64 GB/s聚合body广播流
```

相较P37：

- 不再把full-H误写成4 MiB；
- 双输入组从“额外128 KiB”变为“full-H总容量内复用”；
- 广播已在32层＋FFN＋LM Head全局模型中得到6.6977倍对照，而非单层上界。

仍需注意：64 GB/s是当前body广播流参数，不是最终DRAM die/channel冻结值。

## 9. 结论边界

- GQA/FFN/LM Head为宏操作事件，精度不与GDN细粒度递归完全同层；
- 最终RMSNorm、真实采样、生产GDN conv/control及数值精度尚未闭合；
- NoC multicast拓扑、逐link竞争、命令级DRAM、刷新和读写转向仍抽象；
- 层间X checkpoint和全层串行是保守基线，尚未做跨层驻留/流水优化；
- 结果不是Decode TPOT、混合服务、完整能耗、面积、热或最终芯片DSE。

下一步应优先做完整Prefill能量/EDP：把DRAM读取与写回、NoC leaf、SA/vector、H/Downacc SRAM动态和67-bank漏电按实际cycles积分。尤其要检验full-H消除48 GiB/P-core Downacc流量是否足以覆盖新增192 KiB的漏电与面积。

## 10. 可复算工件与验证

- 完整Prefill图：`model_validation/runners/tvsim2_qwen35/qwen35_prefill_graph.py`
- P38 runner：`model_validation/runners/tvsim2_qwen35/run_qwen35_prefill_global.py`
- 全局调度：`model_validation/runners/tvsim2_qwen35/gdn_global_broadcast.py`
- 汇总证据：`model_validation/evidence/tvsim2_qwen35/qwen35_prefill_global/qwen35_prefill_global_v1.json`
- 分配置证据：`model_validation/evidence/tvsim2_qwen35/qwen35_prefill_global/cases/`
- 测试：`simulator_tests/tvsim2_qwen35/unit/test_qwen35_prefill_global.py`

```bash
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_prefill_global
python -m pytest simulator_tests/tvsim2_qwen35/unit -q
```

长配置可独立复现，例如：

```bash
QWEN35_PREFILL_ONLY=8p_full_h_unicast_64GBps \
  python -m model_validation.runners.tvsim2_qwen35.run_qwen35_prefill_global
```

验证覆盖：完整DAG无环、32层与LM Head事件数、c=64 GDN回归、GQA因果工作计数、FFN短K累加顺序、X层间依赖、full-H/stream容量、流量守恒和单核完整Prefill精确cycles。
