# P40 — Qwen3.5-9B单token Decode全局事件与GEMV基线

日期：2026-11-25  
状态：完成B=8、Lin=1024后的第一个cached Decode step；24层GDN、8层Full-GQA、32个FFN、状态/KV和LM Head已进入同一8P全局时间线。MAC与外部bytes均通过独立闭式复算，误差为0。

## 1. 本轮闭合的范围

P38/P39只覆盖Prefill。本轮建立：

```text
上一个LM Head生成的token
→ Embedding输出的当前X[1,4096]（embedding查表本身未计时）
→ 32层混合GDN/GQA＋FFN
→ 最终Hidden → LM Head本地消费
→ 下一个token（全局vocab规约和采样仍未闭合）
```

负载为B=8、Lin=1024、8P、一核一batch。当前cached Decode输入的是Prefill后生成的第1个token，因此：

```text
已存历史KV = 1024个token
当前K/V追加后 = 1025个可见位置
本step输出 = 第2个生成token
```

主结果均为cycles；只有明确写出“@500 MHz”时才换算为秒。所得时间是当前事件模型的Decode-step/TPOT proxy，不是生产kernel或真实芯片的最终TPOT。

## 2. 算子shape与独立MAC审计

### 2.1 GDN层：固定大小状态递推

每核、每token、每层：

```text
X       [1,4096]
QKV     [1,8192] = 16个Q head×128 + 16个K head×128 + 32个V head×128
Z       [1,4096]
b/a     [1,32] / [1,32]
S       32 × [128,128] FP32 = 2048 KiB
conv历史 3 × 8192 FP8 = 24 KiB
```

每个V head显式执行：

```text
S衰减：exp(g) × S
kv_mem：k[1,128] × S[128,128]
delta：beta × (v-kv_mem)
状态写入：k[128,1] × delta[1,128]
y：q[1,128] × S_new[128,128]
```

因此每V head为3×128×128＝49,152 MAC，32个头合计1,572,864 MAC/layer。外层状态更新是128×128、K=1，其余body投影和递推GEMV均为M=1。

每GDN层线性层MAC为：

| 部分 | MAC |
|---|---:|
| QKV＋Z＋b/a＋Out | 67,371,008 |
| FFN | 150,994,944 |
| 合计 | **218,365,952** |

状态与conv历史每层分别读取和写回2,072 KiB，不随上下文长度增长。

### 2.2 Full-GQA层：历史KV流式读取＋当前KV追加

```text
Q/Gate：各[1,4096]，16 heads × 256
K/V：各[1,1024]，4 KV heads × 256
上下文：1024历史token＋当前token＝1025
```

历史KV按128 token分块，每块每KV group读取：

```text
K[128,256] FP8 = 32 KiB
V[128,256] FP8 = 32 KiB
合计           = 64 KiB
```

每KV group有两个64 KiB buffer；第t块只有在t−2块的4个Q head全部完成PV后才允许覆盖。当前K/V单独追加2 KiB，并作为第9个长度1的attention tile参与QK/PV。历史双buffer映射到banks 8–15，当前K/V映射到独立banks 16–19，避免历史流覆盖当前token；回归测试固定了这一驻留契约。

每Q head对1025个位置执行QK和PV：

```text
QK MAC = 1025×256
PV MAC = 1025×256
16 heads合计 = 8,396,800 MAC/layer
```

每个历史块都包含online max/sub/exp/sum/reciprocal、P转换和Oacc rescale proxy，不把[1,1025]完整score当作无成本常驻矩阵。

### 2.3 FFN与LM Head

每层FFN：

```text
Gate：4096→12288
Up：4096→12288
Down：12288→4096
总MAC = 150,994,944
FP8权重 = 144 MiB/layer/batch
```

Decode采用full-H数据流，但单token的H只有12 KiB；Down仍是32个连续K=12288调用，不采用Prefill的128×12288大H账目。

LM Head沿用N维切分：先收集B个batch的hidden，再让每核计算`ceil(1940/B)`个N tile，保证任意B都覆盖完整逻辑词表。B=8时每核243个物理N tile，body是M=1，LM Head是M=8；逻辑vocab为248,320，物理padding到248,832。B=1/2/4分别需要1940/970/485 tiles/core，不padding。P40初版单核case曾复用B=8的243-tile shard，已在本轮扫描前修正并重建；主8P结果不变。

### 2.4 零误差MAC结果

每核第一个cached Decode step：

| 部分 | MAC |
|---|---:|
| 24层GDN线性层 | 5,240,782,848 |
| 24层GDN递推 | 37,748,736 |
| 8层GQA线性层 | 1,677,721,600 |
| 8层GQA attention | 67,174,400 |
| Body合计 | **7,023,427,584** |
| LM Head物理padding | 1,019,215,872 |
| 合计 | **8,042,643,456** |

图内逐事件`mac_count`求和与独立shape闭式复算完全一致。8核LM Head逻辑MAC为8,136,949,760，物理MAC为8,153,726,976，差异只来自4个padding N tile。

## 3. 外部流量审计

每核外部流量为：

| 类别 | 每step流量 |
|---|---:|
| Body FP8权重 | 6,598 MiB |
| LM Head私有N-slice权重 | 121.5 MiB |
| GDN state＋conv读 | 48.5625 MiB |
| GDN state＋conv写 | 48.5625 MiB |
| GQA历史KV读 | 16 MiB |
| 当前KV append | 16 KiB |
| X/checkpoint及LM gather读 | 160 KiB |
| X checkpoint写 | 128 KiB |
| NoC leaf合计 | **6,832.921875 MiB/core** |

8P时，body权重广播只从DRAM读取一次，但每个leaf仍接收完整权重；LM Head不同N slice不广播。

| 8P流量 | Unicast | Broadcast |
|---|---:|---:|
| DRAM总流量 | 54,663.375 MiB | **8,477.375 MiB** |
| NoC leaf总流量 | 54,663.375 MiB | **54,663.375 MiB** |

广播DRAM降低84.4917%，但不减少NoC leaf字节。调度器已把`gdn_state_read`和`kv_read`从权重流量中独立计数，不再混入weight bytes。

## 4. 全局事件结果

共同配置：每核一个128×128 SA、500 MHz、共享round-robin DRAM、每核256 B/cycle NoC/DMA、1R1W本地端口。64 GB/s对应128 B/cycle，128 GB/s对应256 B/cycle；本轮同时修正了旧调度结果中`aggregate_dram_gbps`的元数据换算，周期和字节不变。

| 配置 | 全局cycles | @500 MHz | DRAM总量 | DRAM占用率 |
|---|---:|---:|---:|---:|
| 单核B=1，完整词表，64 GB/s，32 KiB FIFO | 66,763,953 | 0.133528 s | 7,681.391 MiB | 96.81% |
| 8P Broadcast，64 GB/s，32 KiB FIFO | **71,232,137** | **0.142464 s** | **8,477.375 MiB** | 99.92% |
| 8P Unicast，64 GB/s，32 KiB FIFO | 459,782,369 | 0.919565 s | 54,663.375 MiB | 100.00% |
| 8P Broadcast，128 GB/s，32 KiB FIFO | 68,049,033 | 0.136098 s | 8,477.375 MiB | 99.91% |
| 8P Broadcast，64 GB/s，16 KiB FIFO | 131,569,297 | 0.263139 s | 8,477.375 MiB | 99.96% |

8P主配置每核包含25,824个事件，全局共206,592个事件；核间完成时间差为29,610 cycles。DRAM占用率按操作级流服务占用计算，包含权重消费被SA服务拉长的部分，不等价于命令级DRAM总线利用率。

### 4.1 广播仍然必要，但不是充分优化

```text
Broadcast相对Unicast：6.4548×
DRAM流量降低：84.4917%
NoC leaf流量：不变
```

广播消除了跨batch重复DRAM权重读取，却没有降低每核权重接收量，也没有改变M=1的计算映射。

### 4.2 双槽FIFO比Prefill更关键

16 KiB单槽相对32 KiB双槽的周期比为1.8470×。M=1、N=128、K=4096时，权重消费率为128 B/cycle；单槽生产/消费交替使有效流率约64 B/cycle，传输时间超过SA wavefront。双槽允许生产和消费重叠。

本轮只证明Decode下32 KiB优于16 KiB；尚未重新扫描48/64 KiB，不能直接沿用Prefill的“64 KiB无额外收益”作为Decode结论。

### 4.3 加倍DRAM带宽只降低4.469% cycles

64→128 GB/s只将71,232,137降至68,049,033 cycles。原因是权重leaf消费率、SA wavefront、广播同步和私有state/KV流仍构成限制；不能据此宣称DRAM已不重要。Unicast仍完全受共享DRAM流量支配，而Broadcast下操作级DRAM服务仍接近满占用。

### 4.4 M=1大SA利用率很低

8P Broadcast 32 KiB配置：

```text
Body MAC / 端到端SA峰值容量 = 0.6018%
全部MAC / SA busy容量       = 0.8362%
```

第二项包含M=8 LM Head和K=1外层状态更新；它仍不足1%。因此当前结果只能说明“P-only大SA可以完成正确事件闭环”，不能说明它适合Decode GEMV。这为后续D-tree/GEMV核心、权重复用和P/D职责DSE提供了直接动机，但尚未证明任一D核配置最优。

主配置0.142462 s/step对应每batch约7.019 token/s、8 batch聚合约56.155 token/s，均为500 MHz事件模型proxy，不是最终实测吞吐。

## 5. 实现与证据

新增：

- `model_validation/runners/tvsim2_qwen35/qwen35_decode_graph.py`
- `model_validation/runners/tvsim2_qwen35/run_qwen35_decode_global.py`
- `simulator_tests/tvsim2_qwen35/unit/test_qwen35_decode_global.py`
- `model_validation/evidence/tvsim2_qwen35/qwen35_decode_global/qwen35_decode_global_v1.json`
- `model_validation/evidence/tvsim2_qwen35/qwen35_decode_global/cases/`

复用并扩展：

- `model_validation/runners/tvsim2_qwen35/gdn_global_broadcast.py`：新增Decode线性权重和LM barrier类型，独立state/KV读流量，支持fractional-KiB本地端口事务，修正500 MHz GB/s元数据。

复现：

```bash
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_decode_global
QWEN35_DECODE_ONLY=8p_broadcast_64GBps \
  python -m model_validation.runners.tvsim2_qwen35.run_qwen35_decode_global
python -m pytest simulator_tests/tvsim2_qwen35/unit -q
```

P40完成时74项Hybrid3D单元回归全部通过；P41–P43扩展后，当前94项全部通过。长配置由runner显式执行并缓存，单元测试只固定单核精确事件结果，不隐式重跑全部8P长case。

## 6. 尚未闭合与下一步

- 当前只有第一个cached Decode step，尚无Lout=256/512/1024全序列和其他B/ Lin组合的时间扫描。
- 全局vocab规约、采样、EOS、token-ID写回和变长batch未进入服务端到端闭环。
- Decode能量、每token EDP、D-tree/GEMV核心、PD利用率及混合Prefill/Decode调度仍未完成。
- FP8数值精度、GDN混合精度kernel、NoC逐link multicast和命令级DRAM仍未验证。

下一步应先扩展B=1/2/4/8和不同Decode位置/历史长度，分离固定权重流与随上下文增长的KV流量，再开展Decode能量和P/D候选对照；不能提前把当前P-only基线写成最终架构。
