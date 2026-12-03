# P41 — Qwen3.5-9B Decode B/Lin/Lout工作负载扫描

日期：2026-11-25  
状态：完成15个P-only全局事件点；覆盖B=1/2/4/8、Lin=256/512/1024的首个cached Decode，以及B=8、Lin=1024下Lout=256/512/1024的末次cached Decode端点。所有点MAC、完整词表和外部bytes审计通过。

## 1. 扫描语义与前置修正

### 1.1 首步与末步不能混用历史长度

首个cached Decode：

```text
decode_step = 1
history = Lin
visible context = Lin+1
输出第2个生成token
```

若总共生成Lout个token，Prefill已经产生第1个，故只有Lout−1次cached Decode。末次为：

```text
decode_step = Lout-1
history = Lin+Lout-2
visible context = Lin+Lout-1
输出第Lout个生成token
```

因此Lin=Lout=1024的末次cached step不是history=2048，而是：

```text
history = 2046
visible context = 2047
```

### 1.2 小B必须覆盖完整词表

P40主8P配置每核243个LM Head N tile，物理共1,944 tiles，覆盖1,940个逻辑tile并padding 4个。若直接在B=1/2/4复用243 tiles/core，会错误缩小词表工作量。

本轮统一为：

```text
LM tiles/core = ceil(1940/B)
```

| B | tiles/core | 全核物理tiles | padding |
|---:|---:|---:|---:|
| 1 | 1940 | 1940 | 0 |
| 2 | 970 | 1940 | 0 |
| 4 | 485 | 1940 | 0 |
| 8 | 243 | 1944 | 4 |

P40单核基线已据此重建；P42补齐Oacc端口后为66,763,953 cycles，P40主8P为71,232,137 cycles。

### 1.3 非128对齐KV尾块

末次history=1278/1534/2046时，最后一个历史KV tile均为126 token，单group尾块为：

```text
K/V bytes = 2×126×256 = 64,512 B = 63 KiB
```

实现已把KV external transfer从整数除法改为精确KiB，允许0.5 KiB尾部，不再向下取整。每核历史KV闭式账目为：

```text
8个GQA层 × history × (K 1024 B + V 1024 B)
= history × 16 KiB
```

## 2. 实验配置

所有点采用：

- P-only，一核一batch，每核一个128×128 SA；
- 500 MHz；结果主口径为cycles；
- 共享64 GB/s DRAM、round-robin仲裁；
- 每核256 B/cycle NoC/DMA、32 KiB双槽FIFO、1R1W本地端口；
- body权重广播，LM Head按N切分且不广播；
- GDN状态读写、GQA历史KV双buffer与当前KV追加、FFN和完整LM Head进入全局事件。

共15点：

```text
12个首步点：B={1,2,4,8} × Lin={256,512,1024}
3个末步端点：B=8, Lin=1024, Lout={256,512,1024}
```

## 3. 首个cached Decode结果

### 3.1 全矩阵cycles

| B | Lin=256 | Lin=512 | Lin=1024 |
|---:|---:|---:|---:|
| 1 | 66,057,393 | 66,292,913 | 66,763,953 |
| 2 | 66,457,837 | 66,693,357 | 67,164,397 |
| 4 | 67,270,297 | 67,505,817 | 67,976,857 |
| 8 | 70,478,345 | 70,720,521 | **71,232,137** |

### 3.2 B scaling：Lin=1024

| B | cycles | @500 MHz | 聚合token/s proxy | DRAM | Body端到端SA利用率 |
|---:|---:|---:|---:|---:|---:|
| 1 | 66,763,953 | 0.133528 s | 7.489 | 7,681.395 MiB | 0.6421% |
| 2 | 67,164,397 | 0.134329 s | 14.889 | 7,794.797 MiB | 0.6382% |
| 4 | 67,976,857 | 0.135954 s | 29.422 | 8,021.625 MiB | 0.6306% |
| 8 | 71,232,137 | 0.142464 s | 56.154 | 8,477.375 MiB | 0.6018% |

B=1→8时：

- 单step延迟增加6.693%；
- 聚合token/s提高7.498倍；
- body权重DRAM读取仍只有一份，增加部分主要来自更多私有state/KV/X和LM Head batch工作。

广播使batch扩展接近线性吞吐，但每核M=1 body利用率始终不足1%，所以“吞吐扩展良好”不等于“阵列高效”。

### 3.3 Lin scaling：B=8首步

| Lin | history KV/core | cycles | @500 MHz | 8P DRAM |
|---:|---:|---:|---:|---:|
| 256 | 4 MiB | 70,478,345 | 0.140957 s | 8,381.375 MiB |
| 512 | 8 MiB | 70,720,521 | 0.141441 s | 8,413.375 MiB |
| 1024 | 16 MiB | 71,232,137 | 0.142464 s | 8,477.375 MiB |

Lin=256→1024使历史KV读取从4增至16 MiB/core，但cycles只增加1.0695%。在当前配置下，6,598 MiB/core的固定body权重流远大于首步KV流量。

## 4. Lout末步端点：B=8、Lin=1024

| Lout | 末次cached step | history | visible | history KV/core | cycles | @500 MHz |
|---:|---:|---:|---:|---:|---:|---:|
| 首步对照 | 1 | 1024 | 1025 | 16 MiB | 71,232,137 | 0.142464 s |
| 256 | 255 | 1278 | 1279 | 19.96875 MiB | 71,492,041 | 0.142984 s |
| 512 | 511 | 1534 | 1535 | 23.96875 MiB | 71,754,185 | 0.143508 s |
| 1024 | 1023 | 2046 | 2047 | 31.96875 MiB | 72,278,473 | 0.144557 s |

首步到Lout=1024末步：

```text
history KV/core：16 → 31.96875 MiB，+99.8047%
cycles：71,232,137 → 72,278,473，+1.4689%
8P DRAM：8,477.375 → 8,605.125 MiB，+1.5070%
```

这说明**在当前P-only、广播、约2K可见上下文和现有事件系数下**，Decode仍由固定权重流及M=1 SA服务主导，KV增长尚未成为全局拐点。该结论不能外推到8K/更长上下文、权重驻留、D-tree或命令级DRAM；那些配置可能改变固定项与KV项的相对大小。

本轮只回放首步和末步端点，没有逐step积分完整Lout，因此不能给出全序列平均TPOT、总Decode cycles或端到端吞吐。

## 5. 审计与证据

新增：

- `model_validation/runners/tvsim2_qwen35/run_qwen35_decode_workload_sweep.py`
- `simulator_tests/tvsim2_qwen35/unit/test_qwen35_decode_workload_sweep.py`
- `model_validation/evidence/tvsim2_qwen35/qwen35_decode_workload_sweep/qwen35_decode_workload_sweep_v1.json`
- `model_validation/evidence/tvsim2_qwen35/qwen35_decode_workload_sweep/cases/`

每个事件行均满足：

```text
逐事件MAC = 独立shape闭式MAC
LM物理tile覆盖完整1940个逻辑tile
历史KV bytes = 16 KiB × history / core
DRAM分项之和 = DRAM总bytes
Broadcast权重、私有state/KV/X和NoC leaf = 独立流量审计值
```

复现：

```bash
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_decode_workload_sweep
QWEN35_DECODE_SWEEP_ONLY=last_b8_lin1024_lout1024 \
  python -m model_validation.runners.tvsim2_qwen35.run_qwen35_decode_workload_sweep
QWEN35_DECODE_SWEEP_REBUILD=1 \
  python -m model_validation.runners.tvsim2_qwen35.run_qwen35_decode_workload_sweep
python -m pytest simulator_tests/tvsim2_qwen35/unit -q
```

P41完成时78项Hybrid3D回归全部通过；P42/P43扩展后当前94项全部通过。长事件case仍由runner显式运行，单元测试不隐式重跑15个全局事件点。

## 6. 下一步

1. 以P40/P41实际cycles和流量建立Decode动作级能量、每token能量和EDP，区分固定权重能耗与KV/state能耗。
2. 在相同B/Lin/Lout口径下引入D-tree/GEMV候选，比较P-only与P/D，而不是只扩大SA。
3. 若需完整Lout平均TPOT，应增加可复用的逐step周期模型或全step事件回放，不能用首末两点线性插值冒充完整序列。
4. 全局vocab规约、采样、EOS、混合Prefill/Decode和更长上下文仍未闭合。
