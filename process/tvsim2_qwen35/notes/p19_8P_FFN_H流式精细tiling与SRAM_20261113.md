# P19 — 8P下FFN的H流式精细Tiling、SRAM与两种Down流水

日期：2026-11-13

## 1. 前提

```text
8P+8D；Prefill只使用8P，D核gated
B=8，一P核一batch
每P核1个128×128 FP8 SA，500 MHz
当前处理一个FFN、一个128-token宏块
X[128,4096] FP8＝512 KiB
权重K-slice double buffer＝2×16 KiB＝32 KiB
```

所有线性层K维连续流入，当前输出N tile的部分和保存在PE内部寄存器。只有需要跨多次SA调用保留的Down部分和才进入外部SRAM。

## 2. FFN维度和完整逻辑张量

```text
Gate：[128,4096]×[4096,12288]→[128,12288]
Up：[128,4096]×[4096,12288]→[128,12288]
H=SiLU(Gate)×Up
Down：[128,12288]×[12288,4096]→[128,4096]
```

| 内容 | 完整逻辑容量/Core |
|---|---:|
| Gate权重 | 48 MiB FP8 |
| Up权重 | 48 MiB FP8 |
| Down权重 | 48 MiB FP8 |
| Gate输出 | 1.5 MiB FP8 |
| Up输出 | 1.5 MiB FP8 |
| H | 1.5 MiB FP8 |
| Down输出 | 512 KiB FP8 |

Gate、Up和完整H不必全部同时驻留。权重始终按`[128,128]` K-slice流入，每个16 KiB。

## 3. Gate/Up与H tile生成

把N=12288拆成96个H tile：

```text
Hn[128,128] FP8＝16 KiB，n=0...95
```

生成一个Hn：

```text
Gate_n：X[128,4096]×WGate_n[4096,128]
K=4096连续流入，理想4096 cycles

Up_n：X[128,4096]×WUp_n[4096,128]
K=4096连续流入，理想4096 cycles

Hn=SiLU(Gate_n)×Up_n
```

理想稳态MAC利用率为100%。SiLU(Gate)可在Up_n的SA计算期间由vector/SFU并行处理。

当前buffer仅需：

```text
Gate_n：16 KiB
Up_n：16 KiB
Hn：16 KiB
合计：48 KiB
```

H可在Gate_n原位覆盖时进一步复用，但保留48 KiB便于流水。Gate/Up完整1.5 MiB输出均不保存。

全部96个H tile的Gate/Up理想MAC时间：

```text
96×2×4096＝786432 cycles
```

## 4. Down流水A：H逐tile流动，最小容量

### 4.1 计算方式

Down有32个输出N tile。对每Hn：

```text
Hn[128,128]×WDown[n,:][128,4096]
```

依次更新32个Down输出N tile：

```text
Downacc_j[128,128] BF16＝32 KiB，j=0...31
```

每Hn、每输出N tile：

```text
K=128，理想128 cycles
```

每Hn更新32个N tile：

```text
32×128＝4096 cycles
```

96个Hn合计：

```text
96×4096＝393216 cycles
```

### 4.2 外部Downacc

由于PE内部累加器只能保存当前一次SA调用的输出N tile，而32个N tile要在96次H输入之间交错更新，因此需要外部SRAM：

```text
32×32 KiB＝1024 KiB Downacc
```

每处理一个Hn，需要读出并写回全部Downacc：

```text
每Hn读＋写：2×1 MiB＝2 MiB
96个Hn：192 MiB/Core/宏块
```

在理想Down计算时间内，对应平均Downacc读写带宽：

```text
192 MiB / (393216/500 MHz) = 256 GB/s/Core
```

因此该流水容量小，但SRAM部分和流量和能耗很大。

## 5. Down流水B：完整H驻留，低部分和流量

先通过Gate/Up生成完整：

```text
H[128,12288] FP8＝1.5 MiB
```

随后每次只计算一个Down输出N tile：

```text
H[128,12288]×WDown_j[12288,128]
→Down_j[128,128]
```

K=12288直接连续流入，PE内部累加器始终保存当前Down_j部分和：

```text
理想MAC时间＝12288 cycles/N tile
32个N tile＝393216 cycles
```

该方式不需要1 MiB外部Downacc。与流水A相比：

- 容量由1 MiB Downacc改为1.5 MiB H，净增加512 KiB；
- 消除约192 MiB/Core/宏块的Downacc反复读写；
- H仍需被32个Down N tile复用读取，两种方案的H读取总量相同；
- 单SA仍是Gate/Up与Down分时执行，不声称同一周期并行。

如果BF16 Downacc能耗显著，这一方案很可能比最小容量流水更节能，但必须由SRAM能耗模型实测排序。

## 6. 两种流水的理想MAC周期

| 阶段 | 流水A：H逐tile | 流水B：完整H |
|---|---:|---:|
| Gate/Up | 786432 cycles | 786432 cycles |
| Down | 393216 cycles | 393216 cycles |
| **合计** | **1179648 cycles** | **1179648 cycles** |
| 500 MHz理想MAC时间 | 2.359296 ms | 2.359296 ms |

两者理想MAC占用相同；差异在外部Downacc流量、SRAM容量、bank端口、加载/排空和实际反压。SiLU、乘法和residual的vector/SFU时间另计。

## 7. SRAM容量账目

### 7.1 流水A：最小容量

| 区域 | 容量 |
|---|---:|
| 当前X宏块，兼作residual | 512 KiB |
| 权重K-slice double buffer | 32 KiB |
| 当前Gate/Up/H | 48 KiB |
| 32个BF16 Downacc | 1024 KiB |
| 输出/NoC FIFO预留 | 64 KiB |
| SiLU/vector临时工作区 | 64 KiB |
| **合计** | **1744 KiB＝1.703125 MiB** |

### 7.2 流水B：完整H

| 区域 | 容量 |
|---|---:|
| 当前X宏块，兼作residual | 512 KiB |
| 权重K-slice double buffer | 32 KiB |
| 当前Gate/Up | 32 KiB |
| 完整H | 1536 KiB |
| 输出/NoC FIFO预留 | 64 KiB |
| SiLU/vector临时工作区 | 64 KiB |
| **合计** | **2240 KiB＝2.1875 MiB** |

两种方式都低于GDN和Full-GQA的容量需求，因此FFN不决定P核最小总SRAM。Down输出与X residual完成后可覆盖已消费的X slice，无需另一份完整512 KiB输出。

## 8. 后续事件建模必须区分的指标

- Gate/Up/Down的有效SA利用率和装载气泡；
- H的写入和32次复用读取流量；
- 流水A的192 MiB Downacc读写及256 GB/s/Core平均带宽；
- 流水B额外512 KiB容量的面积和漏电；
- 两种流水的总SRAM能耗、DRAM流量、FFN延迟和EDP；
- 32 KiB权重乒乓是否足以满足DRAM burst效率，必要时扩大到2×64/128 KiB并重新计容量。

因此最小容量点和最小能耗点可以不同：流水A用于寻找容量下界，流水B作为低SRAM流量候选保留到DSE。
