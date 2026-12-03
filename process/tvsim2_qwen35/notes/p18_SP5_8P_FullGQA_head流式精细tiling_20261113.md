# P18 — 8P下Full-GQA的Head级流式精细Tiling与SRAM

日期：2026-11-13

## 1. 前提与统一口径

```text
8P+8D；Prefill只使用8P，D核gated
B=8，一P核一batch
每P核1个128×128 FP8 SA，500 MHz
当前处理一个Full-GQA层、一个128-token宏块
X[128,4096] FP8＝512 KiB
权重使用K-slice double buffer：2×16 KiB＝32 KiB
```

K维在SA中连续流入，部分和保存在PE内部寄存器，不设置外部SRAM QKacc/PVacc/Qacc/Kacc/Vacc。除特别说明外，输出量化回FP8；vector/SFU和Oacc使用BF16。

## 2. 投影权重与完整逻辑输出

当前宏块的投影为：

| 算子 | 权重维度 | 权重容量 | 当前宏块输出 | 输出容量 |
|---|---|---:|---|---:|
| Q | `[4096,4096]` | 16 MiB | `[128,16,256]` | 512 KiB |
| Gate | `[4096,4096]` | 16 MiB | `[128,16,256]` | 512 KiB |
| K | `[4096,1024]` | 4 MiB | `[128,4,256]` | 128 KiB |
| V | `[4096,1024]` | 4 MiB | `[128,4,256]` | 128 KiB |

Q/Gate可合并看作`[4096,8192]`、32 MiB权重。完整逻辑输出不在片上同时驻留，而按KV group和Q head流式生成。

## 3. KV group与Q head流水

每个batch有4个KV group、16个Q head；一个KV group服务4个连续Q head。

```text
for kv in 0...3:
  生成Kkv[128,256]和Vkv[128,256]
  写入当前层本地KV cache并异步写DRAM
  K做RMSNorm/partial RoPE
  for q in 4kv...4kv+3:
    生成Qq[128,256]和Gateq[128,256]
    Q做RMSNorm/partial RoPE
    依次处理全部可见KV tile
    输出Context head[128,256]
```

只保留当前一个Q head的Q/Gate，不保留四个Q head的Q/Gate/Oacc。K/V在组内被四个Q head复用，不能重复从DRAM装载。

## 4. 投影物理tiling与周期

每个`[4096,128]`权重块对应一个128列输出tile：

```text
K=4096连续流入
理想MAC时间4096 cycles
理想稳态SA利用率100%
FP8输出tile[128,128]＝16 KiB
```

一个Q head的Q或Gate均为256维，需要2个N tile。一个KV group的K或V也为256维，各需2个N tile。

每KV group：

```text
K/V：2+2＝4个N tile
4个Q head的Q/Gate：4×(2+2)＝16个N tile
合计20个N tile
```

每宏块全部投影：

```text
Q/Gate：64个N tile
K/V：8+8＝16个N tile
合计80个N tile
理想MAC时间＝80×4096＝327680 cycles
```

32 KiB K-slice权重乒乓buffer在128 cycles内预取16 KiB，稳态权重带宽需求仍为64 GB/s/Core。

## 5. 单Q head的QK与Online Softmax

当前head：

```text
Q[128,256] FP8＝32 KiB
Gate[128,256] FP8＝32 KiB
```

对每个可见KV tile：

```text
K[128,256] FP8＝32 KiB
V[128,256] FP8＝32 KiB
```

K/V直接从本地KV cache读取，不再复制一份长期当前组buffer。

### QK

```text
[128,256]×[256,128]→Score[128,128]
K=256连续流入
理想MAC时间256 cycles
```

Score由PE内部累加器排出为BF16，占32 KiB。Softmax后生成FP8 P[128,128]、16 KiB，可在Score buffer内覆盖写，因此Score/P共享32 KiB物理区域。

### Online softmax状态

每行保存running m和l：

```text
m[128] BF16＝256 B
l[128] BF16＝256 B
```

另需alpha、rescale和vector临时量；本版给小控制/因子区2 KiB。vector/SFU完成max、exp、求和及Oacc rescale，不占SA MAC周期。

## 6. PV与Oacc

```text
P[128,128]×V[128,256]→O partial[128,256]
N=256＝2个128列tile
每个N tile的K=128，理想128 cycles
每KV tile的PV理想MAC时间＝256 cycles
```

当前Q head的：

```text
Oacc[128,256] BF16＝64 KiB
```

Oacc必须跨KV tile保存，并在online softmax更新时按alpha rescale。它是外部SRAM工作buffer，不是额外的PE内部PVacc。

由于一次只处理一个Q head，完成该head后即可释放64 KiB Oacc给下一head；不需要4个Q head共256 KiB同时驻留。

处理完全部可见KV后：

```text
Ohead=Oacc/l
Gate经sigmoid
Context head=Ohead×sigmoid(Gate)
→ FP8[128,256]＝32 KiB
```

写入宏块Context收集buffer。

## 7. Causal KV tile数量与理想Attention周期

每Q head、每可见KV tile：

```text
QK 256 cycles＋PV 256 cycles＝512 cycles
```

宏块m只读取m+1个KV tile。16个Q head因此为：

```text
Tattn(m)=16×(m+1)×512 cycles
```

| 宏块m | 可见KV tile | 理想QK/PV MAC cycles |
|---:|---:|---:|
| 0 | 1 | 8192 |
| 1 | 2 | 16384 |
| 2 | 3 | 24576 |
| 3 | 4 | 32768 |
| 4 | 5 | 40960 |
| 5 | 6 | 49152 |
| 6 | 7 | 57344 |
| 7 | 8 | 65536 |

一个完整L=1024层的QK/PV理想MAC占用合计294912 cycles。以上不含online softmax、Oacc rescale和SRAM反压。

## 8. O投影与Residual

四个KV group、16个Q head完成后：

```text
Context[128,4096] FP8＝512 KiB
WO[4096,4096] FP8＝16 MiB，按K slice流式读取
```

每个输出N tile：

```text
[128,4096]×[4096,128]→[128,128]
K=4096连续流入，理想4096 cycles
N tile数＝32
O投影理想MAC时间＝32×4096＝131072 cycles
```

O输出与X对应通道slice进行BF16 residual，量化回FP8后可覆盖已经消费的X slice，无需另一份完整512 KiB输出buffer。

每宏块Full-GQA的理想SA MAC占用为：

```text
投影327680＋QK/PV 8192×(m+1)＋O 131072
=458752＋8192×(m+1) cycles
```

m=7时为524288 cycles，约1.048576 ms；这只是MAC下界，不是完整事件延迟。

## 9. KV增长与最大容量点

每宏块当前层新增K/V：

```text
K/V各[128,4,256]＝128 KiB
合计256 KiB/Core/宏块
```

8个宏块后：

```text
K[1024,4,256]＝1 MiB
V[1024,4,256]＝1 MiB
KV合计＝2 MiB/Core
```

因此m=7是Full-GQA prefill容量最高点。KV本地供后续宏块attention使用，同时异步写一次DRAM cache；当前batch当前层结束后可释放本地工作副本。

## 10. Full-GQA最小逻辑SRAM账目

按m=7、单Q head流水统计：

| 区域 | 容量 |
|---|---:|
| 当前X宏块，兼作residual | 512 KiB |
| 当前层最大KV cache | 2048 KiB |
| Context宏块收集buffer | 512 KiB |
| 当前Q head的Q＋Gate | 64 KiB |
| Score/P共享buffer | 32 KiB |
| 当前Q head的Oacc | 64 KiB |
| 权重K-slice double buffer | 32 KiB |
| m/l/alpha等因子区 | 2 KiB |
| 输出/NoC FIFO预留 | 64 KiB |
| **合计** | **3330 KiB＝3.25195 MiB** |

4 MiB物理容量还剩约766 KiB。该账目没有完整Q/Gate/K/V宏块、四份Oacc或外部QKacc/PVacc，是本版最小逻辑流水的来源。

它仍未包含物理bank碎片化、额外预取和实际online softmax微架构的所有临时寄存器；4 MiB是后续物理验证候选，不是签核容量。

## 11. 效率判断与限制

- 投影、QK和PV在理想连续K流下均可达到100%稳态MAC利用率。
- 单Q head顺序处理显著降低Oacc容量，但KV会被4个Q head依次从本地SRAM读取，需核算SRAM读带宽和能耗。
- Online softmax与Oacc rescale可能形成SA气泡，需与下一Q head投影或权重预取重叠。
- 2 MiB KV是当前层prefill的硬容量项；若换出DRAM，会增加宏块间读取流量。
- Context 512 KiB可通过O融合尝试消除，但会引入多个O N tile部分和或更复杂的SA分时，不预设更优。
