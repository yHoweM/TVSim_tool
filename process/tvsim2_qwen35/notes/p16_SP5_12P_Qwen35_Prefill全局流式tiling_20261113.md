# P16 — SP=5 MiB、12P下Qwen3.5-9B Prefill全局流式Tiling

日期：2026-11-13

## 1. 本版范围与配置

```text
模型：Qwen3.5-9B文本骨干，32层＝8×[GDN,GDN,GDN,Full-GQA]
负载主Demo：B=8，Lin=1024；输出阶段只到第1个token
硬件：12P，每P核1个128×128 FP8 SA，500 MHz
P侧SRAM：SP=5 MiB/Core
DRAM：2层×8 GiB＝16 GiB；128 channel；8.192 TB/s标称带宽
D核：4个D核全部clock/power gating，SD=0.5 MiB不参与本阶段
精度：权重/激活/传输以FP8为主，vector/SFU为BF16；GDN状态为FP32
```

**这一阶段可以不考虑D核。** Prefill只使用12P，D核不参与计算；128个DRAM channel全部由P侧按需使用。D侧0.5 MiB SRAM不参与容量计算，也不应为了Prefill在片上保留额外P/D交换buffer。

## 2. 12P全局映射

B=8不能一核一batch地分给12P。本版采用四个3P组：

```text
Group 0：P0/P1/P2    → Batch 0、1
Group 1：P3/P4/P5    → Batch 2、3
Group 2：P6/P7/P8    → Batch 4、5
Group 3：P9/P10/P11  → Batch 6、7
```

每组顺序处理两个batch；每个batch有8个128-token宏块，因此每组每层处理16个M tile。四个组并行，每组内部3个P核协同。

```text
全局逻辑输入：X[8,1024,4096]
全局M tile数：8×1024/128＝64
每组M tile数：2×1024/128＝16
每宏块逻辑X：[128,4096] FP8＝512 KiB
```

B=4时四组各处理一个batch，12P全部工作。B=1/2时该简单映射分别只使用1/2个组；若要利用全部12P，需要进一步拆分head/channel，不能沿用本版batch分组后直接声称满利用率。

## 3. 层间与宏块调度

采用“层外层、组内batch、batch内宏块”的顺序：

```text
for layer in 0...31:
  四个3P组并行：
    for local_batch in 0...1:
      for m in 0...7:
        读取X[128,4096]
        Input RMSNorm
        GDN或Full-GQA
        Out/O + Residual
        Post-attention RMSNorm
        FFN + Residual
        写出下一层X[128,4096] FP8 checkpoint
```

每个宏块输出只在片上保留一份全局逻辑副本，由输出owner写DRAM，不让3个P核重复写。每层B=8的checkpoint写入量为：

```text
64个宏块 × 512 KiB = 32 MiB/layer
```

下一层再流式读回。流式处理不等于层间激活永不落DRAM；该checkpoint避免保存完整中间网络状态，也避免把24层GDN状态同时压入5 MiB SRAM。

## 4. 公共物理Tile与Vector/SFU

### 4.1 SA物理tile

```text
X/W tile：[128,128] FP8＝16 KiB
BF16输出累加器：[128,128]＝32 KiB
FP8输出tile：[128,128]＝16 KiB
每tile：2,097,152 MAC＝4,194,304 ops
单SA理论计算下界：128 cycles，不含填充、流水和反压
```

普通线性层优先按N维划分到3个P核，每个核对自己的N slice完成全部K fold，因此**不需要跨核MAC部分和规约**。跨核通信主要是X广播、QKV/head路由、H广播和输出拼接。

### 4.2 Norm、Residual和精度转换

- RMSNorm按通道tile流式读取FP8，转BF16后进行平方累加、rsqrt和缩放；不在片上生成完整[128,4096] BF16副本。
- Residual用BF16加法，结果量化回FP8。
- 下一算子需要完整4096通道时，先在3P组内拼接，再广播512 KiB FP8 X；不复制BF16长驻副本。

## 5. GDN层完整流式Tiling

### 5.1 QKV/Z/b/a投影

当前宏块：

```text
X[128,4096]＝512 KiB，组内广播到3P
```

QKV：

```text
[128,4096]×[4096,8192]→[128,8192] FP8＝1 MiB
N tile＝64；3P分配22/21/21
每个N tile有K=4096/128＝32个fold
```

Q/K/V逻辑形状：

```text
Q[128,16,128]＝256 KiB
K[128,16,128]＝256 KiB
V[128,32,128]＝512 KiB
```

投影阶段按N tile均衡分配；投影完成后按GDN head所有权路由，不要求投影N tile与最终head owner原本就是同一个核。

Z：

```text
[128,4096]×[4096,4096]→Z[128,4096]＝512 KiB
N tile＝32；3P分配11/11/10；K fold＝32
```

b/a：

```text
各为[128,4096]×[4096,32]→[128,32]＝4 KiB
可合并为N=64计算，只使用128列SA的一半；标记低利用率
```

权重均按16 KiB tile流式进入，使用双缓冲预取，不完整驻留QKV 32 MiB、Z 16 MiB等权重。

### 5.2 Head所有权与路由后的容量

GDN有16个K组、32个V head，一个K组服务两个连续V head。3P按K组6/5/5划分，对应V head 12/10/10：

| 每核内容 | 12-head核 | 10-head核 |
|---|---:|---:|
| 当前层S状态，FP32，64 KiB/head | 768 KiB | 640 KiB |
| Q | 96 KiB | 80 KiB |
| K | 96 KiB | 80 KiB |
| V | 192 KiB | 160 KiB |
| QKV合计 | 384 KiB | 320 KiB |
| Z | 192 KiB | 160 KiB |

同一核依次处理自己的V head；同一head的8个chunk严格按m=0→7执行，不能重排。

### 5.3 Depthwise Conv与控制参数

```text
QKV[128,8192]→Depthwise Causal Conv1D→SiLU
通道8192，kernel=4
Conv W[8192,4]＝32 KiB FP8
Conv历史[8192,3]＝24 KiB FP8
```

QKV已经按head路由，因此Conv在对应owner核本地按通道tile执行，不再拼回全局1 MiB长驻副本。

```text
b[128,32]→sigmoid→beta
a[128,32]→softplus(a+dt_bias)→乘-exp(A_log)→g
Q/K每行128维做L2Norm；Q再除以sqrt(128)
```

beta/g由对应head的owner核保存当前128-token切片，每head仅128 B量级。

### 5.4 单V head、单chunk的128×128矩阵流

```text
Q,K,V：[128,128]，各16 KiB FP8
Spre：[128,128] FP32＝64 KiB
D,T,A,U,Kc,Qd,Kd,Vnew,Y等BF16矩阵：每个32 KiB
```

计算顺序：

```text
Vβ=V×beta；Kβ=K×beta
D[i,j]=exp(cum_g[i]-cum_g[j])，i≥j，否则0
T=(KβK^T)⊙D
A=(QK^T)⊙D
U=triangular_solve(T,Vβ)
Kc=triangular_solve(T,Kβ×exp(cum_g))
Vnew=U-Kc@Spre
Y=Qd@Spre+A@Vnew
Snext=gamma×Spre+Kd^T@Vnew
```

六项主要GEMM均为128×128×128：

```text
2,097,152 MAC/GEMM
合计12,582,912 MAC/head/chunk
理想SA计算下界6×128＝768 cycles，不含三角求解、vector/SFU和依赖气泡
```

中间矩阵按生命周期覆盖，不能把D/T/A/U等所有逻辑矩阵都作为长期独立驻留。Snext完成后更新对应head状态，再进入下一chunk。

### 5.5 GDN输出与Out投影

每head：

```text
Y[128,128]→RMSNorm→×SiLU(Z[128,128])
```

每核形成本地Yg head slice；3P组内拼回并广播：

```text
Yg[128,4096] FP8＝512 KiB
Out：[128,4096]×[4096,4096]→[128,4096]
N tile＝32；3P分配11/11/10；K fold＝32
Out结果与X做BF16 Residual，量化回FP8
```

当前batch完成8个宏块后，当前层最终GDN状态写入DRAM持久状态区；进入下一层时新层prefill状态从零开始。当前层中间状态只在同batch的8个chunk间驻留片上。

## 6. Full-GQA层完整流式Tiling

### 6.1 Q/K/V/Gate投影

```text
X[128,4096]＝512 KiB，组内广播
q_proj：[128,4096]×[4096,8192]→Q/Gate[128,8192]＝1 MiB
k_proj：[128,4096]×[4096,1024]→K[128,4,256]＝128 KiB
v_proj：[128,4096]×[4096,1024]→V[128,4,256]＝128 KiB
```

物理拆解：

```text
Q/Gate：N tile=64，3P分配22/21/21，K fold=32
K：N tile=8，3P分配3/3/2，K fold=32
V：N tile=8，3P分配3/3/2，K fold=32
```

投影后按attention head所有权路由。16个Q head分给3P为6/5/5；4个KV group对应2/1/1。一个KV group服务4个Q head，同一KV tile必须在组内被其Q head复用，不能重复装载四次。

```text
Q/K每head做256维RMSNorm
Q/K仅64维做partial RoPE
```

### 6.2 单Q head的QK、Online Softmax和PV

```text
Q[128,256]＝32 KiB FP8
K tile[128,256]＝32 KiB FP8
V tile[128,256]＝32 KiB FP8
```

QK：

```text
[128,256]×[256,128]→Score[128,128]
K=256＝2个128-fold
MAC＝4,194,304
BF16 Score累加器＝32 KiB；softmax后P FP8＝16 KiB
```

Online softmax保存每行running m/l；O累加器为：

```text
Oacc[128,256] BF16＝64 KiB/Q head
```

PV：

```text
P[128,128]×V[128,256]→Opartial[128,256]
N=256＝2个128列tile
MAC＝4,194,304
```

对宏块m，只读取m+1个可见KV tile，而不是固定读完全部8个。处理完全部可见KV后， rescale Oacc并完成：

```text
Ohead[128,256]×sigmoid(Gate[128,256])
```

### 6.3 KV容量与输出

每128-token宏块、每KV group：

```text
K/V合计＝2×128×256＝64 KiB
```

完整L=1024、每KV group：

```text
K/V合计＝512 KiB
```

因此拥有2/1/1个KV group的P核，当前batch当前层KV分别驻留1024/512/512 KiB。KV供后续宏块本地attention使用，同时异步写一次DRAM cache；当前batch当前层完成后可释放本地工作副本。

每核6/5/5个Q head的Oacc高水位为384/320/320 KiB。最终组内拼回：

```text
Context[128,4096]＝512 KiB
O：[128,4096]×[4096,4096]→[128,4096]
N tile＝32，3P分配11/11/10；K fold＝32
随后Residual和Post-attention RMSNorm
```

## 7. FFN流式Tiling

### 7.1 Gate/Up

```text
X[128,4096]＝512 KiB
Gate/Up各：[128,4096]×[4096,12288]→[128,12288]
N tile＝96/算子；3P每核32个N tile；K fold＝32
```

完整Gate/Up各1.5 MiB，但不长期驻留。以8个N tile为一个H chunk：

```text
H chunk＝[128,8×128]＝[128,1024] FP8＝128 KiB
共12个H chunk
```

每个chunk内，3P以3/3/2个N tile生产Gate和Up，执行：

```text
SiLU(Gate)×Up→H chunk
```

### 7.2 Down

H chunk在3P组内广播。每个P核持有自己的Down输出N slice，并对全部96个K fold累加：

```text
Down：[128,12288]×[12288,4096]→[128,4096]
N tile＝32；3P分配11/11/10
每H chunk贡献8个K fold；重复12次
```

单SA在Gate/Up生产与Down消费之间分时复用，不能声称同一核同一周期同时执行两者。权重预取与计算可以重叠。

拥有11个Down N tile的核，需要保留11个BF16累加器：

```text
11×32 KiB＝352 KiB/Core
```

全部96个K fold完成后，将Down输出量化回FP8，与Residual相加，形成下一层X checkpoint。完整H[128,12288]不需要长期驻留。

## 8. 最后一层与LM Head

32层完成后，只取每个batch最后有效位置：

```text
Hidden[8,4096]
LM Head：[8,4096]×[4096,248320]→Logits[8,248320]
M=8；K fold=32；N tile=248320/128=1940
```

1940个N tile分给12P：8核162个、4核161个。每个核对自己的N slice完成全部K fold，无跨核MAC规约。LM Head权重约1.017 GB FP8，流式读取；M=8导致SA行利用率低，首token延迟需要单独记录，不能按满阵列峰值估算。

最后进行分布式argmax/top-k，得到第1个输出token。后续cached decode再启用D核，不属于本版Prefill流程。

## 9. 5 MiB/Core一阶容量审计

以下是偏保守的共同驻留示例，用于检查容量量级，不是最终物理bank分配；中间矩阵使用512 KiB工作区预留，实际还可按生命周期进一步覆盖。

| 阶段 | 主要共同驻留 | 合计估计 | 距5 MiB余量 |
|---|---|---:|---:|
| GDN | X 512＋QKV最多384＋Z 192＋Y 192＋状态768＋工作区512＋权重/输出/FIFO 160 KiB | 2720 KiB＝2.656 MiB | 2400 KiB |
| Full-GQA | X 512＋KV最多1024＋Q/Gate 384＋Oacc最多384＋Context 192＋工作区512＋权重/输出/FIFO 160 KiB | 3168 KiB＝3.094 MiB | 1952 KiB |
| FFN | X 512＋H chunk 128＋Down累加器352＋权重/输出/FIFO等工作区 | 约1.2–1.5 MiB | 大于3.5 MiB |

因此SP=5 MiB对该3P映射具有一阶容量可行性，并留有预取、双batch试验或更深流水空间。该表尚未证明具体bank数量、读写端口和500 MHz时序，也没有把“容量够”当作“无反压”。

## 10. 本版明确保留的问题

1. 低B=1/2需要额外head/channel拆分，否则12P不能全部利用。
2. 每个宏块层间X checkpoint会产生DRAM读写，应与普通权重、GDN状态和KV流量一起计数。
3. GDN三角求解、online softmax和SA/vector/SFU依赖可能形成气泡，128/768 cycles只是理想计算下界。
4. 三核N tile分配22/21/21或11/11/10存在小幅负载不均衡，事件模型需按最大核工作量计算组完成时间。
5. 当前不启用D核，不讨论decode TPOT；D侧0.5 MiB等配置在Prefill阶段全部冻结不用。
