# P17 — SP=5 MiB、8P下GDN的Head-group流式全局流程

> **P24审计提示（2026-11-17）：**本文的128-token块是外层数据流宏块，不应直接等同于一个GDN算法chunk。已核对的Transformers参考fallback默认`chunk_size=64`，一个外层宏块对应两个顺序chunk；其单位下三角求解、FP32中间精度及重算后的Tier-1代理周期见[P24](p24_Qwen35_GDN_chunk64语义与Tier1重基线_20261117.md)。本文下方的128×128 GDN chunk公式和SRAM高水位仍是旧版架构假设，不能当作已按c=64复核的结果。

日期：2026-11-13

## 1. 当前前提

```text
8P+8D；Prefill只使用8P，D核gated
B=8，一P核一batch
每P核1个128×128 FP8 SA，500 MHz
SP=5 MiB/Core
当前只处理一个GDN层、一个128-token宏块
```

用户指定的基础buffer为：

```text
X tile[128,4096] FP8：512 KiB
权重double buffer：2×512 KiB＝1 MiB
Qg[128,128] FP8：16 KiB
Kg[128,128] FP8：16 KiB
V pair[2,128,128] FP8：32 KiB
```

K=4096在SA内连续流动，部分和保存在PE内部累加寄存器，不设置额外SRAM Qacc/Kacc/Vacc。计算结束并量化后，才写入16 KiB输出tile。

## 2. 全局循环结构

每个P核处理一个batch。一个GDN层有8个宏块，每宏块有16个K组、32个V head：

```text
for m in 0...7:                 # 128-token宏块，严格顺序
  装载X[128,4096]
  计算b/a并形成beta、g
  for g in 0...15:              # K组
    生成Qg、Kg、V[2g]、V[2g+1]
    生成对应的Z[2g]、Z[2g+1]
    Conv、Q/K归一化及控制因子
    依次更新V head 2g和2g+1的状态
    保存两个Yg head slice
  Yg[128,4096]完整后执行Out投影
  Out＋Residual，形成后续FFN输入
```

同一batch内，宏块m=0→7不能重排；每个head的S状态在8个宏块间保留在本地2 MiB状态池中。当前batch完成该层后，最终S写DRAM供decode使用。

## 3. 每宏块先计算b/a

```text
b：[128,4096]×[4096,32]→[128,32]＝4 KiB
a：[128,4096]×[4096,32]→[128,32]＝4 KiB
```

建议把b/a权重拼成`[4096,64]`一次计算：

```text
K=4096连续流入，理想MAC占用4096 cycles
N=64只使用128列SA的一半，PE利用率约50%
输出b/a合计8 KiB
```

之后由vector/SFU逐head生成：

```text
beta[128]＝sigmoid(b)
g[128]＝softplus(a+dt_bias)×[-exp(A_log)]
cum_g[128]及后续衰减因子
```

每个V head只选择对应的32列通道中的一列，当前head的beta/g各只有128 B FP8量级。

## 4. 一个K组的权重乒乓流水

对第g组，需要六个512 KiB权重块：

```text
WQg[4096,128]
WKg[4096,128]
WV2g[4096,128]
WV2g+1[4096,128]
WZ2g[4096,128]
WZ2g+1[4096,128]
```

每个权重块都是512 KiB FP8。两个512 KiB物理buffer按以下方式交替：

```text
A计算Qg       时，B预取WKg
B计算Kg       时，A预取WV2g
A计算V2g      时，B预取WV2g+1
B计算V2g+1    时，A预取WZ2g
A计算Z2g      时，B预取WZ2g+1
B计算Z2g+1    时，A预取下一组WQ(g+1)
```

每个输出tile的理想MAC时间为4096 cycles。若要在4096 cycles内装完下一个512 KiB权重块，所需权重带宽为：

```text
512 KiB / (4096/500 MHz) = 64 GB/s/Core
```

8P合计512 GB/s。只要仲裁后每核能稳定获得该带宽，权重预取就可被计算隐藏；实际还需加入DRAM效率和NoC反压。

## 5. Q/K/V/Z的本地buffer复用

第g组投影完成后保存：

```text
Qg：16 KiB
Kg：16 KiB
V pair：2×16＝32 KiB
Z pair：2×16＝32 KiB
合计：96 KiB
```

Z可以在Q/K/V进行Conv和归一化时由SA继续计算，因为vector/SFU与SA可以并行；但同一个SA不能同时做投影和recurrent GEMM。

本组两个V head处理完毕并写出Y后，Q/K/V/Z的96 KiB全部由下一组覆盖。无需保存完整QKV[128,8192]或Z[128,4096]。

## 6. Conv与Q/K归一化

对当前Qg/Kg/V pair执行：

```text
Depthwise Causal Conv1D，kernel=4
→ SiLU
→ Q/K每行128维L2Norm
→ Q除以sqrt(128)
```

整层共享：

```text
Conv权重[8192,4]＝32 KiB FP8
Conv历史[8192,3]＝24 KiB FP8
```

当前组只访问其Q/K/V通道对应的历史切片。历史随宏块更新，在8个宏块间保留。

## 7. 两个V head依次进入recurrent核心

对head v=2g或2g+1：

```text
Q/K/V：[128,128]
Spre：[128,128] FP32＝64 KiB，从状态池读取
D/T/A/U/Kc/Qd/Kd/Vnew/Y：BF16[128,128]，每个32 KiB
```

执行：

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

六项主要GEMM的理想MAC占用为6×128=768 cycles/head/chunk，但两次三角求解、vector/SFU和依赖气泡必须另计。

Snext先使用工作区，再写回该head在状态池中的64 KiB槽位；不为Snext额外复制完整2 MiB状态池。

当前精度仍需明确：持久状态为FP32，而SA输入为FP8。Kc@Spre和Qd@Spre需要定义状态读取时的FP8/BF16转换或独立BF16计算路径，不能直接忽略。

## 8. Y归一化、Z门控与Yg收集

每个head：

```text
Y[128,128]→RMSNorm→×SiLU(Z[128,128])
→ Yg head[128,128] FP8＝16 KiB
```

两个V head处理后，把两个16 KiB slice写入Yg宏块buffer。16组全部完成后：

```text
Yg[128,32,128]＝Yg[128,4096]＝512 KiB FP8
```

Yg buffer只负责收集当前宏块，不保存完整L=1024的Yg。

## 9. Out投影与Residual

Yg完整后：

```text
Out：Yg[128,4096]×Wout[4096,4096]→[128,4096]
N tile数＝4096/128＝32
每个N tile使用Wout[4096,128]＝512 KiB
K=4096连续流入，每N tile理想4096 cycles
```

仍使用同一组1 MiB权重double buffer。Out每个FP8输出tile为16 KiB，与X对应通道slice做BF16 residual后再量化回FP8。

X的对应通道slice完成residual后即可被新输出覆盖，因此不必额外长期保存另一份512 KiB完整输出。随后进入post-attention RMSNorm和FFN。

## 10. SP=5 MiB一阶容量账目

| 区域 | 容量 |
|---|---:|
| 当前X宏块 | 512 KiB |
| 权重double buffer | 1024 KiB |
| 32个V head的FP32状态池 | 2048 KiB |
| 当前Q/K/V pair | 64 KiB |
| 当前Z pair | 32 KiB |
| Yg宏块收集buffer | 512 KiB |
| BF16中间矩阵/三角求解/输出工作区预留 | 512 KiB |
| b/a当前宏块 | 8 KiB |
| Conv权重＋历史 | 56 KiB |
| **合计** | **4768 KiB＝4.65625 MiB** |

5 MiB＝5120 KiB，因此该逻辑分配还剩约352 KiB。它说明用户的head-group流水有机会在SP=5内成立，但余量不大，尚未计入物理bank碎片化、额外NoC FIFO和突发预取；512 KiB工作区也需要生命周期审计。

该方案不保留完整4 MiB X，也不保留完整8 MiB QKV输出。完整X各宏块按层间checkpoint流式读写，片上始终只有当前512 KiB X宏块。

## 11. 本版关键结论

- Q/K/V pair的16/16/32 KiB分配正确，另加Z pair 32 KiB即可闭合GDN输出。
- 1 MiB权重double buffer可以隐藏每块512 KiB权重的装载，稳态需要64 GB/s/Core。
- 每K组依次生成Q/K/V/Z并立即消费，避免1 MiB QKV宏块和512 KiB Z宏块长期驻留。
- 必须保留2 MiB GDN状态池和512 KiB Yg收集buffer。
- 当前逻辑容量约4.656 MiB/Core，SP=5 MiB可以作为后续精细bank和事件建模的候选，而不是直接宣布物理可行。
