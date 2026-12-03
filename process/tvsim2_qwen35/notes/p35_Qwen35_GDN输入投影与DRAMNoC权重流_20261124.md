# P35 — Qwen3.5 GDN输入投影与DRAM/NoC权重流统一时间线

日期：2026-11-24  
状态：QKV/Z/b/a与Out线性投影、X装载、本地bank读写及保守DRAM/NoC/DMA流已接入同一离散事件调度；12个主配置全部完成回放；37项Hybrid3D测试通过。

## 1. 本轮回答的问题

P34仍假定每个chunk的Q/K/V/Z和beta/decay输入已经就绪，Out权重也只计算本地SRAM读取。P35检查：

1. Q/K/V/Z与打包b/a投影如何接到16个chunk、32个V head的递归DAG；
2. 单份或双份96 KiB Q/K/V/Z group buffer如何影响投影—递归重叠；
3. 每个512 KiB FP8权重tile的DRAM/NoC装载和本地bank refill能否隐藏在4,350-cycle SA服务内；
4. P34的SP=4 MiB、六-bank/job映射在输入路径加入后是否仍然成立。

固定比较点仍为单P核、单GDN层、1,024 tokens、8个128-token宏块、16个c=64 chunks、32个V heads、双job＋2个raw-QK。所有主结果以cycles报告。

## 2. 输入投影与依赖契约

### 2.1 每宏块的线性投影

每个128-token宏块先装载：

```text
X[128,4096] FP8 = 512 KiB
```

打包b/a只计算一次，而不是每个head group重复计算：

```text
X[128,4096] × Wba[4096,64] → b/a[128,64]
权重 = 256 KiB；输出 = 8 KiB
SA proxy = 4096 + 128 + 64 - 2 = 4,286 cycles
```

之后对16个K/Q head group分别执行六次投影：

```text
Q： X[128,4096] × WQ[4096,128]
K： X[128,4096] × WK[4096,128]
V0/V1：两次独立N=128投影
Z0/Z1：两次独立N=128投影
```

每个N=128投影：

```text
权重 = 512 KiB FP8
输出 = 16 KiB FP8
SA proxy = 4096 + 128 + 128 - 2 = 4,350 cycles
```

因此每宏块有96次Q/K/V/Z投影和1次b/a投影；整层共768次输入tile投影、8次b/a投影和256次Out projection。

### 2.2 递归输入不再假定t=0就绪

新增依赖包括：

- `QK_g,c <- Q/K projection`；
- `KVscale_h,c <- V projection + BAProj`；
- `QdKd_h,c <- Q/K projection + BAProj`；
- `Adecay_h,c <- BAProj`；
- `OutputAdd_h,c <- Z projection`；
- `XLoad_m <- 前一宏块全部32个OutResidual`，防止覆盖仍要做residual的X。

depthwise convolution、Q/K normalization、beta/decay SFU生成和部分精度转换仍未形成经过验证的生产kernel；它们保留在宏代理或未校准操作中。本轮闭合的是线性投影及数据到达依赖，不宣称完整GDN数值kernel已闭合。

### 2.3 单/双group buffer复用

一个group的Q/K/V/Z输出合计：

```text
Q 16 + K 16 + V pair 32 + Z pair 32 = 96 KiB
```

buffer保守保留到该group两个V head、两个c=64 chunk的`OutputAdd`全部完成：

- 单buffer：group g+1的全部Q/K/V/Z投影等待group g释放；
- 双buffer：group g+2等待group g释放，可让下一组投影与当前组递归竞争/重叠；
- b/a使用独立8 KiB区域，不占Q/K/V/Z group slot。

这里的收益不是减少MAC，而是减少buffer复用造成的依赖串行化。

## 3. 物理地址与容量

### 3.1 单group：SP=4 MiB仍可回放

第一个group slot使用P34已有weight/control区域：

| 数据 | Bank/offset | 容量 |
|---|---|---:|
| Q/K/V pair | bank 49的0/16/32/48 KiB | 64 KiB |
| Z pair | bank 50的0/16 KiB | 32 KiB |
| 权重K-slice、b/a及conv剩余区域 | bank 48及bank 50余量 | 96 KiB |

P34的64-bank映射不变：32个state bank、8个X bank、8个Yg bank、3个weight/control bank、12个双job bank、1个QK/Out bank。单group的12个主配置没有死锁，实测job地址峰值仍为321 KiB/job。

### 3.2 双group：需要66 banks，不是SP=4候选

第二个slot使用：

```text
bank 64：Q/K/V pair 64 KiB
bank 65：Z pair 32 KiB，另32 KiB为碎片
```

因此双group增加2个物理bank，即：

```text
66 banks × 64 KiB = 4,224 KiB = 4.125 MiB
```

新增逻辑数据只有96 KiB，但物理容量增加128 KiB。该点不能与单group的4 MiB结果直接拼成同一芯片配置。weight-slice区域兼作refill流缓冲；本轮没有声称另有完整bank可分配给独立NoC FIFO。

## 4. DRAM/NoC/DMA与本地端口模型

基线参数：

```text
频率 = 500 MHz
DRAM持续带宽 = 64 GB/s/P-core = 128 B/cycle
NoC = 2,048 bit/cycle = 256 B/cycle
DMA = 256 B/cycle
SRAM bank port = 1,024 bit/cycle = 128 B/cycle
```

对一个512 KiB权重tile：

| 服务项 | cycles |
|---|---:|
| DRAM @128 B/cycle | 4,096 |
| NoC @256 B/cycle | 2,048 |
| 本地512 KiB读＋512 KiB refill写，1RW | 8,192 |
| 本地读写，1R1W | 4,096 |
| SA N=128投影 | 4,350 |

统一操作服务为：

```text
service = max(SA proxy, DRAM transfer, NoC transfer, DMA transfer,
              每个相关本地bank的port service)
```

所有相关bank与外部资源在完整宏操作service内被占用。这是保守的操作级模型，不是逐beat总线或命令级DRAM；它可以暴露端口/带宽瓶颈，但不能替代Ramulator、NoC路由或RTL。

## 5. 全量回放结果

### 5.1 单/双group与端口扫描

| FP32 lanes | 端口 | Group | 层makespan cycles | 双group相对单组降低 |
|---:|---|---:|---:|---:|
| 128 | 1RW | 1 | 11,492,336 | — |
| 128 | 1RW | 2 | 9,873,776 | 14.08% |
| 128 | 1R1W | 1 | 7,629,936 | — |
| 128 | 1R1W | 2 | 6,718,408 | 11.95% |
| 256 | 1RW | 1 | 10,828,784 | — |
| 256 | 1RW | 2 | 9,832,304 | 9.20% |
| 256 | 1R1W | 1 | 6,593,904 | — |
| 256 | 1R1W | 2 | **5,725,704** | **13.17%** |
| 512 | 1RW | 1 | 10,551,792 | — |
| 512 | 1RW | 2 | 9,814,992 | 6.98% |
| 512 | 1R1W | 1 | 6,322,672 | — |
| 512 | 1R1W | 2 | **5,708,752** | **9.71%** |

双group收益为6.98%–14.08%，但需要额外128 KiB物理容量。它证明group buffer生命周期会影响makespan；尚不能据此宣称双group在完整芯片面积/能耗DSE中优于单group。

1RW与1R1W的差距远大于vector lane扩展收益。以256 lanes、双group为例：

```text
1RW：  9,832,304 cycles
1R1W： 5,725,704 cycles
```

原因是1RW下512 KiB权重读＋refill写需要8,192 cycles，无法藏入4,350-cycle SA服务。继续增加vector lanes几乎不能消除这个权重端口瓶颈。

### 5.2 DRAM带宽敏感性

固定256 FP32 lanes、1R1W、双group：

| 每P核持续DRAM带宽 | 层makespan cycles | 相对64 GB/s |
|---:|---:|---:|
| 32 GB/s | 9,692,680 | +69.28% |
| 64 GB/s | 5,725,704 | 基线 |
| 128 GB/s | 5,709,320 | −0.028% |

当前保守宏模型中，64 GB/s/core已基本覆盖每tile 4,096-cycle的DRAM传输需求；提升到128 GB/s几乎没有收益。32 GB/s使单个512 KiB权重tile传输增至8,192 cycles，成为主要服务瓶颈。

这不是最终DRAM通道冻结结论：跨宏块权重驻留、跨P核广播、真实channel仲裁、刷新与读写切换都可能改变带宽需求。

### 5.3 P24部分路径替换

P35同时替换P24中旧递归、旧输入投影和旧Out投影，而不是只替换递归：

```text
旧递归 = 878,592 cycles/layer
旧输入投影 = 3,375,088 cycles/layer
旧Out投影 = 1,113,600 cycles/layer
```

以256 lanes、1R1W为例：

| 配置 | 替换后的P24部分路径cycles | @500 MHz |
|---|---:|---:|
| 单group | 515,900,338 | 1.031801 s |
| 双group | 495,063,538 | 0.990127 s |

这些值仍含序列化GQA/FFN宏背景，不是最终TTFT。它们只说明新输入/外部存储事件加入后，原有部分路径没有被低估成不变。

## 6. 外部流量账目

当前数据流每个宏块重新流式读取权重，不提前计入跨宏块驻留或跨P核广播收益。单P核、单GDN层外部读取为：

| 流量 | KiB/layer | MiB/layer |
|---|---:|---:|
| Q/K/V/Z权重 | 393,216 | 384 |
| b/a权重 | 2,048 | 2 |
| Out权重 | 131,072 | 128 |
| X宏块装载 | 4,096 | 4 |
| **合计** | **530,432** | **518** |

其中权重合计514 MiB/layer。按原始bytes和128 B/cycle计算，DRAM传输需求下界为4,243,456 cycles/layer；事件结果中的资源busy还包含保守的完整操作持有时间，两者不能混为物理总线精确占用。

## 7. 本轮暴露并修复的K生命周期错误

新投影依赖改变了ready顺序，触发旧代码中一个此前被事件顺序掩盖的问题：

```text
K同时被KVscale和QdKd读取；
旧last_use在QdKd完成时同时释放Q/K；
若QdKd先于KVscale，后续KVscale便找不到input:K。
```

修复后Q仍在QdKd后释放，V在KVscale后释放，K必须等两个consumer都完成才释放。旧P34回归cycles保持不变，新事件顺序可以完成回放。这说明统一事件模型不仅增加周期项目，也在验证原容量账目的隐含顺序假设。

## 8. 结论边界与下一步

当前可以支持：

- 单group、4 MiB、六-bank/job在本轮契约下可回放；
- 双group能减少依赖串行化，但物理容量为4.125 MiB；
- 64 GB/s/core是当前权重流情景的明显带宽拐点；
- 1RW weight bank是主要瓶颈之一，1R1W可将权重refill藏在SA服务内；
- 当前518 MiB/layer外部流量必须成为后续权重驻留/广播DSE的基线。

仍不能声称：

- 已得到完整Prefill TTFT或Decode TPOT；
- 已完成命令级DRAM、真实NoC路由/FIFO或RTL验证；
- 已验证GDN混合精度数值正确性；
- 已得到完整芯片能耗、面积、热或最终P/D架构。

下一步优先做**跨宏块权重驻留与跨P核广播DSE**：以518 MiB/layer为无复用基线，联合比较单/双group、权重驻留容量、DRAM流量和makespan；随后再把GQA/FFN提升到同等级事件模型。若先做这些优化，必须重跑本轮64 GB/s拐点，不能沿用为最终结论。

## 9. 可复算工件与验证

- 输入路径与地址：`model_validation/runners/tvsim2_qwen35/gdn_input_path.py`
- P35 runner：`model_validation/runners/tvsim2_qwen35/run_qwen35_gdn_input_projection.py`
- 联合调度：`model_validation/runners/tvsim2_qwen35/run_qwen35_gdn_intermediate_backpressure.py`
- 结果：`model_validation/evidence/tvsim2_qwen35/qwen35_gdn_input_projection/qwen35_gdn_input_projection_v1.json`
- 测试：`simulator_tests/tvsim2_qwen35/unit/test_qwen35_gdn_input_projection.py`

```bash
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_gdn_input_projection
python -m pytest simulator_tests/tvsim2_qwen35/unit -q
```

验证结果：12个主配置全部完成，2个额外带宽敏感性点完成；**37项Hybrid3D测试全部通过**。旧P34精确cycles测试继续通过。
