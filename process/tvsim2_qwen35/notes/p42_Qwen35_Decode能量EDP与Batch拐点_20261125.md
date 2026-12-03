# P42 — Qwen3.5-9B Decode动作级能量、EDP与Batch拐点

日期：2026-11-25  
状态：完成P40五个Decode全局配置和P41十五个负载点的能量/EDP评估，共20个主结果、200组敏感性结果。能量分解、EDP、batch归一化、零漏电边界和B4拐点均已回归验证。

## 1. 模型边界

能量输入为P40/P41实际事件cycles和审计后的DRAM/NoC bytes；计算动作与本地SRAM bytes由同一Decode图重新生成。online softmax的Oacc rescale已补齐每head/tile 256个BF16元素的读写，P40/P41事件证据也已同步重建。

主要系数沿用P39：

- FP8 MAC 0.22 pJ；GDN recurrence暂用同一未校准proxy；
- FP32 vector 0.5 pJ/op、exp 2 pJ/op；
- BF16 add/mul/compare 0.11/0.21/0.067 pJ/op，exp/recip 1.05 pJ/op；
- 64 KiB bank动态读/写0.064527/0.112762 pJ/B，漏电5.5983 mW/bank；
- 3D DRAM 5.28 pJ/B；NoC leaf 8 pJ/B，属于合成估计。

每核按P38/P39主候选的67个物理bank计算漏电。Decode动态使用的bank更少，但不假设其余bank已power-gate。能量是单Decode step的动作级估计，不是实测功耗或全Lout能耗。

## 2. P40：广播、带宽和FIFO能量

| 配置 | cycles | 能量 | 平均建模功率 | EDP |
|---|---:|---:|---:|---:|
| 单核B=1 Broadcast 64 GB/s | 66,763,953 | 0.160277 J | 1.200 W | 0.021401 J·s |
| 8P Broadcast 64 GB/s | 71,232,137 | **0.957547 J** | 6.721 W | **0.136416 J·s** |
| 8P Unicast 64 GB/s | 459,782,369 | 3.545091 J | 3.855 W | 3.259941 J·s |
| 8P Broadcast 128 GB/s | 68,049,033 | **0.938444 J** | 6.895 W | **0.127720 J·s** |
| 8P Broadcast 64 GB/s、16 KiB FIFO | 131,569,297 | 1.319653 J | 5.015 W | 0.347252 J·s |

### 2.1 广播

```text
能量降低：72.9895%
EDP降低：95.8154%
零漏电时能量降低：32.5426%
```

广播同时减少DRAM权重读取和缩短时间，因此既降低动态能耗，也显著降低积分漏电。平均建模功率从3.855升至6.721 W，因为执行时间缩短约6.45倍；节能不能解释为功率下降。

### 2.2 带宽与FIFO

128 GB/s Broadcast的能量和EDP均低于64 GB/s，且在10组系数敏感性下始终是P40 8P最低EDP点。收益主要来自更短执行时间和较低漏电，动态流量不变。

16 KiB单槽相对32 KiB双槽：

```text
能量增加37.8160%
EDP = 0.347252 vs 0.136416 J·s
```

说明Decode GEMV下双槽权重流不仅重要于cycles，也显著影响漏电和EDP。

## 3. P40主点能量分解

8P Broadcast 64 GB/s、history=1024：

| 部分 | 能量占比 |
|---|---:|
| NoC leaf | **47.888%** |
| SRAM漏电 | **44.644%** |
| DRAM读写 | 4.902% |
| SRAM动态读写 | 1.081% |
| 其余计算/vector/SFU | 约1.485% |

其中body权重NoC能耗为0.442784 J，是最大的单项。GQA历史KV读取和对应NoC传输合计仅0.001783 J，占0.1863%。因此当前系数下，优化优先级应是权重NoC交付、执行时间和SRAM漏电，而不是只关注KV容量。

NoC上游multicast、PHY、clock、DMA控制、compute/NoC漏电和DRAM background/refresh尚未计入，以上比例不是全SoC功率分解。

## 4. P41：B4的batch归一化EDP拐点

Lin=1024首个cached Decode：

| B | 总能量 | 能量/batch | 总EDP | EDP/batch |
|---:|---:|---:|---:|---:|
| 1 | 0.160277 J | 0.160277 J | 0.021401 J·s | 0.021401 J·s |
| 2 | 0.270938 J | 0.135469 J | 0.036395 J·s | 0.018197 J·s |
| 4 | 0.494097 J | 0.123524 J | 0.067174 J·s | **0.016794 J·s** |
| 8 | 0.957547 J | **0.119693 J** | 0.136416 J·s | 0.017052 J·s |

两个指标不能混为一谈：

- B8能量/batch比B4低3.101%，因为body广播和完整词表工作在更多batch上摊薄；
- B4的EDP/batch比B8低1.516%，因为B8的额外同步、私有流量和执行时间使漏电—延迟乘积回升。

10组系数下：

```text
9组：B4具有最低EDP/batch
零漏电：B8具有最低EDP/batch
```

所以B4是**包含SRAM漏电时的当前P-only EDP拐点**，不是最终服务batch或最优芯片结论；若采用bank power-gating、不同NoC系数或D核，拐点需要重新评估。

## 5. 上下文增长：KV传输能耗翻倍，总能量仅小增

B=8、Lin=1024：

| 阶段 | 能量 | EDP | KV传输能量占比 |
|---|---:|---:|---:|
| 首步 | 0.957547 J | 0.136416 J·s | 0.1863% |
| Lout=256末步 | 0.959591 J | 0.137206 J·s | — |
| Lout=512末步 | 0.961653 J | 0.138005 J·s | — |
| Lout=1024末步 | 0.965777 J | 0.139610 J·s | 0.3689% |

首步到Lout=1024末步：

```text
KV传输能量：+99.7460%
总能量：     +0.8595%
EDP：        +2.3410%
```

这与P41的cycles结论一致：在当前P-only、广播、约2K上下文和给定系数下，固定权重NoC/DRAM和漏电仍占主导。不能外推到8K上下文、D核、权重驻留或其他能耗系数。

## 6. 实现、复现与验证

新增：

- `model_validation/runners/tvsim2_qwen35/qwen35_decode_energy.py`
- `model_validation/runners/tvsim2_qwen35/run_qwen35_decode_energy.py`
- `simulator_tests/tvsim2_qwen35/unit/test_qwen35_decode_energy.py`
- `model_validation/evidence/tvsim2_qwen35/qwen35_decode_energy/qwen35_decode_energy_v1.json`

复现：

```bash
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_decode_global
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_decode_workload_sweep
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_decode_energy
python -m pytest simulator_tests/tvsim2_qwen35/unit -q
```

P42完成时83项Hybrid3D测试全部通过；P43扩展后当前94项全部通过。测试覆盖动作/MAC恒等式、Oacc本地流量、20行能量分解、200行敏感性、EDP/batch归一化、广播/FIFO结论、B4拐点、零漏电边界和KV能耗增长。

## 7. 下一步

1. 在相同B/Lin/Lout和能量系数下引入D-tree/GEMV候选，对比P-only与P/D的cycles、能量、EDP和核心闲置。
2. 显式扫描bank power-gating和NoC leaf系数，检验B4/B8拐点是否移动。
3. 若需完整Lout能量和平均TPOT，建立逐step可复用周期/能量模型或全step回放，不能用首末点线性插值代替。
4. 数值精度、生产kernel、命令级DRAM、逐link NoC和混合Prefill/Decode仍未闭合。
