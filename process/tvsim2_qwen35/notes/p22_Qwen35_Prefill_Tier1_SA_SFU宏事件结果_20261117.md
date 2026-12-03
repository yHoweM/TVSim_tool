# P22 — Qwen3.5 Prefill Tier-1 SA/Softmax/SFU宏事件结果

日期：2026-11-17

> **后续审计：**下文0.958914 s是P22原始Tier-1结果，GDN主GEMM仍按单个128-token宏块估算。P24按固定版本的Qwen3.5参考fallback（默认c=64）重算后，当前c=64参考重基线为0.972923 s；它仍未计入三角求解、FP32运算能耗和内存反压。详见[P24](p24_Qwen35_GDN_chunk64语义与Tier1重基线_20261117.md)及独立JSON结果。

## 1. 本轮新增模型

在P21的理想MAC模型之上，新增：

```text
SA：每次连续GEMM调用为K+M+N-2 cycles，fill/drain只发生一次
Vector：512 BF16 elements/cycle，II=1，2-cycle基础延迟
SFU：512 elements/cycle，II=1，5-cycle流水
Online softmax：串行proxy为245 cycles/Q head/KV tile
FFN SiLU＋乘法：6816 cycles/宏块
```

模型同时保留理想MAC与Tier-1宏周期，结果JSON升级为`tvsim.qwen35_prefill_sram_dse.v2`。

## 2. Prefill时间结果

| 模型 | 总关键路径cycles | TTFT |
|---|---:|---:|
| Tier 0，纯MAC | 440,872,960 | 0.881746 s |
| Tier 1，fill/drain＋online softmax＋FFN SiLU | 479,457,202 | **0.958914 s** |

当前Tier 1比纯MAC下界增加约8.76%。它仍未计入GDN三角求解、GDN vector/SFU、DRAM效率和NoC/SRAM反压，因此不是最终TTFT。

## 3. FFN两种Down流水的宏周期差异

| SP=4时FFN方案 | Tier-1 TTFT |
|---|---:|
| 完整H驻留，Down K=12288连续流动 | **0.958914 s** |
| H逐tile、32个外部Downacc，反复短K=128调用 | 1.354260 s |

差异来自32层×8宏块共256次FFN调用。完整H方案避免每个H/Down N tile都重新fill/drain，在当前SA波前proxy下将总Tier-1 TTFT降低约29.2%。这与P19关于“完整H减少192 MiB/宏块Downacc读写”的能耗优势方向一致。

## 4. SP=4/5/6/8能耗复核

以下采用完整H方案、0.22 pJ/MAC、5.28 pJ/B和CACTI漏电敏感性；能量仍只含MAC、DRAM和P-SRAM漏电。

| SP | 理想TTFT | Tier-1 TTFT | Tier-1部分能量 | 相对SP4 |
|---:|---:|---:|---:|---:|
| 4 MiB/Core | 0.881746 s | 0.958914 s | **17.779 J** | 0 |
| 5 MiB/Core | 0.881746 s | 0.958914 s | 18.464 J | +0.684 J |
| 6 MiB/Core | 0.881746 s | 0.958914 s | 19.148 J | +1.369 J |
| 8 MiB/Core | 0.881746 s | 0.958914 s | 20.518 J | +2.739 J |

SP=5/6仍只减少少量X checkpoint DRAM流量，Tier-1时间没有变化，因此更长宏周期进一步放大新增漏电，SP=4依然最优。

## 5. 证据与验证

- 实现：`tvsim/targets/qwen35.py`；
- runner：`model_validation/runners/tvsim2_qwen35/run_qwen35_prefill_sram_dse.py`；
- 结果：`model_validation/evidence/tvsim2_qwen35/qwen35_prefill_sram_dse/qwen35_prefill_sram_dse.json`；
- 测试：`simulator_tests/tvsim2_qwen35/unit/test_qwen35_prefill_sram_dse.py`，**9项全部通过**。

复现：

```bash
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_prefill_sram_dse
python -m pytest simulator_tests/tvsim2_qwen35/unit/test_qwen35_prefill_sram_dse.py -q
```

## 6. 下一步边界

当前结果已足够用于SP和FFN流水的第一轮筛选，但还不能作为最终论文TTFT。后续优先补：

1. GDN blocked triangular solve和GDN vector/SFU；
2. DRAM有效带宽、固定延迟与SRAM/NoC反压；
3. SRAM/NoC动态和vector/SFU能耗；
4. 仅对Tier-1筛出的配置运行完整事件验证。
