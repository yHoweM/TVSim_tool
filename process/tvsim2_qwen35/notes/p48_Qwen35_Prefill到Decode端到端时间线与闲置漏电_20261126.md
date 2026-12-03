# P48 — Qwen3.5-9B Prefill→Decode端到端时间线与闲置漏电

日期：2026-11-26  
状态：完成B=8、Lin=1024、history=1024首个cached Decode step的D4/D8与同硬件P-only对照；组合P38/P39 Prefill和P47 Decode审计结果，加入Prefill期间D闲置、Decode期间P/D闲置SRAM及D-tree静态漏电。新增4项回归，完整129项Hybrid3D测试及16项ASAP7相关测试通过。

## 1. 目标与边界

此前P47只比较Decode单步，P39只比较Prefill，无法回答：完整请求经过Prefill后，D核收益在端到端时间线上还剩多少，以及D核在Prefill期间的闲置漏电会抵消多少收益。

本轮建立：

```text
t=0 → 8P Prefill → 第一个token边界 → 首个cached Decode → 第二个token边界
```

这是**单请求、顺序阶段的审计结果组合**，不是合并后的操作级事件DAG，也不是多请求混合Prefill/Decode调度。只包含一个Decode step，不能报告完整Lout、平均TPOT、吞吐或尾延迟。

## 2. 固定Workload与硬件

- Workload：B=8、Lin=1024；Decode history=1024、一步。
- Prefill：8P、full-H、双输入组、Broadcast 64 GB/s，P38/P39结果。
- D候选：D4/T16或D8/T16；1RW本地bank、7-cycle II=1 ASAP7 D-tree、P47共享激活producer路径。
- P-only基线：同一8P+D4或8P+D8硬件，Decode仍使用8P Broadcast 64 GB/s；D核闲置漏电计入，保证同硬件公平比较。

## 3. 能量口径

### D-tree Decode

```text
Etotal = E_P39_prefill
       + P_D_idle × t_prefill
       + E_P47_decode_with_8P_idle_SRAM
```

P47的D能量已经包含D SRAM和D-tree静态漏电，因此Decode期间不再重复添加D idle。

### 同硬件P-only Decode

```text
Etotal = E_P39_prefill + E_P42_decode
       + P_D_idle × (t_prefill + t_decode)
```

其中：

```text
P_D_idle = D总banks × 5.5983 mW + 总trees × 5.423451967 µW
```

D4的Prefill/Decode闲置能量分别为0.283893/0.038332 J；D8为0.307887/0.041572 J。只包含SRAM和D-tree静态漏电，不包括SA/vector/SFU/clock/NoC闲置功率。

## 4. 四行端到端结果

| 硬件与Decode方式 | Prefill cycles | Decode cycles | 总cycles | 总能量 | 总EDP |
|---|---:|---:|---:|---:|---:|
| 8P+D4，P-only | 527,554,089 | 71,232,137 | **598,786,226** | 21.129434 J | 25.304029 J·s |
| 8P+D4，D-tree | 527,554,089 | 74,751,543 | 602,305,632 | **20.760503 J** | 25.008336 J·s |
| 8P+D8，P-only | 527,554,089 | 71,232,137 | **598,786,226** | 21.156668 J | 25.336642 J·s |
| 8P+D8，D-tree | 527,554,089 | **72,408,081** | 599,962,170 | 20.772465 J | **24.925386 J·s** |

500 MHz下，TTFT proxy均为1.055108 s；P-only/D4/D8首步Decode分别为0.142464/0.149503/0.144816 s。这里的时间只是模型结果，不是实测TTFT/TPOT。

## 5. 与同硬件P-only相比

| 配置 | Decode周期变化 | 总周期变化 | 总能量降低 | 总EDP降低 |
|---|---:|---:|---:|---:|
| 8P+D4 D-tree | +4.941% | +0.588%（变慢） | 1.746% | 1.169% |
| 8P+D8 D-tree | +1.651% | +0.196%（变慢） | **1.816%** | **1.623%** |

核心判断：

1. **D-tree在该端到端点是能效优化，不是延迟优化。**D4/D8总cycles都略高于同硬件P-only。
2. **Prefill主导使Decode单步收益被显著摊薄。**P47中D8的Decode含闲置EDP降低约34.7%，但到Prefill＋一步Decode总EDP只降低1.623%。
3. **D4仍是总能量最低点，D8仍是总EDP最低点。**D4总能量略低于D8，因为D8在Prefill期间多付约0.024 J D闲置能量。
4. **不能由单步结果外推完整Lout。**更多Decode steps会改变Prefill摊薄和D闲置积分，必须逐步或经审计的序列模型重算，不能直接乘当前TPOT。

## 6. 实现与复现

新增：

- `model_validation/runners/tvsim2_qwen35/run_qwen35_prefill_decode.py`
- `simulator_tests/tvsim2_qwen35/unit/test_qwen35_prefill_decode.py`
- `model_validation/evidence/tvsim2_qwen35/qwen35_prefill_decode/qwen35_prefill_decode_v1.json`

复现：

```bash
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_prefill_decode
python -m pytest simulator_tests/tvsim2_qwen35/unit/test_qwen35_prefill_decode.py -q
python -m pytest simulator_tests/tvsim2_qwen35/unit -q
```

## 7. 尚未闭合的限制

- 阶段组合不是操作级合并DAG；单请求内假设Prefill/Decode不重叠，多请求混合服务未实现。
- 仅首步Decode，没有完整Lout、平均TPOT、吞吐和尾延迟。
- P/D闲置只含SRAM和D-tree静态漏电，不含SA/vector/SFU/clock/NoC或power-gating收益。
- Prefill使用P38/P39的1R1W P核端口；D侧使用1RW，二者是不同物理核心类型，不应误写成同一bank。
- 所有能量、EDP和时间均为模型proxy，不是硅测或物理签核。

下一步应优先建立**完整Lout序列模型**，用若干真实D4/D8事件点约束history增长，再积分平均TPOT和端到端能量；之后才适合研究多请求Prefill/Decode混合调度。
