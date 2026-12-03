# P39 — Qwen3.5完整Prefill能量、功率与EDP审计

日期：2026-11-24  
状态：7个P38配置已完成动作级能耗和EDP计算；10组系数敏感性全部完成；7项P39测试通过。结果明确区分动态能耗、SRAM漏电和运行时间收益。

## 1. 本轮回答的问题

P38给出完整Prefill cycles，但尚不能回答：

1. 广播的6.6977倍性能收益能转化为多少能耗收益；
2. full-H消除48 GiB/P-core Downacc流量后，能否抵消192 KiB新增SRAM；
3. 双输入组在同为67 banks时，能量收益来自哪里；
4. NoC、DRAM、MAC和漏电系数变化是否改变配置排序。

P39不重新估算cycles，而是使用P38已审计的事件时间、DRAM/NoC bytes、核心数和物理bank数，并从完整事件图重新统计计算动作和本地SRAM流量。

## 2. 系数与证据等级

| 项目 | 名义值 | 来源与状态 |
|---|---:|---|
| FP8 MAC | 0.22 pJ/MAC | `tvsim/inputs/precision.py`；7nm估计，非硅测；0.17/0.26敏感性 |
| GDN recurrent SA MAC | 0.22 pJ/MAC | 沿用FP8名义proxy，混合精度未校准 |
| FP32 vector | 0.5 pJ/op | Horowitz节点缩放估计；1 pJ敏感性 |
| FP32 exp | 2 pJ/op | 合成SFU估计；4 pJ敏感性 |
| BF16 add/mul/compare | 0.11/0.21/0.067 pJ/op | 用户提供的7nm系数 |
| BF16 exp/recip | 1.05 pJ/op | 用户提供的7nm系数 |
| Narrow conversion | 0.2 pJ/op | 现有proxy，待校准 |
| SRAM read/write | 0.064527/0.112762 pJ/B | 匹配64 KiB、1024-bit bank的CACTI7记录 |
| SRAM leakage | 5.5983 mW/64-KiB bank | 旧物理bank校准；按实际运行时间积分 |
| 3D DRAM read/write | 5.28 pJ/B | VLSI23硅测0.66 pJ/bit低端设计点；7.04敏感性 |
| NoC leaf | 8 pJ/B | 合成估计，待校准；4/16 pJ/B敏感性 |

没有使用INT8 0.077 pJ/MAC冒充FP8，也没有把22nm的0.68 pJ/MAC直接套到7nm。

## 3. 动作与流量账

每核完整Prefill主要计算动作：

```text
线性层/GQA/LM Head FP8 MAC = 7,124,222,476,288
GDN recurrent MAC           = 54,760,833,024
FP32 vector/solver ops      = 7,549,747,200
FP32 exp ops                = 101,449,728
BF16 mul ops                = 1,191,182,336
BF16 exp/recip ops          = 714,407,936
```

本地SRAM流量由P33/P34 job/fixed-bank契约和P38显式端口流量共同计算：

| FFN | Read/core | Write/core | 总流量/core |
|---|---:|---:|---:|
| full-H | 122,685,574 KiB | 64,089,606 KiB | 186,775,180 KiB |
| stream-Downacc | 147,982,470 KiB | 89,124,358 KiB | 237,106,828 KiB |

差值正好为48 GiB/P-core。full-H和stream的计算动作、DRAM及NoC bytes相同，差别为本地SRAM流量、物理bank数和运行时间。

## 4. 名义能量与EDP结果

单核结果对应一个batch，8P结果对应8个batch；同时报告能量/batch和EDP/batch，避免直接比较不同请求数的总能量。

| 配置 | 总能量 J | 能量/batch J | 平均建模功率 W | EDP J·s | EDP/batch J·s |
|---|---:|---:|---:|---:|---:|
| 单核full-H | 2.734 | 2.734 | 2.61 | 2.864 | 2.864 |
| 8P full-H Broadcast | 19.975 | 2.497 | 18.21 | 21.908 | 2.738 |
| 8P full-H Unicast | 40.772 | 5.097 | 5.55 | 299.507 | 37.438 |
| 8P full-H Broadcast 128 GB/s | 19.914 | 2.489 | 18.50 | 21.442 | 2.680 |
| 8P full-H Broadcast双组 | **19.850** | **2.481** | 18.81 | **20.944** | **2.618** |
| 单核stream-Downacc | 2.862 | 2.862 | 1.99 | 4.125 | 4.125 |
| 8P stream-Downacc Broadcast | 20.993 | 2.624 | 14.08 | 31.291 | 3.911 |

当前最佳8P EDP和最佳EDP/batch均为**full-H Broadcast＋双输入组**。

平均建模功率只是`modeled energy / modeled time`，不含所有SoC功率项，不是热签核结果。

## 5. 广播：高功率、低能量、低EDP

8P full-H单输入组：

| 指标 | Unicast | Broadcast | 变化 |
|---|---:|---:|---:|
| 时间 | 7.345900 s | 1.096782 s | −85.07% |
| 能量 | 40.772 J | 19.975 J | **−51.01%** |
| 平均建模功率 | 5.55 W | 18.21 W | 增加 |
| EDP | 299.507 J·s | 21.908 J·s | **−92.69%** |

广播不是通过降低瞬时功率节能，而是显著提高资源利用率并缩短运行时间。

### 5.1 Broadcast名义能量分解

| 分量 | 能量 J | 占比 |
|---|---:|---:|
| 线性层FP8 SA | 12.539 | 62.76% |
| NoC leaf | 3.572 | 17.88% |
| SRAM leakage | 3.291 | 16.47% |
| DRAM read＋write | 0.312 | 1.56% |
| SRAM dynamic | 0.124 | 0.62% |
| GDN recurrent/vector/SFU等 | 约0.137 | 约0.69% |

Unicast的SRAM漏电为22.043 J，Broadcast为3.291 J；广播相对单播的总节能20.797 J中，约18.752 J来自更短时间的P-SRAM漏电，约2.046 J来自DRAM动态读取减少。计算和NoC leaf动态能量基本不变。

因此，在当前模型内，广播能量收益主要来自**缩短漏电积分时间**，其次才是DRAM读取去重。

## 6. full-H：动态SRAM节省小，EDP收益大

相同8P Broadcast、单输入组：

| 指标 | stream-Downacc | full-H | 变化 |
|---|---:|---:|---:|
| 能量 | 20.993 J | 19.975 J | **−4.85%** |
| EDP | 31.291 J·s | 21.908 J·s | **−29.99%** |
| SRAM dynamic | 0.1606 J | 0.1241 J | −0.0365 J |
| SRAM leakage | 4.2724 J | 3.2911 J | −0.9813 J |

full-H消除48 GiB/P-core Downacc读写确实降低了动态SRAM能量，但在0.0645/0.1128 pJ/B系数下，直接动态节省只有36.5 mJ；主要总能量收益来自缩短26.42% cycles后减少的漏电。

所以full-H的核心论据应是：

```text
显著性能/EDP收益 + 小幅能量收益 + 192 KiB额外容量
```

而不是夸大为成比例的总能量下降。

## 7. 双输入组：主要是时间和漏电收益

相对full-H Broadcast单组：

```text
能量降低   0.626%
EDP降低    4.402%
```

两者计算、DRAM、NoC和动态SRAM动作相同，且总容量都为67 banks；能量差全部来自双组缩短3.80% cycles后的漏电积分减少。

零漏电边界下，双组直接能量收益为0，但EDP仍改善。因此双组最稳健的贡献是**无额外full-H容量的性能/EDP优化**，不是独立动态节能机制。

## 8. 系数敏感性

10组情景包括NoC 4/16 pJ/B、DRAM 7.04 pJ/B、FP8 0.17/0.26 pJ/MAC、SRAM动态2倍、FP32 vector/SFU 2倍、SRAM漏电0/2倍。

除漏电极端边界外：

- 广播能量降低范围为46.90%–54.87%；
- full-H相对stream能量降低范围为4.14%–5.62%；
- 所有10组中双组均保持最佳8P EDP；
- 广播、full-H和双组EDP排序不变。

### 零漏电边界

| 对比 | 动态能量收益 |
|---|---:|
| Broadcast vs Unicast | **10.92%** |
| full-H vs stream-Downacc | **0.218%** |
| 双组 vs 单组 | **0%** |

双倍漏电时广播能量收益进一步扩大。由此可见：

- 广播的动态节能不依赖漏电，但名义51%收益高度依赖时间缩短；
- full-H和双组最可靠的结论是性能/EDP，而不是绝对能耗百分比；
- 后续电源门控、bank休眠和其他SoC漏电项必须显式建模，不能默认所有bank全程漏电。

## 9. 128 GB/s与双组的EDP比较

| 配置 | 能量 J | EDP J·s |
|---|---:|---:|
| 64 GB/s单组 | 19.975 | 21.908 |
| 128 GB/s单组 | 19.914 | 21.442 |
| 64 GB/s双组 | **19.850** | **20.944** |

在当前模型下，双组不增加full-H总容量，且能量和EDP均优于单纯将DRAM带宽翻倍。

## 10. 当前论文可用结论与边界

当前可支持：

1. 广播在完整Prefill全局模型中同时降低能量和EDP，但平均功率更高；
2. full-H以192 KiB额外容量获得26.42%时间和约30% EDP收益；
3. 双输入组在67-bank full-H总容量内提供最佳EDP；
4. 动态能量与漏电收益已分开，结论不再只报告DRAM bytes或raw EDP。

不能据此声称：

- 实测芯片能耗或热安全；
- NoC总能耗已闭合——上游multicast hops未建模，8 pJ/B仍是合成参数；
- 所有FP32/FP8/GDN数值路径已校准；
- 包含PHY、clock、DMA控制、compute/NoC漏电和DRAM background/refresh的完整SoC功率；
- Decode TPOT或完整生成序列能耗。

下一步应进入Decode单token事件模型，使用已写回的GDN state和GQA KV，分别评估GEMV权重广播、KV读取、P/D资源利用和TPOT；Prefill能耗系数敏感性应保留为论文限制与校准表。

## 11. 可复算工件与验证

- 动作/能量模型：`model_validation/runners/tvsim2_qwen35/qwen35_prefill_energy.py`
- P39 runner：`model_validation/runners/tvsim2_qwen35/run_qwen35_prefill_energy.py`
- 结果：`model_validation/evidence/tvsim2_qwen35/qwen35_prefill_energy/qwen35_prefill_energy_v1.json`
- 测试：`simulator_tests/tvsim2_qwen35/unit/test_qwen35_prefill_energy.py`

```bash
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_prefill_energy
python -m pytest simulator_tests/tvsim2_qwen35/unit/test_qwen35_prefill_energy.py -q
```

验证覆盖：MAC/vector动作数、本地SRAM流量48 GiB差值、能量分解求和、漏电时间积分、EDP恒等式、batch归一化、零漏电边界及10组敏感性排序。
