# TVSim2.0 当前候选与 logic die 面积口径

Title: **TVSim2.0: A Thermal-Aware Vertical Simulation Framework for Design Space Exploration of Memory-Stacked Edge Accelerators**

本文档只汇总当前已扫描空间的模型结果，不构成全局最优、硅测或签核结论。

## P63 候选对比（mixed 负载）

| 候选 | 角色 | P+D内容面积 mm² | 能量/token J | EDP J·s | p95 TPOT cycles | 吞吐 token/s |
|---|---|---:|---:|---:|---:|---:|
| P1/SA1/D4/T8 | 最小P+D面积 | 9.387305 | 0.035126316 | 193427.873 | 299755794 | 48.747620 |
| P1/SA2/D8/T16 | 最低EDP（当前账目） | 15.083911 | 0.035204936 | 188314.016 | 290583503 | 50.183483 |
| P4/SA1/D8/T16 | 均衡主候选 | 33.542707 | 0.054824121 | 273915.229 | 290527092 | 53.727345 |
| P8/SA1/D4/T8 | P-only面积对照 | 62.519163 | 0.129543770 | 630263.199 | 285826110 | 55.173999 |
| P8/SA2/D4/T8 | 最高吞吐/最低p95 TPOT | 97.015163 | 0.129506097 | 629679.353 | 285811518 | 55.209097 |

P63网格中的均衡候选为 **P4/SA1/D8/T16固定PD**，低面积点为 **P1/SA1/D4/T8固定PD**。P66进一步扩展D核数量；统一P63/P66的Top8及外部control见 `process/tvsim2_qwen35/notes/p67_Qwen35_统一Top8_Pareto粗筛_20261202.md`。

## P66：D4/D8/D12/D16扩展对照

固定P4/SA1、每核T16@64-lane。下表均为mixed负载、固定PD＋Prefill优先：

| 配置 | 总核数 | P+D面积 mm² | 能量/token J | EDP J·s | p95 TPOT cycles | 吞吐 token/s |
|---|---:|---:|---:|---:|---:|---:|
| P4/D4/T16 | 8 | 32.435812 | 0.055441850 | 285757.293 | 299952076 | 52.081114 |
| P4/D8/T16 | 12 | 33.542707 | 0.054824121 | 273915.229 | 290527092 | 53.727345 |
| P4/D12/T16 | 16 | 34.649603 | 0.055035160 | 273242.185 | 288646846 | 54.067011 |
| P4/D16/T16 | 20 | 35.756498 | 0.055252080 | 272675.295 | 286867407 | 54.392963 |

D8在short/mixed/long中均保持最低能量/token；D16取得最低EDP、最低p95 TPOT和最高吞吐，但相对D8的mixed EDP仅降低0.4527%，能量和P+D面积分别增加0.7806%和6.5999%。D12对应P4+D12=16核，但能量和EDP均非全局最佳；它只是布局规则性折中候选，不能预设为最优。

D12/D16各使用17个真实事件锚点和2个held-out中点；最大周期/能量插值误差为0.002386%/0.000618%，D8/T16复现P62误差为0。

## P65：P/D SRAM容量与驻留

- P侧67→123 bank/core启用完整X跨层驻留，DRAM减少1.8024%、周期改善1.5952%，但能量增加12.3343%、EDP增加10.5705%、P面积增加16.2289%。
- D8缓存全部24层GDN状态只减少9.1680% DRAM并提速9.7732%，但能量增加291.4669%、EDP增加256.6142%。
- 中间容量若不改变驻留图，只计面积/漏电敏感性，不虚构性能收益。本轮能量、EDP和面积均支持最小可行容量，不存在能效意义上的扩容knee。
- D结果为h=1024暖缓存单步proxy，不含首次填充、完整Lout、多请求QoS或KV全历史驻留。

## 面积边界：撤销82.232 mm²固定加法

目前严格可审计的是 **P+D内容面积**，不是完整logic die。历史 `NoC 12.7 + HB 1.192 + MC 40 + PCIe 8.34 + DMA/P&R 20 = 82.232 mm²` 混合了旧16核、128通道、8.192 TB/s配置和任意预留，不再用于当前候选的整die估算或DSE筛选。

最严重的不一致是：当前事件模型使用共享128 B/cycle，即500 MHz下64 GB/s；旧MC/HB面积却对应128×64 GB/s=8.192 TB/s。NoC也混用了不同的link位宽、核数和频率。82.232既可能高估旧通道资源，又遗漏PHY、时钟和真实P&R，不能称为保守上界。

每个DRAM die为32 Gb、目标密度0.2–0.4 Gb/mm²时，DRAM/stack outline为80–160 mm²。`F_stack=max(A_logic,A_DRAM)`；logic低于80 mm²无需人为填满，高于160 mm²才在当前对齐outline假设下不可行。机械package substrate footprint另记，不用于计算DRAM die密度。

| 候选 | P+D内容面积 mm² | 距160 mm²的uncore＋白空间预算 mm² |
|---|---:|---:|
| P1/SA1/D4/T8 | 9.387305 | 150.612695 |
| P4/SA1/D8/T16 | 33.542707 | 126.457293 |
| P8/SA2/D4/T8 | 97.015163 | 62.984837 |

这些只是预算余额，不是面积可行性证明。后续按NoC端点/拓扑、MC/PHY通道、DMA、可选PCIe和显式whitespace重估，并做low/nominal/high鲁棒可行性分析。

## P64 第二权重 bank 的结果

| P核 | SA2加速（1 bank） | SA2加速（2 banks） | 第二bank加速（SA2） | Decode第二bank加速 |
|---:|---:|---:|---:|---:|
| P1 | 1.044709× | 1.045905× | 1.001251× | 1.000000× |
| P4 | 1.044062× | 1.045239× | 1.001232× | 1.000000× |
| P8 | 1.043167× | 1.044320× | 1.001207× | 1.000000× |

第二权重bank的Decode加速为1.0，Prefill在SA2下也只约0.12%。P64是24点机制级事件扫描，不是完整服务QoS实验。

## 图件与源数据

- `process/tvsim2_qwen35/figures/candidates/tvsim2_candidate_pareto.{png,svg,pdf}`
- `process/tvsim2_qwen35/figures/candidates/tvsim2_candidate_area_breakdown.{png,svg,pdf}`
- `model_validation/evidence/tvsim2_qwen35/tvsim2_candidate_summary/candidate_metrics.csv`
- P65：`process/tvsim2_qwen35/notes/p65_Qwen35_PD_SRAM容量驻留DSE_20261202.md`
- P66：`model_validation/evidence/tvsim2_qwen35/qwen35_dcore_extended_dse/qwen35_dcore_extended_dse_v1.json`
- 统一Top8：`process/tvsim2_qwen35/notes/p67_Qwen35_统一Top8_Pareto粗筛_20261202.md`
- 粗细排序：`process/tvsim2_qwen35/notes/p68_Qwen35_Top8粗细Decode排序校验_20261202.md`

现有图件只画P63候选；P65/P66数值以各自证据和本报告为准。所有面积均为P+D内容proxy，不能与已撤销的82.232 mm²历史项拼接。
