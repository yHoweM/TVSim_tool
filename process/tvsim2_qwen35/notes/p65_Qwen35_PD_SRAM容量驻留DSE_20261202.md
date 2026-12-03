# P65 — Qwen3.5-9B P/D SRAM容量与驻留DSE

日期：2026-12-02  
状态：完成P4/SA1与D4/D8、T16的独立容量扫描。新增14个操作级事件锚点，含2个Prefill和12个warm-Decode点；证据与SHA-256 manifest已落盘。结果支持保留当前最小可行容量，不支持盲目扩容。

## 1. 为什么需要这个实验

此前P侧只有SRAM组织、FFN full-H和权重bank扫描，D侧容量由单层工作集直接推导，均没有回答“增加容量何时真正减少DRAM流量，以及收益能否覆盖面积和漏电”。本轮用于约束JSA中P/D SRAM配置声明，避免把bank数增加误报为性能改善。

主线为Qwen3.5-9B Hybrid3D/GDN。P侧固定P4/SA1、full-H、双输入组、广播；D侧固定B8、h=1024、explicit activation、每核T16，扫描D4/D8。所有结果均为事件/解析proxy，不是硅测或全局最优。

## 2. 容量合同与扫描矩阵

- P Prefill：每核67/80/96/112/122/123/128个64-KiB bank；66-bank点不可行。
- P Decode：每核67/123 bank；当前图没有可由该容量增量激活的新驻留，123-bank点仅为面积/漏电敏感性。
- D Decode：D4和D8分别缓存0/1/6/12/18/24个GDN层状态，另有不缓存状态的+16 bank静态点；D4少于48 bank、D8少于52 bank均不可行。
- P侧只有达到123 bank（7.6875 MiB/core）才容纳full-H共同live set之外其余7个X宏块。此时消去中间31层X写回/重读，保留首层8次输入读取和末层8次输出写回。
- D侧缓存表示上一token状态已在片上，消去所选层的state DRAM读写；未缓存层仍共享一个瞬态state buffer，KV和线性层权重仍从DRAM流送。暖缓存填充成本不计入单步。

P67/P123 Prefill及全部D缓存点均重新运行操作级事件。P中间容量、P128和D的+16 bank点复用相同图的事件锚点，并明确标为静态敏感性。P Decode复用P64的P4/SA1事件锚点。

## 3. P侧结果

Prefill能量为4个P核合计，EDP单位为J·s；DRAM为实际事件字节，面积仅为P侧已审计组件。

| bank/core | MiB/core | cycles | DRAM (GiB) | energy (J) | EDP (J·s) | P area (mm²) |
|---:|---:|---:|---:|---:|---:|---:|
| 67 | 4.1875 | 517,529,529 | 53.746399 | 10.047696 | 10.399959 | 30.361062 |
| 80 | 5.0000 | 517,529,529 | 53.746399 | 10.349014 | 10.711841 | 31.504890 |
| 96 | 6.0000 | 517,529,529 | 53.746399 | 10.719867 | 11.095695 | 32.912679 |
| 112 | 7.0000 | 517,529,529 | 53.746399 | 11.090719 | 11.479549 | 34.320468 |
| 122 | 7.6250 | 517,529,529 | 53.746399 | 11.322502 | 11.719458 | 35.200336 |
| 123 | 7.6875 | 509,403,561 | 52.777649 | 11.287011 | 11.499287 | 35.288323 |
| 128 | 8.0000 | 509,403,561 | 52.777649 | 11.401083 | 11.615504 | 35.728257 |

67→123 bank的真实驻留变化为：

- DRAM减少1,040,187,392 bytes＝992 MiB（1.8024%）；
- cycles减少1.5692%，即1.015952×速度比；
- 能量增加12.3343%，EDP增加10.5705%，P面积增加4.927261 mm²（16.2289%）。

Decode h=1024下，67→123 bank保持67,976,857 cycles和8,411,283,456 DRAM bytes不变；能量0.494097→0.664586 J，EDP 0.067174→0.090353 J·s。该扩容没有Decode收益。

## 4. D侧结果

下表能量为B8整步合计，EDP单位为J·s，面积为D侧组件proxy。完整0/1/6/12/18/24层数据见证据JSON。

| 配置 | 缓存层 | 总bank | SRAM (MiB) | cycles | DRAM (GiB) | energy (J) | EDP (J·s) | D area (mm²) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| D4/T16 | 0 | 48 | 3.0000 | 71,997,640 | 8.276520 | 0.176769 | 0.025454 | 2.074750 |
| D4/T16 | 1 | 81 | 5.0625 | 71,733,567 | 8.244904 | 0.202678 | 0.029078 | 2.800641 |
| D4/T16 | 12 | 437 | 27.3125 | 68,830,111 | 7.897125 | 0.469407 | 0.064619 | 10.631467 |
| D4/T16 | 24 | 793 | 49.5625 | 65,662,582 | 7.517731 | 0.710191 | 0.093266 | 18.462292 |
| D8/T16 | 0 | 52 | 3.2500 | 70,681,263 | 8.276520 | 0.179276 | 0.025343 | 3.181645 |
| D8/T16 | 1 | 85 | 5.3125 | 70,418,303 | 8.244904 | 0.204687 | 0.028827 | 3.907537 |
| D8/T16 | 12 | 441 | 27.5625 | 67,539,305 | 7.897125 | 0.466162 | 0.062969 | 11.738362 |
| D8/T16 | 24 | 797 | 49.8125 | 64,388,427 | 7.517731 | 0.701805 | 0.090376 | 19.569188 |

缓存全部24层在D4/D8均减少814,743,552 DRAM bytes＝777 MiB（9.1680%），分别提速9.6479%和9.7732%。但D4能量/EDP增加301.761%/266.410%，D8增加291.467%/256.614%；面积分别增加789.856%和515.065%。

不缓存状态的+16 bank点不改变cycles、DRAM或动态能量，只增加静态能量和面积，验证调度器没有“按bank数白送性能”。

## 5. Knee与主候选判断

采用“达到最佳cycles的1%以内所需最小容量”作为纯周期knee规则：P Prefill为123 bank，D4/D8分别为缓存24层后的793/797 bank。D侧容量和周期近似线性变化，没有内部周期knee；P侧的123-bank点是由full-X阈值产生的性能台阶。

但能量、EDP和面积最优均为最小可行点：P为67 bank/core，D4/D8分别为48/52 total banks。因此本轮**不存在能量/EDP意义上的扩容knee**，纯周期收益不足以补偿漏电和面积。结果支持当前P4/SA1的67-bank组织及D8/T16现有52-bank最小工作集，不建议用full-X或全GDN状态驻留替换主候选。

## 6. 验证、证据与复跑

- 新helper：`model_validation/runners/tvsim2_qwen35/qwen35_sram_capacity.py`
- 新runner：`model_validation/runners/tvsim2_qwen35/run_qwen35_sram_capacity_dse.py`
- 新测试：`simulator_tests/tvsim2_qwen35/unit/test_qwen35_sram_capacity_dse.py`
- 汇总证据：`model_validation/evidence/tvsim2_qwen35/qwen35_sram_capacity_dse/qwen35_sram_capacity_dse_v1.json`
- 14个事件锚点：`model_validation/evidence/tvsim2_qwen35/qwen35_sram_capacity_dse/anchors/`
- 哈希清单：`model_validation/evidence/tvsim2_qwen35/qwen35_sram_capacity_dse/manifest.sha256.json`，15个JSON全部复核通过。
- 基线回溯：P4 Prefill逐项复现P64 cycles、DRAM/NoC bytes和动态能量；D4/D8基线逐项复现P44 cycles/流量及P45能量。

```bash
/home/yunhao.ma/.conda/envs/turbodiffusion/bin/python -m model_validation.runners.tvsim2_qwen35.run_qwen35_sram_capacity_dse
/home/yunhao.ma/.conda/envs/turbodiffusion/bin/python -m pytest simulator_tests/tvsim2_qwen35/unit/test_qwen35_sram_capacity_dse.py -q
/home/yunhao.ma/.conda/envs/turbodiffusion/bin/python -m pytest simulator_tests/tvsim2_qwen35/unit -q
```

新测试5项全过；既有P64/P45/P20相关22项全过；Hybrid3D单元回归退出码0。全仓`pytest simulator_tests -q`在收集时被既有`jsa_wan/architecture_contracts/test_case_study_contract.py`缺少`experiments`模块阻塞，与本轮无关。

## 7. 局限

- P full-X和D cached-state均为容量/分配proxy，持久地址映射和逐bank调度尚未闭合；事件精度不是beat-level NoC或command-level DRAM。
- D结果只代表h=1024暖缓存单步，不含首次填充、完整Lout、多请求QoS或KV全历史驻留。KV容量随history增长，需要独立的逐batch/layer地址分配后再进入事件DSE。
- 面积排除NoC、DMA、PHY、控制器和P&R开销；能量沿用现有动作/byte系数与漏电校准，未覆盖完整SoC闲置功率、gating和热。
- 未修改父代理负责的D核扫描文件，也未改README主候选。以上结论只覆盖本轮矩阵，不构成silicon或全局最优声明。
