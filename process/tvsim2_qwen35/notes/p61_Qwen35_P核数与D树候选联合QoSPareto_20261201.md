# P61 — Qwen3.5-9B P核数与D树候选联合QoS Pareto

日期：2026-12-01  
状态：完成P1/P4/P8×D4/T8、D8/T8、D8/T16×P-only/固定PD＋Prefill优先×short/mixed/long的54行对照；新增5项回归测试。本轮不生成新事件锚点，P60与P59复现误差均为0。

## 1. 本轮目的

P60在固定D8/T16时发现P1能效、P4折中和P8性能三类工作点，但低P核配置下D8/T16可能过度配置。P61将三个P核点与P59保留的三组D候选组成3×3邻居空间，联合检查：

- 面积、能量/token、EDP、p95 TPOT和有限trace吞吐；
- p95 TTFT≤1.05×、p95 TPOT≤1.10×同硬件P-only；
- 固定PD＋Prefill优先是否仍在各P/D组合下满足QoS。

本轮不是全硬件空间扫描。P2、SA数量、P/D SRAM和DRAM配置保持未扫描或冻结。

## 2. 证据与统一口径

### 2.1 复用事件锚点

| 配置 | 事件来源 | 序列锚点数 |
|---|---|---:|
| P1/P4/P8 Prefill与P-only Decode | P60 | 每P核17个Decode历史点；Prefill为完整微批事件 |
| D4/T8 | P58 | 17 |
| D8/T8 | P56 | 17 |
| D8/T16 | P49 | 17 |

不生成新锚点，不把不同模型或旧稠密GQA结果拼入本轮。P60顺序微批、P49分段插值和P59平均带宽流体DRAM的限制原样继承。

### 2.2 共同服务条件

- 固定B=8、Lin=1024；P侧每核1个128×128 SA、67个P-SRAM bank；
- 所有硬件使用同一绝对到达trace，间隔为4倍P8 Prefill cycles；
- 共享DRAM为128 B/cycle平均带宽流体proxy；
- P-only使用公平DRAM，固定PD使用Prefill优先；
- P/D静态漏电按完整服务makespan积分，不按微批重复计费；
- 面积为P60 P核proxy加所选D侧审计面积，不含NoC、DMA、PHY、控制器和P&R余量。

### 2.3 复现验证

- P1/P4/P8×D8/T16在三种负载、两种策略下复现P60：18项cycles和能量误差均为0；
- P8×三组D候选在short场景复现P59：6项cycles和能量误差均为0；
- 54行均满足各自QoS约束，DRAM分配峰值均不超过128 B/cycle。

## 3. 多目标选择发生分离

三种负载的选择完全一致：

| 目标 | 主候选 |
|---|---|
| 最低能量/token | **P1＋D4/T8固定PD** |
| 最小P＋D审计面积 | **P1＋D4/T8固定PD，9.387305 mm²** |
| 最低EDP | **P1＋D8/T16固定PD** |
| 最高吞吐、最低p95 TPOT | **P8＋D4/T8 P-only** |
| 固定PD最高吞吐 | **P8＋D8/T16固定PD** |

P59在8P下得到D8/T16能量最优；进入P1后，**最低能量转为D4/T8，而最低EDP仍由D8/T16保持**。因此不能把P59的D侧排序直接外推到其他P核数。

## 4. P1下三组D候选的直接对照

| 场景 | 配置 | 能量/token (J) | EDP (J·s) | 吞吐 (token/s) | P＋D面积 (mm²) |
|---|---|---:|---:|---:|---:|
| short | P1＋D4/T8 | **0.0407196** | 60,659.1 | 45.0493 | **9.387305** |
| short | P1＋D8/T8 | 0.0408581 | 59,374.2 | 46.1807 | 10.216489 |
| short | P1＋D8/T16 | 0.0408559 | **59,331.1** | **46.2117** | 10.771911 |
| mixed | P1＋D4/T8 | **0.0351263** | 193,427.9 | 48.7476 | **9.387305** |
| mixed | P1＋D8/T8 | 0.0352202 | 188,710.6 | 50.0998 | 10.216489 |
| mixed | P1＋D8/T16 | 0.0352173 | **188,555.8** | **50.1368** | 10.771911 |
| long | P1＋D4/T8 | **0.0323495** | 683,748.6 | 50.8008 | **9.387305** |
| long | P1＋D8/T8 | 0.0324210 | 665,798.5 | 52.2858 | 10.216489 |
| long | P1＋D8/T16 | 0.0324178 | **665,215.7** | **52.3264** | 10.771911 |

P1/D4/T8相对P1/D8/T16：

| 场景 | 能量/token | EDP | 吞吐 | 面积 |
|---|---:|---:|---:|---:|
| short | −0.3335% | +2.2383% | −2.5155% | −12.8539% |
| mixed | −0.2584% | +2.5839% | −2.7707% | −12.8539% |
| long | −0.2107% | +2.7860% | −2.9155% | −12.8539% |

D4/T8通过更小D侧面积和静态账目取得略低总能量；D8/T16以更短Decode时间取得更低EDP和更高吞吐。能量差异仅0.21%–0.34%，应在论文中呈现为当前模型下的小幅排序反转，而不是显著能效胜利。

## 5. P4折中及其D树一阶邻居

P4＋D8/T16相对P8＋D8/T16固定PD：

| 场景 | 能量/token | EDP | 吞吐 | 面积 |
|---|---:|---:|---:|---:|
| short | −31.0867% | −29.4343% | −2.3417% | −47.5106% |
| mixed | −33.0949% | −32.2868% | −1.1936% | −47.5106% |
| long | −34.1840% | −33.7852% | −0.6022% | −47.5106% |

因此P4/D8/T16仍是服务吞吐导向的折中候选。

P4/D8/T8相对P4/D8/T16只增加0.0335%–0.0386%能量/token和0.1115%–0.1194% EDP，吞吐下降0.0779%–0.0807%，面积减少1.6559%。两者都保留在Pareto上：

- **P4/D8/T16：P4内能量、EDP和吞吐更优；**
- **P4/D8/T8：P4内面积敏感的近邻点。**

## 6. Pareto集合与被支配点

三种负载的可行Pareto集合相同，共9点：

```text
P1：D4/T8、D8/T8、D8/T16固定PD
P4：D4/T8、D8/T8、D8/T16固定PD
P8：D8/T8、D8/T16固定PD
P8：D4/T8 P-only
```

**P8＋D4/T8固定PD被支配。**例如short场景下，P4＋D8/T16固定PD同时具有更小面积、更低能量/token和EDP、更短p95 TPOT以及更高吞吐；mixed和long也得到相同方向的支配关系。

这不等于D4/T8无用：P1＋D4/T8固定PD是最小面积和最低能量点，P8＋D4/T8 P-only则因最小D闲置面积/静态账目成为P-only代表。

## 7. 当前主候选

1. **最小面积/最低能量：P1＋D4/T8固定PD＋Prefill优先。**
2. **最低EDP：P1＋D8/T16固定PD＋Prefill优先。**
3. **服务吞吐—能效折中：P4＋D8/T16固定PD；面积敏感近邻为P4＋D8/T8。**
4. **固定PD最高吞吐：P8＋D8/T16固定PD。**
5. **全配置最高吞吐/最低p95 TPOT：P8＋D4/T8 P-only。**

这些主候选仅覆盖本轮3×3邻居和既有锚点。P2在P60中仍是Pareto点，本轮尚未扫描其D4/T8、D8/T8邻居，不能据此把P2淘汰。

## 8. 实现、证据与复现

新增：

- `model_validation/runners/tvsim2_qwen35/run_qwen35_pcore_dtree_qos_pareto.py`
- `simulator_tests/tvsim2_qwen35/unit/test_qwen35_pcore_dtree_qos_pareto.py`
- `model_validation/evidence/tvsim2_qwen35/qwen35_pcore_dtree_qos_pareto/qwen35_pcore_dtree_qos_pareto_v1.json`

复现：

```bash
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_dtree_qos_pareto
python -m pytest simulator_tests/tvsim2_qwen35/unit/test_qwen35_pcore_dtree_qos_pareto.py -q
python -m pytest simulator_tests/tvsim2_qwen35/unit simulator_tests/tvsim2_qwen35 -q
```

新增5项测试覆盖54行结构、D锚点来源、P59/P60零误差复现、共同trace、同硬件QoS、面积/能量守恒、选择反转和跨负载Pareto稳定性。联合回归共237项通过：193项Hybrid3D和44项DRAMStacker（其中17项为ASAP7相关测试），日志为`process/tvsim2_qwen35/p61_hybrid3d_asap7_regression.log`；不声称全仓库测试全部运行。

## 9. 限制与下一步

- 先补P2×D4/T8、D8/T8两个邻居，形成P1/P2/P4/P8×三组D候选的完整4×3对照，再进入SA或SRAM扫描；
- 顺序微批不是合并B8 DAG，未建模微批重叠和权重cache复用；
- 多请求为合成trace、锚点插值和平均带宽流体DRAM proxy；
- 面积、能量和EDP仍有P60所列系数、闲置功率和物理排除项；
- 所有结果均为当前显式空间内的模型proxy，不是硅测、物理签核或未扫描空间的全局最优。
