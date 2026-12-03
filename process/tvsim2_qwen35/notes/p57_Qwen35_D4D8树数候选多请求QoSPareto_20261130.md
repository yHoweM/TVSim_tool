# P57 — Qwen3.5-9B D4/D8树数候选多请求QoS Pareto

日期：2026-11-30  
状态：完成D4/T16、D8/T8、D8/T16×P-only/固定Prefill优先PD×short/mixed/long的18行对照；新增4项回归测试。三组固定PD候选在全部负载中形成面积—能量—EDP—吞吐Pareto前沿。

## 1. 本轮目的

P56在单请求中证明D8/T16能量/EDP最优、D8/T8仅增加约0.05%能量却减少17.457% D侧面积。P57将D8/T8与D4/T16、D8/T16放入同一多请求QoS模型，验证T8是否真正构成服务层面积拐点。

本轮不生成新事件锚点，复用P49 D4/D8-T16和P56 D8-T8序列成本。

## 2. 对照与Pareto定义

- 三组硬件：D4/T16、D8/T8、D8/T16；
- 每组运行P-only和固定PD＋Prefill优先；
- short/mixed/long三种Lout，gap=4 Prefill cycles；
- QoS为p95 TTFT≤1.05×、p95 TPOT≤1.10×同硬件P-only；
- 对QoS可行的固定PD行，联合检查D侧面积、能量/token、EDP和吞吐；任一指标都不劣且至少一项更优才构成支配。

面积仅为D侧审计面积，不是全SoC面积。

## 3. 固定PD＋Prefill优先结果

| 场景 | 配置 | 吞吐 token/s | 能量/token | EDP | D侧面积 |
|---|---|---:|---:|---:|---:|
| short | D4/T16 | 52.3177 | 0.0878770 J | 112,721.38 J·s | 2.07475 mm² |
| short | D8/T8 | 53.9253 | 0.0864292 J | 107,559.38 J·s | 2.62622 mm² |
| short | **D8/T16** | **53.9684** | **0.0863868 J** | **107,420.56 J·s** | 3.18165 mm² |
| mixed | D4/T16 | 52.6884 | 0.0834514 J | 425,165.59 J·s | 2.07475 mm² |
| mixed | D8/T8 | 54.3324 | 0.0819858 J | 405,060.16 J·s | 2.62622 mm² |
| mixed | **D8/T16** | **54.3764** | **0.0819432 J** | **404,522.37 J·s** | 3.18165 mm² |
| long | D4/T16 | 52.8395 | 0.0812924 J | 1,651,926.51 J·s | 2.07475 mm² |
| long | D8/T8 | 54.5013 | 0.0798164 J | 1,572,479.67 J·s | 2.62622 mm² |
| long | **D8/T16** | **54.5456** | **0.0797737 J** | **1,570,362.32 J·s** | 3.18165 mm² |

三组配置在short/mixed/long中全部满足QoS，且没有任何两组互相支配，因此三种负载的固定PD Pareto集合均为：

```text
D4/T16 + D8/T8 + D8/T16
```

## 4. 多目标解释

1. **D8/T16：能量/token、EDP和固定PD吞吐最优。**适合不以最小组面积为首要约束的主候选。
2. **D8/T8：中间Pareto点。**相对D8/T16仅增加约0.05%能量/token，吞吐降低约0.08%，但D侧面积减少17.457%；服务层结果与P56单请求一致。
3. **D4/T16：最小D侧面积。**面积最低，但能量/token和EDP高于D8/T8，p95 TPOT/P-only约1.0494，也高于D8两点的约1.017。
4. **P-only仍为最高可行吞吐。**固定PD的能效优势并未消除其吞吐和尾TPOT代价。

因此，当前不能只保留D4和D8/T16两点；D8/T8已成为不可被支配的中间候选。

## 5. 当前主候选

- **能效主候选：8P+D8/T16固定PD＋Prefill优先；**
- **面积—能效平衡候选：8P+D8/T8固定PD＋Prefill优先；**
- **最小D侧面积候选：8P+D4/T16固定PD＋Prefill优先；**
- **吞吐/尾TPOT基线：P-only。**

以上结论限于D4/T16、D8/T8、D8/T16三组候选和当前合成QoS，不是全硬件空间全局最优。

## 6. 实现、证据与复现

新增：

- `model_validation/runners/tvsim2_qwen35/run_qwen35_tree_qos_pareto.py`
- `simulator_tests/tvsim2_qwen35/unit/test_qwen35_tree_qos_pareto.py`
- `model_validation/evidence/tvsim2_qwen35/qwen35_tree_qos_pareto/qwen35_tree_qos_pareto_v1.json`

修改：

- `model_validation/runners/tvsim2_qwen35/run_qwen35_mixed_service.py`支持从P49/P56选择D核数与每核树数，默认D8/T16行为不变。

复现：

```bash
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_tree_qos_pareto
python -m pytest simulator_tests/tvsim2_qwen35/unit/test_qwen35_tree_qos_pareto.py -q
python -m pytest simulator_tests/tvsim2_qwen35/unit -q
```

17项相关兼容测试和P57新增4项测试已单独通过；完整173项Hybrid3D测试及16项ASAP7相关测试通过。不声称全仓库测试全部运行。

## 7. 下一步与限制

- 应补全D4每核树数，检查D4/T8是否进一步改善最小面积点，避免把非全因子扫描误认为完整D核—树数空间；
- 后续仍需P核数、SA、P/D SRAM和DRAM扫描；
- 当前QoS和trace为合成假设，DRAM为平均带宽流体proxy；
- P49/P56插值、生产kernel、EOS、完整闲置功率和power gating限制保留；
- 所有时间、能量、EDP和面积均为模型proxy，不是硅测或物理签核。
