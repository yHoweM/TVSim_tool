# P59 — Qwen3.5-9B D4/T8取代D4/T16的多请求QoS Pareto

日期：2026-11-30  
状态：完成D4/T8、D8/T8、D8/T16×P-only/固定Prefill优先PD×short/mixed/long的18行对照；新增4项回归测试。新三点Pareto在全部负载中成立，D4/T16不再保留为主候选。

## 1. 本轮目的

P58证明D4/T8在单请求能量、EDP、cycles和面积上同时优于D4/T16。P59用D4/T8替换P57中的D4/T16，与D8/T8、D8/T16共同验证多请求QoS Pareto，确认最小面积点是否更新。

本轮不生成新事件锚点，复用P49/P56/P58序列成本。

## 2. 对照口径

- 硬件：D4/T8、D8/T8、D8/T16；
- 每组运行P-only和固定PD＋Prefill优先；
- short/mixed/long三种Lout，gap=4 Prefill cycles；
- QoS为p95 TTFT≤1.05×、p95 TPOT≤1.10×同硬件P-only；
- 对可行固定PD行联合检查D侧面积、能量/token、EDP和吞吐，计算非支配集合。

## 3. 固定PD＋Prefill优先结果

| 场景 | 配置 | 吞吐 token/s | 能量/token | EDP | D侧面积 |
|---|---|---:|---:|---:|---:|
| short | D4/T8 | 52.3584 | 0.0878251 J | 112,567.25 J·s | **1.79704 mm²** |
| short | D8/T8 | 53.9253 | 0.0864292 J | 107,559.38 J·s | 2.62622 mm² |
| short | **D8/T16** | **53.9684** | **0.0863868 J** | **107,420.56 J·s** | 3.18165 mm² |
| mixed | D4/T8 | 52.7303 | 0.0833988 J | 424,559.91 J·s | **1.79704 mm²** |
| mixed | D8/T8 | 54.3324 | 0.0819858 J | 405,060.16 J·s | 2.62622 mm² |
| mixed | **D8/T16** | **54.3764** | **0.0819432 J** | **404,522.37 J·s** | 3.18165 mm² |
| long | D4/T8 | 52.8820 | 0.0812394 J | 1,649,524.77 J·s | **1.79704 mm²** |
| long | D8/T8 | 54.5013 | 0.0798164 J | 1,572,479.67 J·s | 2.62622 mm² |
| long | **D8/T16** | **54.5456** | **0.0797737 J** | **1,570,362.32 J·s** | 3.18165 mm² |

三种负载中，三者均满足QoS，Pareto集合均为：

```text
D4/T8 + D8/T8 + D8/T16
```

## 4. 多目标结论

1. **D8/T16继续是整体能效主候选。**三种负载均取得最低能量/token和EDP，固定PD吞吐也最高。
2. **D8/T8继续是中间折中。**相对D8/T16以约0.05%能量代价减少17.457% D侧面积。
3. **D4/T8取代D4/T16成为最小面积候选。**其面积1.79704 mm²，低于D4/T16的2.07475 mm²；服务层能量、EDP和吞吐也略优于旧D4/T16。
4. **D4/T16正式出局。**P58的单请求支配关系在P59服务层没有得到任何反转证据。
5. **P-only仍为最高可行吞吐。**固定PD的能效优势不等于全面性能优势。

## 5. 当前D核—树数候选

- **能量/EDP最优：8P+D8/T16固定PD＋Prefill优先；**
- **面积—能效平衡：8P+D8/T8固定PD＋Prefill优先；**
- **最小D侧面积：8P+D4/T8固定PD＋Prefill优先；**
- **吞吐/尾TPOT基线：P-only。**

以上结论覆盖D4/D8×T4/T8/T16/T32的单请求树数扫描及当前三组服务层候选，不覆盖P核、SA、P/D SRAM和DRAM全空间。

## 6. 实现、证据与复现

新增：

- `model_validation/runners/tvsim2_qwen35/run_qwen35_tree_qos_pareto_v2.py`
- `simulator_tests/tvsim2_qwen35/unit/test_qwen35_tree_qos_pareto_v2.py`
- `model_validation/evidence/tvsim2_qwen35/qwen35_tree_qos_pareto_v2/qwen35_tree_qos_pareto_v2_v1.json`

修改：

- `model_validation/runners/tvsim2_qwen35/run_qwen35_mixed_service.py`支持D4/D8各自的非T16锚点；
- `simulator_tests/tvsim2_qwen35/unit/test_qwen35_tree_qos_pareto.py`更新为D4/T8已支持的接口契约。

复现：

```bash
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_tree_qos_pareto_v2
python -m pytest simulator_tests/tvsim2_qwen35/unit/test_qwen35_tree_qos_pareto_v2.py -q
python -m pytest simulator_tests/tvsim2_qwen35/unit simulator_tests/tvsim2_qwen35 -q
```

13项相关兼容测试和P59新增4项测试已单独通过。联合回归共226项通过：182项Hybrid3D和44项DRAMStacker（其中17项为ASAP7相关测试）；日志保存于`process/tvsim2_qwen35/p59_hybrid3d_asap7_regression.log`。不声称全仓库测试全部运行。

## 7. 下一步与限制

- D核—树数主候选已收束，下一步应转向P核数、SA、P/D SRAM或DRAM，而不是继续重复树数扫描；
- 当前QoS和trace为合成假设，DRAM为平均带宽流体proxy；
- D侧面积不是全SoC面积；
- 插值、生产kernel、EOS、完整闲置功率和power gating限制保留；
- 所有时间、能量、EDP和面积均为模型proxy，不是硅测或物理签核。
