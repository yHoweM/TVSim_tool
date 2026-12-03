# P63 — Qwen3.5-9B共享Bank双SA真实事件与服务DSE

日期：2026-12-01  
状态：实现每核1/2个SA slot的离散事件调度，新增3个SA=2完整Prefill锚点、51个Decode序列锚点和6个held-out中点；完成84行服务对照及8项SA相关测试。SA=2没有理想2×加速，Decode几乎不受益。

## 1. 本轮回答的问题

P62闭合P1/P2/P4/P8×三组D候选后，仍需回答：每P核增加第二个128×128 SA是否比增加P核更划算？本轮坚持两个约束：

1. 不用理想MAC吞吐除法替代事件；
2. 不默认第二份权重bank、NoC、DMA或SRAM端口免费存在。

因此SA=2只增加计算slot，原有共享权重bank、NoC leaf、DMA stream和67-bank SRAM容量保持不变。

## 2. 多SA事件契约

调度器现在支持每核1/2个SA slot：

- 两个独立SA操作可在同一cycle发射；
- 同一物理bank仍按1R1W端口串行产生反压；
- 每核NoC leaf和DMA stream仍只有一份，外部权重流不能因SA=2翻倍；
- 广播权重操作要求同一最老ready op在所有核上ready，且每核至少一个SA slot空闲；
- 集体barrier必须等待所有SA slot空闲；
- SA busy按两个slot的服务时间累加，traffic和MAC独立审计不变；
- 默认SA=1保持P38–P62全部结果，P38/P40及P61/P62兼容回归通过。

微测试证明：两个独立10-cycle操作在SA=2下并行完成；相同bank的两个操作仍串行；双SA广播权重只读取一次DRAM并按leaf投递，不复制DRAM流量。

## 3. 扫描空间与证据

```text
SA=1：P1/P2/P4/P8，复用P60/P62
SA=2：P1/P4/P8，新生真实事件锚点
D：D4/T8、D8/T16
调度：P-only、公平DRAM；固定PD＋Prefill优先
负载：short / mixed / long，共同绝对到达trace
总计：(4+3)×2×2×3 = 84行
```

P2暂只有SA=1参考，D8/T8不在本轮扫描中，因此不能把本轮称为完整P×SA×D全空间。

新增证据：

- P1/P4/P8 SA=2完整Prefill：3个；
- P1/P4/P8 SA=2 Decode：每核17个history锚点，共51个；
- held-out中点：每核1,089和1,985，共6个；
- held-out最大绝对误差：**cycles 0.011068%，能量0.004943%**；
- SA=1复现P62：48项cycles和能量误差均为0；
- SA=1/2的DRAM bytes、NoC bytes、MAC和动态动作能量逐项一致，浮点容差为10⁻¹²相对值。

## 4. 真实事件加速幅度

| P核数 | Prefill/微批 SA1 cycles | Prefill/微批 SA2 cycles | SA2/SA1加速 | Decode h=1024 SA1 | Decode h=1024 SA2 | Decode加速 |
|---:|---:|---:|---:|---:|---:|---:|
| P1 | 510,019,537 | 488,192,849 | 1.044709× | 66,763,953 | 66,763,953 | **1.000000×** |
| P4 | 517,529,529 | 495,688,505 | 1.044062× | 67,976,857 | 67,969,785 | **1.000104×** |
| P8 | 527,554,089 | 505,723,305 | 1.043167× | 71,232,137 | 71,232,137 | **1.000000×** |

Prefill的M=128递归/GEMM操作存在有限并行性，SA=2只取得约4.3%–4.5%加速。Decode主要受共享权重流、外部传输和bank服务限制，第二SA几乎不改变时间线。这正是必须用事件模型而不是峰值TOPS比较SA数量的原因。

## 5. 服务层主目标结果

三种负载的目标选择一致：

| 目标 | 当前扫描主候选 |
|---|---|
| 最低能量/token | **P1＋SA2＋D4/T8固定PD** |
| 最小P＋D审计面积 | **P1＋SA1＋D4/T8固定PD，9.387305 mm²** |
| 最低EDP | **P1＋SA2＋D8/T16固定PD** |
| 最高吞吐、最低p95 TPOT | **P8＋SA2＋D4/T8 P-only** |
| 固定PD最高吞吐 | **P8＋SA2＋D8/T16固定PD** |

### 5.1 P1增加第二SA的收益与面积

| 场景 | D配置 | 能量/token变化 | EDP变化 | 吞吐变化 | 面积变化 |
|---|---|---:|---:|---:|---:|
| short | D4/T8 | −0.0520% | −0.2002% | +0.1484% | +45.9344% |
| short | D8/T16 | −0.0606% | −0.2321% | +0.1719% | +40.0300% |
| mixed | D4/T8 | −0.0302% | −0.1103% | +0.0803% | +45.9344% |
| mixed | D8/T16 | −0.0352% | −0.1282% | +0.0932% | +40.0300% |
| long | D4/T8 | −0.0164% | −0.0582% | +0.0418% | +45.9344% |
| long | D8/T16 | −0.0191% | −0.0677% | +0.0486% | +40.0300% |

P1＋SA2＋D4/T8的审计面积为13.699305 mm²，而P1＋SA1＋D4/T8仅为9.387305 mm²。能量和EDP改善不到0.3%，面积却增加40%–46%，因此两者都保留为不同目标点，不能把SA=2写成无条件更优。

### 5.2 P8 P-only的吞吐增益

| 场景 | SA1吞吐 | SA2吞吐 | 吞吐提升 | p95 TPOT变化 |
|---|---:|---:|---:|---:|
| short | 54.672610 | **54.741214** | +0.1255% | −0.0038% |
| mixed | 55.173999 | **55.209097** | +0.0636% | −0.0051% |
| long | 55.390461 | **55.408306** | +0.0322% | −0.0006% |

P8＋SA2＋D4/T8 P-only的面积为97.015163 mm²，SA=1为62.519163 mm²。微小吞吐提升对应显著面积增加，Pareto保留两者是合理的，但性能导向结论必须同时展示面积。

## 6. Pareto集合

### Short：13点

```text
P1 SA1：D4/T8、D8/T16固定PD
P1 SA2：D4/T8、D8/T16固定PD
P2 SA1：D4/T8、D8/T16固定PD
P4 SA1：D4/T8、D8/T16固定PD
P4 SA2：D8/T16固定PD
P8 SA1：D4/T8 P-only、D8/T16固定PD
P8 SA2：D4/T8 P-only、D8/T16固定PD
```

### Mixed：12点

P4/SA1/D4/T8退出，其余结构与short相同，共12点。

### Long：11点

P2/SA1/D4/T8和P4/SA1/D4/T8退出，其余结构相同，共11点。

P4/SA2/D4/T8在三种负载中均未进入前沿；P4/SA2/D8/T16保留。这里的点数只对应本轮D4/T8、D8/T16两档，不能与P62三档D配置的12/11/10直接比较。

## 7. 能量结论的必要限制

SA=1和SA=2的MAC、DRAM/NoC bytes及动态动作能量相同，服务层总能量的小幅下降仅来自更短时间线上的P-SRAM和D静态账目。当前模型**没有计入第二SA的静态漏电、时钟、额外布线或控制能耗**。

因此“P1＋SA2＋D4/T8最低能量/token”只能写成当前账目下的proxy选择，不能据此声称实际芯片能耗必然更低。若后续加入第二SA闲置功耗，排序可能反转；面积对比不受该能量缺项影响，但仍只是LLMCompass/ASAP7/CACTI proxy。

## 8. 实现、证据与复现

新增：

- `model_validation/runners/tvsim2_qwen35/run_qwen35_sa_count_dse.py`
- `simulator_tests/tvsim2_qwen35/unit/test_qwen35_sa_slots.py`
- `simulator_tests/tvsim2_qwen35/unit/test_qwen35_sa_count_dse.py`
- `model_validation/evidence/tvsim2_qwen35/qwen35_sa_count_dse/qwen35_sa_count_dse_v1.json`
- `model_validation/evidence/tvsim2_qwen35/qwen35_sa_count_dse/anchors/`

修改：

- `gdn_global_broadcast.py`支持显式SA slot、共享bank反压和多slot barrier；
- `qwen35_pcore_physical.py`支持SA=1/2面积，默认SA=1接口保持不变。

复现：

```bash
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_sa_count_dse
python -m pytest simulator_tests/tvsim2_qwen35/unit/test_qwen35_sa_slots.py -q
python -m pytest simulator_tests/tvsim2_qwen35/unit/test_qwen35_sa_count_dse.py -q
python -m pytest simulator_tests/tvsim2_qwen35/unit simulator_tests/tvsim2_qwen35 -q
```

8项SA相关测试通过，覆盖slot并行、共享bank串行、广播流量、60个新锚点、held-out、48项P62复现、共同trace、QoS、面积/能量守恒和Pareto重算。联合回归日志为`process/tvsim2_qwen35/p63_hybrid3d_asap7_regression.log`；不声称全仓库测试全部运行。

## 9. 下一步与限制

下一步优先评估P/D SRAM容量与端口，而不是继续增加SA。尤其需要判断：增加权重bank或调整容量后，SA=2是否能突破当前约4%的Prefill和近乎零的Decode收益，同时避免把新增端口面积和能耗遗漏。

限制包括：P2无SA=2锚点、D8/T8未纳入；顺序微批不是合并B8 DAG；服务仍为合成trace、插值和流体DRAM；所有时间、能量、EDP、QoS和面积均为模型proxy，不是硅测、物理签核或未扫描空间的全局最优。
