# 2D/3D 加速器与项目评审模板

## 先判定研究对象

把工作或项目归入一个或多个层级，避免跨层比较：

- **Workload/algorithm**：attention、GQA、MoE、DiT、SNN、量化、稀疏、cache/reuse。
- **Architecture**：阵列、vector/SFU、异构核、SRAM、NoC、HBM/LPDDR/DRAM/HBF、PNM/CIM。
- **Integration**：2D、2.5D、hybrid-bonded 3D、monolithic 3D、chiplet、封装和热。
- **System/software**：compiler、runtime、数据布局、内存管理、调度、多请求 QoS。
- **Evaluation infrastructure**：analytical、event-driven、cycle-level、trace-driven、RTL/FPGA/硅后校准。

## 2D 与 3D 比较合同

任何“3D 优于 2D”的结论至少给出相同或明确不同的：

| 维度 | 必查项 |
|---|---|
| Workload | 模型规模、Prefill/Decode、batch、context、精度、稀疏/reuse |
| Compute | 阵列/核数、频率、持续利用率、vector/SFU、控制开销 |
| Memory | 容量、bank/channel、峰值/有效带宽、latency、能耗、数据布局 |
| Interconnect | 2D 接口或 3D 垂直互连、NoC/NoP、跨 die 流量、竞争 |
| Physical | 工艺、die 面积、功耗、热密度、热梯度、throttling、良率/成本 |
| Metrics | TTFT、TPOT、吞吐、QoS、EDP、TOPS/W、TOPS/mm² 的精确定义 |
| Evidence | 解析/模拟/RTL/P&R/FPGA/实测，误差和适用区间 |

不得只给垂直带宽就推断端到端加速；需要证明 workload 能利用该带宽，且 compute、latency、NoC、热或调度没有成为新瓶颈。

## LLM/多模态项目卡模板

```yaml
name: ""
status: "idea | simulator | RTL | FPGA | silicon"
workload:
  models: []
  phases: ["prefill", "decode"]
  context_and_batch: ""
  precision: ""
  sparsity_or_reuse: ""
architecture:
  compute: ""
  sram_and_memory: ""
  integration_2d_3d: ""
  noc_and_dma: ""
  thermal_and_physical: ""
software:
  mapping: ""
  scheduling: ""
  memory_management: ""
claims:
  primary: ""
  tradeoffs: ""
baselines: []
validation:
  model_checks: []
  backend_or_rtl: []
  measured_data: []
  ablations: []
limitations: []
next_experiments: []
```

## 模拟器项目卡额外字段

- 输入 schema 与真实消费的代码路径。
- DAG/事件依赖、资源模型、Accepted/Retry 和 backpressure。
- makespan、busy time、service time、critical path 的报告定义。
- SRAM/DRAM/NoC 后端精度及 trace 覆盖范围。
- 确定性、重放、最小可手算例子、单元/集成/系统验证。
- 与旧版、SCALE-Sim/Ramulator/BookSim、GPU/NPU/FPGA/芯片数据的对照边界。

## 项目优先级建议

1. 先修复会使结论失真的正确性、单位、依赖和调度问题。
2. 再补能支撑核心 claim 的公平基线、消融和物理约束。
3. 再扩展新 workload 或架构特性，避免在薄弱验证上堆功能。
4. 最后优化图表和表述；文档声明不能领先于代码与证据。

## 对 TVSim 的直接应用

- 新算子先证明 WorkloadIR、lowering、bytes 和依赖语义，再接调度器。
- 新 3D 配置先证明 bank/channel、容量和 die-to-die 流量，再讨论带宽收益。
- 新热结论必须说明功耗输入、时间粒度、热模型和约束，不把 HotSpot 稳态温度称为完整热签核。
- 新 DSE 排名必须保存配置、证据清单、基线和敏感性，防止插值或代理模型误差改变排序。
