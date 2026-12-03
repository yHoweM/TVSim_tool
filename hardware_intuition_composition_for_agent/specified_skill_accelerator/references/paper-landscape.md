# 初始论文阅读地图

以下笔记依据用户本地提供论文的首页与摘要整理，阅读深度为 **Abstract only**，不是全文复核。数值属于论文作者报告，不能直接视为本项目复现结果。年份按材料标识或 arXiv 初版记录；正式发表状态应在引用前再次核验。

## 3D DRAM、PNM 与 LLM

### ISSCC 2022：3D Logic-to-DRAM Hybrid Bonding PNM

- 论文：*184QPS/W 64Mb/mm² 3D Logic-to-DRAM Hybrid Bonding with Process-Near-Memory Engine for Recommendation System*。
- 对象：DRAM die + logic die 的 hybrid bonding，面向推荐系统 matching/ranking，而非 LLM。
- 借鉴点：真实芯片的 die-to-die bandwidth、能耗、bank/block 对应关系和测量平台，为 3D 模型提供物理锚点。
- 注意：推荐系统 workload 与 LLM Prefill/Decode 不同，不能直接外推端到端收益。
- DOI：[10.1109/ISSCC42614.2022.9731694](https://doi.org/10.1109/ISSCC42614.2022.9731694)。

### Stratum（材料标识 MICRO 2025）

- 论文：*Stratum: System-Hardware Co-Design with Tiered Monolithic 3D-Stackable DRAM for Efficient MoE Serving*。
- 对象：Mono3D DRAM、NMP、GPU 和 MoE serving 的系统—硬件协同。
- 借鉴点：按垂直层级延迟构建 memory tier，并以 expert 使用预测指导数据放置；适合研究 MoE 路由与分层存储联合优化。
- 注意：需要区分 expert 预测命中、数据迁移和实际 QoS，而非只看 NMP 峰值带宽。
- DOI：[10.1145/3725843.3756043](https://doi.org/10.1145/3725843.3756043)。

### Tasa（材料标识 ICCAD 2025）

- 论文：*Tasa: Thermal-aware 3D-Stacked Architecture Design with Bandwidth Sharing for LLM Inference*。
- 对象：3D DRAM + logic die，异构高性能/高能效核与 bandwidth sharing。
- 借鉴点：将 compute-intensive 与 memory-intensive operator 分配到不同核，并显式处理 3D 热约束和可扩展性。
- 注意：热改善与性能收益需在同一功耗、调度和基线下审查。
- arXiv：[2508.07252](https://arxiv.org/abs/2508.07252)。

### ATLAS（2026 材料）

- 论文：*ATLAS: A Full-Stack Performance Evaluation Infrastructure for 3D-DRAM-based LLM Accelerators*。
- 对象：3D LLM 加速器的统一架构抽象、编程原语和性能模拟。
- 借鉴点：与 TVSim2 直接相关，重点比较架构模板、programming primitive、存储时序、DSE 和硅后校准方法。
- 作者摘要报告 ≤8.57% simulation error 和 97.26–99.96% correlation；引用前需阅读全文确认 workload、误差定义和测试范围。
- arXiv：[2604.08044](https://arxiv.org/abs/2604.08044)。

## Flash/HBF 与消费端 LLM

### Lincoln（材料标识 HPCA 2025）

- 论文：*Lincoln: Real-Time 50∼100B LLM Inference on Consumer Devices with LPDDR-Interfaced, Compute-Enabled Flash Memory*。
- 对象：LPDDR 接口、compute-enabled Flash、hybrid-bonding near-Flash computing。
- 借鉴点：分别处理 Prefill 的接口带宽与 Decode 的内部 Flash 带宽，并结合 speculative decoding。
- 注意：需要审查容量、读延迟、寿命、接口真实性和模型质量约束。
- DOI：[10.1109/HPCA61900.2025.00128](https://doi.org/10.1109/HPCA61900.2025.00128)。

### FlashAccel（2026 材料）

- 论文：*FlashAccel: Leveraging High-Bandwidth Flash (HBF) for High-Throughput LLM Inference*。
- 对象：HBF + HBM 异构存储、数据布局、存储管理和编程模型。
- 借鉴点：不仅增加容量，还处理 HBF latency、并行度、bandwidth utilization 和软件管理；可用于审查 TVSim 的 HBF proxy 边界。
- 注意：HBF proxy 或解析模型不能冒充真实 Flash 器件/命令级验证。
- arXiv：[2607.10186](https://arxiv.org/abs/2607.10186)。

## 热感知 DSE 与 Chiplet

### ThermoDSE（2026 材料）

- 论文：*ThermoDSE: A Thermal-Aware and Comprehensive Design Space Exploration for Chiplet-Based DNN Accelerators*。
- 对象：chiplet DNN 加速器的任务编排、core/chiplet granularity、NoC/NoP、面积和热联合 DSE。
- 借鉴点：将任务、架构和物理约束放入统一优化流程，可对照 TVSim2 的候选搜索、热约束和代理模型使用方式。
- 注意：自定义复合指标需要拆解为 E、D、yield 等分量，避免单一指标隐藏 tradeoff。
- arXiv：[2607.07096](https://arxiv.org/abs/2607.07096)。

## 对当前研究的比较问题

1. TVSim 的事件/反压语义与 ATLAS 的编程原语和全栈抽象如何对应，哪些可以互认或互相校准？
2. Tasa 的异构核与 bandwidth sharing 对 TVSim2 P/D 核、DRAM bank 和热约束有什么可直接消融的机制？
3. Stratum 的 tiered Mono3D 和 expert placement 能否扩展为统一 WorkloadIR 中的状态/驻留策略？
4. Lincoln/FlashAccel 的 Flash/HBF 数据路径与 3D DRAM 的延迟、带宽、能耗和寿命假设有何本质差异？
5. ThermoDSE 的联合优化目标如何避免热、面积、良率和调度被过度简化为单一评分？
