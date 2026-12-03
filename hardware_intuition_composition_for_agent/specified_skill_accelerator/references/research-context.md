# 研究背景与项目锚点

本文件是公开研究语境摘要，依据用户提供的博士中期材料和 TVSim_tool 当前仓库整理。省略个人身份、审核信息和未公开成果状态；具体项目事实仍以代码、证据清单和正式论文为准。

## 核心问题

研究主线为“面向注意力机制的计算—存储联合优化加速器架构设计与软硬件协同”。注意力变体快速演进，但共同受到以下耦合约束：

1. **模型层**：长上下文和 KV Cache 带来容量/流量压力；Prefill 与 Decode 的算术强度和瓶颈不同；sparse、linear、GQA、MoE、spiking 和 cache reuse 引入不同状态与控制语义。
2. **架构层**：硬件迭代速度难以匹配模型演进，需要统一负载表征、可复用模拟内核和 DSE，而非每个模型重新编写 RTL 或专用估算脚本。
3. **物理层**：2D 系统受片外带宽和数据搬运能耗限制；3D 堆叠提供更高垂直互连密度，但必须同时解决热、良率、成本、银行映射和计算—存储协同。

核心研究假设不是“3D 一定优于 2D”，而是：**统一 Workload 表征 + 可验证调度/存储模型 + 物理约束 DSE，可以更快识别不同模型和阶段真正适合的计算—存储配置。**

## 四层研究框架

| 层次 | 主要问题 | 典型产出 | 必要证据 |
|---|---|---|---|
| Workload | 算子、tensor、状态、生命周期如何统一表达 | WorkloadIR、shape/bytes 审计、映射关系 | 小例子、字节守恒、模型语义检查 |
| Simulator/DSE | 动态状态、反压、资源和存储后端如何共同决定性能 | SimST、TVSim、DSE、trace | 调度契约、对照实验、重放、误差分解 |
| Architecture | Prefill/Decode、阵列、NoC、SRAM 和 2D/3D 存储如何协同 | 架构模板、数据流、候选 Pareto | 消融、敏感性、后端回灌、公平基线 |
| Prototype | 关键单元和系统能否落地 | 多精度 FMA、SNN 加速器、FPGA/ASIC 验证 | RTL/综合、资源/时序、板级或芯片测量 |

## 当前项目地图

### TVSim1 / Wan

- 面向 text-to-video DiT、Wan2.1、TinyDiT、Cache-DiT 和稀疏注意力。
- 强调静态 workload 与动态 cache/state 解耦、事件调度、反压和可重放 trace。
- 已发表论文：*TVSim: An event-driven simulator for text-to-video diffusion transformer inference accelerators*，JSA 182 (2027), 104090，DOI：`10.1016/j.sysarc.2026.104090`。
- 当前代码位于 `tvsim_core/`，流程和证据位于 `model_validation/runners/tvsim1_wan/`、`model_validation/evidence/tvsim1_wan/`。

### TVSim2 / Qwen3.5

- 面向 memory-stacked edge LLM accelerator 的 2D/3D 计算—存储联合探索。
- 覆盖 Prefill/Decode、GDN/attention、GEMM/GEMV、P/D 核、SRAM bank、NoC、3D DRAM、Ramulator/BookSim 回灌、能耗、面积和风冷热评估。
- 重点是共享 TVSim 内核与目标配置分离，而不是建立孤立的 Qwen 专用模拟器。
- 当前候选是特定探索空间内的设计点，不是全局最优、流片结果或热签核结论。

### SimST 与 SNN 训练

- SimST 用于 spike-driven Transformer 的内外层数据流与能耗联合评估。
- SNN 方向需同时审查训练 FP/BP/WG、脉冲稀疏、事件路由、浮点兼容、归一化和收敛效果。
- 模拟引导的数据流选择需要与 FPGA 资源、时序和系统级验证闭环。

### 关键硬件单元

- 多精度浮点 FMA 和可复用运算单元为阵列/vector/SFU 模型提供实现锚点。
- 单元级面积、延迟或功耗不能未经验证直接外推为完整 SoC PPA。

## 证据层级

从弱到强区分：

1. 解析公式和理论 roofline。
2. 未调度的 compute/busy-cycle 聚合。
3. 有依赖和资源约束的事件调度 makespan。
4. NoC/DRAM 等外部后端回灌。
5. RTL 功能、综合、STA、P&R、功耗和热模型。
6. FPGA 板级或测试芯片测量。

不同层级可以相互校准，但不得互相冒充。尤其需要区分全 trace 与短前缀回灌、平均功率稳态热与瞬态热、解析面积与物理实现面积。

## 后续高价值问题

- 统一表征能否覆盖快速变化的 sparse/linear/GQA/MoE/spiking attention，而不丢失各自状态语义？
- 3D bandwidth 收益在何种 Prefill/Decode、batch、context、热约束和 die 配置下真正转化为端到端收益？
- 模拟器哪些模块需要命令级 DRAM、真实 NoC trace、RTL 或硅后数据才能支撑目标精度声明？
- 如何让 DSE 结果可复现、可消融、可迁移到新的 workload，而非只得到一次候选排名？
