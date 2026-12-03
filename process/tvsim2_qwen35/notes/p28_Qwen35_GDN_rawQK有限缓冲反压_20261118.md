# P28 — Qwen3.5 GDN raw-QK有限缓冲与反压

日期：2026-11-18  
状态：完成raw QKᵀ单类buffer的有界credit重放；其他中间buffer和bank端口仍未建模。

## 1. 研究问题

P27的FIFO事件调度不限制SA已生成、但两路V-head decay尚未消费的共享raw QK tile。该队列在有限SRAM中可能成为主要容量项。本轮只给raw QKᵀ加入credit，测量队列容量对SA反压、层内makespan及P24部分路径估计的影响。

固定每个tile为64×64 FP32，即16 KiB。一个tile由一个K-head/chunk产生，被对应的两个V-head的A-decay操作共同消费。credit在SA开始QK操作时预留，在两个A-decay操作都完成后释放。容量扫描为1/2/4/8/16/32/256 tiles；1 tile代表全局仅容纳一个尚未完全消费的QK结果，16 tiles为256 KiB。

## 2. 实验范围

- 单P核、单GDN层、16个64-token chunks、16个K-head和32个V-head。
- 一个128×128 SA proxy和一个FP32 vector资源；vector吞吐扫描128/256/512 lanes/cycle。
- 按P27的FIFO规则，在ready队列中选最早且能取得QK credit的操作。
- Q/K/V及beta/decay投影在cycle 0全部就绪；保留每个V-head跨chunk的状态依赖。
- 仅raw QK buffer有界。T、solver结果、Vnew、state、SRAM读写端口、bank冲突、DRAM/NoC等仍无限或未建模。

沿用P26的其他pool合计3,264 KiB，4 MiB逻辑预算留给scratch的容量为832 KiB。按P25/P26候选值，1个head scratch为337 KiB，1个pair scratch为529 KiB；两份单head scratch共674 KiB、剩158 KiB；两份pair scratch共1,058 KiB，超出预算226 KiB。这个算术显示4 MiB能容纳一个pair工作集，或两个独立head工作集，但无法按当前保守分配同时常驻两个完整pair工作集。容量账不代表实际地址映射和bank端口已经闭合。

P26的529 KiB pair scratch已含1个16 KiB raw-QK tile。因此，与有限QK队列合并时只加额外的`(capacity−1)×16 KiB`：1/8/16/19 tiles分别占529/641/769/817 KiB，剩余303/191/63/15 KiB；20 tiles需833 KiB，超出1 KiB；32 tiles需1,025 KiB，超出193 KiB。按逻辑字节数，4 MiB的pair方案最多给raw QK分配19个tile credit；实验显示16个tile时部分路径相对无界情景几乎不变。不过，若按P26将pool分别向上取整到64 KiB bank，其他pool为53 banks、pair scratch为9 banks、额外15个QK tile需4 banks，合计66 banks，超过现有64 banks。16-tile候选只有在跨pool co-pack、地址映射和端口约束允许时才可能装入；单看逻辑字节数无法证明容量闭合。

## 3. 结果

每个tile占16 KiB。表中makespan是单GDN层事件图；partial path是在P24模型中用24层递归事件时间替换原六项GDN主GEMM需求后的部分估计，不是完整TTFT。

| FP32 lanes/cycle | QK容量 | 层makespan (cycles) | SA buffer反压 (cycles) | raw-QK峰值 | P24部分路径 (s) |
|---:|---:|---:|---:|---:|---:|
| 128 | 1 tile | 2,457,510 | 1,630,866 | 1 tile / 16 KiB | 1.048711 |
| 128 | 16 tiles | 2,457,620 | 1,524,180 | 16 tiles / 256 KiB | 1.048716 |
| 128 | 256 credits | 2,457,338 | 0 | 164 tiles / 2,624 KiB | 1.048703 |
| 256 | 1 tile | 1,262,674 | 441,086 | 1 tile / 16 KiB | 0.991359 |
| 256 | 16 tiles | 1,262,590 | 406,864 | 16 tiles / 256 KiB | 0.991355 |
| 256 | 256 credits | 1,262,202 | 0 | 72 tiles / 1,152 KiB | 0.991336 |
| 512 | 1 tile | 813,700 | 0 | 1 tile / 16 KiB | 0.969808 |
| 512 | 256 credits | 814,456 | 0 | 2 tiles / 32 KiB | 0.969844 |

## 4. 结果解释

1. **QK预取深度没有显著改变当前部分路径。** 在1–32 tile的扫描中，单层makespan相对256-credit情景的变化小于900 cycles（500 MHz下1.8 μs/层）；折算到24个GDN层的部分路径，差异不超过约42 μs。128/256 lanes下vector分别占据约2.46M/1.26M cycles，SA有大量可被vector工作隐藏的空闲时间，因此限制QK队列主要增加SA反压，并未明显增加总时间。
2. **深队列可吃掉不成比例的SRAM。** 256-credit情景的raw QK峰值在128 lanes时达到164 tiles，即2,624 KiB；256 lanes时也达到1,152 KiB。把credit限制到16个，raw QK峰值即为256 KiB；单tile队列只需16 KiB。结合P26的529 KiB head-pair scratch候选，避免跨很多head积压raw QK有明显容量价值。
3. **反压cycles不能直接当成性能损失。** 128 lanes、1 tile时SA累计被QK credit挡住1.63M cycles，但vector是主瓶颈，makespan仅比资源需求下界多934 cycles。512 lanes时SA成为主资源；1 tile情景没有QK credit反压，层makespan只比SA需求下界多132 cycles。
4. **容量与makespan并非单调。** FIFO调度顺序会随credit释放时机改变；例如512 lanes下1-tile结果比256-credit快756 cycles。这是离散事件调度次序差异，不能解释成小buffer提高了硬件峰值。后续应固定微架构级仲裁规则，并把SRAM bank服务加入模型。

本结果支持把raw QK按需消费、限制跨head积压作为SRAM设计候选；它**不能**证明单tile SRAM足以承载完整GDN流水。solver RHS、K/V scaled tile、Vnew和state的buffer容量/端口仍待闭合，当前TTFT估计也未覆盖投影、SFU、DRAM/NoC、norm/FFN等完整路径。

## 5. 可复算工件

- Runner：`model_validation/runners/tvsim2_qwen35/run_qwen35_gdn_qk_buffer_backpressure.py`
- JSON：`model_validation/evidence/tvsim2_qwen35/qwen35_gdn_qk_buffer_backpressure/qwen35_gdn_qk_buffer_backpressure_v1.json`
- 运行：`python -m model_validation.runners.tvsim2_qwen35.run_qwen35_gdn_qk_buffer_backpressure`
- 本轮运行研究runner生成上述JSON；未运行测试套件。

## 6. 下一项实验

沿用P26的337/529 KiB scratch分区，为T、paired-RHS solver结果、Vnew和每head双缓冲state建立tile credit与生命周期；将buffer按64 KiB bank映射，分别建模单端口冲突和跨bank并行。先固定向量操作FIFO、SA按chunk/head轮转的确定性仲裁，再测4 MiB下的峰值占用、各端口反压和makespan。只有这一步完成后，才判断“约1 MiB SRAM余量”是否足够。
