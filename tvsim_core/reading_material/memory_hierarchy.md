# TVSim Memory Hierarchy

本文档说明 TVSim 当前唯一的存储层次实现。参数权威来源是
`tvsim_core/inputs/hardware_config/` 与 `tvsim_core/inputs/AIworkload_config/`；论文 case
study 的运行入口是 `experiments/paper_runs/run_2d_3d_case_study.py`。

## 1. 架构边界

TVSim 是事件驱动的周期级架构模拟器，不是 RTL 或签核级模型。它显式建模：

- PE 阵列与向量流水线的服务时间；
- system DMA 与 per-core local DMA 的 burst、队列和 outstanding 上限；
- credit-based 片上互连；
- global/local SRAM 的 bank 冲突与队列；
- fused attention 的 blockwise QK、在线 softmax/state update 和 PV accumulation 依赖；
- LPDDR5/HB-WMEM 的延迟、带宽、容量阈值和 Ramulator 校准路径；
- Cache-DiT 的 step、CFG branch 和状态依赖。

`makespan_ps` 是调度完成时间。`busy_ps_by_resource` 是资源忙时汇总，不能当作
makespan；各层字节计数也不能直接当作延迟。

## 2. 唯一数据路径

多核与单核共用 `_simulate_block_multicore`，单核只是 `num_cores=1`。正式
`tile_events` 路径中，每个 task 通过 completion token 异步推进以下阶段；同一
core 的有限 buffer slots 和各级资源回压决定可同时在途的 task 数：

| 阶段 | 数据移动或执行 | 主要组件 |
|---|---|---|
| `offchip_region_read` | 从 LPDDR5 或 HB-WMEM 读取实际 operand region | `MemoryRouter` |
| `bounded_landing` | 在有限 global SRAM/weight buffer 中申请、复用或驱逐 region | `StreamingResidencyManager` |
| `local_sram_stage` | 将数据写入目标 core 的 local SRAM | local DMA、`BankedSRAM` |
| `register_file_load` | local SRAM 到寄存器文件 | `RegisterFile` |
| `compute` | GEMM 或向量指令 | PE backend、`VectorPipeline` |
| `register_file_drain` | 从寄存器文件读出结果 | `RegisterFile` |
| `local_sram_drain` | 从 local SRAM 读出结果 | `BankedSRAM` |
| `global_region_drain` | 从有限 global-SRAM result slot 读出结果 | system DMA、NoC、`BankedSRAM` |
| `offchip_region_write` | 将 task result region 写回 LPDDR5 | `MemoryRouter` |

输入 region miss 严格经过片外完成 token 后才能 landing，landing 完成后 task 才能
读取；输出 region 在 global drain 完成后释放物理 slot，再进行片外写回。输入预取
和输出排出可以与其他 task 的 compute 重叠。`operator_envelope` 只保留为明确标注的
诊断路径，不作为正式 production makespan。

### 3D 静态权重路径

3D 配置把 BF16 存储的静态权重放在 35 GB HB-WMEM 中。硬件 profile 定义
`2 x 512 KiB`、每个 4 banks；事件模型使用总容量 1 MiB、8 banks 的聚合 timing
resource，不展开逐 cluster 路由。权重经 hybrid-bonding 逻辑路径进入该资源，再送往
core；驻留管理器按 region 维护 pin、reuse 和 LRU refill，超容量权重不能通过地址
取模覆盖。LPDDR5 只承担
activation、output、KV cache 和 workspace 流量。

### 2D 静态权重路径

2D 配置没有 HB-WMEM 和 cluster weight buffer。静态权重与动态流量共享同一个
32 GB LPDDR5 后端，并经过 system DMA、NoC 和 global SRAM。证据 JSON 中
`HB-WMEM.read` 与 `HB-WMEM.write` 必须严格为零。

## 3. Accepted/Retry 回压契约

所有有限容量资源的 `try_accept(request, now_ps, kernel)` 只返回两种结果：

- `Accepted(completion_token)`：请求已原子接收，完成时产生 token；
- `Retry(reason, wakeup_token, target)`：资源未接收请求，释放容量时产生
  `wakeup_token`。

DMA 收到 `Retry` 后调用 `EventKernel.schedule_after_token` 订阅唤醒。资源释放时
内核在同一模拟时间调度新的 `dma_issue`，不存在固定时间间隔轮询。这个契约使
拥塞表现为真实等待，而不是大量无效事件。

DMA 的 `max_outstanding` 限制同一 engine 所有 active transfers 共享的 burst 在途
总数，`queue_depth` 限制 active transfer 数。NoC 的 credit 一直持有到 downstream 完成并经过 NoC return latency，因而
system DMA、NoC 与 SRAM backpressure 会共同影响 makespan。

## 4. SRAM 模型

`BankedSRAM` 使用 `interleave_bytes` 把地址 stripe 映射到 bank。跨 bank 请求在
接收前检查所有目标 bank 的 queue slot，然后按 bank 聚合事件；这样保留每个
bank 的串行尾延迟，同时避免为大块 transfer 创建逐 stripe Python 事件。

`BankedSRAM` 与 `GlobalSRAM` 都维护 live-bytes 在途占用计数：请求 accept 时
`live_bytes += size_bytes`、完成（跨 bank 请求以最后一个目标 bank 完成为准）时
释放，并记录峰值 `live_bytes_peak` 及峰值时间戳（随 snapshot 导出）。容量仍是
只审计不强制，因此该峰值是"容量约束调度所需工作集"的实测下界，用于 R2 的
SRAM 占用证据（`experiments/paper_runs/run_sram_occupancy.py`）。

`BankedSRAM` 本身仍负责时序和越界审计；正式 `tile_events` 的外部 operand/result
region 由 `StreamingResidencyManager` 在提交 SRAM 请求前执行容量分配。驻留区带
pin/refcount，只有未被消费者持有的 region 才能 LRU 驱逐；容量不足返回 wakeup
token，因而 refill 和等待进入 makespan。

每个 core 的 local SRAM 划分为有限 task operand slots 和动态 local-result pool。
QK score block、softmax probability/state block 和 PV partial-O 只在 local-result pool
中分配，并由 producer-consumer refcount 保持到最后一个消费者读完；空间不足会等待
result-pool credit。完整 `T x T` score/probability 不具有 global-SRAM 或片外 binding。
当前抽象显式建模 block 依赖、字节、bank/RF/PE/vector 时序和容量生命周期，但不模拟
RTL 级数值 datapath 或在线 softmax 控制 FSM。

## 5. Full-event task streaming

`tile_events` 不在 lowering 时构造完整 task tuple。`task_stream.py` 把 GEMM
output tile、普通 vector chunk 和 attention `(head, q_block)` 定义为独立 group；
`RoundRobinScheduler` 只分配 group，`TileEventExecutor` 每核只从 iterator 拉取有限
buffer slots。task ID、依赖、memory spans 和硬件事件与 eager 展开完全相同。

每个 stream task 在生成时带有精确的 local-result 和 compute-token consumer count。
最后一个消费者完成后，executor 回收 local-result allocation、task state 和 task token；
memory-request completion 与 credit wakeup 也采用一次性 token 生命周期。PE/vector 在
正式 case 中只保留累计 busy/action 计数，不保存逐 task history。验证配置仍可保留完整
phase/issue history。

`full_event_streaming_validation.json` 冻结了 eager/streaming 的逐 trace 等价性与生产
preflight。该机制只解决 host-memory 构图问题，不减少硬件事件：14B warmup 仍有
`10,936,579,200` tasks，当前不能直接用于 Table 5/7。后续必须先实现并验证重复硬件
状态的确定性快进，不能回退到 coarse task 或 operator envelope。

## 6. 片外内存模型

`create_memory_backends` 要求分别指定 `hb_wmem_backend` 和
`lpddr5_backend`：

| 空间 | 支持的 backend | 说明 |
|---|---|---|
| HB-WMEM | `fixed`, `analytical`, `hbm3_proxy` | HBM3 只能显式标为时序 proxy |
| LPDDR5 | `fixed`, `ramulator` | Ramulator 用于命令级校准 |
| GLOBAL_SRAM | `GlobalSRAM` | 单核直连路径的片上 staging backend |

提供 `bandwidth_bytes_per_ps` 时，`fixed` 片外端口实例化为带宽排队模型。其服务
时间由固定延迟和排队后的传输时间共同确定。LPDDR5 可选容量阈值模型：

```text
residual_bytes = capacity_bytes - resident_bytes
streaming reads <= residual_bytes: normal service
overflow bytes: evict + reload, modeled as two bandwidth passes
```

这是可审计的 threshold approximation，不是 LRU cache simulation。

Ramulator 校准使用与 analytical backend 对齐的 channel width、transaction size
和峰值带宽。论文只把它作为 DRAM backend 验证，不把 Ramulator 输出与快速模型
的 busy cycles 混写成 scheduled makespan。

## 7. JSA Case-Study Contract

`modeled_asic_3d.json` 与 `modeled_asic_2d.json` 共享以下计算配置：

| 参数 | 值 |
|---|---:|
| compute cores | 8 |
| PE array per core | 64 x 64 |
| clock | 1 GHz |
| scheduler | round-robin tile-to-core |
| local SRAM per core | 128 KiB |
| LPDDR5 | 32 GB decimal, 6.4 GB/s |
| NoC credits | 3 virtual channels x 4 flits = 12 |
| NoC latency | 2 router cycles + 1 link cycle = 3000 ps |

配置差异为：

| 参数 | 3D-HBF | 2D baseline |
|---|---:|---:|
| global SRAM | 38 MiB | 39 MiB |
| cluster weight buffer | 2 x 512 KiB | absent |
| HB-WMEM | 35 GB, 100 GB/s read | absent |
| static weight space | HB-WMEM | shared LPDDR5 |

正式 runner 使用 64 B physical transaction，并保留未压缩 GEMM folds 与 vector
chunks。64 MiB aggregation 只用于标注为 `operator_envelope` 的敏感性诊断，不能
替代正式 `tile_events` makespan。

Wan2.1 case 使用以下混合精度契约：INT8 attention、W8A8 FFN、BF16 nonlinear
和 residual、BF16 weight storage，并在 GEMM 边界记录 `vquant`。因此结果不能
笼统标成 BF16 run。

## 8. 证据与检查

先运行构图、状态上界和 eager/streaming 等价性 preflight：

```bash
python model_validation/runners/run_full_event_streaming_validation.py
```

以下命令是真实 full-event 生产运行，不是当前可快速完成的 smoke test。在重复状态快进
完成并通过 `T=512/1024/4096` 等价验证前，不应启动 14B paired run：

运行单个完整计算 warmup step：

```bash
python experiments/paper_runs/run_2d_3d_case_study.py --model 1.3b --architecture 3d
python experiments/paper_runs/run_2d_3d_case_study.py --model 1.3b --architecture 2d
python experiments/paper_runs/run_2d_3d_case_study.py --model 14b --architecture 3d
python experiments/paper_runs/run_2d_3d_case_study.py --model 14b --architecture 2d
```

每份输出必须包含 workload/hardware SHA-256、模拟 scope、精度、tokens、cores、
DMA channels、NoC 参数、capacity contract、makespan、MAC/vector 计数、各 memory
space 流量、RF/SRAM 字节和 `vector_ops_by_opcode`。

最小回归集：

```bash
pytest -q simulator_tests/unit/test_memory_path.py
pytest -q simulator_tests/architecture_contracts/test_case_study_contract.py
pytest -q simulator_tests/architecture_contracts/test_multicore_resources.py
pytest -q simulator_tests/architecture_contracts/test_blockwise_attention_events.py
pytest -q simulator_tests/architecture_contracts/test_full_event_streaming.py
```
