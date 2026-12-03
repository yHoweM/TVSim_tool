# JSA R2 加固：SRAM 在途字节（live bytes）峰值占用实测

日期：2026-10-14
状态：完成（2D + 3D 两腿，T=512 / T=1024 两规模全事件实测 + 单测 + 全量回归）

## 1. 动机

R2 返修需要证明：生产形态（Wan 形状 block、task-level 全事件）负载的 SRAM
工作集远小于论文中容量扫描的下限（19 MiB）。此前容量只审计不强制
（`capacity_retry_count`），没有任何占用量测；本工作给 SRAM 组件加上
"在途字节"标量计数并实测峰值，作为容量扫描下限合理性的直接证据。

## 2. 插桩方式

语义：**accept → complete 驻留窗口**。请求被 SRAM accept 时
`live_bytes += size_bytes`，完成事件释放时 `-= size_bytes`，并维护峰值
`live_bytes_peak` 与峰值时间戳 `live_bytes_peak_ps`（峰值只可能在 accept 时
刷新，因此时间戳取 accept 时刻的 `now_ps`）。同时分方向统计
`live_read_bytes` / `live_write_bytes`。全部经 `snapshot()` 导出。

- `tvsim/memory/global_sram.py`（`GlobalSRAM`，memory_router 的片外↔片上
  staging 后端）：`try_accept` 入 pending 后累加，`global_sram_complete`
  弹出时释放。
- `tvsim/arch/sram.py`（`BankedSRAM`，ResourceGraph 的共享 global SRAM
  `rg_global_sram` 和每核 local SRAM）：单 stripe 请求在完成时释放；跨 bank
  请求只计一次全量字节，驻留到最后一个目标 bank 完成（group completion）
  才释放，与完成 token 的产生时机一致。
- 不改 `tvsim/engine/deterministic_cycle_skip.py` 的计数器契约：cycle-skip
  只在静止边界（live=0）触发，且峰值不是线性可累加量，fast-forward 不应
  也无法外推它；跳过的重复段与被观测段完全相同，峰值不变。
- 标量聚合，无逐事件 trace 落盘，磁盘/内存开销为零。

## 3. 单元测试

新增 `simulator_tests/shared/unit/test_sram_live_bytes.py`（3 个用例）：

1. `BankedSRAM` 交错 accept/complete：跨 bank 写请求 512 B + 单 stripe 读请求
   256 B，断言 accept 后 live=768/peak=768@0ps、跨 bank 组完成（10 ps）后
   live=256、全部完成后 live=0 且 peak 保持 768；同时校验 snapshot 字段。
2. 峰值时间戳更新：后续更大的驻留在更晚的 accept 时刻刷新 peak 与
   peak_ps。
3. `GlobalSRAM` 同样交错验证（写 100 B / 读 50 B，peak=150@0ps，完成后归零）。

## 4. 实测配置

复用 `model_validation/runners/tvsim1_wan/run_calibrated_hierarchical_validation.py` 的
`SCALES` / `_wan_config` / `_execution("full_event")` 定义（不改验证 runner
口径），入口脚本为 `experiments/paper_runs/run_sram_occupancy.py`：

- 硬件 `modeled_asic_2d`，8 核；Wan 形状 block ×1、warmup 1、CFG 分支 1、
  fused_tiled attention（kv_tile=64）、int8 GEMM/attention、bf16 norm。
- full-event 腿：`pe_backend=event_driven`、`memory_timing_mode=tile_events`、
  `tile_buffer_slots=2`，system/local DMA burst=4096 B。
- `trace_enabled=False`、`retain_event_history=False`。

## 5. 实测结果

证据文件：`model_validation/evidence/tvsim1_wan/sram_occupancy_t512_t1024.json`
（含两规模全部字段、峰值时间戳、run contract）。
运行日志：`process/tvsim1_wan/jsa_r2_sram_occupancy_run.log`。

| 规模 | makespan (ps) | wall (s) | global SRAM 峰值在途 | local SRAM 峰值在途（8 核一致） |
|---|---|---|---|---|
| T=512  (hidden 256) | 6,832,041,255  | 480.7  | 1,024 B @ 104,000 ps | 9,728 B |
| T=1024 (hidden 512) | 86,220,218,043 | 2,454.2 | 1,024 B @ 104,000 ps | 9,728 B |

对照容量：global SRAM 配置容量 40,894,464 B（39 MiB），每核 local SRAM
131,072 B（128 KiB）。两规模 `capacity_retry_count` 均为 0（无地址越界审计
触发），运行结束 `live_bytes` 全部归零（计数无泄漏）。

要点：

- **global SRAM 峰值在途仅 1 KiB，且两规模完全相同**（峰值均在 104,000 ps 的
  早期填充阶段达到）：在途量由 NoC credit / bank 串行化决定，不随 token 数
  增长。相对 19 MiB 扫描下限低 4 个数量级以上。
- **每核 local SRAM 峰值 9,728 B（9.5 KiB），仅为 128 KiB 容量的 7.4%**，
  同样不随规模增长（T=1024 峰值时间戳约 24.0–24.2 ns 段，分布于各核）。
- 结论支持 R2 论点：生产负载的 SRAM 工作集由在途事务聚合度决定，远小于
  容量扫描下限，容量扫描取 19 MiB 作为下限不丢任何可行设计点。

## 6. 3D 腿与路由不对称核对（2026-10-14 追加）

3D 腿使用相同负载与执行口径，仅把硬件派生参数换成 `modeled_asic_3d`
（global SRAM 38 MiB = 39,845,888 B，聚合 cluster weight buffer 1 MiB/8 banks，
HB-WMEM 权重层 100 GB/s / 2,000 ps；`shared_lpddr5_2d=False`，
`hb_wmem_direct_to_local_sram=False`）。入口同一脚本的 `--hardware 3d`。
证据文件：`model_validation/evidence/tvsim1_wan/sram_occupancy_3d_t512_t1024.json`；
运行日志：`process/tvsim1_wan/jsa_r2_sram_occupancy_3d_run.log`。

### 6.1 3D 峰值在途

| 规模 | makespan (ps) | wall (s) | global SRAM 峰值 | local SRAM 峰值（8 核一致） | weight buffer 峰值 |
|---|---|---|---|---|---|
| T=512  | 6,180,180,296  | 311.0   | 1,024 B @ 104,000 ps | 9,728 B | 16,384 B @ 4,804,759 ps |
| T=1024 | 24,654,395,711 | 1,831.8 | 1,024 B @ 104,000 ps | 9,728 B | 16,384 B @ 4,804,759 ps |

weight buffer 峰值 16 KiB 仅为 1 MiB 容量的 1.6%。三类 SRAM 资源的峰值
**2D 与 3D 完全一致**（global 1,024 B、local 9,728 B），且都不随规模增长。

### 6.2 路由不对称的计数器证据

逐空间流量（`memory_bytes_by_space`；2D 取自同口径的
`model_validation/evidence/tvsim1_wan/calibrated_hierarchical_validation.json`）：

| 空间 | 2D T=512 | 3D T=512 | 2D T=1024 | 3D T=1024 |
|---|---|---|---|---|
| GLOBAL_SRAM read  | 36,798,464  | 21,856,256  | 247,136,256 | 129,171,456 |
| GLOBAL_SRAM write | 14,606,336  | 12,509,184  | 145,334,272 | 50,962,432  |
| HB-WMEM read      | 2,097,152   | 9,699,328   | 94,371,840  | 117,964,800 |
| LPDDR5 read       | 5,922,816   | 5,922,816   | 24,682,496  | 24,682,496  |
| LPDDR5 write      | 7,372,800   | 7,372,800   | 29,425,664  | 29,425,664  |
| weight buffer r/w | 0 / 0       | 14,942,208 / 9,699,328 | 0 / 0 | 117,964,800 / 117,964,800 |

字节级恒等式核对（两规模均成立）：

- `2D global read − 3D global read = 3D weight-buffer read`
  （T=512: 14,942,208；T=1024: 117,964,800）——2D 中经 global SRAM 的权重
  读流量在 3D 中整体搬到了 weight buffer。
- `2D global write − 3D global write = 2D HB-WMEM read`
  （T=512: 2,097,152；T=1024: 94,371,840）——2D 中权重向 global SRAM 的
  驻留写在 3D 中消失。
- 3D 中 `HB-WMEM read = weight-buffer write`（片外权重每次抓取恰好落一次
  buffer）。
- **LPDDR5 读/写两腿逐字节相同**——activation/KV/output 路径不受 3D 权重
  改道影响。

机理解读：task-level tile_events 路径下，2D 无 weight buffer
（`cluster_weight_buffer_capacity_bytes=0`），STATIC_WEIGHT 经
system DMA → global SRAM 驻留（39 MiB 池足以驻留全部 2 MiB 权重，只抓一次，
但被各核反复读，故 global 读含 14.9 MB 权重读）；3D 的 1 MiB weight buffer
是 bounded LRU 驻留池，放不下全部权重导致 HB-WMEM 重抓（T=512 重抓 ~4.6×，
T=1024 每次抓取恰好被消费一次，read=write）。3D makespan 更短
（T=1024 快 3.5×）还叠加了 HB-WMEM 层本身延迟/带宽优势（2,000 ps /
100 GB/s vs 2D 权重所走的 100,000 ps / 51.2 GB/s 通道）。

口径说明：本任务级两腿的 `from_hardware_config` 均保持
`shared_lpddr5_2d=False`，故 2D 腿权重在 per-space 标签上记为 HB-WMEM；
物理路径的不对称（是否经过 global SRAM）由上面的 global/wbuf 字节计数
直接给出，与空间标签无关。生产 case-study runner
（`from_workload_and_hardware`）会给 2D 置 `shared_lpddr5_2d=True`，
把同一物理路径标签为 LPDDR5。

### 6.3 对 fig12(b) 结论的支持

3D 把权重从 global-SRAM 路径剥离后，global SRAM 峰值在途仍是 1,024 B
（与 2D 相同，均在 104,000 ps 早期填充段达到），local SRAM 峰值 9,728 B
不变，新增 weight buffer 峰值 16,384 B。即 fig12(b) 的 flat global-SRAM
扫描是真 headroom 而非盲区：两种架构下实测工作集都比 19 MiB 扫描下限
低 4 个数量级以上。

## 7. 回归

2D 腿后（插桩 + 单测）：`python -m pytest simulator_tests -x -q`
**323 passed**（约 4 min 21 s）。3D 腿后（dispatcher 增 `weight_buffer`
只读属性、occupancy runner 加 `--hardware`）：重跑 323 项收集、`-x`
全量 **exit 0 全绿**（约 4 min 19 s；
日志 `process/tvsim1_wan/jsa_r2_sram_occupancy_pytest.log`）。

## 8. 复现

```bash
PY=/home/yunhao.ma/.conda/envs/turbodiffusion/bin/python
$PY experiments/paper_runs/run_sram_occupancy.py --hardware 2d --scales tokens512 tokens1024
$PY experiments/paper_runs/run_sram_occupancy.py --hardware 3d --scales tokens512 tokens1024
```

T=4096 未跑（2D 全事件腿约 9.7 h，且 T=512→T=1024 峰值已显示不随规模增长）。

## 9. 变更清单

- `tvsim/memory/global_sram.py`：live-bytes 计数 + snapshot 字段。
- `tvsim/arch/sram.py`：live-bytes 计数（含跨 bank 组语义）+ snapshot 字段。
- `tvsim/dispatch/dispatcher.py`：`DiTDispatcher.weight_buffer` 只读属性
  （供证据 runner 取 3D weight-buffer 计数器，不改任何行为）。
- `tvsim/reading_material/memory_hierarchy.md`：第 4 节补一段占用计数说明。
- `simulator_tests/shared/unit/test_sram_live_bytes.py`：新增 3 个单测。
- `experiments/paper_runs/run_sram_occupancy.py`：实测入口（2D/3D 两腿）。
- `model_validation/evidence/tvsim1_wan/sram_occupancy_t512_t1024.json`：2D 证据。
- `model_validation/evidence/tvsim1_wan/sram_occupancy_3d_t512_t1024.json`：3D 证据
  （含 per-space 流量与 weight-buffer 占用）。
- 未动 `paper/`、未动验证 runner 口径、未动 cycle-skip 契约。
