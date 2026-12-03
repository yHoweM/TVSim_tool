# P73 — Qwen3.5-9B BookSim2真实Trace注入接口

日期：2026-12-02  
状态：BookSim2已能直接消费带start/source/destination/packet_count的TVSim流量，并通过定向周期检查和真实trace前缀smoke。

## 1. 适配器与定向校验

- 新增`trace_schedule`、`TraceInjectionProcess`和`TraceTrafficPattern`；不修改BookSim2网络主循环。
- 每个源按start排序，每周期最多注入一个packet；目的端队列与注入队列同步消费，reset可重放。
- 定向4包的`(source, pid, injection_cycle)`为`[(17, 0, 0), (4, 1, 1), (17, 2, 1), (17, 3, 3)]`，与预定0/1/1/3周期完全一致。
- 定向运行注入和接收均为**4 packets**，平均packet延迟**26.000000 cycles**。

## 2. P72真实流量前缀

- 选取完整流**7条**（f00000000–f00000006），共**3,872 packets**、**991,232 bytes**。
- 上限为256 flows/4096 packets，且不截断单条flow；早期大state-load流使实际flow数小于256。
- BookSim2派生注入/接收计数均为**3,872**，packet守恒通过。
- 平均packet延迟：**877.285000 cycles**；平均network延迟：**22.867800 cycles**；平均hops：**4.219010**。
- 该前缀只占完整P72 packets的**0.010552%**，不能外推为全trace或候选排名。

## 3. 边界、证据与复现

- 当前每个flow的packets在源端连续注入，尚未按P72 `leaf_occupancy_cycles`限速；本轮只证明显式源宿和开始周期接口。
- 尚未将本轮延迟回灌TVSim，也未执行完整36,694,272-packet仿真、Ramulator联动、能耗或热评估。

- 证据：`model_validation/evidence/tvsim2_qwen35/qwen35_booksim_trace_smoke/qwen35_booksim_trace_smoke_v1.json`
- 配置、trace、watch与原始日志：`model_validation/evidence/tvsim2_qwen35/qwen35_booksim_trace_smoke/artifacts/`
- BookSim2适配器：`third_party/booksim2/src/trace_schedule.cpp`、`injection.cpp`、`traffic.cpp`

```bash
make -C third_party/booksim2/src -j4
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_booksim_trace_smoke
python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_booksim_trace_smoke.py
```
