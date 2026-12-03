# P74 — Qwen3.5-9B逐Flow限速完成与TVSim回灌

日期：2026-12-02  
状态：BookSim2已支持leaf-occupancy pacing和逐flow完成CSV；同一真实前缀的额外完成延迟已逐op回灌D12事件调度。

## 1. 格式与定向检查

- 新六列格式为`start source destination packets leaf_occupancy_cycles flow_id`；旧四列仍兼容并默认连续注入。
- 第k个packet的计划周期为`start + floor(k × pacing / packets)`，k从0开始；每源每周期最多一包。
- 定向flow 100含2 packets/8 cycles，实际两包在0和4周期注入；完整watch顺序为`[(17, 0, 0), (4, 1, 1), (17, 2, 4), (17, 3, 5)]`。
- 三条定向flow均在CSV中完成且expected/accepted一致。

## 2. 真实前缀逐流结果

- 与P73完全相同的7条flow、3,872 packets； pacing使用P72原始leaf occupancy。
- 平均packet/network延迟：**498.417000/22.861600 cycles**。
- P73未限速packet平均延迟为877.285000 cycles；两者注入包络不同，不能把差值解释为NoC架构优化。

| flow | start | baseline finish | BookSim completion | extra delay |
|---|---:|---:|---:|---:|
| f00000000 | 0 | 32 | 59 | 27 |
| f00000001 | 32 | 1568 | 1783 | 215 |
| f00000002 | 32 | 64 | 92 | 28 |
| f00000003 | 1568 | 3104 | 3507 | 403 |
| f00000004 | 3104 | 4640 | 5231 | 591 |
| f00000005 | 4640 | 6176 | 6963 | 787 |
| f00000006 | 6176 | 7712 | 8695 | 983 |

## 3. 一次性TVSim回灌

- 对7个选中op按`max(0, BookSim completion − baseline finish)`增加完成延迟；非零延迟op共**7个**。
- D12 makespan：**71,940,033 → 71,940,060 cycles**，变化**+27 cycles（+0.000038%）**。
- DRAM bytes、NoC bytes和operation count完全不变；链路/leaf occupancy不延长。

## 4. 边界、证据与复现

- 这是一次性前缀反馈；下游事件时序改变后尚未重新生成并注入新BookSim trace，不能称为全trace迭代闭环。
- 未覆盖完整36,694,272 packets，也未产生Ramulator、能耗、热或候选排名结论。

- 证据：`model_validation/evidence/tvsim2_qwen35/qwen35_booksim_flow_feedback/qwen35_booksim_flow_feedback_v1.json`
- trace、配置、完成CSV和日志：`model_validation/evidence/tvsim2_qwen35/qwen35_booksim_flow_feedback/artifacts/`

```bash
make -C third_party/booksim2/src -j4
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_booksim_flow_feedback
python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_booksim_flow_feedback.py
```
