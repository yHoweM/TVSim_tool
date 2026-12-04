# P85 — Qwen3.5-9B完整Trace NoC迭代闭环机制验证

日期：2026-12-04  
状态：缩小依赖图的全部flow已完成真实BookSim2逐轮回灌，并达到延迟映射与逐flow时序不动点。

## 1. 为什么需要这个实验

P84生产锚点包含**94,240 flows / 223,901,184 packets**，当前仅有前缀一次性回灌。本轮先闭合完整trace重新注入和延迟替换机制，避免把生产规模成本或一次性灵敏度误写成闭环。

## 2. 配置与完整覆盖

- 两个P核执行`XLoad → broadcast input_projection → XStore → XLoad`；四个操作均带外部传输。
- 每轮覆盖全部**8 flows / 640 packets / 163,840 bytes**，含广播读、普通读和写。
- 网络为四节点anynet；BookSim2使用真实六列 paced trace、逐flow完成CSV和256-B单flit packet。
- 新延迟按当前start与leaf occupancy重新计算并替换旧值，不累加历史延迟。

## 3. 结果

- 共**4轮**（含最终不动点验证轮）；makespan **1,024 → 1,191 cycles（+167）**。
- 最终轮更新后的延迟映射与输入完全一致；以该映射重放调度后，逐flow start/finish与makespan保持一致。
- 每轮注入/接收packet数守恒，DRAM bytes、NoC bytes与operation count不因反馈改变。

| 轮次 | makespan cycles | flows | packets | 非零延迟数 | 不动点 |
|---|---:|---:|---:|---:|---|
| 0 | 1,024 | 8 | 640 | 8 | False |
| 1 | 1,547 | 8 | 640 | 8 | False |
| 2 | 1,191 | 8 | 640 | 8 | False |
| 3 | 1,191 | 8 | 640 | 8 | True |

## 4. 边界与证据

- 这是缩小依赖图的全trace NoC闭环，不是生产Qwen延迟、完整服务重放或候选排名。
- Ramulator2、NoC/DRAM同时反压、热反馈和beat级RTL耦合仍未闭合。

- 证据：`model_validation/evidence/tvsim2_qwen35/qwen35_fulltrace_noc_fixed_point/qwen35_fulltrace_noc_fixed_point_v1.json`
- 每轮trace、配置、完成CSV与日志：`model_validation/evidence/tvsim2_qwen35/qwen35_fulltrace_noc_fixed_point/artifacts/`

```bash
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_fulltrace_noc_fixed_point
python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_fulltrace_noc_fixed_point.py
```
