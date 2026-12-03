# P69 — Qwen3.5-9B BookSim2/Ramulator2最小闭环

日期：2026-12-02  
状态：完成BookSim2→TVSim平均完成延迟回灌，以及真实Ramulator2→TVSim EventKernel多请求回调。两者尚未形成三工具联合逐事件闭环。

## 1. BookSim2配置与负载

- 选择Top8中的P4/SA1/D12/T16，仅因其16端点便于映射4×4 mesh做接口敏感性；这不冻结P4/D12，也不得把该4×4直接用于其他候选的跨配置排名。
- 每flit 2048 bit＝256 B，每packet一个flit，4 VC、DOR、transpose随机流量。
- D12 h=1024事件的NoC bytes和cycles给出平均每节点offered rate为 **0.031864984 packet/cycle**。

| 负载 | 平均packet延迟 cycles | accepted packet/node/cycle | 平均hops |
|---|---:|---:|---:|
| 1x | 16.022700 | 0.032041700 | 3.499190 |
| 2x | 16.052000 | 0.063302100 | 3.484370 |

## 2. TVSim回灌

将1×负载平均packet延迟向上取整为 **17 cycles**，只延长外部/激活操作的完成时间，不延长链路或DRAM占用。D12基线为 **71,940,033 cycles**，回灌后为 **71,940,612 cycles**，变化 **0.000805%**。操作数、DRAM bytes和NoC bytes均不变。

这证明NoC延迟可以影响真实依赖图时序，但仍是统一平均延迟，不是逐packet BookSim2协同反压。

## 3. Ramulator2真实请求

- 实际transaction粒度：**32 B**；发送32个读/写请求，其中读24、写8。
- 完成callback：**32**；队列重试：**0**；延迟范围：**36–128 cycles**。
- DRAM请求与row hit/miss/conflict均完成守恒；kernel终点为186250 ps。
- 当前仅验证Ramulator→TVSim事件回调，尚未把该延迟回灌到D12调度。

## 4. 证据与复现

- 证据：`model_validation/evidence/tvsim2_qwen35/qwen35_fine_backend_smoke/qwen35_fine_backend_smoke_v1.json`
- BookSim2配置和原始日志：`model_validation/evidence/tvsim2_qwen35/qwen35_fine_backend_smoke/artifacts/`
- 测试：`simulator_tests/tvsim2_qwen35/unit/test_qwen35_fine_backend_smoke.py`

```bash
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_fine_backend_smoke
python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_fine_backend_smoke.py
```

下一步是把TVSim的真实目的端/字节trace注入BookSim2，并把Ramulator完成延迟接入同一操作依赖图；在此之前不宣称完整三工具协同仿真。
