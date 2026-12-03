# P70 — Qwen3.5-9B Top8任意端点AnyNet接口校验

日期：2026-12-02  
状态：为Top8＋control涉及的全部总核数生成精确端点anynet网格，并通过BookSim2 smoke。

## 1. 为什么需要本轮

P69的4×4只适用于16端点接口探针，不能冻结P4＋D12。P70改为每个候选独立建网：N个router、N个compute node、每router连接一个node，不添加填充或假想的空闲端点。

## 2. 接口结果

| 总核数 | 网格 | Router/Node数 | 双向router链路 | 平均packet延迟 cycles | accepted packet/node/cycle |
|---:|---:|---:|---:|---:|---:|
| 5 | 2×3 | 5/5 | 5 | 10.862600 | 0.009771430 |
| 9 | 3×3 | 9/9 | 12 | 13.574300 | 0.009694440 |
| 10 | 3×4 | 10/10 | 13 | 13.983100 | 0.009480000 |
| 12 | 3×4 | 12/12 | 17 | 14.667400 | 0.009541670 |
| 16 | 4×4 | 16/16 | 24 | 16.370400 | 0.009541670 |
| 20 | 4×5 | 20/20 | 31 | 17.349600 | 0.009725000 |

所有点均使用0.01 packet/node/cycle的uniform低负载，仅验证anynet配置、路由和返回统计。不同核数的延迟不是架构排名，因为尚未注入候选真实目的端trace，也没有统一floorplan和面积。

## 3. 证据与复现

- 证据：`model_validation/evidence/tvsim2_qwen35/qwen35_anynet_topology_smoke/qwen35_anynet_topology_smoke_v1.json`
- 网络、配置和日志：`model_validation/evidence/tvsim2_qwen35/qwen35_anynet_topology_smoke/artifacts/`
- 测试：`simulator_tests/tvsim2_qwen35/unit/test_qwen35_anynet_topology_smoke.py`

```bash
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_anynet_topology_smoke
python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_anynet_topology_smoke.py
```

下一步可将候选特定的P/D源宿trace映射到这些anynet网络；在此之前不宣称跨候选NoC精细排名。
