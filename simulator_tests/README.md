# TVSim_tool test suite

所有测试共享唯一的 `tvsim_core` 内核，并按共享契约、Wan 目标和 Qwen3.5 目标分组。

| 路径 | 范围 | 运行 |
|---|---|---|
| `shared/unit/` | 内核事件、内存、输入、面积、配置和目录结构 | `.tools/tvsim-env/bin/python -m pytest -q simulator_tests/shared/unit` |
| `tvsim1_wan/unit/` | TVSim1/Wan 基础单元测试 | `.tools/tvsim-env/bin/python -m pytest -q simulator_tests/tvsim1_wan/unit` |
| `tvsim1_wan/integration/` | Wan/TinyDiT dispatcher、能耗和内存集成 | `.tools/tvsim-env/bin/python -m pytest -q simulator_tests/tvsim1_wan/integration` |
| `tvsim1_wan/architecture_contracts/` | TVSim1 架构契约和 EdgeDRNN | `.tools/tvsim-env/bin/python -m pytest -q simulator_tests/tvsim1_wan/architecture_contracts` |
| `tvsim1_wan/smoke/` | `tvsim_core` CLI smoke | `.tools/tvsim-env/bin/python -m pytest -q simulator_tests/tvsim1_wan/smoke` |
| `tvsim1_wan/fixtures/` | Wan/TinyDiT 输入 fixtures | — |
| `tvsim2_qwen35/unit/` | Qwen3.5 P/D、GDN/GQA、DSE、NoC/DRAM、热与 ASAP7 | `.tools/tvsim-env/bin/python -m pytest -q simulator_tests/tvsim2_qwen35/unit` |
| `tvsim2_qwen35/smoke/` | Qwen3.5 smoke | `.tools/tvsim-env/bin/python -m pytest -q simulator_tests/tvsim2_qwen35/smoke` |

完整回归：

```bash
.tools/tvsim-env/bin/python -m pytest -q
```

测试目录不使用 `__init__.py`，测试文件不得相互导入。断言应锁定当前硬件和证据契约；配置变化时同步更新测试与报告，不得为通过测试而修改历史证据数值或 `tvsim.*` schema。
