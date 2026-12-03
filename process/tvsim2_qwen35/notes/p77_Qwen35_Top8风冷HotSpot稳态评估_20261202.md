# P77 — Qwen3.5-9B Top8风冷HotSpot稳态评估

日期：2026-12-02  
状态：四个Top8配置×三种服务场景的12个Jetson风冷HotSpot稳态点全部完成。

- 边界：80 mm² stack、4 DRAM die＋logic、50°C环境、0.58 K/W风冷等效热阻。
- 总功率直接来自当前服务能量/makespan；P/D动态残余按非SRAM面积、静态按64-KiB bank数分配，属于布局proxy。

| 配置 | 场景 | 平均功率 W | 最高温度 °C | 持续token/s |
|---|---|---:|---:|---:|
| p1_sa1_d4t8_fixed_prefill | short | 1.834389 | 52.100 | 45.049259 |
| p1_sa1_d8t16_fixed_prefill | short | 1.888020 | 52.090 | 46.211706 |
| p4_sa1_d12t16_fixed_prefill | short | 3.168670 | 52.840 | 53.030368 |
| p4_sa1_d16t16_fixed_prefill | short | 3.199378 | 52.850 | 53.342444 |
| p1_sa1_d4t8_fixed_prefill | mixed | 1.712324 | 51.890 | 48.747620 |
| p1_sa1_d8t16_fixed_prefill | mixed | 1.765683 | 51.880 | 50.136767 |
| p4_sa1_d12t16_fixed_prefill | mixed | 2.975587 | 52.690 | 54.067011 |
| p4_sa1_d16t16_fixed_prefill | mixed | 3.005324 | 52.700 | 54.392963 |
| p1_sa1_d4t8_fixed_prefill | long | 1.643378 | 51.770 | 50.800787 |
| p1_sa1_d8t16_fixed_prefill | long | 1.696304 | 51.770 | 52.326365 |
| p4_sa1_d12t16_fixed_prefill | long | 2.876090 | 52.620 | 54.563594 |
| p4_sa1_d16t16_fixed_prefill | long | 2.905301 | 52.630 | 54.896291 |

12/12点均低于85°C，最高**52.850°C**；在该稳态平均功率模型下未施加降频，持续吞吐保持基线。

这不是完整热签核：尚未覆盖瞬态、温度依赖漏电、完整uncore/P&R、全trace反压或实测功耗。

- 证据：`model_validation/evidence/tvsim2_qwen35/qwen35_air_thermal/qwen35_air_thermal_v1.json`
- HotSpot输入、ptrace、floorplan和输出：`model_validation/evidence/tvsim2_qwen35/qwen35_air_thermal/artifacts/`

```bash
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_air_thermal
python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_air_thermal.py
```
