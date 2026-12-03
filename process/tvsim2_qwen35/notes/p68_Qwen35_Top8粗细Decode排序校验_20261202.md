# P68 — Qwen3.5-9B Top8粗细Decode排序校验

日期：2026-12-02  
状态：完成五条不同Decode路径在h=1089/1985的插值预测—真实操作级事件对照，覆盖全部Top8及P67 control。

## 1. 校验方法

- 粗模型：每个路径原17个锚点的分段线性插值；held-out历史点不参与插值输入。
- 精细对照：已有held-out真实操作级事件锚点；本周期不重复运行这些事件。
- 指标：单步cycles、active energy和Decode-local active EDP。最后一项不是完整服务EDP。
- D8/T16路径同时代表三个Top8配置和P4/SA1/D8/T16 control，因此control不增加独立Decode锚点。

## 2. 数值误差

| 路径 | 历史 | cycles误差 % | active能量误差 % | Decode-local EDP误差 % |
|---|---:|---:|---:|---:|
| d4t8 | 1089 | 0.004041 | 0.000910 | 0.004951 |
| d8t16 | 1089 | 0.000543 | 0.000127 | 0.000670 |
| d12t16 | 1089 | -0.000097 | -0.000024 | -0.000121 |
| d16t16 | 1089 | -0.002385 | -0.000617 | -0.003003 |
| p8_sa2 | 1089 | 0.011068 | 0.004943 | 0.016012 |
| d4t8 | 1985 | 0.006519 | 0.001469 | 0.007989 |
| d8t16 | 1985 | 0.001102 | 0.000258 | 0.001360 |
| d12t16 | 1985 | 0.001943 | 0.000480 | 0.002423 |
| d16t16 | 1985 | 0.001314 | 0.000340 | 0.001654 |
| p8_sa2 | 1985 | 0.010520 | 0.004723 | 0.015244 |

最大绝对cycles误差为 **0.011068%**；最大绝对active能量误差为 **0.004943%**；最大绝对Decode-local EDP误差为 **0.016012%**。

## 3. 排名保持

| 历史 | 指标 | Spearman | 成对反转数 | Top1保持 | Top3保留率 |
|---:|---|---:|---:|---:|---:|
| 1089 | cycles | 1.000 | 0 | True | 1.000 |
| 1089 | active_energy_j | 1.000 | 0 | True | 1.000 |
| 1089 | decode_local_edp_j_s | 1.000 | 0 | True | 1.000 |
| 1985 | cycles | 1.000 | 0 | True | 1.000 |
| 1985 | active_energy_j | 1.000 | 0 | True | 1.000 |
| 1985 | decode_local_edp_j_s | 1.000 | 0 | True | 1.000 |

该校验只支持当前单步Decode插值用于后续粗筛的可信度，不等于完整服务、NoC、DRAM或热闭环。若局部EDP出现排名反转，应在精细阶段保留对应候选，不能只按粗排名删除。

## 4. 证据与复现

- 证据：`model_validation/evidence/tvsim2_qwen35/qwen35_coarse_fine_rank/qwen35_coarse_fine_rank_v1.json`
- 测试：`simulator_tests/tvsim2_qwen35/unit/test_qwen35_coarse_fine_rank.py`

```bash
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_coarse_fine_rank
python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_coarse_fine_rank.py
```

下一步可进入Top候选的NoC/DRAM精细接口核对与最小协同仿真；BookSim2、Ramulator2和风冷热仿真尚未在本轮运行。
