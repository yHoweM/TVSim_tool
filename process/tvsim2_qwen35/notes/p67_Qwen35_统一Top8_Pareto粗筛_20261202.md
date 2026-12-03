# P67 — Qwen3.5-9B统一Top8 Pareto粗筛

日期：2026-12-02  
状态：完成P63/P66服务候选的统一去重、资源manifest、QoS/内容面积门控、三负载Pareto与Top8筛选。

## 1. 筛选口径

- P63/P66每场景36行原始记录，精确去重后为34个规范候选；P4/SA1/D8/T16两个重复来源在浮点容差内一致。并列目标赢家再经全目标支配过滤，避免同一硬件的P-only/固定PD重复占位。
- P64是权重bank机制实验，P65是容量/驻留实验；二者没有同口径多请求服务行，不伪造为新增服务候选。
- 所有34个候选在short/mixed/long均满足既有QoS，且P+D内容面积均小于160 mm²。完整logic die尚未闭合，因此这只是内容面积门控。
- 先保留五种目标的逐场景赢家和平均目标秩均衡点，再按三场景Pareto出现次数、平均目标秩确定其余名额。平均秩只用于确定顺序，不是物理效用函数。

## 2. Top8结果

| 顺序 | 配置 | 选择依据 | Pareto场景数 | mixed面积 mm² | mixed能量/token J | mixed EDP J·s | mixed吞吐 token/s |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | `p1_sa1_d8t16_fixed_prefill` | balanced_mean_rank | 3 | 10.771911 | 0.035217319 | 188555.774 | 50.136767 |
| 2 | `p1_sa2_d8t16_fixed_prefill` | edp_j_s | 3 | 15.083911 | 0.035204936 | 188314.016 | 50.183483 |
| 3 | `p1_sa1_d4t8_fixed_prefill` | audited_pd_area_mm2 | 3 | 9.387305 | 0.035126316 | 193427.873 | 48.747620 |
| 4 | `p1_sa2_d4t8_fixed_prefill` | energy_per_output_token_j | 3 | 13.699305 | 0.035115722 | 193214.464 | 48.786745 |
| 5 | `p8_sa2_d4t8_p_only_fair` | aggregate_output_tokens_per_second, p95_tpot_cycles | 3 | 97.015163 | 0.129506097 | 629679.353 | 55.209097 |
| 6 | `p2_sa1_d8t16_fixed_prefill` | Pareto frequency + mean rank | 3 | 18.362176 | 0.041473886 | 212160.631 | 52.474681 |
| 7 | `p4_sa1_d16t16_fixed_prefill` | Pareto frequency + mean rank | 3 | 35.756498 | 0.055252080 | 272675.295 | 54.392963 |
| 8 | `p4_sa1_d12t16_fixed_prefill` | Pareto frequency + mean rank | 3 | 34.649603 | 0.055035160 | 273242.185 | 54.067011 |

五个必选角色为：最小面积、最低能量/token、最低EDP、最低p95 TPOT/最高吞吐，以及平均目标秩均衡点。D12和D16依靠三场景Pareto与综合排序进入Top8，而非预设16核结论。

均衡点为 `p1_sa1_d8t16_fixed_prefill`。Top8之外的精细排序对照点为 `p4_sa1_d8t16_fixed_prefill`；它不是‘较差设计’，而是用于检查粗细模型是否漏掉优秀候选。

## 3. 面积与资源边界

Top8及control均生成资源manifest，固定500 MHz、128 B/cycle共享DRAM、64-lane/7-cycle/II=1 D-tree和67个P-SRAM bank/core，并记录D核、树数、D-SRAM总bank及P+D面积。160 mm²减去P+D的面积仅是uncore＋白空间预算，不是完整芯片可行性证明。

80 mm²是32 Gb/DRAM die在0.4 Gb/mm²下的stack outline下界，不要求logic填满；160 mm²是当前0.2 Gb/mm²下限对应的上界。旧82.232 mm²不参与筛选。

## 4. 证据、测试与下一步

- 证据：`model_validation/evidence/tvsim2_qwen35/qwen35_topk_pareto/qwen35_topk_pareto_v1.json`
- 表格：`model_validation/evidence/tvsim2_qwen35/qwen35_topk_pareto/top8_metrics.csv`
- 测试：`simulator_tests/tvsim2_qwen35/unit/test_qwen35_topk_pareto.py`

```bash
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_topk_pareto
python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_topk_pareto.py
```

下一步是在Top8＋control上校验粗模型与精细事件的排序，而不是直接宣称Top1为最终芯片。BookSim2、Ramulator2和风冷热仿真仍未在本轮运行。
