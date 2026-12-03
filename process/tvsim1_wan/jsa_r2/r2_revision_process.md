# JSA 二审（R2）修改过程记录

日期：2026-10-12。稿件：TVSim（JSA-D-26-01594）。意见构成：编辑 3 条小修 + 审稿人 2 通过 + 审稿人 3 major revision（4 major + 8 minor）。

## 纪律

- R1 的 `\rev` 橙色全部还原为黑色；R2 新改动用新宏 `\revtwo` / `revblocktwo` 橙色高亮。
- 不碰 `archive/jsa_r1_submission_20260920/`。
- 每阶段 latexmk 编译验证。

## 关键事件：m4 级联（1.3B token 数纠错）

审稿人 minor 4 问"两模型都是 480P 为何 token 8190/32760"。排查发现 **8190 无任何几何出处**（JSON 里是手写 contract，无推导记录），用户确认 1.3B 也应是 32760（832×480@81f → 21 latent 帧 × 1560 token）。

级联修改：
- `tvsim/inputs/AIworkload_config/wan21_1_3b_480p.json`：visual_tokens 8190→32760
- 测试同步：`simulator_tests/shared/unit/test_inputs.py`、`architecture_contracts/test_case_study_contract.py`、`integration/test_wan_workload.py`
- 重跑（`experiments/paper_runs/rerun_1_3b_t32760.sh` + 中断后续跑 ablation 3D）：warmup×2、50-step replay×2、energy×4、ablation 6 腿、summary 合并、production summary 再生
- 旧 T=8190 证据归档 `model_validation/evidence/tvsim1_wan/superseded_t8190/`

**T=32760 新数字（1.3B）**：warmup 103.972/101.506 s（1.0243×）；replay 1682.454/1650.186 s（1.0196×）；static 5419.028/5315.623 s → 静态高估 3.22×；能耗 warmup 35.493/35.777 J、replay 549.495/553.876 J；每核 PE 利用率 23.6–25.3%；naive stale 37/74 HIT、111 stale loads（=11.2 GB）；footprint 604→302 MB。HBF 重定向流量（6.51 GB warmup / 100.714 GB replay）与 T 无关，不变。

**叙事影响**：1.3B 的 3D makespan 收益从 1.136×/1.091× 缩到 1.024×/1.020×，不确定性区间跨 1。按用户事先批准的预案，3D 叙事收窄为"带宽隔离 + 多模型驻留 + EDP"。

## 各意见处理

- E1：Conclusion 加 flash 写寿命/写延迟 1–2 句。
- E2：Notbaly→Notably。
- E3：§4.4 正文点明 TVSim 混合 INT8/BF16 双空间字节 vs SCALE-Sim 单接口 1-byte word。
- m1：§2.2 加术语段（VR / workload contract / frozen production contract / event contract / timing mode / operator envelope / semantic traffic）。
- m2：§4 开头新增 `tab:experiment_modes`（每实验 timing mode + backend）。
- m3：Table 3 caption 写明 BF16 存储 + GEMM 边界量化 INT8。
- m4：§2.1 写明 832×480@81f → 32760 推导；1.3B 全量重跑回填。
- m5：§4.3 加 Cache-DiT 操作点敏感性段（质量-延迟旋钮；2D/3D 比值对操作点不敏感）。
- m6：§2.3.4 加 max(latency, size/BW) 辩护（大流传输带宽项主导；9–19.1% 残差已量化）。
- m7：§4.1.1 写明 168-case 网格（M∈{16..160}×6 个 (N,K)，K≤128 单 fold，无跨 64 深 K-fold）；WS 128×128 恰好 0.000% 故 Fig 5(b) 无柱。
- m8：2.6→3.5× 改为 2.3–3.5×（与 Fig 3(b) 数据一致）；§4.1.2 fixture 的 H 改文字"eight tokens and four attention heads"；§4.2 加 (L,H,I,K) 沿用 EdgeDRNN 原文符号的消歧句；"2× bandwidth" 精确化为"overflow 字节多付一轮 evict-reload = 2× 名义传输时间（等效半带宽）"；"at at" 系 PDF 连字提取假象（"flat at"），改写为 "remains 32 MiB" 规避。
- **M3-1**：§4.3 新增容量 provisioning 段（naive 少报 footprint 一半 → LPDDR5 驻留预算低估 2×），并明确承认 2D/3D 放置比值对评估模式不敏感。
- **M3-2**：§4.4 新增双模式对拍段（同一 block T=512：full-event 7.339e12 ps vs envelope 2.321e12 ps，68.4% gap 来自 staging 链聚合；生产结论声明为 ratio 口径、mode gap 对消；68.38% 已是 Fig 11 最宽不确定界）。
- **M3-3**：`run_2d_3d_case_study.py` 加 `global_sram_capacity_mb` override（同步 patch execution 与 resource graph）；`run_2d_3d_memory_sensitivity.py` 加 SRAM 轴、LPDDR5 轴改 channel 档（6.4/12.8/25.6/51.2/102.4 GB/s）；扫描结果：LPDDR5 轴单调降 1.0243→1.0055 从不倒挂，HBF/容量/SRAM 三轴平；新增 fig12（`paper/figures/fig12_memory_sensitivity/`）；§5.4 新增利用率+敏感性段并收窄叙事。
- **M3-4**：Table 1 转置并加 TransInferSim/ONNXim/PyTorchSim 三行；§2.1 加三家讨论 + SCALE-Sim v2.0.2 vs v3 选择理由；bib 加三条（transinfersim2025 / onnxim2024 / pytorchsim2025）。调研底稿 `process/tvsim1_wan/jsa_r2/simulator_literature_r2.md`。

## 遗留

- Fig 10(b) 手绘 PDF 的 2D 侧 cluster buffer 框需用户手工删除（图源不在仓库）。
- response letter：M3-3 已填；Fig 10(b) 条目待图改后收尾。
- 证据 manifest 需 regenerate（`model_validation/runners/shared/generate_evidence_manifest.py`）——新证据文件加入后哈希全变。
