# JSA R2 多 fold GEMM 对照 SCALE-Sim 受控实验(2026-10-14)

## 1. 为什么 JSA 论文需要这个实验

R2 返修加固。论文 PE 模型(Eq. 1)对每个 K fold 收 (E-1)+K_k+(F-1) 拍，而现有
SCALE-Sim 对齐证据(`scalesim_differential.json` / `scalesim_differential_ws.json`,
168 case/数据流,MAPE 0.25%/0.35%)的网格 K≤128,OS 侧 `tile_k=K` 永远是单 fold。
审稿人可能质疑:多 fold(K 维超过 fold 深度)时 TVSim 与 SCALE-Sim 是否仍一致?
本实验主动把 K 拉到 8960、fold 深度设为阵列尺寸,实测两家在多 fold 下的行为差异,
并验证差异量是否精确等于 TVSim 每 fold 多收的 (E+F-2)(K_f-1) 项。

附带任务:核对现有 WS 168 case 在 K>array 时 TVSim 侧是否已是多 fold,以及若是,
为何 MAPE 仍只有 0.35%——即 WS 数据流下两家的 fold 语义如何对应。

## 2. 实验配置

- 环境:`/home/yunhao.ma/.conda/envs/turbodiffusion/bin/python`,SCALE-Sim 2.0.2。
- Runner:`model_validation/runners/tvsim1_wan/run_scalesim_multifold_validation.py`(新建)。
- 网格:M∈{64,160} × N∈{64,128} × K∈{256,512,1024,4096,8960} × 阵列{16,32,64,128},
  OS 与 WS 各 80 case,共 160 case。
- TVSim 侧 fold 深度 K_t = 阵列尺寸(与 SCALE-Sim 的物理 fold 对齐);OS 另跑
  tile_k=K 的单 fold 对照组。
- SCALE-Sim 侧:SRAM 每操作数 4096 kB(最大 ifmap 160×8960×1B≈1.4 MB 可放下),
  InterfaceBandwidth=CALC,保证所有 case 计算受限,与既有 runner 同设定。
- SCALE-Sim 内部语义(读源码确认,`systolic_compute_os.py:75-76` /
  `systolic_compute_ws.py:73-74`):
  - OS:Sr=M, Sc=N, T=K,fold 只发生在 M/N,K 连续流式,每输出 tile 只收一次 skew。
  - WS:Sr=K, Sc=N, T=M,`row_fold=ceil(K/arr_row)`,WS 本身就物理 fold K 维。

## 3. 结果(关键数字)

证据文件:`model_validation/evidence/scalesim_multifold.{json,md}`
运行日志:`process/tvsim1_wan/jsa_r2_multifold_run_20261014.log`

**OS 多 fold(80/80 case 全是多 fold,K≥256 > 阵列≤128):**

- MAPE = 159.01%,p90 = 190.24%,max = 192.79%。两家按预期大幅发散。
- 实测差 vs 公式预测差:`delta_pred = tiles_m·tiles_n·(E+F-2)·(K_f-1)`,
  **80/80 case 残差恒为 +1 拍**(mean=min=max=1),即
  `tvsim − scalesim = delta_pred + 1`,+1 是单 fold 证据里已知的每层常数基线偏移。
  公式对发散量的预测达到拍级精确。
- 单 fold 对照组(同网格,TVSim tile_k=K):MAPE = 0.035%,max APE = 0.262%。
  说明发散完全来自 fold 记账方式,不是大 K 下的其他建模误差。
- 代表 case:array=16, M=160, N=128, K=8960(560 fold,80 输出 tile):
  TVSim 2,060,800 拍 vs SCALE-Sim 719,199 拍,实测差 1,341,601 = 预测 1,341,600 + 1。

**WS 多 fold(80 case):**

- MAPE = 0.420%,p90 = 0.902%,max = 0.909%。大 K 下依然对齐。
- 记账经验律 `tvsim − scalesim = −(num_tiles − 1)` 在 80/80 case 精确成立
  (最大偏差 0 拍)。最差 case:array=16, M=64, N=128, K=8960,4480 tile,
  差 −4479 = −(4480−1),APE 0.909%。

**WS fold 语义核对结论(任务 1):**

- 现有 WS 168 case 中 K>array 的 case,TVSim 侧确实已是多 K-tile(如 array=32、
  K=128 → 4 个 K-tile),论文"全部单 fold"的声明只严格适用于 OS runner。
- WS MAPE 仍只有 0.35% 的原因:SCALE-Sim WS 本身按 `ceil(K/arr_row)` 物理 fold
  K 维并逐 fold 收 weight-load/排水 skew,与 TVSim 的 K×N tile 一一对应;
  两边 fold 语义同构,差异只剩每 tile ±1 拍的记账差(经验律 −(ntiles−1),
  在本次 80 case 与此前 168 case 抽样探针中均精确成立)。
- 相对误差 ≈ ntiles/总拍数,所以小网格下 MAPE 极小。

## 4. 结论说明了什么

1. TVSim Eq. 1 的逐 fold fill/drain 记账是**有意识的建模选择**,与 SCALE-Sim OS 的
   K 连续流式语义存在拍级可预测的差:(E+F-2)(K_f-1)/输出 tile。这不是实现对 bug,
   是两种合法的 K 维调度语义;论文引用 SCALE-Sim 对齐证据时应明确其适用范围是
   单 fold(tile_k=K)配置。
2. 在单 fold 配置下,对齐证据在大 K(至 8960)依然成立(MAPE 0.035%),既有
   168 case 结论不受 K 规模影响。
3. WS 数据流两家 fold 语义同构,多 fold 下 MAPE 仍 <1%,跨数据流验证声明在大 K
   下继续成立,无需修改;但论文措辞应把"单 fold"限定在 OS 对照实验上。
4. 回归测试:`pytest simulator_tests -x -q` 全绿(323 项,exit 0),未动 tvsim/
   与 paper/。

## 5. 复跑命令

```bash
cd /home/yunhao.ma/ISA/simulator/JSA
/home/yunhao.ma/.conda/envs/turbodiffusion/bin/python \
    model_validation/runners/tvsim1_wan/run_scalesim_multifold_validation.py
# 回归
/home/yunhao.ma/.conda/envs/turbodiffusion/bin/python -m pytest simulator_tests -x -q
```

全程在内存内完成,SCALE-Sim 临时 topology/config 用 TemporaryDirectory 自动清理,
无 GB 级中间文件(证据 JSON 62 KB,日志 16 KB)。
