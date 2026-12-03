# P33 — Qwen3.5 GDN job私有bank地址映射与全端口反压

日期：2026-11-23  
状态：双job私有地址分配、共享＋私有端口调度、五-bank敏感性已完成；24项Hybrid3D测试通过。

## 1. 本轮回答的问题

P32只给共享QK和每head state bank计时，job私有工作区仍只有聚合容量，没有地址和端口。本轮完成：

1. 为每个admitted job分配独立物理bank和动态首适应地址；
2. 将Q/K/V、pairwise decay、solver staging及全部DAG中间张量的本地读写映射到具体bank；
3. 联合P32共享QK/state端口和P33 job私有端口重新调度；
4. 检查全端口调度是否仍容纳双job，以及能否减少物理bank。

所有结果仍以cycles为主。当前默认比较点为单P核、单GDN层、32 V heads、16个c=64 chunks/head、双job＋2 QK。

## 2. 地址分配与生命周期修正

### 2.1 六-bank初始组织

每个job最初保留6×64=384 KiB物理私有bank，与P31/P32将321 KiB逻辑scratch向上取整到384 KiB一致。每个对象使用首适应算法分配连续KiB地址；不同对象只有在生命周期不重叠时才能复用地址。输出在producer发射时分配，在最后consumer完成时释放。

两个job使用不同的私有bank集合，因此私有端口冲突只发生在同一job内；共享QK和每head state bank仍按P32处理。

### 2.2 control的最后使用事件修正

地址审计发现：P31/P32将1 KiB control vectors在solve完成时释放，但FIFO允许Qd/Kd scale晚于solve发射，而Qd/Kd scale仍需读取decay控制信息。现行模型修正为：

```text
control在solve与Qd/Kd scale都完成后才释放
```

该修正消除了“已释放地址仍被读取”的非法路径。P31/P32的off/shared周期和321 KiB峰值经回归后不变，但P32之前文档中的control释放描述应由本段替代。

## 3. 私有端口流量契约

每个job bank均为1024 bit/cycle，即128 B/cycle：

```text
1RW：  port cycles = (read KiB + write KiB) × 8
1R1W： port cycles = max(read KiB, write KiB) × 8
operation service = max(原计算cycles, 所有触及bank的port cycles)
```

操作在整个service期间占用所有触及bank。P32共享QK/state流量保持不变；P33新增以下本地流量：

- producer写入：`kv_scale 64`、`T/Tdecay/Adecay 16`、`decayed Kβ 32`、`solve 64`、`Qd/Kd 64`、`KcS/QdS/Vnew/intra 32`、`state GEMM 64 KiB`；
- Q/K/V输入按32/32/32 KiB读取，control按1 KiB读取；
- T/A decay分别读取16 KiB pairwise-decay；
- solve读取Tdecay 16、decayed Kβ 32、Vβ 32和control 1 KiB，并对32 KiB staging各计一次读和写；
- KcS/QdS各读取32 KiB job输入，64 KiB recurrent state仍在独立state bank计费；
- Vnew读取solve 32和KcS 32 KiB；intra读取Adecay 16和Vnew 32 KiB；
- state GEMM读取Kd 32和Vnew 32 KiB；state epilogue读取64 KiB state-GEMM结果；
- output add读取QdS 32和intra 32 KiB。

这是操作级流量契约，不是逐beat SRAM或RTL验证。权重、Yg、projection、外部输出和其他固定池端口仍不在本轮范围内。

## 4. 一个可检查的峰值地址映射

全1R1W、256 lanes、双job调度在`Solve_h0_c0`发射时达到289 KiB/job峰值，地址如下：

| Job bank | 地址区间KiB | 存活对象 |
|---:|---|---|
| 0 | 0–31、32–63 | Q 32、K 32 |
| 1 | 16–31、32、33–48 | Tdecay 16、control 1、pairwise decay 16 |
| 2 | 0–63 | Kβ/Vβ合计64 |
| 3 | 0–31、32–63 | decayed Kβ 32、solver staging 32 |
| 4 | 0–63 | solve输出64 |
| 5 | — | 未使用 |

容量合计为：

```text
bank 0 = 64 KiB
bank 1 = 33 KiB
bank 2 = 64 KiB
bank 3 = 64 KiB
bank 4 = 64 KiB
总计 = 289 KiB
```

V已在KV scale后释放，bank 1的0–15 KiB为空闲碎片；Q/K和control此时仍存活，Qd/Kd输出尚未与solve工作区重叠。JSON保存了每个配置自身的峰值map，并验证同bank对象不重叠、地址不越过64 KiB。

## 5. 全端口双job cycles

下表比较相同共享端口下“只审计job地址”与“加入job私有端口”的差异。六-bank和五-bank全端口结果逐周期相同。

| FP32 lanes/cycle | 端口配置 | P32共享端口cycles | P33全端口cycles | 增幅 | P33部分路径cycles |
|---:|---|---:|---:|---:|---:|
| 128 | 1RW | 3,046,782 | 3,930,372 | +29.001% | 559,704,082 |
| 128 | 1R1W | 2,784,698 | 3,506,814 | +25.932% | 549,538,690 |
| 256 | 1RW | 2,054,340 | 2,898,180 | +41.076% | 534,931,474 |
| 256 | 1R1W | 1,792,098 | 2,474,622 | +38.085% | 524,766,082 |
| 512 | 1RW | 1,533,894 | 2,390,276 | +55.831% | 522,741,778 |
| 512 | 1R1W | 1,271,890 | 1,966,718 | +54.630% | 512,576,386 |

P32显著低估了全端口下的递归时间。私有读写不仅增加vector busy，也会推迟SA依赖和下一chunk状态链；高lane配置的相对增幅最大。

双job全端口资源账目：

| FP32 lanes/cycle | 端口 | SA busy cycles | Vector busy cycles |
|---:|---|---:|---:|
| 128 | 1RW | 1,113,600 | 3,832,832 |
| 128 | 1R1W | 1,113,600 | 3,505,152 |
| 256 | 1RW | 1,113,600 | 2,800,640 |
| 256 | 1R1W | 1,113,600 | 2,472,960 |
| 512 | 1RW | 1,113,600 | 2,292,736 |
| 512 | 1R1W | 1,113,600 | 1,965,056 |

## 6. 五-bank结果：释放128 KiB，不增加cycles

全端口调度改变了事件重叠：所有lane和单/双job配置的实际地址峰值均为289 KiB，而不是无端口/P32调度下的321 KiB。峰值map只使用bank 0–4，因此增加五-bank敏感性：

| 配置 | 静态scratch/job | 双job逻辑scratch＋2 QK | 独立bank总量 | 4 MiB余量 | cycles变化 |
|---|---:|---:|---:|---:|---|
| 6 bank/job | 321 KiB | 674 KiB | 832 KiB | 0 | 基线 |
| 5 bank/job | 289 KiB | 610 KiB | **704 KiB** | **128 KiB** | **0** |

五-bank在全部lane和1RW/1R1W下均满足：

- 地址分配无失败、无capacity stall；
- 与对应六-bank配置的makespan完全一致；
- 双job独立bank从`2×384+64=832`降为`2×320+64=704 KiB`；
- `3,264+704=3,968 KiB`，在4 MiB中留下128 KiB，可提供给后续FIFO或其他固定池。

这不是对任意调度器都成立的全局最小值，而是**当前FIFO、DAG和全端口流量契约下，经过逐事件地址验证的五-bank可行映射**。若后续新增tensor、改变调度或放松端口，必须重新检查是否回到六-bank需求。

## 7. Stall与双job收益

双job全端口的私有port stall较小，主要周期代价仍来自service延长和依赖推迟：

| 配置 | SA job-port stall | Vector job-port stall |
|---|---:|---:|
| 1RW，所有lane | 256 cycles | 256 cycles |
| 1R1W，所有lane | 0 | 1,024 cycles |

双job相对单job的全端口收益仍然明确：

| FP32 lanes/cycle | 1RW双job节省 | 1R1W双job节省 |
|---:|---:|---:|
| 128 | 951,036 cycles（19.483%） | 1,046,914 cycles（22.990%） |
| 256 | 951,036 cycles（24.707%） | 1,046,914 cycles（29.729%） |
| 512 | 951,036 cycles（28.463%） | 1,046,914 cycles（34.739%） |

因此，当前全端口候选不是退回单job，而是：**双job、每job五个64 KiB私有bank、2 QK、总计704 KiB独立job/QK bank预算，并保留128 KiB余量。**

## 8. 结论边界

- 首适应地址只证明本次回放可行，不证明全局最优布局或最小bank数下界。
- 289 KiB是全端口事件调度产生的实测峰值，不能无条件替换其他调度器的321 KiB保守容量。
- job本地流量已建模，但权重、Yg、projection和固定池端口仍未进入统一时间线。
- DRAM/NoC、SFU、norm/Z门控、FFN和热约束仍未闭合。
- FP32 SA实现、混合精度数值正确性和实际kernel路径仍未验证。
- P24部分路径不是最终TTFT；当前也不能据此宣称完整能耗或面积收益。

## 9. 可复算工件与验证

- 地址与流量：`model_validation/runners/tvsim2_qwen35/gdn_job_bank.py`
- P33 runner：`model_validation/runners/tvsim2_qwen35/run_qwen35_gdn_job_bank_ports.py`
- 联合调度：`model_validation/runners/tvsim2_qwen35/run_qwen35_gdn_intermediate_backpressure.py`
- 结果：`model_validation/evidence/tvsim2_qwen35/qwen35_gdn_job_bank_ports/qwen35_gdn_job_bank_ports_v1.json`
- 测试：`simulator_tests/tvsim2_qwen35/unit/test_qwen35_gdn_job_bank_ports.py`

```bash
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_gdn_job_bank_ports
python -m pytest simulator_tests/tvsim2_qwen35/unit -q
```

验证结果：**24项测试全部通过**。覆盖P31/P32回归、地址不重叠、control生命周期、全端口cycles、五-bank等价性、704 KiB容量及非法参数。

## 10. 下一步

把state/Yg固定池和projection数据流加入同一地址/端口时间线，并明确128 KiB余量是否用于FIFO。随后接入DRAM/NoC服务，重新检查五-bank调度是否仍成立；在此之前不冻结最终TTFT或完整SRAM配置。
