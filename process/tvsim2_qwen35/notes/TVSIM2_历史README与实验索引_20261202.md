# TVSim / DRAMStacker

当前工作命名为：**TVSim2.0: A Thermal-Aware Vertical Simulation Framework for Design Space Exploration of Memory-Stacked Edge Accelerators**。

本仓库包含两条共享仿真与验证基础设施的研究线：

- **TVSim / JSA（已接收）**：面向文生视频扩散 Transformer 的事件驱动加速器模拟器，覆盖 Wan2.1、Cache-DiT、PE/vector、SRAM、DMA、NoC、片外存储、能耗和面积建模。
- **DRAMStacker / FGCS（当前主线）**：面向边缘端混合线性注意力 LLM 的 3D 堆叠 DRAM—计算—SRAM 联合架构研究。当前重点是 Qwen3.5-9B 的 GDN/GQA/FFN Prefill/Decode 流式数据流、离散事件时序和 SRAM 容量/反压。

`HyLA-Explorer` 是 DRAMStacker 内部的设计空间探索模块名称，不是独立论文或另一套模拟器。旧 Qwen3/Llama 稠密 GQA 实验已归档，不再作为当前结论来源。

## 1. 当前研究范围

### 1.1 DRAMStacker 目标负载

| 项目 | 当前口径 |
|---|---|
| 主模型 | Qwen3.5-9B 文本骨干：24 层 GDN、8 层 Full-GQA |
| 辅助模型 | MiniCPM-SALA-9B；尚未形成与 Qwen3.5 同等级的端到端事件证据 |
| 工作负载 | B=1/2/4/8、Lin=Lout=256/512/1024；P49完成B=8、Lin=1024的锚点插值完整Lout序列；P50完成同范围四请求合成trace混合调度；P60以顺序B=P微批比较固定B8的P1/P2/P4/P8 |
| 精度 | FP8 权重/激活、BF16 vector/SFU；GDN 参考递归路径的 FP32 中间值和状态单独建模 |
| 暂不支持 | 视觉、多模态和 MTP；逐token全事件回放、生产到达trace、操作级多请求DAG与真实QoS尚未闭合 |

### 1.2 当前审计配置与未冻结项

P17–P81 的可复算结果采用500 MHz；早期完整Prefill基线为8P、每核一个128×128 SA，Decode从D1/D2/D4/D8扩展至P66的P4＋D4/D8/D12/D16对照，均采用64-lane D-tree。P38–P39 完整 Prefill 主候选为 full-H＋双输入组＋广播、67 banks＝4.1875 MiB/core；P35–P37 的较小 SRAM 数字是历史单层基线。P40–P42是P-only Decode基线，P43是单D核全batch候选，P44是多D核N/head切分与激活互连proxy，P45是D-SRAM共享与D-tree物理重估，P46统一1RW事件与物理bank，P47加入真实共享激活producer写事件和地址映射，P48形成单请求Prefill→首步Decode时间线，P49完成锚点插值的完整Lout序列积分，P50完成合成多请求P-only/固定PD/P借用Decode调度，P51完成3种Lout混合×3种到达间隔的敏感性扫描，P52完成显式QoS下的Prefill带宽优先与P借用门控，P53完成QoS阈值选择分区，P54补全D1/D2/D4/D8完整Lout DSE，P55完成D4/D8多请求QoS与面积能效对照，P56完成D8每核T4/T8/T16/T32完整Lout DSE，P57完成树数候选多请求QoS Pareto，P58完成D4每核T4/T8/T16/T32完整Lout DSE，P59确认D4/T8取代D4/T16后的三候选服务层Pareto，P60完成固定B8顺序微批的P1/P2/P4/P8服务DSE，P61完成P1/P4/P8与三组D候选的联合邻居Pareto，P62补齐P2并形成完整4×3 P/D服务网格，P63完成共享Bank双SA真实事件与服务DSE，P64完成第二权重bank机制扫描，P65完成P/D SRAM容量与驻留DSE，P66完成固定P4/SA1/T16下D4/D8/D12/D16扩展对照，P67完成统一Top8 Pareto粗筛与外部control，P68完成五条Decode路径的粗细排序校验，P70完成任意端点AnyNet接口校验，P69完成BookSim2/Ramulator最小闭环，P71完成NoC源宿契约，P72完成真实时序NoC流量导出，P73完成BookSim2显式trace注入与小规模真实前缀校验，P74完成逐flow pacing、完成记录和一次性TVSim回灌，P75完成真实32-B多通道Ramulator请求及逐op DRAM回灌，P76完成四个Top8配置的统一NoC前缀对照，P77完成四候选三场景的风冷HotSpot稳态评估，P78完成四候选真实DRAM与NoC联合前缀回灌，P79形成当前均衡候选及最终评估包，P80补齐SA2候选的后端等价与风冷证据，P81补齐P2候选的新NoC、联合回灌与风冷证据。它们都是**数据流和模型开发基线**，不是已经冻结的最终芯片。

以下仍是 DSE 变量，不能把不同过程文档中的面积、带宽和周期直接拼接：

- 8P、8P+8D、12P+4D 等核心组成及 P/D 职责；
- DRAM die 数、总容量、channel 映射和持续带宽；
- P/D SRAM 容量、bank/端口、FIFO 与 NoC；
- Decode 多步权重跨 batch 复用和 Prefill/Decode 混合调度。

当前论文主线面向 **FGCS**。`process/tvsim2_qwen35/notes/` 是按时间推进的研究记录，后文档可以修正前文档；历史投稿方向和旧配置不应视为现行结论。

## 2. 实现状态与证据等级

| 模块 | 当前状态 | 不能据此声称的内容 |
|---|---|---|
| TVSim Wan/TinyDiT | 完整事件调度、Cache-DiT、可插拔 PE/内存后端、trace、能耗/PPA；JSA 工作已接收 | 不是 RTL、物理签核或真实芯片测量 |
| Qwen3.5 GDN/GQA/FFN tiling | P38 已把32层、FFN、checkpoint和LM Head接入全局事件；GQA/FFN为宏事件 | 不是生产kernel、RTL或最终TTFT |
| Prefill Tier-0/Tier-1 | 理想 MAC、SA fill/drain、online-softmax proxy、FFN SiLU 和 SP DSE | 历史筛选结果，不是最终 TTFT |
| GDN chunk=64 递归事件图 | 已有 SA/vector DAG、chunk 状态依赖、有限 QK/job credit 和逐 tensor 生命周期 | FP32 SA 实现、数值精度和真实 kernel 尚未闭合 |
| GDN SRAM bank | P35 已联合输入/Out投影、state/Yg/X、权重refill与保守DRAM/NoC/DMA事件；单输入组SP=4可回放 | 逐link NoC路由、命令级DRAM仍未闭合 |
| GDN 8P全局广播 | P37 已联合8核事件、共享DRAM仲裁、leaf FIFO和同步反压；32 KiB双槽为拐点 | 不是逐beat multicast |
| 完整Prefill与FFN容量 | P38 full-H需4.1875 MiB；双组不增加该总容量；完整8P广播/单播已回放；P60为P1/P2/P4重分完整词表LM Head | P38历史单核只保留8P LM Head切片，不是完整P1基线；不含最终架构签核 |
| Decode 与端到端服务 | P40–P41完成P-only负载闭环；P43完成单D核全batch D-tree与T=2B周期拐点；P44完成多D核N/head切分；P46完成1RW时序重建；P47闭合显式输入producer写事件；P48完成单请求Prefill→首步Decode；P49完成锚点插值Lout积分；P50完成三种混合服务策略与共享DRAM限速；P51完成到达/Lout敏感性矩阵；P52完成QoS下Prefill优先与P借用门控；P53完成QoS阈值选择分区；P54补全D核完整Lout DSE；P55完成D4/D8多请求QoS对照；P56扫描D8每核树数；P57完成树数候选QoS Pareto；P58扫描D4每核树数；P59更新三候选服务层Pareto；P60完成固定B8微批P核数对照；P61完成P/D联合邻居Pareto；P62完成完整4×3 P/D服务网格；P63完成共享Bank双SA服务对照 | 完整Lout不是逐token事件回放；P50–P53不是操作级多请求DAG，生产trace、真实SLA和EOS未闭合；P60–P63微批组合不是合并B8 DAG，P2 SA2、D8/T8、SRAM/DRAM及其他D配置未扫描 |
| 能耗/面积/热 | P39/P42完成Prefill/Decode能量；P43–P44对比D/P能耗、EDP和P闲置SRAM漏电敏感性；P45加入共享D-SRAM、D-tree面积与静态漏电；P46统一1RW端口；P47加入共享SRAM读写能耗；P48–P49加入双阶段P/D闲置漏电；P50–P63按全局makespan积分静态漏电；P60–P63加入P核＋D审计面积proxy | 不含完整SA/vector/SFU/clock闲置功率、额外布线能耗、全SoC功率、实测能耗或热签核 |

**时间口径：**DRAMStacker 的过程结果优先报告 cycles。只有明确标注频率时，才可同时给出秒；部分路径 cycles 不得写成最终 TTFT。

## 3. 当前 Qwen3.5 离散事件基线（P31–P81）

P34的SP=4 MiB单输入组候选为：

```text
Q/K/V按最后使用释放；K等待KVscale和QdKd两个consumer
2个独立job＋2个raw-QK tile；每job 6×64 KiB私有bank
动态首适应地址；实测live peak = 321 KiB/job
QK bank的0/16 KiB存QK，32/48 KiB复用为两个Out staging
state/X/Yg/权重与控制等固定池 = 3,264 KiB
总计64 banks = 4 MiB；weight slices兼作refill流缓冲，无额外整bank FIFO余量
```

P35新增每宏块96次Q/K/V/Z投影、1次打包b/a投影、X装载，以及输入/Out权重的DRAM/NoC/DMA流。基线采用64 GB/s/core持续DRAM、2048 bit/cycle NoC和1024 bit/cycle/bank本地端口：

| FP32 lanes/cycle | 1RW单组 | 1RW双组 | 1R1W单组 | 1R1W双组 |
|---:|---:|---:|---:|---:|
| 128 | 11,492,336 | 9,873,776 | 7,629,936 | 6,718,408 |
| 256 | 10,828,784 | 9,832,304 | 6,593,904 | 5,725,704 |
| 512 | 10,551,792 | 9,814,992 | 6,322,672 | 5,708,752 |

双输入组降低6.98%–14.08%的层cycles，但需要66 banks＝4,224 KiB＝4.125 MiB，不是SP=4映射。1RW下512 KiB权重读＋refill写需8,192 cycles，不能藏入4,350-cycle SA服务；1R1W可隐藏。256 lanes、1R1W、双组时，32/64/128 GB/s分别对应9,692,680/5,725,704/5,709,320 cycles，当前情景的带宽拐点在64 GB/s/core附近。

当前无跨宏块权重复用的外部流量基线为518 MiB/P-core/GDN layer，其中权重514 MiB。P35还修复了旧事件顺序掩盖的K提前释放问题：K必须等待`KVscale`和`QdKd`都完成。以上均为操作级保守资源占用结果，不是命令级DRAM、逐beat NoC或最终TTFT。

P36扫描0–16 MiB跨宏块权重驻留。64 GB/s＋1R1W下所有驻留点的makespan不变；采用5.28 pJ/B DRAM与5.5983 mW/64-KiB-bank漏电敏感性时，所有非零cache的“DRAM节省−新增漏电”均为负。1RW下32 tiles仅降低9.08%–10.00% cycles，且包含8-bank组织本身的端口收益。因此当前不优先采用大权重cache。

P36理想8P同步广播将无cache DRAM流量从4,144降至546 MiB/layer，但NoC leaf仍为4,144 MiB；等聚合带宽理想上界为5.4626倍。

P37已把8核、共享round-robin DRAM、独立NoC/DMA leaf、FIFO和本地事件放进同一全局时间线。单GDN层64 GB/s、32 KiB FIFO、单组时，公平unicast/广播为36,171,776/6,823,280 cycles，收益5.3012倍；16/32/64 KiB FIFO证明32 KiB双槽是拐点。

P38进一步覆盖24层GDN＋8层Full-GQA＋32个FFN＋LM Head，并显式计入X checkpoint、GDN state和KV写回。full-H与2 MiB persistent state/KV共同驻留需要4,288 KiB＝67 banks＝4.1875 MiB，不能再称为4 MiB；双输入组复用FFN控制bank，总容量仍为67 banks。

| P38配置 | SRAM/core | 全局cycles | @500 MHz |
|---|---:|---:|---:|
| 8P full-H Unicast 64 GB/s | 4.1875 MiB | 3,672,950,177 | 7.345900 s |
| 8P full-H Broadcast 64 GB/s | 4.1875 MiB | 548,390,889 | 1.096782 s |
| 同上＋双输入组 | **4.1875 MiB** | **527,554,089** | **1.055108 s** |
| 8P stream-Downacc Broadcast | 4 MiB | 745,277,417 | 1.490555 s |

完整Prefill广播收益为6.6977倍；DRAM从425,808.75降至56,320.75 MiB，但NoC leaf保持425,808.75 MiB。相同单输入组下，full-H用额外192 KiB较stream-Downacc降低26.42% cycles，并消除48 GiB/P-core Downacc本地读写。以上仍是宏/细粒度混合事件结果，不是最终TTFT。

P39按实际cycles积分动作级能量和漏电。8P full-H单组Broadcast/Unicast为19.975/40.772 J、21.908/299.507 J·s，广播能耗降低51.01%、EDP降低92.69%，但平均建模功率由5.55升至18.21 W。full-H相对stream能量降低4.85%、EDP降低29.99%；双组full-H为19.850 J、20.944 J·s，是最佳8P及batch归一化EDP点。零漏电时广播/full-H/双组直接能量收益分别降至10.92%/0.218%/0%，因此full-H和双组主要证明性能与EDP优势。10组系数敏感性下8P EDP排序不变；NoC上游、PHY、clock和其他SoC功率仍未闭合。

P40建立B=8、Lin=1024后的首个cached Decode step，显式覆盖M=1 GEMV、GDN固定状态读—更新—写、GQA 128-token历史KV分块、当前KV追加、online softmax、FFN和LM Head。逐事件MAC与独立闭式复算误差为0：body为7,023,427,584 MAC/core，含padding LM Head合计8,042,643,456 MAC/core。

| P40配置 | 全局cycles | @500 MHz | DRAM总量 |
|---|---:|---:|---:|
| 8P Unicast 64 GB/s，32 KiB FIFO | 459,782,369 | 0.919565 s | 54,663.375 MiB |
| 8P Broadcast 64 GB/s，32 KiB FIFO | **71,232,137** | **0.142464 s** | **8,477.375 MiB** |
| 8P Broadcast 128 GB/s，32 KiB FIFO | 68,049,033 | 0.136098 s | 8,477.375 MiB |
| 8P Broadcast 64 GB/s，16 KiB FIFO | 131,569,297 | 0.263139 s | 8,477.375 MiB |

Decode广播收益为6.4547倍，DRAM降低84.4917%，NoC leaf仍为54,663.375 MiB。带宽加倍只降低4.469% cycles；16 KiB单槽相对32 KiB双槽慢1.8470倍。P-only body的端到端SA利用率为0.6018%，说明大SA并非高效GEMV引擎；该结果支持后续D核/P-D DSE，但尚不证明任何D核配置最优。以上均为单step TPOT proxy，不是完整Lout或混合服务结果。

P41完成12个B/Lin首步点和3个Lout末步端点，并将LM Head泛化为`ceil(1940/B)` tiles/core，保证小B也覆盖完整词表；非128对齐KV尾块按精确bytes计时。Lin=1024首步B=1/2/4/8分别为66,763,953/67,164,397/67,976,857/71,232,137 cycles，B=1→8延迟增加6.693%，聚合token/s提高7.498倍。B=8、Lin=1024首步到Lout=1024末步，history KV/core从16增至31.96875 MiB（+99.805%），但cycles只从71,232,137增至72,278,473（+1.469%），DRAM增加1.507%。当前约2K上下文仍由6,598 MiB/core固定body权重流主导；该结论不能外推到更长上下文或D核。端点扫描不等于逐step完整Lout积分，不能据此报告平均TPOT。

P42完成20个Decode配置的动作级能量和200组敏感性。8P Broadcast/Unicast 64 GB/s为0.957547/3.545091 J、0.136416/3.259941 J·s，广播能量降低72.9895%、EDP降低95.8154%，零漏电能量收益为32.5426%；128 GB/s Broadcast在全部敏感性下EDP最低。主64 GB/s Broadcast的NoC leaf和SRAM漏电分别占能量47.888%/44.644%。Lin=1024时B8能量/batch最低0.119693 J，但B4的EDP/batch最低0.016794 J·s，较B8低1.516%；9/10组系数保持B4拐点，零漏电时转为B8。首步到Lout=1024末步KV传输能量增加99.746%，总能量仅增加0.859%，EDP增加2.341%。以上均为单step模型能量，不是实测功耗或全Lout能耗。

P43建立单D核全batch D-tree事件图：线性层共享一份权重，GDN state/GQA KV按batch复制并显式限制buffer生命周期，不假设B份状态容量。64 GB/s下T=2B为各B周期拐点，T=B约慢2倍，继续加树仅改善约0.1%。事件流水已统一为ASAP7 RTL验证的7 cycles、II=1，并重建全部结果。

| B / 平衡T | P cycles | D cycles | D能量/batch | D EDP/batch | EDP/batch降低 |
|---|---:|---:|---:|---:|---:|
| 1 / 2 | 66,763,953 | **64,729,745** | 0.158751 J | 0.020552 J·s | 3.970% |
| 2 / 4 | 67,164,397 | **67,305,445** | 0.082042 J | 0.011044 J·s | 39.311% |
| 4 / 8 | 67,976,857 | **72,505,461** | 0.043697 J | 0.006336 J·s | 62.268% |
| 8 / 16 | 71,232,137 | **82,905,501** | 0.024524 J | 0.004066 J·s | **76.153%** |

D/B8/T16比8P慢16.39%，但能量/batch降低79.511%，NoC从54,663.375降至8,475.156 MiB，DRAM几乎不变。D-tree总体利用率为75.769%，而P-only body SA为0.6018%；两者面积和compute leakage尚未纳入，不能据此宣称D-only全面占优。下一步是多D核N/head切分和P/D闲置功率。

P44完成D1/D2/D4/D8×B1/2/4/8×ideal/explicit共32个多D核Decode事件点。线性/LM N tile保留全B和完整K，不需要跨核partial-sum；GDN/GQA按head/group切分，GDN state同步拆分，权重DRAM总量不随D核数增长。新调度器区分DRAM raw传输、D-tree compute和leaf消费，避免把不同N-slice人为串行化。explicit按每线性tile的全B输入计入共享激活存储/NoC，B8额外473.375 MiB；ideal仅为下界。

| B8、explicit、64 GB/s、7-cycle D-tree | cycles | 能量/batch | active EDP/batch | 含8P闲置SRAM漏电EDP/batch |
|---|---:|---:|---:|---:|
| D1/T16 | 86,532,109 | **0.025367 J** | **0.004390 J·s** | 0.015624 J·s |
| D2/T16 | 75,478,236 | 0.031409 J | 0.004741 J·s | **0.013289 J·s** |
| D4/T16 | 71,997,640 | 0.044258 J | 0.006373 J·s | 0.014150 J·s |
| D8/T16 | **70,681,263** | 0.070276 J | 0.009934 J·s | 0.017430 J·s |

D8只比8P快0.777%，不能据此证明能效合理；D1的D-side active EDP最低，但吞吐不足。加入固定8P×67-bank闲置SRAM漏电敏感性后，B8的D2 EDP/batch相对P-only降低22.069%，成为P44系统proxy拐点；B4也转向D2，B1/B2仍为D1。该闲置项不是完整P核功率，D-tree面积/compute leakage、D-SRAM共享组织和完整混合服务仍未闭合，因此尚不能冻结D2为最终配置。

P45进一步把D-SRAM改为逐层state/KV私有工作集＋全局256 KiB共享激活SRAM，不再给每个D核复制67 banks。D1/D2/D4/D8总bank分别为46/46/48/52；保留7-cycle P44重建结果的cycles和动态动作能量，只替换旧SRAM漏电并加入ASAP7 D-tree静态漏电。64-lane D-tree综合面积为0.00867846798 mm²/tree，OpenSTA静态漏电为5.423451967 µW/tree；动态OpenSTA功率没有重复计费。

| B8、explicit、P45物理重估 | cycles | D侧审计面积 | 能量/batch | active EDP/batch | 含8P闲置SRAM漏电EDP/batch |
|---|---:|---:|---:|---:|---:|
| D1/T16 | 86,532,109 | **1.266575 mm²** | 0.022826 J | 0.003950 J·s | 0.015185 J·s |
| D2/T16 | 75,478,236 | 1.521302 mm² | 0.022116 J | 0.003339 J·s | 0.011886 J·s |
| D4/T16 | 71,997,640 | 2.074750 mm² | **0.022096 J** | 0.003182 J·s | 0.010959 J·s |
| D8/T16 | **70,681,263** | 3.181645 mm² | 0.022409 J | **0.003168 J·s** | **0.010663 J·s** |

P45的B8最低能量点为D4，active及含8P闲置EDP最低点转为D8，最小面积仍为D1。D8相对D4仅降低1.828% cycles和2.698%含闲置EDP，但D侧面积增加53.351%，因此不能把D8直接冻结为最终最优；D4是面积—能量—延迟折中候选。D-tree事件延迟已与ASAP7 RTL统一为7 cycles、II=1；P45仍保留1R1W事件与1RW物理bank的历史端口差异。

P46把32个多D核事件点全部重建为1RW，使本地端口时序、面积和漏电统一使用64-KiB/1024-bit/1RW bank。MAC、DRAM/NoC bytes、动态动作能量和D侧面积不变，静态漏电按新cycles重新积分。

| B8、explicit、P46 1RW主口径 | cycles | 相对P45 1R1W | 能量/batch | active EDP/batch | 含8P闲置SRAM漏电EDP/batch |
|---|---:|---:|---:|---:|---:|
| D1/T16 | 154,543,993 | +78.597% | 0.027206 J | 0.008409 J·s | 0.044243 J·s |
| D2/T16 | 81,190,473 | +7.568% | 0.022484 J | 0.003651 J·s | 0.013541 J·s |
| D4/T16 | 74,686,377 | +3.734% | **0.022277 J** | 0.003328 J·s | 0.011697 J·s |
| D8/T16 | **72,435,135** | +2.481% | 0.022537 J | **0.003265 J·s** | **0.011137 J·s** |

1RW下D4仍是B8最低能量点，D8仍是最低EDP点，但D8比8P Broadcast慢1.689%，不能再宣称延迟更快；其含8P闲置EDP/batch仍低34.688%。所有B的含闲置EDP最优均为D8，最低能量在B1/B2为D2、B4/B8为D4。P46尚未闭合共享激活producer写调度，不能据此冻结最终芯片。

P47进一步为显式线性输入的真实producer建立写事件，并完成4×64-KiB、128-B交错地址映射和单条256 B/cycle半双工读写仲裁。固定映射使用224 KiB、保留32 KiB余量；B8共享读/写分别为473.375/6.03125 MiB，四个bank流量完全均衡。新增producer写NoC、共享SRAM读写和producer本地读取能量，不重复计入已有动态动作。

| B8、explicit、P47完整共享输入路径 | cycles | 能量/batch | active EDP/batch | 含8P闲置SRAM漏电EDP/batch |
|---|---:|---:|---:|---:|
| D1/T16 | 154,562,489 | 0.027218 J | 0.008414 J·s | 0.044256 J·s |
| D2/T16 | 81,307,505 | 0.022502 J | 0.003659 J·s | 0.013578 J·s |
| D4/T16 | 74,751,543 | **0.022292 J** | 0.003333 J·s | 0.011716 J·s |
| D8/T16 | **72,408,081** | 0.022546 J | **0.003265 J·s** | **0.011131 J·s** |

P47不改变各B的D4/D8排序。D8相对P46出现−0.037% cycles仅是list scheduling仲裁顺序变化，不解释为物理加速。当前仍只覆盖显式线性输入producer，其他跨核GDN/GQA宏操作流量和完整vector/SFU/clock功率未闭合。

P48把B8、Lin=1024的P38/P39 Prefill与P47首步Decode放到连续的单请求时间线上，并加入Prefill期间D闲置、Decode期间P/D闲置SRAM及D-tree静态漏电。另设同一8P+D硬件上的P-only Decode对照，避免只比较active资源。

| B8、Lin=1024、首步Decode | 总cycles | 总能量 | 总EDP | 相对同硬件P-only能量 | 相对同硬件P-only EDP |
|---|---:|---:|---:|---:|---:|
| 8P+D4，P-only | **598,786,226** | 21.129434 J | 25.304029 J·s | — | — |
| 8P+D4，D-tree | 602,305,632 | **20.760503 J** | 25.008336 J·s | −1.746% | −1.169% |
| 8P+D8，P-only | **598,786,226** | 21.156668 J | 25.336642 J·s | — | — |
| 8P+D8，D-tree | 599,962,170 | 20.772465 J | **24.925386 J·s** | **−1.816%** | **−1.623%** |

D-tree在该点是能效而非延迟优化：D4/D8总cycles分别增加0.588%/0.196%。Prefill主导使P47的Decode EDP收益在Prefill＋一步Decode后摊薄至约1%–2%。P48是阶段组合，不是多请求混合服务；未包含完整Lout，不能外推平均TPOT。

P49进一步完成B8、Lin=1024、Lout=256/512/1024序列积分。Lout包含Prefill首token，cached Decode为Lout−1步，history从1024增长至1024+Lout−2。D4/D8/P-only各使用17个真实事件锚点，另跑6个held-out中点；held-out周期/能量最大绝对误差分别为0.018848%/0.008418%，均小于0.02%。该结果是**锚点插值序列模型**，不是逐token全事件回放。

| B8、Lin=1024 | 模式 | 平均TPOT@500MHz | 总cycles | 总能量 | 总EDP |
|---|---|---:|---:|---:|---:|
| Lout256 | P-only（D8硬件） | **0.142762 s** | **18,729,671,063** | 275.244 J | 10,310.471 J·s |
|  | D4 D-tree | 0.149793 s | 19,626,155,130 | 180.322 J | 7,078.042 J·s |
|  | D8 D-tree | 0.145084 s | 19,025,814,511 | **177.261 J** | **6,745.071 J·s** |
| Lout512 | P-only（D8硬件） | **0.143018 s** | **37,068,642,010** | 531.887 J | 39,432.686 J·s |
|  | D4 D-tree | 0.150070 s | 38,870,370,162 | 341.725 J | 26,565.974 J·s |
|  | D8 D-tree | 0.145349 s | 37,664,276,471 | **335.551 J** | **25,276.570 J·s** |
| Lout1024 | P-only（D8硬件） | **0.143539 s** | **73,947,750,488** | 1,046.873 J | 154,827.871 J·s |
|  | D4 D-tree | 0.150623 s | 77,571,179,202 | 666.297 J | 103,370.812 J·s |
|  | D8 D-tree | 0.145879 s | 75,144,865,996 | **653.847 J** | **98,266.528 J·s** |

完整Lout下D8同时取得最低能量和最低EDP，P-only仍有最低TPOT。D8相对同硬件P-only的能量降低为35.599%/36.913%/37.543%，EDP降低34.580%/35.899%/36.532%，TPOT代价约1.63%。长Decode摊薄了D8的Prefill闲置成本，因此P48首步的D4能量优势在完整Lout下转为D8。

P50进一步建立四个B8、Lin=1024请求的显式合成trace，Lout依次为256/512/256/1024。Prefill按FCFS不可抢占，Decode按token轮转；同一8P+D8硬件比较P-only、固定PD和空闲P借用Decode。共享DRAM采用128 B/cycle的max-min公平流体限速，禁止把P38/P49的独占带宽时间无模型重叠。能量按phase动态动作与全局makespan静态漏电积分，不重复计费。

| P50合成trace | 总cycles | 吞吐@500MHz | 平均TPOT | p95 TPOT | 能量/token |
|---|---:|---:|---:|---:|---:|
| P-only | 148,475,734,624 | 55.174 token/s | 0.395574 s | 0.571792 s | 0.129959 J |
| 固定PD | 150,602,769,924 | 54.395 token/s | 0.396501 s | 0.581135 s | **0.081923 J** |
| P借用Decode | **146,121,048,059** | **56.063 token/s** | **0.381945 s** | **0.570614 s** | 0.098133 J |

固定PD相对P-only降低36.963%能量/token和36.060% EDP，但吞吐下降1.412%；P借用提高1.611%吞吐、降低3.445%平均TPOT，但能量/token比固定PD高19.788%。两种PD策略的p95 TTFT均高于P-only，说明混合调度必须同时检查TTFT和尾TPOT。P50单请求回退到P49的cycles误差为0；它仍是**合成trace、锚点插值成本和平均带宽流体proxy**，不是操作级多请求DAG或生产服务结论。

P51扩展为3种Lout混合×3种均匀到达间隔×3种策略，共9个场景。P借用在8/9场景取得最高有限trace吞吐、在9/9场景取得最低平均TPOT；固定PD在9/9场景取得最低能量/token和EDP；P-only在9/9场景取得最低p95 TTFT，并在5/9场景取得最低p95 TPOT。P借用相对固定PD提高1.160%–4.207%吞吐、改善2.793%–4.372%平均TPOT，但增加7.335%–27.458%能量/token，p95 TPOT可从改善4.098%变为恶化40.046%。因此调度选择必须显式绑定能效或QoS目标，不能宣称单策略全胜。

P52采用显式合成QoS：p95 TTFT≤1.05×P-only、p95 TPOT≤1.10×P-only，并在short/mixed/long三种gap4P负载上比较7种配置。**固定PD＋Prefill带宽优先是三种负载共同满足QoS的最低能量/token配置**，相对P-only降低35.722%–37.575%能量/token和34.884%–36.609% EDP，p95 TTFT降低9.714%，但吞吐下降1.288%–1.525%、p95 TPOT增加约1.6%。P-only仍是可行配置中的最高吞吐和最低p95 TPOT点。P借用＋Prefill优先因Decode剩余带宽争用而未通过QoS。

P53进一步对6档TTFT×5档TPOT阈值做90个选择单元，验证P52锚点完全一致。**TTFT≤1.50且TPOT≥1.05时，固定PD＋Prefill优先在三种负载中均为最低能量/token；TTFT≥1.60且TPOT≥1.05时转为固定PD＋公平DRAM。**极严格TPOT=1.00时P-only最稳健；long的最低p95 TPOT在30/30单元均为P-only。当前主候选因此应条件化为**8P+D8固定PD，严格TTFT用Prefill优先、宽松TTFT用公平DRAM**，仍不是已完成全硬件DSE的全局最优。

P54补全D1/D2的34个序列锚点与4个held-out点，并用统一全时间线静态漏电公式形成D1/D2/D4/D8×P-only/D-tree×3种Lout的24行对照；P49的12行复现cycles误差为0。**D8在Lout=256/512/1024均同时取得最低能量和EDP**，相对同硬件P-only能量降低35.599%–37.543%，EDP降低34.580%–36.532%；P-only仍保持最低TPOT。D8相对D4仅降低1.697%–1.868%能量，却增加53.351% D侧审计面积，因此D4保留为面积敏感折中点。D1在B8完整Lout下能效不成立，D2未在任何Lout取得最优。

P55进一步把D4/D8放入short/mixed/long多请求QoS框架，形成18行对照。**D8固定PD＋Prefill优先在三种负载中均为QoS可行的最低能量/token和EDP配置**，能量/token分别为0.086387/0.081943/0.079774 J；D4固定PD＋Prefill优先也全部可行，保留为面积折中。P-only仍取得最高可行吞吐。

P56完成D8每核T4/T8/T16/T32的57个新事件点与24行完整Lout对照，held-out最大cycles误差0.001696%，T16复现P54误差为0。**D8/T16在三种Lout下均为能量/EDP最优；D8/T8只增加0.049%–0.053%能量和0.080%–0.081% cycles，却减少17.457% D侧面积，是新的面积敏感候选。**T4增加13.061%–13.266% cycles，T32仅改善约0.001% cycles但增加34.914%面积，均不是主候选。

P57把D4/T16、D8/T8、D8/T16放入多请求QoS模型，三者在short/mixed/long中均满足约束并形成不可互相支配的Pareto前沿。**D8/T16保持最低能量/token和EDP，D8/T8以约0.05%能量代价减少17.457%面积，D4/T16保持最小D侧面积。**P-only仍为最高可行吞吐。

P58补全D4每核T4/T8/T16/T32的57个新事件点与24行完整Lout对照，held-out最大cycles误差0.008972%。**D4/T8在三种Lout下均为D4系列能量/EDP最优，并相对D4/T16同时降低0.059%–0.065%能量、0.078%–0.080% cycles和13.385%面积，因此单请求下D4/T16已被D4/T8支配。**D4/T32仅改善约0.004% cycles且面积增加26.771%，不值得堆树。后续多请求候选更新为**D4/T8最小面积、D8/T8中间折中、D8/T16能效最优**，仍不是全硬件空间全局最优。

P59将D4/T8、D8/T8、D8/T16放入short/mixed/long多请求QoS框架，形成18行对照；三者均通过QoS并构成固定PD＋Prefill优先的面积—能量—EDP—吞吐Pareto集合。**D8/T16在三种负载中均为最低能量/token和EDP，D8/T8以约0.05%能量代价减少17.457% D侧面积，D4/T8以1.79704 mm²成为最小D侧面积候选。**D4/T16在单请求和服务层均未出现反转，不再保留为主候选；P-only仍取得最高可行吞吐。以上仅覆盖当前D核—树数候选与合成trace，不是全硬件空间全局最优。

P60固定D8/T16，以8/P个顺序B=P微批构成固定B8负载，新增3个完整Prefill锚点、51个Decode锚点和6个held-out中点，完成P1/P2/P4/P8×P-only/固定PD×3种负载的24行对照。held-out最大cycles/能量误差为0.018848%/0.008418%，P8复现P59误差为0。**三种负载共同形成P1/P2/P4/P8固定PD＋P8 P-only的五点Pareto集合：P1固定PD取得最低能量/token、EDP和10.771911 mm²最小P＋D审计面积；P4固定PD以0.602%–2.342%吞吐代价降低31.087%–34.184%能量/token；P8 P-only保持最高吞吐和最低p95 TPOT。**P1相对P8固定PD降低52.706%–59.363%能量/token，但Prefill和short/mixed吞吐明显较慢，不是全目标最优。以上是顺序微批组合、合成trace和面积proxy结论，不是合并B8 DAG或全硬件空间全局最优。

P61复用P60与P49/P56/P58锚点，完成P1/P4/P8×D4/T8、D8/T8、D8/T16的54行联合邻居对照，P59/P60复现误差均为0。**P1＋D4/T8固定PD以9.387305 mm²取得最低能量/token和最小面积，P1＋D8/T16固定PD保持最低EDP；P4＋D8/T16保留吞吐—能效折中，P8＋D4/T8 P-only取得最高吞吐和最低p95 TPOT。**P1下D4/T8相对D8/T16仅再降低0.2107%–0.3335%能量/token，同时EDP增加2.2383%–2.7860%，属于小幅选择反转而非显著能效胜利。三种负载共同形成9点Pareto集合；P8＋D4/T8固定PD被P4＋D8/T16支配，但D4/T8在P1固定PD和P8 P-only中仍成立。P2的D邻居和SA/SRAM/DRAM全空间尚未扫描。

P62补齐P2，完成P1/P2/P4/P8×三组D候选的72行完整4×3对照，P59/P60/P61共84项复现误差均为0。主目标选择保持P1＋D4/T8最低能量/面积、P1＋D8/T16最低EDP、P4＋D8/T16折中及P8＋D4/T8 P-only最高吞吐。**Pareto点数随short/mixed/long收束为12/11/10：P2/D4/T8在long退出，P4/D4/T8在mixed和long退出，P8/D4/T8固定PD在三种负载均被支配。**因此不能按单一负载淘汰P2或D4/T8。当前4×3候选网格已闭合，但SA、SRAM、DRAM和其他D配置仍未扫描。

P63实现每核1/2个SA slot，新增60个SA=2真实事件锚点并完成84行服务对照。共享权重bank、NoC/DMA和67-bank容量不变时，P1/P4/P8的Prefill加速仅1.044709/1.044062/1.043167倍，P1/P8 Decode h=1024无加速，P4仅1.000104倍。**P1＋SA2＋D4/T8固定PD取得当前账目最低能量/token，P1＋SA2＋D8/T16取得最低EDP，P1＋SA1＋D4/T8保持9.387305 mm²最小面积，P8＋SA2＋D4/T8 P-only取得最高吞吐。**SA=2能量改善不到0.3%但面积增加约40%–46%，且未计第二SA闲置和布线能耗，不能写成无条件能效优势。P2 SA2、D8/T8及SRAM/DRAM空间仍未扫描。

P64完成P1/P4/P8×SA1/SA2×1/2个权重bank的24点机制级事件扫描。第二bank在双SA Prefill下仅取得约0.12%加速，Decode无加速，因此不改变当前主候选。详见`process/tvsim2_qwen35/notes/p64_Qwen35_第二权重Bank与双SA事件DSE_20261202.md`。

P65完成P4/SA1与D4/D8、T16的P/D SRAM容量和驻留扫描。P侧123 bank/core才启用full-X跨层驻留，DRAM减少1.8024%、Prefill提速1.5952%，但能量/EDP增加12.3343%/10.5705%；D8全24层GDN状态驻留减少9.1680% DRAM并提速9.7732%，但能量/EDP增加291.467%/256.614%。因此当前能量、EDP和面积均支持最小可行容量，未改变驻留的扩容只计静态敏感性。详见`process/tvsim2_qwen35/notes/p65_Qwen35_PD_SRAM容量驻留DSE_20261202.md`。

P66固定P4/SA1/T16，完成D4/D8/D12/D16的34个新真实事件锚点、24行单请求完整Lout与24行服务对照。D8在三种负载中均保持最低能量/token；D16取得最低EDP、最低p95 TPOT和最高吞吐，但mixed下相对D8的EDP只降低0.4527%，面积和能量分别增加6.5999%/0.7806%。P4＋D12虽形成16核，但仅作为Pareto/layout折中，不预设为最优。详见`process/tvsim2_qwen35/notes/p66_Qwen35_D4D8D12D16扩展DSE_20261202.md`。

P67统一P63/P66服务网格，每场景36个原始行精确去重为34个规范候选，所有候选通过既有QoS和P+D≤160 mm²内容门控。Top8保留最小面积、最低能量、最低EDP、最高吞吐/最低TPOT、平均目标秩均衡点及三个Pareto补位；P4/SA1/D8/T16作为Top8之外的排序校验control。P64/P65没有同口径服务行，不伪造为服务候选。详见`process/tvsim2_qwen35/notes/p67_Qwen35_统一Top8_Pareto粗筛_20261202.md`。

P68将Top8映射为五条不同Decode路径，在h=1089/1985比较17锚点插值与既有held-out真实事件。最大cycles/active能量/Decode-local EDP绝对误差为0.011068%/0.004944%/0.016012%；三个指标的Spearman均为1，成对反转为0，Top1和Top3保持率为100%。该校验是单步Decode排序证据，不是完整服务或BookSim2/Ramulator2结果。详见`process/tvsim2_qwen35/notes/p68_Qwen35_Top8粗细Decode排序校验_20261202.md`。

P69完成BookSim2→TVSim平均完成延迟回灌和真实Ramulator→TVSim EventKernel验证。17-cycle NoC延迟使D12从71,940,033增至71,940,612 cycles；32个32-B LPDDR5事务全部完成，读延迟36–128 cycles。4×4仅用于16端点接口探针，不冻结P4/D12；Ramulator延迟尚未回灌D12。详见`process/tvsim2_qwen35/notes/p69_Qwen35_BookSim_Ramulator最小闭环_20261202.md`。

P70为Top8＋control涉及的5/9/10/12/16/20核分别生成精确端点的N-router＋N-node anynet，6个BookSim2 uniform smoke全部返回完整统计，避免把4×4 mesh预设为统一架构。该结果只验证接口，不用于跨候选性能排名。详见`process/tvsim2_qwen35/notes/p70_Qwen35_Top8任意端点AnyNet接口校验_20261202.md`。

P71为Top8＋control建立显式P/D/shared-activation/DRAM-MC源宿契约和候选anynet，P-only保留全部物理D节点，本地SRAM访问不计为NoC包。详见`process/tvsim2_qwen35/notes/p71_Qwen35_NoC源宿端点与流量契约_20261202.md`。

P72从D12 h=1024真实调度事件导出67,674条带start/finish和真实源宿的NoC流，合计9,389,539,328 bytes和36,694,272个256-B packets，与事件流量完全守恒。P73已消费其中的小规模前缀；完整JSONL尚未执行全量逐包NoC仿真。详见`process/tvsim2_qwen35/notes/p72_Qwen35_D12真实时序NoC流量导出_20261202.md`。

P73在BookSim2中新增显式`traffic=trace`/`injection_process=trace`适配器。定向4包的source与0/1/1/3注入周期全部符合预期；真实P72前缀为7条完整流、3,872 packets、991,232 bytes，注入和接收计数守恒，平均packet/network延迟为877.285/22.8678 cycles。该前缀仅占完整packets的0.010552%，P73本身尚未限速或回灌，也不用于跨候选排名。详见`process/tvsim2_qwen35/notes/p73_Qwen35_BookSim真实Trace注入接口_20261202.md`。

P74新增六列trace、leaf-occupancy pacing和逐flow完成CSV。相同7条flow在限速后平均packet/network延迟为498.417/22.8616 cycles，逐flow额外完成延迟为27–983 cycles；这些延迟逐op一次性回灌D12后，makespan仅从71,940,033增至71,940,060 cycles（+27，+0.000038%），流量与操作数不变。该结果不是全trace迭代闭环，不能把限速前后的延迟差解释为架构优化。详见`process/tvsim2_qwen35/notes/p74_Qwen35_逐Flow限速完成与TVSim回灌_20261202.md`。

P75将一个4-KiB读flow和一个2-KiB KV写flow拆成192个真实32-B地址请求，以5个x16 LPDDR5-6400通道对齐64 GB/s峰值。全部请求完成且queue retry为0；读延迟36–62 memory cycles，两个flow的额外完成延迟为37/25 global cycles。逐op回灌后D12为71,940,070 cycles（较基线+37）。地址采用子集私有连续布局，且仅覆盖两个flow，不是最终tensor地址图或完整DRAM结论。详见`process/tvsim2_qwen35/notes/p75_Qwen35_Ramulator逐操作地址请求与TVSim回灌_20261202.md`。

P76对Top8中的P1/D4/T8、P1/D8/T16、P4/D12/T16、P4/D16/T16使用各自真实事件、P/D/T和anynet，按相同leaf-pacing前缀协议完成回灌。四者前缀为2,080/3,104/3,872/3,616 packets，反馈仅改变19/19/27/35 cycles，所有流量与操作数守恒。该对照仍只含最早不超过4,096 packets，不构成完整性能排名。详见`process/tvsim2_qwen35/notes/p76_Qwen35_Top8四候选NoC前缀回灌对照_20261202.md`。

P77完成上述四候选×short/mixed/long的12个HotSpot 7.0稳态点，采用80 mm² stack、50°C环境和0.58 K/W Jetson风冷边界。平均功率为1.6434–3.1994 W，最高温度52.85°C，12/12点低于85°C，因此该平均功率模型下持续吞吐未降频。P/D功耗分配和uncore布局仍是proxy，不包含瞬态、温度依赖漏电或热签核。详见`process/tvsim2_qwen35/notes/p77_Qwen35_Top8风冷HotSpot稳态评估_20261202.md`。

P78对同一四候选各完成192个真实32-B Ramulator请求，retry均为0，并联合P76 NoC延迟做一次性事件回灌。联合周期变化为+56/+56/+64/+72 cycles；D8写流延迟为157 cycles，说明不能统一套用25-cycle写完成常数。该联合账本仍不是NoC/DRAM同时协同仿真。详见`process/tvsim2_qwen35/notes/p78_Qwen35_四候选DRAM与联合前缀回灌_20261202.md`。

P79形成最终候选评估包，当前均衡推荐为`p1_sa1_d8t16_fixed_prefill`（fixed P/D＋Prefill优先）：mixed下P+D面积10.771911 mm²、0.035217319 J/token、50.136767 token/s，联合小前缀回灌+56 cycles，风冷51.88°C。相对P4/D12面积和能量/token分别降低68.912%/36.009%，吞吐降低7.269%；该推荐不构成全局最优。证据包为`model_validation/evidence/tvsim2_qwen35/tvsim2_final_assessment/tvsim2_final_assessment_v1.json`，报告为`process/tvsim2_qwen35/notes/p79_TVSIM2_最终候选评估包_20261202.md`。

P80补齐SA2最低能量D4/T8和最低EDP D8/T16：D侧图与SA1完全相同，因此复用同P/D/T的P76/P78后端证据，不重复声称新BookSim/Ramulator运行；新增6个SA2 HotSpot点，mixed功率1.7132/1.7667 W、温度51.71/51.72°C，全部低于85°C。详见`process/tvsim2_qwen35/notes/p80_Qwen35_SA2候选精细复用与风冷评估_20261202.md`。

P81完成P2/D8的12端点新NoC、联合回灌与三点风冷。前缀为3,104 packets，联合反馈+56 cycles；mixed功率2.176329 W、温度52.16°C、持续吞吐52.474681 token/s。最终包已扩展为七候选，均衡推荐不变。详见`process/tvsim2_qwen35/notes/p81_Qwen35_P2D8完整精细与风冷评估_20261202.md`。

当前候选、Pareto图和面积边界见`process/tvsim2_qwen35/notes/TVSIM2_当前候选与logic_die面积_20261202.md`；图件位于`process/tvsim2_qwen35/figures/candidates/`。完整logic die仍未闭合；旧82.232 mm²固定项混用64 GB/s事件配置与8.192 TB/s面积配置，已从当前整die估算和DSE筛选中撤销。32 Gb/DRAM die对应80–160 mm²的stack outline目标，logic低于80 mm²不需人为填满。

复现入口：

```bash
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_gdn_intermediate_backpressure
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_gdn_job_bank_ports
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_gdn_output_projection
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_gdn_input_projection
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_gdn_weight_reuse
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_gdn_global_broadcast
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_prefill_global
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_prefill_energy
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_decode_global
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_decode_workload_sweep
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_decode_energy
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_dtree_decode
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_dtree_partition
python -m model_validation.runners.asap7_calibration.run_asap7_dtree_power
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_dtree_physical
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_dtree_1rw
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_shared_activation
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_prefill_decode
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_lout_sequence
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_mixed_service
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_mixed_service_sweep
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_qos_scheduler
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_qos_sensitivity
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_dcore_lout_dse
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_dcore_qos_dse
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_dtree_count_dse
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_tree_qos_pareto
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_d4_tree_count_dse
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_tree_qos_pareto_v2
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_dtree_qos_pareto
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_dtree_qos_pareto_full
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_sa_count_dse
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_weight_bank_dse
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_sram_capacity_dse
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_dcore_extended_dse
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_topk_pareto
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_coarse_fine_rank
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_anynet_topology_smoke
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_fine_backend_smoke
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_noc_flow_contract
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_noc_trace_export
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_booksim_trace_smoke
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_booksim_flow_feedback
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_ramulator_flow_feedback
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_candidate_noc_compare
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_air_thermal
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_candidate_dram_compare
python -m model_validation.runners.tvsim2_qwen35.run_tvsim2_final_assessment
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_sa2_thermal
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_p2_evaluation
python model_validation/runners/tvsim2_qwen35/plot_tvsim2_candidates.py
python -m pytest simulator_tests/tvsim2_qwen35/unit -q
```

对应工件：

- P63说明：`process/tvsim2_qwen35/notes/p63_Qwen35_共享Bank双SA真实事件与服务DSE_20261201.md`
- P63结果：`model_validation/evidence/tvsim2_qwen35/qwen35_sa_count_dse/qwen35_sa_count_dse_v1.json`
- P63锚点：`model_validation/evidence/tvsim2_qwen35/qwen35_sa_count_dse/anchors/`
- P62说明：`process/tvsim2_qwen35/notes/p62_Qwen35_完整4乘3_P核D树服务Pareto_20261201.md`
- P62结果：`model_validation/evidence/tvsim2_qwen35/qwen35_pcore_dtree_qos_pareto_full/qwen35_pcore_dtree_qos_pareto_full_v1.json`
- P61说明：`process/tvsim2_qwen35/notes/p61_Qwen35_P核数与D树候选联合QoSPareto_20261201.md`
- P61结果：`model_validation/evidence/tvsim2_qwen35/qwen35_pcore_dtree_qos_pareto/qwen35_pcore_dtree_qos_pareto_v1.json`
- P60说明：`process/tvsim2_qwen35/notes/p60_Qwen35_固定B8微批P核数完整服务DSE_20261201.md`
- P60结果：`model_validation/evidence/tvsim2_qwen35/qwen35_pcore_microbatch_dse/qwen35_pcore_microbatch_dse_v1.json`
- P60锚点：`model_validation/evidence/tvsim2_qwen35/qwen35_pcore_microbatch_dse/anchors/`
- P59说明：`process/tvsim2_qwen35/notes/p59_Qwen35_D4T8取代D4T16的多请求QoSPareto_20261130.md`
- P59结果：`model_validation/evidence/tvsim2_qwen35/qwen35_tree_qos_pareto_v2/qwen35_tree_qos_pareto_v2_v1.json`
- P58说明：`process/tvsim2_qwen35/notes/p58_Qwen35_D4每核树数完整LoutDSE_20261130.md`
- P58结果：`model_validation/evidence/tvsim2_qwen35/qwen35_d4_tree_count_dse/qwen35_d4_tree_count_dse_v1.json`
- P57说明：`process/tvsim2_qwen35/notes/p57_Qwen35_D4D8树数候选多请求QoSPareto_20261130.md`
- P57结果：`model_validation/evidence/tvsim2_qwen35/qwen35_tree_qos_pareto/qwen35_tree_qos_pareto_v1.json`
- P56说明：`process/tvsim2_qwen35/notes/p56_Qwen35_D8每核树数完整LoutDSE_20261130.md`
- P56结果：`model_validation/evidence/tvsim2_qwen35/qwen35_dtree_count_dse/qwen35_dtree_count_dse_v1.json`
- P55说明：`process/tvsim2_qwen35/notes/p55_Qwen35_D4D8多请求QoS与面积能效DSE_20261130.md`
- P55结果：`model_validation/evidence/tvsim2_qwen35/qwen35_dcore_qos_dse/qwen35_dcore_qos_dse_v1.json`
- P54说明：`process/tvsim2_qwen35/notes/p54_Qwen35_D核数量完整Lout硬件DSE_20261130.md`
- P54结果：`model_validation/evidence/tvsim2_qwen35/qwen35_dcore_lout_dse/qwen35_dcore_lout_dse_v1.json`
- P53说明：`process/tvsim2_qwen35/notes/p53_Qwen35_QoS阈值敏感性与调度选择反转_20261130.md`
- P53结果：`model_validation/evidence/tvsim2_qwen35/qwen35_qos_sensitivity/qwen35_qos_sensitivity_v1.json`
- P52说明：`process/tvsim2_qwen35/notes/p52_Qwen35_QoS约束下的Prefill优先与P借用门控_20261130.md`
- P52结果：`model_validation/evidence/tvsim2_qwen35/qwen35_qos_scheduler/qwen35_qos_scheduler_v1.json`
- P51说明：`process/tvsim2_qwen35/notes/p51_Qwen35_到达间隔与Lout混合调度敏感性_20261130.md`
- P51结果：`model_validation/evidence/tvsim2_qwen35/qwen35_mixed_service_sweep/qwen35_mixed_service_sweep_v1.json`
- P50说明：`process/tvsim2_qwen35/notes/p50_Qwen35_多请求混合服务与共享DRAM仲裁_20261127.md`
- P50结果：`model_validation/evidence/tvsim2_qwen35/qwen35_mixed_service/qwen35_mixed_service_v1.json`
- P50调度器：`model_validation/runners/tvsim2_qwen35/qwen35_mixed_service.py`
- P49说明：`process/tvsim2_qwen35/notes/p49_Qwen35_完整Lout序列积分与Heldout锚点验证_20261126.md`
- P49结果：`model_validation/evidence/tvsim2_qwen35/qwen35_lout_sequence/qwen35_lout_sequence_v1.json`
- P49锚点：`model_validation/evidence/tvsim2_qwen35/qwen35_lout_sequence/anchors/`
- P48说明：`process/tvsim2_qwen35/notes/p48_Qwen35_Prefill到Decode端到端时间线与闲置漏电_20261126.md`
- P48结果：`model_validation/evidence/tvsim2_qwen35/qwen35_prefill_decode/qwen35_prefill_decode_v1.json`
- P48运行入口：`model_validation/runners/tvsim2_qwen35/run_qwen35_prefill_decode.py`
- P47说明：`process/tvsim2_qwen35/notes/p47_Qwen35_共享激活Producer写事件与四Bank地址映射_20261126.md`
- P47结果：`model_validation/evidence/tvsim2_qwen35/qwen35_shared_activation/qwen35_shared_activation_v1.json`
- P47地址/写事件模型：`model_validation/runners/tvsim2_qwen35/qwen35_shared_activation.py`
- P46说明：`process/tvsim2_qwen35/notes/p46_Qwen35_D核1RW端口一致性与时序重估_20261126.md`
- P46结果：`model_validation/evidence/tvsim2_qwen35/qwen35_dtree_1rw/qwen35_dtree_1rw_v1.json`
- P46运行入口：`model_validation/runners/tvsim2_qwen35/run_qwen35_dtree_1rw.py`
- P45说明：`process/tvsim2_qwen35/notes/p45_Qwen35_D核SRAM共享与Dtree物理账目_20261126.md`
- P45结果：`model_validation/evidence/tvsim2_qwen35/qwen35_dtree_physical/qwen35_dtree_physical_v1.json`
- P45物理模型：`model_validation/runners/tvsim2_qwen35/qwen35_dtree_physical.py`
- D-tree OpenSTA静态功耗：`model_validation/evidence/asap7/dtree64/power_result.json`
- P44说明：`process/tvsim2_qwen35/notes/p44_Qwen35_多D核NHead切分与激活互连_20261125.md`
- P44结果：`model_validation/evidence/tvsim2_qwen35/qwen35_dtree_partition/qwen35_dtree_partition_v1.json`
- P44多D图：`model_validation/runners/tvsim2_qwen35/qwen35_dtree_partition_graph.py`
- P44调度器：`model_validation/runners/tvsim2_qwen35/dtree_global_partition.py`
- P43说明：`process/tvsim2_qwen35/notes/p43_Qwen35_Dtree全BatchDecode能效与周期拐点_20261125.md`
- P43结果：`model_validation/evidence/tvsim2_qwen35/qwen35_dtree_decode/qwen35_dtree_decode_v1.json`
- P43 D-tree图：`model_validation/runners/tvsim2_qwen35/qwen35_dtree_decode_graph.py`
- P42说明：`process/tvsim2_qwen35/notes/p42_Qwen35_Decode能量EDP与Batch拐点_20261125.md`
- P42结果：`model_validation/evidence/tvsim2_qwen35/qwen35_decode_energy/qwen35_decode_energy_v1.json`
- P42能量模型：`model_validation/runners/tvsim2_qwen35/qwen35_decode_energy.py`
- P41说明：`process/tvsim2_qwen35/notes/p41_Qwen35_Decode_BLinLout负载扫描_20261125.md`
- P41结果：`model_validation/evidence/tvsim2_qwen35/qwen35_decode_workload_sweep/qwen35_decode_workload_sweep_v1.json`
- P41扫描入口：`model_validation/runners/tvsim2_qwen35/run_qwen35_decode_workload_sweep.py`
- P40说明：`process/tvsim2_qwen35/notes/p40_Qwen35_单tokenDecode全局事件与GEMV基线_20261125.md`
- P40结果：`model_validation/evidence/tvsim2_qwen35/qwen35_decode_global/qwen35_decode_global_v1.json`
- P40 Decode图：`model_validation/runners/tvsim2_qwen35/qwen35_decode_graph.py`
- P39说明：`process/tvsim2_qwen35/notes/p39_Qwen35_完整Prefill能量与EDP_20261124.md`
- P39结果：`model_validation/evidence/tvsim2_qwen35/qwen35_prefill_energy/qwen35_prefill_energy_v1.json`
- P39能量模型：`model_validation/runners/tvsim2_qwen35/qwen35_prefill_energy.py`
- P38说明：`process/tvsim2_qwen35/notes/p38_Qwen35_完整Prefill全局事件与FFN容量DSE_20261124.md`
- P38结果：`model_validation/evidence/tvsim2_qwen35/qwen35_prefill_global/qwen35_prefill_global_v1.json`
- P38完整图：`model_validation/runners/tvsim2_qwen35/qwen35_prefill_graph.py`
- P37说明：`process/tvsim2_qwen35/notes/p37_Qwen35_GDN_8P全局广播与FIFO反压_20261124.md`
- P37结果：`model_validation/evidence/tvsim2_qwen35/qwen35_gdn_global_broadcast/qwen35_gdn_global_broadcast_v1.json`
- P37全局调度：`model_validation/runners/tvsim2_qwen35/gdn_global_broadcast.py`
- P36说明：`process/tvsim2_qwen35/notes/p36_Qwen35_GDN权重驻留与8P广播DSE_20261124.md`
- P36结果：`model_validation/evidence/tvsim2_qwen35/qwen35_gdn_weight_reuse/qwen35_gdn_weight_reuse_v1.json`
- P35说明：`process/tvsim2_qwen35/notes/p35_Qwen35_GDN输入投影与DRAMNoC权重流_20261124.md`
- P35结果：`model_validation/evidence/tvsim2_qwen35/qwen35_gdn_input_projection/qwen35_gdn_input_projection_v1.json`
- P34说明：`process/tvsim2_qwen35/notes/p34_Qwen35_GDN_Yg与OutProjection统一端口时间线_20261123.md`
- P34结果：`model_validation/evidence/tvsim2_qwen35/qwen35_gdn_output_projection/qwen35_gdn_output_projection_v1.json`
- P33历史结果：`model_validation/evidence/tvsim2_qwen35/qwen35_gdn_job_bank_ports/qwen35_gdn_job_bank_ports_v1.json`
- P32历史结果：`model_validation/evidence/tvsim2_qwen35/qwen35_gdn_intermediate_backpressure/qwen35_gdn_intermediate_backpressure_v4.json`
- 联合调度：`model_validation/runners/tvsim2_qwen35/run_qwen35_gdn_intermediate_backpressure.py`

当前198项Hybrid3D测试覆盖P31–P62回归、Prefill/Decode/D-tree DAG、MAC/bytes独立审计、完整词表、非对齐KV尾块、跨batch state/KV生命周期、多D核N/head分配、DRAM/compute重叠、显式激活流量、D-tree平衡点、同带宽P/D对照、能量分解、EDP/batch归一化、P/D双阶段闲置漏电、共享D-SRAM容量与bank分配、D-tree面积/静态漏电、动态能量不重复计费、1RW读写串行与事件—物理端口一致性、真实producer写事件、固定地址映射、逐bank流量与半双工仲裁、Prefill→Decode阶段连续性、完整Lout插值积分与held-out误差阈值、多请求token守恒、history推进、资源互斥、共享DRAM上限、单请求回退、到达/Lout扫描矩阵、Prefill带宽优先、Lout借用门控、QoS可行域与阈值选择分区、D核数量完整Lout DSE、P49/P54复现、D4/D8多请求QoS、D4/D8树数DSE与树数候选Pareto、固定B8微批P核数、完整4×3 P/D面积与QoS Pareto及Lout相关支配关系、广播流量、FIFO与公平仲裁和容量可行性。本轮Hybrid3D＋DRAMStacker联合回归共242项通过，其中DRAMStacker 44项、含17项ASAP7相关回归；日志为`process/tvsim2_qwen35/p62_hybrid3d_asap7_regression.log`。未声称全仓库测试均已运行。

## 4. 环境与快速运行

```bash
conda activate turbodiffusion
cd /home/yunhao.ma/ISA/simulator/JSA

# TVSim TinyDiT 与 Wan2.1 单 block
python -m tvsim tiny tiny_dit --hardware modeled_asic_3d
python -m tvsim wan --workload wan21_1_3b_480p --hardware modeled_asic_3d

# 显式选择固定延迟内存后端
python -m tvsim wan \
  --workload wan21_1_3b_480p \
  --hardware modeled_asic_3d \
  --lpddr5-backend fixed \
  --hb-wmem-backend fixed

# Qwen3.5 Prefill SRAM 宏事件 DSE
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_prefill_sram_dse

# 当前研究线快速测试
python -m pytest simulator_tests/shared/unit simulator_tests/tvsim2_qwen35 simulator_tests/tvsim2_qwen35/unit -q

# 全量测试；耗时论文 case 不由测试隐式触发
python -m pytest simulator_tests -q
```

Python 要求为 3.10 及以上。测试分组详见 `simulator_tests/README.md`，外部工具和证据规范详见 `model_validation/README.md`。

## 5. 仓库结构

```text
tvsim/
  arch/          PE、D-tree、vector、banked SRAM、DMA、NoC
  dispatch/      DiT dispatcher、Cache-DiT、LLM/tile 调度与流式驻留
  engine/        确定性事件内核、完成 token、trace 和 stall 统计
  ir_generator/  WorkloadIR、TinyDiT/Wan 构建器及历史 Qwen IR
  lowering/      GEMM/vector/attention/DiT lowering
  memory/        固定延迟、GlobalSRAM、3D DRAM、Ramulator 与 HB-WMEM 模型
  area/          LLMCompass、ASAP7/OpenSTA 和 P/D 面积估算
  energy/        action×ERT、PPA 和热模型
  inputs/        权威硬件、负载和精度 JSON
  targets/       Qwen3.5、EdgeDRNN 等目标模型审计
  cli.py         TinyDiT/Wan CLI
model_validation/
  runners/jsa_wan/           JSA/Wan 复现与外部工具对照
  runners/hybrid3d/          Qwen3.5 Prefill/Decode/GDN 宏事件与离散事件 runners
  runners/asap7_calibration/ ASAP7/Yosys/OpenSTA 算术探针
  runners/shared/            共享工具和 evidence manifest
  evidence/                  按实验族冻结的 JSON/CSV/Markdown 证据
simulator_tests/
  shared/        跨项目事件、内存、输入和面积测试
  dramstacker/   通用 P/D、3D 存储、热与 ASAP7 测试
  hybrid3d/      当前 Qwen3.5 宏事件、容量和反压测试
  jsa_wan/       JSA/Wan 契约、集成、fixture 与 CLI 测试
process/
  hybrid3d/      当前 DRAMStacker 过程记录；后续文档可修订先前结论
  jsa_wan/       JSA 投稿与修改过程记录
  shared/        共享文献和阶段材料
tvsim_paper/     已接收 TVSim/JSA 稿件、图和参考文献
dramstacker_paper/ 当前 DRAMStacker 文献与论文材料
third_party/     LLMCompass、Ramulator、HotSpot、ASAP7、OpenSTA、Timeloop、BookSim2
archive/         已作废的稠密 GQA 实验、旧稿和测试；不参与当前测试发现
```

`tvsim/inputs/` 是 TVSim 权威输入位置：

- `hardware_config/*.json`：带来源声明的架构、存储、能耗和 SoC 参数；
- `AIworkload_config/*.json`：模型维度、精度、注意力后端与 Cache-DiT 调度。

## 6. TVSim 执行架构

### 6.1 顶层调用链

```text
python -m tvsim <command> [args]
  └─ cli.main → args.handler(args)

tiny:
  load workload/hardware → TinyDiTConfig
  → TinyDiTDispatcher.run() → DispatchResult

wan:
  load workload/hardware → WanExecutionConfig/WanConfig
  → WanDispatcher.run() → DispatchResult
```

Dispatcher 在一个持久 `EventKernel` 上执行 denoise step × CFG branch：

```text
CacheDiTRuntime.execute_step()
  → CacheExecution.actions
  → cache load/store 或 run blocks
  → WorkloadIR lowering
  → PE/vector/memory/DMA/NoC events
  → CompletionToken + TraceRecord
  → DispatchResult
```

`WorkloadIR.digest()` 和 `TraceWriter.digest()` 用于配置与重放一致性检查。多核路径使用 per-core PE/vector/DMA、共享 NoC 和 banked SRAM；单核路径可使用显式 SRAM staging 或 direct-path ablation。

### 6.2 PE 后端

| backend | 行为 | 用途 |
|---|---|---|
| `event_driven` | FIFO、credit 反压、fill/body/drain | 默认细粒度模拟 |
| `analytical` | 解析周期直接完成事件 | 快速估算 |
| `scalesim` | SCALE-Sim **v2.0.2** 的 GEMM tile/shape 结果 | 组件级对照，不控制全局调度 |
| `hierarchical` | 同形状 tile 分组，压缩事件数量 | 大规模 case 加速 |

fold-preserving macro tile 保留每个 K-fold 的 fill/drain 和工作量；`hierarchical` 只压缩 Python 事件数量，不删除流水开销。

### 6.3 内存后端

| 空间 | 可选后端 | 说明 |
|---|---|---|
| LPDDR5 | `fixed`、`ramulator` | 固定/带宽模型或 Ramulator 命令时序 |
| HB-WMEM | `fixed`、`analytical`、`hbm3_proxy` | 解析模型或明确标注的 HBM3 proxy |
| GLOBAL_SRAM | `GlobalSRAM` | 片上 staging 资源 |

`MemoryRouter` 按地址空间显式路由，无隐式回退。Ramulator 已支持进程内 `try_send`/`tick`/callback，并可由 dispatcher 配置启用；默认论文 case 使用配置中的 analytical/fixed 后端。**HBM3 proxy 不是命令级 HBF/HB-WMEM 模型。**

## 7. 能耗、面积和外部工具

TVSim 建模能耗与 PPA：

```bash
python -m tvsim.energy.modeled.run_energy \
  --workload tiny_dit --hardware modeled_asic_3d
python -m tvsim.energy.modeled.run_ppa --hardware modeled_asic_3d
python -m tvsim.energy.modeled.smoke.run_smoke
```

能耗由 dispatcher 的 MAC、vector 和分地址空间 bytes 驱动，使用硬件 JSON 或公开 ERT 系数。面积使用 LLMCompass 及 ASAP7/OpenSTA 探针；SRAM、NoC、DRAM、漏电和热的适用范围必须在具体证据中单独声明。

| 工具 | 仓库位置 | 当前用途 |
|---|---|---|
| SCALE-Sim v2.0.2 | 外部冻结工具/适配流程 | GEMM 组件级周期对照 |
| Ramulator2 | `third_party/ramulator/` | LPDDR5 命令时序和 paired microcase |
| LLMCompass | `third_party/llmcompass/` | SA/SoC 面积估算 |
| HotSpot | `third_party/hotspot/` | 给定功耗与冷却边界下的热敏感性 |
| ASAP7 + OpenSTA | `third_party/asap7/`、`third_party/opensta/` | 算术单元综合与 STA；不是完整芯片 P&R |
| Timeloop/Accelergy/CACTI | `third_party/timeloop/` | 数据流、能耗和 SRAM 校准 |
| BookSim2 | `third_party/booksim2/` | NoC 对照研究 |

Ramulator 构建：

```bash
cd third_party/ramulator/ramulator2
cmake -S . -B build-python -DPython_EXECUTABLE="$(command -v python)"
cmake --build build-python --target _ramulator -j2
python -m pip install -e .
```

## 8. 验证与证据复现

### 8.1 当前 Hybrid3D

```bash
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_prefill_sram_dse
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_gdn_chunk64_rebaseline
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_gdn_recurrence_event_schedule
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_gdn_intermediate_backpressure
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_gdn_job_bank_ports
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_gdn_output_projection
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_gdn_input_projection
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_gdn_weight_reuse
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_gdn_global_broadcast
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_prefill_global
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_prefill_energy
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_decode_global
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_decode_workload_sweep
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_decode_energy
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_dtree_decode
```

关键证据：

- `qwen35_prefill_sram_dse/`：SP=4/5/6/8 MiB、FFN 数据流、部分能耗敏感性；
- `qwen35_gdn_chunk64_rebaseline/`：固定 Transformers 参考 fallback 的 c=64 形状重基线；
- `qwen35_gdn_recurrence_event_schedule/`：无限容量 DAG 调度基线；
- `qwen35_gdn_intermediate_backpressure/`：有限 QK/job、生命周期、容量和共享 bank 反压；
- `qwen35_gdn_job_bank_ports/`：job 私有地址和 P33 全端口 cycles；
- `qwen35_gdn_output_projection/`：P34 state/Yg/Out/X/权重统一时间线、六-bank可行性和五-bank失败记录；
- `qwen35_gdn_input_projection/`：P35输入/Out投影、单/双group、外部流量和DRAM带宽敏感性；
- `qwen35_gdn_weight_reuse/`：P36权重驻留、能耗敏感性、8P广播和等聚合带宽情景；
- `qwen35_gdn_global_broadcast/`：P37全局8P时间线、公平仲裁、FIFO反压和B缩放；
- `qwen35_prefill_global/`：P38完整32层Prefill、FFN容量、广播/单播和逐配置审计；
- `qwen35_prefill_energy/`：P39能量分解、EDP、batch归一化和10组敏感性；
- `qwen35_decode_global/`：P40首个cached Decode、GDN状态、GQA KV、M=1利用率、广播/FIFO/带宽对照；
- `qwen35_decode_workload_sweep/`：P41 B/Lin首步矩阵、Lout末步端点、完整词表和固定权重/KV scaling；
- `qwen35_decode_energy/`：P42 Decode能量分解、EDP/batch、B4/B8拐点、零漏电和200组敏感性；
- `qwen35_dtree_decode/`：P43单D全batch、T=2B周期拐点、同带宽P/D流量与能量/EDP对照。

### 8.2 JSA/Wan

```bash
python model_validation/runners/tvsim1_wan/run_scalesim_os_validation.py
python model_validation/runners/tvsim1_wan/run_scalesim_ws_validation.py
python model_validation/runners/tvsim1_wan/run_dram_backend_validation.py
python model_validation/runners/tvsim1_wan/run_hierarchical_equivalence.py
python model_validation/runners/tvsim1_wan/run_edgedrnn_system_validation.py
python model_validation/runners/shared/generate_evidence_manifest.py
```

SCALE-Sim 对照固定为 v2.0.2；OS 和 WS 各 168 个 GEMM case，MAPE 分别为 0.25% 和 0.35%。完整论文 case 和投稿快照保存在 `model_validation/evidence/tvsim1_wan/`。旧 `experiments/` 路径已移除，不要再使用旧文档中指向该目录的命令。

## 9. 结论与发表政策

- 区分**实测/外部对照、离散事件结果、宏事件估算、解析下界和合成假设**；不得相互改名。
- 每个面向论文的架构参数必须有公开来源，或明确标记为假设并给出敏感性范围。
- 所有性能主表优先保留 cycles、频率、模型版本、batch、上下文长度和事件覆盖范围。
- 未完成完整 Decode、内存/NoC/端口反压和能耗闭合前，不宣称最终 TTFT/TPOT、总能耗、3D 能效收益或热可行性。
- 不把 HBM3 proxy 写成命令级 HBF，不把宏事件部分路径写成端到端结果，不把归档的稠密 GQA DSE 用于当前混合模型。
- TVSim/JSA 的可复用部分是模拟与验证方法；DRAMStacker 的贡献必须来自新的 LLM 数据流、架构机制和端到端证据。


## 10. TVSim/JSA 核心机制与验证复习

本节保留 TVSim 论文中四类最容易混淆的内容：Accepted/Retry 与反压、Ramulator 接入及约 10% 差异、MiniZed 六个板卡测量点、公开 RTL 的 1,000-timestep replay。它们分别回答资源调度、DRAM 保真度、真实系统锚点和细粒度动态时序问题。

### 10.1 一句话定位与验证层次

TVSim 不是提出一个新的 DiT 加速器，而是面向动态文生视频负载的加速器评估框架。核心是不可变 workload VR、动态执行状态、有界资源事件契约、分层验证和可扩展仿真；3D HBF 是使用该框架完成的架构 demonstration。

```text
Accepted/Retry：资源如何阻塞、保持请求与恢复
Ramulator：快速解析DRAM后端与命令级时序相差多少
MiniZed六点：完整事件模型能否接近真实板卡平均延迟
RTL 1000步：逐timestep动态活动能否与公开RTL时间线对齐
```

### 10.2 Accepted/Retry 契约

定义位于 `tvsim/engine/event.py`：

- `Accepted(completion_token)`：资源已接管请求，请求占用相应队列或credit，未来产生completion token；
- `Retry(reason, blocker, target)`：资源未接管请求，所有权仍属于调用者；`wakeup_token=blocker`指示何时重新提交。

`Retry`不是异常，也不是请求已经以零周期开始执行，而是“当前不能发射，资源可用后重试”。内存请求及其token规则位于`tvsim/memory/interface.py`；`complete_request()`在请求完成时产生公开token，并可选通知上游组件。

上层异步执行器的基本写法见`tvsim/dispatch/tile_event_executor.py::_issue_or_retry`：

```python
result = resource.try_accept(request, kernel.now_ps, kernel)
if isinstance(result, Accepted):
    kernel.schedule_after_token(
        result.completion_token, self.name, "group_member_done", group_id
    )
else:
    kernel.schedule_after_token(
        result.wakeup_token, self.name, "retry_request",
        (resource, request, group_id)
    )
```

因此有两类等待：Accepted后等待**操作完成**，Retry后等待**资源空位**。`EventKernel.schedule_after_token()`在token尚未ready时登记waiter，在`produce_token()`时安排对应事件，避免固定间隔轮询饱和资源。部分上层路径也使用`dispatcher.py::_try_accept_with_retry`：遇到Retry后推进内核到wakeup token，再重新提交。

#### 确定性事件顺序

事件按`(time_ps, priority, sequence)`排序，见`tvsim/engine/kernel.py`。同一时刻优先级为：

```text
COMPLETION → COMMIT → DISPATCH → ISSUE → TRACE
```

所以旧请求先完成并释放资源，再处理重试与新发射；`sequence`保证同时间、同优先级事件的确定次序。固定VR、配置和策略下，事件序列可重放。

#### PE输入FIFO实例

`tvsim/arch/pe_array.py`中，输入占用为等待队列加当前active tile。若`issue_queue_depth=1`：

```text
t=0：A Accepted，占用唯一slot
t=0：B Retry("pe_issue_queue_full")，尚未进入PE
A完成fill/body/drain并提交结果
→ 输入slot释放
→ input_credit token产生
→ B重新提交并Accepted
```

定向测试为`simulator_tests/shared/unit/test_compute_pipeline.py::test_finite_input_fifo_returns_credit_wakeup_instead_of_polling`。单周期tile下，A和B的wakeup均在t=1完成/产生，`issue_stalls==1`。

#### 输出FIFO也能阻塞计算

PE计算完成后，结果还需进入completion FIFO。若输出FIFO满，当前active结果不能提交，后续tile无法开始，最终输入FIFO也填满并向上游返回Retry。对应测试`test_full_completion_stalls_array_until_drain_event`中，输出drain为10 cycles，两个单周期tile分别在t=1和t=11完成，而不是t=1和t=2。

这说明反压不是简单的`stall++`，而是：**下游不取走结果，上游即使算完也不能继续。**

#### DMA与NoC的逐层传播

`tvsim/arch/dma.py`同时限制逻辑传输`queue_depth`和全局burst `max_outstanding`：

- 逻辑队列满返回`dma-queue-full`；
- 下游拒绝burst时，DMA保留传输状态并订阅下游wakeup；
- 所有burst完成后才产生原始请求completion token。

可能形成：

```text
DRAM队列满 → DMA burst Retry → outstanding不释放
→ DMA逻辑队列填满 → 上游load无法继续发射
```

`tvsim/arch/noc.py::CreditNoC`在接受请求后持有credit，直到下游完成并返回NoC才释放。credit耗尽返回`no-credit`；若NoC仍有credit但下游Retry，则当前请求和credit继续被占用，并等待下游wakeup。

#### EdgeDRNN中的完整反压链

`tvsim/targets/edgedrnn.py`的数据通路为：

```text
一元素/cycle的delta scanner
→ 32项delta FIFO
→ 64-bit DDR weight port（8 B/beat）
→ 32项StreamingMac FIFO
→ 8个PE，每cycle最多消费8个INT8权重
```

若MAC FIFO满：

1. `StreamingMac.try_accept()`返回Retry；
2. controller保存`_held_mac_request`并订阅wakeup；
3. `_pump_weight_memory()`停止注入新weight beat；
4. delta FIFO可能填满；
5. scanner停止扫描并累计`scanner_stall_ps`。

2L-768H敏感性实验把PE从8减到4后，权重端口仍约1 beat/cycle，而MAC消费一个8权重beat需要2 cycles，最终makespan约为原来2.000×，并出现67,328次MAC queue stall。

`tvsim/engine/stalls.py::StallTracker`记录Retry原因、时间和blocker；**Retry次数不等于stall cycles**，实际时间损失体现在后续completion和makespan推迟。

#### 统一接口的适用边界

统一Accepted/Retry接口不表示所有后端在任何配置下都会拒绝请求：

- `BandwidthQueuedMemory`可立即接受多个请求，通过`_next_free_ps`串行完成，拥塞主要体现为完成时间延后；
- `GlobalSRAM`和`BankedSRAM`的物理容量当前主要是审计，越界会增加capacity retry计数，但不会仅因容量越界拒绝；bank/outstanding队列满才返回Retry；
- hierarchical/analytical后端可以采用更粗的接纳与服务语义。

准确口径是：细粒度事件路径中的PE、DMA、NoC、MAC FIFO通过Retry和credit显式传播反压；快速解析后端可通过串行服务和延迟完成表达拥塞，部分SRAM容量采用审计而非强制拒绝。

### 10.3 Ramulator接入与约10%差异

#### 职责划分

TVSim负责算子/tile调度、依赖、DMA、SRAM、NoC和整体makespan；Ramulator只替换LPDDR5请求服务：

```text
TVSim MemoryRequest
→ Ramulator try_send
→ DRAM控制器、bank、row buffer、refresh和命令时序
→ completion callback
→ TVSim completion token
→ 释放后续DMA/SRAM/PE事件
```

Ramulator不是独立运行整个Wan模型，也不是真实DRAM硬件测量。

#### 配置与进程内驱动

`tvsim/memory/ramulator.py::create_public_lpddr5_simulation`构造：

- `External` frontend，由TVSim外部驱动；
- LPDDR5-6400；
- FRFCFS scheduler；
- AllBank refresh manager；
- Open row policy；
- RoBaRaCoCh地址映射。

论文设计点标称总带宽为51.2 GB/s；Ramulator对照通过x64组织预设表示该聚合接口，不是逐一展开八个独立SoC通道控制器。

`RamulatorMemory`的同步过程为：

1. `try_send()`返回False时，TVSim返回`Retry("ramulator_request_queue_full")`并建立queue-credit token；
2. 接受后保存请求并返回Accepted；
3. `ramulator_tick`事件调用`simulation.tick(1)`；
4. `take_completions()`取出本周期完成请求；
5. `complete_request()`产生TVSim token，并唤醒credit waiters。

大请求由`tvsim/memory/factory.py`自动包上`tvsim/memory/dma.py`的固定事务拆分器。例如2 KiB读取在32 B事务下拆成64个独立Ramulator请求，全部完成后才产生原始2 KiB请求token。

#### 为什么与Ramulator比较

生产DSE使用快速解析后端，其核心为：

```text
service = max(latency, ceil(size_bytes / bandwidth))
start = max(now, previous_channel_free_time)
complete = start + service
```

它适合扫描token数、容量、channel和2D/3D放置，但省略了详细DRAM内部状态。与Ramulator比较的目的，是测量快速后端在目标负载上的适用范围，而不是证明Ramulator是绝对硬件真值。

实验固定同一Wan2.1-1.3B block和计算/staging路径，只切换LPDDR5后端：

| Tokens | 解析后端 | Ramulator | 相对差异 |
|---:|---:|---:|---:|
| 256 | 4013.28 µs | 4271.62 µs | 6.05% |
| 512 | 5887.46 µs | 6372.35 µs | 7.61% |
| 1024 | 9752.92 µs | 10689.71 µs | 8.76% |
| 4096 | 36701.52 µs | 40873.38 µs | 10.21% |
| 8192 | 82499.86 µs | 90801.89 µs | 9.14% |

证据：`model_validation/evidence/tvsim1_wan/dram_backend_token_sweep.json`。

#### 为什么解析模型偏快约6%–10%

解析模型主要计算bytes/BW和固定延迟；Ramulator还处理ACT/RD/PRE、row hit/miss/conflict、bank并行、FRFCFS重排、命令间隔和refresh推迟。该实验中解析模型持续偏快，符合其将部分DRAM开销压缩为理想带宽传输的抽象。

组件微测试`model_validation/evidence/tvsim1_wan/ramulator_component.json`进一步显示：16个顺序地址请求平均约58.5 cycles，而16个大步长冲突地址请求平均约396 cycles。相同请求数和事务大小，仅地址局部性变化即可显著改变命令级时序。

结论边界：

- 约10%不是普适常数，仅适用于该Wan block、LPDDR5组织和token扫描；
- 论文没有给出refresh、row conflict等各自贡献多少的逐项分解；
- Ramulator是较高保真度参考，不等于真实LPDDR5硬件测量；
- 该对照不证明HBF命令级准确性，也不支持“refresh已成为应用瓶颈”的结论。

### 10.4 MiniZed六个测量点

这不是六块板，也不是Wan的六个case，而是EdgeDRNN论文Table II的六个bare-metal DeltaGRU网络配置。原始数据固定在`model_validation/reference_data/edgedrnn_system_reference.json`。

平台契约：

```text
Avnet MiniZed / Zynq-7007S
PL 125 MHz，8 PE
INT8权重、16-bit激活
64-bit DDR3L权重端口，峰值1 GB/s
delta FIFO与weight FIFO均32项
输入维度I=40
```

| 配置 | 板卡平均延迟 | 原论文解析估计 | TVSim全事件结果 |
|---|---:|---:|---:|
| 1L-256H | 46.2 µs | 43.3 µs | 43.800 µs |
| 2L-256H | 90.7 µs | 91.6 µs | 91.440 µs |
| 1L-512H | 130.6 µs | 129.8 µs | 130.584 µs |
| 2L-512H | 252.6 µs | 262.9 µs | 262.720 µs |
| 1L-768H | 224.3 µs | 224.8 µs | 225.816 µs |
| 2L-768H | 535.6 µs | 541.6 µs | 541.512 µs |

#### 每个点如何构造

每个网络公开层数L、hidden size H、平均输入/递归delta稀疏度和板卡平均延迟。TVSim据此构造一个**确定性的代表性timestep**：

1. 由平均稀疏度计算active x/h columns并取整；
2. 确定性分布到扫描元素；
3. 逐元素执行delta scan；
4. 每个active column发射完整权重列的64-bit beats；
5. 经过有限FIFO和8-PE MAC；
6. 加入公开激活调度。

它不是重放完整音频数据集，不使用每个真实timestep的稀疏mask，也没有向六个板卡结果拟合隐藏延迟常数。

六点signed errors为`-5.195%、+0.816%、-0.012%、+4.006%、+0.676%、+1.104%`，绝对值平均为**1.968% MAPE**，最大绝对误差**5.195%**；原论文Equation 8的六点MAPE为**2.219%**。

#### 板卡与模型范围差异

MiniZed计时从PS启动输入AXI-DMA前开始，到输出AXI-DMA完成和PS `classification_layer`调用结束。TVSim显式建模PL scanning、权重传输、FIFO/MAC和激活调度；公开资料不足以参数化PS DMA setup、软件轮询、classifier细节和真实DDR row/bank时序。

因此1.97%的准确表述是：TVSim事件组成在六个公开板卡平均延迟上保持小误差并复现规模/稀疏度趋势；它不是所有PS/DDR细节均被逐周期验证，更不是Wan2.1真实ASIC误差。

### 10.5 公开RTL的1,000-timestep replay

#### Fixture与运行方式

公开EdgeDRNN仓库固定commit为`2f57fc6fdd81953e099e39628cec7316ff80bd38`。RTL fixture为：

```text
L=2，I=8，H=16，K=8 PE
1,000个输入timestep
2,000个gold functional outputs
testbench clock = 5 ns（功能仿真设置，不是MiniZed 125 MHz）
```

`model_validation/runners/tvsim1_wan/run_edgedrnn_system_validation.py::run_rtl_oracle`检查commit、复制到临时目录、用Verilator编译并运行公开testbench。核心RTL不修改；临时适配仅包括：

- 三个testbench动态文件数组改为固定数组以兼容Verilator；
- weight generator随机`tvalid`改为持续有效，对齐公开峰值带宽契约，避免把未知随机stall序列当作硬件时序；
- 添加非侵入式input/output/weight-beat计数器。

原RTL功能检查通过，Mismatch为0；这2,000个输出通过是**RTL自身功能检查**，不是TVSim重新计算了这些数值输出。

#### 每步记录的内容

计数器监听真实接口handshake，记录：

- `input_cycle`：输入valid&&ready；
- `layer1_output_cycle`：第一层最后激活输出；
- `output_cycle`：最终输出valid&&ready&&last；
- 总weight beats及layer1/layer2 beats。

示例：

```text
timestep 0：input=1212，layer1=1265，output=1386
            latency=174 cycles，beats=132（36+96）
timestep 1：input=1395，output=1716
            latency=321 cycles，beats=276
```

“1000步”指公开fixture中实际执行的1,000个递归时间步，每步具有不同动态稀疏活动。

#### TVSim使用什么作为replay输入

这是**trace-driven replay**，不是TVSim盲预测稀疏mask。TVSim读取RTL逐步、逐层物理weight-beat数。该fixture中：

```text
一个active column权重 = 3 × H × 1 B = 48 B
一个总线beat = 64 bit = 8 B
所以一个active column = 6 beats
```

例如timestep 0的132 beats对应22个active columns。1,000步合计：

```text
21,500 active columns
129,000 weight beats
1,032,000 weight bytes
```

RTL未导出内部每个delta mask位置，因此每层active column数量精确，层内x/h位置采用确定性均匀放置。

控制调度使用公开FSM推导值：

```text
每层activation = 5×(H/K+1)+1 = 16 cycles
层间feedback = H/K+6 = 8 cycles
相邻输入restart = 9 cycles
```

#### 0.041%及其边界

比较窗口为第一个timestep输入到最后一个timestep输出，不包含Verilator启动前缀：

```text
RTL窗口   = 190430 - 1212 = 189,218 cycles
TVSim窗口 = 189,295 cycles
差值      = 77 cycles
相对误差  = 0.04069%
```

同时保留以下结果，避免总窗口误差掩盖单步差异：

- 129,000 weight beats和21,500 active columns完全一致；
- weight bytes与MAC beats守恒；
- 每timestep MAPE = **2.04%**；
- 单步最大绝对误差 = **11.11%**。

因此0.041%表示长窗口聚合误差很小，不表示每一步都精确到0.041%。该实验验证的是以RTL物理权重活动为输入的事件重放、FSM组成和反压；与MiniZed板卡实验互补，二者都不是Wan真实芯片验证。

### 10.6 复习与面试时的结论边界

- 1.97%来自EdgeDRNN MiniZed六网络平均延迟，不是Wan硬件误差；
- 0.041%来自公开EdgeDRNN RTL的1,000步总窗口，同时必须记得每步MAPE 2.04%、最大11.11%；
- RTL replay使用观测weight beats，不是纯盲预测；MiniZed六点使用平均稀疏度构造代表timestep，不是完整音频trace；
- Ramulator约10%差异是特定配置下解析与命令级后端的差距，不是普适校准常数；
- Accepted/Retry是统一接纳接口，但快速后端可用延迟完成代替输入Retry，SRAM容量部分为审计；
- TVSim完整staging makespan、PE busy和SCALE-Sim stall-free bound属于不同契约，不可把比例解释为某一方算术错误；
- 生产规模Wan投影使用hierarchical operator-envelope模式，其绝对时间不能与task-level或真实芯片直接混用；
- 3D HBF案例主要证明共同驻留和带宽隔离，当前配置不是显著能效收益，也不是命令级HBF验证。
