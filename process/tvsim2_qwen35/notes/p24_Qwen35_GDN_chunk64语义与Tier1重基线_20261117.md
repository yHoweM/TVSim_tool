# P24 — Qwen3.5 GDN chunk=64语义与Tier-1重基线

日期：2026-11-17  
状态：算法参考路径已核对；SA代理周期已重算；三角求解、FP32能耗与内存反压仍未建模。

## 1. 本轮目标和边界

复核P17的128-token GDN宏块能否直接当成一个GDN求解chunk，并据官方参考实现重算P21/P22的GDN主GEMM工作量。保留P21/P22结果作为历史基线；P24只做**参考实现c=64**的重基线，不宣称已得到最终TTFT或生产kernel的精确时序。

固定比较点：8P、B=8、Lin=1024、每核128×128 SA、500 MHz、SP=4 MiB/core、FFN完整H驻留。每P核一个batch；每个GDN层有8个128-token外层宏块，16个K head、32个V head，head维度128。

## 2. 官方参考实现核对

核对的源文件固定在 Hugging Face Transformers commit `42cd3d9b5c7be7adc3e0578a9a7cb1c4b40b0e55`：

- Qwen3.5配置为16个K head、32个V head，K/V head维度均为128。配置定义见[固定commit的Qwen3.5 config](https://github.com/huggingface/transformers/blob/42cd3d9b5c7be7adc3e0578a9a7cb1c4b40b0e55/src/transformers/models/qwen3_5/configuration_qwen3_5.py#L613-L732)。
- `torch_chunk_gated_delta_rule`的fallback默认`chunk_size=64`；调用处没有显式传`chunk_size`。因此本次把128-token外层宏块映射为**两个顺序执行的64-token chunk**。第二个chunk以第一个chunk更新后的recurrent state为输入。函数和调用分别见[chunk默认值](https://github.com/huggingface/transformers/blob/42cd3d9b5c7be7adc3e0578a9a7cb1c4b40b0e55/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L2624-L2649)及[Qwen3.5调用点](https://github.com/huggingface/transformers/blob/42cd3d9b5c7be7adc3e0578a9a7cb1c4b40b0e55/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L3181-L3204)。
- fallback将Q、K、V、beta和decay转为FP32后计算；GDN chunk主路径并非天然等价于“FP8 SA上直接跑”。[FP32转换代码](https://github.com/huggingface/transformers/blob/42cd3d9b5c7be7adc3e0578a9a7cb1c4b40b0e55/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L2698-L2705)。
- 参考算法构造`ut_system=(KβKᵀ)⊙D`，然后用`solve_triangular(..., upper=False, unitriangular=True)`求解。对其严格下三角部分而言，有效求解矩阵是`I + tril(ut_system, -1)`；对角线隐式为1。导出分支先取负严格下三角，再加单位阵构造逆矩阵。[构造与求解代码](https://github.com/huggingface/transformers/blob/42cd3d9b5c7be7adc3e0578a9a7cb1c4b40b0e55/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L2767-L2802)。
- chunk scan先计算`v_new`，再形成chunk输出和更新recurrent state；[顺序状态更新](https://github.com/huggingface/transformers/blob/42cd3d9b5c7be7adc3e0578a9a7cb1c4b40b0e55/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L2820-L2838)。

**适用边界：**这是Transformers参考fallback的精确来源和算法语义，不代表每次推理都会执行该Python fallback。源码存在kernel dispatch/override装饰器；正式定稿前需固定目标软件栈与实际kernel版本，确认它是否保持c=64、FP32中间值和相同求解语义。

## 3. 每个64-token chunk的六个主GEMM

按单SA串行调用、`cycles = K + M + N - 2`的Tier-1 proxy。表中矩阵形状为`M×K`乘`K×N`，每项按一个V head计：

| 运算 | M | N | K | MAC | SA波前cycles |
|---|---:|---:|---:|---:|---:|
| KβKᵀ | 64 | 64 | 128 | 524,288 | 254 |
| QKᵀ | 64 | 64 | 128 | 524,288 | 254 |
| KcSpre | 64 | 128 | 128 | 1,048,576 | 318 |
| QdSpre | 64 | 128 | 128 | 1,048,576 | 318 |
| A×Vnew | 64 | 128 | 64 | 524,288 | 254 |
| Kdᵀ×Vnew | 128 | 128 | 64 | 1,048,576 | 318 |
| **合计/head/chunk** |  |  |  | **4,718,592** | **1,716** |

一个128-token外层宏块有两个顺序chunk。因此每个P核、每个宏块的六个主GEMM由旧模型的402,653,184 MAC / 73,344 SA cycles调整为301,989,888 MAC / 109,824 SA cycles。MAC下降25%，但较小矩阵的fill/drain proxy使波前周期上升50%。这些周期**不包含**两次unit-lower triangular solve、decay/softmax类SFU、vector运算和状态依赖延迟。

一个可研究的优化点：16个K/Q head分别服务两个V head，原始`QKᵀ`可在两个V head间共享，之后各自应用不同decay矩阵。Transformers fallback在扩展后的V-head张量上表达运算；本次基线保留逐V-head计算，不把自定义硬件可能实现的共享收益提前记入结果。

## 4. P21/P22时序重基线

重算器：`model_validation/runners/tvsim2_qwen35/run_qwen35_gdn_chunk64_rebaseline.py`  
结果：`model_validation/evidence/tvsim2_qwen35/qwen35_gdn_chunk64_rebaseline/qwen35_gdn_chunk64_rebaseline_v1.json`  
实现：`tvsim/targets/qwen35.py::audit_prefill_gdn_chunk64_rebaseline`

| 指标 | P22历史基线 | P24 c=64参考重基线 | 差值 |
|---|---:|---:|---:|
| Tier-0 ideal cycles/core | 440,872,960 | 439,693,312 | −1,179,648 |
| Tier-0 ideal time | 0.881745920 s | 0.879386624 s | −0.002359296 s |
| Tier-1 modeled cycles/core critical path | 479,457,202 | 486,461,362 | +7,004,160 |
| Tier-1 modeled time @500 MHz | 0.958914404 s | 0.972922724 s | +0.014008320 s |
| 全部8P prefill主GDN GEMM MAC | 历史计数 | 减少154,618,822,656 | −25%（仅该子项） |

P24的0.972923 s只表示：替换GDN六项主GEMM的矩阵形状、MAC数和单SA波前proxy后，原P22 Tier-1关键路径的部分重算。不能称为最终TTFT；三角求解和内存系统仍会抬高真实执行时长。P22中“Tier-1比Tier-0高约8.76%”也不再适用于这一GDN重基线。

## 5. 求解工作量与精度缺口

每个64×64 unit-lower系统有128列RHS。若直接前代求解，严格下三角乘加数为`64×63/2×128=258,048`/RHS；两次求解共516,096 MAC/V-head/chunk。按32个V head和每128-token宏块两个chunk计，为33,030,144 MAC/P-core/macroblock；整次8P、24个GDN层、8个宏块约50.734G MAC。

这个MAC数不能直接换成SA周期：每行有前代依赖，架构还需决定FP32数据如何通过32×32分块求解、专用vector/datapath或其他实现。P17写的通用`triangular_solve(T, RHS)`应补充为单位下三角求解，并验证隐式对角线和符号；不能把求解器周期视作已实现结果。

当前`0.22 pJ/MAC`是全模型名义FP8系数。参考fallback把GDN临时张量升为FP32，所以P24 JSON里的MAC能耗仍只是“套用FP8系数”的敏感性估算，不能作为GDN能耗证据。需要先确定目标kernel精度，并用精度对应的能耗参数、量化质量/准确率评估重算。持续状态FP32与SA FP8/BF16路径间的转换也要进入流量和能耗核算。

## 6. SRAM结论暂不下调

不能因chunk从128缩为64就直接下调P17的3,776 KiB/core逻辑高水位。外层QKV、投影和权重tile仍可能按128 tokens处理；chunk级临时张量尺寸减小，但官方fallback是FP32，且chunk间有state handoff。应先列清每个临时张量的dtype、形状、首末使用事件，以及它是否能复用/覆盖，再重新做live-range峰值。P24结果目前沿用原SRAM DSE数字，只用于时序/主GEMM工作量比较。

## 7. 下一步执行顺序

1. **固定kernel路径：**将Transformers源固定到上述commit；对目标部署后端确认chunk size、精度、是否使用专用kernel，并记录实际映射。
2. **三角求解时序与SRAM live set：**已在[P25](p25_Qwen35_GDN三角求解映射与SRAM重核_20261117.md)形成32×32 blocked调度、FP32 lane敏感性和337 KiB scratch候选；这些仍需具体硬件参数与bank/端口审计。
3. **再接入Tier-1/事件模型：**加入GDN vector/SFU与solve后，再接SRAM/NoC/DRAM服务和反压；以完整事件makespan取代当前独立proxy相加。
4. **精度能耗闭环：**只有在FP32或降精度实现确定并有准确率/数值误差证据后，才重算GDN能耗和论文能效结论。
