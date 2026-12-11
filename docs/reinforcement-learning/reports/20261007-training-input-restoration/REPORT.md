# 训练输入恢复验证

> 报告阅读版。日志、模型、轨迹及原始记录见[实验目录](../../../../experiments/reinforcement-learning/runs/20261007-training-input-restoration)；[原始正文](../../../../experiments/reinforcement-learning/runs/20261007-training-input-restoration/REPORT.md)。

原checkpoint仅恢复语言换行、不更新参数，配对成功从1/8提升到7/8：新增6个成功，保留原102成功。两项恢复后的100次BC更新也是7/8；只恢复尾部汇总为0/8，与旧BC相同。当前主要收益来自原训练语言条件恢复，不能算作RL收益；新短BC保持了恢复后的成功回合，但没有超过该原模型基线。

先做原checkpoint零更新语言对照，再保持旧语言只修尾部BC，最后恢复两项。每组短BC均从原checkpoint训练100次更新、microbatch1累积4，400条抽样一致；未进行新RL或长训练。

| 方法 | 成功 | 掉落 | 超时 | 材料模型边界 | 数值异常 |
|---|---:|---:|---:|---:|---:|
| original_deployment | 1 | 1 | 3 | 3 | 0 |
| original_newline | 7 | 0 | 1 | 0 | 0 |
| bc_old | 0 | 0 | 8 | 0 | 0 |
| bc_tail_only | 0 | 0 | 8 | 0 | 0 |
| bc_restored | 7 | 0 | 1 | 0 | 0 |

仅固定场景101–108的配对噪声种子，未使用2001–2050；不是实机/跨场景成功率估计。
旧10-token原模型101/102完整执行动作哈希复测一致；图像、state、t0噪声相同，原checkpoint/物理模式/阈值相同。
尾部loss按全部有效7维动作元素汇总；[7,50,50,50]权重恢复7/157、50/157、50/157、50/157。actor项仍按microbatch平均，不改FPO维度/尺度。
语言训练/评测/overlay/on-policy采集显式绑定；旧10-token默认推理保留，新训练默认11-token，并要求评测显式选择相同条件。
BC实际flow time为0.001+0.999×Beta(1.5,1)，online FPO为uniform，固定probe为.5。新配置已准确记录，旧封存配置不改。

| 阶段 | 全GPU采样峰值MiB | 退出观察秒 |
|---|---:|---:|
| repeat | 2572 | 60.0 |
| newline-original | 2572 | 60.0 |
| bc-tail-only | 3467 | 60.0 |
| bc-tail-only-eval | 2572 | 60.0 |
| bc-restored | 3467 | 60.0 |
| bc-restored-eval | 2572 | 60.0 |

显存allocator5120MiB、外部采样终止6144MiB；所有guard/清理通过，无新Xid。冻结VLM身份不变；两组各155个Adam参数状态实际step=100。
训练抽样及末尾Torch/CUDA/demo NumPy RNG相同：True；尾部单项修改前3次无padding更新loss完全一致：True。
8条固定CFM probe仍属于原训练数据，100次更新不能说明收敛。旧BC和新BC在padding处loss汇总定义不同，不能把聚合曲线纵向差异全部解释为拟合收益。

配对结果与逐轨迹抓持诊断：analysis.json、failure-diagnostics.json；训练图：validation-comparison.png。
原部署checkpoint不替换；本轮仅验证预处理恢复。是否扩大RL需另行根据成功率、抓持稳定性及新采集对照判断。

原训练条件末尾换行产生11个有效token，最后为198；旧导出/微调条件为10个。这里使用同一原checkpoint、同一完整FP32网络与数据统计，改变的是任务字符串和attention mask。恢复两项后的权重仍是独立试验overlay；原ONNX包含旧语言条件的导出图，本轮没有重新导出/切换ONNX或实机部署。新PyTorch评测需显式传 `--language-protocol training-newline-v1`，新微调默认即为该条件；推理旧默认保留用于复现，不能省略语言协议后混用成绩。

同样8条训练分布probe、固定noise/.5 time下，无参数更新时的CFM均值由旧语言.102871降到换行语言.011622。恢复两项并训练100步后为.011908（约上升2.5%）；尾部单项为.058266。该结果支持原checkpoint在原训练语言条件下已更接近这组演示标签，不支持把随机训练loss振荡直接解释为“50条数据的模型完全没拟合”。8条probe不属于独立验证集，也不证明整体训练收敛或泛化。

恢复语言后，原模型和恢复后的BC均8/8出现过双侧接触；剩余105均有约5秒连续双侧接触，但香蕉底部峰值分别只有19.83mm/24.61mm，低于保持3cm的成功条件，完整有效lift-hold为0。这个失败现在属于抬升未完成，不能再统一描述为抓不到。没有降低3cm/2秒成功条件、.5材料边界或原数值保护；这一条仍不能单独确定为模型容量或仿真与实机差异。

这里恢复的是服务器每卡batch4的有效元素汇总定义，未声称复现原4卡、有效batch16的训练过程。实际仍冻结350,165,184个VLM参数，更新99,880,992个专家/投影参数，FP32、microbatch1、累积4、AdamW lr1e-6；每组100步是回归预算。FPO actor项、32D代理、RTC与奖励保持原实现，此轮没有新FPO更新。旧FPO+BC 0/8仍是旧语言条件下的历史结论，不能替代正确语言条件下的新RL实验；旧语言on-policy记录/CFM缓存会被新语言gate拒绝。

完整RL suite最终176 passed、61 subtests passed；初次3个tokenizer导入错误是base SciPy/NumPy ABI冲突，测试fixture改用checkpoint真实GPT2TokenizerFast直接入口后全部通过，无安装变更或屏蔽测试。6个guard均通过，退出各观察60秒，owned进程/后代均清理、无新Xid。CPU原forward汇总与恢复算法在100组合成可微误差下最大loss差4.44e-16、梯度差2.22e-16，只证明汇总代数。

流水线墙钟28.25分钟。训练图已人工查看，包含三种BC配置的10步平滑loss、配对结果、显存与固定probe。实现独立审查见independent-code-review.md；结果独立复核及最终旧/新证据封存记录另附。本轮不自动扩大训练，后续应以带换行原checkpoint的7/8为基线，重新采集匹配语言的on-policy数据，再做短FPO/BC配对。
