# SmolVLA直接微调短试验结果

> 报告阅读版。日志、模型、轨迹及原始记录见[实验目录](../../../../experiments/reinforcement-learning/runs/20261006-direct-finetune-v1)；[原始正文](../../../../experiments/reinforcement-learning/runs/20261006-direct-finetune-v1/REPORT.md)。

固定同PyTorch后端、新IID决策噪声协议、原物理保护；任务为lift/hold。100步是短训练回归，不代表收敛。

| 方法 | success | drop | timeout | model_limit | physics_error |
|---|---:|---:|---:|---:|---:|
| original | 1 | 1 | 3 | 3 | 0 |
| bc | 0 | 0 | 8 | 0 | 0 |
| rl | 0 | 0 | 8 | 0 | 0 |

8个固定场景配对噪声种子不能证明泛化/真实机器人提升。训练301–316独立于这些评测噪声；2001–2050未使用。
旧episode固定噪声101/105与原PyTorch完整动作哈希一致；新协议每个2Hz决策独立采样，不能把新成功率与旧37.5%混作同一比较。

| 阶段 | 全GPU采样峰值 MiB | Torch分配峰值 MiB | Adam状态 MiB |
|---|---:|---:|---:|
| bc | 3467 | 3301.8 | 762.0 |
| fpo | 3509 | 3296.7 | 762.0 |

GPU各阶段单模型串行，allocator5120MiB/外部采样6144MiB，均不是全局硬上限；每次退出观察60秒。
所有资源guard通过：True；冻结VLM/更新权重/源身份通过：True。
实际配置为冻结350,165,184参数的视觉语言骨干，训练99,880,992参数的动作专家及投影层；FP32、microbatch1、梯度累积4、AdamW lr1e-6。3509MiB约3.43GiB，已验证本机8188MiB显卡能容纳这一配置；未测试全量450M参数微调。

FPO代理exp(old_CFM-new_CFM)，K=1同MC、完整50x32 chunk、RTC修正；lambda_BC=1，actor无物体真值/接触输入，无critic，特权量仅用于原奖励/终止。
依据[McAllister等Flow Matching Policy Gradients](https://arxiv.org/abs/2507.21053)，此处SmolVLA+RTC适配是试验，CFM代理不是精确likelihood。
原50条演示已训练过原模型，固定CFM探针仍属于训练分布，不能称独立验证集。

BC与FPO的400条demo抽样序列逐项一致：True；代理ratio范围0.92227–1.03870，平均clip比例0.0000。
固定真实demo动作探针最大raw变化：BC=0.037242，FPO=0.034130；不代表所有仿真状态上的漂移上限。
扩大训练门槛：未通过，不自动扩大训练。
RL相对原模型新增成功0个、丢失成功1个；RL是否胜过BC：False。

图像：`training-comparison.png`；机器结果：`analysis.json`；逐回合图像/动作/物理轨迹：`original`、`bc-eval`、`rl-eval`；训练日志/权重：`bc`、`fpo`。

## 耗时与失败位置

正式串行pipeline墙钟耗时38.88分钟，包含每个GPU阶段的60秒退出观察。BC阶段短训练回归墙钟97.81秒；FPO阶段含693个旧CFM缓存、训练与保存约297.53秒；实际100次optimizer updates分别约90秒和172秒。

| 评测 | 8回合墙钟合计 秒 | 平均 秒/回合 |
|---|---:|---:|
| original | 251.42 | 31.43 |
| BC | 391.51 | 48.94 |
| FPO+BC | 392.34 | 49.04 |

失败轨迹复算见`failure-diagnostics.json`：原模型2/8回合形成过双侧接触，最长连续5.78秒；BC仅1/8有短接触，最长连续0.33秒；FPO仅3/8有短接触，最长连续0.58秒。BC/FPO所有回合均未形成满足离桌3cm的连续lift-hold。当前主要表现为抓持形成/保持不足，尚未进入成功抬升阶段。
初始同输入、同noise下的执行前25帧预测，BC/FPO对原网络的最大关节变化分别为.03506/.03142rad；抓持轨迹随后分叉。该关联不是每个失败的唯一因果证明。

两组示范抽样400/400相同；末尾PyTorch/CUDA/demo NumPy RNG状态也相同，详见`paired-rng-check.json`。原50条demo固定CFM均值.102871→BC .058446（下降43.2%）/FPO .061653（下降40.1%），仍为训练分布探针。

## 结论边界与下一步

显存与可微训练链路已验证可用；这次100步适配没有成功率收益，扩大门槛未通过，未自动追加训练/种子。原checkpoint继续保留为基线，新权重不替换部署。
当前证据支持“微调改变了策略，并在本协议下削弱了稳定抓持”；没有新的GPU故障或真实数值异常。材料/布局/相机与现实的偏差仍未实测校准，不能把所有失败单独归因于模型容量或仿真环境。旧固定noise3/8与新IID1/8在训练前就不同，说明推理噪声协议的影响需要单独控制。
下一轮宜先复测原部署固定noise协议，控制相同基线；再做更保守的参数更新与基座velocity/动作保真约束，评测通过后增加on-policy采样轮数。另一个待验证的适配风险：原SmolVLA BC目标仅7物理动作维，本轮FPO按32维均值计算，其中25维不属于真实动作。可以保留50帧RTC tail、对非物理维加mask做对照；本轮结果没有证明这是唯一原因。
100步与单个固定场景不足以判断直接RL路线的长期收敛能力。更长训练应在这些小对照稳定后进行；不能仅因为显存足够就扩大一个当前失效的配置。

独立实现审查与修复复核：`independent-code-review.md`、`independent-code-review-followup.md`；最终证据复核见`independent-result-review.md`。
验证：完整RL suite170 passed+58 subtests；原物理边界9 passed。首次测试环境中的15项旧direct导入失败属于base pyarrow/NumPy ABI路径冲突，改用已安装的兼容路径后通过，无依赖升级或屏蔽测试。

最终独立结果复核通过，无封存阻塞；复算了1955条决策记录、693条MC缓存样本/优势及155个Adam参数状态均更新100次。未来7维mask对照需控制归一化尺度：直接将mean32改成mean7也会改变物理项及BC相对权重，不能把两种变化混作单一因素；完整建议及未检查项见独立结果复核报告。本轮未发起该新实验。
CPU收口源码/原checkpoint/演示及采集输入复核见`closure-source-verification.json`。`completion-manifest.pipeline.json`保留自动pipeline的暂存清单，最终证据以重新生成并逐文件复核的`completion-manifest.json`为准。
