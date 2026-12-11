# 本机直接微调短试验：执行完成，效果门槛未通过

用户授权按直接网络微调建议执行，并要求优先验证本机显存。仅本机仿真；原checkpoint、演示数据与已封存旧证据未覆盖。物理协议仍为trilinear / arm_bias / legacy wrist camera / trilinear_v1，J阈值均.5，其他终止保护不变。任务为双侧抓持、香蕉底离桌3cm、连续保持2秒的lift-hold。

证据：[完整报告](evidence/20261006-direct-finetune-v1/REPORT.md)、[训练与对照图](evidence/20261006-direct-finetune-v1/training-comparison.png)、[机器汇总](evidence/20261006-direct-finetune-v1/analysis.json)、[24回合失败位置](evidence/20261006-direct-finetune-v1/failure-diagnostics.json)。设计/计划：`docs/superpowers/specs/2026-10-06-direct-finetune-design.md`、`docs/superpowers/plans/2026-10-06-direct-finetune.md`。ledger：`.superpowers/sdd/2026-10-06-direct-finetune/progress.md`。

## 显存与训练

冻结视觉语言骨干350,165,184参数，仅更新动作专家及投影层99,880,992参数；FP32、microbatch1、梯度累积4、AdamW lr1e-6。BC-only与FPO+BC均从同一个原checkpoint开始，各100个实际optimizer updates。BC全GPU采样峰值3467MiB，FPO3509MiB（约3.43GiB）；Torch峰值3301.8/3296.7MiB，梯度381.0MiB，Adam两阶状态762.0MiB。这一配置已实际验证可容纳于本机8188MiB显卡；没有测试全量450M参数微调。

allocator预算5120MiB、外部采样停止预算6144MiB，均非全局硬上限。7个guard均passed、每次退出观察至少60秒、无新Xid、自有进程及后代均清理。结束后GPU15/8188MiB、无CUDA compute PID；临时power/control仍on，未进行GPU reset、驱动/BIOS/桌面配置修改。

冻结VLM SHA不变、训练参数SHA改变；原checkpoint SHA仍为9815c3a75369ad6f23ef608d8c77a917b86ccb49832a30fc75d12e907e4dd04d。新权重分别存于`bc/trainable.safetensors`、`fpo/trainable.safetensors`，未替换原部署。

## 正式同协议对照

| 方法 | success | drop | timeout | model_limit | physics_error |
|---|---:|---:|---:|---:|---:|
| original | 1 | 1 | 3 | 3 | 0 |
| BC-only | 0 | 0 | 8 | 0 | 0 |
| FPO+BC | 0 | 0 | 8 | 0 | 0 |

三组均同PyTorch后端、同一固定场景、配对101–108噪声种子、iid-decision-v1（每个2Hz决策独立高斯噪声），原物理保护和终止阈值一致。不是8个独立场景或真实机器人成功率。旧episode固定noise的101/105复测动作SHA及结局逐位一致；旧协议3/8与新协议1/8不能混合比较。`model_limit`是软体材料模型工作域保护，不是神经网络能力标签。2001–2050仍未使用。

正式pipeline于2026-10-06 22:44:54+08开始、23:23:46+08结束，墙钟38.88分钟。collect301–316共16条轨迹、693个决策，7success/8timeout/1model_limit。FPO使用同MC的old/new CFM代理、PPO clip、完整50×32 chunk和RTC修正、MC回报加跨轨迹同决策位置LOO基线，无critic；actor仅原RGB/state，特权真值只用于奖励/终止。RL-only的expert/state/action_out梯度有限且非零，冻结VLM无grad。

BC/FPO的400条demo抽样逐项一致，末尾PyTorch/CUDA/demo NumPy RNG状态也一致。固定训练分布CFM探针均值.102871→.058446/.061653，下降43.2%/40.1%；不是独立验证集，也不能证明任务收敛。

两组微调最长连续双侧接触仅.33/.58秒，均未形成有效lift-hold，主要失败发生在稳定抓持形成/保持阶段。扩大门槛未通过（RL未新增原成功、丢失1个、未胜BC），expand_training=false，未追加长期训练或种子。旧残差试验seed43/44授权未转用于本轮。

## 解释边界与后续

显存足够、可微训练链路可用；当前短试验没有任务收益。100 updates与单个固定场景不足以判断直接RL长期能力。无新数值异常不代表仿真已完全校准；材料/布局/相机与真实数据的差异仍未实测，不能把所有失败单独归因于环境或模型容量。

下一轮先控制原部署固定noise协议，再做更保守的更新与基座velocity/动作保真约束；小对照改善后才增加on-policy轮数。32维FPO代理中的25个非物理动作维是待验证适配风险，可保留50帧RTC tail并做7物理维loss mask对照；本轮未证明其为失败主因，BC-only同样退化。本轮未启动这些新实验。

## 验证与证据收口

完整RL suite170 passed+58 subtests，原物理边界9 passed。首次15项旧direct导入失败属于base pyarrow/NumPy ABI路径冲突，采用已安装兼容路径后通过；无升级依赖、屏蔽测试或放宽物理保护。

实现审查2项Important已在单次修复中解决：独立online RNG防止改变BC demo序列；分析绑定实际overlay SHA/模式/路径防止混用控制组。历史BC trainer快照/权重/结果保留，唯一源码差异由`bc-source-adoption.json`精确绑定已审查diff及400条原demo复现。报告见`independent-code-review.md`与`independent-code-review-followup.md`。

CPU收口重hash2373个唯一文件，源/原checkpoint/17演示文件/2148训练rollout文件全部通过，详见`closure-source-verification.json`。最终独立结果审查通过、无封存阻塞，见`independent-result-review.md`；复算1955条决策、693条MC样本/优势、155个Adam状态的100次实际更新。7维mask的下轮对照需控制mean32/mean7归一化尺度，避免同时改变物理项权重；本轮未启动该实验。

自动pipeline暂存清单原样保留为`completion-manifest.pipeline.json`；最终新增诊断/审查/报告统一纳入重新生成的`completion-manifest.json`并逐hash验证。生产源码和GPU证据自正式pipeline起未再修改。当前没有待运行训练任务；保持原checkpoint为基线，未将此负结果概括为直接RL路线长期失败。
