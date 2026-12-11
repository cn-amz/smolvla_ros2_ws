# 恢复输入后的直接 FPO100：完整短训练与配对评测

> 报告阅读版。日志、模型、轨迹及原始记录见[实验目录](../../../../experiments/reinforcement-learning/runs/20261007-fpo-newline-v2)；[原始正文](../../../../experiments/reinforcement-learning/runs/20261007-fpo-newline-v2/REPORT.md)。

日期：2026-10-07。用户授权在输入恢复后继续训练，并要求详细问题报告。本轮沿用既有直接微调设计，重新采集匹配语言的on-policy数据；生产代码未修改。原模型/BC对照复用完整核对通过的恢复封存证据，不重新训练BC、不覆盖旧实验。

**结论：输入恢复后的原模型7/8、BC100为7/8，新FPO+BC100为6/8，当前没有RL额外收益。** 105获益，102和106退化；不追加长训练或种子，不替换原模型/ONNX。详细根因与修复报告位于原超时修复同目录：[TRAINING_INPUT_FIX_20261007.md](../../../engineering/TRAINING_INPUT_FIX_20261007.md)。

## 协议与真实训练

原checkpoint SHA `9815c3a75369ad6f23ef608d8c77a917b86ccb49832a30fc75d12e907e4dd04d`；明确 `training-newline-v1`、11有效token、固定长度48，IID每次2Hz决策噪声。训练采集301–316、开发评测101–108，两者是同一固定场景的不同噪声序列。没有场景随机化/独立holdout/实机操作，2001–2050继续封存。

16条原模型采集：success10、drop0、timeout2、model_limit4、physics_error0；572个决策，363正/209负LOO优势。用匹配条件原网络重新缓存old CFM；没有复用无换行的历史rollout/缓存。

新网络从原checkpoint起点seed42完成100次optimizer updates：FP32、冻结350,165,184个VLM参数，更新99,880,992个专家/投影参数，microbatch1、累积4、AdamW lr1e-6/betas(.9,.95)、grad clip1。FPO代理ratio=exp(old_CFM−current_CFM)，K1、clip.2、全50×32/RTC；BC是7个物理动作维、有效步权重、lambda1。actor只RGB/机器人state及RTC历史；物理真值用于既有奖励/终止/保护，无privileged critic。

控制证明：与封存BC同400次示范抽样、同11次padding权重、末尾Torch/CUDA/demo RNG完全一致；两个真实优化器均155个状态×step100。首次actor-only专家/state/action_out有限非零梯度、VLM无梯度、初始ratio1。冻结VLM哈希不变、trainable哈希改变、输入来源不变，overlay实际字节/metadata/base/语言身份全部核对。

## 全部配对结果

| 方法 | success | drop | timeout | model_limit | physics_error |
|---|---:|---:|---:|---:|---:|
| 原模型，恢复换行，零更新 | 7 | 0 | 1 | 0 | 0 |
| 恢复BC100 | 7 | 0 | 1 | 0 | 0 |
| 新FPO+BC100 | 6 | 0 | 1 | 1 | 0 |

| seed | 原模型 | BC100 | FPO100 |
|---|---|---|---|
| 101 | success | success | success |
| 102 | success | success | timeout |
| 103 | success | success | success |
| 104 | success | success | success |
| 105 | timeout | timeout | success |
| 106 | success | success | model_limit |
| 107 | success | success | success |
| 108 | success | success | success |

新增1、丢失2，净少1成功。`outcome_expansion_gate=false`、`rl_added_value_gate=false`。8个开发噪声种子没有统计泛化解释；不能把输入修复的1/8→7/8算作RL收益，也不能把本轮短负结果证明为直接RL永远无效。

物理trace确认：RL105有效lift最长2.02s、peak73.55mm；RL102双侧最长1.63s、有效lift0、peak10.82mm；RL106双侧最长0、14.377s时left pad detF=.499914，以pad_compression正常终止。材料边界与真实数值异常分开记录，没有放宽阈值或关闭保护。

## loss、代理、保真与性能

全部采样ratio范围.952547–1.079690，clip_fraction全0；实际参数和actor梯度均变化，不能用“clip没发生”认定训练未执行。原固定8个训练分布CFM探针均值.01162183，BC后.01190847，新FPO后.01240845（比原+6.77%），不是holdout/收敛证明。单一真实示范raw动作探针最大变化.00870043，不能当作全局动作漂移上界。

| 方法 | 实际推理次数 | 调用次数加权推理均值 | 8回合墙钟合计 |
|---|---:|---:|---:|
| 原换行模型 | 307 | 223.10ms | 269.08s |
| BC100 | 312 | 222.07ms | 278.54s |
| 新FPO100 | 315 | 223.32ms | 272.38s |

不同轨迹上的日志不是同输入性能基准；没有明显速度变化，不宣称1ms级加速。计时含动作入口/去噪/CPU传输，CUDA同步后结束，未含相机/observe IPC/落盘。

三GPU阶段串行，allocator5120MiB、外部采样6144MiB（不是全局硬显存上限），RAM4GiB/磁盘12GiB预留。collection/eval外部峰2572MiB，FPO峰3509MiB≈3.43GiB；Torch peak allocated3296.65MiB、reserved3358MiB，Adam762.03MiB。三个guard全passed，每阶段退出后完整观察60秒、无新Xid、自有PGID/后代全部消失；未resetGPU/修改系统/杀其他任务。

流水线13:47:52→14:09:41，约21.82min；16回合采集墙钟486.47s、FPO阶段281.58s、8回合评测272.38s，其余包括启动/身份检查/退出观察/分析。100次更新不是残差PPO的环境步数，也不足以判断收敛。

![训练、任务结果与显存](../../../../experiments/reinforcement-learning/runs/20261007-fpo-newline-v2/training-comparison.png)

## 保持的物理约束与后续判断

trilinear/arm_bias/legacy wrist camera/trilinear_v1；J三项.5；finite/fold/inversion/adaptive保护全部保留。成功仍是底部≥3cm、双侧接触、不碰桌、连续2s；回合30s。模型仍只评测抓取抬升，不是放置到白纸的完整任务。

输入适配差异已通过零参数更新对照验证，本轮FPO的退化属于当前固定条件下更新策略的行为变化；材料工作域、视觉/场景仿真差异及原50条轨迹覆盖仍有限。全32D代理与7D控制、K1方差、RTC、BC保真等是待检验的算法假说，本轮没有对这些做消融，不能给某一项定唯一根因。先检验代理目标/估计与保真，再确定分阶段多轮采样预算；本轮不直接扩大到8万/16万。

## 证据与复核

启动adoption完整重hash原恢复4319文件、1关联文档、6关联源码；固定其manifest SHA `ff9cea9b58a77e8f0875325f230e45f5f126bc59c068591fd610de3fbce7cff9`。旧对照/旧模型未改，新runner/analyzer和所有producer/guard在启动、阶段间、最终均绑定哈希。

本轮收口重hash13,839个唯一文件passed：旧7174+4doc、26+1doc、4319+1doc+6sources均保持原seal，17正式demo和新来源/源码快照未变。14:13:33最终GPU15MiB、compute PIDs为空、Xid为空、RAM可用18038.83MiB、磁盘空闲83.53GiB。最终新清单最后创建，关联详细报告/dated入口/交接文件，独立逐hash验证另存/tmp；封存后不回写。

- [机器可读完整分析](../../../../experiments/reinforcement-learning/runs/20261007-fpo-newline-v2/analysis.json)、[实际RNG/Adam控制](../../../../experiments/reinforcement-learning/runs/20261007-fpo-newline-v2/paired-rng-check.json)、[采集与新训练/评测状态](../../../../experiments/reinforcement-learning/runs/20261007-fpo-newline-v2/pipeline.json)
- [独立实现审查](../../../../experiments/reinforcement-learning/runs/20261007-fpo-newline-v2/independent-code-review.md)、[独立结果审查](../../../../experiments/reinforcement-learning/runs/20261007-fpo-newline-v2/independent-result-review.md)
- [新旧身份收口检查](../../../../experiments/reinforcement-learning/runs/20261007-fpo-newline-v2/closure-verification.json)、[本轮最终封存清单](../../../../experiments/reinforcement-learning/runs/20261007-fpo-newline-v2/completion-manifest.json)
- 真实新权重：`fpo/trainable.safetensors`及`fpo/weights.json`；优化器/RNG：`fpo/optimizer.pt`；每步loss：`fpo/updates.jsonl`；MC缓存：`fpo/old-cfm.npz`

这些新权重为短试验产物，不是通过扩大/部署门槛的推荐替代模型。生产源码沿用上轮已验证的版本，本轮没有新生产修复；原176+61测试结果归上轮恢复验证，不伪装成本轮新测试执行。
