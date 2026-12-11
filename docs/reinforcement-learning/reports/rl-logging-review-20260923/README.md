# 本地训练指标复核（2026-09-23）

> 报告阅读版。日志、模型、轨迹及原始记录见[实验目录](../../../../experiments/rl-logging-review-20260923)；[原始正文](../../../../experiments/rl-logging-review-20260923/README.md)。

来源：`../rl-contact-stability-20260922/ppo-2048-combined/updates.jsonl`。

现有训练已经每512个transition保存一次更新指标到JSONL，但尚未接入W&B或TensorBoard，也没有训练期间自动刷新的loss曲线。本目录将已有4条记录导出为CSV和PNG；这不是一次新训练。

总loss是SB3记录的最后一个已计算minibatch的loss，不是整个训练批次平均值。其余指标遵循SB3自己的聚合口径，不能把图统一解释为逐epoch均值。只有4个点，不能判断收敛；PPO目标可正可负，loss下降也不等于抓取成功率提高。

后续应同时记录任务回报/成功/掉落、KL与clip fraction、value explained variance、接触干预/最小体积比/物理异常、采样速度、显存及内存。已有资源、物理和奖励原始日志可继续保留在本地。
