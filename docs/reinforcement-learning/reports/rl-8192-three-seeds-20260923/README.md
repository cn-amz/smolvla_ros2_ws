# 三种子训练：8192 steps × 3

> 报告阅读版。日志、模型、轨迹及原始记录见[实验目录](../../../../experiments/rl-8192-three-seeds-20260923)；[原始正文](../../../../experiments/rl-8192-three-seeds-20260923/README.md)。

种子42、43、44各自从头训练CPU PPO残差策略；冻结原始GPU基础模型。串行单环境，残差gain=0.2，接触保护开启。物理场景与基础模型噪声种子固定，不是场景泛化实验。每组独立执行原有预检、每512步检查点和结束后两次确定性评估。

batch_status.json记录队列状态；seed-*/updates.jsonl记录loss等指标，resources.jsonl记录显存/内存/利用率，environment保存奖励和物理轨迹。各组结束后导出CSV与PNG。数值失败的组保留现场及已完成检查点，不自动修改参数或重试，随后测试下一个种子。

训练器result.json中的scope为历史固定文字“2048-step”；本实验步数以config.json、actual_timesteps和updates.jsonl为准。所有记录在本机，无W&B上传。三组训练完成与否必须以batch_status.json和各组result.json核实。
