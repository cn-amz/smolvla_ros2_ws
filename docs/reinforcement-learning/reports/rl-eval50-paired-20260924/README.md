# 原模型与强化模型：50 次配对评测

> 报告阅读版。日志、模型、轨迹及原始记录见[实验目录](../../../../experiments/rl-eval50-paired-20260924)；[原始正文](../../../../experiments/rl-eval50-paired-20260924/README.md)。

每组 50 回合，共 100 回合。固定修复后的物理场景，以未参与训练的基础模型扩散噪声种子 1001–1050 配对，逐对交替先后顺序。它衡量固定场景下的采样噪声鲁棒性，不代表物体位置变化或真实机器人的成功率。

- original：冻结 SmolVLA，零 PPO 残差。
- reinforced：同一 SmolVLA，加上训练 80,384 步的确定性 PPO 残差；使用对应的 vecnormalize.pkl，冻结统计。
- 两组均开启相同接触保护和模型形变边界，最多 600 个控制步（30 秒）。
- 成功：香蕉底部离桌至少 3 cm、无桌面接触、双侧指垫接触，连续保持 2 秒。
- 常规失败分别统计掉落、超时、模型形变越界。运行时异常单独记录并停止任务，不当作已完成回合，也不静默重试。

查看 `status.json` 的 status、current、results；只有 completed 状态且每组 completed=50 时，才是完整结果。运行中的 success_rate 仅以已完成回合为分母。

`episodes.jsonl` 每回合立即刷盘，记录种子、方法、结果、奖励、仿真时间、耗时、采样速度、动作哈希和保护介入次数。`resources.jsonl` 记录整卡显存、GPU 利用率、温度、功耗和所属进程内存；结束后生成 `resource_summary.json`。`environment/` 保存底层轨迹和工作进程日志。`protocol.json` 保存模型与代码哈希和评测条件。

本评测没有训练或修改模型。旧环境 reset 默认种子仍为 0；新增显式 base_seed 选项仅用于此次测试。
