# 修复后80,000步，种子42

> 报告阅读版。日志、模型、轨迹及原始记录见[实验目录](../../../../experiments/rl-80000-seed42-repaired-20260923)；[原始正文](../../../../experiments/rl-80000-seed42-repaired-20260923/README.md)。

使用2026-09-23物理验证和2048步PPO验证通过的源码（启动前核对所有learner manifest源文件哈希）。从头训练，不续训旧环境检查点；requested=80000，512步完整rollout下预计实际80384步。保持残差gain=0.2和接触保护，冻结基础模型。

新增香蕉抗压响应、模型范围越界终止及-5惩罚已启用；真实数值异常仍退出并保留快照，不自动忽略。新旧奖励/终止定义不同，不能把结果直接比较为学习改善。

batch_status.json是进程状态，seed-42.log是控制台日志。seed-42/updates.jsonl每512步记录loss并保存模型与归一化参数；environment/transitions.jsonl明确记录model_limit、成功、掉落、超时和实际物理tick数；resources.jsonl记录显存与内存。结束后自动导出loss曲线和CSV。模型范围越界应单独统计，不能算作正常任务成功。

预计约2.5小时，最终完成状态以result.json和batch_status.json为准。后台进程不依赖对话保持打开，但本机休眠或关机会影响训练。本次没有启用自动重启。
