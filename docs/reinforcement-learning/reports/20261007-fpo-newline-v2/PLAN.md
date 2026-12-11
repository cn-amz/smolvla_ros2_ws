# 恢复训练输入后的直接 FPO 短试验

> 报告阅读版。日志、模型、轨迹及原始记录见[实验目录](../../../../experiments/reinforcement-learning/runs/20261007-fpo-newline-v2)；[原始正文](../../../../experiments/reinforcement-learning/runs/20261007-fpo-newline-v2/PLAN.md)。

用户在换行/BC 汇总恢复验证后授权继续训练，并要求详细根因报告。执行沿用已批准的直接微调设计；不改变网络、物理、奖励、FPO 目标或资源预算。

1. 完整复核 20261007-training-input-restoration 封存清单、关联源码和文档；复用其原模型换行评测与 BC100 作为固定配对对照。复用的是已完成证据，不再训练 BC，也不覆盖封存文件。
2. 原 checkpoint、明确 training-newline-v1、IID 每次决策噪声，重新采集训练种子 301–316。旧无换行 rollout/CFM 缓存不可复用。
3. 从同一原 checkpoint 起点执行 seed42、100 次 FPO+BC optimizer updates；microbatch1/累积4、FP32、冻结 VLM、lr1e-6、K1、clip.2、lambda_BC1、全50×32在线代理，示范 BC 有效时间步加权。与封存 BC100 的 400 次示范抽样逐项核对。
4. 新 RL overlay 用同换行协议评测 101–108，核对模型、场景/物理保护、采样和初始输入身份；报告配对得失、全部五类结局、梯度/ratio、CFM 探针、时间和实际资源。
5. 更新本轮新建的 docs/engineering/TRAINING_INPUT_FIX_20261007.md，在旧超时审计目录只新增 dated 入口文件（不回写任何旧文件/manifest/封存文档）。独立结果复核，封存本次新目录和新报告；保持旧证据/模型不变。

每个 GPU 阶段串行，由既有 checkpoint_resources.py 监控；allocator5120MiB、外部采样6144MiB、RAM4GiB/磁盘12GiB预留，worker退出后观察60秒。无 GPU reset/驱动修改/实机动作；J 三项.5、3cm/2s成功及30s回合不变。2001–2050未使用，场景不随机。8个开发噪声种子不能证明实机泛化。

Ruling: 新语言条件下重新采样，采用原100-update短预算并复用封存 BC 控制——这是上轮交接提出且用户本轮批准的下一步；没有理由把输入修复的7/8视为RL收益并直接扩大训练。
Ruling: 没有 Git 仓库，以新目录、源快照和全量 hash 身份进行隔离。生产源码沿用上轮已测试封存版本；一次性编排/分析脚本只位于新证据目录。

执行记录：2026-10-07 14:09:41+08三阶段及自动分析完成。collect16/572决策；真实FPO100；RL eval8。原/BC/FPO为7/7/6个成功，RL gained1/lost2、材料边界增加1，两个扩展gate均false，没有额外训练。具体依据为pipeline.json、各result.json、analysis.json。详细新报告已补齐，收口/独立复核后封存新目录与关联新文档；不会改旧证据。
