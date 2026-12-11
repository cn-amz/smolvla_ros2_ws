# 工程诊断与修复

这里保存问题原因、修复方式和验证结论。日志、轨迹及快照保存在 `experiments/`，从[工程验证数据索引](EVIDENCE_INDEX.md)进入。

## 近期问题

- [问题解决索引](../../问题解决索引.md)：输入、超时、物理保护、GPU 及中断问题的简洁入口。
- [训练输入不一致的原因与修复](TRAINING_INPUT_FIX_20261007.md)。
- [GPU 故障排查](reports/20261006-gpu-incident/REPORT.md)。
- [checkpoint 后端一致性验证](reports/20261006-checkpoint-validation-recovery/REPORT.md)。
- [最近的 CPU 封存中断与恢复](reports/20261007-bc-closure-recovery/REPORT.md)。
- [全部工程报告阅读版](reports/README.md)。

## ROS 执行器与性能

1. [执行器修复与验证](EXECUTOR_FIX_20260919.md)。
2. [执行器根因](EXECUTOR_ROOT_CAUSE_20260919.md)。
3. [链路时序分析](FLOW_TIMING_ANALYSIS_20260919.md)。
4. [公开参数与资源争用](PUBLIC_PARAMETERS_AND_CONTENTION_20260919.md)。

## 物理与接触

- [指垫压缩假越界修复](reports/20260927-pad-compression-rootcause/README.md)。
- [重力补偿验证](reports/20260930-gravity-compensation/README.md)。
- [接触保护适配与协议冻结](reports/20261002-contact-guard-adaptation/README.md)。
- [2026-09-23 物理修复](20260923-physics-repair/REPORT.md) · [参数依据](20260923-physics-repair/RESEARCH.md)。
- [接触稳定性](RL_CONTACT_STABILITY_REPORT_20260922.md) · [压缩修复](SOFTBODY_COMPRESSION_FIX_20260918.md) · [翻转排查](SOFTBODY_APPROACH_INVERSION_20260917.md)。
- [抓取速度修复](SOFTBODY_GRASP_VELOCITY_FIX_20260917.md) · [材料验证](SOFTBODY_MATERIAL_VALIDATION.md) · [ROS 接入](SOFTBODY_ROS_INTEGRATION_20260917.md)。

## 运行时诊断

- [2026-09-26 冷启动、存储边界、通信与恢复](20260926-runtime-hardening/REPORT.md)。
- [2026-09-26 链路与子步保护排查](20260926-chain-audit/REPORT.md)。
- [历史风险登记](RISK_REGISTER.md)：与后续具体报告一起阅读。

报告中的“最新”指其撰写时刻；固定条件的数值稳定性不等于真实材料或实机迁移已验证。模型表现见[训练与评测](../reinforcement-learning/README.md)。
