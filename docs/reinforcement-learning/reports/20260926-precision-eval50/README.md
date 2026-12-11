# FP32 / FP16 / 80k PPO 成功率评测

> 报告阅读版。日志、模型、轨迹及原始记录见[实验目录](../../../../experiments/reinforcement-learning/runs/20260926-precision-eval50)；[原始正文](../../../../experiments/reinforcement-learning/runs/20260926-precision-eval50/README.md)。

每组 50 次，共同种子 1001–1050；固定场景，仅模型采样噪声种子变化。强化组使用 FP32 基座和修复后的 80,384 步 PPO 检查点。

成功判据：香蕉底部离桌 ≥3cm、双侧夹爪接触且不接触桌面，连续保持 2 秒。共同接触保护与模型有效性阈值开启；每回合最多 600 步。

FP16 参考一致性自检失败（最大误差约 0.367，阈值 0.02）；此组为明确启用参考漂移的仿真诊断组，保留有限数检查与全部物理保护，不代表数值等价部署。

FP16 表示 TensorRT 启用 FP16，可能混合使用高精度算子。FP32 表示禁用 TensorRT FP16，未另行禁用 TF32。

| 组别 | 状态 | 已记录/计划 | 成功 | 有效回合成功率 | 运行异常 |
|---|---|---:|---:|---:|---:|
| original_fp16 | completed_with_errors | 50/50 | 0 | 0.0% | 1 |
| original_fp32 | completed_with_errors | 50/50 | 7 | 14.3% | 1 |
| reinforced_fp32 | completed_with_errors | 50/50 | 7 | 14.0% | 0 |

运行中的成功率只是中间值。model_limit、drop、timeout 计为任务失败；physics_error、infrastructure_error 单列，不混入有效回合分母。存在运行异常时不能把有效回合成功率当作完整 50 次成功率。

- [实时总状态](../../../../experiments/reinforcement-learning/runs/20260926-precision-eval50/batch-status.json)
- [FP32 原模型与强化模型](../../../../experiments/reinforcement-learning/runs/20260926-precision-eval50/fp32-paired/status.json)
- [FP16 原模型](../../../../experiments/reinforcement-learning/runs/20260926-precision-eval50/fp16-original/status.json)
- 各组目录内保存 protocol.json、episodes.jsonl、cases/、session-*/ 资源和 worker 日志。
- [入口回归测试](../../../../experiments/reinforcement-learning/runs/20260926-precision-eval50/tests.log)
- [FP16 引擎构建与自检](../../../../experiments/reinforcement-learning/runs/20260926-precision-eval50/fp16-preflight-cuda.log)
