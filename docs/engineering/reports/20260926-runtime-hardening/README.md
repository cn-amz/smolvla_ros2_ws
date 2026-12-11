# 运行时工程加固验证证据

> 报告阅读版。日志、模型、轨迹及原始记录见[实验目录](../../../../experiments/engineering/runs/20260926-runtime-hardening)；[原始正文](../../../../experiments/engineering/runs/20260926-runtime-hardening/README.md)。

正文见 [修复报告](../../20260926-runtime-hardening/REPORT.md)。

- [最终核对](../../../../experiments/engineering/runs/20260926-runtime-hardening/verification.json)
- [真实故障注入过程](../../../../experiments/engineering/runs/20260926-runtime-hardening/fault-events.json)：主动终止 worker、终止评测主进程、检查后代退出、恢复未提交案例。
- [真实评测恢复结果](../../../../experiments/engineering/runs/20260926-runtime-hardening/real-recovery/status.json)：故意注入一项基础设施错误，不能当作模型成功率实验。
- [案例持久化结果](../../../../experiments/engineering/runs/20260926-runtime-hardening/real-recovery/cases)
- [运行时测试](../../../../experiments/engineering/runs/20260926-runtime-hardening/rl-tests.log)；[真实物理 IPC](../../../../experiments/engineering/runs/20260926-runtime-hardening/physics-ipc.log)；[此前子步修复回归](../../../../experiments/engineering/runs/20260926-runtime-hardening/substep-regression.log)
- [存储及监控测试说明](../../../../experiments/engineering/runs/20260926-runtime-hardening/storage/verification.md)；[通信故障测试](../../../../experiments/engineering/runs/20260926-runtime-hardening/ipc)
- [恢复逻辑旧失败](../../../../experiments/engineering/runs/20260926-runtime-hardening/recovery-red.log) 与 [首次通过](../../../../experiments/engineering/runs/20260926-runtime-hardening/recovery-green.log)

目录中的 fault_injection.py 只对本目录显式启动并校验身份的评测进程注入故障，切勿把里面的 PID 当成当前有效 PID 手动执行。
