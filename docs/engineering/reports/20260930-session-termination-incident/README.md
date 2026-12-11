# 桌面会话终止事故（2026-09-30 22:13:37）

> 报告阅读版。日志、模型、轨迹及原始记录见[实验目录](../../../../experiments/reinforcement-learning/runs/20260930-session-termination-incident)；[原始正文](../../../../experiments/reinforcement-learning/runs/20260930-session-termination-incident/README.md)。

## 结论与责任

本次桌面退出由本轮助手安排的独立审查脚本隔离错误触发。不是已证实的断电、整机重启、显存溢出或软体数值异常。助手对此负责，不能把问题归因于用户机器或 GPU 性能。

系统 uptime/last 显示当前内核自9月27日持续运行；9月30日22:13:37桌面进程终止，22:14重新登录。内核审计记录 Python PID695204 在该时刻向多个桌面应用发送 SIGTERM。原始日志保存在 kernel.log、session.log、boot-history.log。

## 根因链路

阶段2 `tests/independent-review-cpu-audit.py` 模拟 Popen 返回 `MagicMock`，未设置整数pid，也未隔离 `env.cleanup_process_group`。`instance.close()`进入真实清理函数；`MagicMock.pid.__index__()`返回1。旧清理函数只拒绝本进程组，没有校验类型和特殊ID，遂调用 `os.killpg(1,SIGTERM)`。

Linux libc 的 killpg(pgrp,sig) 调用 kill(-pgrp,sig)；目标-1会给有权限的进程广播信号。[killpg官方手册](https://man7.org/linux/man-pages/man3/killpg.3.html)、[kill官方手册](https://man7.org/linux/man-pages/man2/kill.2.html)。

安全复现完全拦截 os.killpg/os.kill，没有发出真实信号：捕获到 MagicMock→1、signal15、Linux目标-1，见 safe-reproduction.json。独立审查代理确认曾执行该脚本，工具返回 `code-mode host exited with status signal: 15 (SIGTERM)`；其工具记录不含PID，因此PID695204到具体脚本的绑定依赖时间、代码路径与系统日志的联合证据，而非完整execve审计。

## 修复和验证

- `rl/banana_residual/ipc.py` 在任何信号调用前要求 `type(pid) is int` 且 `pid>1`，同时保留拒绝本进程组的检查。
- 审查脚本显式使用虚拟整数PID，同时mock cleanup_process_group和os.killpg。验证时外层另拦截os.kill/os.killpg。
- 新增 `rl/tests/test_cleanup_pid_safety.py`。所有危险ID测试都拦截信号调用。修复前8个子案例失败，修复后2个测试通过；红绿日志保留。
- 修复后的审查脚本在信号调用被拦截条件下运行通过；默认动作500次随机对照逐位一致、夹爪动作逐位一致、协议握手4种情形均验证。
- RL全套83项通过（5.91秒），见 rl-suite.log。

## 实验恢复点

重力补偿阶段16回合结果完整保存：zero 3成功/0掉落/5超时/0model_limit/0数值异常；fixed_grip 5/0/3/0/0。

动作范围阶段：arm1的seed0零残差参考比较已完成且三字段差为0；seed101在第182个RL transition（9.1s仿真时间）中断，没有完整结局。此回合不得计为timeout、model_limit或physics_error。arm20尚未开始。原目录保留，重新运行必须使用新目录，从回合reset开始，不拼接中途轨迹。

尚未启动PPO训练或奖励修改，封存种子未用。不能把此前81项测试通过当作审查脚本的安全性证明。
