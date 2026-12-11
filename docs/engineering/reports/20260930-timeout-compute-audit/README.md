# 超时（timeout）与算力/线程关系排查 2026-09-30

> 报告阅读版。日志、模型、轨迹及原始记录见[实验目录](../../../../experiments/reinforcement-learning/runs/20260930-timeout-compute-audit)；[原始正文](../../../../experiments/reinforcement-learning/runs/20260930-timeout-compute-audit/README.md)。

问题：trilinear 协议下验证 26/40 次以 timeout 结束，是否与计算速度、线程调度（参照 `docs/engineering/EXECUTOR_FIX_20260919.md`）有关。

## 1. 结论：RL/评测链路中的 timeout 与算力、线程无关（实测）

- RL 环境是同步的：PPO 每步请求 → worker 推理（`inference_delay=0`，时间戳按 `k*50ms` 仿真时钟构造）→ 物理子进程推进 5×10 ms。无 ROS executor、无墙钟新鲜度门限。timeout 定义为 600 步 = 30 s **仿真时间**，不是墙钟超时。
- 单变量对照（`run_constrained.sh`）：同一代码、种子 107/108 × zero/fixed_grip，整个进程树绑定 2 核，另放 2 个忙循环进程抢同两核，BLAS/OMP 线程 = 1。
  - 每次 transition 墙钟 P50：111–127 ms → 199–223 ms（慢约 80%）。
  - 4/4 结局、步数、峰值高度、指垫-桌面力完全相同；3 条保留的逐 tick 物理轨迹 applied_ctrl / state / banana_center 最大差 **0**（逐位相同）。
  - summary 中 min_active_J 有 1e-15 级差：闭环原跑用的是向量化前代码（求和顺序不同的诊断量），不影响物理。
- EXECUTOR_FIX 文档描述的是 ROS 实时链路（bridge + policy client，250 ms 图像新鲜度、inference_timeout）。那里的“超时”是传感器/推理故障，与本评测的任务结局 timeout 不是同一件事。

## 2. timeout 的实际机理（实测，trilinear 闭环保留的 9 条轨迹，5 条 timeout）

| 集 | 双侧夹持 | 夹持期间指垫升高 | 最高离桌 | 丢失时刻 | 夹持初/中位/丢前 0.5 s 指令-实际开度差 | 丢前 0.5 s 较小侧力 |
|---|---|---|---|---|---|---|
| ep31 (107 fixed_grip) | 9.63 s | 2.1 cm | 0.00 cm | 15.63 s | .307 / .090 / −.002 | 1.7 N |
| ep32 (107 PPO42) | 9.13 s | 2.3 cm | 0.41 cm | 14.21 s | .302 / .105 / −.005 | 4.7 N |
| ep33 (107 PPO43) | 8.69 s | 2.3 cm | 0.01 cm | 14.91 s | .261 / .110 / −.002 | 2.3 N |
| ep34 (107 PPO44) | 9.07 s | 2.5 cm | 0.02 cm | 14.24 s | .275 / .124 / .006 | 8.7 N |
| ep35 (108 PPO44) | 9.27 s | 3.1 cm | 0.00 cm | 15.81 s | .166 / .057 / .003 | 2.9 N |
| 成功 ep36/38/39 | 8.8–9.2 s | 14–15 cm | 8.5–10.8 cm | 无 | .22–.25 / .03–.05 / .03–.05 | 12–19 N |

事实：夹持都形成了（每侧约 17 N），但基座策略在这些种子里抬升很慢（6 s 只抬 2–3 cm，香蕉底部几乎没离桌）；同时夹爪指令逐渐回落到实测开度，裕量归零、力降到几 N，香蕉从指间滑出；之后只有 1–3 N 的弱重夹，直到 30 s。

## 3. 开环单变量反事实（`scripts/timeout_grip_counterfactual.py`，无 GPU；记录动作重放，逐位保真）

| 变量 | ep31 | ep33 | ep39（原成功） |
|---|---|---|---|
| recorded | timeout，15.63 s 丢 | timeout，14.91 s 丢 | success 22.84 s |
| 夹爪 +0.02 常量 | 仍丢，15.75 s | 仍丢，17.80 s | success |
| 夹爪 +0.043 常量 | 仍丢，15.86 s | 仍丢，17.85 s | success |
| 夹爪 ≥ 实测+0.02 | 不丢，最高 1.6 cm，timeout | 不丢，最高 1.3 cm，timeout | success |
| 夹爪 ≥ 实测+0.043 | 不丢，最高 2.4 cm，timeout | 不丢，最高 1.4 cm，timeout | success |
| 重力下垂前馈 sagcomp | 仍丢 15.45 s | 仍丢 14.75 s | 未成功（7.9 cm 后未满 2 s） |

另测 ep32/34/35 sagcomp：前两者仍丢；ep35 出现真实 det F=0.5 越界（model_limit）。

- 事实：只维持夹紧不能把这些回合变成成功，最高 2.4 cm < 3 cm。缺的是抬升。
- 事实：手臂稳态低于指令 8–16 mm（wrist_3 位置），关节误差与 `qfrc_bias/kp` 一致（shoulder_lift 预测 −.0145，实测 −.0147 rad）。模型没有重力补偿（kp=2000，gravcomp=0），真实 UR5e 控制器不会这样下垂。
- 推断/边界：开环反事实中策略不能对变化做出反应，sagcomp 开环变差不能否定闭环效果；需要 GPU 闭环、作为新协议验证。

## 4. 对下一步的含义

- 不需要在 RL 评测里调线程或算力；那只影响吞吐（trilinear 8×5 用了 2950 s）。
- 超时是“基座抬升慢 + 夹爪指令回落导致滑脱”的组合；残差夹爪能力（±0.02）足以做到“指令 ≥ 实测+0.02”式保持，但保持本身不够，抬升需要残差的手臂分量（±0.004 rad/步）或基座本身。
- 手臂重力下垂是可疑的仿真-实机差异，建议作为独立新协议（控制器重力前馈）做闭环对照，不直接并入现有协议。

## 文件

- `run_constrained.sh`、`constrained-r2/`（第一次启动 `constrained/` 被会话中断，未完成，保留未删）、`logs/`
- `counterfactual/ep{31,33,39}.json`（夹爪变量）、`counterfactual/ep{31..35,39}-sagcomp.json`
