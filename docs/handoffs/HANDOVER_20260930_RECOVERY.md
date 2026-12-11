# 续接：重力补偿与动作范围已验证，桌面退出事故已修复

本文件补充 HANDOVER_20260930.md，不覆盖原始交接和证据。原第3节硬约束继续适用。

## 已完成

1. 重力协议 `gravity_compensation='none'|'arm_bias'`，默认none。arm_bias在当前子步通过六轴qfrc_bias前馈补偿；不补偿夹爪或软体DOF。TDD、55项软体+9项边界+新增3项物理、seed1004、旧成功参考和reset回放均已验证。新seed0参考已保存，训练预检按volume/gravity协议选择。
2. trilinear/arm_bias GPU零残差与固定夹爪101–108：zero 3/0/5/0/0，fixed_grip 5/0/3/0/0（success/drop/timeout/model_limit/数值异常）。静态关节下垂显著减小，指垫压桌面力下降，但超时仍多。
3. 新动作范围参数 `arm_residual_multiplier`，默认1，候选20在gain=.2下手臂±.08rad，夹爪保持±.02。它也放大每tick slew；不能只归因于幅度。原74维观测保留，上一残差按原SCALE表示。
4. arm1/arm20的“固定夹爪→夹持后固定抬升偏移”配对诊断各8回合：均4/0/4/0/0。arm20已证明额外抬升能力，但未提高成功数；低于无辅助固定夹爪5/8，不采用为默认协议。

## 桌面退出事故

22:13:37审查脚本mock子进程却漏mock进程清理，MagicMock.pid隐式转为1，真实killpg(1,SIGTERM)广播结束了桌面会话。系统没有重启。主代理承担责任。

已修复：清理函数在任何信号前拒绝非严格整数、pid<=1及本进程组；审查脚本同时隔离cleanup和signal。安全拦截复现与红绿回归已留存，修复后RL全套83通过。严禁运行事故目录before/中的旧审查脚本，它只供取证。

原动作实验停在arm1 seed101 transition182，不计作任务失败。已使用新目录closed-loop-recovery-2219完整重跑16回合；GPU任务现已全部结束。

## 下一步

动作候选的性能门槛未通过，未修改奖励、未运行任何新PPO训练；不要直接跑现有arm20训练配置或扩大到32k/80k。

先处理接近/双侧夹持形成及控制时机：101/108未触发辅助；106到29.15s才触发，虽离桌4.53cm但只合格保持0.21s；107更大偏移反而更差。验证幅度与slew解耦或其他动作设计，再按原顺序考虑势函数奖励和3×8192。所有新方案用新目录、先回归再闭环，2001–2050继续封存。

## 入口

- [重力协议报告](evidence/20260930-gravity-compensation/README.md)
- [动作范围报告](evidence/20260930-arm-residual-range/README.md)
- [桌面事故报告](evidence/20260930-session-termination-incident/README.md)

两个实验均保存逐回合结局、全部恢复运行物理轨迹、代码快照/哈希、基座模型哈希和MuJoCo库哈希。原始配置和训练入口的存在不代表已经训练。
