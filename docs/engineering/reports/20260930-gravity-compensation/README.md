# 重力补偿协议验证（2026-09-30）

> 报告阅读版。日志、模型、轨迹及原始记录见[实验目录](../../../../experiments/reinforcement-learning/runs/20260930-gravity-compensation)；[原始正文](../../../../experiments/reinforcement-learning/runs/20260930-gravity-compensation/README.md)。

状态：重力补偿协议及 101–108 的 16 回合闭环验证完成；超时仍多，已进入独立的动作范围协议验证，尚未训练。

## 协议

新增 `gravity_compensation`：`none`（默认，原物理路径）或 `arm_bias`。新协议在每个物理子步 `mj_step1` 更新当前偏置后，仅对六个手臂关节施加 `qfrc_bias`，再 `mj_step2`。外部 `qfrc_applied` 在 finally 中恢复；自适应拒绝后重算。RK4 被显式拒绝，当前 implicitfast 已验证支持分步积分。

这是理想化偏置力矩前馈，包括重力、科里奥利和离心项；不是 UR 内部控制器的精确复现。末端夹爪质量通过动力学树计入手臂偏置，但不补偿夹爪关节、柔体指垫或香蕉的自由度。前馈绕过位置执行器的力限幅，未建模电机总力矩饱和，属于协议局限。

选择依据：UR 官方说明真实控制器使用重力向量进行运动/力矩补偿；相比仅对手臂连杆施加 body_gravcomp，六轴前馈能包含当前模型的工具负载，且不会直接施力到软体。资料：

- [UR controller documentation](https://docs.universal-robots.com/Universal_Robots_ROS_Documentation/doc/ur_robot_driver/ur_controllers/doc/index.html)
- [MuJoCo bias force definition](https://github.com/google-deepmind/mujoco/blob/main/doc/computation/index.rst)

J 阈值、保护、成功判据、动作界限、奖励均保持原协议设置。未操作真实机器人，未使用 2001–2050。

## 证据与验证

- `before/` 和 `before-sha256.json`：修改前源码副本与哈希；工作空间无 Git。
- `tests/physics-red.log`、`tests/protocol-red.log`：新增测试在修改前失败。
- `tests/physics-green.log`：新增物理测试通过（静态下垂、作用域、外力恢复、reset）。
- `tests/softbody-suite.log`：55 项通过；`tests/boundaries.log`：9 项通过。
- `tests/rl-suite.log`：79 项通过。
- `tests/static-sag.json`：HOME 姿态最大手臂关节误差约 0.01170 → 0.00002338 rad。
- `verify_physics.py`：默认 tetra/trilinear 修改前后 reset+120步完整状态比较；seed1004 两协议边界检查；旧正常成功参考回放。
- `tests/physics-compatibility-first-failure.log` 保留初次过严的 J 逐位比较失败；早期 J 差异在约 1e-15，关节状态一致。修订脚本额外比较修改前/后的完整积分状态和 J，要求完全相等；与历史记录 J 比较使用 1e-12 容差，不改变任何物理保护阈值。
- `generate_reference.py`：seed 0 两次零残差 GPU 闭环，contact_guard=False，与训练预检设置相同；要求 state/banana_center/applied_ctrl/J 的重复差为零。
- `historical-control.json`：旧 trilinear 对照（101–108），来自 20260927 证据，未改动源文件。

同种子的跨方法、跨协议运行及重复测量均为配对，固定场景仅改变基座采样噪声，不是独立场景。

## 闭环结果

以下均为 101–108、FP32、trilinear、同一 contact_guard、同一残差增益 .2；历史与当前同种子配对。

| 协议/方法 | success | drop | timeout | model_limit | 数值异常 | 回合墙钟合计 |
|---|---:|---:|---:|---:|---:|---:|
| none / zero（历史） | 3 | 1 | 4 | 0 | 0 | 588.3 s |
| arm_bias / zero | 3 | 0 | 5 | 0 | 0 | 280.8 s |
| none / fixed_grip（历史） | 2 | 0 | 6 | 0 | 0 | 598.3 s |
| arm_bias / fixed_grip | 5 | 0 | 3 | 0 | 0 | 255.4 s |

墙钟受机器运行状态影响，历史/当前数值不代表算法速度提升。当前16回合总rollout为536.3秒，另外有worker启动等开销。

每回合最大单侧指垫压桌面力的中位数（新旧均50ms采样）：zero **25.54→0.68 N**，fixed_grip **25.86→4.32 N**。10ms完整轨迹分析另见 `comparison.json`，避免混用采样粒度。zero成功数未增加；原seed101/108成功被替换为新seed102/104成功，不能只挑获益种子。重力补偿消除了静态下垂并大幅降低压桌面偏差，但未解决整个任务。

新seed0参考（contact_guard关闭，与训练预检一致）两次均在8.934s仿真时间正常model_limit终止；未出现数值异常，不计入101–108场景。两次state/banana_center/applied_ctrl/J差为0，CPU回放894tick的J差也为0。终止时左垫det F=.499943、左垫-香蕉法向力31.12N、右垫无接触、指垫压桌面力0N。这是单侧挤压触及工作域，不是旧扁片四面体假象。**参考一致性通过不等于抓取成功或物理问题已解决。**

旧成功参考2235tick，修改前后完整积分状态及J逐位一致，任务仍成功；对历史J最大差1.14e-14。旧seed1004在none/arm_bias两分支均0.375ms后正常pad_compression终止。

## 后续门槛

16回合仍有8次超时，未启动3×8192、32k或80k。下一阶段在独立目录 `../20260930-arm-residual-range/` 验证手臂残差范围，默认协议仍关闭重力补偿且保留原动作范围。奖励及成功判据尚未修改。`train_three_seeds.py` 只是未执行的串行入口，不能把它或配置文件当作训练结果。
