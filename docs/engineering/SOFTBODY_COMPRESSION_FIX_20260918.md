# 2026-09-18：右指垫翻转修复与验证

已落地一版物理修复。真实故障快照的翻转回归、整机接近/闭合/抬升/保持/释放的数值健康检查通过。**尚未完成在线策略抓取成功验收**：开环序列没有把香蕉提离桌面；两次 TRT 联测 bridge 未崩溃，但策略触发 inference_timeout，未跑满 20 s。

## 修复内容

### 安装区域内部接触

原软体版本把 pad 设成 contype=1、conaffinity=1，与既有金属夹爪 contype=2、conaffinity=1 配对，新增了旧刚体安装件之间不会产生的内部碰撞。空载右垫被自己的 inner collision 压缩到约 0.83 体积比；实际故障快照中自己的 finger collision 对右垫累计法向力约 143 N。

现在只过滤每侧 pad 与同侧 `finger_collision`、`inner_collision` 四个已确认重叠配对。香蕉、桌面、对侧金属、左右pad之间的碰撞保持。给pad分配独立bits，原geom contype不变；更新geom affinity后按geom_bodyid重新汇总body contype/conaffinity，保持粗筛和窄相一致。

已验证全部刚体配对矩阵不变，以及实际生成pad–table接触，而非只检查位掩码表达式。此前测试中仅改geom而遗漏body缓存的结果是假通过，已废弃；此报告的固定版数据全部来自修正缓存后的模型。

### 严重压缩的附加恢复压力

正确外部碰撞下，只做安装过滤仍会翻转，因此保留原线弹性材料，并给两块pad添加保守的体积压缩能量。香蕉不加此项。

设每个四面体 `J=V/V0`，`J0=0.5`，`K=E/[3(1-2ν)]=500 kPa`：

- `J >= J0`：附加能量与附加力均为零。
- `0 < J < J0`：`W=K V0[(J-J0)-J0 log(J/J0)]`，压力 `p=K(J0/J-1)`。
- 节点力为 `p ∂V/∂x`；通过原三线性权重传至控制节点，再将每个安装节点的力和力矩施加到实际finger及机械臂祖先。

这是**新增的实验性大压缩本构响应**，不是已经标定的真实橡胶参数。正常小压缩材料路径不变；严重压缩时压力随体积趋零而上升。连续能量有屏障，不意味着1 ms显式施力绝对不会翻转，也不能防止所有保持体积的强剪切。逐子步检测和故障停止仍保留。

没有锁定全部边长、隐藏刚体核、香蕉吸附、改动摩擦或夹爪±2 Nm限幅。附加力每子步叠加，并在求解后恢复原qfrc_applied，保留用户/viewer外力。

## 验证

| 场景 | 结果 |
|---|---|
| 用户真实快照，原物理回放 | 同一原因、时间、qpos、qvel匹配，t=363.489 s右垫翻转 |
| 同一快照与动作，启用本次修复 | 再运行2000子步（2 s），无翻转、无物理警告 |
| HOME起步、用户故障动作目标、闭合、抬升、保持、释放，原模型 | t=5.060 s右垫翻转 |
| 同一序列，仅安装接触过滤 | t=5.252 s右垫翻转 |
| 同一序列，接触过滤＋附加压力 | 13,500子步完成；香蕉/左垫/右垫最小体积比分别0.837/0.450/0.366 |
| 卸载回弹 | 抬升卸载后两垫体积比回到约0.998，保持与释放后稳定 |
| 抓取结果 | 该开环动作未把香蕉提离桌面，不能称为抓取成功 |

数据：
[原快照回放](../softbody-policy-inversion-legacy-replay-20260918.json)、
[同快照修复后](../softbody-policy-inversion-repaired-20260918.json)、
[原序列](../softbody-robot-grasp-legacy-20260918.json)、
[仅过滤](../softbody-robot-grasp-filter-only-20260918.json)、
[修复序列](../softbody-robot-grasp-fixed-20260918.json)。

专项 **18 passed**：包含有限差分能量梯度、内部净力/净力矩、控制节点到机械臂祖先的虚功一致性、实际桌面接触、外力保留、故障回归、纹理随动和原离线夹具7000步抬升/释放。旧3.6环境 **62 passed，14 skipped**；colcon构建通过。最终独立审查未发现新阻断问题。

包含逐子步额外诊断的开环probe，10 ms物理步墙钟p50/p95约9.7/13.9 ms，不等于100 Hz实时验收。

两次隔离ROS domain 83、headless bridge、真实TRT FP32模型联测，bridge均保持存活，无物理翻转退出；策略分别发生一次、两次sensor pause后以inference_timeout退出。第二次没有并行其他仿真测试，仍未通过。日志见
[首次联测](../softbody-policy-validation-20260918/policy.log)、
[串行联测](../softbody-policy-validation-serial-20260918/policy.log)。
没有放宽250 ms图像年龄或300 ms推理保护，没有修改共享推理/RTC。

## 启动与复现

本次是bridge Python代码修复，不需要重建MuJoCo运行时。终端A、B均重新启动，A沿用：

```bash
source /opt/ros/jazzy/setup.bash
cd /home/kaly-guo/CodeSpcae/smolvla_ros2_ws
source install/setup.bash
ros2 launch smolvla_mujoco_bridge mujoco_bridge.launch.py \
  viewer:=true banana_model:=ycb_soft timing_log_period_s:=1.0
```

启动日志应显示 `mount_filter=True compression_response=True`。这是确认新代码加载的依据，不是在线策略成功的证明。

开环验证：

```bash
.venv-mujoco313/bin/python scripts/probe_softbody_robot_grasp.py \
  --output /tmp/softbody-robot-fixed.json
```

对照加 `--no-compression-barrier`；恢复原接触还需加 `--legacy-mount-contacts`，失败退出码2。旧故障快照重放工具默认关闭新增功能，保留历史复现语义；新快照保存两个开关。

## 第二次在线故障与自适应积分（2026-09-18 晚）

用户第二份快照 `softbody-policy-inversion-second-20260918.npz` 已启用上述两项修复，仍在 t=67.008 s 右垫翻转；旧积分精确复现其时间、原因、qpos、qvel。因此前述压缩响应本身不足以稳定固定 1 ms 积分。

逐步诊断显示右垫最小体积比在 0.0244 后一毫秒变成 -0.3707。保持同一材料/接触/状态/动作，仅将步长改为 0.5 ms 或 0.25 ms，都可继续 2 秒。显式压缩力在小体积下刚度发散，MuJoCo 的离散积分未隐式处理这项外加力。

当前默认启用 `adaptive_substeps=True`：每名义 1 ms 步完整保存 MjData；若任一四面体体积下降超过 50%，拒绝试算，回滚后执行两个半步。每个半步重新计算压缩力，最大深度 6（最小 15.625 微秒），耗尽即停止，不跳过物理时间。原外力、模型步长、求解器历史均保留；每个正常策略步仍推进 10 ms。数值 warning、非有限状态、时间重置仍直接报错。最终拒绝状态另存 `rejected_trial`，区别于回滚后的 `failed`；快照记录相应 dt、depth、time、warnings。旧快照回放默认关闭自适应以保留原故障复现。

这属于积分稳定性修复，不构成全工况不翻转或抓取成功保证。实际联调使用隔离 ROS domain、无 GUI、真实 TRT FP32：20 秒测试正常到达 `runtime_timeout`，bridge 存活，无 `sensor_recovery_timeout`，但发生 25 次短暂停顿，性能问题仍需如实保留。

新增回归共 30 项通过（全机器人、压缩材料、离线夹持、bridge 单元），包括本次快照连续 2 秒、细分耗尽停止、第一半步成功而第二半步失败时整体回滚、真实拒绝状态保留。已 `colcon build --packages-select smolvla_mujoco_bridge --symlink-install`。

延长到 90 秒的第一轮联调未完成：约 4 秒后因 `inference_timeout` 结束，bridge 保持运行，4 次短 sensor pause；不能由先前 20 秒完成推断长期稳定。日志位于 `softbody-policy-validation-adaptive-long-20260918/`。

额外诊断（仅测试进程，不修改用户默认启动环境）：设置 `OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=MKL_NUM_THREADS=1` 后一次运行无 sensor pause，但仍约 1 秒后 `inference_timeout`；不能据此认定线程竞争已解决。对应目录 `softbody-policy-validation-adaptive-threads-20260918/`。策略超时阈值和共享 gello_teleop 推理代码未修改。

CPU 分配诊断同样未通过：bridge 分配 4,6，policy/relay 分配 0,2,8,10（加上述线程环境），最终 `invalid_state`，42 次 sensor pause，部分 step 超过 1 秒；bridge 无物理崩溃。未将此设置加入默认 launch。日志 `softbody-policy-validation-adaptive-affinity-20260918/`。各次 `result.json` 已补充明确 `stop_reason`，不能用进程退出码 0 判断成功。

**当前结论：新旧用户故障快照的短时物理续跑已通过，自适应积分默认生效；完整在线抓取与长期实时性仍未解决。** 新快照关闭自适应时仍精确复现原翻转（原因、时间、qpos、qvel 全匹配），用于避免回归测试失真。尚需进一步解决实际推理/仿真调度和极端子步开销；不能用放宽过期门限替代这些工作。

## 安装回归修复（2026-09-18 22:56）

此前 `--symlink-install` 将普通安装切换成 develop/egg-link 安装；已有终端仅含 install 的 site-packages 路径，未获得 develop 的 build 路径，导致入口脚本 `PackageNotFoundError: smolvla-mujoco-bridge`。现已用 `colcon build --packages-select smolvla_mujoco_bridge` 恢复普通安装，install 下同时存在 Python 包与 `smolvla_mujoco_bridge-0.1.0-py3.12.egg-info`。后续修改此包应继续使用普通构建；本次已用仅 install 路径复现失败并验证修复后的 metadata 查找和 bridge 导入，无需修改 Conda 环境。
