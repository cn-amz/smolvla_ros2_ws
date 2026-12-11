# 2026-09-17：软体场景接入实际 ROS bridge

> 2026-09-18 更新：已加入安装接触过滤与指垫大压缩恢复压力，真实翻转快照及13,500子步整机序列回归通过；在线TRT仍出现推理超时，抓取成功率尚未验收。以 [本次修复报告](SOFTBODY_COMPRESSION_FIX_20260918.md) 为准，下方保留历史排查记录。


> 最新排查：接近抓取时右指垫强压缩翻转已复现，物理问题尚未解决；当前软体默认模式仍是实验状态。已优化重复求解并加入失败快照，见 [翻转排查报告](SOFTBODY_APPROACH_INVERSION_20260917.md)。


默认启动入口已从刚体 capsule 切换到 `ycb_soft`。此前离线夹具成功，并不会改变已运行的 ROS 场景，这是用户仍在旧环境看到滑动的原因之一。此次完成环境切换；不将它表述为已经解决整机策略抓取滑落。

## 启动

停止旧终端 A、B 后执行终端 A：

```bash
source /opt/ros/jazzy/setup.bash
cd /home/kaly-guo/CodeSpcae/smolvla_ros2_ws
source install/setup.bash
ros2 launch smolvla_mujoco_bridge mujoco_bridge.launch.py \
  viewer:=true banana_model:=ycb_soft image_transport:=jpeg timing_log_period_s:=1.0
```

应看到 `scene=ycb_soft nflex=3 mujoco=3.13.0 python=.../.venv-mujoco313/bin/python`。
launch 显式指定解释器，不再依赖 `CONDA_PREFIX`。原 Conda MuJoCo 3.6 环境保持不变。
旧命令显式传 `banana_model:=ycb` 仍是刚体，不能用它验证本次修复。
终端 B 的权重、推理和 RTC 配置没有修改；重新启动以清空旧动作队列。此次只运行了隔离烟测，结束后已停止测试进程，没有代替用户启动策略或操作真机。

刚体对照应同时传 `banana_model:=ycb` 或 `capsule`，以及
`bridge_python:=/home/kaly-guo/anaconda3/envs/mujoco_ur5_py312/bin/python`。

## 实际修改

- `softbody_scene_model.py`：将 AG95 与腕部相机挂接关系编译进真实运动学树，替换刚体香蕉和两块指垫为体积插值 flex；香蕉质量 0.12 kg、每块指垫 0.008 kg，摩擦仍为 0.8。保留原 ±2 Nm 仿真执行器限制。
- 指垫自由控制节点位于 world，后侧控制节点绑定实际带关节的 finger；运动速度及受力由动力学求解。没有香蕉附着约束，没有在正常 step 中重写软体位置。
- `softbody_environment.py`：独立于刚体 fruit freejoint/reward 路径；每次推进 10 × 1 ms，逐子步检查警告、非有限值和体单元翻转，失败停止。reset 才初始化自由控制节点；状态仍为 6 关节 + 实际夹爪闭合度。
- 纹理 skin 与香蕉碰撞面共用相同插值权重，变形后重合回归通过。双相机仍输出 RGB 640×480。
- launch、节点默认参数与配置均选择 `ycb_soft`，日志打印模式、软体数、版本和解释器。

## 必需的 MuJoCo 运行时修复

官方 3.13 的插值旋转提取在精确 180° 刚体旋转时，从单位四元数起迭代会停在错误驻点。机器人 HOME 恰好触发该情形：未变形指垫出现约 1321 N 弹性广义力，随后发生翻转。

本地补丁以归一化变形梯度列构造初始四元数，随后仍调用原旋转迭代。没有更改材料刚度或摩擦来掩盖该问题。无应变多姿态测试以及“受压/剪切后绕不同轴旋转 180°，弹性力随之旋转”的测试均通过。

另外，自由节点若嵌套在动态 finger 下会触发原生 passive-force 快路径的祖先受力遗漏；绑定到无关节 pad frame 的 rear nodes 又会在隐式算子中被误认为固定。当前采用 world 自由节点 + joint-bearing finger rear pins 避开两条路径，并使用 discrete / CG。

源版本 `123347c0eeab7e13c8da0828ab593bbd95bcf335`，补丁为
[`mujoco-3.13-flex-rotation-seed.patch`](../../scripts/patches/mujoco-3.13-flex-rotation-seed.patch)。
必须同时重编 native library 与 Python bindings，避免官方 wheel 的 libc++ 和本地 libstdc++ ABI 混用。
[版本及哈希](../softbody-runtime-20260917.json)。重建：

```bash
bash scripts/setup_softbody_runtime.sh
```

## 验证结果与边界

- 原 3.6 环境回归：**60 passed，8 skipped**（新版本专属测试在旧版本跳过）。
- 补丁 3.13：完整机器人 5 项测试通过；离线夹具 5 项测试通过，其中 7000 个物理子步的抬升/保持/释放仍通过。
- `colcon build --packages-select smolvla_mujoco_bridge` 通过；独立代码审查未发现阻断问题。
- 实际默认 launch 在独立 `smolvla_soft_validation` 命名空间启动。收到有限的六关节状态、实际夹爪开合反馈、两路可解码的 480×640×3 JPEG；[烟测数据](../softbody-ros-smoke-20260917.json)。
- [手外视图](../softbody-ros-external-20260917.png)、[腕部视图](../softbody-ros-wrist-20260917.png) 已检查；外观仍是粗三角网格，不等同完整高精度扫描。HOME 时腕部画面仅看到香蕉边缘。
- 独立静置测时：10 ms 仿真步墙钟 p50/p95 约 **13.5/15.4 ms**；双相机渲染约 **1.74/2.09 ms**。实际 ROS、图像订阅与夹爪运动同时运行更慢；[渲染测时](../softbody-ros-render-20260917.json)。

**没有通过整机策略抓取成功率、完整接触抬升、viewer + 策略同开时 100 Hz 实时验收。** 本轮 ROS 烟测约 27 Hz 状态 / 11 Hz 双相机，不能视为实时跟随；原策略按墙钟下发时可能越过仿真来不及执行的目标。未修改推理调度来掩盖这个限制。下一步应优先测完整夹持受力及物理性能，再评价策略滑落是否改善。

复现 ROS 烟测（会自行启动并结束独立测试 bridge）：

```bash
source /opt/ros/jazzy/setup.bash
source install/setup.bash
MUJOCO_GL=egl PYTHONPATH=$PYTHONPATH:/usr/lib/python3/dist-packages \
  .venv-mujoco313/bin/python scripts/validate_softbody_ros.py
```
