# 离线双软体抓取：安装座速度修复与验证

> 后续更新：默认 ROS 启动已切换为 `ycb_soft` 和持久补丁运行时，整机场景运动、反馈与双相机烟测通过。
> 尚未通过整机策略抓取与 100 Hz 实时验收。以 [ROS 接入报告](SOFTBODY_ROS_INTEGRATION_20260917.md) 为最新状态；下文保留此前实验记录。


2026-09-17 后续排查结果：**离线三软体夹具首次通过全部抬升、保持、释放门槛**。
ROS 仍为刚体场景，`banana_model:=ycb_soft` 仍不可用。没有升级原环境，未操作真机、
重启用户仿真或修改 SmolVLA / RTC。结果不代表 AG95 或策略抓取验收。

## 原因与修复

原夹具把柔性指垫直接放在 mocap 父体下，每步改变父体位置。MuJoCo 把 mocap 视为固定体，
不会从这些位置更新推导出父体的速度；指垫接触的速度因而缺少安装座抬升分量。
[官方 MoCap bodies 文档](https://mujoco.readthedocs.io/en/latest/modeling.html#mocap-bodies)
明确说明这一限制，并建议用动态体通过柔性 weld 跟随 mocap。

实测旧夹具 t≈2.2 s：左右指垫世界坐标向上合力只有约 0.102 N，桌面支撑仍约 1.076 N。
因此，约 1.9 N/侧的闭合法向力不能证明能托住重约 1.177 N 的香蕉。

修复仅用于离线夹具：

1. 每个安装座增加 XYZ 三个平移自由度，背面 pin 仍固定在各自安装座上。
   两个无碰撞 mocap 目标分别通过软 weld 驱动安装座。weld 仅连接目标与安装座，
   香蕉没有新增约束、刚性内核或支撑。
2. weld 使用 `solref=.002 1`、`solimp=.9999 .9999 .001`；较软的初步试验会明显损失闭合跟踪。
   这是跟踪夹具的数值配置，无电机力上限，不是 AG95 驱动标定。固定安装座转角代表平移导轨。
   总质量仍为 0.136 kg，未另加虚构夹指质量。
3. 保持 elliptic，单独比较 `impratio=1/10`；动态座配合 10 才能稳定保持。
   [官方 Preventing slip](https://mujoco.readthedocs.io/en/latest/modeling.html#preventing-slip)
   支持用该参数改善摩擦约束，但不是通用成功保证。
4. 只把 2–3 s 的抬升从线性改成 `3u²−2u³`，端点速度为零；仍抬升 50 mm、保持 2 s。
   闭合仍为每侧 9 mm，材料、网格、质量和摩擦系数 0.8 均未修改。

## 正式保存的单变量链

全部为 MuJoCo 3.13.0、discrete / CG / sparse、1 ms、7000 步；均无 warning、重置或四面体翻转。
第三组相对第一组改变安装座模式，第四组相对第三组只改 impratio，第五组相对第四组只改抬升曲线。
第二组用于重现交接文档中“单改 impratio 不够”的结论。验收阈值完全保留。

| 模式 | impratio | 抬升 | 保持最低离桌 mm | 最大相对滑移 mm | 双侧比例 | 最大其他支撑 N | 最大穿透 mm | 验收 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| mocap | 1 | 线性 | -0.009 | 50.091 | 0 | 1.177 | 0.149 | 失败 |
| mocap | 10 | 线性 | -0.009 | 50.107 | 0 | 1.180 | 0.153 | 失败 |
| 动态座 | 1 | 线性 | -0.339 | 51.660 | 0 | 7.440 | 0.698 | 失败 |
| 动态座 | 10 | 线性 | 29.289 | 3.969 | 1 | 0 | 0.684 | 失败：离桌不足 30 mm |
| 动态座 | 10 | 平滑 | **32.307** | **3.844** | **1** | **0** | **0.627** | **通过，释放正常** |

报告分别为：

- [mocap / 1](../softbody-grasp-velocity-mocap-r1-20260917.json)
- [mocap / 10](../softbody-grasp-velocity-mocap-r10-20260917.json)
- [动态座 / 1](../softbody-grasp-velocity-welded-r1-20260917.json)
- [动态座 / 10 / 线性](../softbody-grasp-velocity-welded-r10-20260917.json)
- [动态座 / 10 / 平滑，最终通过](../softbody-grasp-velocity-welded-r10-smooth-20260917.json)

最终保持阶段采样的平均指垫向上合力 1.1769 N，t≈4.5 s 为 1.177 N；无桌面支撑。
保持期安装座目标跟踪误差最大约 4.69 μm。滑移相对**实际安装座**计算，不是相对目标。
报告每 10 步保存接触点、朝香蕉的法向、世界坐标接触力、切向载荷与求解器切向速度，
另保存第 7000 步释放判定帧。健康检查与验收使用每个物理步，不依赖抽样 trace。
旧 mocap 模式的切向速度仍缺少 mocap 速度，不能把其接近零误解为无滑动。

![离线接触与接触力可视化](../softbody-grasp-contact-20260917.png)

图使用 MuJoCo 离屏 Renderer 的接触点/接触力显示，依次为闭合、抬升、保持、释放。
力显示经过缩放，定量值以 JSON 为准；没有启动或操纵用户的 simulate GUI。

## 代码与复现

- `softbody_grasp_fixture.py`：可选 `mount_mode='welded'`；世界坐标受力和接触诊断。
  构建函数保留旧 `mocap / implicitfast / Newton / impratio=1` 默认值以兼容原调用者。
- `probe_softbody_grasp.py`：CLI 默认使用本次通过的 `welded / discrete / CG / impratio=10 / smooth`；
  新增体积比、安装座跟踪误差，翻转时报告具体单元。
  旧程序化 Namespace 缺失新字段时仍按旧基线执行，实际选择均写入 JSON configuration。
- `test_softbody_mount_motion.py`：安装座约束、速度、受力方向、力平衡和完整抓取回归。

复现通过工况（输出文件需不存在，脚本防止覆盖旧报告）：

```bash
cd /home/kaly-guo/CodeSpcae/smolvla_ros2_ws
/tmp/smolvla-soft-mujoco-0SdOpW/bin/python scripts/probe_softbody_grasp.py \
  --output /tmp/softbody-grasp-recheck.json
```

复现旧失败基线：

```bash
/tmp/smolvla-soft-mujoco-0SdOpW/bin/python scripts/probe_softbody_grasp.py \
  --mount-mode mocap --impratio 1 --lift-profile linear \
  --output /tmp/softbody-grasp-baseline-recheck.json
```

基线退出码应为 2，通过工况为 0。临时 3.13 环境可能被清理；不要改用原 3.6 环境执行 discrete。

本次实际验证：

- 原 MuJoCo 3.6 环境：`pytest` 全部 bridge 测试 **59 passed, 3 skipped**；三项跳过需 3.13。
- 隔离 3.13 环境：新增五项测试 **全部通过**，其中含完整 7000 步抓取与释放。
- `colcon build --packages-select smolvla_mujoco_bridge` 成功。
- 独立代码审查未发现阻断项；按建议补存最后释放帧并验证回归。
- 原环境首次完整 unittest 缺少可见的系统 `lark/pytest`；将已有 `/usr/lib/python3/dist-packages`
  加入该次测试的 PYTHONPATH 后通过，未安装或升级原环境依赖。

测试命令：

```bash
cd /home/kaly-guo/CodeSpcae/smolvla_ros2_ws
PYTHONPATH=src/smolvla_mujoco_bridge \
  /tmp/smolvla-soft-mujoco-0SdOpW/bin/python -m unittest discover \
  -s src/smolvla_mujoco_bridge/test -p test_softbody_mount_motion.py

source /opt/ros/jazzy/setup.bash
PYTHONPATH=src/smolvla_mujoco_bridge:../gello_teleop:$PYTHONPATH:/usr/lib/python3/dist-packages \
  ROS_LOG_DIR=/tmp/smolvla_ros_logs PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  /home/kaly-guo/anaconda3/envs/mujoco_ur5_py312/bin/python -m pytest -q \
  src/smolvla_mujoco_bridge/test
```

## 仍未验证的范围

这次解决的是给定离线轨迹的滑脱，不是实体材料标定或随机姿态鲁棒抓取。
全程最小四面体体积比（香蕉、左垫、右垫）为 0.595、0.709、0.434：虽未翻转，局部变形明显，
不能据此声称小应变弹性模型在这些载荷下已物理准确。应进一步做加载/卸载曲线与材料校准。

离桌与滑移仍有有限裕量，需要后续姿态/速度扰动和真实 AG95 有限驱动力测试。
动态机械臂旋转父体、纹理蒙皮、双相机性能及 ROS 接入均未验证；本次平移导轨不覆盖旋转问题。
