# 交接：香蕉／指垫柔顺抓取与滑脱排查

> 2026-09-18 更新：已加入安装接触过滤与指垫大压缩恢复压力，真实翻转快照及13,500子步整机序列回归通过；在线TRT仍出现推理超时，抓取成功率尚未验收。以 [本次修复报告](../engineering/SOFTBODY_COMPRESSION_FIX_20260918.md) 为准，下方保留历史排查记录。


> 最新排查：接近抓取时右指垫强压缩翻转已复现，物理问题尚未解决；当前软体默认模式仍是实验状态。已优化重复求解并加入失败快照，见 [翻转排查报告](../engineering/SOFTBODY_APPROACH_INVERSION_20260917.md)。


> 后续更新：默认 ROS 启动已切换为 `ycb_soft` 和持久补丁运行时，整机场景运动、反馈与双相机烟测通过。
> 尚未通过整机策略抓取与 100 Hz 实时验收。以 [ROS 接入报告](../engineering/SOFTBODY_ROS_INTEGRATION_20260917.md) 为最新状态；下文保留此前实验记录。


> 后续更新（同日）：已修复离线夹具安装座速度缺失，配合摩擦约束与平滑抬升，
> 完成 7000 步并通过全部抓取门槛。最新结果见
> [速度修复与验证](../engineering/SOFTBODY_GRASP_VELOCITY_FIX_20260917.md)。
> 下文保留接手时的失败基线与历史；ROS 仍未接入双软体。

更新时间：2026-09-17。此文是新窗口接手入口，不是抓取成功报告。

## 1. 当前任务与边界

用户希望香蕉和夹爪指垫都具有真实柔顺变形，改善重叠、滑脱和夹不起来的问题；要求按 MuJoCo 官方方式检查，不能只反复增加摩擦或夹力。

- 工作空间：`/home/kaly-guo/CodeSpcae/smolvla_ros2_ws`。
- 原项目：`/home/kaly-guo/CodeSpcae/gello_teleop`。不要为本次软体排查改原感知规划、真机控制或 SmolVLA 推理／RTC。
- 不要操作真实机器人，不要擅自停止用户正在运行的仿真。
- 当前 workspace 不是 Git 仓库；不要初始化、重置或覆盖已有修改。
- **ROS 启动仍是刚体版本。真正双软体仅在独立离线试验台中，未接入 ROS／策略；`banana_model:=ycb_soft` 不可用。**
- 最新用户请求仅为生成交接文档。下一窗口按用户的新指令继续；本文建议不是已经完成的修复。

## 2. 环境与系统结构

| 用途 | 环境 | 状态 |
|---|---|---|
| 原仿真 | `/home/kaly-guo/anaconda3/envs/mujoco_ur5_py312` | MuJoCo 3.6.0，未升级 |
| 推理 | `/home/kaly-guo/anaconda3/envs/smolvla_ur5e` | 原 ONNX／TRT 环境，未因软体实验修改 |
| 隔离软体实验 | `/tmp/smolvla-soft-mujoco-0SdOpW/bin/python` | MuJoCo 3.13.0；临时目录可能被清理，运行前检查 |

原系统：MuJoCo bridge（物理、viewer、两相机）→ JPEG → C++ relay（配对、latest-only 共享内存）→ Python policy / inference worker → ROS 控制。
当前配置目标：控制 100 Hz、推理 2 Hz、模型动作时间轴 50 Hz、图像 30 Hz。不要把本次离线材料／接触失败直接归因于 RTC。

完整 ROS 启动以 [README](../../README.md) 为准，不在交接中另复制一套容易漂移的启动命令。

## 3. 已实现但尚未通过抓取验收的内容

- 香蕉和指垫体积四面体资产；不是隐藏刚性内核，也没有把香蕉绑定在夹爪上。
- 原全节点方案不稳定；后来使用原生 `flexcomp dof=trilinear`，每个体积 8 个控制节点，保留细分碰撞表面。
- 香蕉 213 顶点／737 四面体，指垫 52 顶点／126 四面体；指垫后侧固定。
- 材料参数**未按实物标定**：香蕉 E=50 kPa、泊松比 0.35、质量 0.12 kg；指垫 E=300 kPa、泊松比 0.4、质量 0.008 kg；两者 damping=0.001 s、滑动摩擦 0.8。
- 10 秒单材料稳定性测试通过，不等于抓取成功。
- 三软体试验台：香蕉＋左右指垫。使用 mocap 规定指垫运动，**不是 AG95 的真实驱动力／力矩模型**，因此不能用它判断真机电机力是否不足。
- 轨迹：0–0.5 s 静置；0.5–1.5 s 每侧闭合 9 mm；2–3 s 抬升 50 mm；3–5 s 保持；5–6 s 张开；7 s 结束。
- 每步检查有限数值、warning、时间连续性、四面体正体积；验收还要求离桌、相对滑移、双侧夹持、无桌面支撑及释放。

## 4. 实测结果：不要把“稳定”写成“抓取通过”

| 实验 | 结果 |
|---|---|
| MuJoCo 3.6、稀疏求解 | 1409 步后 `constraint Jacobian mis-allocation: found nJ=432 but allocated 528` |
| 3.6 改 dense 的探索 | 避开该报错但仍有巨大力及单元翻转，不是修复 |
| 3.13、discrete／CG、闭合 9 mm | 7000 步数值稳定；香蕉未离桌，抬升后丢失接触，抓取失败 |
| 3.13、闭合 12 mm | 第 1325 步右指垫四面体翻转，不能继续用更深压缩解决 |

9 mm 基线：开始抬升前左右法向力约 1.9 N；抬升后逐渐下降，约 2.5 s 两侧归零；保持阶段桌面支撑约 1.177 N，香蕉相对夹爪滑移约 50 mm。
理想的 `mu * 法向力总和 > 重力` 只是必要方向的粗略检查；未计算实际向上支撑力，不能据此证明接触可稳定托住香蕉。

### 最新官方参数单变量对照（本次会话实际运行）

在临时 3.13 环境复用 `probe_softbody_grasp.py`，保持 discrete／CG、9 mm 闭合及全部材料／轨迹不变，仅在内存改变 `model.opt.impratio`：

| 指标 | impratio=1（确认是编译默认值） | impratio=10 |
|---|---:|---:|
| 完成步数 | 7000 | 7000 |
| 数值稳定 | 是 | 是 |
| 保持阶段最小离桌高度 | -0.00853 mm | -0.00860 mm |
| 最大相对滑移 | 50.091 mm | 50.107 mm |
| 保持阶段双侧接触比例 | 0 | 0 |
| 最大穿透 | 0.1491 mm | 0.1526 mm |
| 抓取验收 | 失败 | 失败 |

结论仅为：**这一工况下把 impratio 从 1 改为 10 不足以解决滑脱。**不是证明该参数对所有工况无效。
此次结果仅输出到会话，没有保存新 JSON，也没有修改源码或正式配置。下节提供可重新执行的完整命令。

## 5. 关键代码／数据与复现

包根：`src/smolvla_mujoco_bridge/smolvla_mujoco_bridge/`。

- `softbody_model.py`：材料、网格加载，原全节点／trilinear 模型构造，控制节点质量分配。
- `softbody_mesh.py`：体积、质量、网格与材料校验、表面绑定工具。
- `softbody_diagnostics.py`：单材料逐步稳定性检查。
- `softbody_grasp_fixture.py`：三软体夹具、接触统计、抓取验收。
- `assets/softbody/`：banana.npz、pad.npz、manifest、materials.json、来源说明。
- `scripts/probe_softbody_materials.py`、`scripts/probe_softbody_grasp.py`：离线检查。
- `test/test_softbody*.py`：相关测试。

已保存报告（均在 docs）：

- `softbody-materials-20260916.json`：早期全节点失败。
- `softbody-materials-trilinear-20260917.json`：单材料稳定性。
- `softbody-grasp-mj36-20260917.json`：3.6 分配错误。
- `softbody-grasp-mj313-20260917.json`：9 mm 稳定但抓取失败。
- `softbody-grasp-mj313-stroke12mm-20260917.json`：12 mm 指垫翻转。

复现单变量对照（只运行离线物理，不启动 ROS／viewer、不写报告）：

```bash
cd /home/kaly-guo/CodeSpcae
/tmp/smolvla-soft-mujoco-0SdOpW/bin/python - <<'PY'
import argparse
import json
import runpy
from pathlib import Path

ns = runpy.run_path('smolvla_ros2_ws/scripts/probe_softbody_grasp.py')
probe = ns['probe']
original = probe.__globals__['build_grasp_fixture']
for ratio in (1.0, 10.0):
    def build(**kwargs):
        model = original(**kwargs)
        print('compiled default impratio:', model.opt.impratio, flush=True)
        model.opt.impratio = ratio
        return model
    probe.__globals__['build_grasp_fixture'] = build
    args = argparse.Namespace(
        output=Path('/tmp/not-written-official-check.json'),
        jacobian='sparse', integrator='discrete', solver='CG', closure_m=0.009)
    result = probe(args)
    result.pop('trace')
    print(json.dumps(dict(impratio=ratio, result=result)), flush=True)
PY
```

`probe()` 不写文件；只有该脚本的 `main()` 写报告。此命令中的 output 只是结果元数据。

上次实施验证：27 个软体测试、30 个其他 bridge 测试通过，包构建成功。这不是本次交接重新运行的测试，也不是抓取验收通过。

```bash
cd /home/kaly-guo/CodeSpcae
PYTHONPATH=smolvla_ros2_ws/src/smolvla_mujoco_bridge:gello_teleop \
  /home/kaly-guo/anaconda3/envs/mujoco_ur5_py312/bin/python \
  -m unittest discover \
  -s smolvla_ros2_ws/src/smolvla_mujoco_bridge/test \
  -p 'test_softbody*.py'
```

## 6. 官方依据与适用限制

1. [MuJoCo Preventing slip](https://mujoco.readthedocs.io/en/latest/modeling.html#preventing-slip)：推荐用 simulate 接触／接触力可视化排查；依次检查摩擦锥、几何力矩支撑、振动及软接触滑移。elliptic＋提高 impratio 可减轻滑移，但不保证完全粘着；NoSlip 有成本及稳定性限制。convex geom 的 multiccd 建议不要直接当成 flex-flex 修复。
2. [固定 3.13.0 官方柔性夹爪示例](https://github.com/google-deepmind/mujoco/blob/3.13.0/model/flex/gripper_trilinear.xml)：elliptic、impratio=10、discrete；trilinear 指垫、后侧 pin；指垫 E=1e4、nu=0.1、damping=0.05、mass=0.5；夹持对象是刚性盒子，并非双软体香蕉。这些值是示例，不是本项目橡胶／香蕉的标定值，不应整体照抄。
3. [官方 flex elasticity/contact](https://mujoco.readthedocs.io/en/latest/XMLreference.html#flex-elasticity)：材料适用有限旋转、小应变；internal 接触可以抑制单元翻转，但会改变材料行为。当前 internal=false，与示例相同；不可据此认定错误。文档泊松比范围 [0,0.5)，本地通用校验允许 (-1,0.5)，存在范围差异，但当前 0.35／0.4 不触发。
4. [3.13 更新说明](https://mujoco.readthedocs.io/en/latest/changelog.html#version-3-13-0-september-8-2026)：discrete 将隐式弹性与约束耦合；不要在 3.13 上沿用旧的 implicitfast／CG 弹性方案。夹具函数／脚本仍默认 implicitfast，3.13 测试必须显式指定 discrete。
5. [官方仓库 issue #3364](https://github.com/google-deepmind/mujoco/issues/3364)：旋转父体与 flex 不稳定的相关报告；此前只确认症状相关，未确认具体修复版本，不能断言我们的案例就是同一 bug。

重要差异：官方示例是执行器驱动软指垫夹刚盒，本地是 mocap 驱动软指垫夹软香蕉；官方示例能运行，不代表本地三软体接触必然正确。

## 7. 下一步建议：先补诊断，再改参数

1. **先确认用户实际运行的是刚体 ROS 场景还是离线软体夹具。**用户看到的滑脱与离线现象不能直接等同。
2. 按官方方法显示接触点、法向和接触力，观察从闭合到抬升最初 0.5 s 的接触位置变化。当前会话未完成官方 simulate GUI 可视化核查。
3. 扩展诊断：用 `mj_contactForce` 和接触坐标系得到作用在香蕉上的世界坐标力，注意接触两侧符号；记录总向上支撑、切向载荷／滑移速度、接触数和接触位置。现有 `contact_report` 只累加法向力大小，不提供这些证据。
4. 检查 pad 固定面、有效接触覆盖、banana 姿态与曲面接触；记录体积比／应变，定位 12 mm 时首先翻转的单元。网格存在较薄单元，这是待检假设而非已确认根因。
5. 用单指垫受控压缩／卸载隔离材料与网格问题；如果需要控制方式对照，使用有限刚度驱动与平滑抬升，但一次仅改一个变量。
6. 严格保留“稳定但抓取失败”判定；真正通过离桌保持与释放后，再讨论接入完整 AG95／ROS 和推理。

禁止捷径：人为绑定香蕉、隐藏刚性支撑、无限增大摩擦或闭合深度、跳过翻转检查、把模型推理自检 PASS 当抓取 PASS。

其他已知风险：3.6 保存／重载插值 pin 模型有坐标偏差；旋转父体可有异常初始弹性力，离线夹具采用旋转网格点规避静态父体旋转，尚未证明能正确迁移到动态机械臂。

## 8. 文档衔接及给新窗口的提示

- [材料验证与历史记录](../engineering/SOFTBODY_MATERIAL_VALIDATION.md)
- [已确认设计](../superpowers/specs/2026-09-16-dual-softbody-grasp-design.md)
- [实施计划](../superpowers/plans/2026-09-16-dual-softbody-grasp.md)
- [启动主文档](../../README.md)

可直接发送给新窗口：

> 请先阅读 `/home/kaly-guo/CodeSpcae/smolvla_ros2_ws/docs/HANDOFF_SOFTBODY_GRASP_20260917.md`，按 MuJoCo 官方接触与柔性夹爪方法继续定位滑脱。注意 ROS 仍是刚体版本，双软体只在离线实验，impratio=1/10 对照均未抓起；不要重复盲调摩擦，不要改原真机／推理逻辑或升级原环境。先复现并检查接触力方向和指垫变形，再提出单变量修复与验证。
