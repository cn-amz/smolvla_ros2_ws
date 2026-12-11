# 双软体实施与材料验证（更新至 2026-09-17）

> 后续更新：默认 ROS 启动已切换为 `ycb_soft` 和持久补丁运行时，整机场景运动、反馈与双相机烟测通过。
> 尚未通过整机策略抓取与 100 Hz 实时验收。以 [ROS 接入报告](SOFTBODY_ROS_INTEGRATION_20260917.md) 为最新状态；下文保留此前实验记录。


## 当前结论

已实现 **离线材料与三软体夹持原型**，未完成可用的双软体抓取环境。
用户确认的 trilinear 路线已通过 1 ms 步长、单材料 10 s 检查；full-node 原型仍失稳。
后续修复安装座速度后，三软体在临时 MuJoCo 3.13 中通过 7 s 抬升、保持与释放验收。
[最新修复与单变量对照](SOFTBODY_GRASP_VELOCITY_FIX_20260917.md)；下文保留早期失败记录。
这不代表已完成材料标定、AG95 驱动力或 ROS / SmolVLA 接入验证。
没有更改原 bridge 启动、刚体场景、原规划环境、真机控制、推理或 RTC；没有重启在线进程。

## 2026-09-17 插值体积软体对照

网格外形和材料参数不变。香蕉 213 个几何节点由 8 个插值控制节点驱动，24 自由度；
每个指垫 52 个几何节点、后侧 4 个控制节点固定、12 自由度。体积加权分配控制质量，
保留总质量和重心，不将香蕉固定到夹爪。原 full-node 构建默认值保留。
原生插值 flex 不支持自碰撞，因此此路线仅用于小应变，不能模拟香蕉折叠后自接触。

实测报告：

| 测试 | 结果 | 报告 |
| --- | --- | --- |
| 3.6 单材料 trilinear，1 ms、10 s | 香蕉重力静置、指垫微载荷均无翻转/重置 | [材料报告](../softbody-materials-trilinear-20260917.json) |
| 3.6 三软体，implicitfast / Newton / sparse，闭合 9 mm/侧 | 完成 1409 步后 constraint Jacobian mis-allocation | [3.6 报告](../softbody-grasp-mj36-20260917.json) |
| 3.13 三软体，discrete / CG / sparse，闭合 9 mm/侧 | 7000 步稳定，但抬升失败 | [3.13 报告](../softbody-grasp-mj313-20260917.json) |
| 3.13 同配置，闭合 12 mm/侧 | 第 1325 步右指垫体单元翻转 | [12 mm 报告](../softbody-grasp-mj313-stroke12mm-20260917.json) |

9 mm 试验的最大检测穿透约 **0.149 mm**，但保持阶段香蕉仍由桌面承重约 **1.177 N**，
双侧接触占比 **0%**，相对夹持中心位移约 **50.09 mm**，并非成功抬升。
`probe_softbody_grasp.py` 每个 1 ms 子步检查有限性、警告、时间连续性、三组体单元正体积和接触；
报告 trace 每 10 ms 保存，验收极值使用所有子步。数值稳定但抓取失败仍返回 **2**。
夹具使用 prescribed mocap 安装座，没有 AG95 执行器力矩限制，不是整机验收。
3.6/3.13 对照同时改变了积分器和求解器，不能把差异单独归因于版本。

另有隔离诊断（尚非完整材料标定）：无摩擦压板需使用 `condim=1`，避免零摩擦的冗余切向约束。
5% 压板间距行程、卸载后 2 s 回弹试验中，香蕉可转动/滑动，**不等于香蕉材料应变达到 5%**。
完整的力—位移、应变与卸载报告仍待完成；不能只凭压板行程认定材料压缩验收通过。

发现的 3.6 适配限制：带旋转父坐标的插值指垫有非零初始弹性力；当前夹具将静态朝向烘焙
进体网格，未验证动态机械臂安装。编译模型再 `mj_saveLastXML` 重载会改变固定插值节点的
局部位置；当前直接从原 flexcomp 源构建，不使用这条往返路径。

### 离线复现，不启动机器人

单材料测试用原环境（预期返回 0）：

```bash
source /home/kaly-guo/anaconda3/bin/activate mujoco_ur5_py312
cd /home/kaly-guo/CodeSpcae/smolvla_ros2_ws
SMOLVLA_SOFT_TEST_DIR=$(mktemp -d /tmp/smolvla-soft-test-XXXXXX)
python scripts/probe_softbody_materials.py \
  --representation trilinear --seconds 10 --timestep 0.001 \
  --output "$SMOLVLA_SOFT_TEST_DIR/materials-trilinear.json"
python scripts/probe_softbody_grasp.py \
  --output "$SMOLVLA_SOFT_TEST_DIR/grasp-mj36.json"
```

第二条测试预计返回 2，并保存约束分配失败；不是要用它启动策略。
需要重新做 3.13 对照时，建立临时环境，不升级 Conda 仿真环境：

```bash
cd /home/kaly-guo/CodeSpcae/smolvla_ros2_ws
SMOLVLA_SOFT_ENV=$(mktemp -d /tmp/smolvla-soft-mujoco-XXXXXX)
/home/kaly-guo/anaconda3/envs/mujoco_ur5_py312/bin/python \
  -m venv --system-site-packages "$SMOLVLA_SOFT_ENV"
"$SMOLVLA_SOFT_ENV/bin/python" -m pip install mujoco==3.13.0
"$SMOLVLA_SOFT_ENV/bin/python" scripts/probe_softbody_grasp.py \
  --integrator discrete --solver CG \
  --output "$SMOLVLA_SOFT_ENV/grasp-mj313.json"
```

当前此夹持测试也预计返回 2（无翻转但没夹起），不能把安装成功或正常跑完当作抓取通过。

### 当前验证与剩余工作

软体单元/结构/数值保护测试 **27 项通过**；原 bridge 回归 **30 项通过**。
`colcon build --packages-select smolvla_mujoco_bridge` 成功。
故障保护测试有一条故意引发的非有限速度警告。上述代码检查不代替抓取验收。
剩余：指垫受压稳定性与接触姿态、真实 AG95 安装/质量去重、可形变纹理、两路相机一致性、
完整机器人抬升/保持/释放、实时性能和策略闭环。`ycb_soft` 不开放；原启动命令继续运行刚体版本。

## 2026-09-16 full-node 历史记录

实现文件：

- `softbody_mesh.py`：正体积、面连通、非法材料、质量分配及重心插值检查。
- `scripts/prepare_softbody_assets.py`：离线生成体网格、边界及 UV 映射，拒绝覆盖已有输出。
- `softbody_model.py`：独立 MuJoCo 三维弹性体测试夹具、显式节点质量、指垫安装面固定。
- `softbody_diagnostics.py`：逐步检查翻转/非有限状态、MuJoCo 警告和自动重置，失败立即停止。
- `scripts/probe_softbody_materials.py`：香蕉重力静置、指垫微载荷测试，JSON 报告及失败退出码。

## 网格与材料

| 对象 | 节点 | 四面体 | 固定节点 | 总质量 |
| --- | ---: | ---: | ---: | ---: |
| 香蕉 | 213 | 737 | 0 | 0.12 kg |
| 单个指垫 | 52 | 126 | 7（后安装面） | 0.008 kg |

香蕉不是凸包，是焊接原 OBJ 的 UV 接缝后，对封闭凹表面进行简化和 TetGen 体网格化。
指垫来源为原可见 STL，而非旧的错误碰撞盒。简化边界节点到原扫描的最大距离为香蕉约
2.02 mm、指垫约 0.80 mm；这不是完整 Hausdorff 误差界，也不是外形已验收。
指垫最小形状质量 `6V/max_edge^3` 只有 0.000214，存在细薄单元，需要改进。
香蕉最小节点质量约 3.29e-6 kg，指垫约 1.08e-7 kg。指垫 8 g 是试验假设，非实测。

材料配置在 `assets/softbody/materials.json`：香蕉 E=50 kPa、nu=.35，指垫 E=300 kPa、nu=.40，
Rayleigh damping=.001 s；摩擦 .8。无体边长 equality，无虚拟吸附，无每步坐标投影。
配置保留设计试验值以便复现，**不是已验证的可运行参数推荐**。

## 实验与判断

正式失败报告：[softbody-materials-20260916.json](../softbody-materials-20260916.json)。
MuJoCo 3.6.0，Python 3.12，CPU 离线，无相机/viewer/推理。目标静置 10 s，但逐步保护
在最初几个物理步便发现四面体翻转并中断；没有完成 10 s，也没有测试成功抓取。
更早的诊断若只读取 `mj_step` 前一位置阶段的数据，会晚几步才看到加速度警告；
正式脚本每步后执行 `mj_forward`，检查的是积分后的实际体单元。

补充隔离实验（不是正式通过报告）：

- 1 ms、0.1 ms、0.01 ms 都未同时满足两种材料稳定性。
- 只关闭 Rayleigh 阻尼、步长 0.01 ms 时，香蕉短测 0.1 s 未失败；指垫仍失败。
  说明不能归因于 ROS/推理，也不能只靠关掉阻尼解决。
- 静止构型有限差分估计最高角频率约香蕉 3.88e4 rad/s、指垫 7.31e5 rad/s。
  对显式阻尼/半隐式 Euler 的单模态近似，当前阻尼下稳定步长界约 1.33e-6 s / 3.74e-9 s。
  这是定位问题的局部线性估计，不是 MuJoCo 所有积分器的精确稳定性保证。

依据上述结果，暂停在线接入；不通过降低质量、改成隐藏刚体、放宽相机超时或自动缩步伪装达标。
MuJoCo 原生 full-node 弹性力与 interpolated flex 的积分路径并不相同，后续可以比较
**改善体网格质量**与**插值体积软体（降低独立自由度）**。后者仍可形变，但改变了原批准的
全节点方案；2026-09-17 已获用户确认并进行了上述对照，仍未通过抓取验收。

## 复现（无需 ROS、无需停止当前刚体仿真）

```bash
source /home/kaly-guo/anaconda3/bin/activate mujoco_ur5_py312
cd /home/kaly-guo/CodeSpcae/smolvla_ros2_ws
SMOLVLA_SOFT_TEST_DIR=$(mktemp -d /tmp/smolvla-soft-test-XXXXXX)
python scripts/probe_softbody_materials.py \
  --seconds 10 --timestep 0.001 \
  --output "$SMOLVLA_SOFT_TEST_DIR/materials.json"
```

当前预计输出 `failed` 并退出 **2**，这是测试捕获物理失稳，不是安装失败。
报告仅含初期稳定性检查；即使后续返回 0，也不代表抬升、纹理、实时闭环全部合格。

## 2026-09-16 当时的验收状态（最新状态见上文）

代码检查：新增 13 项单元/结构/故障保护测试通过；原 bridge 的 30 项回归通过。
其中故障保护测试刻意输入巨大速度，会产生预期的 MuJoCo 警告；这不等于真实受力测试通过。
`colcon build --packages-select smolvla_mujoco_bridge` 成功，安装目录下软体资产可加载。
**物理验收仍失败**，上述代码检查不能替代它。

- 稳定 10 s；5% 压缩与卸载 2 s 回弹。
- 完整机器人中的三软体安装、质量去重、flex-flex 双侧力统计。
- 纹理蒙皮运行时绑定、两路相机和 viewer 的形变一致性（目前只有离线 UV 数据）。
- 固定姿态抬升 50 mm、保持 2 s、滑移与逐子步接触穿透验收。
- `SoftFruitScene`、`ycb_soft` 启动、100 Hz 控制/30 Hz 相机性能、TRT/RTC 闭环。

## 参考

- [MuJoCo 3.6 flex elasticity 与 skin](https://mujoco.readthedocs.io/en/3.6.0/XMLreference.html#flex-elasticity)
- [MuJoCo 3.6 被动力实现](https://github.com/google-deepmind/mujoco/blob/3.6.0/src/engine/engine_passive.c)
- [MuJoCo 3.6 interpolated flex 导数实现](https://github.com/google-deepmind/mujoco/blob/3.6.0/src/engine/engine_derivative.c)

源代码用于解释机制；数值结论来自本地试验，不是官方对本模型的保证。
