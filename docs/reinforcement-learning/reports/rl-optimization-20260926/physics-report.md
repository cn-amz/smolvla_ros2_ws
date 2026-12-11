# 物理帧跳修复与参考体积缓存（2026-09-26）

> 报告阅读版。日志、模型、轨迹及原始记录见[实验目录](../../../../experiments/rl-optimization-20260926)；[原始正文](../../../../experiments/rl-optimization-20260926/physics-report.md)。

本轮只优化软体步进的重复计算与时间/回放契约。材料、摩擦、接触过滤、压缩能量、积分器、自适应深度、有效范围阈值、任务成功条件均保持原值。

## 修改及证据

`SoftBodyEnvironment` 现在尊重 `steps_per_policy`，在编译模型前校验正整数，拒绝 Python/NumPy bool、浮点数、非正数及其他类型，接受 NumPy 整数。模型仍固定 1 ms 基础步长，所以参数 3 现在推进 3 ms，默认 10 仍推进 10 ms。

reset 固定执行原先的 50 × 10 × 1 ms 沉降轨迹，与用户选择的帧跳无关。通过 `finally` 恢复帧跳，沉降失败时也不泄漏临时配置。reset 不修改物理 timestep。失败快照记录实际使用的帧跳，包括桥接适配器在构造后修改公开字段的情况；历史快照缺该字段时仍默认 10。

三个软体网格的不变参考四面体体积在构造时缓存，`_volume_ratios` 仅重算当前几何的体积。保留原 `signed_volumes` 算法与逐元素除法；没有复用 `_check` 的计算结果，也没有改变物理积分或碰撞判据。

新增 7 项契约回归。原始实现先出现 13 个断言失败（含参数子案例），另一个快照测试确认没有保存帧跳；修复后 7 项通过。红/绿日志分别为 `physics-red.log`、`physics-replay-red.log`、`physics-green.log`。

第一次软体全套回归跑了 55 项，只有 `test_failure_saves_replay_state_and_stays_stopped` 失败：旧测试用同一个负体积 mock 同时覆盖当前和参考几何，缓存后参考几何不再被 mock，因而提前进入 adaptive 拒绝路径而非它预期的 banana 健康检查错误。现将故障注入定位到 `_check` 边界，仍验证实际 step 的保存快照、可恢复积分状态与停止后必须 reset；未放宽生产错误处理。第一次失败完整保留在 `physics-suite-first.log`。

最终验证：软体套件 **55/55 通过**（44.378 s，`physics-suite.log`）；另加 seed 1004 已存快照子步保护和两项香蕉压缩测试 **3/3 通过**（6.629 s，`physics-boundary.log`），共 58 项。这个范围不包含 ROS 节点测试、GPU 推理或长时任意动作稳定性测试。

## 原始源码对照与局部性能

`physics_benchmark.py` 动态加载 `before/` 中原始环境与当前环境，使用相同 MuJoCo 3.13.0 runtime、场景和动作，在一个进程中交替测量先后顺序。

- 默认 reset 与随后 120 个完整步进：每步 `mjSTATE_INTEGRATION`、`flexvert_xpos`、体积比和拒绝子步累计次数完全一致，采用 array equality 而非放宽误差。
- 历史 seed 1004 失败前快照：两版均在 0.375 ms 后以 `pad_compression` 终止，最终状态完全一致。
- 5 轮，每轮 300 次体积比计算、60 次真实 `env.step`；构造及 reset 不计入耗时。

| 测量 | 原始中位耗时 | 优化中位耗时 | 局部加速 |
|---|---:|---:|---:|
| `_volume_ratios` | 385.2 μs | 198.1 μs | 1.944 倍 |
| `env.step`（推进 10 ms 仿真） | 16.385 ms | 12.553 ms | 1.305 倍 |

完整步进耗时减少约 23.4%。这是 CPU 上直接调用物理环境的局部基准，不包含渲染、IPC、冻结模型推理或 ROS。即使优化后，该轨迹的物理步进中位耗时仍超过 10 ms，不能据此宣称整条链路满足 100 Hz。各轮存在缓存、CPU 频率或共享负载差异，原始样本与代码哈希完整保留于 `physics-benchmark.json`。

## 可复现命令

在工作区根目录执行；解释器为已有 patched `.venv-mujoco313`，未安装依赖或启动 GPU 进程。

```bash
PYTHONPATH=src/smolvla_mujoco_bridge:/home/kaly-guo/CodeSpcae/gello_teleop \
  .venv-mujoco313/bin/python -m unittest discover \
  -s src/smolvla_mujoco_bridge/test -p 'test_softbody_step_contract.py' -v

.venv-mujoco313/bin/python docs/rl-optimization-20260926/physics_benchmark.py \
  --output docs/rl-optimization-20260926/physics-benchmark.json

PYTHONPATH=src/smolvla_mujoco_bridge:/home/kaly-guo/CodeSpcae/gello_teleop:rl:src/smolvla_mujoco_bridge/test \
  .venv-mujoco313/bin/python -m unittest discover \
  -s src/smolvla_mujoco_bridge/test -p 'test_softbody*.py' -v

PYTHONPATH=src/smolvla_mujoco_bridge:/home/kaly-guo/CodeSpcae/gello_teleop:rl:src/smolvla_mujoco_bridge/test \
  .venv-mujoco313/bin/python -m unittest test_substep_validity test_banana_compression -v
```

## 仍存在的物理边界

材料仍未实测标定；banana/pad 使用 8 个 trilinear 形变控制节点，接触网格保留 213/52/52 个顶点。没有形变自碰撞。指垫 J=.03 有效范围边界不能解释为真实材料允许 97% 体积损失；早终止只保护工作范围。场景仍为手工图像地标近似布局，域随机化仍关闭，多基础噪声 seed 不代表不同几何或材料域。

下一步应从失败快照定位最差四面体和局部接触对/穿透/力，再做材料压缩卸载、表面摩擦与夹爪力标定。本轮没有改动这些物理参数，也没有把测试通过或计算加速解释成学习成功率提高。
