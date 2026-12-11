# 本轮验证与审查记录

> 报告阅读版。日志、模型、轨迹及原始记录见[实验目录](../../../../experiments/rl-optimization-20260926)；[原始正文](../../../../experiments/rl-optimization-20260926/VERIFICATION.md)。

日期：2026-09-26。这里记录实际代码验证，不能替代新策略GPU训练/完整在线成功率验收。

| 检查 | 结果 | 证据 |
|---|---|---|
| RL全部当前测试 | 77通过 | [final-rl-suite.log](../../../../experiments/rl-optimization-20260926/final-rl-suite.log) |
| ROS动作适配器 | 13通过 | [final-control-adapters.log](../../../../experiments/rl-optimization-20260926/final-control-adapters.log) |
| Bridge节点，FakeScene | 15通过 | [final-bridge.log](../../../../experiments/rl-optimization-20260926/final-bridge.log) |
| 软体55项 + 已存seed1004/香蕉3项 | 58通过，主代理完整复测47.248秒 | [physics-suite.log](../../../../experiments/rl-optimization-20260926/physics-suite.log)、[physics-boundary.log](../../../../experiments/rl-optimization-20260926/physics-boundary.log)、[final-physics-suite.log](../../../../experiments/rl-optimization-20260926/final-physics-suite.log) |
| 默认物理轨迹等价 | reset+120步完整状态/几何/体积比/拒绝步数完全一致 | [physics-benchmark.json](../../../../experiments/rl-optimization-20260926/physics-benchmark.json) |
| 旧seed1004终止回归 | 原/新均0.375ms后pad_compression且完整状态相等 | 同上 |
| 局部性能 | 5轮交替原/新基准，物理step中位耗时下降23.4% | [physics_benchmark.py](../../../../experiments/rl-optimization-20260926/physics_benchmark.py)及原始JSON |
| 独立代码审查 | 无阻塞性发现；文档配置名称已修正 | [review.diff](../../../../experiments/rl-optimization-20260926/review.diff)，审查说明见下 |

合计163项相关测试（RL77 + 控制28 + 物理58），未声称整个工作空间或GPU链路测试通过。

## 复现

现有 `.venv-rl` 含CPU Torch/SB3，但未安装pytest；base Conda已有pytest。测试时将base site-packages追加到搜索路径末尾，保留learner原NumPy/Torch，关闭无关自动插件以避免ROS launch插件依赖冲突。没有安装、升级或改写依赖。

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MPLCONFIGDIR=/tmp/smolvla-mpl \
XDG_CACHE_HOME=/tmp/smolvla-cache .venv-rl/bin/python - <<'PY'
import sys
sys.path.append('/home/kaly-guo/anaconda3/lib/python3.12/site-packages')
import pytest
raise SystemExit(pytest.main(['rl/tests', '-q', '--import-mode=importlib']))
PY
```

物理与ROS测试完整命令见 [physics-report.md](physics-report.md)、[control-report.md](control-report.md)。主代理复测ROS使用相同命令；本地接口枚举限制产生 `getifaddrs: Operation not permitted` 警告，15项仍通过，不能把这些FakeScene单测当DDS跨进程质量验收。实现代理此前也按工具权限流程在沙箱外验证过同一测试。

## 红→绿证据与首次失败

- 种子：非法池/交叉分区/未经支持的n_envs、显式覆盖不耗RNG、自动reset序列复现、冻结原始env验证；日志前缀 `train-seed-`，详见 [报告](train-seed-report.md)。
- 统计：旧summary缺少区间/覆盖字段，且接受重复case；[statistics-red.log](../../../../experiments/rl-optimization-20260926/statistics-red.log)记录原失败，[statistics-green.log](../../../../experiments/rl-optimization-20260926/statistics-green.log)记录修复后通过。
- 物理：帧跳被忽略、缺少回放配置、重复参考体积；[physics-red.log](../../../../experiments/rl-optimization-20260926/physics-red.log)、[physics-replay-red.log](../../../../experiments/rl-optimization-20260926/physics-replay-red.log)、[physics-green.log](../../../../experiments/rl-optimization-20260926/physics-green.log)。
- 组合动作：旧代码非法gripper的7个子案例均提前发布arm；诊断原代码缺少详细统计API，修复及完整命令见控制报告。
- 首轮全部软体测试暴露旧fault mock同时污染当前/参考体积；改为在 `_check` 注入异常，保留step快照/停止验证；[physics-suite-first.log](../../../../experiments/rl-optimization-20260926/physics-suite-first.log)留存原失败，不隐藏为一路全绿。
- 初始 `.venv-rl -m unittest discover` 因3个测试模块需要pytest而导入失败；之后采用上述已有pytest解释器路径组合成功运行全RL测试。没有以跳过这些模块伪造全通过。

## 独立审查

独立只读代理审阅 `review.diff`、最终源码、计划及各实施报告，额外核查未出现在初版diff里的物理新测试和fault injection变更。结论：种子抽样/原始env评估、统计分母/配对、动作发布前校验/有界计时、参考体积缓存/reset回放均无阻塞性正确性问题。

审查发现的非阻塞文档问题是新配置名称不一致，已改为实际 `rl/configs/residual_ppo_8192_multiseed_contact_guard.json`。可选后续是另加 `_check` 的直接倒置检测回归；当前有已存倒置轨迹、压缩测试与完整数值等价检查，本轮未为该建议扩大生产代码改动。

工作空间缺少有效Git元数据；通过修改前副本、差异文件、`changed-files.json`源文件哈希保存本轮审查对象。两篇报告与新配置已加入项目导航；证据图已实际渲染并检查布局。

## 未完成的性能验收

当前沙箱未暴露GPU设备，未运行新的8192步多种子训练、50次完整配对或ROS+GPU端到端性能测试。新配置属于待运行实验；材料标定、形变表示收敛、在线时间域统一仍见 [RL_DESIGN.md](RL_DESIGN.md) 后续阶段。已有长期运行、GPU恢复等旧证据只以旧实验身份引用。
