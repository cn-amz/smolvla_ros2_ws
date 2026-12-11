# 控制链路修复与诊断

> 报告阅读版。日志、模型、轨迹及原始记录见[实验目录](../../../../experiments/rl-optimization-20260926)；[原始正文](../../../../experiments/rl-optimization-20260926/control-report.md)。

日期：2026-09-26。本次只修改 ROS 发布前校验与诊断统计；未启动真实机器人、GPU 推理或长时间仿真。

## 已修复的组合动作缺陷

`RosActionBackend.step()` 原先先发布手臂目标，再验证夹爪。传入合法六关节目标和 `NaN`、`Inf`、`None` 或不能解析的字符串夹爪值时，调用报告失败，手臂消息却已发送，`last_safe_joint_target` 也已改变。带显式夹爪值的 `hold()` 有同样顺序问题。

现在 `step()` 与 `hold()` 先验证整组输入，再开始发布；无效组合动作不新增任一路消息、不更新最后安全目标。`hold(..., None)` 继续只发布手臂心跳，夹爪 0–255 到闭合度 0–1 的限幅保持不变。回归同时检查合法动作、越界限幅、无效关节和无效夹爪。

这保证的是发布前验证。两路仍是独立 DDS 消息；发送中途发生传输错误时没有跨 topic 原子事务或回滚保证。

源码：[ros_backend.py](../../../../src/smolvla_policy_client/smolvla_policy_client/ros_backend.py)。

## 新的实时性诊断

`BridgeStageTiming.snapshot_and_reset()` 保留原有 `stage -> (count, mean_ns, max_ns)` 接口。新增 `snapshot_details_and_reset()` 提供 p50/p95/p99、样本数和容量，并与旧接口共用清空行为。

- 每个阶段最多保留最近 2048 个耗时样本；超容量时分位数仅描述保留的最近样本，不声称是整个窗口的无偏估计。日志明确输出 `samples=n/2048 quantiles=recent`。
- `count`、`mean`、`max` 和 `work_budget_overruns` 使用整个诊断窗口的全部样本，不随样本淘汰丢失。
- `work_budget_overruns` 只统计 `tick_work > 10 ms`，恰好 10 ms 不计入；它是工作量预算超期，并非端到端 deadline miss 指标。
- 窗口 `RTF = step_count × 0.01 / 实际 monotonic 窗口秒数`，分母包含循环等待和窗口间诊断开销；不会用配置日志周期或累计 stage work 冒充实际墙钟时长。
- `timing_log_period_s=0` 仍不采集诊断。打开后日志仍有 `[bridge timing]` 前缀，stage 的 count/mean/max 字段保留并新增详细字段。

未修改 100 Hz 循环调度、图片调度、ROS 时间戳、动作新鲜度或 watchdog。停命令后维持最后目标、手臂心跳能刷新 watchdog 的既有语义保持不变。增加诊断并不意味着实际执行已达到 100 Hz；需要在有 GPU 的实际链路重新测量分位数、RTF 和观测到执行延迟。

源码：[bridge_node.py](../../../../src/smolvla_mujoco_bridge/smolvla_mujoco_bridge/bridge_node.py)。

## 验证

先添加回归并观察失败：

- 适配器 13 个测试中，非法夹爪的 7 个子用例失败，均检测到不应发送的手臂消息；随后实施校验修复。
- Bridge 原代码在新详细统计 API/容量参数处缺少实现，RTF 日志测试也明确失败；旧统计兼容用例通过。

修复后执行：

```bash
source /opt/ros/jazzy/setup.bash
export ROS_LOG_DIR=/tmp/smolvla_ros_logs
export PYTHONPATH="$PWD/src/smolvla_policy_client:$PWD/src/smolvla_mujoco_bridge:$PYTHONPATH"
.venv-rl/bin/python -m unittest discover -s src/smolvla_policy_client/test -p test_ros_adapters.py -v
/usr/bin/python3 -m unittest discover -s src/smolvla_mujoco_bridge/test -p test_bridge_node.py -v
```

结果：适配器 **13/13 通过**；Bridge **15/15 通过**。有界样本测试特意淘汰 100 ms 旧样本，确认分位数只使用剩余 1/2/3 ms 样本，而整体最大值与超期计数仍保留；RTF 测试使用 50 步/2 秒，确认得到 0.25 而非按配置周期计算的 0.5。

运行限制与环境处理：`.venv-rl` 单独运行 Bridge 缺少 ROS Python 依赖，混入系统依赖还遇到 NumPy 2 与系统 cv2 ABI 不兼容；最终使用现有 `/usr/bin/python3`（NumPy 1.26.4）运行完整 Bridge 测试，未安装或改写依赖。沙箱禁止 DDS 本地套接字，按工具权限流程获准在沙箱外重跑 FakeScene 测试后通过。测试输出仍有已有的重复 ROS 节点名 rosout warning，无测试失败。

测试使用真实 ROS 消息类型与本地节点、FakeScene/FakePublisher 验证边界行为，不覆盖跨进程 DDS 投递质量、实际柔性体吞吐、GPU 争用或真机安全验收。
