# ROS 执行器空转与仿真停顿：机制排查

阶段说明：本文记录修复前的机制诊断，因此下文的“默认 Multi(2)”和“未修改生产代码”均指当时状态。后续已将正式 bridge 切换为 SingleThreadedExecutor，并增加退出线程收尾；最终验证见 [EXECUTOR_FIX_20260919.md](EXECUTOR_FIX_20260919.md)。

## 结论与范围

本轮将此前“多线程执行器与仿真相互干扰”的判断推进到可独立复现的机制：本机 rclpy + rmw_fastrtps 组合中，订阅已被调度、暂时退出订阅等待列表，但其关联 QoS 事件仍参与等待。当消息尚未取走时，这些事件关联的 DDS 状态使等待立即返回，却没有可执行的 QoS 事件。执行器重建等待集并重复等待，形成空转。原生栈直接捕获仿真主线程在 NumPy 返回后重新获取 GIL 的等待，以及 executor 在线程释放 GIL 路径中的同步。

证据包括真实流程计数、真实等待集状态、原生线程栈、完全没有 MuJoCo/推理的最小复现，以及保留多线程只去掉命令订阅事件等待项的针对性对照。比单纯更换执行器的对照更能区分机制。

这解释的是当前图像停顿、sensor pause 和相关超时的一条已复现原因链；不等于此前所有四面体翻转、所有超时、抓取失败都由此造成。未验证抓取成功，也未达到 100 Hz 物理实时性。默认 bridge、材料、推理和系统 ROS 库均未修改。

## 主要调度代码

下面的行号已按当前工作区（2026-10-07）重新核对。注意：本报告记录的是 2026-09-19 的 MultiThreadedExecutor 诊断复现；当前 bridge 已经修复为 SingleThreadedExecutor。因此表中 bridge 行号指向当前修复后的代码，历史 Multi(2) 行为由下文的实验记录和诊断产物说明。

| 职责 | 当前代码位置 | 对应内容 |
|---|---|---|
| bridge 执行器与线程分工 | `src/smolvla_mujoco_bridge/smolvla_mujoco_bridge/bridge_node.py:420`、`:438` | `create_bridge_executor()` 返回单线程执行器；`main()` 在 ROS 线程 spin，主线程运行 `node.run()` |
| 物理、图像与显示顺序 | 同文件 `:279` | `_run_loop()` 在同一循环中 step（`:299`）、发布状态（`:302`）、渲染并发布图像（`:312`、`:315`）、更新 viewer（`:327`） |
| 接收动作 | 同文件 `:230`、`:256`、`:268` | 两个 command subscription 分别进入 joint trajectory 和 gripper 回调；回调更新 latest action，不直接执行物理 |
| 创建回调 handler | `/opt/ros/jazzy/lib/python3.12/site-packages/rclpy/executors.py:559` | `_make_handler()` 在 `:573` 设置 `_executor_event=True`；handler 在 `:584` 取消息，随后在 `:587` 清除标记 |
| 筛选订阅和 waitables | 同文件 `:614`、`:623`、`:778` | `can_execute()` 检查 entity 标记；`_wait_for_ready_callbacks()` 分别收集 subscriptions（`:682`）和 waitables（`:687`），等待后用 `wt.is_ready()` 检查事件（`:800`） |
| 单线程与多线程派发 | 同文件 `:892`、`:948` | 单线程在 `:913` 直接调用 handler；多线程在 `:999` 提交线程池 |
| policy 进程入口 | `src/smolvla_policy_client/smolvla_policy_client/policy_node.py:73`、`:470` | executor factory 返回 SingleThreadedExecutor；ROS 后台线程和 controller 分开运行 |
| 控制与动作调度 | `/home/kaly-guo/CodeSpcae/gello_teleop/smolvla_edge_deploy/edge/controller.py:87` | `run()` 获取状态/观测、提交/领取结果并维护动作执行 |
| 独立推理进程 | `/home/kaly-guo/CodeSpcae/gello_teleop/smolvla_edge_deploy/edge/inference_worker.py:267`、`:422`、`:427` | `_worker_main()` 执行推理；`submit()` 发布请求，`take_result()` 领取结果 |
| C++ 图像中继 | `src/smolvla_observation_relay/src/relay_node.cpp:137`、`:199`、`:276`、`:346` | 创建订阅、接收/组装图像、写共享内存，以及 executor 入口 |

### 核心代码摘录

以下摘录来自上表的当前代码位置。它们帮助对照机制；历史 Multi(2) 版本与当前修复后的 bridge 不同。

bridge 的物理和图像工作在同一个循环里（`bridge_node.py:299-315`，省略计时记录）：

```python
self._scene.step(action)
self._publish_state(self._scene.state())
if now_ns >= next_image_ns:
    images = self._scene.rgb_pair()
    self._publish_images(*images)
```

当前 bridge 使用单线程 ROS executor，但 ROS spin 和物理循环仍分属两个线程（`bridge_node.py:420-447`，省略初始化细节）：

```python
def create_bridge_executor() -> SingleThreadedExecutor:
    return SingleThreadedExecutor()

executor = create_bridge_executor()
executor.add_node(node)
thread = threading.Thread(target=spin_bridge_executor, args=(executor,),
                          name="smolvla-bridge-ros", daemon=True)
thread.start()
try:
    node.run()
```

`rclpy` 先把实体标为已派发（`executors.py:572-573`）：

```python
entity._executor_event = True
```

handler 真正开始运行后才取消息并清除标记（`executors.py:581-588`）：

```python
call_coroutine = take_from_wait_list(entity)
entity._executor_event = False
```

下一轮等待时，订阅和 waitable 是两类独立实体：订阅通过 `can_execute()` 筛选，waitables 另行收集并加入等待集；返回后再逐个检查事件是否真的 ready（`executors.py:614-621`、`:681-687`、`:774-800`，省略其他实体类型）：

```python
return not entity._executor_event and entity.callback_group.can_execute(entity)

subscriptions.extend(filter(self.can_execute, node.subscriptions))
waitables.extend(filter(self.can_execute, node.waitables))
...
for waitable in waitables:
    waitable.add_to_wait_set(wait_set)
wait_set.wait(timeout_nsec)
...
if wt in waitables and wt.is_ready(wait_set):
    ...
```

单线程 executor 直接运行 handler（`executors.py:913`）：

```python
handler()
```

多线程 executor 把 handler 交给线程池（`executors.py:999`）：

```python
self._executor.submit(handler)
```

## 机制链

先看整体时序：关键窗口是“订阅已交给 worker，但消息还没被取走”。这时下一轮等待集排除了订阅本身，却仍包含相关 QoS 事件。

```mermaid
flowchart TD
    A[命令消息到达 DDS reader] --> B[executor 发现订阅 ready]
    B --> C[标记订阅 pending，并提交 handler 到线程池]
    C --> D[executor 开始构建下一轮等待集]
    D --> E[排除 pending 订阅，但仍加入关联 QoS 事件]
    E --> F[未读消息触发 reader 共享状态，rmw_wait 提前返回]
    F --> G{对应 QoS 事件是否 ready？}
    G -->|否| H[本轮没有可执行回调，立即重建等待集]
    H --> I[重复空等待，消耗 CPU 并频繁交接 GIL]
    I --> J[仿真线程和取消息 worker 争用 GIL]
    J --> K[物理更新与图像发布变慢]
    K --> L[观测变旧，policy 触发 sensor pause 或 timeout]
    H --> M{worker 是否已取走消息？}
    C -. 并行执行 .-> N[worker 获得 GIL 并取走消息]
    N --> M
    M -->|否| D
    M -->|是| O[未读状态消失，executor 恢复正常等待]
    G -->|是| P[执行就绪的 QoS 事件回调]
```

可以把它理解为一次“交接时序”问题：executor 已把订阅交给 worker，却在 worker 取消息前继续等待；遗留的 QoS 等待项因此让等待立刻返回，但又没有真正就绪的事件可执行。单线程 executor 会先取走消息再进入下一次等待，从而避开这个窗口。

1. 命令消息进入 DDS reader。executor 发现订阅 ready，创建 handler，把该订阅标为 pending，然后提交线程池。
2. 在线程池真正开始并取走消息之前，executor 继续构建下一次等待集。订阅自身因 pending 被排除，但其 QoS 事件对象没有这个 pending 标记，仍可被纳入。
3. rmw_fastrtps 8.4.3 的事件检查使用 reader 的共享 StatusCondition，既用于提前跳过阻塞，也用于附加等待条件。未读数据能使共享状态触发；随后按具体 QoS event type 筛选时，却没有对应事件 ready。
4. 因此等待可以在无限 timeout 下立即返回、没有可执行回调，rclpy 再次构建等待集。直到 worker 成功取走消息，这个条件才消失。
5. 反复循环消耗 Python CPU，并频繁释放/重新获取 GIL，影响同进程的仿真线程和取消息 worker。仿真中的 NumPy/MuJoCo 原生调用并不能免除返回 Python 时重新获取 GIL 的需要。
6. 图像与物理在同一主循环，图像因此变旧；policy 的新鲜度保护暂停或最终停止。

第 3 步的 DDS 位级解释来自与已安装版本一致的源代码及下面的消息有无对照，并非通过直接读取生产进程中每个 DDS status bit 得出。没有内核级锁持有时间全量记录，不能给每一毫秒等待分摊原因；但空等待触发条件和 GIL 等待均已有直接实验依据。

版本：rclpy `7.1.9-1noble.20260126.174822`；rmw_fastrtps_shared_cpp/cpp `8.4.3`；Fast DDS `2.14.5`。

原始参考：

- [rmw_fastrtps 8.4.3 rmw_wait.cpp](https://github.com/ros2/rmw_fastrtps/blob/8.4.3/rmw_fastrtps_shared_cpp/src/rmw_wait.cpp)：61–70 检查事件共享状态，168–175 添加状态条件，248–275 按事件类型过滤。
- [rclpy WaitSet 实现](https://github.com/ros2/rclpy/blob/jazzy/rclpy/src/rclpy/wait_set.cpp)：WaitSet::wait 在 rcl_wait 期间释放 GIL，返回时重新获取；本地原生栈也显示此释放/恢复路径。

## 最小复现：没有 MuJoCo，也没有推理

脚本 `scripts/probe_event_only_waitset.py`。同一个节点创建 publisher/subscription，只把订阅的默认 QoS event handlers 加入等待集，不把 subscription 本身加入。这模拟“订阅已调度、等待 worker take”的窗口。每次调用请求等待 20 ms。

| 阶段 | 仿真 Python 的平均等待 | 系统 Python 的平均等待 | 就绪 QoS 事件 |
|---|---:|---:|---:|
| 发布消息前 | 20.086 ms | 20.121 ms | 0 |
| 发布一条消息但尚未 take | 0.001459 ms | 0.002176 ms | 0 |
| take 掉同一条消息后 | 20.098 ms | 20.128 ms | 0 |

中间阶段各重复 20 次；前后各 5 次。消息值 42.0 已实际取出。结果分别在 `executor-rootcause-20260919/minimal-waitset.json` 和 `minimal-waitset-system-python.json`。系统 Python 也能复现，所以该空等待现象不依赖 Conda、软体模型或 TensorRT。

```bash
source /opt/ros/jazzy/setup.bash
ROS_DOMAIN_ID=87 .venv-mujoco313/bin/python scripts/probe_event_only_waitset.py \
  --output /tmp/event-only-waitset.json
```

## 全流程对照

每组控制窗口约 20 秒，无 GUI，隔离 ROS domain 86；模型、动作算法、阈值、材料相同。在线策略会随时间变化，因此不是相同动作录像。计数覆盖 bridge 整个生命周期（包括等待模型启动），物理 P95 仅统计控制窗口；不直接把总计数除以 20 当作精确频率。所有非原生栈组均正常达到设定 runtime_timeout，bridge 存活。

| 组别 | WaitSet.wait 次数 | 创建 handler 次数 | 物理 P95 | sensor pause |
|---|---:|---:|---:|---:|
| 默认 Multi(2)，初始计数 | 236732 | 1406 | 217.7 ms | 25 |
| 默认 Multi(2)，详细计数复测 | 205126 | 587 | 410.9 ms | 41 |
| Multi(1)，仍使用线程池 | 199793 | 822 | 309.4 ms | 33 |
| SingleThreadedExecutor | 4344 | 3977 | 21.9 ms | 0 |
| 保留 Multi(2)，只移除两个命令订阅的 QoS waitables | 6518 | 3982 | 23.0 ms | 0 |

初始默认组尚未加入 is_ready 的详细计数，其余组有；详细探针也会增加忙循环开销。因此不把两次默认组绝对差值解释为性能变化，但结论在两组一致。Multi(1) 仍有约 20 万次等待，而 3196672 次 event is_ready 检查全部 false。移除命令事件对照仍保留消息订阅与回调，仅诊断用；会失去相应 QoS 事件通知，不作为推荐生产修改。

对应目录：`default`、`default-detail`、`multi1`、`single`、`no-command-events`。`comparison.json` 汇总统计，各目录含原始 spans、executor-counters、proc、日志、analysis 和 timeline。

真实等待集快照 `default-detail/spans/wait-samples.json` 捕获：

- joint_trajectory 的 pending=True、group_active=False；
- 当前 included subscriptions 只剩 gripper；
- 两个命令订阅各自的 incompatible_qos/incompatible_type 事件仍在等待集；
- timeout_ns=-1，但本次调用不足 100 μs 返回。

这吻合最小复现所模拟的窗口，而非假定 executor 在进行显式零超时轮询。

## 原生栈和系统调度证据

`native/native-0.txt`，PID 53245：

- 仿真主线程 LWP 53245：`array_subtract → execute_ufunc_loop → PyEval_RestoreThread → take_gil → pthread_cond_timedwait`。
- executor LWP 53348：`_rclpy_pybind11 → PyEval_SaveThread → drop_gil → pthread_cond_signal`。
- 一个 worker LWP 53616 同样在 take_gil，另一个 worker 在队列等待。

这是直接的 GIL 路径证据，不再只是“futex 可能是 GIL”。快照只说明该时刻的等待，不能单独证明整个运行中 GIL 持有者分布。结合空转计数、真实 pending 状态和针对性对照，支持上述机制链。

GDB 附加会暂停整个 bridge；本次只来得及取得一个快照，随后 policy sensor_recovery_timeout。该超时受调试器干扰，明确排除出性能对照。未使用该组延迟判断生产性能。

perf_event_paranoid=4 导致 perf 被系统拒绝；没有修改系统设置。原生调试仅由本轮 profiler 的后代 GDB 附加到本轮 bridge，诊断进程通过 PR_SET_PTRACER 指定该祖先进程；未开放到任意调试器。此前及本轮 /proc schedstat 显示 runqueue 时间远小于丢失时间，不能用“CPU 核全忙”解释长尾。

## 修复依据与后续

针对当前桥接节点，SingleThreadedExecutor 在后台直接取消息并执行很短的动作回调，再进入下一次等待，避免这个线程池交接窗口，并保留默认 QoS 事件通知。它不把物理和 ROS 合并成一个线程。这解释了为什么单线程方案有效，而 Multi(1) 无效。

更底层的处理是修正 pending subscription 与关联 event waitables 的协调，或在 RMW 层避免无关 reader 状态导致空等待；需要独立上游回归验证，不在本轮直接改系统库。仅缩短 GIL switch interval、加入 sleep 或放宽传感器超时不能消除这个触发条件。

本轮仅新增/扩展诊断脚本。正式更改 bridge 默认执行器后，仍需普通 colcon 构建、无诊断注入的运行验证和带窗口抓取验证。本轮没有宣称已经完成该生产修改。

## 诊断工具与验证

- `scripts/flow_trace/executor_probe.py`：分秒/线程聚合 wait、ready、submit、take、guard trigger；采集 pending 等待集样本。
- `scripts/profile_softbody_flow.py --native-samples 1`：侵入式原生栈采集，仅定位等待点。
- `SMOLVLA_TRACE_EXECUTOR_DETAIL=1` 开启以上计数。
- `SMOLVLA_TRACE_BRIDGE_EXECUTOR=single` / `multi1` 切换诊断执行器。
- `SMOLVLA_TRACE_REMOVE_COMMAND_EVENTS=1` 仅用于本报告的机制对照。
- `scripts/flow_trace/test_trace_hooks.py` 两项测试通过：计时包装和计数包装保持返回值/异常，sleep 的墙钟/线程 CPU 可区分；相关脚本 py_compile 通过。
- 源文件 SHA256 保存于 `executor-rootcause-20260919/source-sha256.json`。
