# bridge 执行器修复与验证

## 实际修改

`src/smolvla_mujoco_bridge/smolvla_mujoco_bridge/bridge_node.py`：

- `create_bridge_executor()` 返回 `SingleThreadedExecutor`，正式 `main()` 使用这个入口。
- 仍由后台 `smolvla-bridge-ros` 线程处理 ROS，主线程负责物理和 viewer。
- `spin_bridge_executor()` 只处理正常 ROS context shutdown 的 `ExternalShutdownException`。
- 退出顺序为 executor.shutdown → join 后台线程 → destroy_node → 必要时关闭 context。

命令订阅和它们的 QoS 事件均保留。材料、软体子步、模型、RTC、图像新鲜度和推理超时门限未修改。

普通 `colcon build --packages-select smolvla_mujoco_bridge` 已完成；使用真实文件安装，未使用 symlink-install。源码和安装后的 bridge_node.py 已核对。

## 关键代码修改前后（可逐行核对）

以下保留真实的 executor import 和启动/退出代码，省略两版均相同的节点定义及其他 import。这些是代码片段，不是可单独执行的完整程序。工作区没有 Git 历史：修改前片段根据本轮修改前实际读取的代码记录保存；修改后片段直接从当前源码提取。它们不是虚构的 Git 提交快照。

- [修改前片段](../executor-fix-20260919/bridge-executor-before.txt)
- [修改后片段](../executor-fix-20260919/bridge-executor-after.txt)
- [统一 diff](../executor-fix-20260919/bridge-executor.diff)

### 修改前

```python
from rclpy.executors import MultiThreadedExecutor


def main() -> None:
    rclpy.init()
    node = MuJoCoFruitBridge()
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    thread = threading.Thread(target=executor.spin, name="smolvla-bridge-ros", daemon=True)
    thread.start()
    try:
        node.run()
    except KeyboardInterrupt:
        node.request_stop()
    finally:
        node.request_stop()
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
```

### 修改后

```python
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor


def create_bridge_executor() -> SingleThreadedExecutor:
    """Take commands on the spin thread before waiting for more ROS work.

    A pool handoff can leave unread subscription data waking its associated
    QoS waitables, spinning the Fast DDS wait set and starving physics of the
    GIL. Physics/viewer still run separately on the main thread.
    """
    return SingleThreadedExecutor()


def spin_bridge_executor(executor: SingleThreadedExecutor) -> None:
    """Treat context shutdown (including launch SIGINT) as normal termination."""
    try:
        executor.spin()
    except ExternalShutdownException:
        pass


def main() -> None:
    rclpy.init()
    node = MuJoCoFruitBridge()
    executor = create_bridge_executor()
    executor.add_node(node)
    thread = threading.Thread(target=spin_bridge_executor, args=(executor,),
                              name="smolvla-bridge-ros", daemon=True)
    thread.start()
    try:
        node.run()
    except KeyboardInterrupt:
        node.request_stop()
    finally:
        node.request_stop()
        executor.shutdown()
        thread.join()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
```

### 每处修改的意义

| 修改 | 解决什么 | 不代表什么 |
|---|---|---|
| MultiThreadedExecutor(2) → create_bridge_executor() 返回 SingleThreadedExecutor | ROS 回调直接在 spin 线程执行，避免排队等待 worker take 消息的窗口 | 没有把物理/渲染搬进 ROS 回调 |
| executor 构造单独封装 | 测试能检查实际选择的 executor 及执行线程；main 使用同一入口 | factory 本身不是性能优化 |
| spin_bridge_executor 捕获 ExternalShutdownException | 正常 context shutdown 不再输出后台线程 traceback | 不吞掉任意业务异常 |
| shutdown 后 thread.join，再 destroy_node | 先请求退出，再等待 ROS 线程退出，最后释放节点资源 | join 不是本次减少运行时长尾的原因 |

测试变化在 `src/smolvla_mujoco_bridge/test/test_bridge_node.py`：加入“ready task 在调用 spin 的线程内执行完成”和“进入 executor 执行后 context shutdown 能干净退出”的检查。第二项通过 executor task 设置进入事件；检查线程退出且没有异常。它不保证每次都恰好在 native wait 阻塞中触发 shutdown。

诊断工具 `scripts/flow_trace/trace_hooks.py` 也相应调整：显式 single/multi1/multi2 对照现在替换 factory；没有 override 环境变量时保持生产代码选择。该修改只为保留实验能力。

## 当前数据流架构：进程、线程与传输边界

以下图描述本次验证使用的 `simulation_policy.launch.py` + `observation_source=shared_memory` + JPEG 路径。它已经是多进程架构。图中是四个主要业务进程；实际还存在 multiprocessing Manager、资源跟踪和 ROS launch 等辅助进程，不能把图中的四个框当作系统全部 PID。

```mermaid
flowchart TB
    subgraph P1["进程 A：MuJoCo bridge，Python"]
        PH["主线程：读目标 → step → 状态发布 → RGB 渲染/发布；可选 viewer"]
        RX["后台 ROS 线程：SingleThreadedExecutor；接收关节/夹爪命令"]
        L["进程内 latest_action；短锁保护"]
        RX --> L --> PH
    end
    subgraph P2["进程 B：observation relay，C++"]
        DE["ROS 收图/JPEG 解码；接收关节与夹爪状态"]
        AS["双相机配对、状态组装与有效性检查"]
        DE --> AS
    end
    SH1["共享内存 1：最新观测；RGB 对 + 7D 状态 + generation + 时间戳"]
    subgraph P3["进程 C：policy client，Python"]
        CA["读取共享内存；检查观测新鲜度/时间偏差"]
        CT["controller：调度动作块、处理暂停恢复、提交推理请求"]
        TX["ROS 动作发布：关节目标 + 夹爪命令"]
        CA --> CT --> TX
        RO["后台 ROS executor；当前共享内存路径不通过它订阅 RGB"]
    end
    SH2["共享内存 2：最新推理请求；RGB 对 + state + request_id + sequence"]
    subgraph P4["进程 D：inference worker，Python spawn"]
        IN["取最新请求、预处理、RTC 上下文"]
        GPU["ONNX Runtime / TensorRT 调用 GPU"]
        OUT["动作 chunk + 请求/观测/计算时间戳"]
        IN --> GPU --> OUT
    end
    MQ["Manager 结果队列：有界，读取最新结果；另有启动/状态队列"]
    PH -->|"ROS / DDS：JPEG 图像与机器人状态"| DE
    AS -->|"flock 保护写入"| SH1
    SH1 -->|"mmap 读取一致快照"| CA
    CT -->|"非阻塞尝试发布请求"| SH2
    SH2 -->|"锁内复制新 sequence"| IN
    OUT --> MQ --> CT
    TX -->|"ROS / DDS：command topics"| RX
```

箭头表示数据方向，不表示所有阶段都串行运行。例如 worker 计算下一块动作时，controller 可以继续执行已有动作，bridge 同时推进物理。

### 一次闭环的数据如何流动

1. **命令进入仿真。** `RosActionBackend` 发布 JointTrajectory 和 Float32 两个 topic；bridge 的 ROS 回调校验并更新目标。物理主线程读取目标后推进场景。`latest_action` 是进程内共享数据，不是共享内存 IPC。关节和夹爪是两条消息，不能宣称它们组成了跨 topic 原子事务。
2. **仿真产生观测。** 主线程发布关节/夹爪状态，并按图像时限渲染两幅 RGB、JPEG 编码后发布。两幅图使用同一发布源时间戳配对；这个 stamp 不应理解为真实相机曝光时刻，也不是“所有状态与图像严格同时采样”的证明。
3. **C++ relay 组装观测。** 从 DDS 收到图像，解码为 RGB，配对两台相机，并结合最新有效机器人状态。它用跨进程锁更新共享内存 1，包含 readiness、generation 和时间字段。
4. **policy 读取并判断是否足够新。** `SharedMemoryObservationCache` 读取一致快照，检查图像年龄、图像间偏差及状态年龄/偏差。当前路径不需要 policy 再通过 Python RGB subscription 解码图片。
5. **向 worker 提交推理。** controller 经 SessionWorker/InferenceWorkerHandle，把 RGB、状态和请求标识复制进共享内存 2。写锁不可立即获得时返回未接受，后续控制周期可提交更新观测，避免父控制循环排队等待图像复制。
6. **worker 推理并回传。** 独立 spawn 子进程按 sequence 读取最新请求，处理 RTC 上下文，调用 GPU 推理，向有界 Manager 结果队列写入动作块。结果携带请求和计时时间戳；不是通过共享内存 1 原路返回。
7. **controller 执行动作块。** 领取结果并交给动作调度器，按控制时序通过 RosActionBackend 发布目标，闭环回到第 1 步。传感器恢复时使用时间界限过滤暂停前的结果。

图中的“共享内存 1/2”表示两条逻辑通信边界，不表示系统只有两个共享内存对象。worker mailbox 实际为两幅图像和状态分别创建三块 SharedMemory，另用共享标量和进程锁管理元数据。

两段共享内存用途不同，不能合并称为“全链路零复制”。当前实现中，relay 写 RGB、policy 读取快照、policy 写 worker mailbox、worker 读取 mailbox 都可能有明确复制；worker mailbox 源码中的 `np.copyto` 和 `.copy()` 就是证据。共享内存允许跨进程访问同一区域，但一致性、生命周期和是否复制由程序设计决定。参考：[Python 共享内存文档](https://docs.python.org/3.12/library/multiprocessing.shared_memory.html)。

### 数据流对应的代码入口

| 数据边界 | 代码入口 |
|---|---|
| bridge 接收动作、推进、发布 | `src/smolvla_mujoco_bridge/smolvla_mujoco_bridge/bridge_node.py`：`_on_trajectory`、`_on_gripper`、`_run_loop`、`_publish_images` |
| relay 收图、组装、写观测 | `src/smolvla_observation_relay/src/relay_node.cpp`：`on_image`、`write_snapshot`；`src/observation_shm.cpp`：共享内存写入 |
| policy 读取观测 | `src/smolvla_policy_client/smolvla_policy_client/shared_observation.py`：`SharedMemoryObservationCache` |
| 暂停恢复和结果过滤 | 同包 `policy_node.py`：`run_controller`；`recovery.py`：`SessionWorker` |
| 动作发布回 ROS | 同包 `ros_backend.py`：`RosActionBackend.step`、`_publish_joints`、`_publish_gripper` |
| controller 与 worker IPC | 原 gello 项目 `smolvla_edge_deploy/edge/inference_worker.py`：`SharedObservationMailbox`、`create_latest_mailboxes`、`start_inference_worker` |
| GPU 推理调用 | 同文件 `_worker_main` → runtime 的 `compute_action_chunk_full` |

## 为什么本次没有继续把 bridge 拆成多进程

### 多进程能够隔离这里的 GIL 竞争，但不自动消除空转

进程有独立地址空间；本机采用的常规 CPython 子进程拥有独立解释器和 GIL。把 ROS 通信与物理拆开，确实能够隔离这两个组件之间的同解释器锁竞争。这是有效的架构选择，不应以“Python 多进程没用”否定。Python multiprocessing 正是通过子进程绕过这种 GIL 并行限制的。参考：[Python multiprocessing 文档](https://docs.python.org/3.12/library/multiprocessing.html)。

但是，若 ROS 子进程保留原来的等待逻辑，空等待循环仍可能在那里消耗 CPU、延迟自身回调；只是物理不再共用它的 GIL。进程之间仍共享物理 CPU、内存带宽、GPU 及操作系统调度资源。因此隔离与修正无效工作是两个不同目标。

这次选择先修 executor，依据是：已用最小复现锁定触发条件；更换执行顺序保留了所有正常消息和 QoS 事件；安装后的两轮验证中暂停消失。没有做过“拆 bridge 多进程”的基准，不能宣称该方案一定更慢，也不能预测其收益数值。

### 拆进程会把共享对象问题变成通信协议问题

现在 ROS 回调用短锁更新 NumPy 目标，主线程读一次副本即可。拆开以后，至少需要设计：

| 新边界 | 需要约定的内容 |
|---|---|
| 命令 IPC | 最新目标、序号、产生/接收时间、过期处理、关节/夹爪一致性要求 |
| 状态/图像 IPC | 缓冲区归属、是否覆盖旧帧、复制/锁策略、各字段属于哪个时刻 |
| 进程生命周期 | 启动就绪、退出、单方崩溃检测、重启后的代次和旧消息失效 |
| MuJoCo 所有权 | 一个进程独占写 model/data；若渲染再分离，需要与模型匹配的完整渲染状态快照，不能只传 7 个关节值表示软体 |
| 实时行为 | 对端变慢时采用覆盖/丢弃还是排队；控制主循环是否会被 IPC 锁阻塞 |

两幅 640×480×3 的 uint8 图像共 `1,843,200 bytes`，约 1.84 MB（1.76 MiB）。按 30 对/秒计算，一个这样的未压缩数据通道约 55.3 MB/s 逻辑载荷。这不是实测带宽，也不证明内存带宽不足；它只是说明新边界应认真选择共享内存或压缩，而不是无界队列。共享内存设计得好可以控制成本，多进程并不必然产生昂贵序列化。

还有一个与本次 GIL 问题独立的事实：物理与渲染当前在同一主线程串行执行。仅把 ROS 搬走，不会把“10 ms 仿真要计算 16–20 ms”自动变成 10 ms；也不会让单条具有时间依赖的轨迹随意跨 worker 并行。

### 什么时候值得进一步拆？

以下需求出现并经测量确认时，继续拆分有充分理由：修复后仍有显著的 bridge 内 Python 同步长尾；要独立重启仿真或通信组件；要隔离渲染阻塞；或要支持更多场景/相机。若目标是多环境吞吐量，各环境独立运行多个仿真进程也很合理，但那不等价于降低单环境控制延迟。

一个可评估的后续方案如下。它是设计候选，尚未实现、没有性能结论：

```mermaid
flowchart LR
    C["policy client"] -->|"DDS 命令"| R["ROS 通信进程"]
    R -->|"有界最新命令 mailbox"| S["仿真进程：独占 MuJoCo；暂保留渲染"]
    S -->|"状态与图像共享内存；带序号/时间戳"| R
    R -->|"DDS 观测"| O["现有 C++ relay"]
    O -->|"现有观测共享内存"| C
```

候选方案仍需检查是否保留了不必要的图像中转。若未来让仿真直接写 relay 的观测协议，会改变现有 ROS 边界和组件职责，应作为另一项明确设计，不应在这次 executor 修复里顺手合并。

评估时应比较同等负载下的图像年龄、动作到物理生效延迟、P95/P99 长尾、CPU 占用和故障恢复行为；单看进程数量或总 FPS 不够。当前选择是保留已经存在的推理/relay 进程隔离，先消除已证明的空转，再用新数据决定是否增加进程边界。

## 为什么这个修改能解决已定位的问题

原来有三类线程参与：物理主线程、ROS 调度线程、ROS 工作线程。调度线程发现消息后，只把 handler 放入工作队列，然后马上继续等下一批事件。消息要等工作线程执行到 take 才从 reader 取走。

这段交接时间内，rclpy 已把订阅标为 pending 并排除出订阅等待列表，但订阅的独立 QoS event waitables 仍可能留在等待集。当前 Fast DDS 中间层用 reader 的共享状态触发等待，未取走的数据使它立即返回；按具体 QoS 类型检查又没有事件可执行。执行器因此重复构建等待集、调用 wait，产生空转。

GIL 是本机常规 CPython 的解释器锁，同一解释器的多个线程不能同时执行 Python 字节码。MuJoCo、NumPy 等原生调用可以释放 GIL，但返回 Python 时仍要重新取得它。空转调度线程不断参与锁竞争，因此仿真会出现“经过很久，线程实际 CPU 时间却很少”的停顿。已经捕获主线程 `execute_ufunc_loop → PyEval_RestoreThread → take_gil` 的原生栈。

单线程 executor 直接在 ROS 调度线程执行 handler，先取走消息、完成短回调，然后才进入下一次等待。它消除了线程池交接窗口，物理依旧在另一个线程运行。这也解释了为什么 MultiThreadedExecutor(num_threads=1) 没有解决问题：它仍保留调度线程到工作线程的交接。

这里只修正桥接节点触发该机制的方式，并未给系统 RMW 库打补丁。上游共享状态与等待项的协调仍可单独修复。

## 怎么排查出来的

1. 对物理、图像、共享内存、请求提交、GPU chunk、结果领取分别记录墙钟和线程 CPU。模型约 130 ms 稳定；极端物理推进 728 ms 只有 32 ms 线程 CPU，且没有自适应重算。
2. `/proc` 调度统计表明主线程排队等待 CPU 的时间很少，却频繁主动切换/等待同步；排除了简单的“CPU 核全忙”解释。
3. executor 内计数发现约 20 多万次 wait 只产生几百至一千多次 handler，大量空等待。
4. GDB 原生栈直接确认 GIL 获取等待；GDB 会暂停进程，因此那轮仅用于定位，未用于性能统计。
5. 真正的等待集快照确认 pending 订阅被排除，其 QoS waitables 仍在，timeout=-1 也立即返回。
6. 最小实验完全去掉 MuJoCo 和推理：无消息时 wait 20 ms；消息未 take 时约 1.5 μs 返回且无 QoS 事件 ready；take 后恢复 20 ms。系统 Python 也可复现。
7. 针对性对照：保留多线程但仅移除两个命令订阅的事件等待项，暂停也消失。这把机制进一步定位到关联事件等待，而非仅仅“线程太多”。该操作会失去事件通知，仅用于诊断。

详细原始证据、版本、源码入口及最小复现见 [EXECUTOR_ROOT_CAUSE_20260919.md](EXECUTOR_ROOT_CAUSE_20260919.md)。

## 从计算机系统与组成原理理解这次故障

### 1. 先分清硬件、操作系统、运行时和应用四层

| 层次 | 管理的东西 | 这次问题中的位置 |
|---|---|---|
| CPU / 计算机组成 | 核心、指令流水线、缓存、内存访问、原子操作 | 真正执行仿真计算、解释器代码和锁操作 |
| 操作系统 | 可运行线程、CPU 时间分配、阻塞与唤醒 | 决定哪个线程此刻得到 CPU；同步等待时可让线程睡眠 |
| CPython 运行时 | Python 对象、解释器状态、GIL | 得到 CPU 的线程仍要遵守解释器的互斥规则 |
| ROS / 应用 | 消息队列、等待集、回调及物理/图像顺序 | 此次空转的触发条件在这一层与 DDS 的交互中 |

CPU 不知道某段 Python 循环是“有用的仿真”还是“无效的等待集重建”，两者都是指令。操作系统通常也不会因为某线程对业务没有推进就自动停止调度它。必须由应用和中间件正确表达“没有可做的工作时应当阻塞”。

### 2. 计算时间公式为什么解释不了全部延迟

组成原理常用近似关系：

```text
线程实际占用 CPU 的时间 ≈ 执行指令数 × 平均 CPI / 时钟频率
一次函数的经过时间 ≈ 线程 CPU 时间 + 就绪排队时间 + 阻塞/未计入运行的时间
```

第二行是诊断用的概念分解，各测量时钟和采样边界不完全相同，不应强行要求逐纳秒相等。CPI 指每条指令平均所需周期。缓存未命中、流水线停顿等通常增加线程占用 CPU 时的周期消耗；线程因锁而睡眠，则可以消耗大量经过时间，却几乎不消耗该线程的 CPU 时间。

此前极端样本是 728 ms 经过时间、32 ms 线程 CPU。它说明仅提高本线程算术效率不足以解决该样本；剩余约 696 ms 不能直接命名为“磁盘 I/O”，也不能仅凭差值全部归给 GIL。需要进一步看运行队列、同步等待和调用栈。

如果这 32 ms 计算能够理想地降为 16 ms，而等待仍为 696 ms，总时间也只是从 728 ms 降到 712 ms。这是固定等待假设下的算术示例，说明应先优化主导项，不是对实际修改收益的预测。

### 3. 有空闲 CPU，线程为什么仍然不能继续？

应用线程可能正在运行，可能已经就绪但排队等 CPU，也可能因等待某个条件而阻塞。Linux 的 R 状态不能单独区分正在运行和就绪排队，所以我们额外读取 schedstat 的运行时间、runqueue 等待时间。

```mermaid
flowchart LR
    A[等待条件满足] --> B[就绪：有资格竞争 CPU]
    B -->|被调度| C[运行：执行指令]
    C -->|被抢占| B
    C -->|需要等待锁或条件| D[阻塞：暂时不能继续]
    D -->|被唤醒| B
```

这里还存在一个应用运行时层面的条件：线程要执行 Python 代码，通常必须持有本解释器的 GIL。CPU 核空闲不会自动让这个锁变成可用；线程被唤醒也不等于立刻获得 CPU，更不等于已经成功取得锁。

本机常规 CPython 3.12 要求操作解释器状态的线程持有 GIL；原生扩展可在不操作 Python 对象的计算期间释放它。`PyEval_SaveThread` 释放、`PyEval_RestoreThread` 恢复时重新获取。依据：[Python 3.12 C API 文档](https://docs.python.org/3.12/c-api/init.html#thread-state-and-the-global-interpreter-lock)。

因此“MuJoCo 用 C/C++ 实现”与“桥接主线程被 GIL 延迟”并不矛盾。本轮直接捕获的是 NumPy 运算返回后的 GIL 获取等待，不是说 MuJoCo 求解器内部每条指令都受 GIL 串行限制。

### 4. 锁最终怎样落实到硬件与内核？

锁状态通常表示为共享内存中的数据，需要原子操作和正确的内存顺序协调。硬件保证同步操作所需的一致性语义，不保证业务上的公平性或及时性。竞争可能引发缓存一致性交互，但本轮没有采集硬件计数器，不能声称缓存行争用或内存带宽是已测出的瓶颈。

Linux 的 futex 提供围绕用户态内存值的等待/唤醒机制：同步的无竞争路径可留在用户态，需要阻塞时才进入内核。它可用于实现多种锁和条件变量，因此看见 futex 本身不能确定在等 GIL。依据：[Linux futex 手册](https://man7.org/linux/man-pages/man2/futex.2.html)。

本次证据从“主线程经常在 futex 等待”推进到原生调用栈包含 `take_gil`，才把等待对象定位到解释器锁。调度线程同时处在 `drop_gil` 的同步路径。一个栈快照没有提供全部锁持有时间，因此仍不把所有长尾毫秒都归给同一个持锁者。

### 5. 等待事件与取走消息是两件事

“有消息可读”是一个持续状态。只安排将来执行读取回调，并不会立即清除这个状态；实际 take 才会消费消息。可以用电平触发的概念理解这种持续就绪，但这里并不是在声称 DDS 使用了某种特定硬件中断或 epoll 实现。

本机中间件的事件等待会检查 reader 的共享 StatusCondition，返回时再筛选具体事件类型；两者范围不同。于是 reader 的未读数据状态能让关联等待返回，但该次返回不一定对应某个 QoS 事件。依据：[rmw_fastrtps 8.4.3 等待实现](https://github.com/ros2/rmw_fastrtps/blob/8.4.3/rmw_fastrtps_shared_cpp/src/rmw_wait.cpp)。

下面是机制示意，不是原始源码的逐行展开：

```text
原执行器线程                    工作线程                     物理主线程
看到订阅 ready
标记 pending
提交 handler ────────────────> 等待调度/获取 GIL
进入下一轮 wait
订阅被排除，关联事件仍在
未读消息导致 wait 立即返回
检查后没有事件可执行
反复重建等待集、调用 wait                                    原生运算返回
不断参与 GIL 竞争                                           等待重新取得 GIL
                               终于 take 消息
共享状态消除，等待才恢复正常
```

这不是已经证明的永久死锁：系统仍会推进，消息最终可能被取走。更准确地说，是空转叠加同步竞争，造成很大的延迟长尾。“活锁”或“饥饿”也不宜无条件当作严格结论；本轮已证明的是空返回循环、GIL 等待和它们对性能的影响。

### 6. 为什么多线程反而慢，单线程却能保留并行？

并行执行的收益来自可同时推进的工作。若一个回调只需要很短时间更新目标，而线程池交接引入排队、唤醒和额外的同步窗口，这些开销可能大于收益。线程数量不是吞吐量的保证。

```text
修改后 ROS 后台线程：wait → 直接执行 handler → take → 更新目标 → 下一次 wait
物理主线程：        读取目标 → 物理推进 → 状态/图像发布 → 下一轮
独立推理进程：      读取观测 → GPU 推理 → 返回动作块
```

进程里的物理与 ROS 线程仍可交替运行，释放 GIL 的原生工作也仍有并行机会。推理进程有自己的解释器，不与 bridge 共用这把 GIL，但仍共享机器的 CPU、GPU 等物理资源。因此独立推理进程不能避免 bridge 自己内部的图像发布卡顿。

此次改善主要来自消除了产生大量无效工作与竞争的交接窗口，并非给 Python 增加了算力。Multi(1) 仍通过线程池提交，说明问题不是仅由“两个 worker 同时运行”造成。

### 7. 吞吐量、延迟和实时性为什么要分别看？

平均速度正常，偶发一次几百毫秒停顿也足以让 250 ms 图像新鲜度检查拒绝观测。因此必须看 P95、最大值、图像间隔和超时次数，而不能仅看模型平均耗时或总体 CPU 利用率。

对于同一请求，端到端延迟可分解为：

```text
观测到结果领取的时间
  = 提交时观测已经过去的时间
  + 提交到 worker 开始的等待
  + worker 计算时间
  + 计算完成到 controller 领取的等待
```

这是关键路径上的时间，不能把跨线程并行或嵌套的所有 span 直接相加。本轮模型耗时稳定，而观测老化和桥接长尾明显，说明该先查数据何时产生与送达。

修复后推进 10 ms 仿真仍通常需要 16–20 ms。若只考虑这段工作，模拟时间/墙钟时间约为 0.5–0.625；加上发布、渲染等串行工作还会更低。所以“零超时”和“达到 100 Hz 物理实时”是两个不同验收条件。本轮只对已定位空转及相关暂停做了修复和有限时长验证。

### 8. 遇到类似问题的排查顺序

| 观察 | 下一步看什么 | 不能直接得出的结论 |
|---|---|---|
| 经过时间长，线程 CPU 也长 | 热点函数、指令/缓存等计数、算法工作量 | CPU 忙不一定都在做有效业务计算 |
| 经过时间长，runqueue 时间长 | CPU 竞争、绑核、优先级等调度因素 | 不能仅凭机器平均利用率判断 |
| 经过时间长，线程 CPU 和 runqueue 都小 | 阻塞点、原生栈、锁/条件/GPU/I/O 等等待 | 不能直接叫磁盘 I/O bound |
| wait 频繁返回，完成工作很少 | 唤醒条件、就绪状态是否被消费、状态筛选是否一致 | wait 这个函数名不保证真的阻塞 |
| 换一种 executor 后改善 | 单变量对照、最小复现、与源码机制核对 | 改善本身还不是完整根因证明 |

本轮未获系统权限使用 perf，保留了这个测量边界。采用 `/proc` 计数、分层计时、侵入式 GDB 快照和最小复现，分别回答“慢在哪里”“在等什么”“什么条件触发”“改变该条件后会怎样”。

## 正式版本验证

先加入 executor 同线程执行和 context shutdown 测试，观察修复前失败；实现后 bridge/image/gripper 相关 21 项通过。代码审查无阻断项，按建议强化了进入 spin 的退出测试，复测通过。诊断 wrapper 的 2 项测试也通过。

第一轮：`docs/executor-fix-20260919/default-traced/`。没有 executor override，没有移除事件，只记录正式代码耗时。

- 实际控制窗口 89.99 秒，达到设置的 runtime_timeout，正常结束。
- 0 次 sensor pause，无 inference_timeout / sensor_recovery_timeout，bridge 存活。
- 物理推进 4892 次：P50/P95/max = 16.04/19.96/40.31 ms。
- RGB pair 2077 次：P50/P95/max = 2.08/5.72/7.35 ms。
- 模型 chunk 180 次：P50/P95/max = 132.28/134.63/137.52 ms。
- Trace 无丢失；bridge/policy 日志无 traceback，后台线程正常退出。

这里的 runtime_timeout 是测试预设的 90 秒运行上限，不是传感器或推理故障。

第二轮：`docs/executor-fix-20260919/default-no-trace/`。使用 `--no-trace` 禁用 Python 注入和 C++ span 缓存，仍保留正常 timing 日志及外部 /proc、GPU 采样。再次完成设定的 90 秒运行：0 次 sensor pause，无 inference_timeout / sensor_recovery_timeout，bridge 存活，两个日志均无 traceback 或进程异常死亡；未生成 spans 目录。两轮是独立的 90 秒运行，不是一次连续 180 秒。

安装后的 bridge_node.py 与源码字节一致，SHA256 核对记录见 `executor-fix-20260919/installed-source.json`。

## 使用与边界

重新启动终端 A 的 bridge 和终端 B 的策略即可加载已经构建的代码；已运行进程不会自动替换内存中的 Python 模块。原启动参数保持有效，可先重新 source 工作区环境：

```bash
cd /home/kaly-guo/CodeSpcae/smolvla_ros2_ws
source /opt/ros/jazzy/setup.bash
source install/setup.bash
ros2 launch smolvla_mujoco_bridge mujoco_bridge.launch.py \
  viewer:=true image_transport:=jpeg jpeg_quality:=95 \
  banana_model:=ycb_soft timing_log_period_s:=1.0
```

测试为无窗口仿真，没有验证 GUI 下所有负载，也没有宣称香蕉已经成功抓起。推进 10 ms 仿真通常仍需约 16–20 ms，实时性与抓取效果是后续独立验证项。

审查还指出原有异常传播限制：如果 ROS 回调出现非 shutdown 的未知异常，后台线程可能退出而主循环仍保持旧目标。本轮没有扩大异常捕获范围来掩盖此类错误；这属于后续故障处理工作，不是本次空转触发条件。
