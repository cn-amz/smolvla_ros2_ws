# BC 同种子控制补齐与 A800 准备交接（2026-10-07）

这是在运行任务的交接，最终结果以新实验的 `completion-manifest.json` 与 `REPORT.md` 为准。不要把本文件的启动状态当作评测完成。

## 已授权任务与入口

用户要求补齐训练对照，并讨论进一步在 A800 上训练。当前本机任务为 BC seed43、44 各100次 optimizer 更新，每模型随后评测开发噪声101–150共50回合。原模型、BC42、FPO42/43/44的旧250回合采用封存证据，旧模型和旧报告不覆盖。

新目录：[`evidence/20261007-bc-matched-seeds`](evidence/20261007-bc-matched-seeds/PROTOCOL.md)。独立代码复核 GO，无 Critical/Important，17项CPU测试通过。2026-10-07 19:00:24 启动 `launch.py`，launcher PID231452、supervisor PID231459；工具 session74448。入口已经启动，**不得再次启动或删除 launch/pipeline 标志来重跑**。

实时状态：[pipeline.json](evidence/20261007-bc-matched-seeds/pipeline.json)。2026-10-07本轮检查时，BC43/44真实训练均 complete100，frozen_unchanged/trainable_changed/input_sources_unchanged均为true。BC43同种子400次示范抽样与保存的Torch/CUDA/demo RNG匹配通过，guard sampled峰3467MiB，60秒退出观察通过。BC44及评测完成状态须继续读取实时文件确认。

监督链依次完成：旧证据fresh rehash → BC43及guard → BC44及guard → eval-bc43共50回合及guard → eval-bc44共50回合及guard → 七模型CPU分析 → 独立CPU封存。所有新GPU阶段串行、全卡采样预算6144MiB、原trainer allocator5120MiB；有任何失败就保留证据并停止，没有自动重试或自动长训练。最终封存输出在 `/tmp/smolvla-bc-controls-finalization-20261007.log`；launcher输出不能重定向进本实验目录。

## 不变约束与旧证据

物理仍为trilinear/arm_bias/legacy/trilinear_v1，J三个阈值均.5；成功为底部3cm、双侧接触、无桌面接触且保持2s，最多30s仿真。所有物理保护保留；model_limit与physics_error分开。没有实机、reset GPU、驱动/电源修改或清理无关进程。2001–2050继续封存，不用于调参。

旧完整实验目录 `20261007-eval50-fpo-dual` manifest SHA256必须为 `8fcf4b99fabf2d4dd0fc8696fa2c550aefcd26fe4f53b3687ececf68a914e56b`。采用前已重新核验31367个证据文件及关联输入/源码；新pipeline会再次核验，封存前还会验证祖先。旧成功数/50为original30、BC42=27、FPO42=29、FPO43=34、FPO44=37，不能单取44宣称稳定收益。此次新增BC43/44用于排除继续BC与训练随机性混杂。

运行中以及封存后，读取旧/新模块时设置 `PYTHONDONTWRITEBYTECODE=1`，避免添加缓存文件。启动后不要改新目录冻结的Python源文件。封存后不要往证据目录写任何文件。

## A800 已确认信息和讨论稿

用户确认可分配**1–2张卡（卡的数量，不是编号）**，首版沿用抬升保持任务，先稳定多轮训练。具体编号仍待用户回复；不得把GPU0/1显存低理解为独占授权。

SSH为用户已建立的mux：`/tmp/smolvla-a800.sock`，目标 `ubuntu@10.9.198.55:6162`。没有保存或读取密码。只读盘点见 [`server-inventory.json`](evidence/20261007-a800-preparation/server-inventory.json)。服务器原checkpoint权重SHA与本机完全一致；6张80GB A800，GPU0/1均有已有计算进程，GPU2–5满负载。nvidia-smi PID在SSH容器内不可见，资源管理须按GPU UUID并清理本任务自己的进程组。

迁移的确定兼容问题：本机补丁MuJoCo需要GLIBC2.38，服务端glibc2.35，不能直接复制该库/venv。原补丁源码、sdist及构建脚本仍在本机；须在隔离服务器目录重编native library和Python bindings，再跑物理回归。只读ABI及来源审计在准备目录。未升级系统glibc、未修改原训练环境、未启动服务器GPU任务。

[`PROPOSAL.md`](evidence/20261007-a800-preparation/PROPOSAL.md) 是讨论稿：单卡更新复现 → 仿真迁移 → 5轮试运行，每轮16个新训练回合、最多100更新、在线抽样预算至多4倍本轮决策数 → 阶段评测 → 再决定20–50轮与三训练种子。50轮指RL采集更新外循环，不是示范50 epochs。先复现FP32/lr1e-6/batch4/lambdaBC1/K1；CFM缓存绑定每轮实际采集策略，不能永远复用原模型572条决策。第二张卡用于评测或另一个种子，首版不用DDP。

服务器新多轮入口未实施，具体设计应与用户讨论后形成实施计划。本机自动监督与分析继续运行，不依赖这一步讨论。
