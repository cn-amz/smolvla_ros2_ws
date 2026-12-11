# 交接：BC同种子控制已补齐、完整封存（2026-10-07）

前次运行交接 `HANDOVER_20261007_BC_MATCHED_A800.md` 描述启动时状态；本文件补充最终完成状态，不覆盖前次证据。

BC43/44各100次optimizer更新、各50回合开发噪声评测均完成，400次示范抽样、有效步权重与Torch/CUDA/demo RNG终态和同seed FPO匹配。旧原模型/BC42/FPO42/43/44采用封存250回合，加本次100回合，共七模型350回合。全部physics_error=0，四个新guard通过完整60秒退出观察。

最终成功数/50：原模型30、BC42=27、FPO42=29、BC43=22、FPO43=34、BC44=36、FPO44=37。三seed均值BC56.7%、FPO66.7%，同seed差+4/+24/+2个百分点，改善主要集中43。固定场景开发噪声不是独立场景或实机评测。

训练/评测/分析在20:09完成，随后封存进程消失，退出原因未明确。仅CPU封存恢复为用户级临时服务，20:47:34退出0；无GPU重跑或物理阈值变化。恢复记录在 `evidence/20261007-bc-closure-recovery`。原pipeline和launcher不得再次运行；封存后禁止添加日志或bytecode。

本次新实验manifest SHA256必须为 `e7a1782164c2fa396ed17a56b60e0fa82b1a23fd4e68ed13a6e4e496324050c0`，12099文件/3352905980字节。旧完整实验manifest仍为 `8fcf4b99fabf2d4dd0fc8696fa2c550aefcd26fe4f53b3687ececf68a914e56b`。

[完整报告](evidence/20261007-bc-matched-seeds/REPORT.md) · [图](evidence/20261007-bc-matched-seeds/comparison-final.png) · [最终清单](evidence/20261007-bc-matched-seeds/completion-manifest.json) · [中断与恢复报告](evidence/20261007-bc-closure-recovery/REPORT.md)

A800设计仍在 `evidence/20261007-a800-preparation/PROPOSAL.md`，尚未实施新多轮训练器或启动服务器GPU。用户确认1–2张卡为数量、首版抬升保持任务；具体卡号仍待确认。MuJoCo本机库要求glibc2.38而服务器为2.35，需要固定源commit/补丁并同时重编native和bindings、再做物理回归。原模型任务数据训练历史已按实际日志核对：6维阶段4epoch、后续7维夹爪阶段再4epoch，合计约8，证据为准备目录 `training-epoch-verification.json`。
