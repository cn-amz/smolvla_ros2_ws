# 训练种子与验证路径修复

> 报告阅读版。日志、模型、轨迹及原始记录见[实验目录](../../../../experiments/rl-optimization-20260926)；[原始正文](../../../../experiments/rl-optimization-20260926/train-seed-report.md)。

日期：2026-09-26。完成训练任务的代码与CPU回归；未启动GPU物理训练，未产生新的策略成功率或收敛结论。

## 修改

- `rl/banana_residual/env.py` 增加可选 `base_seed_pool`。未配置时仍使用 `base_seed=0`；配置后仅通过 Gymnasium `env.np_random` 选择每回合的基座噪声种子。输入按顺序复制为不可变 tuple，要求非空、唯一、非负整数，拒绝 bool、浮点数和字符串；允许显式关闭池。
- `options.base_seed` 优先，显式种子不抽取池的随机数。reset info、step info 和 transition JSONL 记录实际 `base_seed`。74维观测、奖励、物理参数和默认运行协议保持兼容。
- `scripts/train_residual_ppo.py` 在启动物理worker前校验种子分区，并校验只支持 `n_envs=1`。环境和验证配置不会传入 PPO 构造函数。预检与 `check_env` 完成后才启用训练池，两项预检显式固定 `options={'base_seed':0}`。复用预检额外核对新种子工具的源文件哈希。
- 保存重载检查保留，包括优化器恢复与归一化恢复；动作一致性探针显式使用 seed 0。新配置的训练后验证依次 `env.reset(options={'base_seed':...})`，以冻结的 `VecNormalize.normalize_obs` 处理观测，再直接调用 raw env.step。这样每个验证种子只重置一次，不触发 `DummyVecEnv` 的自动重置。
- 旧配置仍以 `[0,0]` 重复检查确定性，并明确标记 `repeated_seed_determinism_check`。新配置标记 `held_out_base_seeds`，不把不同种子的轨迹相同与否作为重复性结论。物理、基础设施异常继续向上抛出并使训练报告失败，没有跳过异常 transition。

## 新试验配置

文件：`rl/configs/residual_ppo_8192_multiseed_contact_guard.json`。

| 参数 | 设置 |
| --- | --- |
| 训练基座噪声种子 | 0–15 |
| 训练后验证 | 101–108，每个只运行一次 |
| 建议为下一阶段预留的最终集 | 2001–2050，本脚本不自动运行 |
| PPO初始化种子 | 42 |
| 步数 / rollout | 8192 / 512 |
| gamma / GAE lambda | 0.99 / 0.95 |
| 残差增益 / 接触保护 | 0.2 / true |
| 其余PPO参数 | 与原 contact_guard 配置相同 |

三个种子分区强制互斥，最终集也不能包含预检和重载探针使用的0。1001–1050已被用作诊断benchmark，因此本轮不再称其为封存最终集。2001–2050是下一阶段的建议分区，不声称从未被其他外部任务使用。

该改动属于固定场景下的基座采样噪声鲁棒性试验，不是质量、位置、摩擦等场景随机化。种子为有放回采样，8192步不保证每个训练种子都出现；transition日志用于审计实际覆盖。要作干净的种子池消融，单种子对照也应使用相同8192步预算、同一代码和同一验证集。8个验证回合适合筛选，不是充分的最终统计验收。

## 验证证据

使用 test-driven-development 与 verification-before-completion 工作流。先写回归，观察旧行为失败，再实现修复：

- `train-seed-env-red.txt`：旧环境缺失种子信息、没有池采样/校验、把 bool 当整数，产生18个失败（含子用例）；实现后环境12项测试全部通过。
- `train-seed-training-red.txt`：训练尚未提供配置验证与显式逐种子评估，产生22个失败（含子用例）。
- `train-seed-config-red.txt`：补充单worker配置约束与最终集排除探针种子0，先观察6个失败，再修复。
- `train-seed-rl-pytest.txt`：完整 `rl/tests`，**77 passed in 6.63s**。覆盖真实 Gym reset/step、池采样可复现性、显式覆盖不消耗RNG、实际seed日志、无效输入、分区隔离、旧配置兼容、raw reset次数以及真实 VecNormalize 的统计量冻结。
- 对4个配置运行 `prepare_training_config`，再通过 `inspect.signature(PPO).bind(...)` 核对所有过滤后的构造参数；全部可绑定。原3个配置保持训练 `[0]` /重复验证 `[0,0]`，新配置绑定所述分区。

重现完整RL测试：

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MPLCONFIGDIR=/tmp/smolvla-matplotlib XDG_CACHE_HOME=/tmp/smolvla-cache .venv-rl/bin/python -c 'import sys; sys.path.append("/home/kaly-guo/anaconda3/lib/python3.12/site-packages"); import pytest; sys.exit(pytest.main(["rl/tests", "-q", "--import-mode=importlib"]))'
```

最初直接 `unittest discover` 导入 `test_deadline_ipc`、`test_eval_precision`、`test_storage_bounds` 时，因为 `.venv-rl` 未安装 pytest 而失败；完整日志保存在 `train-seed-unittest-environment-errors.txt`。上述最终命令仅把已有base环境的pytest追加到搜索路径末尾，保留 `.venv-rl` 自己的 numpy、gym 和 CPU torch，随后完整RL测试通过。没有安装或升级依赖。

后续仍需在GPU物理worker可用的环境执行固定seed预检、新配置训练、保存重载及8个独立验证种子，才能评价学习效果。原有checkpoint未覆盖，历史实验未修改。
