# SDD ledger — plan: docs/superpowers/plans/2026-10-06-direct-finetune.md

Spec已读取。用户授权本机执行，需先证明显存容量，禁止旧实验覆盖/物理保护弱化。

Ruling: 当前git rev-parse无法识别工作树，使用独立新文件与evidence快照，不初始化或修改Git — 保留原工作空间 — 无自动commit/worktree隔离。

Pre-flight: Task2采完整normalized50x32/RTC/history/reward durations给Task4/5；Task3/5只存trainable张量，Task6严格覆盖同原模型可训练键；所有GPU阶段经原guard串行和60秒退出观察。

Ruling: 使用无critic的MC+跨轨迹同时间LOO baseline，降低小样本critic拟合与显存复杂性；特权量仅reward/termination — 初次直接微调需清楚归因 — 方差可能高，短试验不宣称收敛。

Ruling: 新FPO与三组对照改为每决策独立噪声，并先重复旧固定noise验证 — 条件on-policy采样成立所需 — 与旧37.5%不能混作同一协议结果。

Task 1: complete — 10项objective/training tests已观察缺实现失败→实现后全部通过；analysis gate另3项同样红→绿。涵盖ratio符号/clip/padding/MC durations/LOO/model_limit优先级/overlay校验。

Task 2: complete — 新PyTorch-only物理IPC入口；legacy-fixed 101/105完整动作SHA逐位一致，outcome一致。repeat guard passed，总GPU2572MiB，退出观察60.000秒，Xid0，无自有进程/后代残留。

Task 3: complete — 100个实际AdamW updates（batch1累积4），梯度381.016MiB、Adam状态762.032MiB、Torch峰值3301.801MiB，全GPU采样3467MiB；冻结VLM SHA不变，可训练参数SHA改变，原数据/源不变；bc guard passed，退出观察60.060秒，无Xid。无需LoRA降配。

Validation: 首次完整RL suite在.venv-rl追加base环境路径时15项旧direct tests因base pyarrow/NumPy ABI不匹配失败、150 passed。改用兼容的smolvla_ur5e site-packages在base之前追加，不修改环境/源码，完整165 passed（含新10）+58 subtests。analysis新3项另独立通过；最终suite待复跑。

Ruling: 扩大门槛同时要求RL胜过BC-only — 控制组才能区分继续BC与奖励训练的收益 — 短试验可能有小样本波动，未通过不会自动扩大。

Independent review: 无Critical，2 Important（FPO online index消耗demo RNG；analysis未核对overlay身份）与1 Minor（proxy/漂移报告摘要）。正式GPU pipeline未启动，进行了单次修复：sampling.Draws拆分流与新red→green测试；analysis明确绑定原/BC/FPO权重SHA/模式/路径并核对实际文件，新互换overlay red→green；400demo逐update一致性门槛；actor-only gradient GPU检查加入FPO分支；报告proxy/动作漂移摘要。

Ruling: 采用已经完成的BC权重/日志，保留旧trainer快照不改 — 修改是FPO独立RNG及pre-step actor诊断，BC示范抽样保持原seed算法 — 新bc-source-adoption.json逐个绑定旧源码/新源码/diff/BC结果/权重SHA，唯一例外限于该trainer脚本版本，启动再用Draws复现400demo；其余旧源必须当前一致。两份独立审查报告分开保存，待修复复核通过再GPU执行。

Verification: 原物理边界9项通过（含stored seed1004/inversion/substep/trilinear surface保护），29.538秒。新CPU15项通过；完整suite修复后日志rl-suite-reviewed.log。第一份adoption生成工具在JSON/diff已写入之后，冗余import因未设置PYTHONPATH报错，文件随后由真正completed()复算验证，不影响BC证据。

Review fix pass验证：完整170 passed+58 subtests，15项新CPU测试通过。独立reviewer复核2 Important已解决，historical BC adoption和400demo schedule实际复算通过。2026-10-06 22:44:54+08 PID35548/session56506启动正式串行pipeline，current=original；后续生产代码冻结，任务4–6运行中。

正式IID original101–108 baseline完成：1success/1drop/3timeout/3model_limit/0physics_error，总GPU2572MiB、退出观察60.000秒、guard passed。进入collect301–316。该低成功率由采样协议改变后在训练前已出现，不能误记为RL训练退化；旧fixed-noise3/8保持独立协议身份。

Task 4: complete — collect301–316共16条，7success/0drop/8timeout/1model_limit/0physics_error，693个2Hz决策。原始源/weights/物理binding保存；GPU2572MiB，退出观察60秒、guard passed。

Task 5: complete — FPO+BC 100个实际updates，初始old/current ratio1，actor-only（无BC、零optimizer step）expert/state/action_out梯度有限非零，frozenVLM无grad。frozen SHA不变，trainable SHA改变，原数据/采集输入/源不变。FPO全GPU采样峰值3509MiB、Torch allocation3296.65MiB、Adam762.03MiB；guard passed、退出观察60.000秒无Xid/残留。当前BC配对评测运行中，之后RL配对与自动分析。

Task 6: complete — 正式pipeline于2026-10-06 23:23:46+08完成。新IID协议配对101–108：original 1/8 success，BC-only 0/8，FPO+BC 0/8；两组微调均8 timeout，所有评测physics_error0。RL丢失原成功1个、未新增成功，未胜BC；expand_training=false，无追加训练/种子。analysis.json/REPORT.md/training-comparison.png与24回合failure-diagnostics.json已生成；两组微调最长连续双侧接触仅.33/.58秒，未形成有效lift-hold。

Task 7 closure checks: CPU重hash2373个唯一文件，全部阶段源/原checkpoint/17演示数据文件/2148训练rollout文件通过，唯一历史BC trainer差异按既有adoption精确核验。正式GPU阶段源未再改动。7个guard全passed，退出观察均>=60秒，无Xid/自有进程残留；最终只读GPU15/8188MiB、无compute PID、power/control仍on。独立最终结果审查与最终manifest封存待收口。

Task 7: complete — fresh-context独立结果审查通过、无封存阻塞，报告independent-result-review.md。独立复算1955条决策的noise/RTC/duration/return、693个MC cache样本与LOO优势、400demo/RNG配对、155个Adam参数state步数100、7个资源guard与清理。暂存7168项hash唯一预期REPORT增补差异，其余一致。报告补充显存适用范围及7维mask归一化尺度控制；未改生产代码或启动新GPU任务。更新最终交接并保留pipeline暂存清单，随后重新生成最终completion-manifest并逐文件验证。
