# 原训练与本次微调输入核对（2026-10-07）

> 报告阅读版。日志、模型、轨迹及原始记录见[实验目录](../../../../experiments/reinforcement-learning/runs/20261007-training-input-audit)；[原始正文](../../../../experiments/reinforcement-learning/runs/20261007-training-input-audit/REPORT.md)。

核对已完成。服务器当前 checkpoint 与本机模型权重相同；本地转换数据与服务器是同一批50条、59,980帧。没有发现相机映射、图像缩放、状态/动作归一化或未来动作标签对齐错误。确认两处原训练与本次微调语义差异：任务末尾换行缺失，以及带padding样本的BC loss相对权重改变。它们均可能影响行为，但本轮没有训练或闭环A/B，不能认定为成功率下降的根因。

此前回复将“原训练图像预处理未核对”当作当前状态不准确：2026-10-06的server-dataset-comparison已经核对主要图像方法及输入约定。本轮将那些证据与服务器当前文件、本次实际训练代码再次绑定，并补查语言和loss汇总边界。

## 已确认一致的部分

| 项目 | 当前证据 |
|---|---|
| 模型权重 | 906,712,520字节，SHA256 `9815c3a75369ad6f23ef608d8c77a917b86ccb49832a30fc75d12e907e4dd04d`，服务器与本机相同 |
| checkpoint JSON | config/train_config/preprocessor/postprocessor四个JSON语义完全相同；文本字节哈希差异来自序列化格式，不是配置值改变 |
| 服务器历史快照 | 14个能逐字节对应的文件与当前服务器相同；101项旧服务器证据清单完整复核通过 |
| 核心库代码 | 本轮读取的12个服务器库文件与本机smolvla_ur5e库完整文件哈希一致 |
| 数值数据 | 59,980帧state/action、episode/frame/global/task index、timestamp逐值相同；官方数值统计及checkpoint mean/std一致 |
| 相机 | wrist_rgb→camera1，external_rgb→camera2；512×512等比例resize/pad、两路有效图像加一个masked dummy，mask=[true,true,false] |
| 状态与动作 | 所有7个物理通道保留，补齐到32维；夹爪仍0开1闭，原mean/std和eps=1e-8一致 |
| 未来标签 | 偏移0–49，名义50Hz；同episode尾部clamp和action_is_pad一致，未改成next-state、速度或增量 |

CPU审计运行真实processor及本次`demo_cfm`/`prepare_inputs`/`prepare_actions`，覆盖实际400次训练抽样（398个不同索引）及全部50条轨迹的首/中/末位置，共548个不同样本。用相同解码像素进行受控比较时，图像、image masks、state、action四类网络输入逐位一致，最大差均0。单样本7维有效步loss汇总也一致。

为避免加载450M网络，本轮使用CaptureModel收集输入，并以明确的合成逐元素误差验证loss汇总；这不是新的网络forward、梯度或模型效果验证。服务器就地CPU合成输入检查与本机图像/状态/动作形状和张量哈希完全一致。

服务器当前视频另复查了10条轨迹首/中/末两路共60帧：原始文件哈希和解码RGB像素哈希均与此前记录一致，最大时间误差2.2737e-13秒。只返回审计哈希，没有传输图片/数组。此前两边视频编码导致的MAE均值1.433/255、最大2.372/255仍是抽查范围，不是全量逐像素一致；548样本的路径比较使用同源本地像素，隔离的是预处理实现差异。

## 差异1：任务末尾换行

服务器原训练的保存processor含`smolvla_new_line_processor`，当前就地执行证实：

- 原训练：`pick the banana and place it on the white paper\n`，11个有效token，末尾换行为token198。
- 原部署导出与本次`OriginalSmolVLAPolicy`：同一文字没有换行，10个有效token。
- 两者input_ids和attention mask在位置10不同，最大长度均48；本次548样本均复现。

这是原训练→原部署导出时已经存在的差异。本次微调沿用了部署版本，因此BC与RL两组都使用无换行的语言条件；不能把它说成本轮新引入的推理错误，也不能仅凭token不同断定其影响大小。下一轮需明确训练/部署语言合同，并以同原checkpoint、同相机和噪声协议的换行开关对照测量行为影响。

证据：[language-check.json](../../../../experiments/reinforcement-learning/runs/20261007-training-input-audit/language-check.json)、[服务器实际processor指标](../../../../experiments/reinforcement-learning/runs/20261007-training-input-audit/server-runtime-audit.json)。

## 差异2：梯度累积改变尾部样本权重

令第i条样本有n_i个有效时间步，E_i为其7个动作维有效元素误差总和。服务器原SmolVLA默认forward对每卡batch4计算：

`L_original = sum(E_i) / (7 * sum(n_i))`

本次microbatch1/accumulate4先计算每条样本有效元素平均，再平均四条：

`L_current = mean(E_i / (7 * n_i))`

四条都有50个有效步时等价；有尾部padding时不等价。按真实400条示范抽样复算，有11条带padding，涉及11/100次更新。第18次更新的有效步数为[7,50,50,50]：原batch4中短样本权重为7/157≈4.46%，本次为25%，相对放大5.607倍。这里描述的是样本平均误差的系数比例，不是测得梯度范数或任务影响。

BC-only与FPO+BC使用同一示范序列和同一BC目标，二者之间预算控制仍一致；但不能声称该目标在所有padding场景都与服务器原batch4训练完全等价。可以保留microbatch1的显存优势，按四条样本的总有效元素数汇总梯度，随后做同预算单因素对照；本轮未修改训练器或重新训练。

证据：[padding-weight-check.json](../../../../experiments/reinforcement-learning/runs/20261007-training-input-audit/padding-weight-check.json)、[实际样本输入与padding核对](../../../../experiments/reinforcement-learning/runs/20261007-training-input-audit/sample-input-checks.json)。

## 附加配置备注与解释边界

实际BC调用原网络`sample_time`，仍为`0.001 + 0.999 * Beta(1.5,1.0)`，与原训练相同；FPO online代理使用uniform(0,1)，固定CFM探针使用time=.5。上轮config.json将cfm_time统一标成uniform，未准确区分BC项；这是记录标签问题，不是BC实现改用了uniform。原封存配置保留，当前执行事实见[time-sampling-check.json](../../../../experiments/reinforcement-learning/runs/20261007-training-input-audit/time-sampling-check.json)。

本轮未做新训练、rollout、物理标定、原部署噪声三组闭环复测或7维FPO mask对照。材料、相机与真实环境偏差、原策略容量及短训练样本量仍有不确定性。确认软件合同差异不等于证实其导致0/8；100次短更新的负结果也不足以判定直接RL长期失败。

后续优先分开验证语言条件和尾部权重，保持原checkpoint、物理阈值及评测协议；通过后再扩大采样与训练。不能用“只有50条轨迹”代替这些适配核对。

## 访问方式、验证与封存

用户恢复了共享SSH连接，服务器访问全部为读取。批量下载当前训练数据、processor权重和源码被自动审批拒绝；本轮采用服务器就地CPU计算，只取审计指标。现有本机服务器快照经当前哈希/配置语义核对后复用，未绕过拒绝去传输这些文件，详见[访问记录](../../../../experiments/reinforcement-learning/runs/20261007-training-input-audit/ACCESS_NOTES.md)。

诊断脚本开发中的tuple/JSON-list格式比较及未模拟DataLoader batch维度的问题已经更正，保留相应失败日志；最终CPU审计以`cpu-audit.log`的exit0和548样本完成结果为准，未放宽图像/状态/动作比较数值容差。没有加载VLA权重或触碰GPU、修改生产代码/正式数据/旧封存证据。收口哈希检查和本轮清单见`closure-verification.json`、`manifest.json`。

最终收口重hash7,399个唯一文件，旧直接微调7,174项证据及4个相关文档全部一致，9个pipeline生产源、17个正式演示文件和201个原推理/物理输入身份不变。服务器27个审计输入文件在开始/结束两次哈希间也未变化，见`server-inventory-recheck.json`。本轮只新增当前审计证据和新交接文件。
