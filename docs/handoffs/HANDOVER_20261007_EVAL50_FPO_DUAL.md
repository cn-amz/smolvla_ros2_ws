# 交接：50回合评测与FPO双种子100更新（2026-10-07）

用户明确确认：每模型先50回合，随后同一FPO+BC seed43/44各100更新；双路短驻留试验通过才并发继续。执行协议和实际结果均在新目录，不覆盖旧文件。

实际训练执行方式：concurrent。没有扩大到100回合或8万/16万步，没有ONNX替换或实机操作。

| 模型 | success | drop | timeout | model_limit | physics_error |
|---|---:|---:|---:|---:|---:|
| original | 30 | 1 | 7 | 12 | 0 |
| bc42 | 27 | 5 | 11 | 7 | 0 |
| fpo42 | 29 | 3 | 15 | 3 | 0 |
| fpo43 | 34 | 2 | 5 | 9 | 0 |
| fpo44 | 37 | 1 | 5 | 7 | 0 |

同一固定场景下开发噪声seed101–150；旧101–108是回归重复，42个新开发噪声；2001–2050未用。actor仍只有RGB/robotstate/RTC，无critic特权输入。J=.5、3cm/2s成功、30s仿真、所有必要保护保持原协议。

三FPO训练种子与原模型配对；BC仅seed42，所以43/44相对BC42差异包含训练随机性。不能把开发场景比例换算成实机或跨场景成功率。新模型未部署。

[完整报告](evidence/20261007-eval50-fpo-dual/REPORT.md) · [图](evidence/20261007-eval50-fpo-dual/comparison-final.png) · [逐回合分析](evidence/20261007-eval50-fpo-dual/analysis-final.json) · [资源与顺序状态](evidence/20261007-eval50-fpo-dual/continuation-pipeline.json)

新manifest绑定本轮全部实档、原输入/源码身份、两个旧seal及本交接文件。之后不在封存目录重跑脚本，使用新目录继续实验。
