# 研究与诊断工具

[返回项目首页](../README.md#已知限制与回归测试)

| 工具 | 用途 |
| --- | --- |
| [梯度信噪比](../exp/offline_signal.py) | 按模块比较权重移动方向和梯度信噪比，全程不更新参数。 |
| [价值校准](../exp/value_test.py) | 默认用 [48 套牌](../exp/decks/ladder-3722/pool/decks.json)生成独立对局，检查预测胜率是否过于自信。`play` 和 `score` 均支持 `--device cpu`。需要微调时，用[训练器](../exp/train_autostone.py)的 `value-ft --freeze-trunk` 单独训练价值头。 |
| [反事实模拟](../exp/AutoStoneCounterfactual.cs) | 从同一决策点分别执行两个候选动作，模拟至终局并比较胜负。 |
| [信息泄漏检查](../exp/AutoStoneReplay.cs) | 替换对手未公开的手牌和牌库，逐字节检查我方模型输入是否保持不变。 |

## 回归测试

修改规则、输入或搜索后，建议先执行[快速开始](../README.md#快速开始)中的两项 C# 检查，再运行下列 Python 测试。

```sh
python -m pytest -q exp/test_train_autostone.py exp/test_to_layout9.py exp/test_offline_signal.py exp/test_zst_games.py
```

`test_to_layout9.py` 会构造小模型，验证输入特征升级和优化器状态恢复。要检查自己的旧模型，可另行运行 `python exp/test_to_layout9.py checkpoints/layout8.pt`。

可选的[外部策略服务](../exp/external_policy_server.py)需要用 `--repo` 指向另行下载的 `KeineAhnungLi/HearthstoneAI-Research`，并提供对应权重。快速开始和上述测试均不需要它。

报告问题时，请附上代码版本、套牌、种子或脱敏后的最小局面、预期和实际结果。请勿提交账号信息、完整游戏日志、本地配置或模型文件。
