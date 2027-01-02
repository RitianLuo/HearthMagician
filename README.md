# ![HearthMagician · Hearthstone AI，Mira 托起三张星纹卡牌](assets/mira-banner.webp)

<p align="center">
  <em>Mira · HearthMagician 的虚拟形象</em> · <a href="assets/mira.png">人物设定图</a>
</p>

**简体中文** · [English](README.en.md)

HearthMagician 是基于 [HearthPilot](https://github.com/AmazingAmbudance/HearthPilot) 开发的《炉石传说》标准模式 AI，规则和牌池以 **37.2.2** 为基准。

我们用**纯自弈 PPO** 训练策略，**不使用人类对局数据，训练时不进行任何搜索**。实战时，AI 会比较不同的整回合打法，预测对手的手牌并模拟反击。

**整个模型仅有 2,072 万个参数。** 单个 Transformer 网络同时学习出牌、估值、站位、换牌和对手手牌预测。消费级显卡也能训练，我们分阶段使用 3 × RTX 5090 和 4 × RTX 4090 完成了[全部 1,301 轮主线续训](training/README.md#训练硬件与用时)。

**在国服标准天梯，主厨德开局 50 连胜，以 90% 胜率从青铜 10 打上传说。昭示克苏恩术打进结算前 50，最终排名第 47 名。**

[天梯战绩](#国服标准天梯战绩) · [快速开始](#快速开始) · [自弈训练](#自弈训练) · [离线对战](#离线对战) · [项目特点](#与-hearthpilot-的区别) · [历史评测](#模型进步与历史评测) · [搜索实验](#搜索与手牌预测实验) · [训练文档](training/README.md) · [开发时间线](CHANGELOG.md)

本仓库提供离线模拟器、自弈训练、搜索、评估和诊断工具。国服前 50 模型权重 [`ema1301.pt`](https://github.com/RitianLuo/HearthMagician/releases) 随 GitHub Release 单独提供。

## 国服标准天梯战绩

2026 年 12 月 26 日，两个账号都用 `raw550` 从青铜 10 打上传说。模型名中的数字表示训练轮次，`raw` 表示当轮权重，`ema` 和 `swa` 分别表示指数移动平均和等权平均。

| 套牌 | 起点 | 终点 | 场次 | 胜负 | 胜率 |
| --- | --- | --- | ---: | ---: | ---: |
| 主厨德 #1 | 新号，青铜 10 | **传说 4 万+** | 97 | 87 胜 10 负 | **90%** |
| 虚空克苏恩瞎 #2 | 9 星奖励，青铜 10 | **传说 4 万+** | 51 | 41 胜 10 负 | **80%** |

**新号冲榜 · 从传说 4 万+ 到第 47 名**

| 主要套牌 | 起点 | 终点 | 场次 | 胜负 | 胜率 |
| --- | --- | --- | ---: | ---: | ---: |
| 主厨德 #1、昭示克苏恩术 #1 | 4 万+ | 2,800 名 | 147 | 92 胜 55 负 | **62.6%** |
| 昭示克苏恩术 #1 | 2,800 名 | 前 500 | 80 | 50 胜 30 负 | **62.5%** |
| 昭示克苏恩术 #1、昭示术 #1 | 前 500 | **结算前 50，第 47 名** | 215 | 124 胜 91 负 | **57.7%** |

新号从青铜 10 打到**传说第 47 名**，共 539 局，**353 胜 186 负（65.5%）**。最后 187 局使用 `ema1301`，开启整回合搜索和 16 组手牌反击搜索，取得 **109 胜 78 负（58.3%）**。

从前 500 冲到结算第 47 名，术士内战共 40 局，**28 胜 12 负（70.0%）**。[完整分职业胜率表](docs/ladder.md#术士分职业胜率)

<p align="center">
  <img src="assets/legend-47.png" alt="昭示克苏恩术战胜法师，从传说第 55 名升至第 47 名" width="600"><br>
  <em>2026 年 12 月 31 日 · 国服标准天梯结算第 47 名</em>
</p>

我们结合自弈结果和 [HSGuru](https://www.hsguru.com/meta) 天梯数据选牌。在 34 个原型的自弈评测中，术士包揽前三，昭示克苏恩术以 **65.4%** 的胜率居首。

[两个账号的分段战绩](docs/ladder.md) · [自弈与天梯胜率对照](docs/ladder.md#模型最擅长哪些套牌) · [CSV](training/deck-winrates.csv)

## 快速开始

需要 .NET 10 SDK 和 Python 3.11 或 3.12。

<details>
<summary>安装 .NET 10 SDK 和 Python 3.12（已有环境可跳过）</summary>

[Ubuntu 24.04](https://learn.microsoft.com/en-us/dotnet/core/install/linux-ubuntu-install?pivots=os-linux-ubuntu-2404&tabs=dotnet10) · [Python 3.12 venv](https://packages.ubuntu.com/noble/amd64/python3.12-venv)

```bash
sudo apt-get update
sudo apt-get install -y dotnet-sdk-10.0 python3.12 python3.12-venv
dotnet --list-sdks
python3 --version
```

[Windows](https://learn.microsoft.com/en-us/dotnet/core/install/windows) · [WinGet](https://github.com/microsoft/winget-pkgs/tree/master/manifests/p/Python/Python/3/12)

```powershell
winget install --id Microsoft.DotNet.SDK.10 --exact --source winget
winget install --id Python.Python.3.12 --exact --source winget
```

安装后重新打开 PowerShell。检查 SDK 列表中有 10.0，Python 为 3.11 或 3.12。若默认 Python 版本不符，可用 `py -3.12 -m venv .venv` 创建虚拟环境。

```powershell
dotnet --list-sdks
python --version
```

</details>

### 评估与训练

**直接评估已有模型**　[下载、校验并运行 `ema1301`](docs/weights.md)。这份权重随 Release 单独提供，可跳过训练，直接在 CPU 上测试纯策略和搜索。

**从零训练**　在仓库根目录运行。默认用 CPU，从随机初始化开始。双方分别使用[昭示克苏恩术 #1 和 #2](exp/decks/ladder-3722/harold-cthun/decks.json)，完成 4 局自弈和 1 轮 PPO 更新，再由更新后的模型与初始模型换边对战 4 局。安装依赖后可离线运行，无需游戏客户端或预训练权重。

<details open name="quick-start">
<summary><strong>Linux · Bash</strong></summary>

```bash
dotnet build exp/Experiment.csproj -c Release
worker=exp/bin/Release/net10.0/Experiment.dll
dotnet "$worker" autostone-input-fix-verify
dotnet "$worker" autostone-beam-ev-verify

python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python training/run.py
```

</details>

<details name="quick-start">
<summary><strong>Windows · PowerShell</strong></summary>

```powershell
dotnet build exp/Experiment.csproj -c Release
$worker = "exp/bin/Release/net10.0/Experiment.dll"
dotnet $worker autostone-input-fix-verify
dotnet $worker autostone-beam-ev-verify

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe training/run.py
```

</details>

前两项检查分别验证模型输入和搜索，成功时显示 `all ok` 和 `"passed":true`。训练和评估完成后应看到 `4 games, 0 errors`。模型保存在 `runs/demo/ppo/iter-0001.pt`，评估汇总在 `runs/demo/duel.jsonl.summary.json`。这 4 局只用于检查流程。

### 自弈训练

**从 `ema1301` 续训**　按[权重指南](docs/weights.md)将发布权重放到 `weights/ema1301.pt` 并构建模拟器。需要支持 BF16 的 NVIDIA 显卡和 CUDA 版 PyTorch。单卡和多卡共用[同一份配方](training/ema1301.yaml)，在仓库根目录运行。

| 系统 | 命令 |
| --- | --- |
| Linux · 单卡 | `.venv/bin/python training/run.py training/ema1301.yaml` |
| Linux · 4 卡 | `.venv/bin/python training/run.py training/ema1301.yaml --gpus 4` |
| Windows · 单卡 | `.\.venv\Scripts\python.exe training/run.py training/ema1301.yaml` |

默认从第 1302 轮开始训练 40 轮。Linux [单机多卡](training/README.md#单机多卡训练)使用 PyTorch DDP 和 NCCL。单卡和 2、4、8 卡每轮合计 4,096 局，3 卡每轮 4,092 局。模型沿用原有的 EMA，优化器和[历史对手池](training/README.md#从-ema1301-续训)从零建立。

每轮在 `runs/ema1301/ppo/` 下保存两份带轮数的权重。以默认的最后一轮为例，`iter-1341.pt` 是第 1341 轮的原始权重，`ema-1341.pt` 是截至该轮的 EMA 权重。训练结束后，最后一轮的原始权重与 `ema1301` 换边对战。

[训练入口](training/run.py)默认读取 [demo.yaml](training/demo.yaml)。复制配置并修改 `out` 后，运行 `python training/run.py training/my-run.yaml`。`device` 可改为 `cuda`，将 `decks` 改为 [top](exp/decks/ladder-3722/top/decks.json) 或 [mix-20261228b](exp/decks/ladder-3722/mix-20261228b/decks.json)，即可切换到 12 套或 70 套构筑的牌池。

[训练配方与实验结果](training/README.md) · [自定义换牌原型分布](training/README.md#自定义换牌原型分布) · [模型如何学会蟑螂瞎的连招](training/README.md#模型如何学会蟑螂瞎的连招)

### 离线对战

在浏览器里直接与 AI 对战，对局和推理都在本机完成。

- **挑战国服前 50 模型**　从 **Releases** 下载 `ema1301.pt`，放进 `weights/`。如果跳过了训练示例，先按[权重指南前两步](docs/weights.md)构建模拟器并安装依赖。
- **挑战自己训练的模型**　跑完上面的[训练示例](#评估与训练)后，在启动命令末尾加 `--ckpt runs/demo/ppo/iter-0001.pt`，也可以指定其他可信权重。

在仓库根目录运行对应命令。

| 系统 | 命令 |
| --- | --- |
| Linux · Bash | `.venv/bin/python exp/play_vs_ai.py` |
| Windows · PowerShell | `.\.venv\Scripts\python.exe exp/play_vs_ai.py` |

[启动器](exp/play_vs_ai.py)会校验发布权重并打开[本地对战页](http://127.0.0.1:8766/)。从 70 套构筑中选择双方套牌，选好先后手和难度，点击**开始对战**。默认是昭示克苏恩术镜像，难度为**困难**。顶部可切换中英文。

**普通**使用纯策略，**困难**使用普通搜索，**传说**开启整回合搜索，并用 16 组预测手牌模拟对手反击。启动器优先使用 CUDA，不可用时使用 CPU。在终端按 Ctrl+C 停止服务。

[获取和导入卡图](docs/weights.md#获取和导入卡图) · [启动选项](docs/weights.md#离线对战)

## 与 HearthPilot 的区别

我们沿用 [HearthPilot](https://github.com/AmazingAmbudance/HearthPilot/tree/fc7dc4f034d09d454ba996f9ca585739e571153b) 的 FasterStone 模拟器、批量推理接口和换边评估，在此基础上重写了训练流程，扩展了模型输入和搜索。

- **自弈 PPO** 取代专家迭代（ExIt），**训练时不进行任何搜索**。同一个 Transformer 还通过[四个辅助头](training/README.md#一个模型同时学什么)学习预测行动效果、规则结算、对手手牌和对手回合。
- **卡牌与局面表示** 加入[结构化卡牌效果](exp/effect_encoder.py)和[卡牌间的关联](exp/AutoStoneBindings.cs)。价值头在评估局面时也会读取当前的合法动作。
- **可学习的站位与换牌**　策略头决定是否打出随从，独立的[站位头](exp/train_autostone.py)学习把它放在哪个位置。[换牌头](exp/AutoStoneMullDeck.cs)根据对手职业和该职业各套牌原型的天梯占比，调整起手留牌概率。
- **整回合搜索** 从多个候选动作出发，回到回合中途尝试不同出牌顺序，比较各条路线结束时的胜率。
- **反击搜索** 让每条候选路线面对同一批预测手牌，模拟对手如何应对，再从我方视角重新评分。

单独测试 C# 采样器时，我们用模拟模型代替 GPU 推理，优化后累计 CPU 时间减少约 **63%**。在 3 × RTX 5090 上运行真实自弈，采样吞吐量提升约 **39%**。另行开发的 [Rust 引擎](CHANGELOG.md#开发中的-rust-炉石模拟引擎)纯采样速度达到 C# 的 5.3～7.1 倍。

模型设计参考了 [MirrorForce](https://github.com/tommy85/MirrorForce) 和 [SpireNet](https://github.com/YuuLuo/spirenet)。[设计来源与论文](CHANGELOG.md#借鉴了哪些设计)

## 模型进步与历史评测

从初训到 `ema1301`，我们用自弈 PPO 训练了 1,777 轮，累计约 **2,190 万局、19 亿个决策样本、24 万次优化器更新（PPO steps）**。

初训使用 **2 × A100 80GB**，之后分阶段使用 **3 × RTX 5090** 和 **4 × RTX 4090** 做多卡自弈与 PPO 更新。两套 RTX 配置合计约 201 GPU 小时，计入初训后约 **295 GPU 小时**。详见[训练配方与 GPU 用时估算](training/README.md#训练硬件与用时)。

### 自弈池怎么组成

训练到 `ema1301` 的最后 200 轮里，75% 的对局由当前策略与自己交手，25% 从历史池抽取对手。池中固定保留 `raw550`、`ema650`、`ema750` 和 `raw777`，另留两个位置给近期快照，每 20 轮替换较早的一份。

**近期越难打的对手，练习机会越多。** 例如，当前策略对两个历史版本的胜率分别为 40% 和 60%，[采样器](training/README.md#自弈池的实际分布)抽到前者的概率就是后者的 2.25 倍。每轮结束后，旧战绩的权重衰减 10%，让对手分布跟着策略的进步调整。

### 代表版本胜率

早期评测以 HearthPilot 发布的 [`r12a` 权重](https://github.com/AmazingAmbudance/HearthPilot/blob/fc7dc4f034d09d454ba996f9ca585739e571153b/README.md#模型与自博弈)为固定对手。

| 阶段 | 模型 | 双方纯策略 | 双方带搜索 |
| --- | --- | ---: | ---: |
| 初期训练 | `raw50` | 53.2% | 37.0% |
| 初期价值校准 | `ema250` | 64.6% | 54.20% → 58.64% |
| 主线续训 | `ema100` | 73.7% | 68.8% |
| 主线续训 | `ema250` | 78.7% | 71.7% |
| 天梯上传说 | `raw550` | 81.8% | — |

两个主线 EMA 版本使用同一组 48 套牌，`raw550` 改用 75 套牌，未与 `r12a` 做双方带搜索的评测。

**后续版本对战历史版本**

表中列出新版的胜率。`raw777` 对 `raw550` 只测了术士镜像，其余对战均交换套牌和先后手，按当时的天梯原型占比加权。

| 新版 | 历史对手 | 双方纯策略 | 双方带搜索 |
| --- | --- | ---: | ---: |
| `ema650` | `raw550` | 53.9% | 54.0% |
| `raw777` | `raw550` | 61.1% | 59.6% |
| `raw901` | [`raw801` 微调版](training/README.md#模型如何学会蟑螂瞎的连招) | 52.1% | 52.6% |
| `ema1101` | [`raw801` 微调版](training/README.md#模型如何学会蟑螂瞎的连招) | 55.7% | 53.3% |
| `swa1101` | [`raw801` 微调版](training/README.md#模型如何学会蟑螂瞎的连招) | 55.9% | 53.0% |
| `ema1301` | `swa1101` | 50.6% | 51.1%（仅新版开启反击搜索） |

## 模型如何做决定

[模拟器](fasterstone/sim/HsSim/Simulation.cs)列出合法动作，[编码器](exp/AutoStoneWorker.cs)把当前玩家可见的局面交给模型。**策略头**给每个动作分配概率，**价值头**估计当前局面的胜率。开启搜索后，模型会结合模拟结果和策略概率选择下一步。

[打脸还是解场？看整回合搜索和反击搜索如何比较两种打法](docs/search.md)

## 搜索与手牌预测实验

Gumbel 对照使用 `raw500`，按实际胜负统计。其余实验使用 `swa1101`，对战胜率按当时的天梯原型占比加权。

| 实验 | 结果 |
| --- | --- |
| 整回合搜索对纯策略 | 双方使用相同套牌，搜索方胜率 **59.2%** |
| 整回合搜索对普通 Gumbel 搜索 | 2,048 局镜像对战，整回合搜索胜率 **52.78%** |
| 预测对手手牌 | 前五候选覆盖率为 **50.8%**，从已知套牌的剩余牌中随机猜测为 28.5% |
| 双方都用整回合搜索，仅一方模拟反击 | 比较 4 条路线、采样 16 组手牌，开启反击一方胜率 **52.21%** |

[实验配置、置信区间与耗时](docs/search.md#搜索与手牌预测实验) · [研究与诊断工具](docs/diagnostics.md)

## 已知限制与回归测试

搜索重建局面时，部分牌库增益、克苏恩的起始牌库条件和隐藏信息仍可能丢失。加载其他版本的权重前，请核对网络结构与输入特征。修改规则或搜索后，先运行[快速开始](#快速开始)中的两项 C# 检查，再运行 [Python 回归测试](docs/diagnostics.md#回归测试)。

## 来源与许可

感谢 [AmazingAmbudance/HearthPilot](https://github.com/AmazingAmbudance/HearthPilot) 提供的项目基础，以及 HearthSim/SabberStone（原仓库已无法访问，版本见 [NOTICE](NOTICE)）、[KeyStarr/SoloStone](https://github.com/KeyStarr/SoloStone) 等上游项目。本项目在此基础上继续开发卡牌规则、结构化特征、自弈训练、搜索和评估。

项目采用 [GNU AGPL v3](LICENSE)。上游署名和第三方许可见 [NOTICE](NOTICE)、[FasterStone 声明](fasterstone/NOTICE)、[许可证目录](fasterstone/LICENSES)、[卡牌数据声明](fasterstone/facts/README.md)和 [SoloStone 附加许可](fasterstone/LICENSE-ADDITIONAL-PERMISSION.md)。Hearthstone 及相关名称、商标和游戏内容归各自权利人所有。本项目与暴雪娱乐无隶属或背书关系。
