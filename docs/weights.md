# 用 ema1301 做离线评估

[返回首页](../README.md#快速开始) · [English](weights.en.md)

`ema1301` 是第 1301 轮的指数移动平均权重，适用于标准模式 **37.2.2**。国服前 50 冲榜阶段使用这份权重，配合整回合搜索和 16 组对手手牌采样。模型包含站位头、换牌头、手牌预测头和卡牌效果关联编码。

## 1. 准备文件

从本项目 **Releases** 的同一版本下载 `ema1301.pt` 和 `ema1301.pt.sha256`，放到仓库根目录下的 `weights/`。权重单独分发，源码压缩包不含这两个文件。请只加载来源可信的模型。

```text
weights/ema1301.pt
weights/ema1301.pt.sha256
```

`ema1301.pt` 的 SHA-256 为 `ca867a5a6c9a1360072ed18a6ecc2640512b0b5570cde7432cdb9fe0dcd30376`。

## 2. 构建并安装依赖

按[首页安装说明](../README.md#快速开始)准备 .NET 10 SDK 和 Python 3.11 或 3.12。在仓库根目录按顺序执行，后续命令使用同一个终端。如果已按首页快速开始配置好环境，可直接跳到第 3 步。无需先训练模型。

<details open name="deps">
<summary><strong>Linux · Bash</strong></summary>

```bash
dotnet build exp/Experiment.csproj -c Release
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

</details>

<details name="deps">
<summary><strong>Windows · PowerShell</strong></summary>

```powershell
dotnet build exp/Experiment.csproj -c Release
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

</details>

## 离线对战

完成前两步后，按[首页命令](../README.md#离线对战)启动本地对战。开局点选要换掉的牌并确认。绿框表示可以操作，红框表示可选目标。打出随从时点 **＋** 选择站位。右键或 Esc 取消选择。

- `--lang zh` 或 `--lang en` 指定页面语言。部分卡牌缺少翻译时显示英文。
- 在顶部选择难度，新对局生效。**普通**直接按策略出牌。**困难**（默认）用普通搜索比较候选动作，关闭整回合搜索和反击搜索。**传说**开启整回合搜索，用 16 组预测手牌模拟反击，思考时间更长。模型缺少兼容的手牌预测头时，传说档不可选。
- 离线对战默认 `--device auto`，PyTorch 能使用 CUDA 时选用 GPU，否则使用 CPU。可用 `--device cpu` 或 `--device cuda` 手动指定。页面顶部显示实际使用的设备。
- `--http 8767` 更换本地端口。`--no-browser` 只打印地址，不自动打开浏览器。
- `--decks harold-cthun` 只加载两套昭示克苏恩术，默认加载 [70 套构筑](../exp/decks/ladder-3722/mix-20261228b/decks.json)。

### 获取和导入卡图

卡图可选。即使没有图片，悬停也能阅读卡牌效果。项目不附带炉石原版卡图，也不会自动下载。

**先用一张图试试**

1. 准备自己的图片，或解压你有权使用的卡图包。也可以下载 Lorc 的 [Heart Drop 图标](https://game-icons.net/1x1/lorc/heart-drop.html)试用，选择 PNG 格式并保留 [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) 署名。
2. 在仓库根目录新建 `art/` 文件夹，把这张 PNG 命名为 `CS2_056.png` 放进去。已有按卡牌 ID 命名的图片可直接使用。支持 PNG、JPEG 和 WebP，每张不超过 8 MiB。
3. 启动离线对战，使用默认术士套牌。换牌后，把鼠标移到己方英雄技能「生命分流」上，即可看到图片和效果说明。

**查找卡牌 ID**　在[中文名称表](../web/names.zh.json)中搜索卡名，或在对战服务运行时打开[本地卡牌列表](http://127.0.0.1:8766/cards.json)，按 Ctrl+F 搜索中英文卡名。例如「背叛者高弗雷」对应 `JAIL_509`。文件名须与 ID 大小写一致，同名卡牌的不同版本可能有不同 ID。

**自动加载**　启动器会读取以下目录。只有一套图片时，直接放在 `art/` 下即可。

```text
art/
├── CS2_056.png          # 中英文共用
├── zhCN/
│   └── JAIL_509.png     # 中文
└── enUS/
    └── JAIL_509.png     # 英文
```

切换语言时优先显示对应子目录的图片，缺图时使用根目录的同名图。新增文件后重启启动器。图片放在其他位置时，在启动命令末尾加 `--art-dir "D:\CardArt"`（Windows）或 `--art-dir "$HOME/CardArt"`（Linux）。

**临时导入**　点击页面顶部的**导入卡图**，选择包含图片或语言子目录的文件夹。顶部会显示当前语言识别到的卡图数量。刷新或切换语言后，页面恢复使用启动器读取的目录。

## 3. 校验权重并跑 4 局

双方加载同一份权重，分别使用昭示克苏恩术 #1 和 #2。两个种子各交换一次先后手。`--rollout-k 1 --lethal-ms 0` 关闭回合搜索和独立斩杀搜索。此例只需 CPU。

<details open name="smoke">
<summary><strong>Linux · Bash</strong></summary>

```bash
mkdir -p runs/ema1301
(cd weights && sha256sum -c ema1301.pt.sha256) &&
python exp/eval_autostone.py \
  --ckpt weights/ema1301.pt --opp-ckpt weights/ema1301.pt \
  --decks harold-cthun --device cpu --no-bf16 \
  --seeds 2 --workers 2 --procs 1 \
  --rollout-k 1 --lethal-ms 0 \
  --out runs/ema1301/duel.jsonl
```

</details>

<details name="smoke">
<summary><strong>Windows · PowerShell</strong></summary>

```powershell
New-Item -ItemType Directory -Force runs/ema1301 | Out-Null
$expected = ((Get-Content weights/ema1301.pt.sha256 -Raw) -split '\s+')[0]
if ((Get-FileHash weights/ema1301.pt -Algorithm SHA256).Hash -ne $expected) {
    throw "SHA-256 mismatch"
}
.\.venv\Scripts\python.exe exp/eval_autostone.py `
  --ckpt weights/ema1301.pt --opp-ckpt weights/ema1301.pt `
  --decks harold-cthun --device cpu --no-bf16 `
  --seeds 2 --workers 2 --procs 1 `
  --rollout-k 1 --lethal-ms 0 `
  --out runs/ema1301/duel.jsonl
```

</details>

检查 `runs/ema1301/duel.jsonl.summary.json` 中的 `games`、`valid` 和 `errors`，应分别为 **4、4、0**。`duel.jsonl` 每行记录一局。四局只用于验证模型能正常加载、推理和完成对局。重复运行时请更换 `--out` 文件名。

## 4. 可选对照实验

用同一份权重，让一方开启整回合搜索和反击搜索，另一方只用策略。这个小规模示例交换先后手共 2 局，反击搜索每次只采样 4 组手牌。完整的[搜索实验](search.md)使用更大的预算。

<details open name="search">
<summary><strong>Linux · Bash</strong></summary>

```bash
python exp/eval_autostone.py \
  --ckpt weights/ema1301.pt --opp-ckpt weights/ema1301.pt \
  --decks harold-cthun --device cpu --no-bf16 \
  --seeds 1 --workers 2 --procs 1 \
  --rollout-k 8 --lethal-ms 0 --search-opt gumbel_scale=0 --search-opt ev_rerank_top=4 \
  --search-opt ev_worlds=3 --search-opt turn_search=8 --search-opt turn_final=4 \
  --search-opt reply_hands=head --search-opt reply_draws=4 --search-opt reply_view=own \
  --opp-search-mode gumbel --opp-rollout-k 1 \
  --out runs/ema1301/search.jsonl
```

</details>

<details name="search">
<summary><strong>Windows · PowerShell</strong></summary>

```powershell
.\.venv\Scripts\python.exe exp/eval_autostone.py `
  --ckpt weights/ema1301.pt --opp-ckpt weights/ema1301.pt `
  --decks harold-cthun --device cpu --no-bf16 `
  --seeds 1 --workers 2 --procs 1 `
  --rollout-k 8 --lethal-ms 0 --search-opt gumbel_scale=0 --search-opt ev_rerank_top=4 `
  --search-opt ev_worlds=3 --search-opt turn_search=8 --search-opt turn_final=4 `
  --search-opt reply_hands=head --search-opt reply_draws=4 --search-opt reply_view=own `
  --opp-search-mode gumbel --opp-rollout-k 1 `
  --out runs/ema1301/search.jsonl
```

</details>

结果写入 `runs/ema1301/search.jsonl.summary.json`。比较两个版本时，将 `--opp-ckpt` 改为另一份兼容的权重，增加 `--seeds`，并用 `--deck-swap` 在每个种子下交换套牌和先后手，共 4 局。运行 NVIDIA GPU 评估时，安装支持 CUDA 的 PyTorch，再将 `--device cpu` 改成 `--device cuda`。
