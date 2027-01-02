# ![HearthMagician · Hearthstone AI. Mira holds three floating cards.](assets/mira-banner.webp)

<p align="center">
  <em>Mira · HearthMagician’s mascot</em> · <a href="assets/mira.png">Character sheet</a>
</p>

[简体中文](README.md) · **English**

HearthMagician is a Hearthstone AI for Standard, built on [HearthPilot](https://github.com/AmazingAmbudance/HearthPilot). The simulator targets patch **37.2.2**.

We train the policy with **pure self-play PPO**, using **no human game replays and no search during training**. At inference time, the AI can compare full-turn plans, predict the opponent’s hand and simulate their replies.

**The entire model has just 20.72 million parameters.** A single Transformer jointly learns action selection, value estimation, minion positioning, mulligan decisions, and opponent hand prediction. Training is feasible on consumer GPUs. We completed all [1,301 rounds of continued training](training/README.md#训练硬件与用时) using either 3 × RTX 5090 or 4 × RTX 4090 GPUs.

**On the China Standard ladder, Chef Druid opened with 50 consecutive wins and reached Legend from Bronze 10 with a 90% win rate. Harold C’Thun Warlock finished the season in the Top 50 at Legend #47.**

[Ladder results](#ladder-results) · [Quick start](#quick-start) · [Self-play training](#self-play-training) · [Play offline](#play-offline) · [What changed](#changes-from-hearthpilot) · [Benchmarks](#training-and-historical-benchmarks) · [Search experiments](#search-and-hand-prediction) · [Checkpoint guide](docs/weights.en.md)

The source archive includes the offline simulator, training, search, evaluation and diagnostics. The Top 50 checkpoint [`ema1301.pt`](https://github.com/RitianLuo/HearthMagician/releases) is distributed separately via GitHub Releases. The [training guide](training/README.md) and [development timeline](CHANGELOG.md) are in Chinese.

## Ladder results

On December 26, 2026, both accounts climbed from Bronze 10 to Legend with `raw550`. The number in each model name is the training round. `raw` denotes a single checkpoint, `ema` an exponential moving average and `swa` an equal-weight average of consecutive checkpoints.

| Deck | Start | Finish | Games | W–L | Win rate |
| --- | --- | --- | ---: | ---: | ---: |
| Chef Druid #1 | New account, Bronze 10 | **Legend #40,000+** | 97 | 87–10 | **90%** |
| Void C’Thun DH #2 | 9-star bonus, Bronze 10 | **Legend #40,000+** | 51 | 41–10 | **80%** |

**New account · Legend #40,000+ to #47**

| Main decks | Start | Finish | Games | W–L | Win rate |
| --- | --- | --- | ---: | ---: | ---: |
| Chef Druid #1, Harold C’Thun Warlock #1 | #40,000+ | #2,800 | 147 | 92–55 | **62.6%** |
| Harold C’Thun Warlock #1 | #2,800 | Top 500 | 80 | 50–30 | **62.5%** |
| Harold C’Thun Warlock #1, Harold Warlock #1 | Top 500 | **Top 50 · #47** | 215 | 124–91 | **57.7%** |

From Bronze 10 to **Legend #47**, the new account went **353–186 (65.5%)** over 539 games. In the final 187 games, `ema1301` used full-turn search and 16 sampled hands for opponent replies, going **109–78 (58.3%)**.

On the climb from the Top 500 to a season finish at Legend #47, we went **28–12 (70.0%)** in 40 Warlock vs. Warlock games. [Win rates by opponent class (Chinese)](docs/ladder.md#术士分职业胜率)

<p align="center">
  <img src="assets/legend-47.png" alt="Harold C’Thun Warlock beats Mage to climb from Legend #55 to #47" width="600"><br>
  <em>December 31, 2026 · China Standard ladder · Season finish at Legend #47</em>
</p>

We chose decks using self-play results and [HSGuru](https://www.hsguru.com/meta) ladder data. Warlock decks took the top three spots among 34 archetypes in self-play, led by Harold C’Thun Warlock at **65.4%**.

[Ladder breakdown (Chinese)](docs/ladder.md) · [Self-play and ladder win rates (Chinese)](docs/ladder.md#模型最擅长哪些套牌) · [CSV](training/deck-winrates.csv)

## Quick start

You need the .NET 10 SDK and Python 3.11 or 3.12.

<details>
<summary>Install the .NET 10 SDK and Python 3.12 (skip if already installed)</summary>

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

Reopen PowerShell after installation. Check for a 10.0 SDK and Python 3.11 or 3.12. If another Python is first on PATH, use `py -3.12 -m venv .venv` to create the virtual environment.

```powershell
dotnet --list-sdks
python --version
```

</details>

### Run an evaluation or train

**Evaluate a trained model.** [Download, verify and run `ema1301`](docs/weights.en.md) from the separate release assets. You can try policy-only play and search on a CPU without training first.

**Train from scratch.** Run the commands from the repository root. The CPU demo starts with random weights and uses [Harold C’Thun Warlock #1 and #2](exp/decks/ladder-3722/harold-cthun/decks.json). It runs four self-play games, one round of PPO updates and four games against the initial model, swapping seats. Once dependencies are installed, it runs offline without a game client or pretrained weights.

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

The input and search checks should print `all ok` and `"passed":true`, respectively. After training and evaluation, look for `4 games, 0 errors`. The checkpoint is `runs/demo/ppo/iter-0001.pt` and the evaluation summary is `runs/demo/duel.jsonl.summary.json`. Four games are enough to check the pipeline.

### Self-play training

**Continue training from `ema1301`**　Follow the [weights guide](docs/weights.en.md) to save the checkpoint as `weights/ema1301.pt` and build the simulator. You need BF16-capable NVIDIA GPUs and PyTorch with CUDA support. Use the [same recipe](training/ema1301.yaml) for one or more GPUs. Run one of these commands from the repository root.

| System | Command |
| --- | --- |
| Linux · 1 GPU | `.venv/bin/python training/run.py training/ema1301.yaml` |
| Linux · 4 GPUs | `.venv/bin/python training/run.py training/ema1301.yaml --gpus 4` |
| Windows · 1 GPU | `.\.venv\Scripts\python.exe training/run.py training/ema1301.yaml` |

Training starts at round 1302 and runs for 40 rounds by default. On Linux, [multi-GPU training](training/README.md#单机多卡训练) uses PyTorch DDP and NCCL on one machine. Each round totals 4,096 games on 1, 2, 4 or 8 GPUs and 4,092 games on 3 GPUs. Training continues the running EMA with a fresh optimizer and an empty [opponent pool](training/README.md#从-ema1301-续训).

Each round saves two numbered checkpoints in `runs/ema1301/ppo/`. For example, the default run ends with `iter-1341.pt` (raw weights at round 1341) and `ema-1341.pt` (EMA through round 1341). The launcher evaluates the final raw checkpoint against `ema1301` with sides swapped.

[The launcher](training/run.py) reads [demo.yaml](training/demo.yaml) by default. Copy it to `training/my-run.yaml`, set `out` to a new directory and run `python training/run.py training/my-run.yaml`. Set `device` to `cuda` for GPU training. To change the deck pool, set `decks` to [top](exp/decks/ladder-3722/top/decks.json) (12 lists) or [mix-20261228b](exp/decks/ladder-3722/mix-20261228b/decks.json) (70 lists).

In Chinese · [Recipes and experiments](training/README.md) · [Custom mulligan priors](training/README.md#自定义换牌原型分布) · [Teaching the Raza DH combo](training/README.md#模型如何学会蟑螂瞎的连招)

### Play offline

Play against the AI in your browser. The game and model run on your machine.

- **Top 50 model** — Download `ema1301.pt` from **Releases** into `weights/`. If you skipped the training demo, follow [steps 1–2 of the checkpoint guide](docs/weights.en.md) to build the simulator and install dependencies.
- **Your own model** — After the [training demo](#run-an-evaluation-or-train), append `--ckpt runs/demo/ppo/iter-0001.pt` to the command below, or supply another trusted checkpoint.

Run the command for your system from the repository root.

| System | Command |
| --- | --- |
| Linux · Bash | `.venv/bin/python exp/play_vs_ai.py` |
| Windows · PowerShell | `.\.venv\Scripts\python.exe exp/play_vs_ai.py` |

[The launcher](exp/play_vs_ai.py) verifies the release checkpoint and opens the [local game page](http://127.0.0.1:8766/). Choose from 70 decks, pick the turn order and difficulty, then click **Start game**. The default is a Harold C’Thun Warlock mirror on **Hard**. Switch between English and Chinese in the top bar.

**Normal** uses the policy alone. **Hard** uses standard search. **Legend** adds full-turn search and simulates replies with 16 sampled opponent hands. The launcher uses CUDA when available and CPU otherwise. Press Ctrl+C in the terminal to stop.

[Get and import card images](docs/weights.en.md#get-and-import-card-images) · [Launch options](docs/weights.en.md#play-offline)

## Changes from HearthPilot

We kept [HearthPilot’s](https://github.com/AmazingAmbudance/HearthPilot/tree/fc7dc4f034d09d454ba996f9ca585739e571153b) FasterStone simulator, batched inference interface and paired evaluations. We rewrote the training loop and extended the model inputs and search.

- **Self-play PPO** replaces expert iteration (ExIt). **Training uses no search.** Four auxiliary heads share the Transformer backbone and predict action effects, rule outcomes, hidden cards and changes over the opponent’s turn.
- **Card and board features** encode [structured effects](exp/effect_encoder.py) and [relationships between cards](exp/AutoStoneBindings.cs). The value head also sees the available actions.
- **Learned placement and mulligans.** The policy decides whether to play a minion. A separate [placement head](exp/train_autostone.py) scores its possible positions. The [mulligan head](exp/AutoStoneMullDeck.cs) weights keep probabilities by archetype popularity within the opposing class.
- **Full-turn search** explores several opening actions, revisits intermediate positions and compares how different action sequences end the turn.
- **Opponent reply search** tests candidate lines against the same sampled hands, simulates the opponent’s moves and scores the resulting positions from our perspective.

With a mock model in place of GPU inference, the optimized C# sampler used about **63% less CPU time**. In self-play on 3 × RTX 5090, sampling throughput rose by about **39%**. A [Rust engine under development](CHANGELOG.md#开发中的-rust-炉石模拟引擎) achieved 5.3–7.1 times the C# throughput in simulator-only tests.

Our design draws on [MirrorForce](https://github.com/tommy85/MirrorForce) and [SpireNet](https://github.com/YuuLuo/spirenet). [Design references and papers (Chinese)](CHANGELOG.md#借鉴了哪些设计)

## Training and historical benchmarks

Through `ema1301`, 1,777 rounds of self-play PPO produced an estimated **21.9 million games, 1.9 billion decisions and 240,000 optimizer steps**.

We started on **2 × A100 80 GB**, then used **3 × RTX 5090** and **4 × RTX 4090** for self-play and PPO updates. The RTX stages took about 201 GPU-hours, bringing the total to **295 GPU-hours**. [Hardware and estimates (Chinese)](training/README.md#训练硬件与用时)

### Opponent pool

In the final 200 rounds leading up to `ema1301`, the current policy played itself in 75% of games and faced a historical opponent in the other 25%. Four checkpoints stayed in the pool (`raw550`, `ema650`, `ema750` and `raw777`). Every 20 rounds, we replaced the older of two additional snapshots.

**Harder opponents appeared more often.** If the current policy won 40% against one opponent and 60% against another, the [sampler](training/README.md#自弈池的实际分布) picked the former 2.25 times as often. We discounted past results by 10% each round.

### Selected checkpoints

Early evaluations used HearthPilot’s published [`r12a` weights](https://github.com/AmazingAmbudance/HearthPilot/blob/fc7dc4f034d09d454ba996f9ca585739e571153b/README.md#模型与自博弈) as a fixed opponent.

| Stage | Model | Policy only | Both use search |
| --- | --- | ---: | ---: |
| Early training | `raw50` | 53.2% | 37.0% |
| Early value calibration | `ema250` | 64.6% | 54.20% → 58.64% |
| Main run | `ema100` | 73.7% | 68.8% |
| Main run | `ema250` | 78.7% | 71.7% |
| Legend climb | `raw550` | 81.8% | — |

The two main-run EMA checkpoints used the same 48 deck lists. We switched to 75 lists for `raw550` and did not test it against `r12a` with search enabled on both sides.

**Later checkpoints against earlier versions**

Win rates are from the newer model’s perspective. The `raw777` versus `raw550` match used only Warlock mirrors. The other matches swapped decks and seats and used weights based on ladder archetype popularity at the time.

| Newer model | Opponent | Policy only | Both use search |
| --- | --- | ---: | ---: |
| `ema650` | `raw550` | 53.9% | 54.0% |
| `raw777` | `raw550` | 61.1% | 59.6% |
| `raw901` | [Fine-tuned `raw801`](training/README.md#模型如何学会蟑螂瞎的连招) | 52.1% | 52.6% |
| `ema1101` | [Fine-tuned `raw801`](training/README.md#模型如何学会蟑螂瞎的连招) | 55.7% | 53.3% |
| `swa1101` | [Fine-tuned `raw801`](training/README.md#模型如何学会蟑螂瞎的连招) | 55.9% | 53.0% |
| `ema1301` | `swa1101` | 50.6% | 51.1% (only the newer model used reply search) |

## How the model chooses a move

The [simulator](fasterstone/sim/HsSim/Simulation.cs) lists legal actions. The [encoder](exp/AutoStoneWorker.cs) passes the acting player’s view to the model. The **policy head** assigns action probabilities and the **value head** estimates the chance of winning. With search enabled, the model combines simulated outcomes with the policy prior to choose its next action.

[Go face or clear a minion? A worked example (Chinese)](docs/search.md)

## Search and hand prediction

The Gumbel comparison used `raw500` and reports the unweighted win rate. The other experiments used `swa1101`, with match win rates weighted by ladder archetype popularity.

| Experiment | Result |
| --- | --- |
| Full-turn search versus policy only | With identical decks, the side using search won **59.2%** |
| Full-turn search versus standard Gumbel search | Full-turn search won **52.78%** of 2,048 mirror games |
| Predicting hidden cards | Top-five accuracy was **50.8%**, compared with 28.5% for random guesses from the remaining cards of a known deck |
| Full-turn search on both sides, reply search on one | With four lines and 16 sampled hands, the side simulating replies won **52.21%** |

In Chinese · [Settings, confidence intervals and timings](docs/search.md#搜索与手牌预测实验) · [Research and diagnostic tools](docs/diagnostics.md)

## Limitations and regression tests

Reconstructing a position for search can lose in-deck buffs, C’Thun’s starting-deck conditions and some hidden state. Check the architecture and input features before loading other checkpoints. After changing rules or search, run the two C# checks in the [quick start](#quick-start), followed by the [Python regression tests (Chinese)](docs/diagnostics.md#回归测试).

## Credits and license

Thanks to [AmazingAmbudance/HearthPilot](https://github.com/AmazingAmbudance/HearthPilot), HearthSim/SabberStone (original repository unavailable, revision recorded in [NOTICE](NOTICE)), [KeyStarr/SoloStone](https://github.com/KeyStarr/SoloStone) and other upstream contributors. We built on their work to extend card rules, structured features, self-play, search and evaluation.

The project uses the [GNU AGPL v3](LICENSE). For attribution and third-party terms, see [NOTICE](NOTICE), [FasterStone notices](fasterstone/NOTICE), [license files](fasterstone/LICENSES), the [card data notice](fasterstone/facts/README.md) and [SoloStone’s additional permission](fasterstone/LICENSE-ADDITIONAL-PERMISSION.md). Hearthstone and related names, trademarks and game content belong to their respective owners. This project is independent of Blizzard Entertainment and has no endorsement from it.
