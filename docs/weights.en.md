# Evaluate ema1301 offline

[Back to the README](../README.en.md#quick-start) · [简体中文](weights.md)

`ema1301` is an exponential moving average of the model parameters at round 1,301 for Standard patch **37.2.2**. The Top 50 run on the China server used this checkpoint with full-turn search and 16 sampled opponent hands. It includes learned minion placement, mulligans, opponent hand prediction and features that link cards to their effects.

## 1. Get the checkpoint

Download `ema1301.pt` and `ema1301.pt.sha256` from the same entry under **Releases** in this repository. Create `weights/` in the repository root and put both files there. They are distributed separately from the source archive. Only load checkpoints from a trusted source.

```text
weights/ema1301.pt
weights/ema1301.pt.sha256
```

Expected SHA-256 for `ema1301.pt` is `ca867a5a6c9a1360072ed18a6ecc2640512b0b5570cde7432cdb9fe0dcd30376`.

## 2. Build and install dependencies

Follow the [installation instructions](../README.en.md#quick-start) for the .NET 10 SDK and Python 3.11 or 3.12. Run the commands from the repository root in the same terminal. If you already completed the README quick start, skip to step 3. No training is required.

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

## Play offline

After step 2, run the [browser launcher](../README.en.md#play-offline). The game runs locally. Select cards to replace, confirm, then click a green action and a red target. Click **+** to place a minion. To cancel a selection, right-click or press Esc.

- `--lang en` or `--lang zh` sets the page language. Missing translations fall back to English.
- Choose a difficulty in the top bar before starting a new game. **Normal** uses the policy alone. **Hard** (default) compares moves with standard search, with full-turn and reply search disabled. **Legend** uses full-turn search and 16 sampled opponent hands for replies. It takes longer and requires a compatible hand prediction head.
- Offline play defaults to `--device auto`. The launcher uses CUDA when PyTorch reports it available and CPU otherwise. Override with `--device cpu` or `--device cuda`. The top bar shows the active device.
- `--http 8767` changes the local port. `--no-browser` prints the address without opening a tab.
- `--decks harold-cthun` limits the pool to the two Warlock lists. The default is [70 lists](../exp/decks/ladder-3722/mix-20261228b/decks.json).

### Get and import card images

Images are optional. Hover over a card to read its effect even without artwork. The project does not bundle or automatically download original Hearthstone images.

**Try one image**

1. Use your own image or extract a card image pack you have permission to use. For a quick test, download Lorc’s [Heart Drop icon](https://game-icons.net/1x1/lorc/heart-drop.html) as a PNG and keep the [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) attribution.
2. Create `art/` at the repository root and save the PNG there as `CS2_056.png`. Images already named by card ID need no renaming. The viewer accepts PNG, JPEG and WebP files up to 8 MiB each.
3. Start an offline game with the default Warlock deck. After the mulligan, hover over your hero power, Life Tap, to see the image and effect.

**Find a card ID**  While the game server is running, open the [local card list](http://127.0.0.1:8766/cards.json) and press Ctrl+F to search by English or Chinese name. You can also search the [Chinese name index](../web/names.zh.json). For example, Godfrey the Betrayer uses `JAIL_509`. Match the ID’s capitalization exactly. Different versions of a card can share a name but have different IDs.

**Load images on startup**  The launcher reads the folders below. If you have a single set of images, put them directly in `art/`.

```text
art/
├── CS2_056.png          # Shared
├── zhCN/
│   └── JAIL_509.png     # Chinese
└── enUS/
    └── JAIL_509.png     # English
```

The page checks the selected language folder first, then falls back to the shared folder. Restart the launcher after adding files. To use another folder, append `--art-dir "D:\CardArt"` (Windows) or `--art-dir "$HOME/CardArt"` (Linux) to the launch command.

**Import for one session**  Click **Local art** in the top bar and select the folder containing the images or the language subfolders. The top bar shows how many images matched the current language. Reloading or switching languages restores the launcher's folder.

## 3. Verify the checkpoint and play four games

Both seats load the same checkpoint. The two decks are Harold C'Thun Warlock #1 and #2. Each of two seeds is played twice, swapping seats. `--rollout-k 1 --lethal-ms 0` disables turn search and the separate lethal solver. A CPU is sufficient.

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

In `runs/ema1301/duel.jsonl.summary.json`, check that `games` and `valid` are both **4** and `errors` is **0**. Each line of `duel.jsonl` describes one game. Four games verify loading, inference and game completion. Use a fresh `--out` filename for each run.

## 4. Optional search comparison

Keep the weights fixed and enable full-turn and opponent reply search for one side. The other side uses the policy alone. This two-game example swaps seats and samples four hands per reply search. The [search experiments](search.md) (in Chinese) used larger budgets.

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

See `runs/ema1301/search.jsonl.summary.json` for the result. To compare checkpoints, pass another compatible model to `--opp-ckpt`, increase `--seeds` and add `--deck-swap` to play four games per seed with both deck assignments and both seats. For NVIDIA GPU evaluation, install a CUDA-enabled build of PyTorch and replace `--device cpu` with `--device cuda`.
