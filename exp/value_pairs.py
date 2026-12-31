"""Teach the value head from real results which way to play a turn is better (AutoStoneValuePairs.cs).

    python exp/value_pairs.py make --ckpt M.pt --decks D --out pairs-0.jsonl --seeds 2000      several ways to play a turn, finished many times
    python exp/value_pairs.py train --ckpt M.pt --data 'pairs-*.jsonl' --out new.pt             value head only, trunk and policy unchanged
    python exp/value_pairs.py score --ckpt M.pt --data 'pairs-*.jsonl'                          the measures on the held-out games

Every 10th game is held out. "gain": how much more often the line with the highest value really wins than the policy's own
line; the value head never saw these results, so it is not biased. "chosen by half the results" uses one half to choose and the
other half to count.
"""

import argparse
import glob
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_autostone as trainer  # noqa: E402
from teacher_check import bootstrap, run_workers  # noqa: E402


def as_games(row):
    """Every line as a training game with one recorded position, the end of the turn."""
    seat = row["Seat"]
    for line in row["Lines"]:
        yield {"Seed": row["Seed"], "Seat": seat, "Primary": row["Primary"], "Opponent": row["Opponent"], "Winner": 0,
               "Turns": row["Turn"], "Steps": [], "Turn0Samples": [], "EotSamples": [line["Eot"]],
               "EventsSeat1": line["Events"] if seat == 1 else [], "EventsSeat2": line["Events"] if seat == 2 else []}


def features(model, vocab, paths, device, batch=256):
    """The trunk's output per line. wins: [line, replicate], NaN = lost game; group: position; game: seed."""
    args = SimpleNamespace(in_turn_vf_weight=1.0, eot_vf_weight=1.0, turn0_weight=0.0, label_smoothing=0.0, soft_kl_weight=0.0,
                           bf16=device != "cpu", device=device)
    reps, logits, wins, group, seeds, first, pending = [], [], [], [], [], [], []

    def flush():
        inputs, targets = trainer.trajectory_batch(pending, vocab, device, args, config=model.config)[:2]
        with torch.no_grad(), trainer.autocast(args):
            output = model.forward_game_trajectory(*inputs, predict_hand=True)
        assert len(output["value_logit"]) == len(pending)
        reps.append(output["state_rep"].float())
        logits.append(output["value_logit"].float())
        pending.clear()

    positions = 0
    model.eval()
    for path in paths:
        with open(path, encoding="utf-8") as source:
            for text in source:
                row = json.loads(text)
                if row["FeatureLayout"] != model.config.feature_layout:
                    raise ValueError(f"{path} was encoded with feature layout {row['FeatureLayout']}")
                for i, (game, line) in enumerate(zip(as_games(row), row["Lines"], strict=True)):
                    pending.append(game)
                    wins.append(line["Wins"])
                    group.append(positions)
                    seeds.append(row["Seed"])
                    first.append(i == 0)
                    if len(pending) == batch:
                        flush()
                positions += 1
    if pending:
        flush()
    wins = torch.tensor(wins, dtype=torch.float32, device=device)
    wins[wins < 0] = torch.nan
    as_tensor = lambda values: torch.tensor(values, device=device)
    return dict(rep=torch.cat(reps), logit=torch.cat(logits), wins=wins, group=as_tensor(group), seed=as_tensor(seeds), first=as_tensor(first))


def select(data, keep):
    data = {key: value[keep] for key, value in data.items()}
    data["group"] = torch.unique(data["group"], return_inverse=True)[1]
    return data


def centred(values, group, weights):
    """values minus their weighted mean within the group."""
    n = int(group.max()) + 1
    total = torch.zeros(n, device=values.device).index_add_(0, group, weights * values)
    count = torch.zeros(n, device=values.device).index_add_(0, group, weights)
    return values - (total / count.clamp_min(1e-9))[group]


def measures(logit, data):
    wins, group, first = data["wins"], data["group"], data["first"]
    played = (~wins.isnan()).sum(1).float()
    mean, p = wins.nanmean(1), logit.sigmoid()
    ok = played > 1
    noise = (wins.nansum(1) / played - (wins.nansum(1) / played) ** 2) / (played - 1).clamp_min(1)  # variance of the mean
    result = dict(bce=F.binary_cross_entropy_with_logits(logit[ok], mean[ok]).item(),
                  mse=(((p - mean) ** 2 - noise)[ok].mean()).item())
    weights = ok.float()
    dp, dw = centred(p, group, weights)[ok], centred(torch.nan_to_num(mean), group, weights)[ok]
    result["slope"] = ((dp * dw).sum() / (dp ** 2).sum()).item()  # real difference per claimed difference
    # Per position: the line the value picks, and the best line by one half of the results, counted with the other half.
    half = wins.shape[1] // 2
    halves = [wins[:, :half].nanmean(1), wins[:, half:].nanmean(1)]
    gains, ideal, games = [], [], []
    order = torch.argsort(group, stable=True).cpu().numpy()
    g, f, w, v = (x.cpu().numpy()[order] for x in (group, first, mean, p))
    h = [x.cpu().numpy()[order] for x in halves]
    seeds = data["seed"].cpu().numpy()[order]
    for rows in np.split(np.arange(len(g)), np.flatnonzero(np.diff(g)) + 1):
        if not f[rows].any() or np.isnan(np.stack([h[0][rows], h[1][rows]])).any():
            continue
        own = rows[f[rows]][0]
        gains.append(w[rows[v[rows].argmax()]] - w[own])
        ideal.append(sum(h[1 - i][rows[h[i][rows].argmax()]] - h[1 - i][own] for i in (0, 1)) / 2)
        games.append(seeds[rows[0]])
    if len(gains) > 1:
        result["gain"], result["gain_se"] = bootstrap(np.array(gains), np.array(games))
        result["best_possible"], result["best_se"] = bootstrap(np.array(ideal), np.array(games))
    return result


def show(label, m):
    text = f"{label}: BCE {m['bce']:.4f}, MSE {m['mse']:.4f}, real per claimed difference {m['slope']:.2f}"
    if "gain" in m:
        text += f", gain {100 * m['gain']:+.2f} +-{100 * m['gain_se']:.2f} points (chosen by half the results {100 * m['best_possible']:+.2f} +-{100 * m['best_se']:.2f})"
    print(text, flush=True)


def pair_loss(logit, data, pair_weight):
    """Cross entropy with the mean result, and the squared error of the differences within a position. The noise of the results
    does not depend on the value, so the minimum is at the true differences."""
    played = (~data["wins"].isnan()).sum(1).float()
    mean = torch.nan_to_num(data["wins"].nanmean(1))
    weights = played / played.mean()
    bce = (F.binary_cross_entropy_with_logits(logit, mean, reduction="none") * weights).mean()
    difference = centred(logit.sigmoid(), data["group"], weights) - centred(mean, data["group"], weights)
    return bce + pair_weight * (weights * difference ** 2).mean()


def train(args, model, vocab, data):
    held = data["seed"] % 10 == 0
    val, fit = select(data, held), select(data, ~held)
    print(f"{int(fit['group'].max()) + 1} positions, {len(fit['group'])} lines to learn from; held out {int(val['group'].max()) + 1} positions")
    show("before", measures(val["logit"], val))
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    head = model.value_head.requires_grad_(True)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-3)
    starts = torch.searchsorted(fit["group"], torch.arange(int(fit["group"].max()) + 2, device=args.device))
    best, kept = None, {key: value.clone() for key, value in head.state_dict().items()}
    generator = torch.Generator().manual_seed(0)
    logit = lambda rows: model.value_outputs(rows["rep"], rows["rep"].new_zeros(len(rows["rep"]), model.config.policy_hidden))["value_logit"]
    objective = lambda: pair_loss(logit(val), val, args.pair_weight).item()
    with torch.no_grad():
        best = objective()
    for epoch in range(1, args.epochs + 1):
        head.train()
        for positions in torch.randperm(len(starts) - 1, generator=generator).split(args.batch):
            rows = torch.cat([torch.arange(starts[i], starts[i + 1], device=args.device) for i in positions])
            loss = pair_loss(logit(select(fit, rows)), select(fit, rows), args.pair_weight)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        head.eval()
        with torch.no_grad():
            now = objective()
            show(f"epoch {epoch} ({now:.4f})", measures(logit(val), val))
        if now < best:
            best, kept = now, {key: value.clone() for key, value in head.state_dict().items()}
    head.load_state_dict(kept)
    with torch.no_grad():
        show("kept", measures(logit(val), val))
    trainer.save_checkpoint(args.out, model, vocab, **trainer.checkpoint_metadata(args.ckpt))
    print(f"saved {args.out}")


def main():
    from eval_autostone import add_runtime_options

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_subparsers(dest="mode", required=True)
    make = modes.add_parser("make")
    make.add_argument("--first", type=int, default=96000000)
    make.add_argument("--seeds", type=int, default=100)
    make.add_argument("--workers", type=int, default=64)
    make.add_argument("--procs", type=int, default=2)
    make.add_argument("--share", type=float, default=0.05, help="Share of the decisions that become positions.")
    make.add_argument("--lines", type=int, default=5)
    make.add_argument("--line-temp", type=float, default=1.5)
    make.add_argument("--replicates", type=int, default=16)
    make.add_argument("--placement-rule", type=int, default=None)
    add_runtime_options(make)
    fit, score = modes.add_parser("train"), modes.add_parser("score")
    for part in (fit, score):
        part.add_argument("--data", nargs="+", required=True)
        part.add_argument("--device", default="cuda")
    fit.add_argument("--lr", type=float, default=1e-4)
    fit.add_argument("--epochs", type=int, default=20)
    fit.add_argument("--batch", type=int, default=256, help="Positions per step.")
    fit.add_argument("--pair-weight", type=float, default=10.0)
    for part in (make, fit, score):
        part.add_argument("--ckpt", type=Path, required=True)
    for part in (make, fit):
        part.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "make":
        run_workers(args, "autostone-value-pairs", dict(share=args.share, lines=args.lines, line_temp=args.line_temp, replicates=args.replicates))
        return
    started = time.perf_counter()
    model, vocab = trainer.load_checkpoint(args.ckpt, args.device)
    paths = sorted(path for pattern in args.data for path in glob.glob(pattern))
    data = features(model, vocab, paths, args.device)
    print(f"{len(data['group'])} lines read in {time.perf_counter() - started:.0f} s")
    if args.mode == "train":
        train(args, model, vocab, data)
    else:
        held = select(data, data["seed"] % 10 == 0) if (data["seed"] % 10 == 0).any() else data
        show("held out", measures(held["logit"], held))
        show("all", measures(data["logit"], data))


if __name__ == "__main__":
    main()
