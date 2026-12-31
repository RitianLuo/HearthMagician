"""Value loss on games that no training sees.

    value_test.py play MODEL OUT.jsonl --first N --seeds N [--device cpu]   policy self-play on --decks
    value_test.py score MODEL GAMES.jsonl OUT.npz              what MODEL predicts there (one card)
    value_test.py report OUT.npz [OUT2.npz ...]                one JSON line for all files together

Two sets are used: a fixed one (every model scores the same games) and one that each evaluated model plays itself.
Next to the BCE: skill = 1 - BCE / BCE of always guessing the mean result (compares sets of different difficulty) and
T, the temperature that would fit best (above 1: too sure of itself)."""
import argparse
import json
import sys
import time
import types
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parent


def play(args):
    import train_autostone as t
    from eval_autostone import run_sharded_workers
    from autostone_gpu_server import gpu_spec
    cpu = args.device == "cpu"
    settings = types.SimpleNamespace(device=args.device, inference_servers=1 if cpu else 2, bf16=not cpu,
                                     compile=False, port=0, dotnet=t.DEFAULT_DOTNET,
                                     worker=t.DEFAULT_WORKER, decks_info=t.deck_pool_info(t.resolve_deck_pool(args.decks)))
    if args.out.exists():
        raise FileExistsError(args.out)
    with t.gpu_server(settings, args.model) as port:
        def command(first, seeds, workers, out):
            return t.worker_command(settings, "autostone-rollout", first=first, seeds=seeds, workers=workers, group_k=1, temp=1.0,
                                    rollout_k=1, model=gpu_spec(port, 0), opp_model="self", out=out.resolve(), mull_mode="policy",
                                    mull_draws=4, **t.checkpoint_rules(str(args.model)), include_privileged=0, include_hand_labels=1,
                                    measure_missed_damage=0, outcomes=1, **t.worker_deck_options(settings))
        shards = run_sharded_workers(command, args.out, args.first, args.seeds, args.procs, args.workers, time.perf_counter() + 1200,
                                     required_stats=("games", "errors"))
    for report in shards:
        t.verify_worker_decks(report.get("decks"), settings)
    print(json.dumps(dict(games=sum(s["games"] for s in shards), errors=sum(s["errors"] for s in shards))))


def score(args):
    import torch
    import train_autostone as t
    torch.set_num_threads(2)
    model, vocab = t.load_checkpoint(str(args.model), args.device)
    model.eval()
    config = model.config
    options = types.SimpleNamespace(mode="ppo", in_turn_vf_weight=.25, turn0_weight=1.5, hp_target="current")
    kept = {name: [] for name in ("logit", "outcome", "seed", "deck", "delta", "delta_truth", "reply", "reply_truth")}

    def flush(games):
        packed = [t.encode_trajectory(game, vocab, options, config=config) for game in games]
        # One game at a time in the labels, so that every decision knows its game.
        for game, encoded in zip(games, packed):
            x, y = t.pack_trajectories([encoded], args.device, config=config)
            out = model.forward_game_trajectory(*x, return_aux=True)
            logit = out["value_logit"].float().cpu().numpy()
            kept["logit"].append(logit)
            kept["outcome"].append(y["outcome"].float().cpu().numpy())
            kept["seed"].append(np.full(len(logit), game["Seed"]))
            kept["deck"].append(np.full(len(logit), game["Primary"]))
            kept["delta"].append(out["pred_delta6"][y["delta_rows"], y["delta_chosen"]].float().cpu().numpy())
            kept["delta_truth"].append(y["delta6"].float().cpu().numpy())
            kept["reply"].append(out["reply6"][y["reply_rows"]][:, :config.effect_labels].float().cpu().numpy())
            kept["reply_truth"].append(y["reply6"].float().cpu().numpy())
    with torch.no_grad():
        for game in t.read_games([args.games]):
            flush([game])
    np.savez_compressed(args.out, **{name: np.concatenate(parts) for name, parts in kept.items()})
    print(json.dumps(dict(decisions=len(np.concatenate(kept["logit"])), games=len(kept["logit"]))))


def bce(logit, outcome):
    return np.logaddexp(0, logit) - outcome * logit


def best_temperature(logit, outcome):
    """Golden section search on log T; the loss has one minimum there."""
    low, high, ratio = np.log(.2), np.log(5), (5 ** .5 - 1) / 2
    loss = lambda x: bce(logit / np.exp(x), outcome).mean()
    while high - low > 1e-4:
        a, b = high - ratio * (high - low), low + ratio * (high - low)
        low, high = (low, b) if loss(a) < loss(b) else (a, high)
    return float(np.exp((low + high) / 2))


def summary(data):
    logit, outcome = data["logit"].astype(float), data["outcome"].astype(float)
    loss, mean = bce(logit, outcome), outcome.mean()
    guess = -(mean * np.log(mean) + (1 - mean) * np.log(1 - mean))
    _, game = np.unique(data["seed"], return_inverse=True)  # both seats of a seed share the deal
    total, count = np.bincount(game, loss), np.bincount(game)
    # Standard error of a ratio of sums over independent seeds.
    error = np.sqrt(((total - loss.mean() * count) ** 2).sum()) / count.sum()
    temperature = best_temperature(logit, outcome)
    out = dict(decisions=len(loss), seeds=len(count), value_bce=loss.mean(), value_bce_se=error, guess_bce=guess, skill=1 - loss.mean() / guess,
               T=temperature, value_bce_at_T=bce(logit / temperature, outcome).mean(), mean_p=(1 / (1 + np.exp(-logit))).mean(), mean_result=mean)
    from train_autostone import delta_names
    for head in ("delta", "reply"):
        gap, truth = np.abs(data[head] - data[f"{head}_truth"]).astype(float), data[f"{head}_truth"].astype(float)
        items, names = np.where(gap < 1, .5 * gap ** 2, gap - .5).mean(0), delta_names(truth.shape[1])
        out[f"{head}_loss"] = items.mean()
        out[f"{head}_items"] = {name: round(float(v), 5) for name, v in zip(names, items)}
        out[f"{head}_r2"] = {name: round(float(v), 3) for name, v in zip(names, 1 - (gap ** 2).mean(0) / np.maximum(truth.var(0), 1e-12))}
    decks = {str(deck): loss[data["deck"] == deck].mean() for deck in np.unique(data["deck"])}
    out["deck_bce"] = {deck: round(float(v), 4) for deck, v in sorted(decks.items(), key=lambda item: -item[1])}
    return {key: round(float(value), 5) if isinstance(value, (float, np.floating)) else value for key, value in out.items()}


def report(files):
    parts = [np.load(path) for path in files]
    return summary({name: np.concatenate([part[name] for part in parts]) for name in parts[0].files})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_subparsers(dest="mode", required=True)
    p = modes.add_parser("play")
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--first", type=int, required=True)
    p.add_argument("--seeds", type=int, required=True)
    p.add_argument("--workers", type=int, default=192)
    p.add_argument("--procs", type=int, default=6)
    p.add_argument("--decks", default="pool", help="Deck pool, name or path")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p = modes.add_parser("score")
    p.add_argument("model", type=Path)
    p.add_argument("games", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cuda")
    p = modes.add_parser("report")
    p.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    if args.mode == "report":
        print(json.dumps(report(args.files)))
    else:
        dict(play=play, score=score)[args.mode](args)


if __name__ == "__main__":
    sys.path.insert(0, str(EXP))
    main()
