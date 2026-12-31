"""Is the slot head learning, or fitting noise? Scores versions of the head on games none of them was trained on.

    python exp/slot_score.py --run DIR --round 504 iter-0500.pt iter-0503.pt

The games of round 504 were played by round 503. For another version P the sum over a game's slot decisions of (P(slot) / played(slot) - 1) *
advantage estimates how many more games it would win than round 503 (first order; standard error over games). Without bias as long as round 504
was not used to train P. Negative numbers for the earlier versions mean progress."""

import argparse
import glob
import json
import multiprocessing
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_autostone as trainer  # noqa: E402
from slot_only import slot_features, slot_shares  # noqa: E402

SETTINGS = {}


def start_worker(*settings):
    torch.set_num_threads(1)
    SETTINGS.update(zip(("vocab", "args", "config"), settings))


def read_file(path):
    out = []
    with open(path, encoding="utf-8") as source:
        for text in source:
            game = json.loads(text)
            if game["Winner"] in (0, 1, 2):
                game["Turn0Samples"], game["EotSamples"] = [], []
                encoded = trainer.encode_trajectory(game, SETTINGS["vocab"], SETTINGS["args"], None, False, SETTINGS["config"])
                slim = trainer._slim_game(game)
                slim["EventsSeat1"] = slim["EventsSeat2"] = []
                out.append((slim, (None, encoded[1])))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--files", type=int, default=24)
    parser.add_argument("--procs", type=int, default=12)
    parser.add_argument("versions", nargs="+")
    a = parser.parse_args()
    state = sorted(a.run.glob("iter-*.state.pt"))[-1]
    args = SimpleNamespace(**torch.load(state, map_location="cpu", weights_only=False)["args"])
    for key, value in vars(args).items():  # the state keeps numbers as text
        try:
            setattr(args, key, float(value) if isinstance(value, str) else value)
        except ValueError:
            pass
    args.device, args.mode, args.bf16 = "cuda", "ppo", True
    model, vocab = trainer.load_checkpoint(a.run / f"iter-{a.round - 1:04d}.pt", "cuda")
    model.eval()
    files = sorted(glob.glob(str(a.run / f"rollout-{a.round:04d}-*-part*.jsonl")))
    files = files[:: max(1, len(files) // a.files)][:a.files]
    plain = SimpleNamespace(mode="ppo", in_turn_vf_weight=1.0, eot_vf_weight=0.0, turn0_weight=0.0, label_smoothing=0.0, soft_kl_weight=0.0)
    with multiprocessing.get_context("spawn").Pool(a.procs, start_worker, (vocab, plain, model.config)) as pool:
        pairs = [pair for part in pool.imap(read_file, files) for pair in part]
    games, encoded = [p[0] for p in pairs], [p[1] for p in pairs]
    targets = trainer.ppo_row_targets(games, encoded, args)
    store = trainer.PackedRound.from_encoded(encoded, "cuda", "cpu", False, model.config)
    data = slot_features(model, store, games, encoded, targets, args, trainer.autocast, trainer.ppo_policy_row, trainer.SLOT_CODE)
    adv = data["advantage"] - data["advantage"].mean()
    game, seats = data["game"].cpu().numpy(), []
    for g, step in zip(game, data["step"].cpu().numpy()):
        seats.append(games[g]["Steps"][step]["Seat"])
    deck = np.array([(games[g]["Primary"] if games[g]["Seat"] == seat else games[g]["Opponent"]).split(" #")[0] for g, seat in zip(game, seats)])
    side = game * 2 + np.array(seats) - 1
    print(f"round {a.round}: {len(files)} files, {len(games)} games, {len(game)} slot decisions of {len(set(side))} players")
    everything = torch.arange(len(game), device="cuda")
    pick = lambda share: share.gather(1, data["taken"][:, None]).squeeze(1)
    with torch.no_grad():
        played = pick(torch.cat([slot_shares(model.slot_head, data, i) for i in everything.split(16384)]))
        for name in a.versions:
            head = trainer.load_checkpoint(a.run / name, "cuda")[0].eval().slot_head
            share = torch.cat([slot_shares(head, data, i) for i in everything.split(16384)])
            ratio = (pick(share) - played).exp()
            each = ((ratio - 1) * adv).double().cpu().numpy()
            text = []
            for label in ["all", "Warlock", *[d for d, _ in sorted(((d, (deck == d).sum()) for d in set(deck)), key=lambda x: -x[1])]]:
                at = np.ones(len(deck), bool) if label == "all" else np.char.find(deck, label) >= 0 if label == "Warlock" else deck == label
                sums = np.bincount(np.unique(side[at], return_inverse=True)[1], each[at])
                text.append(f"{label} {100 * sums.mean():+.2f} +-{100 * sums.std() / len(sums) ** .5:.2f}")
            print(f"{name} against round {a.round - 1}, points of win rate: " + ", ".join(text) + f"; largest ratio {ratio.max():.1f}", flush=True)


if __name__ == "__main__":
    main()
