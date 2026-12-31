"""What do the known order mistakes cost (AutoStoneOrderFix.cs)? The policy (no search, likeliest move) plays itself; at every moment
where it attacks the enemy hero although the Securitybot (bot), the Demon Hunter's hero power (dh; dhx: with a weapon or an effect of the attack) or another area buff (buff) could
be played first, both moves are played to the end with the same shuffles.

    python exp/order_check.py --ckpt CKPT --decks HOT_DECKS --infer-decks ALL_DECKS --out OUT.jsonl --seeds 4000
    python exp/order_check.py --analyze OUT*.jsonl [--games N] [--use use.json]      N: games played, over all files
"""
import argparse
import collections
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP))
from teacher_check import bootstrap, run_workers


def analyze(paths, games=None, use=None):
    rows = [json.loads(line) for path in paths for line in open(path, encoding="utf-8")]
    for r in rows:
        a, b = np.array(r["A"]), np.array(r["B"])
        ok = a >= 0
        r["gain"] = float((b - a)[ok].mean()) if ok.any() else np.nan
        r["a"] = float(a[ok].mean()) if ok.any() else np.nan
        r["later"] = r["Later"] / max(1, len(a))
    rows = [r for r in rows if not np.isnan(r["gain"])]
    print(f"{len(rows)} moments with playouts, {len(rows[0]['A']) if rows else 0} each way; gain = the card first instead of the attack, points of win rate")

    def show(label, part):
        if len(part) < 2:
            return
        mean, error = bootstrap(np.array([r["gain"] for r in part]), np.array([r["Seed"] for r in part]))
        rate = f"{1000 * len(part) / games:6.1f}" if games else "     -"
        print(f"  {label[:44]:45}{len(part):5} {rate} per 1000 games | gain {100 * mean:+6.2f} +-{100 * error:.2f} | win rate {100 * np.mean([r['a'] for r in part]):5.1f}%"
              f" | attack {100 * np.mean([r['ProbA'] for r in part]):.0f}%, card {100 * np.mean([r['ProbB'] for r in part]):.0f}% | card still played later {100 * np.mean([r['later'] for r in part]):.0f}%")

    is_open = lambda r: .1 <= r["Value"] < .97
    for rule in ("bot", "dh", "dhx", "buff"):
        part = [r for r in rows if r["Rule"] == rule]
        show(rule, part)
        show("  open", [r for r in part if is_open(r)])
        show("  decided", [r for r in part if not is_open(r)])
        show("  card likely still played (>=50%)", [r for r in part if r["later"] >= .5])
        show("  card likely not played (<50%)", [r for r in part if r["later"] < .5])
    if not games:
        return
    # Both seats are watched: every game counts for two decks. Loss in points of win rate for a player of these decks.
    weights = json.load(open(use, encoding="utf-8"))["use"] if use else None
    print("win rate lost by a player, points:")
    total = lambda part: 100 * sum(r["gain"] for r in part) / (2 * games)
    for rule in ("bot", "dh", "dhx", "buff", "all"):
        part = [r for r in rows if rule in (r["Rule"], "all")]
        if not part:
            continue
        by_seed = collections.defaultdict(float)
        for r in part:
            by_seed[r["Seed"]] += r["gain"]
        error = 100 * sum(v * v for v in by_seed.values()) ** .5 / (2 * games)
        print(f"  {rule:5} every deck alike {total(part):+.3f} +-{error:.3f}", end="")
        if weights:
            w = {k: v / sum(weights.values()) for k, v in weights.items()}
            kinds = len(w)
            print(f" | by ladder share {100 * sum(r['gain'] * w.get(re.sub(' #.*', '', r['Primary']), 0) * kinds for r in part) / (2 * games):+.3f}", end="")
        print()
        if rule == "all" and weights:
            for deck in sorted(w):
                mine = [r for r in part if re.sub(" #.*", "", r["Primary"]) == deck]
                if len(mine) > 9:
                    print(f"      {deck:24} {kinds * total(mine):+.2f} ({len(mine)} moments)")


def main():
    from eval_autostone import add_runtime_options

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--analyze", nargs="+")
    parser.add_argument("--games", type=int)
    parser.add_argument("--use")
    parser.add_argument("--ckpt", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--first", type=int, default=98000000)
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--procs", type=int, default=2)
    parser.add_argument("--replicates", type=int, default=64)
    parser.add_argument("--placement-rule", type=int, default=None)
    parser.add_argument("--rules", default="all")
    add_runtime_options(parser)
    args = parser.parse_args()
    if args.analyze:
        return analyze([path for pattern in args.analyze for path in glob.glob(pattern)], args.games, args.use)
    analyze([run_workers(args, "autostone-order-check", dict(replicates=args.replicates, order_fix=args.rules))])


if __name__ == "__main__":
    main()
