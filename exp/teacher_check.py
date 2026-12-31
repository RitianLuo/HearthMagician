"""Is the search right where it disagrees with the policy? Positions of the policy's own games; every move that the policy
or one of two searches wants is played to the end by the policy (autostone-teacher-check, AutoStoneTeacher.cs).

    python exp/teacher_check.py --ckpt weights/model.pt --decks harold-cthun --out check.jsonl --seeds 600 --b turn_search=32
    python exp/teacher_check.py --analyze check.jsonl
"""

import argparse
import glob
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parent


def bootstrap(values, games, rounds=2000):
    """Mean and standard error; positions of one game are resampled together."""
    ids, index = np.unique(games, return_inverse=True)
    sums, counts = np.bincount(index, values), np.bincount(index)
    draws = np.random.default_rng(0).integers(0, len(ids), (rounds, len(ids)))
    return values.mean(), (sums[draws].sum(1) / counts[draws].sum(1)).std()


def analyze(paths):
    rows = [json.loads(line) for path in paths for line in open(path, encoding="utf-8")]
    games = {row["Seed"] for row in rows}
    print(f"{len(games)} games, {len(rows)} checked positions")
    for row in rows:
        row["wins"] = {move["Idx"]: np.array(move["Wins"]) for move in row["Moves"]}
    names = "ABCDEFGHIJKLMNOP"[:len(rows[0]["Picks"])]

    def gain(row, one, other):
        a, b = row["wins"][one], row["wins"][other]
        ok = (a >= 0) & (b >= 0)
        return float((a[ok] - b[ok]).mean()) if ok.any() else np.nan

    def show(label, values, seeds):
        values, seeds = np.array(values, float), np.array(seeds)
        ok = ~np.isnan(values)
        if ok.sum() < 2:
            return
        mean, error = bootstrap(values[ok], seeds[ok])
        print(f"  {label}: {100 * mean:+.2f} +-{100 * error:.2f} points ({ok.sum()} positions)")

    for k, name in enumerate(names):
        changed = [row for row in rows if row["Picks"][k]["Idx"] not in (row["Top"], -1)]
        true = np.array([gain(row, row["Picks"][k]["Idx"], row["Top"]) for row in changed])
        seeds = np.array([row["Seed"] for row in changed])
        claimed = np.array([np.nan if None in (row["Picks"][k]["Ev"], row["Picks"][k]["EvPolicy"])
                            else row["Picks"][k]["Ev"] - row["Picks"][k]["EvPolicy"] for row in changed])
        print(f"search {name}: another move than the policy in {len(changed)} = {100 * len(changed) / len(rows):.1f}%; "
              f"claimed gain {100 * np.nanmean(claimed):+.2f} points")
        show("true gain", true, seeds)
        for low, high in ((-1, .02), (.02, .05), (.05, .1), (.1, 1.1)):
            part = (claimed >= low) & (claimed < high)
            if part.any():
                show(f"claimed {100 * low:.0f}..{100 * high:.0f} (mean {100 * claimed[part].mean():+.1f})", true[part], seeds[part])
        prior = np.array([next(m["Prob"] for m in row["Moves"] if m["Idx"] == row["Picks"][k]["Idx"]) for row in changed])
        for low, high in ((0, .02), (.02, .1), (.1, .3), (.3, 1)):
            part = (prior >= low) & (prior < high)
            show(f"policy gave the move {100 * low:.0f}..{100 * high:.0f}%", true[part], seeds[part])
        # Slope of the true on the claimed gain: below 1 the search promises too much (both are measured with noise).
        ok = ~np.isnan(true) & ~np.isnan(claimed)
        if ok.sum() > 10:
            print(f"  slope true on claimed {np.polyfit(claimed[ok], true[ok], 1)[0]:.2f}")
    if len(names) > 1:
        # Per checked position, 0 where the search keeps the policy's move or picks what A picks. The first number is what counts.
        print("all positions: gain over the policy | against A where both could be played | time per search against A")
        for k, name in enumerate(names):
            ok = [row for row in rows if -1 not in (row["Picks"][k]["Idx"], row["Picks"][0]["Idx"])]
            seeds = np.array([row["Seed"] for row in ok])
            over = lambda row, other: 0.0 if row["Picks"][k]["Idx"] == other else gain(row, row["Picks"][k]["Idx"], other)
            own = np.array([over(row, row["Top"]) for row in ok]); versus = np.array([over(row, row["Picks"][0]["Idx"]) for row in ok])
            (a, b), (c, d) = (bootstrap(x[~np.isnan(x)], seeds[~np.isnan(x)]) for x in (own, versus))
            cost = sum(row["Picks"][k].get("Ms", 0) for row in ok) / max(1e-9, sum(row["Picks"][0].get("Ms", 0) for row in ok))
            print(f"  {name}: {100 * a:+.3f} +-{100 * b:.3f} | {100 * c:+.3f} +-{100 * d:.3f} | {cost:.2f}")
    if len(names) == 2:
        both = [row for row in rows if -1 not in (row["Picks"][0]["Idx"], row["Picks"][1]["Idx"])]
        differ = [row for row in both if row["Picks"][0]["Idx"] != row["Picks"][1]["Idx"]]
        print(f"searches differ in {len(differ)} = {100 * len(differ) / max(1, len(both)):.1f}%")
        show("B minus A where they differ", [gain(row, row["Picks"][1]["Idx"], row["Picks"][0]["Idx"]) for row in differ],
             [row["Seed"] for row in differ])


def run_workers(args, name, options):
    """Run a C# command that plays games of --ckpt over --procs processes; one output file (args.out)."""
    sys.path.insert(0, str(EXP))
    from autostone_gpu_server import gpu_spec
    from eval_autostone import split_seed_ranges
    from train_autostone import checkpoint_rules, deck_pool_info, gpu_server, worker_command, worker_deck_options

    args.decks_info = deck_pool_info(args.decks)
    args.infer_decks_info = deck_pool_info(args.infer_decks) if args.infer_decks else None
    if args.placement_rule is None:
        args.placement_rule = checkpoint_rules(str(args.ckpt))["placement_rule"]
    options = dict(options, placement_rule=args.placement_rule)
    out, started = args.out.resolve(), time.perf_counter()
    out.parent.mkdir(parents=True, exist_ok=True)
    parts = []
    with gpu_server(args, args.ckpt) as port:
        for i, (first, seeds) in enumerate(split_seed_ranges(args.first, args.seeds, args.procs)):
            part = out.with_name(f"{out.name}.part{i}")
            log = open(f"{part}.log", "w", encoding="utf-8")
            command = worker_command(args, name, first=first, seeds=seeds, workers=max(1, args.workers // args.procs),
                                     model=gpu_spec(port, 0), out=part, **options, **worker_deck_options(args))
            parts.append((part, subprocess.Popen(command, cwd=EXP, stdout=log, stderr=subprocess.STDOUT)))
        try:
            codes = [process.wait(max(1, started + args.timeout - time.perf_counter())) for _, process in parts]
        finally:
            for _, process in parts:
                if process.poll() is None:
                    process.kill()
    for part, _ in parts:
        print(Path(f"{part}.log").read_text(encoding="utf-8").strip().splitlines()[-1][:300])
    if any(codes):
        raise SystemExit(f"worker exit codes {codes}, see {out.name}.part*.log")
    with open(out, "wb") as whole:
        for part, _ in parts:
            whole.write(part.read_bytes())
            part.unlink()
    print(f"{time.perf_counter() - started:.0f} s")
    return out


def main():
    sys.path.insert(0, str(EXP))
    from eval_autostone import add_runtime_options

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--analyze", nargs="+")
    parser.add_argument("--ckpt", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--first", type=int, default=97000000)
    parser.add_argument("--seeds", type=int, default=100, help="Games the positions come from.")
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--procs", type=int, default=2)
    parser.add_argument("--share", type=float, default=0.05, help="Share of all decisions that is checked.")
    parser.add_argument("--replicates", type=int, default=16)
    parser.add_argument("--placement-rule", type=int, default=None)
    parser.add_argument("--a", action="append", default=[], metavar="KEY=VALUE", help="Search A: change to the tuned search.")
    parser.add_argument("--b", action="append", default=[], metavar="KEY=VALUE", help="Search B, likewise. Without it only A.")
    parser.add_argument("--more", action="append", default=[], metavar="'KEY=VALUE ...'", help="Search C, D, ..., one option each.")
    add_runtime_options(parser)
    args = parser.parse_args()
    if args.analyze:
        return analyze([path for pattern in args.analyze for path in glob.glob(pattern)])
    searches = {f"a.{k}": v for k, v in (o.split("=", 1) for o in args.a)} | {
        f"b.{k}": v for k, v in (o.split("=", 1) for o in args.b)} | {"searches": 1 + bool(args.b) + len(args.more)} | {
        f"{chr(ord('b') + bool(args.b) + i)}.{k}": v for i, text in enumerate(args.more) for k, v in (o.split("=", 1) for o in text.split())}
    analyze([run_workers(args, "autostone-teacher-check", dict(check_share=args.share, replicates=args.replicates, **searches))])


if __name__ == "__main__":
    main()
