"""Raza DH's loop: measure and teach (AutoStoneLoopTeach.cs). One command per step:

    python exp/loop_teach.py --ckpt CKPT --decks HOT --infer-decks ALL --replays R.jsonl --out turns.jsonl     script and policy on the same turns
    python exp/loop_teach.py --analyze turns.jsonl ...                                                        table
    python exp/loop_teach.py --play --ckpt CKPT [--taught TAUGHT --arms 0,3,4] --decks HOT --replays R.jsonl --out play.jsonl     whole games
    python exp/loop_teach.py --examples turns.jsonl --anchors normal.jsonl.gz --out DIR/teach                 data for exp/teach_offline.py
"""
import argparse
import gzip
import json
import random
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP))


def analyze(path):
    rows = []
    for line in open(path, "rb"):
        r = json.loads(line); r["steps"] = [len(e["Steps"]) for e in r["Examples"]]; r["chances"] = [c for e in r["Examples"] for c in e["Chances"]]; r.pop("Examples"); rows.append(r)
    kill, policy = (np.array([r[k] for r in rows]) for k in ("Kill", "PolicyKill"))
    games = np.array([r["Seed"] for r in rows]); held = np.array([r["Held"] for r in rows])
    print(f"{path}: {len(rows)} turns that can pay for the pieces, in {len(set(games))} games")
    print(f"{'script kills':14}{'turns':>7}{'script':>9}{'policy':>9}{'powers s/p':>13}{'enemy Health':>14}")
    def show(name, m):
        if not m.any():
            return
        part = [r for r, x in zip(rows, m) if x]
        error = np.std(policy[m]) / m.sum() ** .5
        print(f"{name:14}{m.sum():7}{100 * kill[m].mean():8.1f}%{100 * policy[m].mean():8.1f}%{np.mean([r['Powers'] for r in part]):7.1f} /{np.mean([r['PolicyPowers'] for r in part]):4.1f}"
              f"{np.mean([r['Health'] for r in part]):12.1f}   +-{100 * error:.1f}")
    for name, m in (("all", kill >= 0), ("0", kill == 0), ("0-10%", (kill > 0) & (kill < .1)), ("10-30%", (kill >= .1) & (kill < .3)), ("30-60%", (kill >= .3) & (kill < .6)), ("60%+", kill >= .6),
                    ("held, 30%+", held & (kill >= .3)), ("held, <30%", held & (kill < .3))):
        show(name, m)
    c = np.array([x for r in rows for x in r["chances"]])
    if len(c):
        print(f"examples: {sum(len(r['steps']) for r in rows)} turns, {sum(map(sum, (r['steps'] for r in rows)))} moves; policy's chance of the script's move: below 1% {100 * (c < .01).mean():.0f}%, 1-10% {100 * ((c >= .01) & (c < .1)).mean():.0f}%, above 50% {100 * (c > .5).mean():.0f}%, geometric mean {np.exp(np.log(np.maximum(c, 1e-4)).mean()):.3f}")


def labelled(step):
    """The chosen move as the only right answer, in the form exp/teach_offline.py reads."""
    n = len(step["Actions"])
    step.update(SearchQ=[0. if a == step["ChosenIdx"] else -20. for a in range(n)], SearchVisits=[1] * n, RootValueLogit=0., OldLogProb=0.)


def recorded(paths):
    """Games of autostone-loop-play record=1: every move of a rule, won or lost (the result goes to the value head)."""
    games, source = [], {}
    for path in map(str, paths):
        for line in (gzip.open(path, "rb") if path.endswith(".gz") else open(path, "rb")):
            g = json.loads(line)
            g["Seed"] = source.setdefault(g["Seed"], len(source))
            for step in g["Steps"]:
                labelled(step)
            g.update(Turn0Samples=[], EotSamples=[], EventsSeat1=[], EventsSeat2=[], NoEffects=True, Outcomes=None)
            games.append(json.dumps(g).encode())
    print(f"{len(games)} recorded games of {len(source)} deals")
    return games


def examples(paths, anchors, out, parts=8, least_gain=.1, record=()):
    """The script's winning turns, where it wins clearly more often than the policy, as labelled decisions for exp/teach_offline.py, mixed with normal
    games (anchors, .gz) that keep the policy as it is. Writes out-0.jsonl.gz ..."""
    games, turns, source = [], 0, {}
    for path in paths:
        for line in open(path, "rb"):
            r = json.loads(line)
            if r["Held"] or r["Kill"] < r["PolicyKill"] + least_gain:
                continue
            won = [e["Steps"] for e in r["Examples"] if e["Win"]]
            turns += bool(won)
            number = source.setdefault(r["Seed"], len(source))  # teach_offline.py holds out seed % 10 == 0: every tenth game
            for i, steps in enumerate(won):
                for step in steps:
                    labelled(step)
                seat = r["Seat"]
                games.append(json.dumps({"Seed": number, "Seat": seat, "GroupId": i, "Primary": r["Primary"], "Opponent": r["Opponent"], "Winner": seat, "Turns": r["Turn"], "Steps": steps,
                                         "Turn0Samples": [], "EotSamples": [], "EventsSeat1": [], "EventsSeat2": [], "NoEffects": True, "Outcomes": None}).encode())
    games += recorded(record)
    examples = len(games)
    for path in anchors:
        games += [line.rstrip() for line in gzip.open(path, "rb") if line.strip()]
    random.Random(0).shuffle(games)
    for i in range(parts):
        with gzip.open(f"{out}-{i}.jsonl.gz", "wb", 1) as f:
            f.write(b"\n".join(games[i::parts]) + b"\n")
    print(f"{examples} example turns from {turns} positions, {len(games) - examples} normal games")


ARMS = {0: "policy", 1: "launch", 2: "early star", 3: "both rules", 4: "taught", 5: "launch, star w/ pair", 6: "launch, star if idle", 7: "launch + portals", 8: "portals, star if idle", 9: "launch + room", 10: "room + two Roaches", 11: "second Roach if it pays", 12: "no second Roach"}


def analyze_play(path):
    """autostone-loop-play: whole games from the first moment a rule applies (AutoStoneLoopTeach.cs). One game counts once; the first arm is the base."""
    rows = [json.loads(line) for line in open(path, "rb")]
    arms = [ARMS.get(a, f"portal parts {a}") for a in rows[0]["Arms"]]
    win = np.array([[np.mean(a) for a in r["Win"]] for r in rows]); launch = np.array([r["Launch"] for r in rows]); star = np.array([r.get("Star", False) for r in rows])
    launches = np.array([r["Launches"] for r in rows])
    print(f"{path}: {len(rows)} games\n{'':26}{'games':>6}" + "".join(f"{a:>22}" for a in arms))
    for name, m in (("all", launch | True), ("starts with a launch", launch), ("starts with the star", ~launch), ("launch, star ready", launch & star), ("launch, star to cast", launch & ~star), ("two Roaches there", np.array([r.get("Pair", False) for r in rows]))):
        if not m.any():
            continue
        d = 100 * (win[m] - win[m][:, :1])
        print(f"{name:26}{m.sum():6}" + "".join(f"{100 * w:9.1f}%" + (f" {a:+5.1f} +-{b:.1f}" if i else " " * 12) for i, (w, a, b) in enumerate(zip(win[m].mean(0), d.mean(0), d.std(0) / m.sum() ** .5))))
    for key, text in (("Powers", "most powers in a turn"), ("Drawn", "cards drawn"), ("Portals", "highest portal"), ("Launches", "turns with all three"), ):
        print(f"{text:26}{'':6}" + "".join(f"{x:9.2f}{'':13}" for x in np.mean([r[key] for r in rows], 0)))


def main():
    from eval_autostone import add_runtime_options

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--analyze", nargs="+")
    parser.add_argument("--examples", nargs="+")
    parser.add_argument("--analyze-play", nargs="+")
    parser.add_argument("--taught", type=Path, help="With --play: this model as arm 4.")
    parser.add_argument("--play", action="store_true", help="Whole games (AutoStoneLoopPlay).")
    parser.add_argument("--arms", default="0,1,2,3", help="0 policy, 1 launch, 2 early star, 3 both, 4 taught model.")
    parser.add_argument("--start", default="early", choices=("early", "launch"), help="With --play: from the first moment of any rule, or of a launch.")
    parser.add_argument("--record", action="store_true", help="With --play: write the games of both rules as examples.")
    parser.add_argument("--show", default="", help="With --play: write only these playouts for the replay page, seed:seat:shuffle:arm;... (arms as above).")
    parser.add_argument("--replicates", type=int, default=16)
    parser.add_argument("--recorded", nargs="*", default=[], help="Files of --play --record: their moves as examples (with or without --examples).")
    parser.add_argument("--anchors", nargs="*", default=[])
    parser.add_argument("--ckpt", type=Path)
    parser.add_argument("--replays", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--worlds", type=int, default=24)
    parser.add_argument("--tries", type=int, default=8)
    parser.add_argument("--min-kill", type=float, default=.3)
    parser.add_argument("--threads", type=int, default=12)
    add_runtime_options(parser)
    args = parser.parse_args()
    for path in args.analyze_play or ():
        analyze_play(path)
    if args.analyze_play:
        return
    if args.play:
        from contextlib import nullcontext
        from autostone_gpu_server import gpu_spec
        from teacher_check import run_workers
        from train_autostone import gpu_server
        args.first, args.seeds, args.workers, args.procs, args.placement_rule = 1, 1, args.threads, 1, None
        with gpu_server(args, args.taught) if args.taught else nullcontext() as port:
            run_workers(args, "autostone-loop-play", {"in": args.replays.resolve(), "worlds": args.worlds, "replicates": args.replicates, "threads": args.threads, "arms": args.arms, "from": args.start,
                                                     **({"taught": gpu_spec(port, 0)} if args.taught else {}), **({"record": 1} if args.record else {}), **({"show": args.show} if args.show else {})})
        return None if args.show or args.record else analyze_play(args.out)
    if args.examples or args.recorded:
        return examples(args.examples or [], args.anchors, args.out, record=args.recorded)
    if not args.analyze:
        from teacher_check import run_workers
        args.first, args.seeds, args.workers, args.procs, args.placement_rule = 1, 1, args.threads, 1, None
        run_workers(args, "autostone-loop-teach", {"in": args.replays.resolve(), "worlds": args.worlds, "tries": args.tries, "min_kill": args.min_kill, "threads": args.threads})
        args.analyze = [args.out]
    for path in args.analyze:
        analyze(path)


if __name__ == "__main__":
    main()
