"""Run from repo root against one already running AutoStone server slot."""
import argparse
import json
import random
import statistics
import subprocess
import time
from collections import defaultdict
from pathlib import Path


PAIRS = ("gp", "bp", "bg")  # gumbel, policy, beam
MODES = {"p": "legacy", "b": "beam_ev", "g": "gumbel"}


def run(args, name, *options):
    rollout = name.startswith("rollout")
    target = args.out / (name + ".jsonl")
    if target.exists():
        raise FileExistsError(target)
    command = [args.dotnet, "exp/bin/Release/net10.0/Experiment.dll",
               "autostone-rollout" if rollout else "autostone-duel",
               "model=" + args.model, "opp_model=" + ("self" if rollout else args.model),
               "decks=" + args.decks, "lethal_ms=0", "mull_draws=4", *options, "out=" + str(target)]
    print(" ".join(command), flush=True)
    start = time.perf_counter()
    result = subprocess.run(command, stdout=subprocess.PIPE, check=True)
    seconds = time.perf_counter() - start
    stats = json.loads(result.stdout)
    if stats["errors"]:
        raise ValueError(stats)
    if rollout:
        stats = dict(workers=int(name.split("-")[1]), seconds=seconds, stats=stats)
        name = name.replace("rollout", "speed")
    (args.out / (name + ".json")).write_text(json.dumps(stats), encoding="utf8")
    print(stats, flush=True)


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            yield json.loads(line)


def speed(folder, workers):
    metrics = json.loads((folder / f"speed-{workers}.json").read_text(encoding="utf-8-sig"))
    sec = metrics["seconds"]
    games = total = nonforced = choices = 0
    offers = defaultdict(set)
    for game in rows(folder / f"rollout-{workers}.jsonl"):
        games += 1
        for step in game["Steps"]:
            actions = step["Actions"]
            total += 1
            nonforced += len(actions) > 1
            if actions and actions[0]["ActionType"] == 4:
                choices += 1
                for act in actions:
                    if act["TargetCardId"]:
                        offers[act["SourceCardId"]].add(act["TargetCardId"])
    assert games == metrics["stats"]["games"] and total == metrics["stats"]["steps"]
    assert metrics["stats"]["max_distinct_search_roots"] == metrics["stats"]["errors"] == 0
    return dict(workers=workers, games=games, steps=total, nonforced=nonforced, seconds=sec,
                games_h=games*3600/sec, steps_s=total/sec, nonforced_s=nonforced/sec,
                choices=choices, observed_options=len(set().union(*offers.values())),
                most_options=sorted(((len(v), k) for k, v in offers.items()), reverse=True)[:5])


def duel(folder, pair):
    groups = defaultdict(dict)
    wins = draws = losses = 0
    decks = set()
    for reverse in (False, True):
        name = pair[::-1] if reverse else pair
        for game in rows(folder / (name + ".jsonl")):
            seed, seat, winner = (game[key] for key in ("Seed", "Seat", "Winner"))
            key = (reverse, seat)
            if winner not in (0, 1, 2) or key in groups[seed]:
                raise ValueError(game)
            matchup = (game["Primary"], game["Opponent"])
            decks.update(matchup)
            win = winner == (3-seat if reverse else seat)
            groups[seed][key] = (matchup, int(win))
            wins += win
            draws += winner == 0
            losses += winner != 0 and not win
    rates = []
    for group in groups.values():
        assert len(group) == 4 and len({v[0] for v in group.values()}) == 1
        rates.append(sum(v[1] for v in group.values()) / 4)
    rng = random.Random(1234)
    rates.sort()
    boot = sorted(sum(rng.choices(rates, k=len(rates))) / len(rates) for _ in range(10000))
    return dict(pair=pair, seeds=len(rates), decks=len(decks), wins=wins, draws=draws,
                losses=losses, winrate=statistics.mean(rates), seed_bootstrap95=[boot[249], boot[9749]])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["speed", "forward", "reverse", "summary"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dotnet", default="dotnet")
    p.add_argument("--model", default="gpu:127.0.0.1:18765/0")
    p.add_argument("--decks", default="exp/standard-decks-v3722.json")
    p.add_argument("--seeds", type=int, default=64)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "summary":
        print(json.dumps({"speed": [speed(args.out, w) for w in (4, 16, 32)],
                          "duels": [duel(args.out, pair) for pair in PAIRS]}, indent=2))
    elif args.stage == "speed":
        for w in (4, 16, 32):
            run(args, f"rollout-{w}", "first=7750000", "seeds=48", "temp=1", "rollout_k=1", f"workers={w}")
    else:
        for pair in PAIRS:
            a, b = pair[::-1] if args.stage == "reverse" else pair
            run(args, a+b, "first=7760000", "workers=24", f"seeds={args.seeds}",
                "search_mode="+MODES[a], "opp_search_mode="+MODES[b],
                "rollout_k="+("1" if a == "p" else "16"), "opp_rollout_k="+("1" if b == "p" else "16"),
                "gumbel_scale=0", "opp_gumbel_scale=0")
