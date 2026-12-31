"""Run paired AutoStone milestone duels or analyze existing duel JSONL."""

import argparse
from contextlib import ExitStack
from fractions import Fraction
import json
from collections import defaultdict
import math
from pathlib import Path
from shutil import copyfileobj
from statistics import mean, stdev
import subprocess
import sys
from tempfile import TemporaryFile
import time

EXP = Path(__file__).resolve().parent
Z95 = 1.959964
OPTIONAL_SEARCH_DEFAULTS = dict(q_agg="max", q_norm="none", q_norm_eps=0.01,
                                reply_mode="neural", reply_gate="always", reply_nodes=48,
                                reply_beta=0.25, reply_blend=1.0, reply_update_q=0,
                                eot_eval="neural", eot_h_lambda=0.0, v63_unistone=None, v63_hmix=None,
                                v63_nscale=None, v63_tf_blend=None, delta_v_beta=0.0,
                                sibling_log="off", sibling_teacher="none", end_turn_completion=0)


def add_runtime_options(parser):
    from train_autostone import DEFAULT_DECK_POOL, DEFAULT_DECKS, DEFAULT_DOTNET, DEFAULT_WORKER, resolve_deck_pool

    parser.add_argument("--dotnet", type=Path, default=DEFAULT_DOTNET)
    parser.add_argument("--worker", type=Path, default=DEFAULT_WORKER)
    parser.add_argument("--decks", type=resolve_deck_pool, default=DEFAULT_DECKS,
                        help=f"Deck pool for both seats: a pool name ({DEFAULT_DECK_POOL} by default) or a path. "
                             "Passed to the worker as an absolute path.")
    parser.add_argument("--infer-decks", type=resolve_deck_pool, default=None,
                        help="Public deck population for hidden-card inference (default: --decks).")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--inference-servers", type=int, default=1,
                        help="Inference server processes on the device, each with its own GIL; C# game threads are spread over them (default 1).")
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--timeout", type=int, default=14400)


def add_search_options(parser):
    parser.add_argument("--search-mode", choices=("gumbel", "legacy"), default="gumbel")
    parser.add_argument("--rollout-k", type=int, default=16)
    parser.add_argument("--gumbel-m", type=int, default=8)
    parser.add_argument("--rollout-temp", type=float, default=0.7)
    parser.add_argument("--plan-reuse", type=int, choices=(0, 1), default=1)
    parser.add_argument("--lethal-k", type=int, default=64)
    add_reply_search_options(parser)


def add_reply_search_options(parser):
    parser.add_argument("--q-agg", choices=("max", "mean", "world2max", "world2max_lethal"))
    parser.add_argument("--q-norm", choices=("none", "minmax"))
    parser.add_argument("--q-norm-eps", type=positive_finite_float)
    parser.add_argument("--reply-w", type=int, default=0)
    parser.add_argument("--reply-top", type=int, default=4)
    parser.add_argument("--reply-mode", choices=("neural", "beam", "v63_minimax", "neural_delta"))
    parser.add_argument("--reply-gate", choices=("always", "threat"))
    parser.add_argument("--reply-nodes", type=int)
    parser.add_argument("--reply-beta", type=float)
    parser.add_argument("--reply-blend", type=float)
    parser.add_argument("--reply-update-q", type=int, choices=(0, 1))
    parser.add_argument("--eot-eval", choices=("neural", "neural_h", "v63_static", "v63_fast", "v63_deep", "delta"))
    parser.add_argument("--end-turn-completion", type=int, choices=(0, 1))
    parser.add_argument("--delta-v-beta", type=finite_float)
    parser.add_argument("--sibling-log", choices=("off", "first", "all"))
    parser.add_argument("--sibling-teacher", choices=("none", "h", "v63_static", "v63_deep", "all",
                                                       "v63_minimax", "all_minimax", "neural_reply", "all_neural_reply"))
    parser.add_argument("--eot-h-lambda", type=finite_float)
    parser.add_argument("--v63-unistone")
    parser.add_argument("--v63-hmix", type=float)
    parser.add_argument("--v63-nscale", type=float)
    parser.add_argument("--v63-tf-blend", type=float)
    parser.set_defaults(**(OPTIONAL_SEARCH_DEFAULTS | {"q_norm": None}))


def finite_float(value):
    value = float(value)
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError("must be finite")
    return value


def positive_finite_float(value):
    value = finite_float(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be finite and greater than zero")
    return value


def nondefault_search_options(args):
    options = {key: value for key, default in OPTIONAL_SEARCH_DEFAULTS.items()
               if (value := getattr(args, key, None)) is not None and value != default}
    if options.get("eot_eval") == "delta":
        if getattr(args, "q_norm", None) == "none":
            raise ValueError("eot_eval=delta requires q_norm=minmax.")
        options["q_norm"] = "minmax"
    return options


def search_options(args):
    keys = ("search_mode", "rollout_k", "gumbel_m", "rollout_temp", "plan_reuse", "lethal_k", "reply_w", "reply_top")
    options = {key: getattr(args, key) for key in keys}
    options.update(nondefault_search_options(args))
    return options


def parse_worker_decks(stdout):
    """The deck pool line every AutoRun-based worker prints before playing."""
    reports = [json.loads(line.split(" ", 1)[1]) for line in stdout.splitlines()
               if line.startswith("AUTOSTONE_DECKS ")]
    return reports[-1] if reports else None


def split_seed_ranges(first, seeds, procs):
    if min(seeds, procs) < 1:
        raise ValueError("Seed and process counts must be positive")
    procs = min(seeds, procs)
    base, extra = divmod(seeds, procs)
    ranges = []
    for index in range(procs):
        count = base + (index < extra)
        ranges.append((first, count))
        first += count
    return ranges


def merge_rollout_bytes(shards, pending):
    """Copy worker-native JSONL without transcoding; strip each optional UTF-8 BOM."""
    with pending.open("wb") as out:
        for shard in shards:
            with shard.open("rb") as src:
                if src.peek(3)[:3] == b"\xef\xbb\xbf":
                    src.read(3)
                copyfileobj(src, out, length=1024 * 1024)


def run_sharded_workers(command, path, first, seeds, procs, workers, deadline, *,
                        allow_partial=False, required_stats=(), tail=None, binary_merge=False, keep_shards=False,
                        started=None):
    """tail: optional reader of the shard files while the workers write them (train_autostone.RolloutTail):
    tail.start(shard_paths) once every worker runs, tail.finish() after all of them passed their checks and before
    the shards are merged and removed, tail.stop() in any case.
    started: optional list that receives the worker processes, for a caller that may have to stop them."""
    ranges = split_seed_ranges(first, seeds, min(procs, workers))
    base_workers, extra_workers = divmod(workers, len(ranges))
    shard_paths = [path.with_name(f"{path.name}.shard-{index:02d}") for index in range(len(ranges))]
    if keep_shards:
        if tail is None:
            raise ValueError("Separate rollout files require a streaming reader")
        if path.exists() or any(path.parent.glob(f"{path.stem}-part*.jsonl*")):
            raise FileExistsError(f"Refusing to mix old and new rollout shards for {path}")
    pending = path.with_suffix(path.suffix + ".tmp")
    children = []
    summaries = []
    try:
        with ExitStack() as stack:
            try:
                for index, ((start, count), shard) in enumerate(zip(ranges, shard_paths)):
                    shard.unlink(missing_ok=True)
                    cmd = command(start, count, base_workers + (index < extra_workers), shard)
                    # File-backed logs keep all workers draining while waits share one deadline.
                    stdout = stack.enter_context(TemporaryFile(mode="w+t", encoding="utf-8", errors="replace"))
                    stderr = stack.enter_context(TemporaryFile(mode="w+t", encoding="utf-8", errors="replace"))
                    child = subprocess.Popen(cmd, cwd=EXP, stdout=stdout, stderr=stderr)
                    children.append((child, stdout, stderr))
                    if started is not None:
                        started.append(child)
                if tail is not None:
                    tail.start(shard_paths)
                for (child, stdout, _), shard in zip(children, shard_paths):
                    returncode = child.wait(timeout=max(0, deadline - time.perf_counter()))
                    stdout.seek(0)
                    output = stdout.read()
                    try:
                        summary = next((json.loads(line) for line in reversed(output.splitlines())
                                        if line.startswith("{")), None)
                    except json.JSONDecodeError as error:
                        raise RuntimeError(f"Invalid JSON metrics from {shard}\n{output}") from error
                    if isinstance(summary, dict) and (decks := parse_worker_decks(output)) is not None:
                        summary["decks"] = decks
                    if ((returncode and not allow_partial) or not isinstance(summary, dict) or not shard.is_file()
                            or any(type(summary.get(key)) is not int for key in required_stats)):
                        raise RuntimeError(f"Shard {shard} failed checks (exit {returncode})\n{output}")
                    summaries.append(summary)
                if tail is not None:
                    tail.finish()
            finally:
                if tail is not None:
                    tail.stop()
                for child, _, _ in children:
                    if child.poll() is None:
                        child.kill()
                for child, _, stderr in children:
                    child.wait()
                    stderr.seek(0)
                    copyfileobj(stderr, sys.stderr)

        if keep_shards:
            # Already consumed by RolloutTail, in this order. No second read/write pass.
            # Publish after worker checks and the tail's final read. Encoding may still be in flight.
            published = []
            try:
                for index, shard in enumerate(shard_paths):
                    final = path.with_name(f"{path.stem}-part{index:04d}.jsonl")
                    shard.rename(final)
                    published.append(final)
            except OSError:
                for final in published:
                    final.unlink(missing_ok=True)
                raise
            return summaries
        if binary_merge:
            merge_rollout_bytes(shard_paths, pending)
        else:
            with pending.open("w", encoding="utf-8") as output:
                for shard in shard_paths:
                    with shard.open(encoding="utf-8-sig") as stream:
                        copyfileobj(stream, output)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
        for shard in shard_paths:
            shard.unlink(missing_ok=True)
    return summaries


def wilson(wins, games):
    if not games:
        return [None, None]
    p = wins / games
    z2 = Z95 ** 2
    denominator = 1 + z2 / games
    midpoint = (p + z2 / (2 * games)) / denominator
    half_width = Z95 * math.sqrt((p * (1 - p) + z2 / (4 * games)) / games) / denominator
    return [max(0.0, midpoint - half_width), min(1.0, midpoint + half_width)]


def rate_success(wins, games):
    return wins / games if games else None


def read_results(path):
    rows = {}
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            key = row["Seed"], row["Seat"], row.get("Swap", 0)
            if key in rows:
                raise ValueError(f"Duplicate duel seed/seat/swap {key} in {path}")
            rows[key] = row
    return rows


def win(row):
    return row["Winner"] == row["Seat"]


def comparison(new, base):
    common = sorted(key for key in new.keys() & base.keys() if min(new[key]["Winner"], base[key]["Winner"]) >= 0)
    outcomes = [(win(new[key]), win(base[key])) for key in common]
    both_win = outcomes.count((True, True))
    gained = outcomes.count((True, False))
    lost = outcomes.count((False, True))
    discordant = gained + lost
    tail = sum(math.comb(discordant, k) for k in range(min(gained, lost) + 1))
    exact_p = min(Fraction(1), Fraction(2 * tail, 1 << discordant))
    return dict(common_games=len(common), new_wins=both_win + gained, base_wins=both_win + lost,
                diff_pp=rate_success(100 * (gained - lost), len(common)), both_win=both_win,
                flipped_L_to_W=gained, flipped_W_to_L=lost, both_lose=outcomes.count((False, False)),
                mcnemar_p=float(exact_p))


def summarize(rows, baseline=None, seconds=None):
    valid = {key: row for key, row in rows.items() if row["Winner"] >= 0}

    def seat_stats(games):
        wins = sum(map(win, games))
        return dict(games=len(games), wins=wins, winrate=rate_success(wins, len(games)),
                    wilson_ci95=wilson(wins, len(games)))

    # A pair is one deal of decks played from both seats; with --deck-swap each seed holds two pairs (decks swapped).
    pairs = [int(win(row)) + int(win(valid[seed, 2, swap]))
             for (seed, seat, swap), row in valid.items() if seat == 1 and (seed, 2, swap) in valid]
    by_seed = defaultdict(list)
    for (seed, _, _), row in valid.items():
        by_seed[seed].append(win(row))
    seed_rates = [mean(outcomes) for outcomes in by_seed.values()]
    seed_mean = mean(seed_rates) if seed_rates else None
    seed_ci = [None, None]
    if len(seed_rates) > 1:
        # Each seed, including both seats, is one independent observation.
        half_width = Z95 * stdev(seed_rates) / math.sqrt(len(seed_rates))
        seed_ci = [max(0.0, seed_mean - half_width), min(1.0, seed_mean + half_width)]
    games = list(valid.values())
    measurements = [(r["AvgDecisionMs"], r["Steps"]) for r in games if r.get("AvgDecisionMs") is not None]
    turn_measurements = [(r["AvgTurnMs"], r.get("TimedTurns") or 1)
                         for r in games if r.get("AvgTurnMs") is not None]
    avg_decision_ms = rate_success(sum(ms * steps for ms, steps in measurements), sum(s for _, s in measurements))
    avg_turn_ms = rate_success(sum(ms * turns for ms, turns in turn_measurements),
                               sum(turns for _, turns in turn_measurements))
    hits = sum(r.get("PlanReuseHits", 0) for r in games)
    misses = sum(r.get("PlanReuseMisses", 0) for r in games)
    summary = seat_stats(games)
    summary.update(games=len(rows), valid=len(games), errors=len(rows) - len(games),
                   draws=sum(r["Winner"] == 0 for r in games),
                   S1=seat_stats([r for r in games if r["Seat"] == 1]),
                   S2=seat_stats([r for r in games if r["Seat"] == 2]),
                   seeds=len(by_seed), deck_swap=any(key[2] for key in valid),
                   paired_seeds=len(pairs), both_win=pairs.count(2), split=pairs.count(1), both_lose=pairs.count(0),
                   mean_seed_wr=seed_mean, seed_wr_ci95=seed_ci,
                   avgDecisionMs=avg_decision_ms,
                   avgTurnMs=avg_decision_ms if avg_turn_ms is None else avg_turn_ms,
                   maxDecisionMs=max((r["MaxDecisionMs"] for r in games if r.get("MaxDecisionMs") is not None), default=None),
                   maxTurnMs=max((r["MaxTurnMs"] for r in games if r.get("MaxTurnMs") is not None), default=None),
                   avgSteps=rate_success(sum(r.get("Steps", 0) for r in games), len(games)),
                   planReuseHits=hits, planReuseMisses=misses, planReuseRate=rate_success(hits, hits + misses),
                   lethalHits=sum(r.get("LethalHits", 0) for r in games),
                   lethalBoostHits=sum(r.get("LethalBoostHits", 0) for r in games), seconds=seconds)
    if baseline is not None:
        summary["baseline"] = comparison(rows, baseline)
    return summary


def resolve_play_rules(args):
    """Fill in the placement and Quest rules that were not given: each side plays by the rules its checkpoint was trained
    with. Without an opponent checkpoint the worker keeps its own default (the opponent follows --ckpt)."""
    from train_autostone import checkpoint_rules
    for prefix, path in (("", args.ckpt), ("opp_", args.opp_ckpt)):
        if path is not None:
            for name, value in checkpoint_rules(str(path)).items():
                if getattr(args, prefix + name) is None:
                    setattr(args, prefix + name, value)
    print(json.dumps(dict(rules={name: getattr(args, name) for name in (
        "placement_rule", "quest_keep", "opp_placement_rule", "opp_quest_keep")})), flush=True)


def print_summary(summary):
    def percent(value):
        return "n/a" if value is None else f"{100 * value:.2f}%"

    print(f"{'Scope':<9} {'Games':>6} {'Wins':>6} {'Win rate':>10} {'95% interval':>23}")
    for label, stats in (("All", summary), ("Seat 1", summary["S1"]), ("Seat 2", summary["S2"])):
        lo, hi = map(percent, stats["wilson_ci95"])
        print(f"{label:<9} {stats.get('valid', stats['games']):>6} {stats['wins']:>6} "
              f"{percent(stats['winrate']):>10} {f'{lo} to {hi}':>23}")
    print(json.dumps(summary, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--ckpt", type=Path)
    mode.add_argument("--analyze-only", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--opp-ckpt", type=Path,
                        help="Opponent checkpoint (GPU slot 1). Without it the worker plays the legacy v5 bot, "
                             "whose model files are not shipped with this repository.")
    parser.add_argument("--first", type=int, default=6800000)
    parser.add_argument("--seeds", type=int, default=200)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--procs", type=int, default=8,
                        help="Number of parallel Experiment.dll shard processes (clamped to seeds and workers).")
    parser.add_argument("--mirror-share", type=float, default=0.0,
                        help="Share of the seeds that deal both players the same deck (1: only mirrors; not with "
                             "--deck-swap). Default 0: two different decks in every game, as in all earlier evaluations.")
    parser.add_argument("--primary-decks", default=None,
                        help="JSON list of deck labels: --ckpt holds only these, in turn; not with --deck-swap.")
    parser.add_argument("--deck-weights", default=None,
                        help="JSON file {deck label: multiple} for the opponent's decks, as in training.")
    parser.add_argument("--deck-swap", action="store_true",
                        help="Play each seed 4 times: both seats, each side holding either deck (cancels deck luck).")
    parser.add_argument("--max-errors", type=int, default=0, help="Maximum failed games allowed in a successful duel.")
    parser.add_argument("--quest-keep", choices=("all", "v2"), default=None,
                        help="Mulligan for --ckpt: keep every Quest (all) or only TLC_460/TLC_817 (v2). "
                             "Default: v2, or all for an original-author checkpoint (r12a).")
    parser.add_argument("--opp-quest-keep", choices=("all", "v2"), default=None,
                        help="Mulligan keep set for the neural opponent (default as for --quest-keep, by its checkpoint).")
    parser.add_argument("--placement-rule", type=int, choices=(0, 1, 2, 3, 4, 5, 6), default=None,
                        help="Minion placement for --ckpt: 0 legacy pruning, 1 V2 fixed slots (AutoFixedPlacements), 2 as 1 with Shaman Heralds left of their partner, "
                             "3 as 2 with a choice of what Cho'gall's Soldiers eat, 4 as 3 with a slot of its own for the enemy side. Default: 1 (3 from feature layout 5 on), or 0 for an original-author checkpoint (r12a).")
    parser.add_argument("--mull-mode", choices=("policy", "value", "random"), default="policy",
                        help="Mulligan for --ckpt: the policy (default) or value enumeration (older checkpoints).")
    parser.add_argument("--opp-mull-mode", choices=("policy", "value", "random"), default=None,
                        help="Mulligan for the neural opponent (default: --mull-mode).")
    parser.add_argument("--opp-placement-rule", type=int, choices=(0, 1, 2, 3, 4, 5, 6), default=None,
                        help="Minion placement for the neural opponent (default as for --placement-rule, by its checkpoint).")
    parser.add_argument("--opp-search-mode", choices=("gumbel", "legacy", "beam_ev"),
                        help="Search for the neural opponent on its own (C# opp_search_mode), e.g. a same-checkpoint "
                             "search-against-policy duel: --rollout-k 1 --opp-search-mode gumbel --opp-rollout-k 16. "
                             "Default: the opponent uses --ckpt's search options.")
    parser.add_argument("--opp-rollout-k", type=int, help="With --opp-search-mode (C# default 1).")
    parser.add_argument("--search-opt", action="append", default=[], metavar="KEY=VALUE",
                        help="Extra worker search option for --ckpt, sent as KEY=VALUE "
                             "(e.g. ev_rerank_top=4, gumbel_scale=0, ev_prior_lambda=.002).")
    parser.add_argument("--opp-search-opt", action="append", default=[], metavar="KEY=VALUE",
                        help="With --opp-search-mode: extra opponent search option, sent as opp_KEY=VALUE "
                             "(e.g. ev_prior_lambda=.002, ev_rerank_top=4, gumbel_scale=0).")
    parser.add_argument("--lethal-ms", type=int, default=15,
                        help="Separate tactical solver time limit. Use 0 with --rollout-k 1 for policy-only duels.")
    add_search_options(parser)
    add_runtime_options(parser)
    args = parser.parse_args()
    if args.procs < 1:
        parser.error("--procs must be positive")
    if args.opp_search_mode is not None and args.opp_ckpt is None:
        parser.error("--opp-search-mode needs --opp-ckpt")
    if args.opp_search_opt and args.opp_search_mode is None:
        parser.error("--opp-search-opt needs --opp-search-mode")
    if args.opp_rollout_k is not None and args.opp_search_mode is None:
        parser.error("--opp-rollout-k needs --opp-search-mode")
    seconds = None
    if args.analyze_only is not None:
        path = args.analyze_only
    else:
        if args.out is None:
            parser.error("--ckpt requires --out")
        if min(args.seeds, args.workers, args.inference_servers) < 1:
            parser.error("--seeds, --workers and --inference-servers must be positive")
        from autostone_gpu_server import gpu_spec
        from train_autostone import deck_pool_info, gpu_server, primary_deck_list, verify_worker_decks, worker_command, worker_deck_options

        resolve_play_rules(args)
        args.decks_info = deck_pool_info(args.decks)
        args.primary_decks = primary_deck_list(args.primary_decks) if args.primary_decks else None
        args.infer_decks_info = deck_pool_info(args.infer_decks) if args.infer_decks else None
        path = args.out.resolve()
        procs = min(args.procs, args.seeds, args.workers)
        with gpu_server(args, args.ckpt, args.opp_ckpt) as port:
            opponent = {"opp_model": gpu_spec(port, 1)} if args.opp_ckpt else {}

            def command(first, seeds, workers, out):
                return worker_command(args, "autostone-duel", first=first, seeds=seeds, workers=workers,
                                      model=gpu_spec(port, 0), out=out, lethal_ms=args.lethal_ms,
                                      placement_rule=args.placement_rule, quest_keep=args.quest_keep,
                                      mull_mode=args.mull_mode,
                                      opp_mull_mode=args.opp_mull_mode or args.mull_mode,
                                      **({"deck_swap": 1} if args.deck_swap else {}),
                                      **({"opp_quest_keep": args.opp_quest_keep}
                                         if args.opp_quest_keep is not None else {}),
                                      **({"opp_placement_rule": args.opp_placement_rule}
                                         if args.opp_placement_rule is not None else {}),
                                      **({"opp_search_mode": args.opp_search_mode}
                                         if args.opp_search_mode is not None else {}),
                                      **({"opp_rollout_k": args.opp_rollout_k}
                                         if args.opp_rollout_k is not None else {}),
                                      **{"opp_" + k: v for k, v in (o.split("=", 1) for o in args.opp_search_opt)},
                                      **search_options(args), **dict(o.split("=", 1) for o in args.search_opt),
                                      **worker_deck_options(args), **opponent)

            if procs == 1:
                run = subprocess.run(command(args.first, args.seeds, args.workers, path), cwd=EXP, text=True,
                                     encoding="utf-8", errors="replace", capture_output=True, timeout=args.timeout)
            else:
                started = time.perf_counter()
                shards = run_sharded_workers(command, path, args.first, args.seeds, procs, args.workers,
                                             started + args.timeout, allow_partial=True)
                seconds = time.perf_counter() - started
                for shard in shards:
                    verify_worker_decks(shard.get("decks"), args)
        if procs == 1:
            if run.stderr:
                print(run.stderr, file=sys.stderr, end="")
            worker_summary = next((json.loads(line) for line in reversed(run.stdout.splitlines())
                                   if line.startswith("{")), None)
            if worker_summary is None or not path.is_file():
                raise RuntimeError(f"AutoStone duel exited with {run.returncode}\n{run.stdout}")
            verify_worker_decks(parse_worker_decks(run.stdout), args)
            seconds = worker_summary["seconds"]

    destination = Path(f"{args.out or path}.summary.json")
    if args.analyze_only is not None and destination.is_file():
        seconds = json.loads(destination.read_text(encoding="utf-8")).get("seconds")
    baseline = read_results(args.baseline) if args.baseline is not None else None
    summary = summarize(read_results(path), baseline, seconds)
    if args.analyze_only is None:
        summary["decks"] = args.decks_info | {"labels": len(args.decks_info["labels"])}
        summary["opponent"] = str(args.opp_ckpt.resolve()) if args.opp_ckpt else "v5"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print_summary(summary)
    return 0 if summary["errors"] <= args.max_errors and summary["valid"] > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
