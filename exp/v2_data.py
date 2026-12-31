"""V2 P0.2 data tooling: provenance-tagged rollouts, replay checks and leak-free splits.

    collect  Sample self-play games from one checkpoint with replay records and hand labels.
    replay   Rebuild every recorded game in the simulator and compare legal actions and public inputs.
    outcomes Replay every game and write rule outcome labels (P0.3) next to each shard.
    split    Assign games to train / val / holdout and check that no seed crosses sets.
    audit    Count label and alignment coverage (hand labels, Delta6 cursors, chosen actions).

Splits are by seed first (both seats, every group and mirrored replays of a seed stay together), then by deck
family: any seed that involves a held-out family goes to the holdout set.
"""

import argparse
from collections import Counter, defaultdict
import datetime as dt
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

EXP = Path(__file__).resolve().parent
ROOT = EXP.parent
DEFAULT_HOLDOUT = ("Mug Shaman",)  # Shaman keeps two other lists in training.
SPLIT_VERSION = 1


def git_state():
    def run(*command):
        result = subprocess.run(["git", *command], cwd=ROOT, capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None

    status = run("status", "--porcelain")
    return dict(commit=run("rev-parse", "HEAD"), dirty_files=len(status.splitlines()) if status else 0)


def rollout_files(paths):
    files = []
    for path in map(Path, paths):
        if path.is_dir():
            # Sidecars such as rollout-*.outcomes.jsonl share the prefix; only plain shards hold games.
            # Compressed shards (rollout-*.zst, see zst_games) count the same; their labels are *.outcomes.zst.
            files.extend(sorted(p for pattern in ("rollout-*.jsonl", "rollout-*.zst") for p in path.glob(pattern)
                                if p.is_file() and p.stem.count(".") == 0))
        elif path.is_file():
            files.append(path)
        else:
            raise FileNotFoundError(path)
    if not files:
        raise ValueError(f"No rollout-*.jsonl files in {paths}")
    return files


def index_games(paths):
    """One light entry per game: file, byte offset, seed, seat, group and the two deck labels."""
    from train_autostone import OfflineGame, scan_rollout_shard

    entries = []
    for path in rollout_files(paths):
        path = path.resolve()
        for offset, seed, seat, group, primary, opponent, winner, _ in scan_rollout_shard(path):
            if winner not in (0, 1, 2):
                continue
            entry = OfflineGame(path, offset, seed, None)
            entries.append((entry, dict(seat=seat, group=group, decks=(primary, opponent))))
    return entries


def load_families(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig")) if path else {}


def split_games(indexed, *, val_mod=10, holdout_families=DEFAULT_HOLDOUT, families=None):
    """Return {"train", "val", "holdout"} lists of OfflineGame. A seed never appears in two sets."""
    if val_mod < 2:
        raise ValueError("val_mod must be at least 2")
    families = families or {}
    holdout_families = set(holdout_families or ())
    by_seed = defaultdict(list)
    for entry, info in indexed:
        by_seed[entry.seed].append((entry, info))
    # A held-out name is a family from the families file or any single deck label in the data.
    known = set(families.values()) | set(families) | {
        families.get(deck, deck) for games in by_seed.values() for _, info in games for deck in info["decks"]}
    if unknown := holdout_families - known:
        raise ValueError(f"Unknown holdout families: {sorted(unknown)}")
    splits = dict(train=[], val=[], holdout=[])
    for seed, games in sorted(by_seed.items()):
        decks = {deck for _, info in games for deck in info["decks"]}
        if {families.get(deck, deck) for deck in decks} & holdout_families:
            target = "holdout"
        elif seed % val_mod == 0:
            target = "val"
        else:
            target = "train"
        splits[target].extend(entry for entry, _ in games)
    check_disjoint(splits)
    return splits


def check_disjoint(splits):
    seen = {}
    for name, entries in splits.items():
        for entry in entries:
            if seen.setdefault(entry.seed, name) != name:
                raise AssertionError(f"Seed {entry.seed} appears in {seen[entry.seed]} and {name}")


def split_summary(splits, indexed):
    info = {(e.path, e.offset): i for e, i in indexed}
    summary = {}
    for name, entries in splits.items():
        decks = Counter(d for e in entries for d in info[(e.path, e.offset)]["decks"])
        summary[name] = dict(games=len(entries), seeds=len({e.seed for e in entries}), decks=dict(sorted(decks.items())))
    return summary


def collect(args):
    from autostone_gpu_server import gpu_spec
    from eval_autostone import run_sharded_workers
    from train_autostone import (checkpoint_feature_layout, deck_pool_info, engine_patch_build, file_sha256, gpu_server, model_tag,
                                 patch_build, checkpoint_metadata, verify_worker_decks, worker_command,
                                 worker_deck_options, scan_rollout_shard, merge_hand_sources)

    out = args.out.resolve()
    path = out / "rollout-0001-self.jsonl"
    if args.finalize:
        # Sampling finished but the run stopped before manifest.json: rebuild it from the shard on disk.
        if not path.is_file() or (out / "manifest.json").exists():
            raise SystemExit(f"--finalize needs {path} and no manifest.json")
    elif out.exists() and any(out.iterdir()):
        raise SystemExit(f"Refusing to write into non-empty {out}")
    out.mkdir(parents=True, exist_ok=True)
    args.decks_info = deck_pool_info(args.decks)
    args.infer_decks_info = deck_pool_info(args.infer_decks) if args.infer_decks else None
    metadata = checkpoint_metadata(args.ckpt)
    engine_patch = engine_patch_build()
    tag = model_tag(args.ckpt)
    options = dict(group_k=1, temp=args.temperature, rollout_k=1, search_mode="legacy", lethal_k=0, lethal_ms=0,
                   opp_model="self", include_privileged=0, include_hand_labels=int(args.hand_labels),
                   mull_draws=args.mull_draws, mull_mode=args.mull_mode, replay=1, model_tag=tag, placement_rule=args.placement_rule,
                   quest_keep=args.quest_keep,
                   **worker_deck_options(args))
    if engine_patch:
        options["patch"] = engine_patch
    started = time.perf_counter()
    shards = []
    if not args.finalize:
        with gpu_server(args, args.ckpt) as port:
            def command(first, seeds, workers, shard):
                return worker_command(args, "autostone-rollout", first=first, seeds=seeds, workers=workers,
                                      model=gpu_spec(port, 0), out=shard.resolve(), **options)

            shards = run_sharded_workers(command, path, args.first, args.seeds,
                                         min(args.procs, args.seeds, args.workers), args.workers,
                                         time.perf_counter() + args.timeout, required_stats=("games", "errors", "steps"))
    # Stream the shard (also writes its index cache): loading every game at once does not fit in memory at scale.
    index = scan_rollout_shard(path)
    games = [dict(Primary=row[4], Opponent=row[5]) for row in index]
    for shard in shards:
        verify_worker_decks(shard.get("decks"), args, games)
    if shards:
        stats = {key: sum(shard[key] for shard in shards) for key in ("games", "errors", "steps")}
    else:
        unknown = {game[key] for game in games for key in ("Primary", "Opponent")} - set(args.decks_info["labels"])
        if unknown:
            raise SystemExit(f"Games used decks outside the requested pool: {sorted(unknown)}")
        stats = dict(games=len(index), errors=2 * args.seeds - len(index), steps=None, finalized=True)
    if any(shard.get("hand_sources") for shard in shards):
        stats["hand_sources"] = merge_hand_sources(shard.get("hand_sources") for shard in shards)
    manifest = dict(
        created=dt.datetime.now().isoformat(timespec="seconds"), kind="v2-selfplay", seconds=time.perf_counter() - started,
        checkpoint=str(args.ckpt.resolve()), checkpoint_sha256=file_sha256(args.ckpt), model_tag=tag,
        model_patch=patch_build(metadata), engine_patch=engine_patch, decks=args.decks_info,
        infer_decks=args.infer_decks_info, worker=str(args.worker.resolve()), worker_sha256=file_sha256(args.worker),
        git=git_state(), feature_layout=checkpoint_feature_layout(args.ckpt), first=args.first, seeds=args.seeds, options={k: str(v) for k, v in options.items()},
        privileged_labels=dict(opp_hand=bool(args.hand_labels), opp_deck=False), stats=stats)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(dict(out=str(out), **stats), ensure_ascii=False))
    return 0 if stats["games"] and not stats["errors"] else 1


def replay(args):
    from train_autostone import deck_pool_info, find_deck_pool

    status = 0
    reports = []
    for path in rollout_files(args.data):
        if path.suffix == ".zst":
            raise SystemExit(f"{path}: compressed shards cannot be replayed; `zstd -d` it back to .jsonl first")
        manifest = path.parent / "manifest.json"
        decks = args.decks
        if decks is None and manifest.is_file():
            recorded = json.loads(manifest.read_text(encoding="utf-8"))["decks"]
            decks = Path(recorded["path"])
            if not decks.is_file():
                decks = find_deck_pool(recorded["sha256"])
        if decks is None:
            raise SystemExit(f"{path}: pass --decks (no manifest.json next to the shard)")
        report_path = path.resolve().with_suffix(".replay.json")
        command = [str(args.dotnet), str(args.worker.resolve()), "autostone-replay", f"in={path.resolve()}",
                   f"decks={deck_pool_info(decks)['path']}", "strict_decks=1", f"out={report_path}",
                   f"examples={args.examples}"]
        layout = json.loads(manifest.read_text(encoding="utf-8")).get("feature_layout", 1) if manifest.is_file() else 1
        command.append(f"feature_layout={layout}")
        if getattr(args, "outcomes", False):
            command.append(f"outcomes={path.resolve().with_suffix('.outcomes.jsonl')}")
        if args.limit:
            command.append(f"limit={args.limit}")
        procs = args.procs or min(24, os.cpu_count() or 1)
        if procs > 1 and not args.limit:
            report, returncode = replay_sharded(command, path, report_path, procs)
        else:
            result = subprocess.run(command, cwd=EXP, capture_output=True, text=True, encoding="utf-8", errors="replace")
            line = next((l for l in reversed(result.stdout.splitlines()) if l.startswith("{")), None)
            report, returncode = (json.loads(line) if line else None), result.returncode
            if report is None:
                print(result.stdout + result.stderr, file=sys.stderr)
        if report is None:
            status = 1
            continue
        reports.append(report)
        brief = {k: report[k] for k in ("games", "ok", "failed", "no_replay", "decisions", "compared_states",
                                        "outcome_steps", "kinds") if k in report}
        print(json.dumps(dict(file=str(path), **brief), ensure_ascii=False))
        if returncode or report["failed"] or report["no_replay"]:
            status = 1
    required = set(args.require_kinds)
    seen = {kind for report in reports for kind, count in report["kinds"].items() if count}
    if missing := required - seen:
        print(f"Missing decision kinds in the replayed sample: {sorted(missing)}", file=sys.stderr)
        status = 1
    return status


def replay_sharded(command, path, report_path, procs):
    """Replay one shard with `procs` processes over contiguous byte ranges (games are independent), then join
    their outcome labels in file order and merge their reports: the same result as one process."""
    from train_autostone import scan_rollout_shard

    rows = scan_rollout_shard(path)
    procs = max(1, min(procs, len(rows)))
    bounds = [len(rows) * i // procs for i in range(procs + 1)]
    outcome_arg = next((a for a in command if a.startswith("outcomes=")), None)
    base = [a for a in command if not a.startswith(("out=", "outcomes="))]
    jobs = []
    for k in range(procs):
        a, b = bounds[k], bounds[k + 1]
        part = report_path.with_name(f"{report_path.stem}.part{k:02d}.json")
        args = base + [f"out={part}", f"start={rows[a][0]}", f"count={b - a}"]
        labels = Path(outcome_arg.split("=", 1)[1]).with_name(f"{path.stem}.outcomes.part{k:02d}.jsonl") if outcome_arg else None
        if labels:
            args.append(f"outcomes={labels}")
        jobs.append((part, labels, subprocess.Popen(args, cwd=EXP, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                                    text=True, encoding="utf-8", errors="replace")))
    reports, returncode = [], 0
    for part, labels, proc in jobs:
        out, err = proc.communicate()
        line = next((l for l in reversed(out.splitlines()) if l.startswith("{")), None)
        if line is None:
            print(out + err, file=sys.stderr)
            return None, 1
        reports.append(json.loads(line))
        returncode = returncode or proc.returncode
    if outcome_arg:
        final = Path(outcome_arg.split("=", 1)[1])
        with final.open("wb") as merged:
            for _, labels, _ in jobs:
                with labels.open("rb") as stream:
                    shutil.copyfileobj(stream, merged, 1 << 24)
        for _, labels, _ in jobs:
            labels.unlink()
    examples = {}
    for part, _, _ in jobs:
        for kind, items in json.loads(part.read_text(encoding="utf-8-sig")).get("examples", {}).items():
            examples.setdefault(kind, items)
        part.unlink()
    report = dict(reports[0])
    for key in ("games", "ok", "no_replay", "failed", "decisions", "compared_states", "outcome_steps"):
        report[key] = sum(r[key] for r in reports)
    report["kinds"] = dict(sorted(sum((Counter(r["kinds"]) for r in reports), Counter()).items()))
    report["provenance_changes"] = sorted({c for r in reports for c in r["provenance_changes"]})
    report["failures"] = [f for r in reports for f in r["failures"]][:50]
    report["seconds"] = max(r["seconds"] for r in reports)
    report["procs"] = procs
    report_path.write_text(json.dumps(dict(report=report, examples=examples), indent=2, ensure_ascii=False),
                           encoding="utf-8")
    return report, returncode


def compress(args):
    """Replace each rollout-*.jsonl (and its rule labels) by one-frame-per-game zstd files, see zst_games."""
    from zst_games import compress_shard

    status = 0
    for path in rollout_files(args.data):
        if path.suffix == ".zst":
            continue
        if not args.allow_missing_outcomes and not path.with_suffix(".outcomes.jsonl").is_file():
            print(f"{path}: no rule labels; run `v2_data.py outcomes` first or pass --allow-missing-outcomes",
                  file=sys.stderr)
            status = 1
            continue
        report = compress_shard(path, level=args.level, delete=not args.keep)
        print(json.dumps(dict(file=str(path), **report, ratio=round(report["raw_bytes"] / report["zst_bytes"], 1))),
              flush=True)
    return status


def split(args):
    indexed = index_games(args.data)
    splits = split_games(indexed, val_mod=args.val_mod, holdout_families=args.holdout_families,
                         families=load_families(args.families))
    summary = dict(version=SPLIT_VERSION, val_mod=args.val_mod, holdout_families=list(args.holdout_families),
                   families=str(Path(args.families).resolve()) if args.families else None,
                   **split_summary(splits, indexed))
    text = json.dumps(summary, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


def audit_game(game, vocab=None):
    """Label and alignment coverage for one game, independent of the model."""
    counts = Counter()
    events = {seat: game[f"EventsSeat{seat}"] for seat in (1, 2)}
    for step in game["Steps"]:
        counts["steps"] += 1
        actions = step["Actions"]
        if not 0 <= step["ChosenIdx"] < len(actions):
            counts["chosen_out_of_range"] += 1
        if len(actions) >= 2:
            counts["policy_steps"] += 1
        cursor = step["EventCursor"]
        log = events[step["Seat"]]
        if not 0 <= cursor <= len(log):
            counts["cursor_invalid"] += 1
        elif cursor < len(log):
            event = log[cursor]
            if 1 <= event["EventType"] <= 11 and event["IsOwn"] and event["Turn"] == step["Turn"]:
                counts["delta6_aligned"] += 1
                chosen = actions[step["ChosenIdx"]] if 0 <= step["ChosenIdx"] < len(actions) else None
                # The worker logs action type k as event type k + 1 (END_TURN 5 -> end-of-turn event 6).
                if chosen is not None and event["EventType"] != chosen.get("ActionType", -2) + 1:
                    counts["delta6_type_mismatch"] += 1
            else:
                counts["delta6_unaligned"] += 1
        else:
            counts["delta6_no_event"] += 1
        tokens = [t for t in step["State"]["Tokens"] if t["CardId"] == "__PUBLIC_OPP_HAND__"]
        labels = step.get("OppHandIds")
        if labels is None:
            continue
        counts["hand_steps"] += 1
        if sorted(t["Slot"] for t in tokens) != list(range(len(labels))):
            counts["hand_slot_mismatch"] += 1
            continue
        for token in tokens:
            counts["hand_tokens"] += 1
            if token["Attrs"][13]:
                counts["hand_known"] += 1
                continue
            label = labels[token["Slot"]]
            if vocab is not None and label not in vocab:
                counts["hand_label_oov"] += 1
            else:
                counts["hand_trainable"] += 1
                kind = next((k for k in range(3, 13) if token["Attrs"][k]), 0)
                counts[f"hand_source_{kind}"] += 1
    return counts


def audit(args):
    from train_autostone import read_games
    import torch

    vocab = None
    if args.ckpt:
        vocab = torch.load(args.ckpt, map_location="cpu", weights_only=True)["vocab"]
    total = Counter()
    games = 0
    for game in read_games(rollout_files(args.data)):
        total.update(audit_game(game, vocab))
        games += 1
    result = dict(games=games, **dict(sorted(total.items())))
    steps = max(1, total["steps"])
    result["delta6_aligned_rate"] = total["delta6_aligned"] / steps
    result["hand_trainable_rate"] = total["hand_trainable"] / max(1, total["hand_tokens"])
    print(json.dumps(result, indent=2))
    bad = (total["chosen_out_of_range"] + total["cursor_invalid"] + total["hand_slot_mismatch"]
           + total["delta6_type_mismatch"])
    return 0 if games and not bad else 1


def main():
    from train_autostone import DEFAULT_DECKS, DEFAULT_DOTNET, DEFAULT_FAMILIES, DEFAULT_WORKER, resolve_deck_pool

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    runtime = argparse.ArgumentParser(add_help=False)
    runtime.add_argument("--dotnet", type=Path, default=DEFAULT_DOTNET)
    runtime.add_argument("--worker", type=Path, default=DEFAULT_WORKER)

    c = commands.add_parser("collect", parents=[runtime])
    c.add_argument("--ckpt", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--decks", type=resolve_deck_pool, default=DEFAULT_DECKS,
                   help="Deck pool name (top, pool) or path.")
    c.add_argument("--infer-decks", type=resolve_deck_pool)
    c.add_argument("--first", type=int, required=True, help="First seed. Keep collection seed ranges disjoint.")
    c.add_argument("--seeds", type=int, default=64, help="Each seed plays both seats.")
    c.add_argument("--workers", type=int, default=24)
    c.add_argument("--procs", type=int, default=6)
    c.add_argument("--temperature", type=float, default=1.0)
    c.add_argument("--mull-draws", type=int, default=4)
    c.add_argument("--mull-mode", choices=("policy", "value"), default="policy",
                   help="Mulligan by the policy (default) or by value enumeration (checkpoints that never learned it).")
    c.add_argument("--quest-keep", choices=("all", "v2"), default="v2",
                   help="Mulligan always keeps every Quest (all) or only TLC_460/TLC_817 (v2).")
    c.add_argument("--placement-rule", type=int, choices=(0, 1, 2, 3, 4, 5, 6), default=1,
                   help="Minion placement: 0 legacy pruning, 1 V2 fixed slots, 2 as 1 with Shaman Heralds left of their partner, 3 as 2 with a choice of what Cho'gall's Soldiers eat. Replays read it from each record.")
    c.add_argument("--hand-labels", action=argparse.BooleanOptionalAction, default=True)
    c.add_argument("--device", default="cuda")
    c.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    c.add_argument("--compile", action="store_true")
    c.add_argument("--port", type=int, default=0)
    c.add_argument("--inference-servers", type=int, default=1,
                   help="Inference server processes on the device, each with its own GIL; C# game threads are spread over them (default 1).")
    c.add_argument("--timeout", type=int, default=7200)
    c.add_argument("--finalize", action="store_true",
                   help="Only write manifest.json for a finished shard (run stopped after sampling); same arguments.")

    r = commands.add_parser("replay", parents=[runtime])
    r.add_argument("--data", type=Path, nargs="+", required=True)
    r.add_argument("--decks", type=resolve_deck_pool, help="Default: the pool named in manifest.json.")
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--examples", type=int, default=2)
    r.add_argument("--procs", type=int, default=0, help="Parallel processes per shard over byte ranges (0 = min(24, CPU count); 1 = one process).")
    r.add_argument("--require-kinds", nargs="*", default=("normal", "discover", "reply"),
                   help="Decision kinds the replayed sample must contain (normal, discover, assemble, "
                        "assemble_choice, reply, mulligan).")

    o = commands.add_parser("outcomes", parents=[runtime],
                            help="Replay and write *.outcomes.jsonl rule labels; fails if any game does not replay.")
    o.add_argument("--data", type=Path, nargs="+", required=True)
    o.add_argument("--decks", type=resolve_deck_pool, help="Default: the pool named in manifest.json.")
    o.set_defaults(limit=0, examples=0, require_kinds=(), outcomes=True)
    o.add_argument("--procs", type=int, default=0, help="Parallel processes per shard over byte ranges (0 = min(24, CPU count); 1 = one process).")

    z = commands.add_parser("compress", help="Compress replayed shards to one zstd frame per game and delete the "
                                             "originals (training reads them directly).")
    z.add_argument("--data", type=Path, nargs="+", required=True)
    z.add_argument("--level", type=int, default=6)
    z.add_argument("--keep", action="store_true", help="Keep the uncompressed files.")
    z.add_argument("--allow-missing-outcomes", action="store_true")

    s = commands.add_parser("split")
    s.add_argument("--data", type=Path, nargs="+", required=True)
    s.add_argument("--val-mod", type=int, default=10)
    s.add_argument("--holdout-families", nargs="*", default=list(DEFAULT_HOLDOUT))
    s.add_argument("--families", type=Path, default=DEFAULT_FAMILIES)
    s.add_argument("--out", type=Path)

    a = commands.add_parser("audit")
    a.add_argument("--data", type=Path, nargs="+", required=True)
    a.add_argument("--ckpt", type=Path, help="Count hand labels outside this checkpoint's vocabulary.")

    args = parser.parse_args()
    if args.command == "collect":
        if (min(args.seeds, args.workers, args.procs, args.inference_servers) < 1 or not math.isfinite(args.temperature)
                or args.temperature <= 0):
            parser.error("Invalid collection sizes or temperature")
        return collect(args)
    return dict(replay=replay, outcomes=replay, compress=compress, split=split, audit=audit)[args.command](args)


if __name__ == "__main__":
    sys.path.insert(0, str(EXP))
    sys.exit(main())
