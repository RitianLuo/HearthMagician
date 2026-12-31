"""Run a single-device PPO recipe and a paired match against its starting model."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "exp"
WORKER = EXP / "bin/Release/net10.0/Experiment.dll"


def options(values):
    result = []
    for key, value in values.items():
        if not key.isidentifier() or key in {"init", "out", "device", "decks", "ckpt", "opp_ckpt",
                                              "resume", "ddp", "worker", "dotnet"}:
            raise ValueError(f"Invalid recipe option: {key}")
        if type(value) not in (int, float, str) or str(value).startswith("--"):
            raise ValueError(f"{key} requires a scalar argument")
        result.extend(["--" + key.replace("_", "-"), str(value)])
    return result


def run(*cmd):
    subprocess.run([str(v) for v in cmd], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", nargs="?", type=Path, default=Path(__file__).with_name("demo.yaml"))
    args = parser.parse_args()
    cfg = yaml.safe_load(args.recipe.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or set(cfg) != {"device", "decks", "out", "init", "ppo", "evaluation"}:
        parser.error("Expected the six top-level entries from training/demo.yaml")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    sys.path.insert(0, str(EXP))
    from train_autostone import DEFAULT_DOTNET, resolve_deck_pool

    decks = resolve_deck_pool(cfg["decks"])
    out = ROOT / cfg["out"]
    init = ROOT / cfg["init"] if cfg["init"] else None
    if init and not init.is_file():
        parser.error(f"Missing checkpoint: {init}")
    if out.exists():
        parser.error(f"Choose a new 'out' directory. Already exists: {out}")
    if not WORKER.is_file():
        parser.error("First run: dotnet build exp/Experiment.csproj -c Release")
    ppo, evaluation = cfg["ppo"], cfg["evaluation"]
    train_flags, eval_flags = options(ppo), options(evaluation)
    for n in (ppo["iterations"], ppo["rollout_seeds"], evaluation["seeds"]):
        if type(n) is not int or n < 1:
            parser.error("Iteration and seed counts must be positive integers")
    out.mkdir(parents=True)
    (out / "recipe.yaml").write_bytes(args.recipe.read_bytes())
    if init is None:
        init = out / "init.pt"
        catalog = out / "catalog.json"
        run(DEFAULT_DOTNET, WORKER, "v7-export-cards", f"decks={decks}", f"out={catalog}")
        run(sys.executable, EXP / "init_v2.py", "--catalog", catalog, "--feature-layout", 4, "--out", init)

    common = ["--device", cfg["device"], "--decks", decks]
    run(sys.executable, EXP / "train_autostone.py", "ppo", "--init", init,
        "--out", out / "ppo", *common, *train_flags)
    model = out / "ppo" / f"iter-{ppo['iterations']:04d}.pt"
    run(sys.executable, EXP / "eval_autostone.py", "--ckpt", model, "--opp-ckpt", init,
        "--out", out / "duel.jsonl", "--no-bf16", *common, *eval_flags)
    summary = json.loads((out / "duel.jsonl.summary.json").read_text(encoding="utf-8"))
    if summary["errors"] or summary["games"] != 2 * evaluation["seeds"]:
        raise SystemExit(f"Check evaluation results in {out}")
    print(f"OK: {model} / {summary['games']} games, 0 errors")


if __name__ == "__main__":
    main()
