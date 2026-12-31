"""Run single-node PPO and a paired match against the starting model."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "exp"
WORKER = EXP / "bin/Release/net10.0/Experiment.dll"
SWITCHES = {"bf16", "card_options", "drop_old_rollouts", "pool_newest", "release_gpu_cache",
            "single_copy_pack", "slot_own_update", "value_menu"}


def options(values):
    result = []
    for key, value in values.items():
        if not isinstance(key, str) or not key.isidentifier() or key in {
                "init", "out", "device", "decks", "ckpt", "opp_ckpt", "resume", "ddp", "worker", "dotnet"}:
            raise ValueError(f"Invalid recipe option: {key}")
        flag = "--" + key.replace("_", "-")
        if key in SWITCHES or key == "pool_from_init":
            if type(value) is not bool:
                raise ValueError(f"{key} requires true or false")
            if value:
                result.append(flag)
            elif key == "pool_from_init":
                result.append("--no-pool-from-init")
        elif key == "weight_decay":
            if not isinstance(value, list) or len(value) != 4 or any(type(v) not in (int, float) for v in value):
                raise ValueError("weight_decay requires four numbers")
            result.extend([flag, *map(str, value)])
        elif type(value) not in (int, float, str) or str(value).startswith("--"):
            raise ValueError(f"{key} requires a scalar argument")
        else:
            result.extend([flag, str(value)])
    return result


def run(*cmd):
    subprocess.run([str(v) for v in cmd], cwd=ROOT, check=True)


def training_command(ppo, gpus, ddp=None):
    """Launch the existing PPO trainer with the mainline single-node DDP settings."""
    command = [sys.executable]
    trainer = [EXP / "train_autostone.py", "ppo"]
    if gpus > 1:
        if ddp is None:
            ddp = {}
        if not isinstance(ddp, dict) or set(ddp) - {
                "workers", "rollout_procs", "inference_servers", "encode_procs", "overlap_rollouts"}:
            raise ValueError("The ddp section only accepts per-GPU sampling settings")
        ppo = {**ppo, **ddp}
        # Keep equal shards and the original starting deal when the round size changes.
        seeds, remainder = divmod(ppo["rollout_seeds"], gpus)
        if not seeds:
            raise ValueError("rollout_seeds must be at least the GPU count")
        if remainder:
            ppo["rollout_seeds"] = seeds * gpus
            if ppo.get("start_iter", 1) > 1:
                if "first" not in ppo:
                    raise ValueError("Set first to preserve the starting seed when rounding rollout_seeds")
                ppo["first"] += remainder * (ppo["start_iter"] - 1)
        if ppo.get("batch_mode") == "decisions":
            # The trainer checks batch_games even when batch_decisions controls the update.
            ppo.setdefault("batch_games", 4 * gpus)
            steps = ppo.get("accumulate", 1)
            if type(steps) is not int or steps < 1:
                raise ValueError("accumulate must be a positive integer")
            ppo["accumulate"] = math.ceil(steps / gpus)
        games = ppo.get("batch_games", 2)
        if type(games) is not int or games < 1 or games % gpus:
            raise ValueError(f"batch_games must be positive and divisible by {gpus} GPUs")
        command.extend(["-m", "torch.distributed.run", "--standalone", "--nnodes=1",
                        f"--nproc-per-node={gpus}"])
        trainer.append("--ddp")
    return [*command, *trainer, *options(ppo)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", nargs="?", type=Path, default=Path(__file__).with_name("demo.yaml"))
    parser.add_argument("--gpus", type=int, help="Number of local CUDA devices for PPO (default: use the recipe device)")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.recipe.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or set(cfg) - {"ddp"} != {"device", "decks", "out", "init", "ppo", "evaluation"}:
        parser.error("Expected the entries from training/demo.yaml and an optional ddp section")
    if args.gpus is not None and (args.gpus < 1 or cfg["device"] != "cuda"):
        parser.error("--gpus requires a positive count and a recipe with device: cuda")
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        parser.error("Run training/run.py once with --gpus, without an outer torchrun")
    gpus = args.gpus or 1
    ppo, evaluation = cfg["ppo"], cfg["evaluation"]
    start = ppo.get("start_iter", 1)
    for n in (start, ppo["iterations"], ppo["rollout_seeds"], evaluation["seeds"]):
        if type(n) is not int or n < 1:
            parser.error("Iteration and seed counts must be positive integers")
    try:
        train_cmd = training_command(ppo, gpus, cfg.get("ddp"))
        eval_flags = options(evaluation)
    except ValueError as error:
        parser.error(str(error))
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
    if ppo.get("slot_own_update"):
        # The separate placement update reads a packed view of the entire round.
        if ppo.get("batch_mode") != "decisions":
            parser.error("slot_own_update requires batch_mode: decisions")
        if os.environ.get("AUTOSTONE_PREPACK") not in {"cpu", "gpu"}:
            os.environ["AUTOSTONE_PREPACK"] = "cpu"
        os.environ.setdefault("AUTOSTONE_PREPACK_WORKERS", "1")
    if cfg["device"] == "cuda":
        import torch
        if gpus > 1 and not (torch.distributed.is_available() and torch.distributed.is_nccl_available()):
            parser.error("Multi-GPU PPO requires PyTorch with NCCL support on Linux")
        available = torch.cuda.device_count()
        if available < gpus:
            parser.error(f"Requested {gpus} GPUs, but PyTorch sees {available} CUDA devices")
        if ppo.get("bf16"):
            for rank in range(gpus):
                with torch.cuda.device(rank):
                    if not torch.cuda.is_bf16_supported():
                        parser.error(f"CUDA device {rank} does not support BF16")
    out.mkdir(parents=True)
    (out / "recipe.yaml").write_bytes(args.recipe.read_bytes())
    if gpus > 1:
        os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
        print(f"DDP: {gpus} GPUs, {2 * (ppo['rollout_seeds'] // gpus)} games per GPU per round", flush=True)
    if init is None:
        init = out / "init.pt"
        catalog = out / "catalog.json"
        run(DEFAULT_DOTNET, WORKER, "v7-export-cards", f"decks={decks}", f"out={catalog}")
        run(sys.executable, EXP / "init_v2.py", "--catalog", catalog, "--feature-layout", 4, "--out", init)

    common = ["--device", cfg["device"], "--decks", decks]
    run(*train_cmd, "--init", init, "--out", out / "ppo", *common)
    model = out / "ppo" / f"iter-{start + ppo['iterations'] - 1:04d}.pt"
    run(sys.executable, EXP / "eval_autostone.py", "--ckpt", model, "--opp-ckpt", init,
        "--out", out / "duel.jsonl", "--no-bf16", *common, *eval_flags)
    summary = json.loads((out / "duel.jsonl.summary.json").read_text(encoding="utf-8"))
    if summary["errors"] or summary["games"] != 2 * evaluation["seeds"]:
        raise SystemExit(f"Check evaluation results in {out}")
    print(f"OK: {model} / {summary['games']} games, 0 errors")


if __name__ == "__main__":
    main()
