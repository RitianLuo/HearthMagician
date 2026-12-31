"""Replay one fixed prepacked PPO minibatch on the learning GPU; never generates games or saves weights."""
import argparse
import copy
import itertools
from pathlib import Path
import random
import statistics
import sys
import time
from unittest.mock import patch

import numpy as np
import torch
import train_autostone as ta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("rollout", type=Path)
    parser.add_argument("--games", type=int, default=12)
    parser.add_argument("--skip", type=int, default=0)
    parser.add_argument("--rows", type=int, default=1024)
    parser.add_argument("--variants", nargs="+", default=["base", "components", "split", "actions",
                                                        "sparse", "buckets", "actions,sparse,buckets"])
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--check", action="store_true")
    opt = parser.parse_args()
    if opt.variants[0] != "base" or len(set(opt.variants)) != len(opt.variants):
        parser.error("Specify base first and no duplicate variants")
    if min(opt.rows, opt.games, opt.steps, opt.repeat) <= 0 or opt.skip < 0:
        parser.error("Positive sizes and nonnegative skip required")
    torch.set_num_threads(2)
    torch.manual_seed(35)
    captured = []
    with patch.object(sys, "argv", ["train_autostone.py", "ppo", "--init", str(opt.checkpoint),
                                   "--out", str(opt.rollout.parent), "--device", "cuda", "--bf16",
                                   "--batch-mode", "decisions", "--no-omniscient-critic"]), \
            patch.object(ta, "train_online", side_effect=captured.append):
        ta.main()
    args = captured[0]
    model, vocab = ta.load_checkpoint(opt.checkpoint, args.device)
    model.eval()
    games = list(itertools.islice(ta.read_games([opt.rollout]), opt.skip, opt.skip+opt.games))
    if not games or model.config.history_mode != "none":
        parser.error("Need nonempty rollout data and a no-history checkpoint")
    entries = ta.encode_games(games, vocab, args, config=model.config)
    targets = ta.ppo_row_targets(games, entries, args)
    packed = ta.PackedRound.from_encoded(entries, torch.device("cuda"), "gpu", False, model.config)
    parts = ta.decision_minibatches(games, entries, 10**8, random.Random(1))[0]
    rng = random.Random(123)
    rows = [(g, i) for g, indices in parts for i in indices]
    rng.shuffle(rows)
    selected = {}
    for g, i in rows[:opt.rows]:
        selected.setdefault(g, []).append(i)
    parts = [(g, sorted(indices)) for g, indices in selected.items()]
    group = [games[g] for g, _ in parts]
    fixed = tuple(np.concatenate([targets[g][k][idx] for g, idx in parts]) for k in (0, 1))
    inputs, labels = packed.subset(parts)
    mask = inputs[0]["act_mask"]
    n = mask.shape[0]
    print(dict(device=torch.cuda.get_device_name(), rows=n, policy_rows=len(labels["policy_rows"]),
               actions=int(mask.sum()), width=mask.shape[1], buckets=model.token_bucket_rows,
               value_menu=model.config.value_menu, mull=model.config.mull_head), flush=True)

    def variant(name):
        model.ppo_fast_ops = frozenset() if name == "base" else ta.parse_ppo_fast_ops(name)

    if opt.check:
        for bf in (False, True):
            for name in opt.variants:
                variant(name)
                model.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf):
                    out = model.forward_game_trajectory(*inputs)
                pi, val = out["policy_logits"], out["value_logit"]
                logits = pi[mask]
                (logits.square().mean() + val.square().mean()).backward()
                grad = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
                if name == "base":
                    old = (logits.detach(), val.detach(), grad, pi.detach().argmax(-1))
                else:
                    diff = (grad-old[2]).norm()/old[2].norm().clamp_min(1e-9)
                    print("check", bf, name, "max logit/value", (logits-old[0]).abs().max().item(),
                          (val-old[1]).abs().max().item(), "rel_grad", diff.item(),
                          "top1_diff", int((pi.argmax(-1)!=old[3]).sum()), flush=True)
                del logits, pi, val, out, grad
            del old
    model.zero_grad(set_to_none=True)
    original = copy.deepcopy(model.state_dict())
    # Zero LR keeps all parameters fixed, including across variants. AdamW still runs its kernels.
    optimizer = ta.online_optimizer(model, 0.)
    def update():
        ta.online_update(model, model, None, optimizer, group, vocab, args, np.zeros(len(parts)),
                         0., 0., None, epochs=1, packed=packed.subset(parts), fixed_targets=fixed)
    def measure(name, count):
        variant(name)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for _ in range(count):
            update()
        torch.cuda.synchronize()
        return (time.perf_counter()-start)*1000/count, torch.cuda.max_memory_allocated()/2**30
    for name in opt.variants:
        measure(name, 2)
    times = {name: [] for name in opt.variants}
    for i in range(opt.repeat):
        order = opt.variants if i%2 == 0 else opt.variants[::-1]
        for name in order:
            ms, gb = measure(name, opt.steps)
            times[name].append(ms)
            print(i, name, round(ms, 2), "ms", round(gb, 2), "GiB", flush=True)
    torch.testing.assert_close(model.state_dict(), original, rtol=0, atol=0, equal_nan=True)
    for name, values in times.items():
        ms = statistics.median(values)
        print(name, "median_ms", round(ms, 2), "rows/s", round(n*1000/ms),
              "policy_rows/s", round(len(labels["policy_rows"])*1000/ms),
              "speedup", round(statistics.median(times["base"])/ms, 4))


if __name__ == "__main__":
    main()
