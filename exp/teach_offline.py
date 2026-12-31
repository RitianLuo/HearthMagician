"""Phasic distillation from finished games: the labels a search left in rollouts with --teach-share (AutoStoneTeacher.cs) are
used for several epochs, without new games. Labelled decisions go to the search's target; the others stay at the start model's
policy, and every decision keeps its value.

    python exp/teach_offline.py --ckpt weights/model.pt --data runs/teach/rollout-*.jsonl --out weights/taught.pt

loss = S * KL(target || policy, labelled) + (1 - S) * --keep * KL(start || policy, others) + --value * KL(start value || value)
S: the share of labelled decisions in the data. Games with seed % 10 == 0 are held out; the epoch with the lowest held-out loss
(always with keep = value = 1, so that runs can be compared) is saved."""

import argparse
import copy
import glob
import gzip
import json
import multiprocessing
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_autostone as trainer  # noqa: E402

SETTINGS = {}


def start_worker(vocab, config, others, normal=0):
    torch.set_num_threads(1)
    args = SimpleNamespace(mode="ppo", in_turn_vf_weight=1.0, eot_vf_weight=0.0, turn0_weight=0.0, label_smoothing=0.0, soft_kl_weight=0.0)
    SETTINGS.update(vocab=vocab, config=config, others=others, normal=normal, args=args)


def read_file(path):
    """[(held out, labelled, row)], number of decisions with a choice, number of labels. Per label `others` decisions without."""
    rng, kept, decisions, labels = random.Random(path), [], 0, 0
    with (gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8")) as source:
        for text in source:
            game = json.loads(text)
            if game["Winner"] not in (0, 1, 2):
                continue
            wanted = [i for i, step in enumerate(game["Steps"]) if len(step["Actions"]) > 1 and step.get("OldLogProb") is not None]
            taught = [i for i in wanted if sum(game["Steps"][i].get("SearchVisits") or ()) > 0]
            decisions, labels = decisions + len(wanted), labels + len(taught)
            rest = sorted(set(wanted) - set(taught))
            chosen = set(taught) | set(rng.sample(rest, min(len(rest), round(SETTINGS["others"] * len(taught)) if taught else SETTINGS["normal"])))
            if not chosen:
                continue
            game["Turn0Samples"], game["EotSamples"] = [], []
            rows = trainer.encode_trajectory(game, SETTINGS["vocab"], SETTINGS["args"], None, False, SETTINGS["config"])[1]
            taught = set(taught)
            kept += [(game["Seed"] % 10 == 0, row[10] in taught, row) for row in rows if row[9] == 0 and row[10] in chosen]
    return kept, decisions, labels


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--part", type=int, default=1024, help="Decisions on the GPU at a time.")
    parser.add_argument("--keep", type=float, default=1.0)
    parser.add_argument("--value", type=float, default=1.0)
    parser.add_argument("--others", type=float, default=1.0, help="Decisions without a label per label.")
    parser.add_argument("--normal", type=int, default=0, help="Decisions from each game without any label (kept at the start policy).")
    parser.add_argument("--outcome", type=float, default=0.0, help="Value target of labelled decisions: this share of the game's result, the rest the start model's forecast (0: all forecast).")
    parser.add_argument("--score", type=Path, nargs="*", help="Train nothing: only measure these checkpoints on the held-out games.")
    parser.add_argument("--procs", type=int, default=12)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.bf16 = args.device != "cpu"
    started = time.time()
    model, vocab = trainer.load_checkpoint(args.ckpt, args.device)
    old = copy.deepcopy(model).eval().requires_grad_(False)
    model.eval()  # as in PPO: no dropout
    files = sorted({path for pattern in args.data for path in glob.glob(pattern)})
    if not files:
        parser.error("no data")
    with multiprocessing.get_context("spawn").Pool(args.procs, start_worker, (vocab, model.config, args.others, args.normal)) as pool:
        parts = pool.map(read_file, files, chunksize=1)
    rows = [row for part in parts for row in part[0]]
    decisions, labels = sum(part[1] for part in parts), sum(part[2] for part in parts)
    share = labels / decisions
    held, taught = np.array([row[0] for row in rows]), np.array([row[1] for row in rows])
    store = trainer.PackedRound.from_encoded([(None, [row[2]]) for row in rows], args.device, "cpu", False, model.config)
    print(f"{len(files)} files, {decisions} decisions, {labels} labels = {100 * share:.1f}%; used {len(rows)}, held out {held.sum()}; "
          f"{time.time() - started:.0f} s", flush=True)
    others = max(1, int((~taught).sum()))
    weight = np.where(taught, share / max(1, taught.sum()), (1 - share) / others) * len(rows)  # mean 1

    def losses(index):
        inputs, targets = store.subset([(int(i), [0]) for i in index])
        mask = inputs[0]["act_mask"]
        if targets["policy_rows"].tolist() != list(range(len(index))):
            raise RuntimeError("Every row must be a decision")
        label = targets["has_search_q"]
        with trainer.autocast(args):
            now = model.forward_game_trajectory(*inputs)
            with torch.no_grad():
                before = old.forward_game_trajectory(*inputs)
        logp, was = (trainer.policy_log_probs(out["policy_logits"].float(), mask) for out in (now, before))
        wanted = targets["search_q"][:, :mask.shape[1]].float().masked_fill(~mask, -torch.inf).log_softmax(-1).masked_fill(~mask, 0)
        aim = torch.where(label[:, None], wanted, was)
        kl = (aim.exp() * mask * (aim - logp)).sum(-1)
        p = before["value_logit"].float().sigmoid()
        p = torch.where(label.bool(), (1 - args.outcome) * p + args.outcome * targets["outcome"].float(), p)
        value = F.binary_cross_entropy_with_logits(now["value_logit"].float(), p, reduction="none") - \
            F.binary_cross_entropy_with_logits(before["value_logit"].float(), p, reduction="none")
        hit = logp.masked_fill(~mask, -torch.inf).argmax(-1) == wanted.masked_fill(~mask, -torch.inf).argmax(-1)
        return kl, value, label, hit, torch.as_tensor(weight[index], device=kl.device, dtype=torch.float32)

    @torch.no_grad()
    def check(index):
        parts = [torch.stack([x.float() for x in losses(chunk)]) for chunk in np.array_split(index, max(1, len(index) // args.part))]
        kl, value, label, hit, w = torch.cat(parts, 1)
        label = label.bool()
        total = ((kl + value) * w).mean().item()
        return total, (f"held-out loss {total:.4f}; labelled: KL {kl[label].mean():.4f}, search's best is the favourite {100 * hit[label].mean():.1f}%; "
                       f"others: KL from the start {kl[~label].mean():.4f}; value {value.mean():.5f}")

    val, fit = np.flatnonzero(held), np.flatnonzero(~held)
    best, text = check(val)
    print("start:", text, flush=True)
    if args.score:
        for path in args.score:
            model.load_state_dict(trainer.load_checkpoint(path, args.device)[0].state_dict())
            model.eval()
            print(f"{path.stem}: {check(val)[1]}", flush=True)
        return
    kept, first = None, best
    decay = [p for p in model.parameters() if p.ndim > 1]
    optimizer = torch.optim.AdamW([dict(params=decay, weight_decay=1e-3), dict(params=[p for p in model.parameters() if p.ndim < 2], weight_decay=0.)], lr=args.lr)
    rng, step = np.random.default_rng(0), 0
    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(fit)
        for batch in np.array_split(order, max(1, round(len(order) / args.batch))):
            step += 1
            for group in optimizer.param_groups:
                group["lr"] = args.lr * min(1, step / 20)
            for index in np.array_split(batch, -(-len(batch) // args.part)):
                kl, value, label, _, w = losses(index)
                (((torch.where(label, 1., args.keep) * kl + args.value * value) * w).sum() / len(batch)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        now, text = check(val)
        print(f"epoch {epoch}, step {step}, {time.time() - started:.0f} s: {text}", flush=True)
        if now < best:
            best, kept = now, {key: value.detach().clone() for key, value in model.state_dict().items()}
    if kept is None:
        print("no epoch is better than the start; nothing saved")
        return
    model.load_state_dict(kept)
    trainer.save_checkpoint(args.out, model, vocab, **trainer.checkpoint_metadata(args.ckpt))
    print(f"saved {args.out}: held-out loss {first:.4f} -> {best:.4f}")


if __name__ == "__main__":
    main()
