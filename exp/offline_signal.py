"""Offline, fixed-weight diagnostics for AutoStone PPO. No workers or optimizer steps."""
import argparse
import gzip
import importlib
import json
import math
from pathlib import Path
import random
import statistics
import sys
import tempfile
from unittest.mock import patch

import torch

# Exclusive groups. The shared state encoders and embeddings stay in trunk.
GROUPS = {
    "action_head": ("pol_head1", "pol_head2"),
    "action_features": ("pol_act", "option_proj"),
    "value_head_hp_turns": ("value_head",),
    "value_menu": ("value_menu",),
    "private_critic": ("priv_critic",),
    "hand": ("hand_query", "hand_candidates"),
    "placement": ("slot_head",),
    "mulligan": ("mull_head",),
    "archetypes": ("mull_deck",),
    "reply": ("reply_head",),
    "delta6": ("delta_head",),
    "delta_adv": ("delta_adv_head", "delta_xattn"),
    "rules": ("rule_head",),
    "horizon": ("horizon_head",),
    "clock": ("clock_head",),
}
LOOKUP = {root: group for group, roots in GROUPS.items() for root in roots}


def blocks(model):
    result = {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            result.setdefault(LOOKUP.get(name.split('.')[0], 'trunk'), {})[name] = p
    return result


def vector(params, grad=False):
    def part(p):
        if not grad:
            return p.detach()
        return p.grad if p.grad is not None else torch.zeros_like(p)
    return torch.cat([part(p).reshape(-1) for p in params.values()]).float()


def cos(x, y):
    den = float(x.norm()) * float(y.norm())
    return float(x @ y) / den if den else None


def movement(models):
    # Stream models, retaining only the last weight vectors and increments.
    result, last, direction = {}, {}, {}
    for i, model in enumerate(models):
        groups = blocks(model)
        layout = [(k, n, p.shape) for k, ps in groups.items() for n, p in ps.items()]
        if i and layout != previous:
            raise ValueError('Different trainable parameters across checkpoints')
        previous = layout
        for k, ps in groups.items():
            w = vector(ps)
            if i:
                delta = w - last[k]
                size = float(last[k].norm())
                result.setdefault(k, []).append(dict(
                    norm=float(delta.norm()), relative=float(delta.norm()) / size if size else None,
                    cosine_previous=cos(delta, direction[k]) if i > 1 else None))
                direction[k] = delta
            last[k] = w
    return result


def summarize(gram, projection=None):
    """Unbiased signal power via off-diagonal inner products. Delete-one batch jackknife."""
    n = len(gram)
    if n < 4:
        raise ValueError("Need >=4 batches")
    diag = gram.diag()
    off = gram.sum(1) - diag
    power = float(off.sum() / (n * (n - 1)))
    noise = max(0., float(diag.mean()) - power)
    loo = (off.sum() - 2 * off) / ((n - 1) * (n - 2))
    se = float(loo.std(unbiased=False)) * math.sqrt(n - 1)
    active = int((diag > 0).sum())
    half = n // 2
    den = math.sqrt(max(0., float(gram[:half, :half].sum())) *
                    max(0., float(gram[half:, half:].sum())))
    label = ('inactive' if not active else 'sparse' if active < n / 2 else
             'uncertain' if n < 12 or power <= 2 * se else
             'signal_above_noise' if power > noise else 'weak_but_consistent')
    out = dict(status=label, active=active, batches=n, signal_power=power, signal_se=se,
               noise_power=noise, batch_power_snr=power/noise if noise else None,
               split_cosine=float(gram[:half, half:].sum())/den if den else None)
    if projection is not None:
        mean = statistics.mean(projection)
        error = statistics.stdev(projection) / math.sqrt(n)
        out.update(previous_step_descent=mean, descent_se=error,
                   direction=('uncertain' if active < n / 2 or n < 12 or abs(mean) <= 2*error else
                              'still_downhill' if mean > 0 else 'opposed'))
    return out


def probe(ta, model, vocab, args, batches, prior=None):
    groups = blocks(model)
    samples = {k: [] for k in groups}
    metrics = []
    model.eval()

    def capture(net, optimizer, loss, *unused):
        net.zero_grad(set_to_none=True)
        loss.backward()
        for k, ps in groups.items():
            samples[k].append(vector(ps, True).cpu())

    # Stop at the training code's backward boundary. No optimizer exists.
    with patch.object(ta, "optimize", capture):
        for games in batches:
            adv, _ = ta.grouped_advantages(games, 1)
            row, = ta.online_update(model, model, None, None, games, vocab, args,
                                    adv, 0., 0., None, epochs=1)
            metrics.append({k: float(row[k]) for k in
                            ('hand_loss','approx_kl','clip_frac','vf_loss','policy_steps','entropy')})
    report = {}
    old = blocks(prior) if prior is not None else None
    for k, ps in groups.items():
        x = torch.stack(samples.pop(k))
        gram = (x @ x.T).double()
        projection = None
        if old is not None:
            if list(old[k]) != list(ps):
                raise ValueError('Incompatible reference module ' + k)
            step = vector(ps).cpu() - vector(old[k])
            if step.norm() > 0:
                projection = (-x @ (step / step.norm())).tolist()
        report[k] = dict(parameters=x.shape[1], roots=sorted({s.split('.')[0] for s in ps}),
                         **summarize(gram, projection))
    warnings = []
    if 'hand' in report and not report['hand']['active']:
        warnings.append('No hand gradients. Check OppHandIds, vocabulary and label alignment.')
    if 'placement' in report:
        warnings.append('Placement is measured via joint PPO only, not its separate slot-only epochs.')
    if statistics.mean(x['clip_frac'] for x in metrics) > .05:
        warnings.append('More than 5% clipped at fixed weights. Check behavior policy and rollout round.')
    return dict(modules=report, metrics=metrics, warnings=warnings)

def training_args(ta, opt, folder):
    # Use the matching trainer's real parser, interrupt before online setup.
    argv = ["train_autostone.py", "ppo", "--init", str(opt.checkpoints[-1]),
            "--out", folder, "--device", opt.device, "--gae-lambda", "0.99",
            "--entropy-coef", "0.01", "--delta6-aux-weight", "0.1",
            "--hand-aux-weight", "0.05", "--reply-aux-weight", "0.05",
            "--rules-aux-weight", "0.1", "--delta6-item-weights",
            "0.5,2,1,2,3,2,0.5,0.7,0.5,0.8,3", "--effect-labels", "11",
            "--uniform-kl-coef", ".0003", "--uniform-kl-coef-mull", ".003",
            "--uniform-kl-coef-choice", ".003", "--uniform-kl-coef-mode", ".003",
            "--seed", str(opt.seed)]
    result = []
    with patch.object(sys, "argv", argv), patch.object(ta, "train_online", result.append):
        ta.main()
    return result[0]


def draw(files, count, seed):
    # Randomize shards, sample a bounded prefix of each, keep only one game per deal.
    rng = random.Random(seed)
    files = list(files)
    rng.shuffle(files)
    pool = {}
    per = max(1, math.ceil(2*count / len(files)))
    for path in files:
        with (gzip.open if path.suffix == '.gz' else open)(path, 'rt', encoding='utf-8-sig') as stream:
            start = len(pool)
            for line in stream:
                game = json.loads(line)
                if game['Winner'] in (0, 1, 2) and game.get('Steps'):
                    pool.setdefault(game['Seed'], game)
                if len(pool) >= min(start + per, count*2):
                    break
        if len(pool) >= count*2:
            break
    if len(pool) < count:
        raise ValueError(f"Need {count} different seeds, found {len(pool)}")
    return rng.sample(list(pool.values()), count)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoints', type=Path, nargs='+', help='chronological, last is probe model')
    p.add_argument('--trainer-dir', type=Path, default=Path(__file__).resolve().parent)
    p.add_argument('--rollouts', nargs='+', type=Path)
    p.add_argument('--device', default='cpu')
    p.add_argument('--batches', type=int, default=24)
    p.add_argument('--games', type=int, default=8, help='distinct deals per batch')
    p.add_argument('--seed', type=int, default=307)
    p.add_argument('--out', type=Path, required=True)
    opt = p.parse_args()
    if opt.out.exists():
        p.error('choose an unused report path')
    if not opt.rollouts and len(opt.checkpoints) < 2:
        p.error('supply rollouts or at least two checkpoints')
    if opt.games < 1 or opt.batches < 4:
        p.error('need positive games and at least four batches')
    sys.path.insert(0, str(opt.trainer_dir.resolve()))
    ta = importlib.import_module('train_autostone')
    torch.set_num_threads(min(6, torch.get_num_threads()))
    result = dict(checkpoints=list(map(str, opt.checkpoints)), trainer=ta.__file__,
                  seed=opt.seed, games_per_batch=opt.games)
    def load(path):
        model, vocab = ta.load_checkpoint(path, 'cpu')
        if load.vocab is not None and vocab != load.vocab:
            raise ValueError("Incompatible vocabularies")
        load.vocab = vocab
        return model
    load.vocab = None
    if len(opt.checkpoints) > 1:
        result['movement'] = movement(load(path) for path in opt.checkpoints)
    if opt.rollouts:
        model = load(opt.checkpoints[-1]).to(opt.device)
        prior = load(opt.checkpoints[-2]) if len(opt.checkpoints) > 1 else None
        games = draw(opt.rollouts, opt.games * opt.batches, opt.seed)
        result['rollouts'] = list(map(str, opt.rollouts))
        result['deals'] = [g['Seed'] for g in games]
        result['steps_with_opp_hand_ids'] = sum(bool(s.get('OppHandIds')) for g in games for s in g['Steps'])
        with tempfile.TemporaryDirectory() as folder:
            args = training_args(ta, opt, folder)
            if args.rules_aux_weight and args.rules_pos_cap > 1:
                args.rule_pos_weight = ta.rule_positive_weights(
                    [g for g in games if g.get('Outcomes') is not None], args.rules_pos_cap)
            chunks = [games[i:i+opt.games] for i in range(0,len(games),opt.games)]
            result.update(probe(ta, model, load.vocab, args, chunks, prior))
        for name, row in result['modules'].items():
            print(name, row['status'], row.get('direction',''), row['batch_power_snr'])
        for warning in result['warnings']:
            print('Warning:', warning)
        print('mean approx_kl', statistics.mean(x['approx_kl'] for x in result['metrics']))
    body = json.dumps(result, indent=2, allow_nan=False)
    with opt.out.open('x', encoding='utf8') as out:
        out.write(body + '\n')


if __name__ == '__main__':
    main()
